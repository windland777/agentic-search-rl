"""Score frozen predictions by replaying the six-action environment, without a GPU."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from corpus_lab import BUDGET, make_split
from report import metrics
from search_agent import TOP_K, VERSION, episode, policy_view

STAGES = (
    "fixed",
    "dynamic",
    "full",
    "base",
    "sft",
    "grpo_terminal",
    "grpo_sum",
    "grpo_turn",
)
FIELDS = (
    "task_id",
    "turn_id",
    "context_version",
    "action",
    "parameters",
    "return",
    "tool_error",
    "evidence_ids",
    "executed",
    "stop_reason",
    "redundant",
)
SEED = 20261223
RESAMPLES = 2000


def compact(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def ratio(x, n):
    return x / n if n else None


def is_probability(p):
    return type(p) in (float, int) and 0 <= p <= 1


def audit(task, docs, intent, turns):
    """Recompute all observations. Ignore model extras, elapsed time and token differences."""
    if not isinstance(turns, list) or not (1 <= len(turns) <= BUDGET + 1):
        raise ValueError("invalid turn count")
    for step in turns:
        if not isinstance(step, dict) or any(k not in step for k in FIELDS):
            raise ValueError("incomplete turn")
        elapsed, tokens = step.get("elapsed_ms"), step.get("tokens")
        if elapsed is not None and (
            type(elapsed) not in (float, int)
            or not math.isfinite(elapsed)
            or elapsed < 0
        ):
            raise ValueError("invalid elapsed time")
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError("invalid token usage")

    def recorded(question, history):
        step = turns[len(history)]
        if step["action"] == "" and step["parameters"] == {}:
            # A terminal model exception has no tool to replay. Reconstruct its class
            # of failure while still checking all preceding tools and the final shape.
            if step["stop_reason"] == "model_error":
                raise OSError()
            if step["stop_reason"] == "model_timeout":
                raise TimeoutError()
            if step["stop_reason"] == "format_error":
                raise ValueError(step["tool_error"])
        return step["action"], step["parameters"]

    replay = episode(
        task, docs, intent, recorded, timeout=task["kind"] == "timeout", budget=BUDGET
    )
    if len(replay) != len(turns):
        raise ValueError("incomplete or trailing turns")
    with_policy = any("letter" in turn or "probability" in turn for turn in turns)
    for i, (actual, expected) in enumerate(zip(turns, replay)):
        if expected["stop_reason"] == "model_error":
            if not isinstance(actual["tool_error"], str) or not actual["tool_error"]:
                raise ValueError("missing error type")
            expected["tool_error"] = actual["tool_error"]
        for field in FIELDS:
            if compact(actual[field]) != compact(expected[field]):
                raise ValueError(
                    f"replay mismatch at turn {expected['turn_id']}, {field}"
                )
        if with_policy:
            from policy_lab import options

            _, menu = options(task["question"], policy_view(replay[:i]))
            if menu.get(actual.get("letter")) != (
                expected["action"],
                expected["parameters"],
            ):
                raise ValueError(f"candidate mismatch at turn {i}")
            if not is_probability(actual.get("probability")):
                raise ValueError(f"invalid action probability at turn {i}")


def grounded(question, turns, value):
    """Check explicit evidence for THIS project. A lucky guess is a separate metric."""
    project = re.search(r"\bProject\d+\b", question).group()
    opened, hits, region = {}, defaultdict(set), None
    for t in turns:
        if not t["executed"] or t["tool_error"]:
            continue
        if t["action"] == "clarify":
            region = t["return"]["region"]
        if t["action"] == "search":
            for hit in t["return"]["hits"]:
                hits[hit["topic"]].add(hit["id"])
        if t["action"] == "open_document":
            opened.update(t["return"])
    if region and region != "unknown":
        project += " " + region

    # Require every returned document on the relevant topic, including conflicts.
    def evidence(topic):
        if not hits[topic] or hits[topic] - opened.keys():
            return []
        return [opened[key] for key in hits[topic]]

    docs = evidence(project)
    if len(docs) == 1 and "related" in docs[0]:
        docs = evidence(docs[0]["related"])
    return (
        value is not None
        and bool(docs)
        and all(d.get("capacity") == value for d in docs)
    )


def score_row(task, turns, intent, gold, confidence=None, issue=None):
    """Score an audited episode. Missing and corrupt episodes remain in the denominator."""
    stop = turns[-1]["stop_reason"] if turns else issue
    value = turns[-1]["parameters"]["value"] if stop == "answer" else None
    searches = [t for t in turns if t["action"] == "search" and t["executed"]]
    questions = [t for t in turns if t["action"] == "clarify" and t["executed"]]
    timeouts = sum(t["tool_error"] == "timeout" for t in searches)

    def terms(t):
        return set(t["parameters"]["query"].lower().split())

    recovered = sum(
        a["tool_error"] == "timeout" and not b["tool_error"] and terms(a) == terms(b)
        for a, b in zip(searches, searches[1:])
    )
    tokens = [s.get("tokens") for s in turns]
    good = value is not None and value == gold
    supported = value is not None and grounded(task["question"], turns, value)
    return dict(
        stage=None,
        id=task["id"],
        split=task["split"],
        cluster=task["cluster"],
        question=task["question"],
        kind=task["kind"],
        value=value,
        gold=gold,
        stop=stop,
        correct=int(good),
        answered=int(value is not None),
        ambiguous=int(bool(intent)),
        asked=int(bool(questions)),
        effective=int(bool(intent) and any(q["return"] == intent for q in questions)),
        searches=len(searches),
        duplicate=sum(s["redundant"] for s in searches),
        calls=sum(s["executed"] for s in turns),
        timeouts=timeouts,
        recovered=recovered,
        supported=int(supported),
        supported_correct=int(supported and good),
        appropriate_abstention=int(gold is None and stop == "abstain"),
        confidence=confidence,
        issue=issue,
        tokens=sum(tokens) if turns and None not in tokens else None,
    )


def summarize(rows):
    result = metrics(rows)
    stops = result["stops"]
    answers = result["answered"]
    n = len(rows)
    supported = sum(row["supported"] for row in rows)
    by_kind = {}
    for kind in sorted({row["kind"] for row in rows}):
        group = [row for row in rows if row["kind"] == kind]
        by_kind[kind] = dict(
            total=len(group),
            correct=sum(r["correct"] for r in group),
            answered=sum(r["answered"] for r in group),
            abstained=sum(r["stop"] == "abstain" for r in group),
            appropriate_abstentions=sum(r["appropriate_abstention"] for r in group),
        )
    tokens = [r["tokens"] for r in rows]
    result.update(
        wrong=answers - result["correct"],
        abstained=stops.get("abstain", 0),
        failures=n - answers - stops.get("abstain", 0),
        missing=stops.get("missing", 0),
        invalid=stops.get("invalid", 0),
        calls_per_correct=ratio(result["calls"], result["correct"]),
        searches_per_task=ratio(result["searches"], n),
        duplicate=sum(r["duplicate"] for r in rows),
        false_questions=result["asked"] - result["effective"],
        timeout_tasks=by_kind.get("timeout", {}).get("total", 0),
        budget=stops.get("budget", 0),
        format_errors=stops.get("format_error", 0),
        model_timeouts=stops.get("model_timeout", 0),
        model_errors=stops.get("model_error", 0),
        supported=supported,
        support_rate=ratio(supported, answers),
        supported_correct=sum(r["supported_correct"] for r in rows),
        appropriate_abstentions=sum(r["appropriate_abstention"] for r in rows),
        unanswerable=sum(r["gold"] is None for r in rows),
        tokens=sum(tokens) if None not in tokens else None,
        by_kind=by_kind,
    )
    result["recovered_per_timeout_task"] = ratio(
        result["recovered"], result["timeout_tasks"]
    )
    result["appropriate_abstention_rate"] = ratio(
        result["appropriate_abstentions"], result["unanswerable"]
    )
    return result


def matched_risk(groups):
    """Evaluate at the common number of answers. Use a tie group's mean at the cutoff."""
    k = min(sum(r["answered"] for r in rows) for rows in groups.values())
    result = {}
    for name, rows in groups.items():
        answers = sorted(
            (r for r in rows if r["answered"]), key=lambda r: -r["confidence"]
        )
        if k == 0:
            result[name] = dict(risk=None, expected_correct=None, cutoff=None)
            continue
        cutoff = answers[k - 1]["confidence"]
        above = [r for r in answers if r["confidence"] > cutoff]
        tied = [r for r in answers if r["confidence"] == cutoff]
        slots = k - len(above)
        expected = sum(r["correct"] for r in above) + slots * sum(
            r["correct"] for r in tied
        ) / len(tied)
        result[name] = dict(
            risk=(k - expected) / k,
            expected_correct=expected,
            cutoff=cutoff,
            tied=len(tied),
            slots=slots,
        )
    return dict(k=k, coverage=ratio(k, len(next(iter(groups.values())))), stages=result)


def paired_bootstrap(reference, candidate, seed=SEED, resamples=RESAMPLES):
    """Paired differences using project clusters, keeping question-level denominators."""
    fields = dict(
        accuracy="correct",
        coverage="answered",
        calls_per_task="calls",
        searches_per_task="searches",
    )
    base = {r["id"]: r for r in reference}
    if (
        len(reference) != len(candidate)
        or len(base) != len(reference)
        or base.keys() != {r["id"] for r in candidate}
    ):
        raise ValueError("paired IDs differ")
    grouped = defaultdict(list)
    for row in candidate:
        other = base[row["id"]]
        if row["cluster"] != other["cluster"]:
            raise ValueError("paired clusters differ")
        grouped[row["cluster"]].append((row, other))
    if not grouped or resamples < 1:
        raise ValueError("empty bootstrap")
    blocks = [grouped[k] for k in sorted(grouped)]
    weights = [len(b) for b in blocks]
    changes = {
        k: [sum(a[v] - b[v] for a, b in block) for block in blocks]
        for k, v in fields.items()
    }
    rng = random.Random(seed)
    distributions = {k: [] for k in fields}
    if len(blocks) > 1:
        for _ in range(resamples):
            draw = rng.choices(range(len(blocks)), k=len(blocks))
            divisor = sum(weights[j] for j in draw)
            for key, values in changes.items():
                distributions[key].append(sum(values[j] for j in draw) / divisor)
    results = {}
    for k in fields:
        values = sorted(distributions[k])
        results[k] = dict(
            delta=sum(changes[k]) / len(reference),
            lo=values[math.ceil(0.025 * resamples) - 1] if values else None,
            hi=values[math.ceil(0.975 * resamples) - 1] if values else None,
        )
    return results


def evaluate_stage(path, docs, tasks, intents, gold):
    valid_ids = {t["id"] for t in tasks}
    records = defaultdict(list)
    issues = []
    with path.open("rb") as f:
        for i, raw in enumerate(f, 1):
            try:
                item = json.loads(raw)
            except (ValueError, RecursionError):
                issues.append(dict(line=i, issue="unreadable JSON"))
                continue
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or item["id"] not in valid_ids
            ):
                issues.append(dict(line=i, issue="unrecognized ID"))
                continue
            records[item["id"]].append(item)
    rows = []
    for task in tasks:
        tid = task["id"]
        matches = records.get(tid, [])
        try:
            if len(matches) != 1:
                raise ValueError("missing ID" if not matches else "duplicate ID")
            item = matches[0]
            turns = item["turns"]
            audit(task, docs, intents[tid], turns)
            confidence = item["confidence"]
            if (
                not is_probability(confidence)
                or (turns[-1]["stop_reason"] != "answer" and confidence != 0)
                or (
                    turns[-1]["stop_reason"] == "answer"
                    and confidence != turns[-1].get("probability", confidence)
                )
            ):
                raise ValueError("invalid confidence")
            row = score_row(task, turns, intents[tid], gold[tid], confidence)
        except (
            TypeError,
            KeyError,
            ValueError,
            OverflowError,
            AttributeError,
            RecursionError,
        ) as exc:
            issue = "invalid" if matches else "missing"
            row = score_row(task, [], intents[tid], gold[tid], issue=issue)
            issues.append(dict(id=tid, issue=issue, detail=str(exc)[:160]))
        row["stage"] = path.stem
        rows.append(row)
    return rows, issues


def evaluate(run, split="test"):
    run = Path(run)
    dest = run / "eval"
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    locations = {
        p.stem: p for p in (run / "predictions").glob("*.jsonl") if p.is_file()
    }
    if not locations:
        raise FileNotFoundError("No stage predictions found")
    docs, tasks, intents, gold = make_split(split)
    if not tasks or len(set(t["id"] for t in tasks)) != len(tasks):
        raise ValueError("invalid task IDs")
    order = [name for name in STAGES if name in locations] + sorted(
        set(locations) - set(STAGES)
    )
    issues, groups = {}, {}
    for stage in order:
        groups[stage], issues[stage] = evaluate_stage(
            locations[stage], docs, tasks, intents, gold
        )
    summary = dict(
        split=split,
        n=len(tasks),
        clusters=len({t["cluster"] for t in tasks}),
        stage_order=order,
        corpus_sha256=hashlib.sha256(compact(docs).encode()).hexdigest(),
        environment=dict(version=VERSION, budget=BUDGET, top_k=TOP_K, clarifications=1),
        stages={k: summarize(v) for k, v in groups.items()},
        bootstrap=dict(seed=SEED, resamples=RESAMPLES, reference="sft"),
        paired={},
        matched=matched_risk(groups),
        matched_to_sft={},
        issues=issues,
    )
    if "sft" in groups:
        for name, rows in groups.items():
            if name == "sft":
                continue
            summary["paired"][name] = paired_bootstrap(groups["sft"], rows)
            summary["matched_to_sft"][name] = matched_risk(
                {"sft": groups["sft"], name: rows}
            )
    dest.mkdir()
    with (dest / "rows.jsonl").open("x", encoding="utf8") as f:
        for rows in groups.values():
            for row in rows:
                print(compact(row), file=f)
    with (dest / "summary.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test")
    options = parser.parse_args()
    summary = evaluate(options.run, options.split)
    for stage, m in summary["stages"].items():
        print(
            stage,
            f"{m['correct']}/{m['total']}",
            "answered",
            m["answered"],
            "calls",
            m["calls"],
            "issues",
            len(summary["issues"][stage]),
        )
