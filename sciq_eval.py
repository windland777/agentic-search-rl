"""Evaluate frozen SciQ decisions. No model, corpus text or question text in outputs."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


LETTERS = ("A", "B", "C", "D")
REFERENCES = ("sft_agent", "base_closed")
ORDER = tuple(
    f"{model}_{mode}"
    for model in ("base", "sft", "grpo")
    for mode in ("closed", "top1", "agent")
)
RESAMPLES = 2000
SEED = 20261223


@dataclass(frozen=True)
class Task:
    tid: str
    gold: str
    same_text: tuple
    duplicates: bool
    support: str | None
    hits: tuple

    @property
    def group(self):
        if self.support is None:
            return "no_support"
        return (
            "top" + str(self.hits.index(self.support) + 1)
            if self.support in self.hits
            else "miss"
        )

    @property
    def cluster(self):
        return (
            ("support", self.support)
            if self.support is not None
            else ("task", self.tid)
        )


@dataclass(frozen=True)
class Result:
    correct: int = 0
    searches: int = 0
    tokens: int = 0
    read: bool = False
    extra: bool = False
    issue: str | None = None


def ratio(x, n):
    return x / n if n else None


def string(x):
    return isinstance(x, str) and bool(x.strip())


def load_tasks(data):
    """Validate the denominator before consulting any system outputs."""
    tasks = {}
    for n, line in enumerate(data.splitlines(), 1):
        try:
            row = json.loads(line)
            tid, choices, gold = row["id"], row["options"], row["gold"]
            support, hits = row["support_id"], row["hits"]
            if not (
                string(tid)
                and tid not in tasks
                and string(row["question"])
                and isinstance(choices, list)
                and len(choices) == 4
                and all(map(string, choices))
                and gold in LETTERS
                and (support is None or string(support))
                and isinstance(hits, list)
                and len(hits) <= 2
                and all(
                    string(h["id"])
                    and string(h["text"])
                    and type(h["score"]) in (float, int)
                    and math.isfinite(h["score"])
                    for h in hits
                )
                and len(set(h["id"] for h in hits)) == len(hits)
            ):
                raise ValueError()
        except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
            raise ValueError(f"Malformed or duplicate data at line {n}") from None
        target = choices[LETTERS.index(gold)]
        same = tuple(
            k for k, text in zip(LETTERS, choices) if text == target and k != gold
        )
        tasks[tid] = Task(
            tid,
            gold,
            same,
            len(set(choices)) < 4,
            support,
            tuple(h["id"] for h in hits),
        )
    if not tasks:
        raise ValueError("No tasks")
    return tasks


def score(task, stage, steps):
    """Only the answer letter affects main accuracy. Searches must follow hit order."""
    if not isinstance(steps, list) or not 1 <= len(steps) <= len(task.hits) + 1:
        return Result(issue="step_count")
    n = len(steps) - 1
    forced = stage.endswith("_top1")
    if (stage.endswith("_closed") and n) or (forced and n != min(1, len(task.hits))):
        return Result(issue="search_rule")
    cost = 0
    for i, item in enumerate(steps):
        if (
            not isinstance(item, dict)
            or not {"code", "doc", "probability", "tokens"} <= item.keys()
        ):
            return Result(issue="step_fields")
        p, count = item["probability"], item["tokens"]
        if type(p) not in (float, int) or not 0 <= p <= 1:
            return Result(issue="probability")
        if type(count) is not int or count < 0:
            return Result(issue="tokens")
        if i < n:
            if item["code"] != "E" or item["doc"] != task.hits[i]:
                return Result(issue="hit_order")
            if forced:
                if p != 1 or count != 0:
                    return Result(issue="forced_search")
                continue
        elif item["code"] not in LETTERS or item["doc"] is not None:
            return Result(issue="answer")
        if not count:
            return Result(issue="tokens")
        cost += count
    choice = steps[-1]["code"]
    return Result(
        int(choice == task.gold),
        n,
        cost,
        task.support in task.hits[:n],
        choice in task.same_text,
    )


def evaluate_stage(path, tasks):
    raw = path.read_bytes()
    found = {}
    unreadable = extra = 0
    for line in raw.splitlines():
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            unreadable += 1
            continue
        if not isinstance(row, dict) or not string(row.get("id")):
            unreadable += 1
            continue
        tid = row["id"]
        if tid not in tasks:
            extra += 1
        elif tid in found:
            found[tid] = Result(issue="duplicate")
        else:
            found[tid] = score(tasks[tid], path.stem, row.get("steps"))
    rows = [found.get(tid, Result(issue="missing")) for tid in tasks]
    issues = Counter(r.issue for r in rows if r.issue)
    info = dict(
        invalid=sum(issues.values()),
        missing=issues["missing"],
        duplicates=issues["duplicate"],
        issues=dict(issues),
        extra=extra,
        unreadable=unreadable,
        predictions_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return rows, info


def metrics(rows):
    n = len(rows)
    correct = sum(r.correct for r in rows)
    searches = sum(r.searches for r in rows)
    return dict(
        total=n,
        correct=correct,
        accuracy=ratio(correct, n),
        searches=searches,
        searches_per_task=ratio(searches, n),
        support_read=sum(r.read for r in rows),
    )


def summarize(tasks, rows, info):
    tokens = sum(r.tokens for r in rows)
    overall = metrics(rows)
    groups = defaultdict(list)
    counts = [0, 0, 0]
    for task, result in zip(tasks.values(), rows, strict=True):
        groups[task.group].append(result)
        if result.issue is None:
            counts[result.searches] += 1
    return dict(
        **overall,
        **info,
        tokens=tokens,
        tokens_per_task=ratio(tokens, len(rows)),
        search_counts=counts,
        calls_per_correct=ratio(overall["searches"], overall["correct"]),
        extra_correct_by_text=sum(r.extra for r in rows),
        with_support=metrics(groups["top1"] + groups["top2"] + groups["miss"]),
        retrievable=metrics(groups["top1"] + groups["top2"]),
        by_support={
            g: metrics(groups[g]) for g in ("no_support", "miss", "top1", "top2")
        },
    )


def paired(tasks, groups, seed=SEED, resamples=RESAMPLES, references=REFERENCES):
    """Use identical cluster draws across systems and metrics. Denominators count questions."""
    clusters = defaultdict(list)
    for i, task in enumerate(tasks.values()):
        clusters[task.cluster].append(i)
    blocks = [clusters[key] for key in sorted(clusters)]
    sizes = [len(b) for b in blocks]
    n = len(blocks)
    settings = dict(
        unit="support_id_or_task", seed=seed, resamples=resamples, clusters=n
    )
    comparisons = {}
    vectors = []
    for ref in references:
        if ref not in groups:
            continue
        comparisons[ref] = {}
        for stage, rows in groups.items():
            if ref == stage:
                continue
            pairs = list(zip(rows, groups[ref], strict=True))
            wins = sum(a.correct > b.correct for a, b in pairs)
            losses = sum(a.correct < b.correct for a, b in pairs)
            entry = dict(wins=wins, losses=losses, ties=len(tasks) - wins - losses)
            comparisons[ref][stage] = entry
            for metric, field in (
                ("accuracy", "correct"),
                ("searches_per_task", "searches"),
            ):
                changes = [getattr(a, field) - getattr(b, field) for a, b in pairs]
                totals = [sum(changes[i] for i in block) for block in blocks]
                report = dict(delta=sum(totals) / len(tasks), lo=None, hi=None)
                entry[metric] = report
                if n > 1 and any(totals):
                    vectors.append((totals, [], report))
                elif n > 1:
                    report.update(lo=0.0, hi=0.0)
    if vectors:
        rng = random.Random(seed)
        for _ in range(resamples):
            draw = rng.choices(range(n), k=n)
            denom = sum(map(sizes.__getitem__, draw))
            for totals, values, _ in vectors:
                values.append(sum(map(totals.__getitem__, draw)) / denom)
        for _, values, report in vectors:
            values.sort()
            report.update(
                lo=values[math.ceil(0.025 * resamples) - 1],
                hi=values[math.ceil(0.975 * resamples) - 1],
            )
    return comparisons, settings


def check_input(run, split, data, count):
    """Verify optional provenance files emitted by sciq_train.predict."""
    source = run / "input.json"
    if source.exists():
        metadata = json.loads(source.read_bytes())
        raw = [json.loads(line) for line in data.splitlines()]
        normalized = json.dumps(
            raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        if (
            metadata.get("split") != split
            or metadata.get("digest") != hashlib.sha256(normalized).hexdigest()
        ):
            raise ValueError("input.json does not match the selected dataset")
    complete = run / "complete.json"
    if complete.exists():
        metadata = json.loads(complete.read_bytes())
        if metadata.get("split") != split or metadata.get("count") != count:
            raise ValueError("complete.json does not match the selected dataset")


def evaluate(ready, run, split="test"):
    if split not in ("test", "valid"):
        raise ValueError("Use valid or test")
    out = Path(run) / "eval"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    data = (Path(ready) / f"{split}.jsonl").read_bytes()
    tasks = load_tasks(data)
    check_input(Path(run), split, data, len(tasks))
    locations = {
        p.stem: p for p in (Path(run) / "predictions").glob("*.jsonl") if p.is_file()
    }
    if not locations:
        raise FileNotFoundError("No predictions")
    order = [s for s in ORDER if s in locations] + sorted(set(locations) - set(ORDER))
    stages, groups = {}, {}
    for name in order:
        rows, info = evaluate_stage(locations[name], tasks)
        groups[name] = rows
        stages[name] = summarize(tasks, rows, info)
    comparisons, bootstrap = paired(tasks, groups)
    support = Counter(t.group for t in tasks.values())
    labeled = len(tasks) - support["no_support"]
    summary = dict(
        split=split,
        total=len(tasks),
        data_sha256=hashlib.sha256(data).hexdigest(),
        duplicate_options=dict(
            any=sum(t.duplicates for t in tasks.values()),
            gold=sum(bool(t.same_text) for t in tasks.values()),
        ),
        support=dict(
            labeled=labeled,
            no_support=support["no_support"],
            miss=support["miss"],
            top1=support["top1"],
            top2=support["top2"],
            recall_at_1=ratio(support["top1"], labeled),
            recall_at_2=ratio(support["top1"] + support["top2"], labeled),
        ),
        stage_order=order,
        stages=stages,
        paired=comparisons,
        bootstrap=bootstrap,
    )
    content = json.dumps(summary, allow_nan=False, indent=2)
    out.mkdir()
    with (out / "summary.json").open("x", encoding="utf8") as f:
        print(content, file=f)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ready", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", choices=("test", "valid"), default="test")
    args = parser.parse_args()
    result = evaluate(args.ready, args.run, args.split)
    for stage, stats in result["stages"].items():
        print(
            stage,
            stats["correct"],
            "/",
            stats["total"],
            "searches",
            stats["searches"],
            "invalid",
            stats["invalid"],
            "extra",
            stats["extra"],
            "unreadable",
            stats["unreadable"],
        )
