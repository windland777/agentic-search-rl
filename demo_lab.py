"""Build a self-contained, offline replay of an independently scored search run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from corpus_lab import make_split
from eval_lab import STAGES, evaluate_stage, summarize

TEMPLATE = Path(__file__).resolve().parent / "docs" / "search.template.html"
ACTIONS = {"search", "open_document", "verify", "clarify", "answer", "abstain"}
STOP = {
    "answer",
    "abstain",
    "budget",
    "format_error",
    "model_timeout",
    "model_error",
    "missing",
}
METRICS = """
total correct answered wrong abstained failures accuracy coverage answered_accuracy
calls searches duplicate asked effective false_questions recovered timeouts
duplicate_rate calls_per_task calls_per_correct false_question_rate
supported support_rate appropriate_abstentions unanswerable timeout_tasks
""".split()


def read_rows(path, *, predictions=False):
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                try:
                    yield json.loads(line)
                except (ValueError, RecursionError):
                    if not predictions:
                        raise


def safe_number(value):
    if value is not None and not isinstance(value, (float, int)):
        raise ValueError("Expected a numeric metric")
    return value


def safe_str(value):
    # Only export short labels and identifiers, never exception text or raw messages.
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_. -]{1,80}", value):
        return value
    return None


def compact_turn(turn):
    action = turn["action"]
    arg, result = turn["parameters"], turn["return"]
    if action not in ACTIONS:
        raise ValueError("Unexpected tool")
    params, observation = {}, {}
    if action == "search":
        params["query"] = safe_str(arg["query"])
        if not turn.get("tool_error"):
            observation["hits"] = [
                {key: safe_str(hit[key]) for key in ("id", "topic")}
                for hit in result.get("hits", [])
            ]
    if action == "open_document":
        params["ids"] = [safe_str(key) for key in arg["ids"]]
        for key, record in result.items():
            if (doc_id := safe_str(key)) is not None:
                observation[doc_id] = {
                    k: safe_str(record[k])
                    for k in ("topic", "capacity", "related")
                    if k in record
                }
    if action == "clarify":
        params["attribute"] = safe_str(arg["attribute"])
        observation["region"] = safe_str(result.get("region"))
    if action == "verify":
        observation["status"] = safe_str(result.get("status"))
        observation["values"] = [safe_str(v) for v in result.get("values", [])]
    if action == "answer":
        params["value"] = safe_str(arg["value"])
    error = turn.get("tool_error")
    compact = dict(
        action=action,
        parameters=params,
        result=observation,
        ids=[safe_str(doc_id) for doc_id in turn["evidence_ids"]],
        error="timeout" if error == "timeout" else "tool_error" if error else None,
        executed=bool(turn["executed"]),
        duplicate=bool(turn.get("redundant")),
    )
    if "letter" in turn:
        compact["letter"] = safe_str(turn["letter"])
        compact["probability"] = safe_number(turn["probability"])
    return compact


def compact_summary(raw, order):
    paired = {}
    for stage in order:
        stats = raw.get("paired", {}).get(stage, {})
        if stats and "accuracy" in stats:
            paired[stage] = {
                k: {x: safe_number(stats[k][x]) for x in ("delta", "lo", "hi")}
                for k in ("accuracy", "coverage", "calls_per_task", "searches_per_task")
            }
    # Pair with SFT separately. One all-abstaining policy would otherwise
    # reduce the shared coverage to zero for every strategy in the table.
    comparisons = {}
    for name, pair in raw.get("matched_to_sft", {}).items():
        if name in order:
            comparisons[name] = {
                "k": safe_number(pair["k"]),
                "risk": safe_number(pair["stages"][name]["risk"]),
                "reference": safe_number(pair["stages"]["sft"]["risk"]),
            }
    return dict(
        stages=order,
        split=raw["split"],
        n=raw["n"],
        clusters=raw["clusters"],
        metrics={
            stage: {k: safe_number(raw["stages"][stage][k]) for k in METRICS}
            for stage in order
        },
        paired=paired,
        comparisons=comparisons,
        resamples=safe_number((raw.get("bootstrap") or {}).get("resamples")),
    )


def collect(run):
    folder = run / "eval"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    docs, tasks, intents, gold = make_split(summary["split"])
    digest = sha256(
        json.dumps(
            docs, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()
    if (
        summary["corpus_sha256"] != digest
        or len(tasks) != summary["n"]
        or summary["clusters"] != len({t["cluster"] for t in tasks})
    ):
        raise ValueError("Evaluation and local split disagree")
    order = [key for key in STAGES if key in summary["stages"]]
    if not order or set(order) != set(summary["stages"]):
        raise ValueError("Unknown or missing strategy label")
    by_id = {t["id"]: t for t in tasks}
    scores = {}
    for row in read_rows(folder / "rows.jsonl"):
        key = row["stage"], row["id"]
        task = by_id[row["id"]]
        if (
            key in scores
            or row["stage"] not in order
            or row["gold"] != gold[row["id"]]
            or any(row[k] != task[k] for k in ("split", "kind", "cluster", "question"))
        ):
            raise ValueError("Score ID, split or label mismatch")
        scores[key] = row

    if len(scores) != len(tasks) * len(order):
        raise ValueError("Missing score rows")
    result = compact_summary(summary, order)
    result["tasks"] = [
        dict(
            id=t["id"],
            question=t["question"],
            kind=t["kind"],
            region=intents[t["id"]].get("region"),
            gold=gold[t["id"]],
        )
        for t in tasks
    ]
    result["rows"] = {}
    for stage in order:
        records = {}
        path = run / "predictions" / (stage + ".jsonl")
        scored, _ = evaluate_stage(path, docs, tasks, intents, gold)
        if summarize(scored) != summary["stages"][stage] or any(
            r != scores[stage, r["id"]] for r in scored
        ):
            raise ValueError("Predictions and saved metrics disagree")
        for raw in read_rows(path, predictions=True):
            if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
                continue
            if raw["id"] in by_id and not scores[stage, raw["id"]]["issue"]:
                if raw["id"] in records:
                    raise ValueError("Duplicate replay")
                records[raw["id"]] = raw["turns"]
        rows = []
        for task in tasks:
            tid = task["id"]
            r = scores[stage, tid]
            stop = r["stop"]
            turns = []
            if not r["issue"]:
                raw = records[tid]
                if not raw or stop != raw[-1]["stop_reason"]:
                    raise ValueError("Score vs prediction mismatch")
                if r["answered"] and r["value"] != raw[-1]["parameters"]["value"]:
                    raise ValueError("Logged answer changed")
                turns = [
                    compact_turn(x)
                    for x in raw
                    if x["stop_reason"] != "format_error" and x["action"] in ACTIONS
                ]
            rows.append(
                dict(
                    stop=stop if stop in STOP else "invalid",
                    value=safe_str(r["value"]),
                    correct=int(r["correct"]),
                    answered=int(r["answered"]),
                    appropriate=bool(r["appropriate_abstention"]),
                    supported=bool(r["supported"]),
                    calls=int(r["calls"]),
                    searches=int(r["searches"]),
                    recovered=bool(r["recovered"]),
                    issue=bool(r["issue"]),
                    tokens=safe_number(r["tokens"]),
                    turns=turns,
                )
            )
        result["rows"][stage] = rows
    return result


def write_demo(payload, destination):
    template = TEMPLATE.read_text(encoding="utf8")
    if template.count("__SEARCH_RESULTS__") != 1:
        raise ValueError("Unexpected page template")
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    encoded = (
        encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    )
    with destination.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(template.replace("__SEARCH_RESULTS__", encoded))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = collect(args.run)
    write_demo(data, args.output)
    print(args.output, data["split"], len(data["tasks"]), len(data["stages"]))
