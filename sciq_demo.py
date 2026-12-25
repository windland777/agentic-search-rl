"""Build a standalone Chinese SciQ comparison from aggregate evaluation metrics."""

import argparse
import json
import math
from pathlib import Path
import re

TEMPLATE = Path(__file__).with_name("docs") / "sciq.template.html"
ORDER = tuple(
    f"{model}_{mode}"
    for model in ("base", "sft", "grpo")
    for mode in ("closed", "top1", "agent")
)


def count(x):
    if type(x) is not int or x < 0:
        raise ValueError("Expected nonnegative count")
    return x


def check_rate(value, expected):
    if value is None and expected is None:
        return
    if (
        type(value) not in (float, int)
        or expected is None
        or not math.isclose(value, expected, abs_tol=1e-6)
    ):
        raise ValueError("Rate disagrees with aggregate counts")


def evidence_breakdown(groups, total, correct, searches):
    fields = ("total", "correct", "searches")
    result = []
    for key in ("top1", "top2", "miss", "no_support"):
        row = {field: count(groups[key][field]) for field in fields}
        if row["correct"] > row["total"] or row["searches"] > 2 * row["total"]:
            raise ValueError("Bad evidence group")
        result.append(row)
    if [sum(r[k] for r in result) for k in fields] != [total, correct, searches]:
        raise ValueError("Evidence groups disagree with scores")
    return result


def metrics(stage, total):
    correct, searches, errors = (
        count(stage[k]) for k in ("correct", "searches", "invalid")
    )
    bins = [count(v) for v in stage["search_counts"]]
    if (
        count(stage["total"]) != total
        or correct + errors > total
        or len(bins) != 3
        or sum(bins) + errors != total
        or bins[1] + 2 * bins[2] != searches
    ):
        raise ValueError("Inconsistent search distribution or scores")
    check_rate(stage["accuracy"], correct / total)
    check_rate(stage["searches_per_task"], searches / total)
    check_rate(stage["calls_per_correct"], searches / correct if correct else None)
    row = dict(correct=correct, searches=searches, invalid=errors, counts=bins)
    if "extra_correct_by_text" in stage:
        row["extra"] = count(stage["extra_correct_by_text"])
    if "support_read" in stage:
        row["support_read"] = count(stage["support_read"])
        if row["support_read"] > total:
            raise ValueError("Bad evidence count")
    if stage.get("by_support"):
        row["evidence"] = evidence_breakdown(
            stage["by_support"], total, correct, searches
        )
    return row


def pair_stats(pair, stage, reference, n):
    stats = {key: count(pair[key]) for key in ("wins", "losses", "ties")}
    if (
        sum(stats.values()) != n
        or stats["wins"] - stats["losses"] != stage["correct"] - reference["correct"]
    ):
        raise ValueError("Inconsistent paired counts")
    for key, source in (("accuracy", "correct"), ("searches_per_task", "searches")):
        record = pair[key]
        check_rate(record["delta"], (stage[source] - reference[source]) / n)
        bounds = [record["lo"], record["hi"]]
        if all(x is None for x in bounds):
            continue
        if (
            not all(type(x) in (int, float) and math.isfinite(x) for x in bounds)
            or bounds[0] > bounds[1]
        ):
            raise ValueError("Bad interval")
        stats[source] = bounds
    return stats


def collect(summary):
    """Export aggregate numbers only. No model paths, prompts or source texts."""
    groups = summary["stages"]
    total = count(summary.get("total", next(iter(groups.values()), {}).get("total")))
    split = summary.get("split", "test")
    if not total or split not in ("test", "dev", "valid", "validation", "train"):
        raise ValueError("Expected nonempty evaluation split")
    order = [key for key in ORDER if key in groups] + sorted(set(groups) - set(ORDER))
    if not order or not all(re.fullmatch(r"[a-z][a-z0-9_]{0,48}", s) for s in order):
        raise ValueError("Unexpected stage name")
    stages = {key: metrics(groups[key], total) for key in order}
    paired = {}
    for ref, candidates in summary.get("paired", {}).items():
        if ref in stages:
            paired[ref] = {
                s: pair_stats(x, stages[s], stages[ref], total)
                for s, x in candidates.items()
                if s in stages and s != ref
            }
    bootstrap = summary.get("bootstrap", {})
    support = summary.get("support", {})
    recall = None
    if all(k in support for k in ("labeled", "top1", "top2")):
        labeled, first, second = (
            count(support[k]) for k in ("labeled", "top1", "top2")
        )
        if first + second > labeled or labeled > total:
            raise ValueError("Bad retrieval summary")
        recall = dict(labeled=labeled, first=first, second=second)
    return dict(
        split=split,
        total=total,
        stages=stages,
        paired=paired,
        recall=recall,
        resamples=count(bootstrap.get("resamples", 0)),
        clusters=count(bootstrap.get("clusters", 0)),
    )


def check_pools(primary, strict):
    """Check comparable test aggregates. sciq_strict.py checks the raw task identity."""
    if (
        primary["split"] != "test"
        or strict["split"] != "test"
        or primary["total"] != strict["total"]
        or primary["stages"].keys() != strict["stages"].keys()
    ):
        raise ValueError("Expected the same test size and strategies for both pools")
    recall = strict["recall"]
    if (
        recall
        and primary["recall"]
        and recall["labeled"] != primary["recall"]["labeled"]
    ):
        raise ValueError("Test labels differ across pools")
    if recall and (recall["first"] or recall["second"]):
        raise ValueError("Unexpected test support in the training-only pool")
    for stage in strict["stages"].values():
        if stage.get("support_read") or any(
            row["total"] for row in stage.get("evidence", [])[:2]
        ):
            raise ValueError("Training-only stage includes test evidence")


def generate(source, destination, strict=None):
    data = collect(json.loads(source.read_text(encoding="utf8")))
    if strict is not None:
        training_only = collect(json.loads(strict.read_text(encoding="utf8")))
        check_pools(data, training_only)
        data["strict"] = training_only
    template = TEMPLATE.read_text(encoding="utf8")
    if template.count("__SCIQ_DATA__") != 1:
        raise ValueError("Unexpected HTML template")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    with destination.open("x", encoding="utf8", newline="\n") as file:
        file.write(template.replace("__SCIQ_DATA__", payload.replace("<", "\\u003c")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--strict", type=Path, help="Optional test summary with training documents only"
    )
    args = cli.parse_args()
    generate(args.summary, args.output, args.strict)
    print(args.output)
