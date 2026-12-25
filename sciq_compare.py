"""Cost diagnostic on recorded policies. A validation-only cutoff is frozen before test."""

import argparse
import json
from pathlib import Path

from sciq_review import load_cases


def select_cutoff(rows, trace):
    """Choose among 101 confidence cutoffs on validation only, with a 25% read budget."""
    if not rows:
        raise ValueError("No calibration data")
    candidates = []
    for pct in range(101):
        t = pct / 100
        out = simulate(rows, trace, t)
        n = out["searches"]
        if n * 4 <= len(rows):
            candidates.append((out["correct"], -n, -pct))
    return -max(candidates)[2] / 100


def simulate(rows, trace, cutoff):
    closed, top = trace["base_closed"], trace["base_top1"]
    calls = correct = wins = losses = 0
    for row in rows:
        i = row["id"]
        first = closed[i][-1]
        read = first["probability"] < cutoff and len(top[i]) == 2
        final = top[i][-1] if read else first
        calls += read
        ok = final["code"] == row["gold"]
        start = first["code"] == row["gold"]
        correct += ok
        wins += ok and not start
        losses += start and not ok
    return dict(
        total=len(rows), correct=correct, searches=calls, wins=wins, losses=losses
    )


def save(out, report):
    with out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(report)


def calibrate(data, valid, output):
    summary = json.loads((valid / "eval/summary.json").read_bytes())
    if summary["split"] != "valid":
        raise ValueError("Validation predictions required")
    rows, _, trace = load_cases(data, valid)
    threshold = select_cutoff(rows, trace)
    save(
        output,
        dict(
            threshold=threshold,
            budget=0.25,
            valid_sha256=summary["data_sha256"],
            valid=simulate(rows, trace, threshold),
        ),
    )


def change(rows, first, second):
    wins = losses = changed = 0
    for r in rows:
        a, b = first[r["id"]][-1]["code"], second[r["id"]][-1]["code"]
        changed += a != b
        wins += a != r["gold"] and b == r["gold"]
        losses += a == r["gold"] and b != r["gold"]
    return dict(changed=changed, wins=wins, losses=losses)


def check_unseen(stage, before, after):
    if before.keys() != after.keys():
        raise ValueError("Different question IDs")
    if stage.endswith("_closed") and before != after:
        raise ValueError("Closed-book policy changed with corpus")
    if stage.endswith("_agent"):
        # An E action records the returned document ID, which can vary.
        for tid in before:
            a, b = before[tid][0], after[tid][0]
            if any(a[k] != b[k] for k in ("code", "probability", "tokens")):
                raise ValueError("First decision depends on unseen documents")


def compare(data, strict, run, calibration, output):
    frozen = json.loads(calibration.read_bytes())
    valid = json.loads((run / "valid/eval/summary.json").read_bytes())
    if frozen["valid_sha256"] != valid["data_sha256"]:
        raise ValueError("Mismatched validation run")
    rows, _, normal = load_cases(data, run / "test")
    other, _, alt = load_cases(strict, run / "strict")
    if [{k: v for k, v in row.items() if k != "hits"} for row in rows] != [
        {k: v for k, v in row.items() if k != "hits"} for row in other
    ]:
        raise ValueError("Mismatched test data")
    if set(normal) != set(alt):
        raise ValueError("Strategies differ")
    pool = {}
    for stage, before in normal.items():
        after = alt[stage]
        check_unseen(stage, before, after)
        pool[stage] = change(rows, before, after)
    results = {"calibration": frozen, "from_combined_to_train_only": pool}
    for label, trace in (("test", normal), ("strict", alt)):
        stats = {"gate": simulate(rows, trace, frozen["threshold"])}
        for model in ("base", "sft", "grpo"):
            closed = trace[model + "_closed"]
            stats[model + "_closed_to_top1"] = change(
                rows, closed, trace[model + "_top1"]
            )
            if model + "_agent" in trace:
                stats[model + "_closed_to_agent"] = change(
                    rows, closed, trace[model + "_agent"]
                )
        results[label] = stats
    save(output, results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["calibrate", "compare"])
    cli.add_argument("run", type=Path)
    cli.add_argument("--data", type=Path, default=Path("runs/sciq-ready"))
    cli.add_argument("--strict", type=Path, default=Path("runs/sciq-strict"))
    opts = cli.parse_args()
    cutoff = opts.run / "cutoff.json"
    if opts.stage == "calibrate":
        calibrate(opts.data, opts.run / "valid", cutoff)
    else:
        compare(opts.data, opts.strict, opts.run, cutoff, opts.run / "comparison.json")
