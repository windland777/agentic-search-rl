"""Replay one local SciQ decision from a scored run. Does not load weights."""

import argparse
import hashlib
import json
from pathlib import Path

from sciq_eval import load_tasks, score


def checked(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Re-run evaluation before browsing changed file {path}")
    return data


def load_cases(dataset, run):
    summary = json.loads((run / "eval/summary.json").read_bytes())
    data = checked(dataset / (summary["split"] + ".jsonl"), summary["data_sha256"])
    tasks = load_tasks(data)
    raw = list(map(json.loads, data.splitlines()))
    traces = {}
    for stage, meta in summary["stages"].items():
        if stage not in [
            a + "_" + b
            for a in ("sft", "base", "grpo")
            for b in ("closed", "agent", "top1")
        ]:
            raise ValueError("Unexpected stage")
        lines = checked(
            run / "predictions" / (stage + ".jsonl"), meta["predictions_sha256"]
        )
        records = list(map(json.loads, lines.splitlines()))
        traces[stage] = {r["id"]: r["steps"] for r in records}
        if len(tasks) != len(records) or set(traces[stage]) != set(tasks):
            raise ValueError("Invalid coverage")
    return raw, tasks, traces


def choose(rows, traces, case, event):
    if case is not None:
        if not 1 <= case <= len(rows):
            raise ValueError(f"Expected 1 through {len(rows)}")
        return case
    for i, row in enumerate(rows, 1):
        tid = row["id"]

        def correct(s):
            return traces[s][tid][-1]["code"] == row["gold"]

        if event == "changed" and correct("sft_agent") != correct("grpo_agent"):
            return i
        if event == "searched" and len(traces["grpo_agent"][tid]) > 1:
            return i
        if event == "helped" and not correct("base_closed") and correct("base_top1"):
            return i
        if event == "hurt" and correct("base_closed") and not correct("base_top1"):
            return i
    raise ValueError("No matching test case in this run")


def replay(dataset, run, case=None, event="helped"):
    rows, tasks, traces = load_cases(dataset, run)
    i = choose(rows, traces, case, event)
    row = rows[i - 1]
    tid = row["id"]
    print(f"SciQ #{i}    {row['question']}")
    print(
        "    ".join(
            f"{code}. {answer}"
            for code, answer in zip("ABCD", row["options"], strict=True)
        )
    )
    print()
    for stage, trace in traces.items():
        steps = trace[tid]
        result = score(tasks[tid], stage, steps)
        if result.issue:
            raise ValueError(result.issue)
        sequence = [
            f"read #{d + 1}" if x["code"] == "E" else x["code"]
            for d, x in enumerate(steps)
        ]
        print(
            f"{stage:15} {' -> '.join(sequence):28} {'correct' if result.correct else 'wrong'}"
        )
    print("\nReference:", row["gold"])
    print("Retrieval candidates (source previews, not all shown to every policy):")
    for j, hit in enumerate(row["hits"], 1):
        tag = " [annotated source]" if hit["id"] == row["support_id"] else ""
        print(f"  #{j} {hit['id']}{tag}  {hit['text'][:170]}")
    print(
        "Source: Welbl, Liu and Gardner (2017), SciQ, CC BY-NC 3.0. Choices reordered."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, nargs="?", default=Path("runs/sciq-02/test"))
    p.add_argument("--data", type=Path, default=Path("runs/sciq-ready"))
    select = p.add_mutually_exclusive_group()
    select.add_argument("--case", type=int)
    select.add_argument(
        "--event", choices=("helped", "hurt", "searched", "changed"), default="helped"
    )
    a = p.parse_args()
    replay(a.data, a.run, a.case, a.event)
