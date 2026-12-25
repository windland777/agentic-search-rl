"""Play catalog cases live. Rule mode only requires the Python standard library."""

import argparse
from pathlib import Path
from corpus_lab import make_split
from policy_lab import predict

RULES = ("fixed", "dynamic", "full")
MODELS = ("base", "sft", "grpo_terminal", "grpo_sum", "grpo_turn")


def play(stage, cases, root):
    docs, tasks, intents, gold = make_split("test")
    if not cases or any(n < 1 or n > len(tasks) for n in cases):
        raise ValueError(f"Choose a test case from 1 to {len(tasks)}")
    model = None
    if stage in MODELS:
        from qwen_lab import Qwen

        model = Qwen()
        if stage != "base":
            model.restore(root / stage / "adapter")
    for n in cases:
        t = tasks[n - 1]
        print(f"\n#{n:02d} · {stage} · {t['question']}")
        record = next(predict(stage, docs, [t], intents, model))
        for step in record["turns"]:
            event = step["tool_error"] or step["return"] or step["stop_reason"]
            label = f"{step['letter']} ({step['probability']:.2%})" if model else "rule"
            print(f"  {label}  {step['action']} {step['parameters']} -> {event}")
        print("  Reference after stop:", gold[t["id"]] or "no unique answer")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*RULES, *MODELS), nargs="?", default="full")
    cli.add_argument("cases", type=int, nargs="*", default=[7, 11, 22])
    cli.add_argument("--root", type=Path, default=Path("runs/qwen-01"))
    args = cli.parse_args()
    play(args.stage, args.cases, args.root)
