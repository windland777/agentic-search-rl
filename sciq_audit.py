"""Audit a completed SciQ training run without loading model weights or using the GPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

from sciq_policy import ANSWERS, READ, teacher


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_jsonl(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def group_advantages(group):
    values = [r["outcome"] + r["search_cost"] for r in group]
    if len(values) < 2 or min(values) == max(values):
        return [0.0] * len(group)
    mu = statistics.mean(values)
    sd = statistics.stdev(values)
    return [(x - mu) / (sd + 1e-6) for x in values]


def verify_actions(row, record, *, cost=None):
    steps = record["steps"]
    count = len(steps) - 1
    check(record["id"] == row["id"], "Changed question order")
    check(0 <= count <= min(len(row["hits"]), 2), "Invalid search count")
    answer = steps[-1]["code"]
    check(
        answer in tuple(ANSWERS) and all(s["code"] == READ for s in steps[:-1]),
        "Invalid sequence",
    )
    if cost is None:
        predictions = record["predictions"]
        check(
            1 <= len(predictions) <= 3
            and all(a in tuple(ANSWERS) and 0 <= p <= 1 for a, p in predictions),
            "Invalid forced prediction",
        )
        check(
            count == teacher(predictions, row["gold"]) and answer == row["gold"],
            "Wrong supervision",
        )
    else:
        for j, step in enumerate(steps):
            expected = row["hits"][j]["id"] if j < count else None
            check(step["doc"] == expected, "Wrong retrieval order")
            check(
                math.isfinite(step["old_logp"]) and step["old_logp"] <= 0,
                "Invalid sampling logp",
            )
        check(
            record["outcome"] == (1 if answer == row["gold"] else -1), "Wrong outcome"
        )
        check(record["search_cost"] == -count * cost, "Wrong search cost")
    return count


def verify_mask(step, prompt, token):
    n = len(prompt)
    check(
        step["response_mask"] == [0] * n + [1] and step["span"] == [n, n + 1],
        "Response boundary mismatch",
    )
    check(step["token_id"] == token, "Token mismatch")
    check(
        step["prompt_sha256"]
        == hashlib.sha256(
            json.dumps(prompt, separators=(",", ":")).encode()
        ).hexdigest(),
        "Different context",
    )


def audit(data, run, control=None):
    from sciq_train import Reader, digest
    from qwen_lab import MODEL, AutoTokenizer

    class TokenizerOnly(Reader):
        def __init__(self):
            self.tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

    reader = TokenizerOnly()
    letters = {
        c: reader.tok.encode(c, add_special_tokens=False) for c in ANSWERS + READ
    }
    check(all(len(ids) == 1 for ids in letters.values()), "Non-unit letter")
    rows = read_jsonl(data / "train.jsonl")
    cfg = json.loads((run / "config.json").read_bytes())
    stats = json.loads((run / "training.json").read_bytes())
    check(
        not cfg["smoke"] and cfg["train_digest"] == digest(rows), "Wrong training data"
    )
    grpo = run/"grpo"
    if control is not None:
        profile = json.loads((control/"config.json").read_bytes())
        check(profile == dict(cfg, read_cost=0.0, sft_sha256=stats["sft"]["adapter_sha256"]),
              "Different cost control inputs")
        grpo = control
        stats["grpo"] = json.loads((control/"done.json").read_bytes())
        cfg = profile
    for stage in ("sft", "grpo"):
        weights = (grpo if stage == "grpo" else run / stage) / "adapter/adapter_model.safetensors"
        check(
            hashlib.sha256(weights.read_bytes()).hexdigest()
            == stats[stage]["adapter_sha256"],
            "Different checkpoint",
        )
    prompts = [[reader.encode(s) for s in reader.states(row)] for row in rows]

    def masks(i, steps):
        for j, step in enumerate(steps):
            verify_mask(step, prompts[i][j], letters[step["code"]][0])

    supervised = read_jsonl(run / "sft/teachers.jsonl")
    counts = [0, 0, 0]
    for i, (r, rec) in enumerate(zip(rows, supervised, strict=True)):
        depth = verify_actions(r, rec)
        counts[depth] += 1
        masks(i, rec["steps"])
    check(counts == stats["sft"]["teacher_reads"], "Different SFT distribution")
    sft_actions = sum(len(rec["steps"]) for rec in supervised)
    check(sft_actions == stats["sft"]["actions"], "Different SFT actions")
    sampled = read_jsonl(grpo / "samples.jsonl")
    ids = list(range(len(rows)))
    random.Random(cfg["seed"] + 1).shuffle(ids)
    ids = ids[: cfg["rl_count"]]
    size = cfg["group"]
    check(len(sampled) == len(ids) * size, "Missing RL samples")
    counts = [0, 0, 0]
    informative = variable_answers = cost_only = 0
    updates = set()
    for j, i in enumerate(ids):
        group = sampled[j * size : (j + 1) * size]
        batch = j // cfg["rl_batch"]
        for k, rec in enumerate(group):
            check((rec["batch"], rec["sample"]) == (batch, k), "Wrong sample or group")
            depth = verify_actions(rows[i], rec, cost=cfg["read_cost"])
            counts[depth] += 1
            masks(i, rec["steps"])
        advantages = group_advantages(group)
        for rec, a in zip(group, advantages, strict=True):
            check(
                all(abs(s["advantage"] - a) < 1e-5 for s in rec["steps"]),
                "Different broadcast credit",
            )
        if any(advantages):
            informative += 1
            updates.add(batch)
            if len({r["outcome"] for r in group}) > 1:
                variable_answers += 1
            else:
                cost_only += 1
    actions = sum(len(r["steps"]) for r in sampled)
    check(
        actions == stats["grpo"]["actions"]
        and informative == stats["grpo"]["signal_groups"]
        and len(updates) * cfg["updates"] == stats["grpo"]["updates"],
        "Different optimization schedule",
    )
    return dict(
        ok=True,
        supervised=len(rows),
        sft_actions=sft_actions,
        groups=len(ids),
        sampled=len(sampled),
        rl_actions=actions,
        variable_outcome_groups=variable_answers,
        only_cost_varies=cost_only,
        no_signal=len(ids) - informative,
        reads_distribution=counts,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--control", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.data, args.run, args.control), indent=2))
