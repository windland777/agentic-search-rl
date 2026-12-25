"""Standard-library-only recomputation of paired SciQ metrics and OPD logs."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from sciq_eval import load_tasks, check_input, evaluate_stage, metrics, ratio, paired

ARMS = ("base", "sft", "grpo", "free", "opd", "step")
OLD = Path("runs/sciq-02")


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def check_probs(record):
    k = len(record["allowed"])
    require(
        record["allowed"] in ("ABCD", "ABCDE") and record["code"] in record["allowed"],
        "menu",
    )
    for side in ("student", "teacher"):
        probs, lp = record[side + "_p"], record[side + "_logp"]
        require(
            len(probs) == len(lp) == 5 and abs(sum(probs) - 1) < 2e-6,
            "probability mass",
        )
        require(
            all(
                math.isfinite(v) and v <= 0 and abs(math.exp(v) - p) < 1e-7
                for p, v in zip(probs, lp)
            ),
            "logp",
        )
        require(all(p == 0 for p in probs[k:]), "illegal action")
    kl = sum(
        p * (a - b)
        for p, a, b in zip(
            record["student_p"], record["student_logp"], record["teacher_logp"]
        )
    )
    require(kl >= -1e-5 and abs(record["kl"] - kl) < 2e-5, "reverse KL")


def audit(folder, train):
    cfg, done = read(folder / "config.json"), read(folder / "done.json")
    acts, updates = rows(folder / "actions.jsonl"), rows(folder / "updates.jsonl")
    require(
        hashlib.sha256(
            (folder / "adapter/adapter_model.safetensors").read_bytes()
        ).hexdigest()
        == done["adapter_sha256"]
        != cfg["sft_sha256"]
        and done["l2_change"] > 0,
        "weights",
    )
    require(len(acts) == done["actions"] and len(updates) == done["updates"], "lengths")
    ordered = list(train)
    random.Random(cfg["seed"] + 1).shuffle(ordered)
    limit, batch = done["questions"], cfg["profile"]["batch"]
    ix = 0
    for i, u in enumerate(updates):
        part = acts[ix : ix + u["actions"]]
        ix += len(part)
        active = ordered[i * batch : min((i + 1) * batch, limit)]
        require(len(active) == u["tasks"] and i == u["batch"], "batch size")
        pos = 0
        for depth, w in enumerate(done["weights"]):
            next_ids = []
            for tid in active:
                a = part[pos]
                pos += 1
                require(
                    a["batch"] == i
                    and a["id"] == tid
                    and a["depth"] == depth
                    and a["weight"] == w,
                    "path",
                )
                require(
                    a["allowed"]
                    == ("ABCDE" if depth < len(train[tid].hits) else "ABCD"),
                    "budget",
                )
                check_probs(a)
                if a["code"] == "E":
                    next_ids.append(tid)
            active = next_ids
        require(
            not active and pos == len(part) and len(part) - u["tasks"] == u["reads"],
            "termination",
        )
        loss = sum(x["kl"] * x["weight"] for x in part) / sum(x["weight"] for x in part)
        require(
            abs(loss - u["loss"]) < 1e-6 and math.isfinite(u["grad_norm"]), "batch loss"
        )
    require(
        ix == len(acts) and sum(a["depth"] == 0 for a in acts) == limit,
        "unconsumed states",
    )
    return dict(
        **done,
        by_depth=dict(Counter(str(a["depth"]) for a in acts)),
        min_grad=min(x["grad_norm"] for x in updates),
        max_grad=max(x["grad_norm"] for x in updates),
    )


def read_effects(agent, closed, top1):
    """At each actual read, force A-D just before/after. Don't count unvisited reads."""
    effects = []
    for x, c, f in zip(agent, closed, top1, strict=True):
        if x.searches:
            effects.append(f.correct - c.correct)
        if x.searches == 2:
            effects.append(x.correct - f.correct)
        if x.searches <= 1:
            require(
                x.correct == (f.correct if x.searches else c.correct),
                "Greedy/fixed mismatch",
            )
    return dict(
        reads_correcting=effects.count(1),
        reads_harming=effects.count(-1),
        ineffective_read_rate=ratio(len(effects) - effects.count(1), len(effects)),
    )


def score_pool(out, pool):
    split = "valid" if pool == "valid" else "test"
    data = (
        Path("runs/sciq-strict" if pool == "strict" else "runs/sciq-ready")
        / f"{split}.jsonl"
    ).read_bytes()
    tasks = load_tasks(data)
    for source in (out / pool, OLD / pool):
        check_input(source, split, data, len(tasks))
    groups, result = {}, {}
    for arm in ARMS:
        folder = OLD / pool / "predictions" if arm in ("sft", "grpo") else out / pool
        scored = {}
        hashes = {}
        for rule in ("closed", "top1", "agent"):
            values, info = evaluate_stage(folder / f"{arm}_{rule}.jsonl", tasks)
            require(
                not any(info[k] for k in ("invalid", "extra", "unreadable")),
                "Invalid action records",
            )
            scored[rule] = values
            hashes[rule] = info["predictions_sha256"]
        a = groups[arm + "_agent"] = scored["agent"]
        c, f = scored["closed"], scored["top1"]
        if arm == "base":
            for rule in ("closed", "top1"):
                old, _ = evaluate_stage(
                    OLD / pool / "predictions" / f"base_{rule}.jsonl", tasks
                )
                require(old == scored[rule], "Base changed across runs")
        # Actual corrections versus each model's own A-D decision at depth zero.
        with_read = [(x, y) for x, y in zip(a, c) if x.searches]
        gain = sum(x.correct > y.correct for x, y in with_read)
        harm = sum(x.correct < y.correct for x, y in with_read)
        missed = sum(
            not x.searches and z.correct > y.correct for x, y, z in zip(a, c, f)
        )
        known = sum(
            x.searches for x, t in zip(a, tasks.values()) if t.support is not None
        )
        m = metrics(a)
        result[arm] = dict(
            **m,
            **read_effects(a, c, f),
            mean_steps=1 + m["searches_per_task"],
            tasks_read=len(with_read),
            closed_correct=sum(x.correct for x in c),
            top1_correct=sum(x.correct for x in f),
            corrected=gain,
            harmed=harm,
            skipped_possible_top1_corrections=missed,
            no_correction_rate=ratio(len(with_read) - gain, len(with_read)),
            labeled_reads=known,
            support_miss_rate=ratio(known - m["support_read"], known),
            prediction_hashes=hashes,
        )
    comparisons, boot = paired(
        tasks, groups, references=("sft_agent", "grpo_agent", "opd_agent")
    )
    return dict(arms=result, paired=comparisons, bootstrap=boot)


def compile_results(root, out):
    train = load_tasks(Path("runs/sciq-ready/train.jsonl").read_bytes())
    online = {
        k: audit(root / name, train)
        for k, name in (("opd", "opd-full"), ("step", "opd-step"))
    }
    frozen = read(out / "adapters.json")
    training = {
        **read(OLD / "training.json"),
        **online,
        "free": read(root / "cost-zero/done.json"),
    }
    for name, r in training.items():
        require(r["adapter_sha256"] == frozen[name], "Incompatible adapter")
    distance = read(out / "distance.json")
    for arm in ARMS:
        ds = rows(out / f"valid_{arm}.jsonl")
        valid = rows(Path("runs/sciq-ready/valid.jsonl"))
        require(
            [r["id"] for r in ds] == [r["id"] for r in valid[: distance[arm]["n"]]],
            "valid sample",
        )
        if arm == "base":
            teacher_ref = [r["teacher"] for r in ds]
        require(
            teacher_ref == [r["teacher"] for r in ds],
            "Different validation teacher probabilities",
        )
        for row in ds:
            kl = sum(
                math.exp(a) * (a - b)
                for a, b in zip(row["student"], row["teacher"], strict=True)
            )
            require(abs(kl - row["kl"]) < 2e-5, "validation KL")
        require(
            abs(sum(r["kl"] for r in ds) / len(ds) - distance[arm]["kl"]) < 1e-6,
            "mean KL",
        )
    return dict(
        training=training,
        validation_probe=distance,
        pools={k: score_pool(out, k) for k in ("valid", "test", "strict")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    report = compile_results(args.root, args.output)
    if args.save:
        with (args.output / "report.json").open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    else:
        require(
            read(args.output / "report.json") == report, "Different from saved report"
        )
    for pool, group in report["pools"].items():
        print(
            pool, [(k, x["correct"], x["searches"]) for k, x in group["arms"].items()]
        )
