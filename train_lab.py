"""Single-GPU local experiment. Each completed phase can be reused after interruption."""

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata as meta
import json
import math
from pathlib import Path
import random
import time

from corpus_lab import make_split
from policy_lab import examples, predict, rollouts, CODES
from qwen_lab import torch, Qwen, MODEL
from credit_lab import rewards, estimate, pg_loss, METHODS, CLIP, ALPHA, LOCAL_WEIGHT
from smoke_lab import demonstrations, supervised_step, update, write

SEED = 20261223
TEMP = 1.35
BETA = 0.02
GROUP = 4
PROMPTS = 4
TRAIN_LR = 6e-5
RL_LR = 8e-6
UPDATES = 2
MICRO = 12
SETTINGS = dict(
    seed=SEED,
    temperature=TEMP,
    kl_weight=BETA,
    group=GROUP,
    prompts=PROMPTS,
    updates_per_rollout=UPDATES,
    clip=CLIP,
    discount=ALPHA,
    local_weight=LOCAL_WEIGHT,
    sft_epochs=1,
    sft_lr=TRAIN_LR,
    sft_batch=16,
    rl_lr=RL_LR,
    rl_epochs=1,
    micro=MICRO,
    model=MODEL.name,
    lora=dict(rank=8, alpha=16, targets=["q_proj", "v_proj"]),
    budget=6,
    clarify_budget=1,
    context_limit=512,
)


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def lines(path, items):
    with path.open("x", encoding="utf8") as f:
        for row in items:
            print(
                json.dumps(
                    row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ),
                file=f,
            )


def delta(a, b):
    d = sum((v - b[k]).square().sum().item() for k, v in a.items()) ** 0.5
    if not math.isfinite(d) or d <= 0:
        raise RuntimeError("Adapter did not change")
    return d


def sample_log(model, step, action, bonus, advantage):
    prompt = model.encode(step["state"])
    i = CODES.index(step["letter"])
    return dict(
        code=step["letter"],
        menu=step["state"].allowed,
        action=action["action"],
        params=action["parameters"],
        error=action["tool_error"],
        redundant=action["redundant"],
        token_id=model.letters[i],
        span=[len(prompt), len(prompt) + 1],
        response_mask=[0] * len(prompt) + [1],
        prompt_sha256=digest(prompt),
        old_logp=step["old"][i],
        process=bonus,
        advantage=advantage,
    )


def collect(model, tasks, docs, intents, gold, method, round_id):
    batch = rollouts(model, tasks, docs, intents, group=GROUP, temperature=TEMP)
    groups, paths, outcomes, components = [], [], [], []
    for t, turns, steps in batch:
        outcome, parts = rewards(t["question"], turns, gold[t["id"]])
        groups.append(t["id"])
        paths.append([step["state"] for step in steps])
        outcomes.append(outcome)
        components.append(parts)
    process = [[sum(z.values()) for z in row] for row in components]
    advs = estimate(method, groups, paths, outcomes, process,
                    actions=[[s["letter"] for s in steps] for _, _, steps in batch])
    unique = defaultdict(list)
    records = []
    for i, (task, turns, steps) in enumerate(batch):
        item = dict(
            batch=round_id,
            id=task["id"],
            sample=i % GROUP,
            terminal_reward=outcomes[i],
            process_total=sum(process[i]),
            steps=[],
        )
        for action, step, bonus, adv in zip(
            turns, steps, components[i], advs[i], strict=True
        ):
            entry = sample_log(model, step, action, bonus, adv)
            unique[step["state"]].append((entry["code"], entry["old_logp"], adv))
            item["steps"].append(entry)
        records.append(item)
    return records, unique


@torch.no_grad()
def reference(model, states, ref):
    # Restore by value on the same parameter objects, preserving optimizer slots.
    current = model.weights()
    model.restore(ref)
    try:
        return torch.cat(
            [
                model.logprobs(states[i : i + model.micro], TEMP)
                for i in range(0, len(states), model.micro)
            ]
        )
    finally:
        model.restore(current)


def gradient(model, opt, unique, ref):
    # Reuse the forward of identical prefixes but count EVERY sampled action.
    states = list(unique)
    n = sum(map(len, unique.values()))
    results = []
    ref_dist = reference(model, states, ref)
    for _ in range(UPDATES):
        stat = dict(loss=0.0, kl=0.0, clipfrac=0.0)
        for i in range(0, len(states), model.micro):
            block = states[i : i + model.micro]
            values = [
                (j, CODES.index(k), lp, a)
                for j, state in enumerate(block)
                for k, lp, a in unique[state]
            ]
            idx, tgt, logp, adv = zip(*values, strict=True)
            pos = torch.tensor(idx, device="cuda")
            token = torch.tensor(tgt, device="cuda")
            old = torch.tensor(logp, device="cuda")[:, None]
            credit = torch.tensor(adv, device="cuda")[:, None]
            dist = model.logprobs(block, TEMP)
            now = dist[pos, token][:, None]
            # Each selected response is exactly one token long; prompt and
            # padding positions have already been removed.
            pg, clip, _ = pg_loss(now, old, credit, torch.ones_like(now))
            kl = (dist.exp() * (dist - ref_dist[i : i + len(block)])).sum(1)[pos].mean()
            fraction = len(values) / n
            loss = fraction * (pg + BETA * kl)
            loss.backward()
            stat["loss"] += float(loss.detach())
            stat["kl"] += float(kl.detach()) * fraction
            stat["clipfrac"] += float(clip) * fraction
        stat["norm"] = update(model, opt)
        results.append(stat)
    return results


def batches(items, size):
    data = list(items)
    random.Random(SEED).shuffle(data)
    for i in range(0, len(data), size):
        yield data[i : i + size]


def fit_sft(folder, model):
    actions, records, stats = demonstrations()
    write(folder / "selection.json", stats)
    write(folder / "alignment.json", model.alignment(*actions[3]))
    d, t, i, g = make_split("train")
    qs = {row["id"]: row["question"] for row in t}
    for row in records:
        for turn, (state, k) in zip(
            row["turns"], examples(qs[row["id"]], row["turns"]), strict=True
        ):
            prompt = model.encode(state)
            turn.update(
                code=k,
                span=[len(prompt), len(prompt) + 1],
                token_id=model.letters[CODES.index(k)],
                response_mask=[0] * len(prompt) + [1],
                prompt_sha256=digest(prompt),
            )
    lines(folder / "teachers.jsonl", records)
    opt = torch.optim.AdamW(model.params, lr=TRAIN_LR, weight_decay=0)
    steps = []
    for idx, batch in enumerate(batches(actions, SETTINGS["sft_batch"])):
        item = supervised_step(model, opt, batch)
        steps.append(item)
        if idx % 6 == 0:
            print("sft", idx + 1, item, flush=True)
    write(folder / "updates.json", steps)
    return dict(
        actions=len(actions),
        updates=len(steps),
        first_loss=steps[0]["loss"],
        last_loss=steps[-1]["loss"],
    )


def fit_rl(folder, model, method, ref, probe=False):
    docs, tasks, intents, gold = make_split("train")
    opt = torch.optim.AdamW(model.params, lr=RL_LR, weight_decay=0)
    steps = []
    varied = 0
    sampled = 0
    with (folder / "samples.jsonl").open("x", encoding="utf8") as stream:
        for idx, batch in enumerate(batches(tasks, PROMPTS)):
            records, unique = collect(model, batch, docs, intents, gold, method, idx)
            sampled += len(records)
            varied += sum(
                len({r["terminal_reward"] for r in records if r["id"] == t["id"]}) > 1
                for t in batch
            )
            for r in records:
                print(
                    json.dumps(r, allow_nan=False, separators=(",", ":")), file=stream
                )
            stream.flush()
            signal = any(abs(a) > 1e-7 for rows in unique.values() for k, lp, a in rows)
            updates = gradient(model, opt, unique, ref) if signal else []
            steps.append(
                dict(
                    batch=idx,
                    states=len(unique),
                    actions=sum(map(len, unique.values())),
                    updates=updates,
                )
            )
            if idx % 4 == 0:
                print(
                    method,
                    idx + 1,
                    sampled,
                    "varied",
                    varied,
                    "updates",
                    len(updates),
                    "peak GiB",
                    round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    flush=True,
                )
            if probe:
                break
    write(folder / "updates.json", steps)
    return dict(
        rollouts=sampled,
        variable_outcome_groups=varied,
        updates=sum(len(r["updates"]) for r in steps),
        actions=sum(r["actions"] for r in steps),
    )


def seed():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def versioned_settings():
    import importlib.util

    spec = importlib.util.find_spec("verl")
    root = Path(__file__).resolve().parent
    if meta.version("verl") != "0.6.0" or not Path(
        spec.origin
    ).resolve().is_relative_to(root / ".repro/train"):
        raise RuntimeError("Use the pinned project-local verl wheel under .repro/train")
    deps = {
        pkg: meta.version(pkg)
        for pkg in (
            "torch",
            "transformers",
            "peft",
            "accelerate",
            "safetensors",
            "numpy",
            "verl",
            "omegaconf",
            "tokenizers",
        )
    }
    return dict(
        **SETTINGS,
        libraries=deps,
        train_fingerprint=digest(make_split("train")),
        device=torch.cuda.get_device_name(),
        torch_cuda=torch.version.cuda,
    )


def train(root, resume=None, smoke=False):
    if resume is not None and smoke:
        raise ValueError("Cannot resume a smoke run")
    config = dict(**versioned_settings(), smoke=smoke)
    if resume is not None:
        saved = json.loads((resume / "config.json").read_text())
        if config != saved:
            raise ValueError("Run configuration changed")
    root.mkdir(parents=True, exist_ok=False)
    write(root / "config.json", config)
    seed()
    model = Qwen(micro=MICRO)
    report = {}
    if smoke:
        stats = fit_rl(root, model, "grpo_turn", model.weights(), probe=True)
        write(root / "probe.json", stats)
        print(stats)
        return
    for stage in ("sft", *METHODS):
        folder = root / stage
        if resume is not None and (resume / stage / "done.json").exists():
            import shutil

            shutil.copytree(resume / stage, folder)
            report[stage] = json.loads((folder / "done.json").read_text())
            print("Reusing completed stage", stage, flush=True)
            continue
        seed()
        if stage != "sft":
            model.restore(root / "sft" / "adapter")
        original = model.weights()
        before = dict(model.counters)
        folder.mkdir()
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        summary = (
            fit_sft(folder, model)
            if stage == "sft"
            else fit_rl(folder, model, stage, original)
        )
        model.save(folder / "adapter")
        model.restore(folder / "adapter")
        elapsed = time.monotonic() - tick
        tokens = model.counters["forward_tokens"] - before["forward_tokens"]
        summary.update(
            seconds=round(elapsed, 3),
            l2_change=delta(model.weights(), original),
            trainable=sum(p.numel() for p in model.params),
            forward_tokens=tokens,
            tokens_per_second=round(tokens / elapsed, 2),
            peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
            peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
        )
        print(stage, summary, flush=True)
        write(folder / "done.json", summary)
        report[stage] = summary
    write(root / "training.json", report)


def predict_all(root, run, split):
    config = json.loads((root / "config.json").read_text())
    if config["smoke"] or config != dict(**versioned_settings(), smoke=False):
        raise ValueError("Inconsistent experiment")
    data = make_split(split)
    docs, tasks, intents, _ = data
    out = run / "predictions"
    out.mkdir(exist_ok=False, parents=True)
    write(
        run / "settings.json",
        dict(
            split=split,
            temperature=0,
            checkpoint=root.name,
            config=config,
            inputs=digest([docs, tasks, intents]),
        ),
    )
    for stage in ("fixed", "dynamic", "full"):
        lines(out / f"{stage}.jsonl", predict(stage, docs, tasks, intents))
    seed()
    model = Qwen(micro=MICRO)
    runtime = {}
    for stage in ("base", "sft", *METHODS):
        if stage != "base":
            model.restore(root / stage / "adapter")
        t = time.monotonic()
        lines(out / f"{stage}.jsonl", predict(stage, docs, tasks, intents, model))
        runtime[stage] = round(time.monotonic() - t, 3)
        print(split, stage, runtime[stage], flush=True)
    write(run / "inference.json", runtime)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="mode", required=True)
    a = subs.add_parser("fit")
    a.add_argument("root", type=Path)
    a.add_argument("--resume", type=Path)
    a.add_argument("--smoke", action="store_true")
    b = subs.add_parser("predict")
    b.add_argument("root", type=Path)
    b.add_argument("run", type=Path)
    b.add_argument("--split", choices=["dev", "test"], required=True)
    args = p.parse_args()
    if args.mode == "fit":
        train(args.root, args.resume, args.smoke)
    else:
        predict_all(args.root, args.run, args.split)
