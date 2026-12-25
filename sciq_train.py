"""Single-card SciQ search policy training, using the existing Qwen LoRA + verl path."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

from credit_lab import estimate
from policy_lab import CODES
from qwen_lab import Qwen, torch
from sciq_data import load_rows
from sciq_policy import (
    READ,
    DOC_TOKENS,
    INSTRUCTION,
    observe,
    view,
    teacher,
    forced_answer,
    action_record,
    reward,
)
from smoke_lab import supervised_step, write
from train_lab import (
    seed,
    versioned_settings,
    delta,
    lines,
    digest,
    gradient,
    SEED,
    TEMP,
    BETA,
    GROUP,
    CLIP,
    UPDATES,
)

MICRO = 8
BATCH = 32
SFT_LR = 3e-5
RL_LR = 5e-6
RL_BATCH = 16
RL_COUNT = 1024
COST = 0.08
TARGET = 2048


class Reader(Qwen):
    instruction = INSTRUCTION

    def states(self, row):
        def truncate(text):
            ids = self.tok.encode(text, add_special_tokens=False)
            return (
                self.tok.decode(ids[:DOC_TOKENS], skip_special_tokens=True)
                if len(ids) > DOC_TOKENS
                else text
            )

        q = observe(row, truncate)
        return [view(q, i) for i in range(len(q.passages) + 1)]


def layout(reader, rows):
    result = [reader.states(row) for row in rows]
    lengths = [len(reader.encode(s)) for states in result for s in states]
    print(
        "tasks",
        len(rows),
        "states",
        len(lengths),
        "max_prompt",
        max(lengths),
        flush=True,
    )
    return result


def chunks(data, k):
    for i in range(0, len(data), k):
        yield data[i : i + k]


@torch.no_grad()
def score(reader, states):
    ordered = sorted(
        set(states), key=lambda s: (len(reader.encode(s)), s.text, s.allowed)
    )
    scores = {}
    for group in chunks(ordered, reader.micro):
        scores.update(zip(group, reader.logprobs(group).tolist(), strict=True))
    return scores


def boundary(reader, s, k):
    prompt = reader.encode(s)
    return dict(
        code=k,
        span=[len(prompt), len(prompt) + 1],
        token_id=reader.letters[CODES.index(k)],
        response_mask=[0] * len(prompt) + [1],
        prompt_sha256=digest(prompt),
    )


def distill(folder, reader, rows, states):
    # Only the training split is passed in. Use the original backbone for
    # counterfactual A-D predictions, with E masked before softmax.
    first = score(reader, [row[0] for row in states])
    print("closed teacher scored", len(first), flush=True)
    forced = [[forced_answer(first[ss[0]])] for ss in states]
    need = [
        j
        for j, (r, a) in enumerate(zip(rows, forced, strict=True))
        if a[0][0] != r["gold"] or a[0][1] < 0.9
    ]
    for d in [1, 2]:
        ids = [
            j
            for j in need
            if len(states[j]) > d and (d == 1 or forced[j][-1][0] != rows[j]["gold"])
        ]
        choices = score(reader, [states[j][d] for j in ids])
        for j in ids:
            forced[j].append(forced_answer(choices[states[j][d]]))
        print("teacher depth", d, "count", len(ids), flush=True)
    counts = Counter()
    actions = []
    examples = []
    for row, ss, a in zip(rows, states, forced, strict=True):
        d = teacher(a, row["gold"])
        counts[d] += 1
        path = list(zip(ss[: d + 1], READ * d + row["gold"], strict=True))
        actions.extend(path)
        examples.append(
            dict(
                id=row["id"],
                predictions=a,
                steps=[boundary(reader, s, k) for s, k in path],
            )
        )
    lines(folder / "teachers.jsonl", examples)
    print("teacher", counts, len(actions), flush=True)
    # Length-bucketed shuffled minibatches to avoid padding long contexts.
    rng = random.Random(SEED)
    rng.shuffle(actions)
    batches = list(
        chunks(sorted(actions, key=lambda x: len(reader.encode(x[0]))), BATCH)
    )
    rng.shuffle(batches)
    opt = torch.optim.AdamW(reader.params, lr=SFT_LR, weight_decay=0)
    updates = []
    for idx, batch in enumerate(batches):
        metrics = supervised_step(reader, opt, batch)
        updates.append(metrics)
        if idx % 10 == 0:
            print("sft", idx + 1, "/", len(batches), metrics, flush=True)
    write(folder / "updates.json", updates)
    return dict(
        questions=len(rows),
        actions=len(actions),
        teacher_reads=[counts[k] for k in range(3)],
        updates=len(updates),
        mean_loss=sum(u["loss"] for u in updates) / len(updates),
    )


def sample_groups(reader, rows, states, ids, batch, read_cost=COST):
    active = [j for j in ids for _ in range(GROUP)]
    paths = [[] for _ in active]
    pending = list(range(len(active)))
    for d in range(3):
        if not pending:
            break
        obs = [states[active[i]][d] for i in pending]
        steps = reader.sample(obs, TEMP)
        waiting = []
        for i, x in zip(pending, steps, strict=True):
            paths[i].append(x)
            if x["letter"] == READ:
                waiting.append(i)
        pending = waiting
    if pending:
        raise RuntimeError("Unterminated trajectory")
    tasks = [rows[i] for i in active]
    labels = [row["id"] for row in tasks]
    rewards = [
        reward(p[-1]["letter"], r["gold"], len(p) - 1, read_cost)
        for r, p in zip(tasks, paths, strict=True)
    ]
    credit = estimate(
        "grpo_sum",
        labels,
        [[x["state"] for x in p] for p in paths],
        [x for x, _ in rewards],
        [[-read_cost] * (len(p) - 1) + [0.0] for p in paths],
    )
    transitions = defaultdict(list)
    records = []
    for i, (label, path, (outcome, cost), advs) in enumerate(
        zip(labels, paths, rewards, credit, strict=True)
    ):
        steps = []
        for d, (step, adv) in enumerate(zip(path, advs, strict=True)):
            s, k = step["state"], step["letter"]
            old = step["old"][CODES.index(k)]
            transitions[s].append((k, old, adv))
            steps.append(
                dict(
                    **boundary(reader, s, k),
                    old_logp=old,
                    advantage=adv,
                    doc=tasks[i]["hits"][d]["id"] if k == READ else None,
                )
            )
        records.append(
            dict(
                id=label,
                batch=batch,
                sample=i % GROUP,
                outcome=outcome,
                search_cost=cost,
                steps=steps,
            )
        )
    return records, transitions


def optimize(folder, reader, rows, states, reference, limit, read_cost=COST):
    ids = list(range(len(rows)))
    random.Random(SEED + 1).shuffle(ids)
    ids = ids[:limit]
    opt = torch.optim.AdamW(reader.params, lr=RL_LR, weight_decay=0)
    batches = []
    nsteps = varied = 0
    with (folder / "samples.jsonl").open("x", encoding="utf8") as f:
        for idx, batch in enumerate(chunks(ids, RL_BATCH)):
            records, transitions = sample_groups(reader, rows, states, batch, idx, read_cost)
            for rec in records:
                print(json.dumps(rec, allow_nan=False, separators=(",", ":")), file=f)
                nsteps += len(rec["steps"])
            f.flush()
            signal = sum(
                any(abs(rec["steps"][0]["advantage"]) > 1e-6 for rec in sub)
                for sub in chunks(records, GROUP)
            )
            varied += signal
            ordered = dict(
                sorted(transitions.items(), key=lambda t: len(reader.encode(t[0])))
            )
            updates = gradient(reader, opt, ordered, reference) if signal else []
            batches.append(dict(batch=idx, signal=signal, updates=updates))
            if idx % 4 == 0:
                print(
                    "grpo",
                    idx + 1,
                    len(batch),
                    varied,
                    "peak",
                    round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    flush=True,
                )
    write(folder / "updates.json", batches)
    return dict(
        questions=len(ids),
        actions=nsteps,
        rollouts=len(ids) * GROUP,
        signal_groups=varied,
        updates=sum(len(b["updates"]) for b in batches),
    )


def settings(rows):
    env = versioned_settings()
    return dict(
        model=env["model"],
        lora=env["lora"],
        libraries=env["libraries"],
        device=env["device"],
        cuda=env["torch_cuda"],
        train_digest=digest(rows),
        seed=SEED,
        sft_lr=SFT_LR,
        batch=BATCH,
        rl_lr=RL_LR,
        rl_batch=RL_BATCH,
        rl_count=RL_COUNT,
        micro=MICRO,
        read_cost=COST,
        group=GROUP,
        temperature=TEMP,
        clip=CLIP,
        kl=BETA,
        updates=UPDATES,
        doc_tokens=DOC_TOKENS,
        instruction=INSTRUCTION,
    )


def fit(data, run, smoke=False, resume=None):
    rows = load_rows(data, "train")
    if len(rows) != TARGET:
        raise ValueError("Unexpected training size")
    config = dict(**settings(rows), smoke=smoke)
    if resume and (smoke or config != json.loads((resume / "config.json").read_text())):
        raise ValueError("Different training inputs or smoke run")
    run.mkdir(parents=True, exist_ok=False)
    write(run / "config.json", config)
    seed()
    reader = Reader(micro=MICRO)
    states = layout(reader, rows)
    if smoke:
        # Stress the longest actual training contexts before committing to the full run.
        keys = sorted(
            range(len(rows)), key=lambda i: -len(reader.encode(states[i][-1]))
        )[:64]
        rows, states = [rows[i] for i in keys], [states[i] for i in keys]
    report = {}
    for phase in ("sft", "grpo"):
        folder = run / phase
        if resume and (resume / phase / "done.json").exists():
            import shutil

            shutil.copytree(resume / phase, folder)
            report[phase] = json.loads((folder / "done.json").read_text())
            reader.restore(folder / "adapter")
            continue
        seed()
        folder.mkdir()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        before = reader.weights()
        tokens = reader.counters["forward_tokens"]
        if phase == "sft":
            result = distill(folder, reader, rows, states)
        else:
            result = optimize(
                folder, reader, rows, states, before, RL_BATCH if smoke else RL_COUNT
            )
        reader.save(folder / "adapter")
        reader.restore(folder / "adapter")
        elapsed = time.monotonic() - start
        tokens = reader.counters["forward_tokens"] - tokens
        result.update(
            seconds=round(elapsed, 3),
            l2_change=delta(reader.weights(), before),
            trainable=sum(p.numel() for p in reader.params),
            forward_tokens=tokens,
            tokens_per_second=round(tokens / elapsed, 2),
            allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
            reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
            adapter_sha256=hashlib.sha256(
                (folder / "adapter/adapter_model.safetensors").read_bytes()
            ).hexdigest(),
        )
        write(folder / "done.json", result)
        report[phase] = result
        print(phase, result, flush=True)
    write(run / "training.json", report)


def fixed(row, ss, scores, reader, depth):
    d = min(depth, len(ss) - 1)
    path = [action_record(row, i, READ, 1.0, 0) for i in range(d)]
    choice, p = forced_answer(scores[ss[d]])
    path.append(action_record(row, d, choice, p, len(reader.encode(ss[d])) + 1))
    return dict(id=row["id"], steps=path)


def dynamic(row, ss, scores, reader):
    path = []
    for d, s in enumerate(ss):
        logps = scores[s]
        i = max(range(len(logps)), key=logps.__getitem__)
        code = CODES[i]
        path.append(
            action_record(row, d, code, math.exp(logps[i]), len(reader.encode(s)) + 1)
        )
        if code != READ:
            return dict(id=row["id"], steps=path)
    raise ValueError("Unterminated rollout")


def predict(data, run, output, split):
    cfg = json.loads((run / "config.json").read_text())
    if cfg["smoke"] or cfg != dict(**settings(load_rows(data, "train")), smoke=False):
        raise ValueError("Model/data configuration changed")
    report = json.loads((run / "training.json").read_text())
    rows = load_rows(data, split)
    folder = output / "predictions"
    folder.mkdir(exist_ok=False, parents=True)
    write(
        output / "input.json",
        dict(split=split, digest=digest(rows), checkpoints=report),
    )
    seed()
    reader = Reader(micro=MICRO)
    states = layout(reader, rows)
    for phase in ("base", "sft", "grpo"):
        if phase != "base":
            adapter = run / phase / "adapter"
            fingerprint = hashlib.sha256(
                (adapter / "adapter_model.safetensors").read_bytes()
            ).hexdigest()
            if report[phase]["adapter_sha256"] != fingerprint:
                raise ValueError("Checkpoint mismatch")
            reader.restore(adapter)
        start = time.monotonic()
        # Keep the closed-book batch independent of retrieved passage lengths.
        # Different BF16 padding shapes can otherwise flip a near tie.
        scores = score(reader, [ss[0] for ss in states])
        scores.update(score(reader, [ss[1] for ss in states if len(ss) > 1]))
        for depth, ctrl in enumerate(("closed", "top1")):
            lines(
                folder / f"{phase}_{ctrl}.jsonl",
                [
                    fixed(row, ss, scores, reader, depth)
                    for row, ss in zip(rows, states, strict=True)
                ],
            )
        if phase != "base":

            def selects_read(s):
                return scores[s].index(max(scores[s])) == 4

            extra = [
                ss[2]
                for ss in states
                if len(ss) > 2 and selects_read(ss[0]) and selects_read(ss[1])
            ]
            scores.update(score(reader, extra))
            lines(
                folder / f"{phase}_agent.jsonl",
                [
                    dynamic(row, ss, scores, reader)
                    for row, ss in zip(rows, states, strict=True)
                ],
            )
        print(
            split,
            phase,
            len(rows),
            "seconds",
            round(time.monotonic() - start, 2),
            flush=True,
        )
    write(output / "complete.json", dict(count=len(rows), split=split))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    command = p.add_subparsers(dest="cmd", required=True)
    train = command.add_parser("fit")
    train.add_argument("data", type=Path)
    train.add_argument("run", type=Path)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--resume", type=Path)
    test = command.add_parser("predict")
    test.add_argument("data", type=Path)
    test.add_argument("run", type=Path)
    test.add_argument("output", type=Path)
    test.add_argument("--split", choices=("valid", "test"), required=True)
    args = p.parse_args()
    if args.cmd == "fit":
        fit(args.data, args.run, args.smoke, args.resume)
    else:
        predict(args.data, args.run, args.output, args.split)
