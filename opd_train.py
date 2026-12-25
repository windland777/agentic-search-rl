"""Student-sampled, full legal-action reverse KL. No labels in the update path."""

import argparse
import json
import math
import random
import subprocess
import shutil
import time
from pathlib import Path
import torch
from opd_teacher import Teacher, ORDER, letters, fingerprint
from opd_common import ORIGINAL, training_inputs, read, verify, sha
from sciq_train import Reader, chunks, seed, SEED, write, lines, delta, digest
from smoke_lab import update
from sciq_policy import READ, forced_answer


def teacher_logp(raw, allowed, device):
    x = torch.as_tensor(raw, device=device, dtype=torch.float32).detach()
    if x.shape != (len(allowed), len(ORDER)) or not torch.isfinite(x).all():
        raise ValueError("Invalid teacher logits")
    if any(menu not in (ORDER[:4], ORDER) for menu in allowed):
        raise ValueError("Unexpected action space")
    mask = torch.tensor([[a in menu for a in ORDER] for menu in allowed], device=device)
    return x.masked_fill(~mask, -1e9).log_softmax(-1)


def reverse_kl(logp, logq):
    # Both sides use -1e9 for impossible actions, so 0 * (log p - log q) stays finite.
    if logp.shape != logq.shape:
        raise ValueError("Action dimensions differ")
    return (logp.exp() * (logp - logq.detach())).sum(-1)


def setup(cfg):
    rows, old = training_inputs()
    seed()
    reader = Reader(micro=cfg["micro"])
    reader.restore(verify(ORIGINAL / "sft"))
    if letters(reader.tok) != list(reader.letters[:5]):
        raise ValueError("Student action ordering changed")
    rng = random.Random(SEED + 1)
    rng.shuffle(rows)
    print("SFT loaded", old["model"], reader.letters[:5])
    return reader, rows, old


def connect(cfg):
    return Teacher(
        Path(cfg["teacher_python"]).expanduser(), Path(cfg["teacher"]).expanduser()
    )


@torch.no_grad()
def compare(reader, teacher, rows, path):
    # Teacher preflight only. Gold is joined AFTER scoring, outside the worker.
    records = []
    for part in chunks(rows, reader.micro):
        obs = [reader.states(r)[0] for r in part]
        p = reader.logprobs(obs)[:, :5]
        q = teacher_logp(teacher.score(obs), [s.allowed for s in obs], p.device)
        for r, a, b, kl in zip(
            part, p.tolist(), q.tolist(), reverse_kl(p, q).tolist(), strict=True
        ):
            records.append(
                dict(
                    id=r["id"],
                    kl=kl,
                    student=a,
                    teacher=b,
                    student_choice=ORDER[a.index(max(a))],
                    teacher_choice=ORDER[b.index(max(b))],
                    student_closed=int(forced_answer(a)[0] == r["gold"]),
                    teacher_closed=int(forced_answer(b)[0] == r["gold"]),
                )
            )
    n = len(records)
    summary = dict(
        n=n,
        kl=sum(r["kl"] for r in records) / n,
        disagreements=sum(r["student_choice"] != r["teacher_choice"] for r in records),
    )
    for side in ("student", "teacher"):
        summary[side] = dict(
            closed_correct=sum(r[side + "_closed"] for r in records),
            greedy_reads=sum(r[side + "_choice"] == READ for r in records),
            mean_p_read=sum(torch.tensor(r[side][4]).exp().item() for r in records) / n,
        )
    lines(path, records)
    return summary


def online_batch(reader, teacher, tasks, weights, index):
    """Consume only states reached by this policy. Differentiate through p, never through draws."""
    records = []
    pending = tasks
    for d, weight in enumerate(weights):
        next_tasks = []
        for part in chunks(pending, reader.micro):
            states = [ss[d] for _, ss in part]
            # Use the VERY SAME forward pass for the categorical draw and its full KL.
            logp = reader.logprobs(states)[:, :5]
            picks = torch.multinomial(logp.detach().exp(), 1).flatten().tolist()
            raw = teacher.score(states)
            logq = teacher_logp(raw, [s.allowed for s in states], logp.device)
            kls = reverse_kl(logp, logq)
            (weight * kls.sum()).backward()
            for (key, ss), s, k, p, q, kl in zip(
                part,
                states,
                picks,
                logp.detach().tolist(),
                logq.tolist(),
                kls.detach().tolist(),
                strict=True,
            ):
                code = ORDER[k]
                if code not in s.allowed:
                    raise ValueError("Masked action sampled")
                records.append(
                    dict(
                        batch=index,
                        id=key,
                        depth=d,
                        weight=weight,
                        kl=kl,
                        code=code,
                        student_logp=p,
                        teacher_logp=q,
                        allowed=s.allowed,
                        student_p=[math.exp(x) for x in p],
                        teacher_p=[math.exp(x) for x in q],
                        state_sha256=fingerprint(s.allowed + s.text),
                        prompt_sha256=digest(reader.encode(s)),
                    )
                )
                if code == READ:
                    next_tasks.append((key, ss))
        pending = next_tasks
        if not pending:
            break
    if pending:
        raise ValueError("Unterminated policy")
    return records


def train(reader, teacher, rows, cfg, mode, folder, resume=None):
    limit = cfg["questions"] if mode != "smoke" else 2 * cfg["batch"]
    weights = cfg["weights"] if mode == "step" else [1.0, 1.0, 1.0]
    if (
        not 0 < limit <= len(rows)
        or len(weights) != 3
        or not all(0 < w < 100 for w in weights)
    ):
        raise ValueError("Invalid training configuration")
    # Drop all targets before rollout, including SFT teacher traces.
    tasks = [(r["id"], reader.states(r)) for r in rows[:limit]]
    seed()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    before = reader.weights()
    opt = torch.optim.AdamW(reader.params, lr=cfg["lr"], weight_decay=0)
    logs = []
    with (folder / "actions.jsonl").open("x", encoding="utf8") as f:
        if resume:
            if read(resume / "config.json") != read(folder / "config.json"):
                raise ValueError("Checkpoint configuration changed")
            snap = torch.load(
                resume / "progress.pt", weights_only=True, map_location="cpu"
            )
            reader.restore(snap["weights"])
            opt.load_state_dict(snap["opt"])
            torch.cuda.set_rng_state(snap["rng"])
            logs = snap["logs"]
            start -= snap["elapsed"]
            with (resume / "actions.jsonl").open(encoding="utf8") as src:
                for _ in range(sum(m["actions"] for m in logs)):
                    f.write(next(src))
        for i, batch in enumerate(chunks(tasks, cfg["batch"])):
            if i < len(logs):
                continue
            tick = time.monotonic()
            actions = online_batch(reader, teacher, batch, weights, i)
            # Path lengths are unknown at sampling time. Normalize accumulated gradients
            # once over all visited states, before clipping and the only optimizer step.
            z = sum(a["weight"] for a in actions)
            for param in reader.params:
                if param.grad is not None:
                    param.grad.div_(z)
            norm = update(reader, opt)
            for a in actions:
                print(json.dumps(a, allow_nan=False, separators=(",", ":")), file=f)
            f.flush()
            n = len(actions)
            reads = sum(a["code"] == READ for a in actions)
            # WSL's cudaMemGetInfo may omit allocations from the other process.
            used = subprocess.check_output(
                [
                    shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi",
                    "--id=0",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            log = dict(
                batch=i,
                tasks=len(batch),
                actions=n,
                reads=reads,
                reads_per_task=reads / len(batch),
                read_frequency=reads / n,
                grad_norm=norm,
                kl=sum(a["kl"] for a in actions) / n,
                loss=sum(a["weight"] * a["kl"] for a in actions) / z,
                peak_student_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                peak_teacher_gib=teacher.peak,
                device_used_sample_gib=round(float(used) / 1024, 3),
                seconds=round(time.monotonic() - tick, 3),
            )
            logs.append(log)
            if (i + 1) % 8 == 0:
                torch.save(
                    dict(
                        weights=reader.weights(),
                        opt=opt.state_dict(),
                        logs=logs,
                        rng=torch.cuda.get_rng_state(),
                        elapsed=time.monotonic() - start,
                    ),
                    folder / "partial.pt",
                )
                (folder / "partial.pt").replace(folder / "progress.pt")
            if i % 4 == 0:
                print(mode, log, flush=True)
    lines(folder / "updates.jsonl", logs)
    reader.save(folder / "adapter")
    reader.restore(folder / "adapter")
    n = sum(x["actions"] for x in logs)
    return dict(
        questions=limit,
        actions=n,
        reads=n - limit,
        updates=len(logs),
        weights=weights,
        seconds=round(time.monotonic() - start, 3),
        trainable=sum(p.numel() for p in reader.params),
        mean_kl=sum(x["kl"] * x["actions"] for x in logs) / n,
        l2_change=delta(reader.weights(), before),
        peak_student_gib=max(x["peak_student_gib"] for x in logs),
        peak_teacher_gib=max(x["peak_teacher_gib"] for x in logs),
        max_device_used_sample_gib=max(x["device_used_sample_gib"] for x in logs),
        adapter_sha256=sha(folder / "adapter/adapter_model.safetensors"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["probe", "smoke", "opd", "step"])
    p.add_argument("folder", type=Path)
    p.add_argument("--config", type=Path, default=Path("opd.json"))
    p.add_argument(
        "--continue-from", type=Path, help="Interrupted directory with progress.pt"
    )
    args = p.parse_args()
    cfg = read(args.config)
    reader, rows, old = setup(cfg)
    with connect(cfg) as teacher:
        print("Worker", teacher.info)
        folder = args.folder
        folder.mkdir(exist_ok=False, parents=True)
        write(
            folder / "config.json",
            dict(
                mode=args.mode,
                profile=cfg,
                seed=SEED,
                train_digest=old["train_digest"],
                student=old["model"],
                student_ids=letters(reader.tok),
                student_suffix=reader.tok.decode(
                    reader.encode(reader.states(rows[0])[0])[-12:]
                ),
                sft_sha256=sha(verify(ORIGINAL / "sft") / "adapter_model.safetensors"),
                teacher=teacher.info,
            ),
        )
        if args.mode == "probe":
            result = compare(
                reader, teacher, rows[: cfg["probe"]], folder / "probe.jsonl"
            )
        else:
            result = train(
                reader, teacher, rows, cfg, args.mode, folder, args.continue_from
            )
        print(result)
        write(folder / "done.json", result)


if __name__ == "__main__":
    main()
