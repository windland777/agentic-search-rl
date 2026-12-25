"""Small GPU preflight. No held-out cases. Does not save weights."""

import json
import time
import argparse
from pathlib import Path

from corpus_lab import teachers, make_split
from policy_lab import CODES, examples, rollouts
from qwen_lab import Qwen, torch


def update(model, opt):
    norm = torch.nn.utils.clip_grad_norm_(model.params, 1, error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(norm)


def supervised_step(model, opt, batch):
    loss_sum = 0.0
    for i in range(0, len(batch), model.micro):
        part = batch[i : i + model.micro]
        states, targets = zip(*part, strict=True)
        logits = model.logprobs(states, targets=targets)
        target = torch.tensor([CODES.index(k) for k in targets], device="cuda")
        loss = -logits.gather(1, target[:, None]).sum() / len(batch)
        loss.backward()
        loss_sum += float(loss.detach())
    return {"loss": loss_sum, "grad_norm": update(model, opt)}


def demonstrations():
    docs, tasks, intents, gold = make_split("train")
    selected, stats = teachers()
    questions = {t["id"]: t["question"] for t in tasks}
    actions = [
        example
        for row in selected
        for example in examples(questions[row["id"]], row["turns"])
    ]
    if len(actions) != stats["actions"] or not actions:
        raise ValueError("Teacher coverage")
    return actions, selected, stats


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    actions, _, _ = demonstrations()
    d, t, i, g = make_split("train")
    torch.manual_seed(20261223)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = Qwen()
    opt = torch.optim.AdamW(model.params, lr=6e-5, weight_decay=0)
    batch = sorted(actions, key=lambda x: -len(model.encode(x[0])))[:8]
    alignment = model.alignment(*batch[0])
    write(out / "mask.json", alignment)
    print(alignment["rows"][-4:])
    before = model.weights()
    torch.cuda.synchronize()
    tick = time.perf_counter()
    stat = supervised_step(model, opt, batch)
    torch.cuda.synchronize()
    dt = time.perf_counter() - tick
    tokens = model.counters["forward_tokens"]
    delta = (
        sum((v - before[k]).square().sum().item() for k, v in model.weights().items())
        ** 0.5
    )
    if not delta > 0 or not stat["grad_norm"] > 0:
        raise ValueError("No measurable update")
    results = rollouts(model, t[:3], d, i, group=2, temperature=1.35)
    write(out / "trajectories.json", [turns for _, turns, _ in results])
    report = dict(
        **stat,
        change=delta,
        device=torch.cuda.get_device_name(),
        trainable=sum(p.numel() for p in model.params),
        max_context=len(model.encode(batch[0][0])),
        tokens=tokens,
        tokens_s=round(tokens / dt, 1),
        step_s=round(dt, 3),
        elapsed_s=round(time.perf_counter() - start, 3),
        peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
        peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
    )
    write(out / "summary.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
