"""Matched SFT -> GRPO cost control using exactly the original training loop."""

import argparse
import time
from pathlib import Path
from opd_common import ORIGINAL, sha, verify, training_inputs
from sciq_train import (
    Reader,
    layout,
    optimize,
    MICRO,
    RL_COUNT,
    COST,
    seed,
    delta,
    torch,
    write,
)


def run(folder, cost, limit):
    rows, config = training_inputs()
    seed()
    reader = Reader(micro=MICRO)
    states = layout(reader, rows)
    source = verify(ORIGINAL / "sft")
    reader.restore(source)
    folder.mkdir(exist_ok=False, parents=True)
    config.update(
        read_cost=cost,
        rl_count=limit,
        smoke=limit < RL_COUNT,
        sft_sha256=sha(source / "adapter_model.safetensors"),
    )
    write(folder / "config.json", config)
    seed()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    before = reader.weights()
    result = optimize(folder, reader, rows, states, before, limit, read_cost=cost)
    reader.save(folder / "adapter")
    reader.restore(folder / "adapter")
    result.update(
        seconds=round(time.monotonic() - start, 3),
        read_cost=cost,
        l2_change=delta(reader.weights(), before),
        allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
        reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
        adapter_sha256=sha(folder / "adapter/adapter_model.safetensors"),
    )
    write(folder / "done.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cost", type=float, default=0.0, choices=[0.0, COST])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.folder, args.cost, 32 if args.smoke else RL_COUNT)
