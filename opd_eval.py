"""Matched greedy eval. Existing frozen predictions for SFT/GRPO are never rewritten."""

import argparse
from pathlib import Path
import time

from opd_common import DATA, STRICT, ORIGINAL, training_inputs, verify, read, sha
from opd_train import connect, compare
from sciq_train import (
    MICRO,
    Reader,
    score,
    fixed,
    dynamic,
    layout,
    seed,
    lines,
    write,
    digest,
    load_rows,
)
from sciq_eval import check_input


def branches(root):
    return {
        "base": None,
        "sft": ORIGINAL / "sft",
        "grpo": ORIGINAL / "grpo",
        "free": root / "cost-zero",
        "opd": root / "opd-full",
        "step": root / "opd-step",
    }


def provenance(root):
    _, cfg = training_inputs()
    hashes = {}
    for name, folder in branches(root).items():
        if folder is None:
            continue
        hashes[name] = sha(verify(folder) / "adapter_model.safetensors")
        if name in ("sft", "grpo"):
            if hashes[name] != read(ORIGINAL / "training.json")[name]["adapter_sha256"]:
                raise ValueError("Original checkpoint mismatch")
            continue
        setup = read(folder / "config.json")
        if (
            setup["sft_sha256"] != hashes["sft"]
            or setup["train_digest"] != cfg["train_digest"]
        ):
            raise ValueError(f"Incompatible checkpoint {folder}")
        if name == "free":
            if setup["read_cost"] != 0 or setup["smoke"]:
                raise ValueError("Invalid cost control")
        elif setup["mode"] != name:
            raise ValueError("Invalid OPD mode")
    return hashes


def dist(root, out, reader, valid):
    # One set of COMMON initial states, no policy-specific selection and no optimizer.
    cfg = read(root / "opd-full/config.json")["profile"]
    result = {}
    with connect(cfg) as teacher:
        for name, folder in branches(root).items():
            if folder:
                reader.restore(verify(folder))
            result[name] = compare(
                reader, teacher, valid[: cfg["probe"]], out / f"valid_{name}.jsonl"
            )
            print("validation KL", name, result[name], flush=True)
        write(out / "distance.json", result)


def predict(root, out):
    hashes = provenance(root)
    seed()
    reader = Reader(micro=MICRO)
    plain = reader.weights()
    out.mkdir(exist_ok=False, parents=True)
    write(out / "adapters.json", hashes)
    datasets = {}
    for pool in ("valid", "test", "strict"):
        data = STRICT if pool == "strict" else DATA
        split = "valid" if pool == "valid" else "test"
        rows = load_rows(data, split)
        if len(rows) != 1000:
            raise ValueError("Unexpected task count")
        check_input(
            ORIGINAL / pool, split, (data / f"{split}.jsonl").read_bytes(), len(rows)
        )
        if read(ORIGINAL / pool / "input.json")["checkpoints"] != read(
            ORIGINAL / "training.json"
        ):
            raise ValueError("Wrong historical predictions")
        (out / pool).mkdir()
        write(out / pool / "input.json", dict(digest=digest(rows), split=split))
        datasets[pool] = rows, layout(reader, rows)
    if [ss[0] for ss in datasets["test"][1]] != [ss[0] for ss in datasets["strict"][1]]:
        raise ValueError("Closed states differ across pools")
    for name, folder in branches(root).items():
        if name in ("sft", "grpo"):
            continue
        if folder:
            reader.restore(verify(folder))
        first_test = None
        for pool, (rows, states) in datasets.items():
            start = time.monotonic()
            # Preserve original BF16 batching. Pool-independent first states are identical.
            scores = (
                dict(first_test)
                if pool == "strict"
                else score(reader, [ss[0] for ss in states])
            )
            if pool == "test":
                first_test = dict(scores)
            scores.update(score(reader, [ss[1] for ss in states if len(ss) > 1]))
            extra = [
                ss[2]
                for ss in states
                if len(ss) > 2
                and all(scores[s].index(max(scores[s])) == 4 for s in ss[:2])
            ]
            scores.update(score(reader, extra))
            for d, ctrl in enumerate(("closed", "top1")):
                lines(
                    out / pool / f"{name}_{ctrl}.jsonl",
                    [
                        fixed(r, ss, scores, reader, d)
                        for r, ss in zip(rows, states, strict=True)
                    ],
                )
            lines(
                out / pool / f"{name}_agent.jsonl",
                [
                    dynamic(r, ss, scores, reader)
                    for r, ss in zip(rows, states, strict=True)
                ],
            )
            print(name, pool, round(time.monotonic() - start, 2), flush=True)
    reader.restore(plain)
    dist(root, out, reader, datasets["valid"][0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path("runs"))
    args = p.parse_args()
    predict(args.root, args.output)
