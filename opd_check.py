"""Rebuild every OPD state with the original tokenizer. CPU only, WSL train environment."""

import argparse
from pathlib import Path
from opd_common import DATA, read, ORIGINAL, verify, sha
from opd_report import rows, audit, load_tasks, require
from opd_teacher import letters, fingerprint, payload
from qwen_lab import AutoTokenizer, MODEL
from sciq_train import Reader, digest, load_rows


class Tokens(Reader):
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)


def check(root):
    train = load_rows(DATA, "train")
    config = read(ORIGINAL / "config.json")
    require(digest(train) == config["train_digest"], "Changed train rows")
    tasks = load_tasks(Path("runs/sciq-ready/train.jsonl").read_bytes())
    reader = Tokens()
    by_id = {r["id"]: reader.states(r) for r in train}
    original = sha(verify(ORIGINAL / "sft") / "adapter_model.safetensors")
    for key in ("opd-full", "opd-step"):
        folder = root / key
        stats = audit(folder, tasks)
        cfg = read(folder / "config.json")
        require(
            cfg["student_ids"] == letters(reader.tok)
            and cfg["sft_sha256"] == original
            and cfg["train_digest"] == config["train_digest"],
            "Initialization",
        )
        for a in rows(folder / "actions.jsonl"):
            s = by_id[a["id"]][a["depth"]]
            payload(s)
            require(
                s.allowed == a["allowed"]
                and fingerprint(s.allowed + s.text) == a["state_sha256"]
                and digest(reader.encode(s)) == a["prompt_sha256"],
                "Teacher/student context",
            )
        print(key, stats["actions"], "states matched", stats["by_depth"])
    ref, free = [
        rows(path / "samples.jsonl") for path in (ORIGINAL / "grpo", root / "cost-zero")
    ]
    require([r["id"] for r in ref] == [r["id"] for r in free], "GRPO order")
    n = config["group"] * config["rl_batch"]

    def first(rollouts):
        return [[(s["code"], s["old_logp"]) for s in x["steps"]] for x in rollouts[:n]]

    require(first(ref) == first(free), "Different pre-update draws")
    print(len(ref), "GRPO ids in the same order,", n, "identical initial draws")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs"))
    check(p.parse_args().root)
