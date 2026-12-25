"""Provenance checks shared with the original SciQ experiment."""

import hashlib
import json
from pathlib import Path

from sciq_data import load_rows
from sciq_train import settings, TARGET

DATA = Path("runs/sciq-ready")
STRICT = Path("runs/sciq-strict")
ORIGINAL = Path("runs/sciq-02")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder):
    path = folder / "adapter"
    if (
        sha(path / "adapter_model.safetensors")
        != read(folder / "done.json")["adapter_sha256"]
    ):
        raise ValueError(f"Checkpoint mismatch: {folder}")
    return path


def training_inputs():
    rows = load_rows(DATA, "train")
    cfg = read(ORIGINAL / "config.json")
    if len(rows) != TARGET or cfg != dict(**settings(rows), smoke=False):
        raise ValueError("Check the original train split, model and environment")
    return rows, cfg
