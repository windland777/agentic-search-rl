"""Rebuild only SciQ test retrieval over verified training documents."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import sciq_data as data


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def verify_test(source, strict, pool):
    original = [json.loads(line) for line in source.splitlines()]
    changed = [json.loads(line) for line in strict.splitlines()]
    changed_rankings = 0
    for before, after in zip(original, changed, strict=True):
        previous, current = before.pop("hits"), after.pop("hits")
        if before != after:
            raise ValueError(
                "Test question, answer, order or other fixed field changed"
            )
        if after["support_id"] in pool:
            raise ValueError("Test support found in the training pool")
        if any(h["id"] not in pool or h["text"] != pool[h["id"]] for h in current):
            raise ValueError("Retrieved a document outside the training pool")
        changed_rankings += [h["id"] for h in previous] != [h["id"] for h in current]
    return changed_rankings


def prepare(archive, ready, output):
    if output.exists():
        raise FileExistsError(output)
    manifest = (ready / "manifest.json").read_bytes()
    base = json.loads(manifest)
    if sha(archive.read_bytes()) != data.SHA256 or base["input_sha256"] != data.SHA256:
        raise ValueError("Unexpected SciQ archive SHA-256")
    with ZipFile(archive) as z:
        raw = {s: json.loads(z.read(f"SciQ dataset-2 3/{s}.json")) for s in data.SIZES}
    if (
        not base["raw_counts"]
        == data.SIZES
        == {s: len(rows) for s, rows in raw.items()}
    ):
        raise ValueError("Unexpected raw split sizes")
    expected = dict(
        k1=data.BM25.k1,
        b=data.BM25.b,
        top_k=2,
        query="question",
        stop_words=sorted(data.STOP),
    )
    if base["retrieval"] != expected or base["seed"] != data.SEED:
        raise ValueError("Unexpected source retrieval or shuffle settings")

    sources = {}
    for split in ("train", "test"):
        blob = (ready / f"{split}.jsonl").read_bytes()
        if sha(blob) != base["splits"][split]["sha256"]:
            raise ValueError(f"Source {split} SHA-256 mismatch")
        count = data.TRAIN_N if split == "train" else data.SIZES[split]
        if len(blob.splitlines()) != count or count != base["splits"][split]["count"]:
            raise ValueError(f"Unexpected {split} count")
        sources[split] = blob

    kept, drops = data.clean(raw)
    pool = data.documents(kept)
    train = base["splits"]["train"]
    if base["dropped_train"] != drops or base["eligible_train"] != len(kept):
        raise ValueError("Training filter mismatch")
    if set(pool) & set(data.documents(raw["test"])):
        raise ValueError("Training pool overlaps test supports")
    with TemporaryDirectory() as td:
        temp = Path(td) / "test.jsonl"
        test = data.write_split(temp, "test", raw["test"], pool)
        strict = temp.read_bytes()
    if (
        test["pool_sha256"] != train["pool_sha256"]
        or test["documents"] != train["documents"]
    ):
        raise ValueError("Source training document pool mismatch")
    rankings = verify_test(sources["test"], strict, pool)
    if test["found_at_2"]:
        raise ValueError("Test support leaked into retrieval")
    report = {
        "condition": "train_documents_only",
        "input_sha256": data.SHA256,
        "source_manifest_sha256": sha(manifest),
        "source_test_sha256": sha(sources["test"]),
        "source_train_sha256": sha(sources["train"]),
        "source_train_pool_sha256": train["pool_sha256"],
        "retrieval": base["retrieval"],
        "test_support_overlap": 0,
        "changed_test_rankings": rankings,
        "test_with_fewer_than_two_hits": test["count"] - test["with_two_hits"],
        "splits": {"train": train, "test": test},
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "train.jsonl").write_bytes(sources["train"])
    (output / "test.jsonl").write_bytes(strict)
    (output / "manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("ready", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = prepare(args.archive, args.ready, args.output)
    print(json.dumps(report["splits"]["test"], indent=2))


if __name__ == "__main__":
    main()
