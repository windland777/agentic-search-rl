import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import sciq_data as data
import sciq_strict as strict
from test_sciq_data import sample


class StrictTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        archive = self.archive = root / "archive.zip"
        self.ready, self.output = root / "ready", root / "strict"
        raw = {
            "train": [
                sample("Which liquids freeze?", "liquid water freeze"),
                sample("What is hydrogen?", "water hydrogen"),
            ],
            "valid": [sample("Does ice melt?", "water ice melt")],
            "test": [
                sample("Where is water stored?", "stored water"),
                sample("Name an element", ""),
            ],
        }
        with ZipFile(archive, "w") as z:
            for name, rows in raw.items():
                z.writestr(f"SciQ dataset-2 3/{name}.json", json.dumps(rows))
        replace = patch.multiple(
            data,
            SHA256=strict.sha(archive.read_bytes()),
            TRAIN_N=2,
            SIZES={k: len(rows) for k, rows in raw.items()},
        )
        replace.start()
        self.addCleanup(replace.stop)
        self.manifest = data.prepare(archive, self.ready)

    def test_fixed_train_and_question_fields(self):
        report = strict.prepare(self.archive, self.ready, self.output)
        self.assertEqual(
            (self.ready / "train.jsonl").read_bytes(),
            (self.output / "train.jsonl").read_bytes(),
        )
        self.assertEqual(
            report["splits"]["test"]["pool_sha256"],
            self.manifest["splits"]["train"]["pool_sha256"],
        )
        self.assertEqual(report["test_with_fewer_than_two_hits"], 1)
        self.assertEqual(report["test_support_overlap"], 0)
        self.assertEqual(report["changed_test_rankings"], 1)
        self.assertEqual(report["splits"]["test"]["found_at_2"], 0)
        self.assertFalse((self.output / "valid.jsonl").exists())
        with self.assertRaises(FileExistsError):
            strict.prepare(self.archive, self.ready, self.output)

    def test_changed_pool_fails_before_writing(self):
        self.manifest["splits"]["train"]["pool_sha256"] = "unexpected"
        (self.ready / "manifest.json").write_text(
            json.dumps(self.manifest), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "pool mismatch"):
            strict.prepare(self.archive, self.ready, self.output)
        self.assertFalse(self.output.exists())

    def test_changed_source_fails_before_writing(self):
        for split in ("train", "test"):
            path = self.ready / (split + ".jsonl")
            old = path.read_bytes()
            path.write_bytes(old + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                strict.prepare(self.archive, self.ready, self.output)
            self.assertFalse(self.output.exists())
            path.write_bytes(old)

    def test_reject_leak_or_changed_label(self):
        row = dict(gold="A", support_id="base", hits=[])
        source = json.dumps(row)
        with self.assertRaisesRegex(ValueError, "support found"):
            strict.verify_test(source, source, {"base": "test text"})
        with self.assertRaisesRegex(ValueError, "fixed field"):
            strict.verify_test(source, json.dumps(dict(row, gold="B")), {})
        leaked = dict(row, hits=[dict(id="other", text="unverified text")])
        with self.assertRaisesRegex(ValueError, "outside"):
            strict.verify_test(source, json.dumps(leaked), {})


if __name__ == "__main__":
    unittest.main()
