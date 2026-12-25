import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import sciq_data as data


def sample(question, support, answer="first"):
    return {
        "question": question,
        "support": support,
        "correct_answer": answer,
        "distractor1": "second",
        "distractor2": "third",
        "distractor3": "fourth",
    }


class SciQTests(unittest.TestCase):
    def test_positions_are_independent_of_gold(self):
        record = sample("Which one?", "A source.")
        choices, letter = data.options(record)
        self.assertEqual(choices["ABCD".index(letter)], "first")
        record.update(correct_answer="third", distractor2="first")
        again, new_letter = data.options(record)
        self.assertEqual(choices, again)
        self.assertEqual(again["ABCD".index(new_letter)], "third")

    def test_near_questions(self):
        q = "Which physical property of water changes between its liquid and solid phases?"
        questions = [q, q.upper(), q + " Why?", "Can water enter the gas phase?"]
        idx = data.NearQuestions(questions)
        idx.seen(q, insert=True)
        self.assertEqual([idx.seen(x) for x in questions], [True, True, True, False])

    def test_filter_disjointness_and_missing_support(self):
        raw = {
            "valid": [sample("Which animal swims?", "Dolphins swim.")],
            "test": [sample("What is mass?", "")],
            "train": [
                sample("Completely different", "  DOLPHINS   swim. "),
                sample("What is MASS!", "unique text"),
                sample("Which particles repel?", ""),
                sample("What melts?", ""),
                sample("Where are the lakes?", "Water"),
                sample("Which ocean is largest?", "water"),
                sample("What melts?", "Other"),
                sample("Duplicate options?", "Other", "third"),
            ],
        }
        kept, counts = data.clean(raw)
        self.assertEqual(sum(counts.values()), 5)
        self.assertEqual(len(counts), 5)
        self.assertEqual(kept, raw["train"][2:5])
        self.assertEqual(data.documents(kept), {data.doc_id("Water"): "Water"})

    def test_bm25_zero_one_two_and_tie(self):
        idx = data.BM25({"b": "red car", "a": "red door", "c": "red shed"})
        self.assertEqual(idx.search("the green?"), [])
        self.assertEqual(idx.search("Which car?")[0]["id"], "b")
        self.assertEqual([x["id"] for x in idx.search("red")], ["a", "b"])
        self.assertEqual(data.BM25({}).search("water"), [])

    def test_end_to_end_no_oracle_or_overwrite(self):
        splits = {
            "train": [sample("Find trainword", "trainword")],
            "valid": [sample("Find testword", "validword")],
            "test": [sample("Which validword?", "testword")],
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            archive = root / "fixture.zip"
            with ZipFile(archive, "w") as z:
                for s, rows in splits.items():
                    z.writestr(f"SciQ dataset-2 3/{s}.json", json.dumps(rows))
            out = root / "ready"
            with self.assertRaises(ValueError):
                data.prepare(archive, out)
            self.assertFalse(out.exists())
            with patch.multiple(
                data,
                SHA256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                SIZES=dict.fromkeys(splits, 1),
                TRAIN_N=1,
            ):
                report = data.prepare(archive, out)
                self.assertEqual(report, data.prepare(archive, root / "rerun"))
                with self.assertRaises(FileExistsError):
                    data.prepare(archive, out)
                for s in splits:
                    row = json.loads((out / f"{s}.jsonl").read_text(encoding="utf-8"))
                    self.assertEqual(len(row["hits"]), int(s == "train"))
                    self.assertEqual(
                        report["splits"][s]["documents"], 1 if s == "train" else 2
                    )
                    self.assertEqual(row["options"]["ABCD".index(row["gold"])], "first")


if __name__ == "__main__":
    unittest.main()
