"""Self-contained fixtures for the SciQ evaluator. No data download or device needed."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sciq_eval import Result, evaluate, load_tasks, paired, score


def task(i=0, support="r1", hits=("r1", "r2")):
    return dict(
        id=f"Q{i}",
        question="Unpublished question text",
        options=["first", "second", "third", "fourth"],
        gold="A",
        support_id=support,
        hits=[
            dict(id=d, text="Document details", score=2 - j) for j, d in enumerate(hits)
        ],
    )


def step(code="A", doc=None, probability=0.5, tokens=7):
    return dict(code=code, probability=probability, tokens=tokens, doc=doc)


def lines(rows):
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


class Decisions(unittest.TestCase):
    def setUp(self):
        self.q = load_tasks(lines([task()]))["Q0"]
        self.answer = step()
        self.read = step("E", "r1")

    def test_no_hit_can_still_be_right(self):
        q = load_tasks(lines([task(support="missing", hits=())]))["Q0"]
        for stage in ("base_closed", "base_top1", "sft_agent"):
            self.assertEqual(score(q, stage, [self.answer]), Result(1, 0, 7))
            self.assertIsNotNone(score(q, stage, [self.read, self.answer]).issue)

    def test_control_rules(self):
        forced = step("E", "r1", 1, 0)
        self.assertEqual(
            score(self.q, "sft_top1", [forced, self.answer]), Result(1, 1, 7, True)
        )
        self.assertEqual(
            score(self.q, "sft_agent", [self.read, self.answer]), Result(1, 1, 14, True)
        )
        for stage, steps in [
            ("base_closed", [self.read, self.answer]),
            ("sft_top1", [self.answer]),
            ("base_top1", [self.read, self.answer]),
            ("base_top1", [step("E", "r1", 0.9, 0), self.answer]),
            ("base_top1", [forced, step("E", "r2", 1, 0), self.answer]),
            ("sft_agent", [forced, self.answer]),
        ]:
            with self.subTest(stage=stage):
                self.assertIsNotNone(score(self.q, stage, steps).issue)

    def test_illegal_decisions(self):
        for steps in [
            [],
            None,
            [1],
            [{}],
            [step("H")],
            [step("AB")],
            [self.read],
            [step("A", "r1")],
            [step(tokens=False)],
            [step(tokens=1.1)],
            [step(tokens=0)],
            [step(probability=True)],
            [step(probability=1.001)],
            [step(probability=-1)],
            [step(probability=float("nan"))],
            [step("E", "r2"), self.answer],
            [self.answer, self.answer],
            [self.read, self.read, self.answer],
            [self.read, step("E", "r2"), self.read, self.answer],
        ]:
            with self.subTest(steps=steps):
                self.assertIsNotNone(score(self.q, "grpo_agent", steps).issue)

    def test_damaged_ground_truth_is_fatal(self):
        q = task()
        for batch in [
            [],
            [q, q],
            [dict(q, gold="?")],
            [dict(q, options=[])],
            [task(hits=("h", "h"))],
            [task(hits=("1", "2", "3"))],
        ]:
            with self.assertRaises(ValueError):
                load_tasks(lines(batch))

    def test_paired_by_support(self):
        tasks = load_tasks(lines([task(), task(1), task(2, None), task(3, None)]))
        groups = dict(
            base_closed=[Result(0), Result(1), Result(1), Result(0)],
            sft_agent=[Result(1), Result(0), Result(1), Result(0)],
        )
        pairs, meta = paired(tasks, groups, resamples=100)
        self.assertEqual(meta["clusters"], 3)
        p = pairs["base_closed"]["sft_agent"]
        self.assertEqual(p["accuracy"], dict(delta=0, lo=0, hi=0))
        self.assertEqual((p["wins"], p["losses"], p["ties"]), (1, 1, 2))
        subset = load_tasks(lines([task(), task(1)]))
        pairs, _ = paired(subset, {k: v[:2] for k, v in groups.items()})
        self.assertIsNone(pairs["base_closed"]["sft_agent"]["accuracy"]["hi"])


class FileTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "experiment"
        self.predictions = self.run / "predictions"
        self.predictions.mkdir(parents=True)
        self.rows = [task(0, None, ()), task(1, "other"), task(2), task(3, "r2")]
        self.rows[1]["options"][1] = "first"
        (self.root / "valid.jsonl").write_bytes(lines(self.rows))

    def save(self, name, records):
        path = self.predictions / f"{name}.jsonl"
        path.write_bytes(lines(dict(id=f"Q{i}", steps=s) for i, s in records))
        return path

    def test_complete_run(self):
        self.save("base_closed", [(i, [step("B")]) for i in range(4)])
        self.save(
            "sft_agent",
            [
                (0, [step()]),
                (1, [step()]),
                (2, [step("E", "r1"), step("B")]),
                (3, [step("E", "r1"), step("E", "r2"), step()]),
            ],
        )
        summary = evaluate(self.root, self.run, "valid")
        text = (self.run / "eval" / "summary.json").read_text(encoding="utf8")
        self.assertEqual(json.loads(text), summary)
        for secret in ("Unpublished question text", "Document details", "fourth", "Q0"):
            self.assertNotIn(secret, text)
        base = summary["stages"]["base_closed"]
        self.assertEqual(summary["duplicate_options"], dict(any=1, gold=1))
        self.assertEqual((base["correct"], base["extra_correct_by_text"]), (0, 1))
        self.assertIsNone(base["calls_per_correct"])
        details = summary["stages"]["sft_agent"]
        self.assertEqual(details["accuracy"], 0.75)
        self.assertEqual(details["search_counts"], [2, 1, 1])
        self.assertEqual(details["support_read"], 2)
        self.assertEqual(details["tokens"], 49)
        self.assertEqual(details["calls_per_correct"], 1.0)
        self.assertEqual(summary["support"]["recall_at_2"], 2 / 3)
        self.assertEqual(details["by_support"]["miss"]["correct"], 1)
        self.assertEqual(details["by_support"]["no_support"]["correct"], 1)
        p = summary["paired"]["base_closed"]["sft_agent"]
        self.assertEqual(p["accuracy"]["delta"], 0.75)
        self.assertEqual(p["searches_per_task"]["delta"], 0.75)
        self.assertEqual(p["wins"], 3)
        self.assertEqual(summary["paired"]["sft_agent"]["base_closed"]["losses"], 3)
        with self.assertRaises(FileExistsError):
            evaluate(self.root, self.run, "valid")

    def test_wrong_source(self):
        self.save("base_closed", [(0, [step()])])
        (self.run / "input.json").write_text(
            json.dumps(dict(split="valid", digest="changed")), encoding="utf8"
        )
        with self.assertRaisesRegex(ValueError, "input.json"):
            evaluate(self.root, self.run, "valid")
        self.assertFalse((self.run / "eval").exists())

    def test_missing_invalid_extras(self):
        path = self.save(
            "grpo_agent",
            [(0, [step()]), (0, [step()]), (1, []), (3, [step()]), (4, [step()])],
        )
        with path.open("ab") as f:
            f.write(b"broken\n{}\n")
        details = evaluate(self.root, self.run, "valid")["stages"]["grpo_agent"]
        self.assertEqual(
            (details["invalid"], details["duplicates"], details["missing"]), (3, 1, 1)
        )
        self.assertEqual((details["extra"], details["unreadable"]), (1, 2))
        self.assertEqual(details["accuracy"], 0.25)
        self.assertEqual(details["search_counts"], [1, 0, 0])


if __name__ == "__main__":
    unittest.main()
