"""CPU checks for evaluation. All predictions here are temporary test fixtures."""

import json
import tempfile
import unittest
from functools import partial
from pathlib import Path

from corpus_lab import make_split
from eval_lab import (
    audit,
    compact,
    evaluate,
    matched_risk,
    paired_bootstrap,
    score_row,
    summarize,
)
from search_agent import episode, rule


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.docs, self.tasks, self.intents, self.gold = make_split("dev")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_path = Path(self.tmp.name)
        (self.run_path / "predictions").mkdir()

    def task(self, kind):
        return next(t for t in self.tasks if t["kind"] == kind)

    def sample(self, task, decide=None):
        tid = task["id"]
        if decide is None:
            decide = partial(rule, mode="full")
        turns = episode(
            task,
            self.docs,
            self.intents[tid],
            decide,
            timeout=task["kind"] == "timeout",
        )
        return dict(
            id=tid, turns=turns, confidence=float(turns[-1]["stop_reason"] == "answer")
        )

    def row(self, task, decide=None):
        item = self.sample(task, decide)
        tid = task["id"]
        audit(task, self.docs, self.intents[tid], item["turns"])
        return score_row(
            task, item["turns"], self.intents[tid], self.gold[tid], item["confidence"]
        )

    def write(self, name, samples):
        with (self.run_path / "predictions" / (name + ".jsonl")).open(
            "x", encoding="utf8"
        ) as out:
            for item in samples:
                print(item if isinstance(item, str) else compact(item), file=out)

    def test_full_rule(self):
        result = summarize([self.row(t) for t in self.tasks])
        self.assertEqual(result["correct"], 16)
        self.assertEqual(result["supported"], 16)
        self.assertEqual(result["appropriate_abstentions"], 8)
        self.assertEqual(result["recovered"], 4)
        self.assertEqual(result["recovered_per_timeout_task"], 1)
        self.assertEqual(result["duplicate"], 0)
        self.assertEqual(result["asked"], 4)
        self.assertEqual(result["effective_rate"], 1)
        self.assertEqual(result["false_question_rate"], 0)
        self.assertEqual(result["by_kind"]["conflict"]["appropriate_abstentions"], 4)
        self.assertEqual(result["by_kind"]["missing"]["appropriate_abstentions"], 4)

    def test_abstention_is_not_answer(self):
        rows = [self.row(t, lambda *_: ("abstain", {})) for t in self.tasks]
        result = summarize(rows)
        self.assertEqual(result["coverage"], 0)
        self.assertEqual(result["correct"], 0)
        self.assertEqual(result["appropriate_abstentions"], 8)
        self.assertIsNone(result["answered_accuracy"])
        self.assertIsNone(result["calls_per_correct"])
        self.assertIsNone(result["support_rate"])
        self.assertIsNone(result["retry_recovery"])
        self.assertEqual(result["recovered_per_timeout_task"], 0)
        self.assertIsNone(matched_risk({"empty": rows})["stages"]["empty"]["risk"])

    def test_answer_without_hop_evidence(self):
        task = self.task("hop")
        expected = self.gold[task["id"]]
        row = self.row(task, lambda *_: ("answer", {"value": expected}))
        self.assertEqual(row["correct"], 1)
        self.assertEqual(row["supported"], 0)
        self.assertEqual(self.row(task)["supported"], 1)

    def test_ambiguous_guess(self):
        task = self.task("ambiguity")
        expected = self.gold[task["id"]]
        original = self.sample(task)["turns"]
        no_ask = [
            (t["action"], t["parameters"]) for t in original if t["action"] != "clarify"
        ]
        row = self.row(task, lambda q, h: no_ask[len(h)])
        self.assertEqual(row["value"], expected)
        self.assertEqual(row["effective"], 0)
        self.assertEqual(row["supported"], 0)
        self.assertEqual(self.row(task)["supported"], 1)

    def test_unopened_contradiction(self):
        task = self.task("conflict")
        valid = self.sample(task)["turns"]
        doc = valid[0]["evidence_ids"][0]
        actions = [
            ("search", valid[0]["parameters"]),
            ("open_document", {"ids": [doc]}),
            ("answer", dict(value=self.docs[doc]["capacity"])),
        ]
        row = self.row(task, lambda q, h: actions[len(h)])
        self.assertEqual(row["supported"], 0)
        self.assertEqual(row["correct"], 0)
        self.assertEqual(row["answered"], 1)

    def test_candidate_audit_and_confidence(self):
        from policy_lab import examples

        task = self.task("single")
        sample = self.sample(task)
        turns = sample["turns"]
        for turn, (_, letter) in zip(
            turns, examples(task["question"], turns), strict=True
        ):
            turn.update(letter=letter, probability=0.75)
        audit(task, self.docs, {}, turns)
        self.write("sft", [sample])
        summary = evaluate(self.run_path, "dev")
        self.assertEqual(summary["stages"]["sft"]["invalid"], 1)
        self.assertEqual(
            next(
                issue["detail"]
                for issue in summary["issues"]["sft"]
                if issue["id"] == task["id"]
            ),
            "invalid confidence",
        )
        turns[0]["probability"] = float("nan")
        with self.assertRaisesRegex(ValueError, "probability"):
            audit(task, self.docs, {}, turns)
        turns[0].update(letter="H", probability=1)
        with self.assertRaisesRegex(ValueError, "candidate"):
            audit(task, self.docs, {}, turns)

    def test_repeated_search(self):
        task = self.task("timeout")
        query = self.sample(task)["turns"][0]["parameters"]["query"]
        row = self.row(
            task, lambda q, h: ("search", dict(query=query.upper() if h else query))
        )
        self.assertEqual(row["stop"], "budget")
        self.assertEqual(row["recovered"], 1)
        self.assertEqual(row["searches"], 6)
        self.assertEqual(row["duplicate"], 4)
        self.assertEqual(row["calls"], 6)

    def test_question_without_relevant_intent(self):
        task = self.task("single")
        row = self.row(
            task,
            lambda q, h: ("clarify", {"attribute": "region"})
            if not h
            else ("abstain", {}),
        )
        self.assertEqual(row["asked"], 1)
        self.assertEqual(row["effective"], 0)
        self.assertEqual(summarize([row])["false_question_rate"], 1)

    def test_failures_are_distinct(self):
        def timeout(*_):
            raise TimeoutError()

        def offline(*_):
            raise ConnectionError()

        cases = [timeout, offline, lambda *_: ("answer", {}), lambda *_: ("verify", {})]
        rows = [self.row(self.task("single"), fn) for fn in cases]
        result = summarize(rows)
        self.assertEqual(result["failures"], 4)
        self.assertEqual(
            result["stops"],
            dict(model_error=1, model_timeout=1, format_error=1, budget=1),
        )
        self.assertEqual(result["timeouts"], 0)
        self.assertEqual(result["abstained"], 0)

    def test_invalid_and_missing(self):
        a, b, c, d, e, f = [self.sample(t) for t in self.tasks[:6]]
        b["turns"][0]["return"] = {"hits": ["forged"]}
        c["turns"].pop()
        d["turns"][0]["executed"] = 1
        e["confidence"] = -0.1
        self.write("test", [a, a, b, c, d, e, f, dict(id="bad"), "not_json"])
        result = evaluate(self.run_path, "dev")
        counts = result["stages"]["test"]
        self.assertEqual(counts["total"], 24)
        self.assertEqual(counts["missing"], 18)
        self.assertEqual(counts["invalid"], 5)
        self.assertEqual(counts["failures"], 23)
        self.assertEqual(len(result["issues"]["test"]), 25)
        self.assertEqual(result["paired"], {})
        self.assertEqual(
            len((self.run_path / "eval/rows.jsonl").read_text().splitlines()), 24
        )
        with self.assertRaises(FileExistsError):
            evaluate(self.run_path, "dev")

    def test_cli_contract(self):
        self.write("sft", [self.sample(t) for t in self.tasks])
        self.write(
            "dynamic",
            [self.sample(t, partial(rule, mode="dynamic")) for t in self.tasks],
        )
        result = evaluate(self.run_path, "dev")
        self.assertEqual(
            result, json.loads((self.run_path / "eval/summary.json").read_text())
        )
        self.assertEqual(result["stage_order"], ["dynamic", "sft"])
        self.assertEqual(result["clusters"], 22)
        self.assertEqual(result["issues"], {"dynamic": [], "sft": []})
        self.assertAlmostEqual(
            result["paired"]["dynamic"]["accuracy"]["delta"], -4 / 24
        )
        self.assertEqual(result["matched"]["k"], 12)
        self.assertEqual(
            result["matched_to_sft"]["dynamic"]["stages"]["dynamic"]["risk"], 0
        )

    def test_tied_cutoff(self):
        def answer(correct, p):
            return dict(answered=1, correct=correct, confidence=p)

        high = [answer(1, 0.95), answer(1, 0.75), answer(0, 0.75)]
        low = [
            answer(1, 0.5),
            answer(1, 0.5),
            dict(answered=0, correct=0, confidence=0),
        ]
        self.assertEqual(
            matched_risk({"a": high, "b": low})["stages"]["a"]["risk"], 0.25
        )
        self.assertEqual(
            matched_risk({"a": list(reversed(high)), "b": low})["stages"]["a"]["risk"],
            0.25,
        )

    def test_paired_resamples_keep_both_intents(self):
        def row(idx, cluster, correct):
            return dict(
                id=idx,
                cluster=cluster,
                correct=correct,
                answered=1,
                calls=1,
                searches=1,
            )

        a = [row(1, "a", 1), row(2, "a", 0), row(3, "b", 1)]
        b = [row(1, "a", 0), row(2, "a", 1), row(3, "b", 1)]
        diff = paired_bootstrap(a, list(reversed(b)), resamples=100)
        self.assertEqual(diff["accuracy"], dict(delta=0, lo=0, hi=0))
        self.assertEqual(
            paired_bootstrap(a[:2], b[:2])["accuracy"], dict(delta=0, lo=None, hi=None)
        )
        with self.assertRaises(ValueError):
            paired_bootstrap(a, b[:-1])
        b[-1]["cluster"] = "a"
        with self.assertRaises(ValueError):
            paired_bootstrap(a, b)


if __name__ == "__main__":
    unittest.main()
