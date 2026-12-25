from pathlib import Path
import tempfile
import unittest
import hashlib
import json
import contextlib
from io import StringIO

from sciq_audit import group_advantages, verify_mask, verify_actions
from sciq_eval import evaluate
from sciq_compare import select_cutoff, simulate, check_unseen
from sciq_data import load_rows
from sciq_review import replay


class RecordsTest(unittest.TestCase):
    def test_first_decision_invariant_across_indexes(self):
        a = {"q": [dict(code="E", doc="one", probability=0.51, tokens=95)]}
        b = {"q": [dict(a["q"][0], doc="two")]}
        check_unseen("sft_agent", a, b)
        b["q"][0]["probability"] = 0.50
        with self.assertRaises(ValueError):
            check_unseen("sft_agent", a, b)
        with self.assertRaises(ValueError):
            check_unseen("grpo_closed", {"q": [{"code": "A"}]}, {"q": [{"code": "C"}]})

    def test_unicode_line_separator_in_passage(self):
        with tempfile.TemporaryDirectory() as temp:
            self.row["hits"][0]["text"] = "first\u2028second"
            path = Path(temp) / "test.jsonl"
            path.write_bytes(json.dumps(self.row, ensure_ascii=False).encode() + b"\n")
            self.assertEqual(load_rows(path.parent, "test"), [self.row])

    def test_cutoff_is_validation_budgeted(self):
        rows = [{"id": i, "gold": "B"} for i in range(4)]
        trace = {
            "base_closed": {
                i: [dict(code="A", probability=p)]
                for i, p in enumerate([0.3, 0.45, 0.65, 0.95])
            },
            "base_top1": {i: [{"code": "E"}, {"code": "B"}] for i in range(4)},
        }
        cutoff = select_cutoff(rows, trace)
        self.assertEqual(cutoff, 0.31)
        report = simulate(rows, trace, cutoff)
        self.assertEqual(report["searches"], 1)
        self.assertEqual(report["correct"], 1)
        for row in rows:
            row["gold"] = "A"
        self.assertEqual(simulate(rows, trace, cutoff)["searches"], 1)
        self.assertEqual(select_cutoff(rows, trace), 0)

    def setUp(self):
        self.row = dict(
            id="q1",
            question="Example",
            options=["one", "two", "three", "four"],
            gold="B",
            support_id="h1",
            hits=[dict(id="h1", text="Reading one.", score=3.2)],
        )
        self.steps = [
            dict(code="E", doc="h1", probability=1.0, tokens=0, old_logp=-1.4),
            dict(code="B", doc=None, probability=0.65, tokens=81, old_logp=-0.4),
        ]

    def test_audit_checks_query_and_gold(self):
        rec = dict(id="q1", outcome=1.0, search_cost=-0.08, steps=self.steps)
        self.assertEqual(verify_actions(self.row, rec, cost=0.08), 1)
        with self.assertRaises(ValueError):
            verify_actions(self.row, dict(rec, outcome=-1.0), cost=0.08)
        self.steps[0]["doc"] = "other"
        with self.assertRaises(ValueError):
            verify_actions(self.row, rec, cost=0.08)

    def test_audit_supervision(self):
        rec = dict(id="q1", predictions=[["A", 0.81], ["B", 0.89]], steps=self.steps)
        self.assertEqual(verify_actions(self.row, rec), 1)
        rec["predictions"][0] = ["B", 0.98]
        with self.assertRaises(ValueError):
            verify_actions(self.row, rec)

    def test_token_mask(self):
        step = dict(
            span=[2, 3],
            token_id=75,
            response_mask=[0, 0, 1],
            prompt_sha256=hashlib.sha256(b"[100,105]").hexdigest(),
        )
        verify_mask(step, (100, 105), 75)
        with self.assertRaises(ValueError):
            verify_mask(step, (200, 105), 75)
        step["response_mask"][1] = 1
        with self.assertRaises(ValueError):
            verify_mask(step, (100, 105), 75)

    def test_price_alone_breaks_tie(self):
        row = dict(outcome=1.0, search_cost=0.0)
        self.assertEqual(group_advantages([row] * 4), [0.0] * 4)
        v = group_advantages([row, dict(row, search_cost=-0.08)])
        self.assertGreater(v[0], 0.0)
        self.assertAlmostEqual(v[0], -v[1])

    def test_offline_case_rejects_altered_prediction(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            run = data / "run"
            (run / "predictions").mkdir(parents=True)
            (data / "test.jsonl").write_text(json.dumps(self.row))
            p = run / "predictions/base_top1.jsonl"
            p.write_text(json.dumps(dict(id="q1", steps=self.steps)))
            c = run / "predictions/base_closed.jsonl"
            c.write_text(
                json.dumps(dict(id="q1", steps=[dict(self.steps[-1], code="C")]))
            )
            evaluate(data, run)
            with contextlib.redirect_stdout(StringIO()) as out:
                replay(data, run)
            self.assertIn("read #1 -> B", out.getvalue())
            with self.assertRaises(ValueError):
                replay(data, run, case=2)
            p.write_text("")
            with self.assertRaises(ValueError):
                replay(data, run, case=1)


if __name__ == "__main__":
    unittest.main()
