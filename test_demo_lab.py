"""Offline replay checks. The fixtures are real rule episodes from the dev split."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from corpus_lab import make_split
from demo_lab import collect, write_demo, compact_summary
from eval_lab import evaluate
from policy_lab import predict


class DemoTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.path = self.run / "predictions" / "full.jsonl"
        self.path.parent.mkdir()
        docs, tasks, intents, _ = make_split("dev")
        with self.path.open("x", encoding="utf8") as file:
            for item in predict("full", docs, tasks, intents):
                item["turns"][0]["debug"] = str(self.run / "private-weights")
                print(json.dumps(item), file=file)
        self.summary = evaluate(self.run, "dev")

    def test_offline_replay(self):
        data = collect(self.run)
        self.assertEqual(data["stages"], ["full"])
        self.assertEqual(len(data["tasks"]), self.summary["n"])
        grouped = {}
        for task, row in zip(data["tasks"], data["rows"]["full"]):
            if task["region"]:
                grouped.setdefault(task["question"], set()).add(row["value"])
                question = next(t for t in row["turns"] if t["action"] == "clarify")
                self.assertEqual(task["region"], question["result"]["region"])
                self.assertEqual(task["gold"], row["value"])
            if task["kind"] == "timeout":
                self.assertEqual(row["turns"][0]["error"], "timeout")
                self.assertTrue(row["recovered"])
        self.assertTrue(grouped)
        self.assertTrue(all(len(values) == 2 for values in grouped.values()))
        output = self.run / "demo.html"
        write_demo(data, output)
        page = output.read_text(encoding="utf8")
        self.assertNotIn("private-weights", page)
        self.assertNotIn("__SEARCH_RESULTS__", page)
        self.assertNotIn("<script src=", page)
        start = '<script type="application/json" id="results">'
        self.assertEqual(json.loads(page.split(start)[1].split("</script>")[0]), data)
        with self.assertRaises(FileExistsError):
            write_demo(data, output)

    def test_disagreeing_summary_fails_closed(self):
        self.summary["stages"]["full"]["correct"] += 1
        path = self.run / "eval" / "summary.json"
        path.write_text(json.dumps(self.summary), encoding="utf8")
        with self.assertRaises(ValueError):
            collect(self.run)

    def test_risk_pair_survives_unrelated_abstainer(self):
        self.summary["matched"] = {"k": 0}
        self.summary["matched_to_sft"] = {
            "full": {"k": 4, "stages": {"sft": {"risk": 0.25}, "full": {"risk": 0.0}}}
        }
        data = compact_summary(self.summary, ["full"])
        self.assertEqual(
            data["comparisons"]["full"], {"k": 4, "risk": 0.0, "reference": 0.25}
        )

    def test_changed_predictions_rejected(self):
        lines = self.path.read_bytes().splitlines()
        self.path.write_bytes(b"\n".join(lines[1:]))
        with self.assertRaises(ValueError):
            collect(self.run)

    def test_json_cannot_close_script(self):
        output = self.run / "demo.html"
        write_demo({"field": "</script><script>boom</script>"}, output)
        page = output.read_text(encoding="utf8")
        self.assertNotIn("<script>boom", page)
        self.assertIn("\\u003cscript\\u003eboom", page)


if __name__ == "__main__":
    unittest.main()
