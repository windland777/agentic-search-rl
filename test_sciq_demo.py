"""The report uses aggregates only. Unit fixtures contain no questions or predictions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sciq_demo import check_pools, collect, generate


def stage(correct, counts, invalid=0):
    total = sum(counts) + invalid
    searches = counts[1] + 2 * counts[2]
    return dict(
        total=total,
        correct=correct,
        accuracy=correct / total,
        invalid=invalid,
        searches=searches,
        search_counts=counts,
        searches_per_task=searches / total,
        calls_per_correct=searches / correct if correct else None,
    )


class SciqDemoTests(unittest.TestCase):
    def setUp(self):
        self.summary = dict(
            stages={
                "sft_agent": stage(3, [0, 4, 0]),
                "grpo_agent": stage(2, [2, 0, 1], invalid=1),
            },
            bootstrap=dict(clusters=3, resamples=2000),
            paired={
                "sft_agent": {
                    "grpo_agent": dict(
                        wins=0,
                        losses=1,
                        ties=3,
                        accuracy=dict(delta=-0.25, lo=-0.5, hi=0.0),
                        searches_per_task=dict(delta=-0.5, lo=-1, hi=1),
                    )
                }
            },
        )

    def test_counts_and_changes(self):
        data = collect(self.summary)
        self.assertEqual(data["total"], 4)
        self.assertEqual(data["stages"]["grpo_agent"]["invalid"], 1)
        diff = data["paired"]["sft_agent"]["grpo_agent"]
        self.assertEqual(diff["losses"], 1)
        self.assertEqual(diff["searches"], [-1, 1])

    def test_bad_totals(self):
        s = self.summary["stages"]["grpo_agent"]
        for key, value in (
            ("total", 5),
            ("invalid", 2),
            ("calls_per_correct", 2),
            ("search_counts", [2, 1, 0]),
        ):
            with self.subTest(key=key):
                old = s[key]
                s[key] = value
                with self.assertRaises(ValueError):
                    collect(self.summary)
                s[key] = old
        self.summary["paired"]["sft_agent"]["grpo_agent"]["wins"] = 2
        with self.assertRaises(ValueError):
            collect(self.summary)

    def test_optional_fields_and_bad_stage(self):
        summary = dict(split="valid", stages={"other_model": stage(0, [2, 0, 0])})
        self.assertEqual(collect(summary)["stages"]["other_model"]["correct"], 0)
        summary["stages"]["</script>"] = summary["stages"].pop("other_model")
        with self.assertRaises(ValueError):
            collect(summary)

    def test_evidence_counts(self):
        groups = {
            key: dict(correct=0, searches=0, total=0)
            for key in ("top1", "top2", "miss", "no_support")
        }
        groups["top1"] = dict(total=4, correct=3, searches=4)
        self.summary["stages"]["sft_agent"]["by_support"] = groups
        row = collect(self.summary)["stages"]["sft_agent"]
        self.assertEqual(row["evidence"][0], groups["top1"])
        groups["miss"]["total"] = 1
        with self.assertRaises(ValueError):
            collect(self.summary)

    def test_offline_output_without_raw_fields_or_overwrite(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "input.json"
            html = Path(temp) / "demo.html"
            self.summary["path"] = str(source)
            self.summary["stages"]["sft_agent"]["private"] = "</script>FORBIDDEN"
            source.write_text(json.dumps(self.summary), encoding="utf8")
            generate(source, html)
            page = html.read_text(encoding="utf8")
            self.assertNotIn("FORBIDDEN", page)
            self.assertNotIn("input.json", page)
            self.assertNotIn("<script src=", page)
            self.assertIn("CC BY-NC 3.0", page)
            start = '<script type="application/json" id="results">'
            payload = json.loads(page.split(start)[1].split("</script>")[0])
            self.assertEqual(payload, collect(self.summary))
            with self.assertRaises(FileExistsError):
                generate(source, html)

    def test_optional_strict_pool(self):
        self.summary["support"] = dict(labeled=3, top1=1, top2=1)
        strict = dict(
            stages={
                "sft_agent": stage(2, [2, 2, 0]),
                "grpo_agent": stage(2, [1, 3, 0]),
            },
            support=dict(labeled=3, top1=0, top2=0),
            private="PRIVATE",
        )
        with TemporaryDirectory() as temp:
            source = Path(temp) / "input.json"
            training = Path(temp) / "training.json"
            html = Path(temp) / "demo.html"
            source.write_text(json.dumps(self.summary), encoding="utf8")
            training.write_text(json.dumps(strict), encoding="utf8")
            generate(source, html, strict=training)
            page = html.read_text(encoding="utf8")
            self.assertNotIn("PRIVATE", page)
            start = '<script type="application/json" id="results">'
            payload = json.loads(page.split(start)[1].split("</script>")[0])
            self.assertEqual(payload.pop("strict"), collect(strict))
            self.assertEqual(payload, collect(self.summary))

    def test_strict_pool_checks(self):
        self.summary["support"] = dict(labeled=3, top1=2, top2=1)
        primary = collect(self.summary)
        original = collect(dict(self.summary, support=dict(labeled=3, top1=0, top2=0)))
        check_pools(primary, original)
        for changes in (
            dict(total=5),
            dict(split="valid"),
            dict(stages={}),
            dict(recall=dict(first=1, second=0, labeled=3)),
            dict(recall=dict(first=0, second=0, labeled=4)),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_pools(primary, dict(original, **changes))


if __name__ == "__main__":
    unittest.main()
