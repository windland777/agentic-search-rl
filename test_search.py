import unittest

from search_agent import advantages, episode, fixtures, loss_mask, rule


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.d, self.t, self.i, self.g = fixtures()

    def run_case(self, n, budget=6):
        return episode(
            self.t[n],
            self.d,
            self.i[self.t[n]["id"]],
            lambda q, h: rule(q, h, "full"),
            n == 8,
            budget,
        )

    def test_equal(self):
        self.assertEqual(advantages([1, 1]), [0, 0])

    def test_single(self):
        self.assertEqual(advantages([1]), [0])

    def test_scale(self):
        self.assertAlmostEqual(advantages([1, 1.02])[0], -1)

    def test_unscaled(self):
        self.assertAlmostEqual(advantages([1, 1.02], False)[1], 0.01)

    def test_masks(self):
        self.assertEqual(
            loss_mask([("assistant", [1, 2]), ("tool", [3]), ("padding", [0])]),
            [1, 1, 0, 0],
        )

    def test_variable(self):
        self.assertNotEqual(len(self.run_case(0)), len(self.run_case(4)))

    def test_retry(self):
        self.assertFalse(self.run_case(8)[1]["redundant"])

    def test_hidden(self):
        self.assertEqual(
            self.run_case(4)[:1][0]["return"], self.run_case(5)[:1][0]["return"]
        )

    def test_conflict(self):
        self.assertEqual(self.run_case(6)[-1]["action"], "abstain")

    def test_missing(self):
        self.assertEqual(self.run_case(11)[-1]["action"], "abstain")

    def test_budget(self):
        self.assertEqual(self.run_case(0, 0)[-1]["stop_reason"], "budget")

    def test_groups(self):
        for a, b in zip(self.t[::2], self.t[1::2]):
            self.assertEqual(a["split"], b["split"])

    def test_answers(self):
        self.assertEqual(
            [self.run_case(n)[-1]["parameters"]["value"] for n in (4, 5)], ["24", "25"]
        )

    def test_no_answers(self):
        from report import metrics

        self.assertIsNone(
            metrics([{"correct": 0, "answered": 0, "stop": "abstain"}])[
                "answered_accuracy"
            ]
        )

    def test_template_isolation(self):
        import re

        by_split = {}
        for task in self.t:
            template = re.sub(r"Project\d+|Atlas", "{entity}", task["question"])
            by_split.setdefault(task["split"], set()).add(template)
        self.assertFalse(by_split["dev"] & by_split["holdout"])

    def test_empty_metrics(self):
        from report import metrics

        self.assertIsNone(metrics([])["accuracy"])

    def test_blocked_search_not_executed(self):
        turn = self.run_case(1, 0)[-1]
        self.assertFalse(turn["executed"])
        self.assertFalse(turn["redundant"])

    def test_model_failure(self):
        def offline(*args):
            raise ConnectionError()

        offline.uses_model = True
        turn = episode(self.t[0], self.d, {}, offline)[0]
        self.assertIsNone(turn["tokens"])
        self.assertEqual(turn["stop_reason"], "model_error")

    def test_model_usage(self):
        turn = episode(self.t[0], self.d, {}, lambda *_: ("abstain", {}, 17))[0]
        self.assertEqual(turn["tokens"], 17)

    def test_policy_cannot_see_task_or_answer_before_clarifying(self):
        inputs = []

        def inspect_policy(question, history):
            if history:
                inputs.append((question, history))
                return "abstain", {}
            return "search", {"query": "Atlas"}

        for index in (4, 5):
            task = self.t[index]
            episode(task, self.d, self.i[task["id"]], inspect_policy)
        self.assertEqual(inputs[0], inputs[1])
        for key in ("task_id", "capacity", "gold", "intent"):
            self.assertNotIn(key, inputs[0][1][0])

    def test_bad_arguments(self):
        for action, params in [
            ("search", {"query": " "}),
            ("open_document", {"ids": []}),
            ("open_document", {"ids": ["Atlas east"]}),
            ("verify", {"answer": "24"}),
        ]:
            with self.subTest(action=action, params=params):
                step = episode(self.t[0], self.d, {}, lambda *_: (action, params))[0]
                self.assertEqual(step["stop_reason"], "format_error")
                self.assertFalse(step["executed"])

    def test_successful_repeats_and_failed_retries(self):
        actions = iter(
            [
                ("search", {"query": q})
                for q in ["Atlas", "Atlas", " atlas  ", "Atlas west"]
            ]
            + [("abstain", {})]
        )
        steps = episode(self.t[4], self.d, {}, lambda *_: next(actions), timeout=True)
        self.assertEqual(
            [s["redundant"] for s in steps], [False, False, True, False, False]
        )

    def test_clarification_limit(self):
        steps = episode(
            self.t[4],
            self.d,
            {"region": "east"},
            lambda *_: ("clarify", {"attribute": "region"}),
        )
        self.assertEqual(steps[0]["return"], {"region": "east"})
        self.assertEqual(steps[1]["stop_reason"], "format_error")
