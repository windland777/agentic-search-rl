"""The model never gets the reference label, source linkage or unseen text."""

import math
import unittest

from sciq_policy import action_record, forced_answer, observe, reward, teacher, view


class SciencePolicyTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            id="secret-id",
            question="Which is the unit of frequency?",
            options=["joule", "watt", "hertz", "second"],
            gold="C",
            support_id="p123456",
            hits=[
                dict(id="p123456", text="Secret passage one", score=8.0),
                dict(id="p789", text="Secret passage two", score=3.0),
            ],
        )
        self.q = observe(self.row, str)

    def test_no_gold_in_prompt(self):
        alternative = observe(
            dict(self.row, gold="A", id="another", support_id=None), str
        )
        self.assertEqual(self.q, alternative)
        for depth in range(3):
            text = view(self.q, depth).text
            self.assertNotIn("p123456", text)
            self.assertNotIn("secret-id", text)
            self.assertEqual(text.count("Secret passage"), depth)
            self.assertEqual(
                view(self.q, depth).allowed, "ABCD" if depth == 2 else "ABCDE"
            )
        self.assertNotIn("passage two", view(self.q, 1).text)

    def test_empty_hits_are_not_reads(self):
        row = dict(self.row, hits=[])
        q = observe(row, str)
        self.assertEqual(view(q, 0).allowed, "ABCD")
        with self.assertRaises(ValueError):
            action_record(row, 0, "E", 1.0, 1)
        self.assertEqual(teacher([("D", 0.4)], "A"), 0)

    def test_order_and_budget(self):
        self.assertEqual(action_record(self.row, 1, "E", 0.8, 12)["doc"], "p789")
        self.assertIsNone(action_record(self.row, 1, "C", 0.8, 12)["doc"])
        with self.assertRaises(ValueError):
            action_record(self.row, 2, "E", 1.0, 10)
        with self.assertRaises(ValueError):
            view(self.q, 3)

    def test_control_mask(self):
        code, p = forced_answer([0.0, math.log(3), 0.0, 0.0, 100.0])
        self.assertEqual(code, "B")
        self.assertAlmostEqual(p, 0.5)

    def test_train_only_teacher(self):
        self.assertEqual(teacher([("C", 0.9)], "C"), 0)
        self.assertEqual(teacher([("C", 0.8), ("C", 0.9)], "C"), 1)
        self.assertEqual(teacher([("A", 0.9), ("D", 0.7), ("C", 0.8)], "C"), 2)
        self.assertEqual(teacher([("A", 0.8), ("D", 0.7), ("B", 0.9)], "C"), 1)

    def test_grpo_return(self):
        self.assertEqual(reward("C", "C", 0, 0.08), (1.0, 0.0))
        self.assertEqual(reward("A", "C", 2, 0.08), (-1.0, -0.16))
        self.assertGreater(
            sum(reward("C", "C", 2, 0.08)), sum(reward("A", "C", 0, 0.08))
        )
        with self.assertRaises(ValueError):
            reward("E", "A", 2, 0.08)


if __name__ == "__main__":
    unittest.main()
