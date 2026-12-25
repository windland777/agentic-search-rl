"""Offline invariants of the policy interface, including full teacher round-trips."""

import unittest

from corpus_lab import make_split, teachers
from policy_lab import MAX_TOOLS, Pending, examples, interact, options, rollouts


class AlwaysSearch:
    def sample(self, states, temperature):
        return [
            dict(
                state=s,
                letter="A" if "A" in s.allowed else "H",
                tokens=1,
                model_ms=0,
                probability=1.0,
            )
            for s in states
        ]


class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.tasks, cls.intents, cls.gold = make_split("train")
        cls.task = {t["id"]: t for t in cls.tasks}

    def test_round_trip_teacher_actions(self):
        rows, stats = teachers()
        count = 0
        for row in rows:
            t = self.task[row["id"]]
            prefix = [
                dict(state=s, letter=k, tokens=1)
                for s, k in examples(t["question"], row["turns"])
            ]
            turns = interact(t, self.docs, self.intents[t["id"]], prefix)
            fields = ("action", "parameters", "tool_error", "return", "stop_reason")
            for new, original in zip(turns, row["turns"], strict=True):
                self.assertEqual(
                    [new[k] for k in fields], [original[k] for k in fields]
                )
            count += len(turns)
        self.assertEqual(count, stats["actions"])
        self.assertEqual(count, 448)

    def test_intent_only_visible_after_question(self):
        t = next(t for t in self.tasks if t["kind"] == "ambiguity")
        pair = [u for u in self.tasks if u["question"] == t["question"]]
        self.assertEqual(len(pair), 2)

        def pending(task, prefix):
            with self.assertRaises(Pending) as r:
                interact(task, self.docs, self.intents[task["id"]], prefix)
            return r.exception.args[0]

        a, b = (pending(task, []) for task in pair)
        self.assertEqual(a, b)
        self.assertEqual(a.allowed, "ACH")
        self.assertNotIn(t["id"], a.text)
        seen = []
        for task in pair:
            ask = pending(task, [dict(state=a, letter="C", tokens=1)])
            self.assertNotIn("C", ask.allowed)
            self.assertIn("G", ask.allowed)
            self.assertNotIn("E", ask.allowed)
            self.assertNotIn("F", ask.allowed)
            seen.append(ask)
        self.assertNotEqual(*seen)

    def test_search_alone_cannot_yield_answer(self):
        task = next(t for t in self.tasks if t["kind"] == "single")
        s, _ = options(task["question"], [])
        with self.assertRaises(Pending) as req:
            interact(task, self.docs, {}, [dict(state=s, letter="A", tokens=1)])
        self.assertEqual(req.exception.args[0].allowed, "ABCH")

    def test_budget_and_neutral_failed_search(self):
        task = next(t for t in self.tasks if t["kind"] == "timeout")
        batch = rollouts(AlwaysSearch(), [task], self.docs, self.intents, group=3)
        self.assertEqual(len(batch), 3)
        for _, turns, prefix in batch:
            self.assertEqual(len(turns), MAX_TOOLS + 1)
            self.assertEqual(prefix[-1]["state"].allowed, "H")
            self.assertEqual(turns[0]["tool_error"], "timeout")
            self.assertFalse(turns[1]["redundant"])
            self.assertTrue(turns[2]["redundant"])
            self.assertEqual(turns[-1]["stop_reason"], "abstain")

    def test_rejects_a_changed_prefix(self):
        task = self.tasks[0]
        other = next(t for t in self.tasks if task["question"] != t["question"])
        state, _ = options(other["question"], [])
        turns = interact(task, self.docs, {}, [dict(state=state, letter="A", tokens=1)])
        self.assertEqual(turns[-1]["stop_reason"], "format_error")
        self.assertEqual(turns[-1]["tool_error"], "Observation changed on replay")
        self.assertFalse(turns[-1]["executed"])


if __name__ == "__main__":
    unittest.main()
