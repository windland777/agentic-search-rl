"""Fast negative tests for training log replay without transformers or weights."""

import unittest

from audit_lab import Labels, digest, replay
from corpus_lab import make_split
from policy_lab import options


class StubLabels(Labels):
    def __init__(self):
        self.ids = {"H": 39}

    def prompt(self, state):
        return list(state.text.encode("utf8"))


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.docs, tasks, intents, _ = make_split("train")
        self.task = tasks[0]
        self.intent = intents[self.task["id"]]
        self.labels = StubLabels()
        state, _ = options(self.task["question"], [])
        prompt = self.labels.prompt(state)
        self.step = dict(
            code="H",
            menu=state.allowed,
            action="abstain",
            params={},
            error=None,
            redundant=False,
            token_id=39,
            old_logp=-0.4,
            span=[len(prompt), len(prompt) + 1],
            prompt_sha256=digest(prompt),
            response_mask=[0] * len(prompt) + [1],
        )
        self.logps = {}

    def play(self, *steps):
        return replay(
            self.task,
            self.docs,
            self.intent,
            list(steps),
            self.labels,
            "test",
            self.logps,
        )

    def test_action_fields(self):
        turns, path = self.play(self.step)
        self.assertEqual(len(path), 1)
        self.assertEqual(turns[0]["stop_reason"], "abstain")
        for field, bad in dict(
            menu="H",
            code="A",
            token_id=38,
            error="timeout",
            redundant=True,
            span=[0, 1],
            prompt_sha256="changed",
            response_mask=[1] + self.step["response_mask"][1:],
        ).items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.play({**self.step, field: bad})

    def test_invalid_trajectory(self):
        for steps in (
            [],
            [self.step] * 2,
            [dict(self.step, params={"extra": 1})],
            [dict(self.step, action="search", params={"query": "Project1234"})],
        ):
            with self.assertRaises(ValueError):
                self.play(*steps)

    def test_sampling_forward(self):
        self.play(self.step)
        for invalid in [float("nan"), 1.0, -0.7]:
            with self.assertRaises(ValueError):
                self.play(dict(self.step, old_logp=invalid))


if __name__ == "__main__":
    unittest.main()
