"""Small CPU tensors against pinned verl. Optional for the stdlib demo."""

from importlib.util import find_spec
import unittest

from corpus_lab import make_split
from policy_lab import predict

HAS_TRAIN = all(find_spec(pkg) for pkg in ("torch", "verl", "peft", "transformers"))
if HAS_TRAIN:
    from credit_lab import estimate, METHODS, rewards, pg_loss, torch
    from qwen_lab import pack


@unittest.skipUnless(HAS_TRAIN, "Requires the WSL training dependencies")
class CreditTest(unittest.TestCase):
    def test_tie_and_singleton_zero(self):
        for name in METHODS:
            z = estimate(
                name,
                ["a", "a", "b"],
                [["q"], ["q"], ["q"]],
                [1, 1, -1],
                [[0.0], [0.0], [0.0]],
            )
            self.assertEqual(z, [[0.0], [0.0], [0.0]])

    def test_tiny_process_only_difference(self):
        args = (
            ["a", "a"],
            [["s", "t"], ["s", "x", "z"]],
            [1.0, 1.0],
            [[0.02, 0.0], [0.0, 0.0, 0.0]],
        )
        outcome, total, turn = [estimate(name, *args) for name in METHODS]
        self.assertEqual(outcome, [[0.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertAlmostEqual(total[0][0], 0.7070568, places=5)
        self.assertEqual(total[0][0], total[0][-1])
        self.assertAlmostEqual(total[1][2], -0.7070568, places=5)
        self.assertAlmostEqual(turn[0][0], 0.1767642, places=5)
        self.assertEqual(turn[0][-1], 0)
        self.assertEqual(turn[1][1:], [0, 0])

    def test_distinct_prompts_are_not_siblings(self):
        z = estimate(
            "grpo_turn",
            ["a", "a"],
            [["p", "e"], ["q", "e"]],
            [1.0, 1.0],
            [[0.08, 0.0], [-0.08, 0.0]],
        )
        self.assertEqual(z, [[0.0, 0.0], [0.0, 0.0]])

    def test_variable_length_terminal_anchor(self):
        args = (
            ["a", "a"],
            [["p", "q", "r"], ["p"]],
            [1.0, -1.0],
            [[0.0, 0.0, 0.0], [0.0]],
        )
        a, b = estimate("grpo_turn", *args)
        self.assertAlmostEqual(a[0], 0.81 * a[2])
        self.assertAlmostEqual(a[2], -b[0])
        self.assertTrue(a[2] > a[0] > 0)

    def test_wrong_shape_is_an_error(self):
        with self.assertRaises(ValueError):
            estimate("grpo_sum", ["a"], [["s", "x"]], [1.0], [[0.0]])

    def test_no_positive_reward_for_raw_hit_or_lucky_guess(self):
        docs, tasks, intents, gold = make_split("train")
        task = next(t for t in tasks if t["kind"] == "ambiguity")
        turns = next(predict("fixed", docs, [task], intents))["turns"]
        guessed = turns[-1]["parameters"]["value"]
        outcome, parts = rewards(task["question"], turns, guessed)
        self.assertEqual(outcome, -1.0)
        self.assertEqual(sum(p["support"] for p in parts), 0.0)

    def test_fault_retry_and_only_one_support_bonus(self):
        docs, tasks, intents, gold = make_split("train")
        task = next(t for t in tasks if t["kind"] == "timeout")
        turns = next(predict("full", docs, [task], intents))["turns"]
        seq = turns[:3] + turns[2:3] + turns[3:]
        outcome, parts = rewards(task["question"], seq, gold[task["id"]])
        self.assertEqual(outcome, 1.0)
        self.assertEqual(
            [sum(p.values()) for p in parts], [0.0, 0.0, 0.08, 0.0, 0.0, 0.0]
        )

    def test_abstention_needs_evidence(self):
        docs, tasks, intents, gold = make_split("train")
        task = next(t for t in tasks if t["kind"] == "conflict")
        turns = next(predict("full", docs, [task], intents))["turns"]
        self.assertEqual(rewards(task["question"], turns, None)[0], 0.5)
        self.assertEqual(rewards(task["question"], turns[-1:], None)[0], -0.5)

    def test_mask_prompt_pad_and_truncation(self):
        x, m = pack([[111, 222, 333], [111]], [44, 55], 0)
        self.assertEqual(x, [[111, 222, 333, 44], [111, 55, 0, 0]])
        self.assertEqual(m, [[0, 0, 0, 1], [0, 1, 0, 0]])
        for p in ([], [[]], [[111] * 512]):
            with self.assertRaises(ValueError):
                pack(p, [44], 0)

    def test_clipping_and_masked_gradient(self):
        x = torch.tensor([[0.0], [-0.5], [-0.5]], requires_grad=True)
        loss, frac, _ = pg_loss(
            x,
            torch.full_like(x, -0.5),
            torch.tensor([[1.0], [-1.0], [1.0]]),
            torch.tensor([[1.0], [1.0], [0.0]]),
        )
        loss.backward()
        self.assertAlmostEqual(loss.item(), -0.1)
        self.assertAlmostEqual(frac.item(), 0.5)
        self.assertEqual(x.grad.tolist(), [[0.0], [0.5], [0.0]])


if __name__ == "__main__":
    unittest.main()
