"""Exercise real gradients on tiny CPU tensors. No model download."""

import math
import unittest
from importlib.util import find_spec
from unittest.mock import patch
from policy_lab import State
from opd_teacher import payload, letters

TRAIN = all(find_spec(x) for x in ("torch", "verl", "peft", "transformers"))
if TRAIN:
    import torch
    from credit_lab import estimate
    from opd_train import teacher_logp, reverse_kl, online_batch


class Contract(unittest.TestCase):
    def test_measuring_read_effects_keeps_both_events(self):
        from sciq_eval import Result
        from opd_report import read_effects

        x = read_effects([Result(0, 2)], [Result(0)], [Result(1, 1)])
        self.assertEqual(
            x, dict(reads_correcting=1, reads_harming=1, ineffective_read_rate=0.5)
        )
        none = read_effects([Result(1)], [Result(1)], [Result(0, 1)])
        self.assertIsNone(none["ineffective_read_rate"])

    def test_logged_bad_probabilities_rejected(self):
        from opd_report import check_probs

        item = dict(
            code="D",
            allowed="ABCD",
            student_p=[0.2] * 5,
            teacher_p=[0.2] * 5,
            student_logp=[math.log(0.2)] * 5,
            teacher_logp=[math.log(0.2)] * 5,
            kl=0,
        )
        with self.assertRaisesRegex(ValueError, "illegal action"):
            check_probs(item)

    def test_visible_fields_only(self):
        s = State("Question\nE. Read next result", "ABCDE")
        self.assertEqual(payload(s), dict(text=s.text, allowed="ABCDE"))
        with self.assertRaises(ValueError):
            payload(State("Question", "ABCDE"))

    def test_bad_tokenizer(self):
        class Split:
            def encode(self, action, **kwargs):
                return [0, 1]

        with self.assertRaises(ValueError):
            letters(Split())


@unittest.skipUnless(TRAIN, "Use the WSL environment")
class OPD(unittest.TestCase):
    def test_asymmetry_gradient_and_mask(self):
        logits = torch.tensor([[0.6, 0.2, 0.1, 0.1, 1.0]]).log().requires_grad_()
        teacher = torch.tensor([[0.3, 0.4, 0.2, 0.1, 1.0]]).log().requires_grad_()
        mask = torch.tensor([[True] * 4 + [False]])
        p = logits.masked_fill(~mask, -1e9).log_softmax(-1)
        q = teacher_logp(teacher, ["ABCD"], logits.device)
        kl = reverse_kl(p, q)
        self.assertAlmostEqual(kl.item(), 0.3 * math.log(2), places=6)
        self.assertAlmostEqual(kl.item(), reverse_kl(q, p).item(), places=6)
        # This first distribution happens to be symmetric in KL. A second one is not.
        r = torch.tensor([[0.7, 0.1, 0.1, 0.1, 1.0]]).log().masked_fill(~mask, -1e9)
        self.assertAlmostEqual(reverse_kl(r, q).item(), 0.385164348, places=6)
        self.assertAlmostEqual(reverse_kl(q, r).item(), 0.438957822, places=6)
        kl.sum().backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(p[0, -1].exp().item(), 0.0)
        self.assertEqual(q[0, -1].exp().item(), 0.0)
        self.assertEqual(logits.grad[0, -1].item(), 0.0)
        self.assertGreater(logits.grad[0, 0].item(), 0.0)

    def test_nan_and_invalid_menu(self):
        for row, menu in [
            ([float("nan")] * 5, "ABCDE"),
            ([0] * 5, "ABCE"),
            ([0] * 4, "ABCDE"),
        ]:
            with self.assertRaises(ValueError):
                teacher_logp([row], [menu], "cpu")

    def test_only_sampled_path_reaches_teacher(self):
        param = torch.tensor([[0.0, 0.5, 1.0, 0.0, 0.0]], requires_grad=True)
        seen = []

        class Reader:
            micro = 4

            def encode(self, s):
                return (1, 2)

            def logprobs(self, states):
                return param.expand(len(states), -1).log_softmax(-1)

        class Tutor:
            def score(self, states):
                seen.extend(s.text for s in states)
                return [[0.0] * 5] * len(states)

        tasks = [
            (k, [State(k + str(d), "ABCDE") for d in range(3)]) for k in ("a", "b")
        ]
        with patch(
            "torch.multinomial",
            side_effect=[torch.tensor([[4], [1]]), torch.tensor([[0]])],
        ):
            rows = online_batch(Reader(), Tutor(), tasks, [1.0, 2.0, 2.0], 0)
        self.assertEqual(seen, ["a0", "b0", "a1"])
        self.assertEqual([r["weight"] for r in rows], [1.0, 1.0, 2.0])
        self.assertGreater(param.grad.norm().item(), 0.0)

    def test_divergent_prefixes_must_not_merge(self):
        for paths, actions in [
            ([list("axz"), list("bxz")], None),
            ([list("axz")] * 2, [list("AAA"), list("BAA")]),
        ]:
            values = estimate(
                "grpo_turn",
                ["q"] * 2,
                paths,
                [1, 1],
                [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                actions=actions,
            )
            self.assertEqual(values, [[0.0] * 3] * 2)

    def test_current_move_excluded_from_sibling_key(self):
        v = estimate(
            "grpo_turn",
            ["q"] * 2,
            [list("axy"), list("ax")],
            [1, 1],
            [[0.0, 1.0, 0.0], [0.0, 0.0]],
            actions=[list("ABA"), list("AA")],
        )
        self.assertTrue(v[0][1] > 0)
        self.assertEqual(list(map(len, v)), [3, 2])
        self.assertEqual(v[1][-1], 0.0)
