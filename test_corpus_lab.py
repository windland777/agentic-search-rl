"""CPU-only checks for the synthetic corpus, split isolation and teacher filter."""

import hashlib
import json
import re
import unittest
from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
from itertools import combinations, product
from unittest.mock import patch

from corpus_lab import BUDGET, KINDS, SIZES, make_split, reject_reason, teachers
from search_agent import episode, policy_view, rule


def template(question):
    return re.sub(r"Project\d+", "{}", question)


def trigrams(text):
    letters = re.sub("[^a-z]", "", text.lower())
    return {letters[i : i + 3] for i in range(len(letters) - 2)}


class CatalogTests(unittest.TestCase):
    def test_frozen_contents(self):
        hashes = {
            "train": "71f932b1aa5c1e0d7ff28fb9094b7bd44b5fcd8335d450e311746489b47bee6d",
            "dev": "0e4e7c294380db6f9441e717e6d2d582f038527379ce11e7a8f154b542f46f9c",
            "test": "c26a8c8379428ff7c480430474ecd86bb4a98d122b9ce7bf55d0605b482267de",
        }
        for split, digest in hashes.items():
            payload = json.dumps(make_split(split), sort_keys=True).encode()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), digest)
        with self.assertRaises(ValueError):
            make_split("not-a-split")

    def test_no_id_entity_cluster_or_template_reuse(self):
        groups = {}
        for split in SIZES:
            docs, tasks, _, _ = make_split(split)
            entities = {d["topic"].split()[0] for d in docs.values()}
            for task in tasks:
                names = re.findall(r"\bProject\d{4}\b", task["question"])
                self.assertEqual(len(names), 1)
                entities.update(names)
            groups[split] = (
                entities,
                set(docs),
                {t["id"] for t in tasks},
                {t["cluster"] for t in tasks},
                {template(t["question"]) for t in tasks},
            )
        for x, y in combinations(groups.values(), 2):
            for left, right in zip(x, y, strict=True):
                self.assertTrue(left.isdisjoint(right))
            for a, b in product(x[-1], y[-1]):
                u, v = trigrams(a), trigrams(b)
                self.assertLess(len(u & v) / len(u | v), 0.8)

    def test_balanced_kinds_within_templates(self):
        for split, count in SIZES.items():
            docs, tasks, intents, gold = make_split(split)
            self.assertEqual(len(docs), count * 5 // 4)
            self.assertEqual(len(tasks), count)
            self.assertEqual(len({t["cluster"] for t in tasks}), count * 11 // 12)
            self.assertEqual({t["id"] for t in tasks}, set(intents))
            self.assertEqual(set(intents), set(gold))
            self.assertTrue(all(re.fullmatch(r"d[0-9a-f]{10}", k) for k in docs))
            histogram = defaultdict(Counter)
            for t in tasks:
                histogram[template(t["question"])][t["kind"]] += 1
                self.assertEqual(t["split"], split)
                self.assertEqual(bool(intents[t["id"]]), t["kind"] == "ambiguity")
                self.assertEqual(
                    gold[t["id"]] is None, t["kind"] in ("conflict", "missing")
                )
            self.assertEqual(len(histogram), 2)
            for h in histogram.values():
                self.assertEqual(h, {kind: count // 12 for kind in KINDS})

    def test_only_clarification_breaks_hidden_pair_symmetry(self):
        for split in SIZES:
            docs, tasks, intents, gold = make_split(split)
            pairs = defaultdict(list)
            for task in tasks:
                if task["kind"] == "ambiguity":
                    pairs[task["cluster"]].append(task)
            for a, b in pairs.values():
                self.assertEqual(a["question"], b["question"])
                self.assertNotEqual(intents[a["id"]], intents[b["id"]])
                self.assertNotEqual(gold[a["id"]], gold[b["id"]])
                traces = [
                    episode(t, docs, intents[t["id"]], partial(rule, mode="full"))
                    for t in (a, b)
                ]
                self.assertEqual(policy_view(traces[0][:1]), policy_view(traces[1][:1]))
                for t, trace in zip((a, b), traces):
                    self.assertEqual(trace[1]["action"], "clarify")
                    self.assertEqual(trace[1]["return"], intents[t["id"]])
                    self.assertEqual(trace[-1]["parameters"]["value"], gold[t["id"]])


class TeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, tasks, cls.intents, cls.gold = make_split("train")
        cls.tasks = {t["id"]: t for t in tasks}
        with patch("corpus_lab.make_split", wraps=make_split) as calls:
            rows, cls.stats = teachers()
            calls.assert_called_once_with("train")
        cls.records = {r["id"]: r["turns"] for r in rows}

    def example(self, kind):
        return next(k for k, t in self.tasks.items() if t["kind"] == kind)

    def check(self, k, turns):
        return reject_reason(
            self.tasks[k], self.docs, self.intents[k], self.gold[k], turns
        )

    def replay_actions(self, k, actions):
        return episode(
            self.tasks[k],
            self.docs,
            self.intents[k],
            lambda q, h: actions[len(h)],
            timeout=self.tasks[k]["kind"] == "timeout",
        )

    def test_rejection_accounting(self):
        self.assertEqual(len(self.records), 96)
        self.assertEqual(self.stats["candidates"], 288)
        self.assertEqual(self.stats["accepted"], len(self.tasks))
        self.assertEqual(sum(self.stats["rejected"].values()), 192)
        for policies in self.stats["by_policy"].values():
            self.assertEqual(sum(policies.values()), 96)
        self.assertEqual(self.stats["actions"], 448)
        self.assertEqual(self.stats["source_by_id"], dict.fromkeys(self.tasks, "full"))

    def test_all_approved_paths_replay_and_fit_budget(self):
        stops = Counter()
        for k, turns in self.records.items():
            self.assertLessEqual(len(turns), BUDGET + 1)
            self.assertIsNone(self.check(k, turns))
            stops[turns[-1]["stop_reason"]] += 1
        self.assertEqual(stops, {"answer": 64, "abstain": 32})

    def test_invalid_evidence_is_rejected(self):
        k = self.example("single")
        forged = deepcopy(self.records[k])
        forged[1]["evidence_ids"] = ["invented"]
        self.assertEqual(self.check(k, forged), "replay_mismatch")
        forged = deepcopy(self.records[k])
        forged[-2]["return"]["status"] = "conflict"
        self.assertEqual(self.check(k, forged), "replay_mismatch")

    def test_failed_retry_is_not_a_duplicate(self):
        k = self.example("timeout")
        trace = self.records[k]
        self.assertEqual(trace[0]["tool_error"], "timeout")
        self.assertEqual(trace[1]["parameters"], trace[0]["parameters"])
        self.assertFalse(trace[1]["redundant"])
        acts = [(t["action"], t["parameters"]) for t in trace]
        doubled = self.replay_actions(k, [acts[0], *acts])
        self.assertEqual(self.check(k, doubled), "redundant_search")
        self.assertEqual(self.check(k, doubled + doubled), "budget")

    def test_correct_guess_needs_support(self):
        k = self.example("hop")
        acts = [(t["action"], t["parameters"]) for t in self.records[k]]
        guessed = self.replay_actions(k, [acts[0], acts[-1]])
        self.assertEqual(self.check(k, guessed), "unverified")
        hidden = self.replay_actions(k, [acts[0], *acts[2:]])
        self.assertEqual(self.check(k, hidden), "ungrounded_query")

    def test_conflict_requires_opening_both_documents(self):
        k = self.example("conflict")
        acts = [(t["action"], t["parameters"]) for t in self.records[k]]
        no_read = self.replay_actions(k, [acts[0], *acts[2:]])
        self.assertEqual(self.check(k, no_read), "incomplete_evidence")

    def test_wrong_and_unresolved_answer_are_distinct(self):
        k = self.example("ambiguity")
        trace = self.records[k]
        for guess, reason in [
            (self.gold[k], "unresolved_intent"),
            ("0", "wrong_answer"),
        ]:
            actions = [("search", trace[0]["parameters"]), ("answer", {"value": guess})]
            self.assertEqual(self.check(k, self.replay_actions(k, actions)), reason)


if __name__ == "__main__":
    unittest.main()
