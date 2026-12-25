"""Synthetic, disjoint capacity catalogs and rejection-sampled rule demonstrations."""

import json
import random
import re
from collections import Counter
from functools import partial

from search_agent import episode, rule

SEED = 20261223
KINDS = ("single", "hop", "ambiguity", "conflict", "timeout", "missing")
SIZES = {"train": 96, "dev": 24, "test": 48}
TEMPLATES = {
    "train": ("What is the capacity of {}?", "Find the capacity for {}."),
    "dev": ("Give me the capacity listed under {}.", "How much can {} hold?"),
    "test": ("Report the capacity of {}.", "Which capacity is recorded for {}?"),
}
MODES = ("full", "dynamic", "fixed")
BUDGET = 6


def make_split(split):
    """Return fresh (documents, public tasks with evaluation metadata, intents, answers).

    Only the question text, not the task dictionary, belongs in a policy prompt.
    A cluster contains one project and both intents if its name is ambiguous.
    """
    if split not in SIZES:
        raise ValueError(f"Unknown split: {split}")
    # Allocate disjoint blocks *after* permutation so numeric ranges cannot reveal splits.
    pool = iter(random.Random(SEED).sample(range(1000, 10000), 2 * sum(SIZES.values())))
    blocks = {key: [next(pool) for _ in range(2 * n)] for key, n in SIZES.items()}
    numbers = iter(blocks[split])
    ids = random.Random(f"{SEED}:ids:{split}")
    values = random.Random(f"{SEED}:values:{split}")
    docs, tasks, intents, gold = {}, [], {}, {}

    def code(prefix):
        return prefix + f"{ids.getrandbits(40):010x}"

    def add_doc(topic, **fields):
        docs[code("d")] = dict(topic=topic, **fields)

    def add_task(kind, cluster, question, answer, region=None):
        key = code("q")
        tasks.append(
            dict(id=key, question=question, split=split, kind=kind, cluster=cluster)
        )
        intents[key] = {"region": region} if region else {}
        gold[key] = answer

    per_kind = SIZES[split] // len(KINDS)
    for kind in KINDS:
        for i in range(per_kind // 2 if kind == "ambiguity" else per_kind):
            number = next(numbers)
            entity, cluster = f"Project{number}", code("c")
            question = TEMPLATES[split][i % len(TEMPLATES[split])].format(entity)
            a, b = map(str, values.sample(range(10, 100), 2))
            if kind == "ambiguity":
                for region, v in (("east", a), ("west", b)):
                    add_doc(f"{entity} {region}", capacity=v)
                    add_task(kind, cluster, question, v, region)
                continue
            if kind == "missing":
                # Balance both forms (absent and incomplete row) in each template.
                if i % 4 >= 2:
                    add_doc(entity)
            elif kind == "hop":
                depot = f"Depot{next(numbers)}"
                add_doc(entity, related=depot)
                add_doc(depot, capacity=a)
            else:
                add_doc(entity, capacity=a)
                if kind == "conflict":
                    add_doc(entity, capacity=b)
            answer = None if kind in ("conflict", "missing") else a
            add_task(kind, cluster, question, answer)
    random.Random(f"{SEED}:order:{split}").shuffle(tasks)
    return dict(sorted(docs.items())), tasks, intents, gold


def _check_provenance(entity, turns):
    """Check the information available *before* each rule action, without gold."""
    queries, opened, region = {entity}, set(), None
    for step in turns:
        params, observation = step["parameters"], step["return"]
        if step["action"] == "search":
            if params["query"] not in queries:
                return "ungrounded_query"
        elif step["action"] == "clarify":
            region = observation["region"]
            if region not in ("east", "west"):
                return "unnecessary_question"
            queries.add(f"{entity} {region}")
        elif step["action"] == "open_document":
            if len(observation) != len(params["ids"]) or opened.intersection(
                observation
            ):
                return "duplicate_open"
            opened.update(observation)
            for document in observation.values():
                if "related" in document:
                    queries.add(document["related"])
                if document["topic"].startswith(entity + " "):
                    if not region or document["topic"] != f"{entity} {region}":
                        return "unresolved_intent"
    return None


def reject_reason(task, docs, intent, answer, turns):
    """First failing gate, evaluated outside the policy. Exact retries after errors are legal."""
    if not turns or len(turns) > BUDGET + 1:
        return "budget"
    stop = turns[-1]["stop_reason"]
    if stop not in ("answer", "abstain"):
        return stop or "unfinished"

    def recorded(question, history):
        row = turns[len(history)]
        return row["action"], row["parameters"]

    replay = episode(
        task, docs, intent, recorded, timeout=task["kind"] == "timeout", budget=BUDGET
    )
    keys = (
        "task_id",
        "turn_id",
        "action",
        "parameters",
        "return",
        "evidence_ids",
        "tool_error",
        "executed",
        "stop_reason",
        "redundant",
    )
    if len(replay) != len(turns) or any(
        a.get(k) != b.get(k) for a, b in zip(replay, turns) for k in keys
    ):
        return "replay_mismatch"
    if any(s["redundant"] for s in turns):
        return "redundant_search"
    if stop == "answer":
        if answer is None or turns[-1]["parameters"]["value"] != answer:
            return "wrong_answer"
    elif answer is not None:
        return "premature_abstention"

    entity = re.search(r"\bProject\d+\b", task["question"]).group()
    if turns[0]["action"] != "search" or turns[0]["parameters"] != {"query": entity}:
        return "unrelated_query"
    if turns[0]["tool_error"] and (
        len(turns) < 3
        or turns[1]["action"] != "search"
        or turns[1]["parameters"] != turns[0]["parameters"]
        or turns[1]["tool_error"]
    ):
        return "no_retry"
    if intent and not any(
        t["action"] == "clarify" and t["return"] == intent for t in turns
    ):
        return "unresolved_intent"
    if reason := _check_provenance(entity, turns):
        return reason
    # Empty exact-topic search is sufficient evidence for abstention. A hit without
    # a value requires opening it and checking the result, just like a conflict.
    if stop == "abstain" and len(turns) == 2 and turns[0]["return"] == {"hits": []}:
        return None
    if len(turns) < 2 or turns[-2]["action"] != "verify":
        return "unverified"
    verified = turns[-2]["return"]
    if stop == "answer" and verified != {"status": "supported", "values": [answer]}:
        return "unsupported_answer"
    if stop == "abstain" and verified["status"] not in ("insufficient", "conflict"):
        return "unsupported_abstention"
    topic = f"{entity} {intent['region']}" if intent else entity
    required = {k for k, d in docs.items() if d["topic"] == topic}
    targets = {docs[k].get("related") for k in required}
    required.update(k for k, d in docs.items() if d["topic"] in targets)
    opened = {k for t in turns if t["action"] == "open_document" for k in t["return"]}
    if not required or opened != required:
        return "incomplete_evidence"
    return None


def teachers():
    """One accepted demonstration per training question. Never read held-out splits."""
    docs, tasks, intents, gold = make_split("train")
    records, counts, reasons, chosen = [], {}, Counter(), {}
    seen = set()
    for mode in MODES:
        totals = Counter()
        for task in tasks:
            tid = task["id"]
            turns = episode(
                task,
                docs,
                intents[tid],
                partial(rule, mode=mode),
                timeout=task["kind"] == "timeout",
                budget=BUDGET,
            )
            reason = reject_reason(task, docs, intents[tid], gold[tid], turns)
            if reason is None:
                # Identical questions with different hidden intents are distinct.
                signature = (task["question"], json.dumps(intents[tid], sort_keys=True))
                if signature in seen:
                    reason = "duplicate_demonstration"
                else:
                    seen.add(signature)
                    records.append({"id": tid, "turns": turns})
                    chosen[tid] = mode
            totals[reason or "accepted"] += 1
            if reason:
                reasons[reason] += 1
        counts[mode] = dict(totals)
    if len(records) != len(tasks):
        raise ValueError("Some training questions have no verified demonstration")
    return records, {
        "source": "synthetic training split, ordered rule policies",
        "seed": SEED,
        "candidates": len(tasks) * len(MODES),
        "accepted": len(records),
        "rejected": dict(reasons),
        "by_policy": counts,
        "source_by_id": dict(chosen),
        "actions": sum(len(r["turns"]) for r in records),
    }
