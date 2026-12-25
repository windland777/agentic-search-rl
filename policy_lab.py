"""Constrained action vocabulary built only from the question and observable history."""

import re
from dataclasses import dataclass
from functools import partial

from search_agent import episode, policy_view, rule

CODES = "ABCDEFGH"
MAX_TOOLS = 6
INSTRUCTION = (
    "You operate a capacity catalog. Select one letter for the next action. "
    "Use evidence, clarify ambiguous requests, verify before answering. "
    "Abstain if evidence conflicts or is unavailable. A failed lookup can be retried."
)


@dataclass(frozen=True)
class State:
    text: str
    allowed: str


def options(question, history):
    """A lookup can be repeated. Only opened values may become answer candidates."""
    entity = re.search(r"\b(?:Project\d+|Atlas)\b", question).group()
    opened, notes = {}, []
    hits, refined, asked, checked = [], None, False, False
    for t in history:
        a, p, v = t["action"], t["parameters"], t["return"]
        if a == "search":
            hits = v.get("hits", [])
            desc = t["tool_error"] or (", ".join(d["topic"] for d in hits) or "no hits")
            notes.append(f"search {p['query']} -> {desc}")
        elif a == "clarify":
            asked = True
            region = v["region"]
            if region != "unknown":
                refined = entity + " " + region
            notes.append("user region -> " + region)
        elif a == "open_document":
            checked = False
            opened.update(v)
            for row in v.values():
                if row.get("related"):
                    refined = row["related"]
                value = row.get("capacity", "not recorded")
                notes.append(
                    "open "
                    + row["topic"]
                    + " -> "
                    + (
                        "see " + row["related"]
                        if "related" in row
                        else "capacity " + value
                    )
                )
        elif a == "verify":
            checked = True
            notes.append("verify -> " + v["status"] + " " + ", ".join(v["values"]))
    menu = {}
    if len(history) < MAX_TOOLS:
        menu["A"] = ("search", {"query": entity}, "search " + entity)
        if hits and any(d["id"] not in opened for d in hits):
            menu["B"] = (
                "open_document",
                {"ids": [d["id"] for d in hits]},
                "open latest hits",
            )
        if not asked:
            menu["C"] = ("clarify", {"attribute": "region"}, "ask user for region")
        if opened and not checked:
            menu["D"] = ("verify", {}, "verify open documents")
        if refined:
            menu["G"] = ("search", {"query": refined}, "search " + refined)
    values = sorted({d["capacity"] for d in opened.values() if "capacity" in d})
    if len(values) > 2:
        raise ValueError("This catalog supports at most two distinct answers per task")
    for letter, value in zip("EF", values):
        menu[letter] = ("answer", {"value": value}, "answer " + value)
    menu["H"] = ("abstain", {}, "abstain")
    letters = "".join(sorted(menu))
    text = "\n".join(
        [
            question,
            *notes,
            f"Tools left: {MAX_TOOLS - len(history)}",
            *(k + ". " + menu[k][2] for k in letters),
        ]
    )
    return State(text, letters), {k: menu[k][:2] for k in letters}


def examples(question, turns):
    for i, t in enumerate(turns):
        state, menu = options(question, policy_view(turns[:i]))
        matches = [k for k, a in menu.items() if a == (t["action"], t["parameters"])]
        if len(matches) != 1:
            raise ValueError("Unrepresentable training action")
        yield state, matches[0]


class Pending(Exception):
    pass


def interact(task, docs, intent, prefix):
    """Resume a deterministic episode at a saved prefix without re-sampling its actions."""

    def decide(question, history):
        n = len(history)
        state, menu = options(question, history)
        if n == len(prefix):
            raise Pending(state)
        step = prefix[n]
        if step["state"] != state:
            raise ValueError("Observation changed on replay")
        return (*menu[step["letter"]], step["tokens"])

    return episode(
        task, docs, intent, decide, timeout=task["kind"] == "timeout", budget=MAX_TOOLS
    )


def rollouts(policy, tasks, docs, intents, group=1, temperature=None):
    """Run batched interactive decoding. Hidden labels have no entry point here."""
    batch = [(t, []) for t in tasks for _ in range(group)]
    active = list(range(len(batch)))
    done = {}
    while active:
        waiting = []
        states = []
        for i in active:
            t, prefix = batch[i]
            try:
                turns = interact(t, docs, intents[t["id"]], prefix)
            except Pending as req:
                states.append(req.args[0])
                waiting.append(i)
                continue
            if len(prefix) != len(turns) or turns[-1]["stop_reason"] not in (
                "answer",
                "abstain",
            ):
                raise RuntimeError(f"Invalid rollout: {turns[-1]}")
            for turn, meta in zip(turns, prefix, strict=True):
                turn["elapsed_ms"] += meta["model_ms"]
                turn["letter"] = meta["letter"]
                turn["probability"] = meta["probability"]
            done[i] = turns
        if waiting:
            decisions = policy.sample(states, temperature)
            for i, meta in zip(waiting, decisions, strict=True):
                batch[i][1].append(meta)
        active = waiting
    return [(t, done[i], prefix) for i, (t, prefix) in enumerate(batch)]


def predict(mode, docs, tasks, intents, policy=None, batch=16):
    if policy is None:
        for t in tasks:
            turns = episode(
                t,
                docs,
                intents[t["id"]],
                partial(rule, mode=mode),
                t["kind"] == "timeout",
            )
            yield {
                "id": t["id"],
                "turns": turns,
                "confidence": float(turns[-1]["action"] == "answer"),
            }
    else:
        for i in range(0, len(tasks), batch):
            for t, turns, prefix in rollouts(
                policy, tasks[i : i + batch], docs, intents
            ):
                prob = (
                    prefix[-1]["probability"]
                    if turns[-1]["action"] == "answer"
                    else 0.0
                )
                yield {"id": t["id"], "turns": turns, "confidence": prob}
