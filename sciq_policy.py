"""SciQ, with a two-read budget. Only policy-visible information enters State."""

from dataclasses import dataclass
import math

from policy_lab import State

ANSWERS = "ABCD"
READ = "E"
BUDGET = 2
DOC_TOKENS = 88
INSTRUCTION = (
    "Answer the science question. Output a single letter A-D for the best option. "
    "If unsure, E reads the next search result when available. Results may be irrelevant."
)


@dataclass(frozen=True)
class Question:
    stem: str
    choices: tuple[str, ...]
    passages: tuple[str, ...]


def observe(row, shorten):
    # Deliberate allow-list. Discard source IDs, correct letters, support links and ranks.
    return Question(
        row["question"],
        tuple(row["options"]),
        tuple(shorten(d["text"]) for d in row["hits"][:BUDGET]),
    )


def view(question, depth):
    if len(question.choices) != 4 or not 0 <= depth <= len(question.passages) <= BUDGET:
        raise ValueError("Invalid choices or read count")
    context = [f"Result {i + 1}: {d}" for i, d in enumerate(question.passages[:depth])]
    options = [f"{k}. {v}" for k, v in zip(ANSWERS, question.choices, strict=True)]
    more = depth < len(question.passages)
    menu = [*options, *(["E. Read next result"] if more else [])]
    text = "\n".join([*context, question.stem, *menu])
    return State(text, ANSWERS + (READ if more else ""))


def forced_answer(logp):
    """The direct and fixed-search controls mask E and renormalize A-D."""
    values = logp[:4]
    winner = max(range(4), key=values.__getitem__)
    z = sum(math.exp(x - values[winner]) for x in values)
    return ANSWERS[winner], 1 / z


def teacher(answers, gold):
    """Train-only. Take a confident correct response early. Otherwise buy information."""
    if len(answers) == 1 or (answers[0][0] == gold and answers[0][1] >= 0.9):
        return 0
    if len(answers) == 3 and answers[1][0] != gold and answers[2][0] == gold:
        return 2
    return 1


def action_record(row, depth, code, probability, tokens):
    if not 0 <= depth <= min(BUDGET, len(row["hits"])):
        raise ValueError("Invalid depth")
    if code == READ and depth < min(len(row["hits"]), BUDGET):
        doc = row["hits"][depth]["id"]
    elif code in tuple(ANSWERS):
        doc = None
    else:
        raise ValueError("Unknown action or search budget exhausted")
    return dict(code=code, probability=probability, tokens=tokens, doc=doc)


def reward(final, gold, reads, cost):
    if final not in tuple(ANSWERS) or not 0 <= reads <= BUDGET:
        raise ValueError("Expected an answer after at most two reads")
    return (1.0 if final == gold else -1.0), -reads * cost
