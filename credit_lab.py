"""Trajectory GRPO and a sampled sibling-prefix approximation to turn credit."""

from collections import defaultdict
import statistics

import numpy as np
import torch
from omegaconf import OmegaConf
from verl.trainer.ppo.core_algos import (
    compute_grpo_outcome_advantage,
    compute_policy_loss_vanilla,
)
from eval_lab import grounded

METHODS = ("grpo_terminal", "grpo_sum", "grpo_turn")
CLIP = 0.2
ALPHA = 0.9
LOCAL_WEIGHT = 0.25
EPS = 1e-6
PPO = OmegaConf.create(
    dict(clip_ratio=CLIP, clip_ratio_low=CLIP, clip_ratio_high=CLIP, clip_ratio_c=3.0)
)


def evidence_of_absence(turns):
    """Only accept observed empty catalog, missing field, or incompatible values."""
    for t in turns:
        if not t["executed"] or t["tool_error"]:
            continue
        obs = t["return"]
        if t["action"] == "search" and not obs["hits"]:
            return True
        if t["action"] == "open_document":
            docs = list(obs.values())
            if any("capacity" not in d and "related" not in d for d in docs):
                return True
            if (
                len({d["topic"] for d in docs}) == 1
                and len({d.get("capacity") for d in docs}) > 1
            ):
                return True
    return False


def rewards(question, turns, gold):
    last = turns[-1]
    if last["stop_reason"] == "answer":
        value = last["parameters"]["value"]
        outcome = 1.0 if value == gold and grounded(question, turns, value) else -1.0
    elif last["stop_reason"] == "abstain":
        outcome = 0.5 if gold is None and evidence_of_absence(turns) else -0.5
    else:
        outcome = -1.0
    paid = False
    parts = []
    for i, t in enumerate(turns):
        component = {"support": 0.0, "redundant": 0.0, "unneeded_question": 0.0}
        if t["executed"] and not t["tool_error"]:
            if t["redundant"]:
                component["redundant"] = -0.08
            if t["action"] == "clarify" and t["return"]["region"] == "unknown":
                component["unneeded_question"] = -0.08
            if not paid and t["action"] == "open_document":
                # A repeat, an index hit or an unsupported guess cannot earn credit.
                paid = any(
                    grounded(question, turns[: i + 1], row.get("capacity"))
                    for row in t["return"].values()
                )
                if paid:
                    component["support"] = 0.08
        parts.append(component)
    return outcome, parts


def standardized(xs):
    if len(xs) < 2 or min(xs) == max(xs):
        return [0.0] * len(xs)
    mean = statistics.mean(xs)
    sd = statistics.stdev(xs)
    return [(x - mean) / (sd + EPS) for x in xs]


def estimate(method, groups, paths, outcomes, process, *, actions=None):
    """Time is indexed by assistant decision. Each response contains one action token."""
    if (
        method not in METHODS
        or not groups
        or not (len(groups) == len(paths) == len(outcomes) == len(process))
    ):
        raise ValueError("Invalid rollout group")
    if any(len(a) != len(b) or not a for a, b in zip(paths, process)):
        raise ValueError("All steps need a reward")
    lengths = [len(p) for p in paths]
    mask = (
        torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]
    ).float()
    scores = torch.zeros_like(mask)
    by_id = defaultdict(list)
    for i, g in enumerate(groups):
        by_id[g].append(i)
        scores[i, lengths[i] - 1] = outcomes[i] + (
            sum(process[i]) if method == "grpo_sum" else 0
        )
    # Upstream estimator broadcasts normalized trajectory scores over response tokens.
    broadcast, _ = compute_grpo_outcome_advantage(
        scores, mask, np.asarray(groups), epsilon=EPS
    )
    for ids in by_id.values():
        # Explicitly suppress singleton groups (upstream convention differs).
        if len(ids) == 1 or len({scores[i].sum().item() for i in ids}) == 1:
            broadcast[ids] = 0
    adv = [broadcast[i, :n].tolist() for i, n in enumerate(lengths)]
    if method != "grpo_turn":
        return adv
    # Histories can converge. Include all observed states and previous actions,
    # never the current choice or future observation, in the sibling key.
    if actions is not None and (len(actions) != len(paths) or
                                any(len(x) != n for x, n in zip(actions, lengths))):
        raise ValueError("All decisions need a matching action")
    # No lookahead
    # resampling. Singleton prefixes supply no local relative credit.
    siblings = defaultdict(list)
    for i, path in enumerate(paths):
        for t in range(len(path)):
            previous = () if actions is None else tuple(actions[i][:t])
            siblings[groups[i], t, (tuple(path[:t+1]), previous)].append(i)
    local = [[0.0] * n for n in lengths]
    for (_, t, _), ids in siblings.items():
        for i, v in zip(ids, standardized([process[j][t] for j in ids]), strict=True):
            local[i][t] = v
    for i, n in enumerate(lengths):
        for t in range(n - 2, -1, -1):
            adv[i][t] = ALPHA * adv[i][t + 1] + LOCAL_WEIGHT * local[i][t]
    return adv


def pg_loss(current, old, advantages, mask):
    loss, clipfrac, kl, _ = compute_policy_loss_vanilla(
        old, current, advantages, mask, config=PPO
    )
    return loss, clipfrac.detach(), kl.detach()
