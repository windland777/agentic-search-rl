"""Read-only CPU audit of training logs. No model or adapter weights are loaded.

Only the chosen action's old log probability was logged. Its likelihood, losses
and optimizer updates cannot be reproduced without the original weights.
"""

import argparse
import hashlib
import json
import math
import os
import random
from functools import lru_cache
from pathlib import Path

from corpus_lab import BUDGET, make_split, teachers
from eval_lab import FIELDS, compact
from policy_lab import CODES, INSTRUCTION, examples
from search_agent import episode


def digest(obj):
    return hashlib.sha256(compact(obj).encode()).hexdigest()


def require(test, where):
    if not test:
        raise ValueError(where)


def check(row, where, **fields):
    for key, expected in fields.items():
        require(
            key in row and compact(row[key]) == compact(expected), f"{where}: {key}"
        )


def number(x, where):
    require(type(x) in (float, int) and math.isfinite(x), where)
    return x


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lines(path, count):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    require(len(rows) == count, f"{path}: expected {count} rows, got {len(rows)}")
    return rows


class Labels:
    """Re-encode each observed prefix using only the local tokenizer."""

    def __init__(self, path):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.ids = {}
        for code in CODES:
            (token,) = self.tok.encode(code, add_special_tokens=False)
            self.ids[code] = token
        require(len(set(self.ids.values())) == len(CODES), "ambiguous token IDs")

    @lru_cache(maxsize=8192)
    def prompt(self, state):
        tokens = self.tok.apply_chat_template(
            [
                {"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": state.text},
            ],
            tokenize=True,
            enable_thinking=False,
            return_dict=False,
            add_generation_prompt=True,
        )
        require(0 < len(tokens) < 512, "context limit")
        return tokens

    def verify(self, row, state, code, where):
        prompt = self.prompt(state)
        n = len(prompt)
        check(
            row,
            where,
            code=code,
            token_id=self.ids[code],
            response_mask=[0] * n + [1],
            span=[n, n + 1],
            prompt_sha256=digest(prompt),
        )
        return n

    def alignment(self, folder, state, code):
        prompt = self.prompt(state)
        ids = [*prompt, self.ids[code]]
        rows = [
            dict(
                offset=i,
                token_id=k,
                token=tok,
                response_mask=int(i == len(prompt)),
                role="assistant" if i == len(prompt) else "context",
            )
            for i, (k, tok) in enumerate(
                zip(ids, self.tok.convert_ids_to_tokens(ids), strict=True)
            )
        ]
        check(
            read(folder / "alignment.json"),
            "alignment",
            code=code,
            answer_start=len(prompt),
            rows=rows,
        )


def audit_sft(folder, tasks, labels):
    teachers_expected, stats = teachers()
    require(read(folder / "selection.json") == stats, "teacher selection")
    require(
        stats["actions"] == 448 and stats["accepted"] == len(tasks), "teacher counts"
    )
    observed = lines(folder / "teachers.jsonl", len(tasks))
    prompts = []
    for expected, row in zip(teachers_expected, observed, strict=True):
        tid = expected["id"]
        check(row, "teacher order", id=tid)
        gold = expected["turns"]
        require(len(row["turns"]) == len(gold), f"{tid}: teacher length")
        actions = examples(tasks[tid]["question"], gold)
        for i, (target, saved, (state, code)) in enumerate(
            zip(gold, row["turns"], actions, strict=True)
        ):
            where = f"sft/{tid}/{i}"
            check(saved, where, **{k: target[k] for k in FIELDS})
            prompts.append(labels.verify(saved, state, code, where))
            if len(prompts) == 4:
                labels.alignment(folder, state, code)
    updates = read(folder / "updates.json")
    require(len(updates) == math.ceil(len(prompts) / 16), "SFT update count")
    for u in updates:
        for k in ("loss", "grad_norm"):
            require(number(u[k], k) >= 0, f"negative {k}")
    check(
        read(folder / "done.json"),
        "SFT summary",
        actions=len(prompts),
        forward_tokens=sum(prompts),
        updates=len(updates),
        first_loss=updates[0]["loss"],
        last_loss=updates[-1]["loss"],
    )
    return dict(
        teachers=len(observed),
        actions=len(prompts),
        updates=len(updates),
        forward_tokens=sum(prompts),
        max_prompt=max(prompts),
    )


def replay(task, docs, intent, steps, labels, where, logps):
    require(1 <= len(steps) <= BUDGET + 1, f"{where}: step count")

    def decide(question, history):
        item = steps[len(history)]
        return item["action"], item["params"]

    turns = episode(
        task, docs, intent, decide, timeout=task["kind"] == "timeout", budget=BUDGET
    )
    require(
        len(turns) == len(steps) and turns[-1]["stop_reason"] in ("answer", "abstain"),
        f"{where}: incomplete or trailing actions",
    )
    path = []
    for i, (state, code) in enumerate(examples(task["question"], turns)):
        step = steps[i]
        loc = f"{where}/{i}"
        check(
            step,
            loc,
            menu=state.allowed,
            error=turns[i]["tool_error"],
            redundant=turns[i]["redundant"],
        )
        labels.verify(step, state, code, loc)
        lp = number(step["old_logp"], loc)
        # Equal prefixes within this batch shared a single sampling forward.
        choices = logps.setdefault(state, {})
        require(
            -1e9 < lp <= 0 and choices.setdefault(code, lp) == lp, f"{loc}: old_logp"
        )
        path.append(state)
    return turns, path


def audit_rl(folder, method, data, labels, probe=False):
    from credit_lab import estimate, rewards

    docs, tasks, intents, gold = data
    order = list(tasks)
    random.Random(20261223).shuffle(order)
    if probe:
        order = order[:4]
    samples = lines(folder / "samples.jsonl", len(order) * 4)
    batches = read(folder / "updates.json")
    require(len(batches) == len(order) // 4, f"{method}: batch count")
    varied = actions = updates = tokens = 0
    for b, record in enumerate(batches):
        rows = samples[b * 16 : (b + 1) * 16]
        logps, ids, paths, outcomes, bonuses = {}, [], [], [], []
        for j, row in enumerate(rows):
            task = order[4 * b + j // 4]
            tid = task["id"]
            where = f"{method}/{b}/{tid}/{j % 4}"
            check(row, where, batch=b, id=tid, sample=j % 4)
            turns, path = replay(
                task, docs, intents[tid], row["steps"], labels, where, logps
            )
            result, parts = rewards(task["question"], turns, gold[tid])
            bonus = [sum(p.values()) for p in parts]
            check(row, where, terminal_reward=result, process_total=sum(bonus))
            for i, item in enumerate(row["steps"]):
                check(item, f"{where}/{i}", process=parts[i])
            ids.append(tid)
            paths.append(path)
            outcomes.append(result)
            bonuses.append(bonus)
        for state, probs in logps.items():
            mass = sum(math.exp(x) for x in probs.values())
            require(
                mass <= 1.000001
                and (len(probs) < len(state.allowed) or mass >= 0.999999),
                f"{method}/{b}: probability mass",
            )
        varied += sum(len(set(outcomes[i : i + 4])) > 1 for i in range(0, 16, 4))
        advs = estimate(method, ids, paths, outcomes, bonuses,
                        actions=[[s["code"] for s in r["steps"]] for r in rows])
        for j, vals in enumerate(advs):
            for i, (adv, item) in enumerate(zip(vals, rows[j]["steps"], strict=True)):
                loc = f"{method}/{b}/{j}/{i}: advantage"
                require(
                    math.isclose(number(item["advantage"], loc), adv, abs_tol=1e-7), loc
                )
        n = sum(map(len, paths))
        check(record, method, batch=b, states=len(logps), actions=n)
        expected = 2 if any(abs(a) > 1e-7 for vals in advs for a in vals) else 0
        require(
            len(record["updates"]) == expected, f"{method}/{b}: optimizer step count"
        )
        for update in record["updates"]:
            for k in ("loss", "kl", "clipfrac", "norm"):
                number(update[k], k)
            require(
                0 <= update["clipfrac"] <= 1.000001 and update["norm"] >= 0,
                "update range",
            )
        actions += n
        updates += expected
        # A sampling forward per unique state, plus reference and update passes
        # when the batch supplied a nonzero advantage. Tools left encodes depth.
        tokens += sum(len(labels.prompt(s)) for s in logps) * (4 if expected else 1)
    stats = dict(
        rollouts=len(samples),
        variable_outcome_groups=varied,
        updates=updates,
        actions=actions,
    )
    if not probe:
        stats["forward_tokens"] = tokens
    check(read(folder / ("probe.json" if probe else "done.json")), method, **stats)
    return dict(groups=len(order), group_size=4, batches=len(batches), **stats)


def audit(root, tokenizer=None):
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="disabled",
    )
    from credit_lab import METHODS, ALPHA, LOCAL_WEIGHT

    data = make_split("train")
    tasks = {t["id"]: t for t in data[1]}
    config = read(root / "config.json")
    require(
        len(tasks) == len(data[1]) == 96 and type(config["smoke"]) is bool, "profile"
    )
    check(
        config,
        "config",
        model="Qwen3-1.7B",
        train_fingerprint=digest(data),
        group=4,
        prompts=4,
        updates_per_rollout=2,
        seed=20261223,
        sft_epochs=1,
        sft_batch=16,
        rl_epochs=1,
        budget=BUDGET,
        context_limit=512,
        clarify_budget=1,
        discount=ALPHA,
        local_weight=LOCAL_WEIGHT,
    )
    labels = Labels(tokenizer or Path.home() / "models" / config["model"])
    if config["smoke"]:
        return dict(
            ok=True,
            smoke=True,
            grpo_turn=audit_rl(root, "grpo_turn", data, labels, True),
        )
    stages = {"sft": audit_sft(root / "sft", tasks, labels)}
    for method in METHODS:
        stages[method] = audit_rl(root / method, method, data, labels)
    report = {k: read(root / k / "done.json") for k in stages}
    require(read(root / "training.json") == report, "training summary")
    return dict(ok=True, smoke=False, train_fingerprint=digest(data), **stages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    try:
        summary = audit(args.run, args.tokenizer)
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=False))
        raise SystemExit(1)
    print(json.dumps(summary, indent=2))
