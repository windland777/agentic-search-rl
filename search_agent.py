"""Frozen synthetic search benchmark. All documents are fictional."""

import argparse
import csv
import hashlib
import json
import re
import statistics
import time
from pathlib import Path

from benchmark import fixtures
from report import metrics

VERSION = "lexical-v2"
TOP_K = 4


def policy_view(turns):
    # IDs, timings and evaluation bookkeeping must not reveal which variant is running.
    keys = ("turn_id", "action", "parameters", "return", "tool_error", "evidence_ids")
    return json.loads(json.dumps([{key: turn[key] for key in keys} for turn in turns]))


def validate_action(action, params):
    fields = {
        "search": "query",
        "open_document": "ids",
        "clarify": "attribute",
        "verify": None,
        "answer": "value",
        "abstain": None,
    }
    if (
        not isinstance(action, str)
        or action not in fields
        or not isinstance(params, dict)
    ):
        raise ValueError("invalid action schema")
    field = fields[action]
    if set(params) != ({field} if field else set()):
        raise ValueError("unexpected or missing tool parameters")
    if field == "ids":
        ids = params[field]
        if (
            not isinstance(ids, list)
            or not ids
            or not all(isinstance(doc_id, str) for doc_id in ids)
        ):
            raise ValueError("expected non-empty document ID list")
    elif field and (not isinstance(params[field], str) or not params[field].strip()):
        raise ValueError("empty or invalid argument")


def rule(question, turns, mode):
    topic = re.search(r"\b(?:Project\d+|Atlas)\b", question).group()
    if not turns:
        return "search", {"query": topic}
    last = turns[-1]
    result = last["return"]
    if last["tool_error"]:
        return ("abstain", {}) if mode == "fixed" else ("search", last["parameters"])
    if last["action"] == "clarify":
        return "search", {"query": topic + " " + result["region"]}
    if last["action"] == "search":
        hits = result["hits"]
        if not hits:
            return "abstain", {}
        if mode == "full" and len({d["topic"] for d in hits}) > 1:
            return "clarify", {"attribute": "region"}
        return "open_document", {"ids": [d["id"] for d in hits]}
    if last["action"] == "open_document":
        related = [d["related"] for d in result.values() if "related" in d]
        if related and mode != "fixed":
            return "search", {"query": related[0]}
        if mode == "fixed":
            value = next(iter(result.values())).get("capacity")
            return ("answer", {"value": value}) if value else ("abstain", {})
        return "verify", {}
    values = result["values"]
    return ("answer", {"value": values[0]}) if len(values) == 1 else ("abstain", {})


def episode(task, docs, intent, decide, timeout=False, budget=6):
    if budget < 0:
        raise ValueError("negative budget")
    turns, opened, seen = [], {}, set()
    asked = False
    timeout_pending = timeout
    for step in range(budget + 1):
        start = time.perf_counter()
        action, params, error, stop = "", {}, None, None
        result, evidence = {}, []
        tokens = None if getattr(decide, "uses_model", False) else 0
        executed = False
        try:
            decision = decide(task["question"], policy_view(turns))
            action, params = decision[:2]
            if len(decision) == 3:
                tokens = decision[2]
            validate_action(action, params)
            if action in ("answer", "abstain"):
                stop = action
            elif step == budget:
                stop = "budget"
            elif action == "search":
                executed = True
                if timeout_pending:
                    timeout_pending = False
                    raise TimeoutError()
                words = params["query"].lower().split()
                hits = [
                    {"id": k, "topic": d["topic"]}
                    for k, d in sorted(docs.items())
                    if set(words) <= set(d["topic"].lower().split())
                ][:TOP_K]
                result = {"hits": hits}
                evidence = [d["id"] for d in hits]
            elif action == "open_document":
                if not set(params["ids"]) <= seen:
                    raise ValueError("unretrieved document")
                executed = True
                result = {k: docs[k] for k in params["ids"]}
                opened.update(result)
                evidence = list(result)
            elif action == "clarify" and not asked and params["attribute"] == "region":
                executed = True
                asked = True
                result = {"region": intent.get("region", "unknown")}
            elif action == "verify":
                executed = True
                evidence = [doc_id for doc_id, d in opened.items() if "capacity" in d]
                values = sorted({opened[doc_id]["capacity"] for doc_id in evidence})
                status = (
                    "insufficient"
                    if not values
                    else "supported"
                    if len(values) == 1
                    else "conflict"
                )
                result = {"values": values, "status": status}
            else:
                raise ValueError("invalid action")
        except TimeoutError:
            error = "timeout"
            if not action:
                stop = "model_timeout"
        except OSError as exc:
            error, stop = type(exc).__name__, "model_error"
        except (AttributeError, ValueError, TypeError, KeyError, IndexError) as exc:
            error, stop = str(exc), "format_error"
        duplicate = (
            executed
            and action == "search"
            and not error
            and any(
                t["action"] == "search"
                and set(t["parameters"]["query"].lower().split())
                == set(params["query"].lower().split())
                and not t["tool_error"]
                for t in turns
            )
            and set(evidence) <= seen
        )
        seen.update(evidence)
        turns.append(
            dict(
                task_id=task["id"],
                turn_id=step,
                context_version=VERSION,
                action=action,
                parameters=params,
                **{"return": result},
                evidence_ids=evidence,
                tool_error=error,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 3),
                tokens=tokens,
                executed=executed,
                stop_reason=stop,
                redundant=duplicate,
            )
        )
        if stop:
            return turns


def advantages(rewards, scale=True):
    mean = statistics.mean(rewards)
    sd = statistics.pstdev(rewards) if scale else 1
    return [(v - mean) / sd if sd else 0 for v in rewards]


def loss_mask(messages):
    return [int(role == "assistant") for role, tokens in messages for _ in tokens]


def batch(out, model=None):
    docs, tasks, intents, gold = fixtures()
    out.mkdir(parents=True, exist_ok=False)
    config = {
        "context_version": VERSION,
        "top_k": TOP_K,
        "ordering": "id ascending",
        "seed": 0,
        "sampling": "deterministic",
        "tool_budget": 6,
        "clarify_budget": 1,
        "corpus_sha256": hashlib.sha256(
            json.dumps(docs, sort_keys=True).encode()
        ).hexdigest(),
    }
    for name, obj in (
        ("config", config),
        ("corpus", docs),
        ("tasks", tasks),
        ("intents", intents),
        ("gold", gold),
    ):
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2), encoding="utf8")
    rows = []
    modes = ("model",) if model else ("fixed", "dynamic", "full")
    for mode in modes:
        for t in tasks:
            tid = t["id"]
            turns = episode(
                t,
                docs,
                intents[tid],
                model or (lambda q, h: rule(q, h, mode)),
                tid in ("t08", "t09"),
            )
            (out / f"{mode}-{tid}.json").write_text(
                json.dumps(turns, indent=2), encoding="utf8"
            )
            end = turns[-1]
            value = (
                end["parameters"].get("value")
                if end["stop_reason"] == "answer"
                else None
            )
            searches = [s for s in turns if s["executed"] and s["action"] == "search"]
            asked = any(s["executed"] and s["action"] == "clarify" for s in turns)
            rows.append(
                dict(
                    mode=mode,
                    id=tid,
                    split=t["split"],
                    correct=int(value is not None and value == gold[tid]),
                    answered=int(end["stop_reason"] == "answer"),
                    stop=end["stop_reason"],
                    ambiguous=int(bool(intents[tid])),
                    calls=sum(s["executed"] for s in turns),
                    searches=len(searches),
                    duplicate=sum(s["redundant"] for s in searches),
                    asked=int(asked),
                    effective=int(asked and bool(intents[tid])),
                    timeouts=sum(s["tool_error"] == "timeout" for s in searches),
                    recovered=int(
                        any(
                            a["tool_error"] == "timeout"
                            and b["parameters"] == a["parameters"]
                            and not b["tool_error"]
                            for a, b in zip(searches, searches[1:])
                        )
                    ),
                )
            )
    with (out / "comparison.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for mode in modes:
        group = [r for r in rows if r["mode"] == mode]
        summary[mode] = metrics(group)
        print(
            mode,
            {
                k: sum(r[k] for r in group)
                for k in (
                    "correct",
                    "answered",
                    "calls",
                    "searches",
                    "duplicate",
                    "asked",
                    "effective",
                    "timeouts",
                    "recovered",
                )
            },
        )
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=["demo", "batch", "replay"])
    cli.add_argument("path", nargs="?")
    cli.add_argument("--model")
    cli.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/chat/completions")
    args = cli.parse_args()
    from model_policy import local_policy

    policy = local_policy(args.endpoint, args.model) if args.model else None
    if args.command == "batch":
        batch(Path(args.path or f"runs/{time.time_ns()}"), policy)
    elif args.command == "replay":
        print(Path(args.path).read_text(encoding="utf8"))
    else:
        d, t, i, g = fixtures()
        print(
            json.dumps(
                episode(t[5], d, i["t05"], policy or (lambda q, h: rule(q, h, "full"))),
                indent=2,
            )
        )
