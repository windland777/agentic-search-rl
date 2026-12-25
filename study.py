"""只读学习练习。需要本机保存的 runs 目录，不调用模型，不更新参数。"""
import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def lines(name):
    with (RUNS / name).open(encoding="utf8") as f:
        for row in f:
            yield json.loads(row)


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def trace():
    records = list(lines("opd-full/actions.jsonl"))
    sample = next(r["id"] for r in records if r["depth"] == 2)
    question = next(q for q in lines("sciq-ready/train.jsonl") if q["id"] == sample)
    print(question["question"], question["options"])
    path = sorted((r for r in records if r["id"] == sample), key=lambda r: r["depth"])
    for i, r in enumerate(path):
        verify(r["depth"] == i and r["code"] in r["allowed"], "非法状态")
        print(i, r["allowed"], "学生 P(E)", round(r["student_p"][4], 5),
              "教师 P(E)", round(r["teacher_p"][4], 5), "抽中", r["code"])
        if r["code"] == "E":
            print("  取回正文节选", question["hits"][i]["text"][:100])
    print("评分标签", question["gold"], "该标签未用于在线蒸馏")


def group():
    rows = lines("sciq-02/grpo/samples.jsonl")
    group = [next(rows) for _ in range(4)]
    verify(len({r["id"] for r in group}) == 1, "混合题目")
    rewards = [r["outcome"] + r["search_cost"] for r in group]
    sd = statistics.stdev(rewards)
    for row, score in zip(group, rewards):
        a = (score - statistics.mean(rewards)) / (sd + 1e-6)
        for step in row["steps"]:
            verify(abs(step["advantage"] - a) < 1e-5, "优势不一致")
            verify(sum(step["response_mask"]) == 1, "动作掩码有误")
        print("".join(s["code"] for s in row["steps"]), "回报", score, "优势", round(a, 5))


def kl():
    for name in ["opd-full", "opd-step"]:
        actions = list(lines(name + "/actions.jsonl"))
        updates = list(lines(name + "/updates.jsonl"))
        batches = {}
        for r in actions:
            p, q = r["student_p"], r["teacher_p"]
            verify(len(p) == len(q) == 5, "维度不符")
            for probs in (p, q):
                verify(abs(sum(probs)-1) < 1e-5 and min(probs) >= 0, "未归一化")
                verify(len(r["allowed"]) == 5 or probs[4] == 0, "屏蔽失效")
            terms = [a * math.log(a / b) if a else 0.0 for a, b in zip(p, q)]
            verify(abs(sum(terms) - r["kl"]) < 2e-5, "单状态 KL 不符")
            if r is actions[0]:
                print("首个状态", [round(v, 5) for v in terms], "KL", round(sum(terms), 6))
            batches.setdefault(r["batch"], []).append(r)
        verify(len(updates) == len(batches), "批次数不符")
        for u in updates:
            b = batches[u["batch"]]
            loss = sum(r["weight"]*r["kl"] for r in b) / sum(r["weight"] for r in b)
            verify(abs(loss-u["loss"]) < 1e-6, "批损失不符")
        print(name, "各深度状态数", dict(Counter(a["depth"] for a in actions)),
              "更新", len(updates), "首批损失", round(updates[0]["loss"], 6))


def compare():
    report = json.loads((RUNS / "opd-eval/report.json").read_text(encoding="utf8"))
    for pool, data in report["pools"].items():
        src = "sciq-strict" if pool == "strict" else "sciq-ready"
        split = "valid" if pool == "valid" else "test"
        labels = {x["id"]: x["gold"] for x in lines(f"{src}/{split}.jsonl")}
        for arm, summary in data["arms"].items():
            root = f"sciq-02/{pool}/predictions" if arm in ("sft", "grpo") else f"opd-eval/{pool}"
            trials = list(lines(f"{root}/{arm}_agent.jsonl"))
            verify(len(trials) == len(labels) and {r["id"] for r in trials} == set(labels),
                   "题号缺失或重复")
            correct = reads = 0
            for r in trials:
                path = "".join(x["code"] for x in r["steps"])
                verify(1 <= len(path) <= 3 and path[:-1] == "E"*(len(path)-1)
                       and path[-1] in "ABCD", "动作序列不合法")
                correct += path[-1] == labels[r["id"]]
                reads += len(path) - 1
            verify((correct, reads) == (summary["correct"], summary["searches"]), "汇总不符")
            print(pool, arm, f"答对 {correct}/{len(labels)} 读取 {reads}")


if __name__ == "__main__":
    labs = {"trace": trace, "group": group, "kl": kl, "compare": compare}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", choices=labs)
    labs[parser.parse_args().lab]()
