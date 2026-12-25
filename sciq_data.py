"""Build deterministic question-only BM25 pools for the original SciQ splits."""

import argparse
import hashlib
import heapq
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

URL = "https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip"
SHA256 = "7f3312f6ac6b09970b32942d106a8c44ec0dad46a0369f17d635aff8e348a87c"
SIZES = {"train": 11679, "valid": 1000, "test": 1000}
SEED = 1729
TRAIN_N = 2048
FIELDS = ("correct_answer", "distractor1", "distractor2", "distractor3")
STOP = frozenset(
    """
a an the in on by of with to for as at from into and or is are was were do does
did have has had would could will can may be been being that which what when who
whom whose where how why these this those it its their they you your we our
""".split()
)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def doc_id(text):
    key = norm(text)
    return digest(key)[:24] if key else None


def words(text):
    return re.findall(r"\w+", norm(text))


def options(row):
    # Carry source positions through the permutation, including same-text options.
    ordered = sorted(
        enumerate(row[k].strip() for k in FIELDS), key=lambda pair: pair[1]
    )
    random.Random(digest(f"{SEED}|{row['question'].strip()}")).shuffle(ordered)
    return [text for _, text in ordered], "ABCD"[[i for i, _ in ordered].index(0)]


class NearQuestions:
    """Exact prefix filter for character 4-gram set Jaccard >= 4/5."""

    def __init__(self, questions=()):
        self.index = defaultdict(list)
        self.freq = Counter(g for question in questions for g in self.grams(question))

    @staticmethod
    def grams(question):
        text = " ".join(words(question))
        return frozenset(text[i : i + 4] for i in range(max(1, len(text) - 3)))

    def seen(self, question, insert=False):
        grams = self.grams(question)
        # Any pair reaching the threshold must overlap in these ordered prefixes.
        prefix = sorted(grams, key=lambda g: (self.freq[g], g))[: len(grams) // 5 + 1]
        if insert:
            for term in prefix:
                self.index[term].append(grams)
            return
        for term in prefix:
            for other in self.index.get(term, ()):
                size = len(grams) + len(other)
                if 9 * min(len(grams), len(other)) >= 4 * size:
                    if 9 * len(grams & other) >= 4 * size:
                        return True
        return False


def clean(raw):
    held = NearQuestions(row["question"] for row in raw["valid"] + raw["test"])
    train = NearQuestions(row["question"] for row in raw["train"])
    held_docs, train_docs = set(), set()
    for row in raw["valid"] + raw["test"]:
        held.seen(row["question"], insert=True)
        held_docs.add(doc_id(row["support"]))
    kept, drops = [], Counter()
    for row in raw["train"]:
        q, doc = row["question"], doc_id(row["support"])
        if doc and doc in held_docs:
            drops["held_document"] += 1
        elif held.seen(q):
            drops["held_question"] += 1
        elif len({row[k].strip() for k in FIELDS}) < 4:
            drops["duplicate_options"] += 1
        elif doc and doc in train_docs:
            drops["train_document"] += 1
        elif train.seen(q):
            drops["train_question"] += 1
        else:
            train.seen(q, insert=True)
            train_docs.add(doc)
            kept.append(row)
    return kept, dict(drops)


class BM25:
    k1, b = 1.5, 0.75

    def __init__(self, docs):
        self.docs = docs
        terms = {
            k: Counter(w for w in words(v) if w not in STOP) for k, v in docs.items()
        }
        count = len(terms)
        avg = sum(t.total() for t in terms.values()) / max(1, count) or 1
        df = Counter(w for t in terms.values() for w in t)
        self.postings = defaultdict(list)
        for k, counts in terms.items():
            factor = self.k1 * (1 - self.b + self.b * counts.total() / avg)
            for w, freq in counts.items():
                idf = math.log1p((count - df[w] + 0.5) / (df[w] + 0.5))
                self.postings[w].append(
                    (k, idf * (self.k1 + 1) * freq / (freq + factor))
                )

    def search(self, question):
        scores = defaultdict(float)
        for token in dict.fromkeys(words(question)):
            for key, value in self.postings.get(token, ()):
                scores[key] += value
        ranked = heapq.nsmallest(2, scores, key=lambda key: (-scores[key], key))
        return [{"id": k, "text": self.docs[k], "score": scores[k]} for k in ranked]


def documents(rows):
    docs = {}
    for row in rows:
        key = doc_id(row["support"])
        if key:
            docs.setdefault(key, row["support"])
    return docs


def write_split(path, split, rows, docs):
    index = BM25(docs)
    counts = Counter()
    distribution = Counter()
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for i, row in enumerate(rows):
            question = row["question"].strip()
            hits = index.search(question)
            opts, gold = options(row)
            support = doc_id(row["support"])
            key = digest(f"{split}|{i}|{question}")[:24]
            item = dict(
                id=key,
                question=question,
                options=opts,
                gold=gold,
                support_id=support,
                hits=hits,
            )
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            distribution[gold] += 1
            counts["duplicate_options"] += len(set(opts)) < 4
            counts["duplicate_correct_text"] += (
                opts.count(row["correct_answer"].strip()) > 1
            )
            counts["with_hits"] += bool(hits)
            counts["with_support"] += bool(support)
            counts["with_two_hits"] += len(hits) == 2
            for k in (1, 2):
                counts[f"found_at_{k}"] += any(h["id"] == support for h in hits[:k])
    for k in (1, 2):
        counts[f"recall_at_{k}"] = (
            counts[f"found_at_{k}"] / counts["with_support"]
            if counts["with_support"]
            else None
        )
    return dict(
        count=len(rows),
        documents=len(docs),
        gold=dict(distribution),
        **counts,
        coverage=counts["with_hits"] / len(rows),
        pool_sha256=digest(json.dumps(docs, ensure_ascii=False, sort_keys=True)),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def prepare(archive, output):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected SciQ archive SHA-256")
    with ZipFile(archive) as z:
        raw = {s: json.loads(z.read(f"SciQ dataset-2 3/{s}.json")) for s in SIZES}
    if {s: len(rows) for s, rows in raw.items()} != SIZES:
        raise ValueError("Unexpected SciQ split sizes")
    output.mkdir(parents=True, exist_ok=False)
    kept, drops = clean(raw)
    pools = documents(kept)
    train = random.Random(SEED).sample(kept, TRAIN_N)
    report = dict(
        source=URL,
        input_sha256=SHA256,
        raw_counts=SIZES,
        seed=SEED,
        dropped_train=drops,
        eligible_train=len(kept),
        splits={},
        retrieval=dict(
            k1=BM25.k1, b=BM25.b, top_k=2, query="question", stop_words=sorted(STOP)
        ),
    )
    for s in SIZES:
        rows = train if s == "train" else raw[s]
        docs = pools if s == "train" else pools | documents(rows)
        report["splits"][s] = write_split(output / (s + ".jsonl"), s, rows, docs)
    (output / "manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def load_rows(source, split):
    file = source / f"{split}.jsonl"
    # A valid passage contains U+2028. Only physical JSONL lines delimit examples.
    rows = [json.loads(line) for line in file.read_bytes().splitlines()]
    if len({r["id"] for r in rows}) != len(rows) or not rows:
        raise ValueError("Empty or repeated IDs")
    if any(r["gold"] not in tuple("ABCD") or len(r["hits"]) > 2 for r in rows):
        raise ValueError("Invalid candidate list or search result")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.output), indent=2))


if __name__ == "__main__":
    main()
