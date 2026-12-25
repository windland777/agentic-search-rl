import csv
import json
import sys
from collections import Counter


def metrics(rows):
    n = len(rows)
    good = sum(int(r["correct"]) for r in rows)
    answered = sum(int(r["answered"]) for r in rows)
    stops = Counter(r["stop"] for r in rows)

    def total(key):
        return sum(int(row.get(key, 0)) for row in rows)

    def ratio(a, b):
        return a / b if b else None

    searches, calls, questions = total("searches"), total("calls"), total("asked")
    effective, errors, recovered = (
        total("effective"),
        total("timeouts"),
        total("recovered"),
    )
    ambiguity_known = all("ambiguous" in row for row in rows)
    return dict(
        searches=searches,
        calls=calls,
        calls_per_task=ratio(calls, n),
        duplicate_rate=ratio(total("duplicate"), searches),
        asked=questions,
        effective=effective,
        effective_rate=ratio(effective, questions),
        false_question_rate=ratio(questions - effective, n - total("ambiguous"))
        if ambiguity_known
        else None,
        timeouts=errors,
        recovered=recovered,
        retry_recovery=ratio(recovered, errors),
        total=n,
        correct=good,
        answered=answered,
        accuracy=ratio(good, n),
        coverage=ratio(answered, n),
        answered_accuracy=good / answered if answered else None,
        wrong_share=ratio(answered - good, n),
        abstention=ratio(stops["abstain"], n),
        stops=dict(stops),
    )


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    print(
        json.dumps(
            {
                m: metrics([r for r in rows if r["mode"] == m])
                for m in sorted({r["mode"] for r in rows})
            },
            indent=2,
        )
    )
