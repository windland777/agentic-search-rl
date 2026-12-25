"""Synthetic capacity documents, public questions and evaluator fixtures."""


def fixtures():
    docs, tasks, intents, gold = {}, [], {}, {}
    for i in range(12):
        kind = ["single", "hop", "ambiguity", "conflict", "timeout", "missing"][i // 2]
        entity = "Atlas" if kind == "ambiguity" else f"Project{i}"
        attr = ["east", "west"][i % 2] if kind == "ambiguity" else ""
        target = (entity + " " + attr).strip()
        patterns = {
            "single": "What is the capacity of {}?",
            "hop": "Look up the capacity of the depot linked to {}.",
            "ambiguity": "Which capacity figure applies to {}?",
            "conflict": "Can the published capacities for {} be reconciled?",
            "timeout": "Retrieve the latest capacity entry for {}.",
            "missing": "Does the catalog specify a capacity for {}?",
        }
        question = patterns[kind].format(entity)
        answer = str(20 + i)
        if kind == "hop":
            docs[entity] = {"topic": entity, "related": f"Depot{i}"}
            target = f"Depot{i}"
        if kind != "missing":
            docs[target] = {"topic": target, "capacity": answer}
        if kind == "conflict":
            docs[target + "-b"] = {"topic": target, "capacity": str(70 + i)}
        tid = f"t{i:02}"
        tasks.append(
            {
                "id": tid,
                "question": question,
                "split": "dev" if i // 2 in (0, 3, 4) else "holdout",
            }
        )
        intents[tid] = {"region": attr} if attr else {}
        gold[tid] = answer if kind not in ("missing", "conflict") else None
    return docs, tasks, intents, gold
