"""Build a self-contained OPD replay from logged actions, without loading SciQ or models."""

import json
from pathlib import Path

from opd_report import check_probs, read

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/opd-full"
DOCS = ROOT / "docs"


def examples():
    # Freeze the first direct answer, up to three one-read paths from batch 0,
    # and the first complete two-read path. Stop before the active end of the log.
    paths = {}
    with (RUN / "actions.jsonl").open(encoding="utf-8") as stream:
        for line, text in enumerate(stream, 1):
            row = json.loads(text)
            if row["batch"] >= 10:
                break
            check_probs(row)
            path = paths.setdefault((row["batch"], row["id"]), [])
            if row["depth"] != len(path) or (path and path[-1]["code"] != "E"):
                raise ValueError(f"Broken student path at line {line}")
            path.append(dict(row, line=line))
            if len(path) == 3 and row["code"] != "E":
                break
    first = [
        p for (batch, _), p in paths.items() if batch == 0 and p[-1]["code"] != "E"
    ]
    double = next(
        (p for p in paths.values() if len(p) == 3 and p[-1]["code"] != "E"), None
    )
    if not double or not first:
        raise ValueError("尚未找到完整的双次检索轨迹和首批样本")
    return [
        double,
        *[p for p in first if len(p) == 2][:3],
        *[p for p in first if len(p) == 1][:1],
    ]


def main():
    cfg = read(RUN / "config.json")
    data = dict(
        paths=examples(),
        probe=read(ROOT / "runs/opd-probe/done.json"),
        student=cfg["student"],
        teacher=Path(cfg["teacher"]["model"]).name,
    )
    template = (DOCS / "opd.template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    page = DOCS / "opd.html"
    page.write_text(template.replace("__OPD_DATA__", payload), encoding="utf-8")
    print(page, sum(map(len, data["paths"])), "decisions")


if __name__ == "__main__":
    main()
