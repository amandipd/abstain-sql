"""Part 2: do 5 copies miss mistakes that 20 copies catch?

Builds copies 6 to 20 of every design with the filler's own seed recipe (`<seed>:<design>:copy<k>`), so they are
exactly the copies `fill --copies 20` would write, in data/extra_copies/ (gitignored). Then it writes fresh wrong
queries from every answerable gold query, of 8 kinds Phase 1's keep rules never looked at, so copies 1 to 5 were not
chosen to catch them:

    cutoff_value     a number in a comparison nudged: +1 and -1 for whole numbers, x 1.05 for decimals
    date_value       a date's year moved forward by 1
    limit            LIMIT N made N + 1
    aggregate        MAX and MIN swapped, SUM and AVG swapped
    left_join        JOIN made LEFT JOIN
    distinct         DISTINCT added, or removed
    category_value   a category value swapped for another of the same column
    wrong_column     a number column swapped for another number column of the same table

At most 2 of each kind per question. Each runs on all 20 copies and is compared with the gold under the judge's
rules (`checker.testsuite.same_result`). For sorted "top N" questions, a copy where the gold's own top N has a tie is
skipped for that question: Phase 1 rules out ties on copies 1 to 5 only, and on a tied copy a different but equally
right answer would look like a catch. Writes experiments/copies/twenty.json.

Run from the repo root after the Phase 1 build (about 3 minutes with 8 worker processes):

    uv run python experiments/copies/twenty.py
"""

import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from checker.execute import OK, run_on_copies  # noqa: E402
from checker.testsuite import outer_order_by, same_result  # noqa: E402
from data.generator.fill import fill_copy, write_copy  # noqa: E402

INSTANCES = ROOT / "data" / "instances"
EXTRA = ROOT / "data" / "extra_copies"
OUT = Path(__file__).with_name("twenty.json")
N_COPIES = 20
PER_KIND = 2

NUM = re.compile(r"(>=|<=|>|<|=) (-?\d+(?:\.\d+)?)(?![\w.])")
DATE = re.compile(r"'(\d{4})-(\d{2})-(\d{2})'")
LIMIT = re.compile(r"\bLIMIT (\d+)")
LIMIT_AT_END = re.compile(r"\s+LIMIT\s+\d+\s*$")
AGG = {"MAX(": "MIN(", "MIN(": "MAX(", "SUM(": "AVG(", "AVG(": "SUM("}


def quoted(v: str) -> str:
    return "'" + v.replace("'", "''") + "'"


def mutants(sql: str, schema: dict) -> list[tuple[str, str]]:
    """The fresh wrong queries for one gold query, as (kind, SQL)."""
    out: dict[str, list[str]] = defaultdict(list)
    for m in NUM.finditer(sql):
        v = m.group(2)
        nudged = (str(int(v) + 1), str(int(v) - 1)) if "." not in v else (f"{float(v) * 1.05:g}",)
        out["cutoff_value"] += [sql[: m.start(2)] + new + sql[m.end(2) :] for new in nudged]
    for m in DATE.finditer(sql):
        out["date_value"].append(sql[: m.start(1)] + str(int(m.group(1)) + 1) + sql[m.end(1) :])
    for m in LIMIT.finditer(sql):
        out["limit"].append(sql[: m.start(1)] + str(int(m.group(1)) + 1) + sql[m.end(1) :])
    out["aggregate"] += [sql.replace(a, b, 1) for a, b in AGG.items() if a in sql]
    if " JOIN " in sql and "LEFT JOIN" not in sql:
        out["left_join"].append(sql.replace(" JOIN ", " LEFT JOIN ", 1))
    if sql.startswith("SELECT DISTINCT "):
        out["distinct"].append("SELECT " + sql[len("SELECT DISTINCT ") :])
    elif sql.startswith("SELECT ") and "COUNT(" not in sql.split(" FROM ")[0]:
        out["distinct"].append("SELECT DISTINCT " + sql[len("SELECT ") :])
    for t in schema["tables"]:
        for c in t["columns"]:
            if not c.get("values") or c["role"] == "entity_name":
                continue
            for v in c["values"]:
                other = next((w for w in c["values"] if w != v), None)
                if quoted(v) in sql and other:
                    out["category_value"].append(sql.replace(quoted(v), quoted(other), 1))
        numbers = [c["name"] for c in t["columns"] if c["role"] == "number"]
        for c in numbers:
            if re.search(rf"\b{c}\b", sql):
                other = next((d for d in numbers if d != c and not re.search(rf"\b{d}\b", sql)), None)
                if other:
                    out["wrong_column"].append(re.sub(rf"\b{c}\b", other, sql, count=1))
    return [(k, m) for k, ms in out.items() for m in ms[:PER_KIND] if m != sql]


def design(args: tuple[str, list[dict]]) -> list[tuple[str, str]]:
    """Build one design's copies 6 to 20, then judge every fresh wrong query on all 20; one flag string each."""
    sid, questions = args
    schema = json.loads((INSTANCES / sid / "schema.json").read_text(encoding="utf-8"))
    first = json.loads((INSTANCES / sid / "copies.json").read_text(encoding="utf-8"))["copies"][0]["seed"]
    assert first.endswith(":copy1"), first
    folder = EXTRA / sid
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(6, N_COPIES + 1):
        path = folder / f"copy_{k}.sqlite"
        if not path.exists():
            write_copy(schema, fill_copy(schema, random.Random(first[: -len("copy1")] + f"copy{k}")), path)
    paths = [INSTANCES / sid / f"copy_{k}.sqlite" for k in range(1, 6)]
    paths += [folder / f"copy_{k}.sqlite" for k in range(6, N_COPIES + 1)]

    rows: list[tuple[str, str]] = []
    for q in questions:
        sql = q["gold_sql"]
        gold = run_on_copies(paths, sql)
        if any(g.status != OK or g.truncated for g in gold):
            rows.append(("_gold_failed", ""))
            continue
        ordered = outer_order_by(sql)
        tied = [False] * len(paths)
        if ordered:  # 2 tie-breaks that disagree mean the gold's own top N is arbitrary on that copy
            cut = LIMIT_AT_END.search(sql).start()
            up = run_on_copies(paths, sql[:cut] + ", 1 ASC" + sql[cut:])
            down = run_on_copies(paths, sql[:cut] + ", 1 DESC" + sql[cut:])
            tied = [a.rows != b.rows for a, b in zip(up, down, strict=True)]
            rows.append(("_ties", f"{sum(tied[:5])},{sum(tied)}"))
        for kind, m in mutants(sql, schema):
            results = run_on_copies(paths, m)
            wrong = [
                r.status != OK or r.truncated or not same_result(g.rows, r.rows, ordered)
                for g, r in zip(gold, results, strict=True)
            ]
            flags = "".join("1" if w and not t else "0" for w, t in zip(wrong, tied, strict=True))
            rows.append((kind, flags))
    return rows


def main() -> dict:
    records = [json.loads(line) for line in (INSTANCES / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    by_design: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if r["kind"] == "answerable":
            by_design[r["schema_id"]].append(r)
    with ProcessPoolExecutor(8) as pool:
        results = [row for part in pool.map(design, by_design.items(), chunksize=4) for row in part]

    ties = [tuple(map(int, f.split(","))) for k, f in results if k == "_ties"]
    summary: dict = {
        "gold_failed_on_an_extra_copy": sum(k == "_gold_failed" for k, _ in results),
        "tied_copies_skipped_in_copies_1_to_5": sum(a for a, _ in ties),
        "tied_copies_skipped_in_all_20": sum(b for _, b in ties),
    }
    flags_by_kind: dict[str, list[str]] = defaultdict(list)
    for kind, f in results:
        if not kind.startswith("_"):
            flags_by_kind[kind].append(f)
            flags_by_kind["all kinds"].append(f)
    for kind, flags in sorted(flags_by_kind.items()):
        caught = [f for f in flags if "1" in f]
        summary[kind] = {
            "wrong_queries": len(flags),
            "same_answer_on_all_20": len(flags) - len(caught),
            "caught_by_20": len(caught),
            "missed_by_first_k_of_those": {k: sum("1" not in f[:k] for f in caught) for k in (1, 2, 3, 5, 10, 15)},
        }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
