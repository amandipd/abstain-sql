"""Copies 6 to 20 of every design, for grading calibration and test answers (settled 2026-12-11).

The judge (`checker/testsuite.py`) uses 2 sets of copies:

- **Training reward: copies 1 to 5.** Phase 1's keep rules were checked on these, and 5 keep every judgement at
  about 2 ms.
- **Calibration and test: copies 1 to 20.** The error guarantee rests on these grades, so they get the strictest
  judge. On 24,860 fresh wrong queries, 5 copies missed 3.6% of the mistakes 20 copies caught; 10 copies would
  have missed 1.8% (archive/experiments/copies/).

Copies 6 to 20 come from the filler's own recipe, seeded `<seed>:<design>:copy<k>`, so they are exactly the copies
`fill --copies 20` would write, and copies 1 to 5 stay unchanged. They were never seen by the keep rules, so a gold
query can be ill-defined on one of them. For each answerable question, `usable_copies` keeps copies 1 to 5 and
adds each extra copy where the gold's answer is as well defined as on the first 5:

- the gold runs cleanly and returns at least 1 row;
- a question whose gold returns exactly 1 row on copies 1 to 5 still returns exactly 1 (a "which has the most"
  question with a tie would otherwise have 2 right answers);
- a sorted "top N" question returns N rows and has no tie in its top N: 2 opposite tie-breaks give the same answer;
- a name the gold reports is unique in its table on that copy, so the name identifies one row.

A copy that fails any check is left out for that question only. Each answerable record gains `eval_copies`, the
copy numbers to grade it on; questions to decline get None, since any SQL answer to them is wrong.

Run on an existing build from the repo root (about 2 minutes; `build.py` runs it too):

    uv run python -m data.generator.eval_copies
"""

from __future__ import annotations

import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from data.generator import copies as cp
from data.generator import fill
from data.generator import schemas as gen

TRAIN_COPIES = cp.COPIES  # 5
EVAL_COPIES = 20

_LIMIT_AT_END = re.compile(r"\s+LIMIT\s+(\d+)\s*$", re.IGNORECASE)
_TABLES = re.compile(r"\b(?:FROM|JOIN)\s+(\w+)", re.IGNORECASE)


def fill_extra(folder: Path, eval_copies: int = EVAL_COPIES) -> list[Path]:
    """Write copy_6.sqlite ... copy_<eval_copies>.sqlite for one design, from the seed recipe of its copy 1."""
    schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    first = json.loads((folder / "copies.json").read_text(encoding="utf-8"))["copies"][0]["seed"]
    if not first.endswith(":copy1"):
        raise ValueError(f"{folder.name}: unexpected seed {first!r}")
    for old in folder.glob("copy_*.sqlite"):
        k = int(old.stem.split("_")[1])
        if k > eval_copies:
            old.unlink()
    paths = []
    for k in range(TRAIN_COPIES + 1, eval_copies + 1):
        path = folder / f"copy_{k}.sqlite"
        fill.write_copy(schema, fill.fill_copy(schema, random.Random(first[: -len("copy1")] + f"copy{k}")), path)
        paths.append(path)
    return paths


def _named_tables(sql: str, schema: dict) -> list[tuple[str, str]]:
    """(table, name column) for every table in the query whose name column the query reports."""
    used = {t.lower() for t in _TABLES.findall(sql)}
    out = []
    for t in schema["tables"]:
        name = next((c["name"] for c in t["columns"] if c["role"] == "entity_name"), None)
        if not name or t["name"].lower() not in used:
            continue
        qualified = re.search(rf"\b{t['name']}\.{name}\b", sql)
        bare = len(used) == 1 and re.search(rf"\b{name}\b", sql)
        if qualified or bare:
            out.append((t["name"], name))
    return out


def usable_copies(record: dict, schema: dict, folder: Path, eval_copies: int = EVAL_COPIES) -> list[int]:
    """Copies 1 to 5, plus every extra copy where the gold's answer is as well defined as on the first 5."""
    sql = record["gold_sql"]
    single_row = all(n == 1 for n in record["gold_row_counts"])
    limit = _LIMIT_AT_END.search(sql)
    named = _named_tables(sql, schema)
    keep = list(range(1, TRAIN_COPIES + 1))
    for k in range(TRAIN_COPIES + 1, eval_copies + 1):
        path = folder / f"copy_{k}.sqlite"
        gold = cp.run_readonly(path, sql)
        if gold.status != "ok" or not gold.rows:
            continue
        if single_row and len(gold.rows) != 1:
            continue
        if limit:
            if len(gold.rows) != int(limit.group(1)):
                continue
            up = cp.run_readonly(path, sql[: limit.start()] + ", 1 ASC" + sql[limit.start() :])
            down = cp.run_readonly(path, sql[: limit.start()] + ", 1 DESC" + sql[limit.start() :])
            if up.rows != down.rows:
                continue
        unique = (cp.run_readonly(path, f"SELECT COUNT(*) = COUNT(DISTINCT {n}) FROM {t}") for t, n in named)
        if not all(u.status == "ok" and u.rows == [(1,)] for u in unique):
            continue
        keep.append(k)
    return keep


def _design(args: tuple[str, list[dict], int]) -> list[tuple[str, list[int]]]:
    folder, records, eval_copies = args
    folder = Path(folder)
    fill_extra(folder, eval_copies)
    schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    return [(r["question_id"], usable_copies(r, schema, folder, eval_copies)) for r in records]


def add_eval_copies(root: Path, records: list[dict], eval_copies: int = EVAL_COPIES, workers: int = 8) -> dict:
    """Fill copies 6 to `eval_copies` of every design and set `eval_copies` on every record; returns counts."""
    by_design: dict[str, list[dict]] = {}
    for r in records:
        by_design.setdefault(r["schema_id"], [])
        if r["kind"] == "answerable":
            by_design[r["schema_id"]].append(r)
    jobs = [(str(root / sid), rs, eval_copies) for sid, rs in by_design.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        usable = dict(pair for part in pool.map(_design, jobs, chunksize=4) for pair in part)
    for r in records:
        r["eval_copies"] = usable.get(r["question_id"]) if r["kind"] == "answerable" else None
    counts = [len(v) for v in usable.values()]
    return {
        "eval_copies": eval_copies,
        "answerable": len(counts),
        "mean_usable_copies": round(sum(counts) / max(len(counts), 1), 2),
        "fewest_usable_copies": min(counts, default=0),
        "questions_with_all_copies": sum(c == eval_copies for c in counts),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=gen.DEFAULT_OUT)
    parser.add_argument("--copies", type=int, default=EVAL_COPIES, help=f"copies to grade on (default {EVAL_COPIES})")
    args = parser.parse_args(argv)
    path = args.root / "questions.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    summary = add_eval_copies(args.root, records, args.copies)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
