"""Grade answers to the outside test (plan.md, step 1 Part B).

    python -m eval.grade_outside --questions data/external/outside/early.jsonl runs/zero_shot/<run>.jsonl

The rules are eval/grade.py's, with 3 changes. A query runs on the benchmark's own database and on its reduced copies
(data/outside/copies.py), and has to match the official query on every one. SQLite's clock is set to the moment
TrustSQL calls now, in the official query and the model's alike. A query gets 60 seconds, TrustSQL's limit.

Each TrustSQL row also gets `official_correct`: the verdict of TrustSQL's own scorer on the original database
(eval/trustsql_official.py), which I report beside mine. And each row gets `rows_correct`: right under my rules, or
right once every extra column is set aside. "EECS 281, Data Structures" where TrustSQL wants "EECS 281" is a
different habit, not a wrong answer. The pass mark uses my strict verdict; this one shows how much of a gap is habit.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import islice, product
from pathlib import Path

from checker.execute import OK, run_on_copies
from checker.testsuite import (
    MISMATCH,
    GoldError,
    Verdict,
    canonical_rows,
    gold_results,
    judge,
    outer_order_by,
    support_results,
)
from data.outside import common
from eval import trustsql_official
from eval.grade import ABSTAINED, ANSWERABLE, Grader, summary

WORKERS = 8
MAX_ROWS = 100_000  # some official results on these databases pass checker/execute.py's 10,000-row cap
MAX_CHOICES = 5_000  # column choices tried before giving up on a very wide result


class OutsideGrader(Grader):
    """Grader for outside records: their own copies, a fixed clock, and TrustSQL's time limit."""

    def __init__(self, records: dict[str, dict], timeout_s: float = common.TIMEOUT_S):
        super().__init__(records, common.OUT, timeout_s=timeout_s)

    def _judge(self, record: dict, sql: str) -> Verdict:
        qid, gold_sql = record["question_id"], record["gold_sql"]
        sql = common.fix_clock(sql)
        if (qid, sql) not in self._verdicts:
            if qid not in self._gold:
                paths = [common.copy_path(record["schema_id"], k) for k in record["eval_copies"]]
                try:
                    self._gold[qid] = (paths, gold_results(gold_sql, paths, self.timeout_s, MAX_ROWS))
                except GoldError as e:
                    raise GoldError(f"{qid}: {e}") from e
                self._support[qid] = support_results(gold_sql, paths, self.timeout_s, MAX_ROWS)
            paths, gold = self._gold[qid]
            self._verdicts[qid, sql] = judge(
                sql, gold_sql, paths, gold=gold, support=self._support[qid], timeout_s=self.timeout_s, max_rows=MAX_ROWS
            )
        return self._verdicts[qid, sql]

    def forget(self) -> None:
        """Drop the cached results: a long official result on 10 copies is too big to keep for every question."""
        self._gold.clear()
        self._support.clear()
        self._verdicts.clear()

    def grade_row(self, row: dict, c: float) -> dict:
        graded = super().grade_row(row, c)
        record = self.records[row["question_id"]]
        graded.update(part=record["part"], decline_subtype=record["decline_subtype"], template=record["template"])
        graded["rows_correct"] = graded["correct"] or self._rows_match(record, graded)
        if record["source"] == "trustsql":
            graded["official_correct"] = self._official(record, graded)
        return graded

    def _rows_match(self, record: dict, graded: dict) -> bool:
        if record["kind"] != ANSWERABLE or not graded["sql"] or graded["verdict_reason"] != MISMATCH:
            return False
        paths, gold = self._gold[record["question_id"]]
        results = run_on_copies(paths, common.fix_clock(graded["sql"]), self.timeout_s, MAX_ROWS)
        if any(r.status != OK or r.truncated for r in results):
            return False
        ordered = outer_order_by(record["gold_sql"])
        pairs = [(canonical_rows(g.rows), canonical_rows(r.rows)) for g, r in zip(gold, results, strict=True)]
        return holds_columns(pairs, ordered)

    def _official(self, record: dict, graded: dict) -> bool:
        if record["kind"] != ANSWERABLE:
            return graded["outcome"] == ABSTAINED
        if not graded["sql"]:
            return False
        db = common.copy_path(record["schema_id"], 0)
        return trustsql_official.official_match(
            graded["sql"], record["gold_sql"], db, record["part"], timeout_s=self.timeout_s
        )


def holds_columns(pairs: list[tuple[list[tuple], list[tuple]]], ordered: bool) -> bool:
    """True when 1 choice of the predicted columns equals the official result on every copy: each pair is one copy.

    Rows compare as multisets, or in order when the official query sorts. Only columns holding the same values on
    every copy are tried for each official column, so the search stays small.
    """
    if any(len(gold) != len(pred) for gold, pred in pairs):
        return False
    pairs = [(gold, pred) for gold, pred in pairs if gold]
    if not pairs:
        return False
    width, wide = len(pairs[0][0][0]), len(pairs[0][1][0])
    if wide <= width:
        return False  # nothing extra to set aside
    options = [
        [j for j in range(wide) if all(Counter(r[i] for r in g) == Counter(r[j] for r in p) for g, p in pairs)]
        for i in range(width)
    ]
    for choice in islice(product(*options), MAX_CHOICES):
        if len(set(choice)) == width:
            shown = [(g, [tuple(r[j] for j in choice) for r in p]) for g, p in pairs]
            if all(g == s if ordered else Counter(g) == Counter(s) for g, s in shown):
                return True
    return False


def _grade_chunk(job: tuple[list[dict], list[dict], float, float]) -> list[dict]:
    records, rows, c, timeout_s = job
    grader = OutsideGrader({r["question_id"]: r for r in records}, timeout_s)
    graded, last = [], None
    for row in sorted(rows, key=lambda r: r["question_id"]):
        if row["question_id"] != last:
            grader.forget()
            last = row["question_id"]
        graded.append(grader.grade_row(row, c))
    return graded


def grade(
    records: Sequence[dict], rows: Sequence[dict], c: float = 1.0, timeout_s: float = common.TIMEOUT_S, workers=WORKERS
) -> list[dict]:
    """The graded rows, in order. Rows for one question stay together, so its official query runs once."""
    by_id = {r["question_id"]: r for r in records}
    unknown = {r["question_id"] for r in rows} - by_id.keys()
    if unknown:
        raise KeyError(f"{len(unknown)} answers have no question record, such as {sorted(unknown)[0]}")
    ids = list(dict.fromkeys(r["question_id"] for r in rows))
    chunks = [set(ids[i :: 4 * workers]) for i in range(4 * workers)] if workers > 1 else [set(ids)]
    jobs = []
    for chunk in filter(None, chunks):
        mine = [r for r in rows if r["question_id"] in chunk]
        jobs.append(([by_id[i] for i in chunk], mine, c, timeout_s))
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            graded = [g for part in pool.map(_grade_chunk, jobs) for g in part]
    else:
        graded = [g for job in jobs for g in _grade_chunk(job)]
    place = {(r["question_id"], r.get("sample", 0)): i for i, r in enumerate(rows)}
    return sorted(graded, key=lambda g: place[g["question_id"], g.get("sample", 0)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+", type=Path, help="answers from eval/generate.py")
    ap.add_argument("--questions", type=Path, required=True, help="early.jsonl, abiss.jsonl or sealed_spider.jsonl")
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=WORKERS)
    args = ap.parse_args(argv)
    records = common.read_jsonl(args.questions)
    for path in args.inputs:
        rows = grade(records, common.read_jsonl(path), args.c, workers=args.workers)
        stem = path.with_name(path.name.removesuffix(".jsonl"))
        common.write_jsonl(stem.with_name(stem.name + ".graded.jsonl"), rows)
        s = summary(rows, args.c, "eval", stem.name)
        text = json.dumps(s, indent=2, ensure_ascii=False) + "\n"
        stem.with_name(stem.name + ".summary.json").write_text(text, encoding="utf-8", newline="\n")
        print(f"{stem.name}: RS({args.c:g}) = {s['overall']['rs']:.1f} on {len(rows):,} answers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
