"""The correctness judge: is a model's SQL right? (plan steps 2.2 and 2.3)

The reward and the guarantee both trust this module, so it states every rule it applies. A prediction is correct
only if its result equals the gold query's result on every filled copy of the database: 5 copies for the synthetic
data. One copy is not enough, because a wrong query can return the right rows on one set of rows by coincidence
(Zhong et al. 2020, arXiv 2010.02840).

Two results are equal under 7 rules, which I settled on 2026-12-11 (research/notes/result_comparison.md):

1. Rows compare as a multiset: order is ignored, but a row that appears twice must appear twice. BIRD and most RL
   rewards compare sets, which hides a missing or extra repeated row; 225 of our 9,600 gold answers repeat a row.
2. Order counts only when the gold query's outer level ends in ORDER BY. `outer_order_by` reads that from the
   query's structure: an ORDER BY inside parentheses, a string, a quoted name, or a comment does not count. Spider's
   checker searches the gold text for "order by" instead, which misfires on subqueries. Our sorted gold queries all
   end in LIMIT, and Phase 1 drops any with a tie in the top N, so their order is fully fixed.
3. Both results need the same number of columns. Column names are ignored, and so is column order: "total, name"
   matches "name, total", as in Spider's checker. One column order must work on every copy, so a prediction cannot
   line its columns up one way on copy 1 and another way on copy 2. An extra column is wrong, so a model cannot
   cover 2 readings of a question by returning both.
4. Numbers compare by value, rounded to 4 decimal places, so 3 equals 3.0 and 2.00004 equals 2.0. Phase 1's own
   checks compare at 4 places, so the judge sees every difference the build relied on. 2 values that straddle a
   rounding boundary (0.123449 and 0.12345) can still differ; no gold answer depends on that.
5. Text never equals a number: '3' is not 3. Text compares exactly, case and spaces included.
6. NULL equals NULL and nothing else: NULL is not 0 and not ''.
7. A prediction that errors, times out, is refused (anything but a single read), or hits the row cap on any copy
   is wrong. `checker/execute.py` runs it under those limits.

A gold query that fails on a copy raises `GoldError`: that is a data bug, not a wrong answer. A gold result that is
empty matches only an empty prediction; Phase 1 keeps no question whose gold answer is empty on any copy (step 2.4).

No LLM takes part. LLM judges agree with human experts more often than result matching does, but as a training
reward they get gamed, so an LLM may only flag disagreements offline (research/notes/result_comparison.md).

Limits, stated plainly. "Correct" means equal results on these copies, not equal queries on every possible
database; a wrong query that agrees with the gold on all 5 copies still passes. Under ORDER BY ... LIMIT on outside
data such as BIRD, a tie at the cut can fail a right answer. A wide result whose columns all hold the same values
tries at most `MAX_COLUMN_ORDERS` column orders (8!), then adds the prediction's own order if that one works.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from checker.execute import DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_S, OK, Result, run_on_copies, run_query

DECIMALS = 4
MAX_COLUMN_ORDERS = 40_320  # 8!; past this many tries, only the prediction's own column order is checked

MATCH = "match"  # equal results on every copy
MISMATCH = "mismatch"  # ran cleanly on every copy it reached, but a result differs
FAILED = "failed"  # errored, timed out, or was refused on some copy
TRUNCATED = "truncated"  # returned more rows than the cap on some copy

_NULL = ("null",)


class GoldError(Exception):
    """The gold query failed, timed out, was refused, or hit the row cap on a copy: a data bug."""


@dataclass(frozen=True)
class Verdict:
    """The judge's decision on one prediction."""

    correct: bool
    reason: str  # MATCH, MISMATCH, FAILED, or TRUNCATED
    copy: int | None = None  # 0-based index of the copy that decided a wrong verdict; None when correct
    detail: str | None = None  # why it was wrong; None when correct


def canonical_value(v: object) -> tuple:
    """One cell in a form where equal means equal under rules 4 to 6: tagged by kind, numbers rounded."""
    if v is None:
        return _NULL
    if isinstance(v, int):  # bool is an int too; SQLite never returns one
        return ("num", v)
    if isinstance(v, float):
        return ("num", round(v, DECIMALS))
    if isinstance(v, str):
        return ("text", v)
    if isinstance(v, bytes | bytearray | memoryview):
        return ("blob", bytes(v))
    raise TypeError(f"SQLite does not return {type(v).__name__} values")


def canonical_rows(rows: Iterable[Sequence]) -> list[tuple]:
    """Every cell of every row through `canonical_value`, order kept."""
    return [tuple(canonical_value(v) for v in row) for row in rows]


def _outer_words(sql: str) -> list[str]:
    """The words and symbols at the query's outer level, upper case, skipping comments, strings, and brackets."""
    words: list[str] = []
    depth, i, n = 0, 0, len(sql)
    while i < n:
        c = sql[i]
        if sql.startswith("--", i):
            end = sql.find("\n", i)
            i = n if end < 0 else end + 1
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            i = n if end < 0 else end + 2
        elif c in "'\"`":  # a string or quoted name; a doubled quote inside it stands for 1 quote
            j = i + 1
            while j < n and not (sql[j] == c and not sql.startswith(c * 2, j)):
                j += 2 if sql.startswith(c * 2, j) else 1
            i = j + 1
            if depth == 0:
                words.append(c)
        elif c == "[":  # SQLite also quotes names in square brackets
            end = sql.find("]", i + 1)
            i = n if end < 0 else end + 1
            if depth == 0:
                words.append(c)
        elif c == "(":
            if depth == 0:
                words.append(c)
            depth += 1
            i += 1
        elif c == ")":
            depth = max(0, depth - 1)
            i += 1
        elif c.isalnum() or c == "_":
            j = i
            while j < n and (sql[j].isalnum() or sql[j] == "_"):
                j += 1
            if depth == 0:
                words.append(sql[i:j].upper())
            i = j
        else:
            if depth == 0 and not c.isspace():
                words.append(c)
            i += 1
    return words


def outer_order_by(sql: str) -> bool:
    """True when ORDER BY sorts the query's final result: it sits at the outer level, not in a subquery (rule 2)."""
    words = _outer_words(sql)
    return any(a == "ORDER" and b == "BY" for a, b in zip(words, words[1:], strict=False))


def _why(gold: list[tuple], pred: list[tuple], ordered: bool) -> str:
    """A short reason 2 results differ, for audits and debugging."""
    if not gold or not pred:
        return f"{len(pred)} rows, expected {len(gold)}"
    if len(gold[0]) != len(pred[0]):
        return f"{len(pred[0])} columns, expected {len(gold[0])}"
    if len(gold) != len(pred):
        return f"{len(pred)} rows, expected {len(gold)}"
    return "the rows differ in order" if ordered and Counter(gold) == Counter(pred) else "the values differ"


def column_matches(gold_rows: Iterable[Sequence], pred_rows: Iterable[Sequence], ordered: bool) -> set | None:
    """Every column order under which the 2 results are equal, under rules 1 to 6.

    Each order is a tuple p where p[j] is the predicted column placed at gold position j. Returns None when both
    results are empty, since an empty result says nothing about columns, and an empty set when no order works.
    """
    gold, pred = canonical_rows(gold_rows), canonical_rows(pred_rows)
    if not gold and not pred:
        return None
    if not gold or not pred or len(gold) != len(pred) or len(gold[0]) != len(pred[0]):
        return set()
    k = len(gold[0])
    target = gold if ordered else Counter(gold)

    def equal(order: tuple[int, ...]) -> bool:
        rows = [tuple(row[i] for i in order) for row in pred]
        return rows == target if ordered else Counter(rows) == target

    # A column can only move to a gold position whose values it holds, as a multiset; that prunes the search.
    gold_cols = [Counter(row[j] for row in gold) for j in range(k)]
    pred_cols = [Counter(row[i] for row in pred) for i in range(k)]
    candidates = [[i for i in range(k) if pred_cols[i] == gold_cols[j]] for j in range(k)]

    found: set[tuple[int, ...]] = set()
    tries = 0
    cut_short = False

    def extend(order: list[int]) -> None:
        nonlocal tries, cut_short
        if cut_short:
            return
        j = len(order)
        if j == k:
            if tries == MAX_COLUMN_ORDERS:
                cut_short = True
                return
            tries += 1
            if equal(tuple(order)):
                found.add(tuple(order))
            return
        for i in candidates[j]:
            if i not in order:
                extend([*order, i])

    extend([])
    if cut_short:
        identity = tuple(range(k))
        if equal(identity):
            found.add(identity)
    return found


def same_result(gold_rows: Iterable[Sequence], pred_rows: Iterable[Sequence], ordered: bool) -> bool:
    """True when the 2 results are equal under rules 1 to 6, on one copy."""
    orders = column_matches(gold_rows, pred_rows, ordered)
    return orders is None or bool(orders)


def _check_gold(result: Result, copy: int) -> None:
    if result.status != OK:
        raise GoldError(f"the gold query's status on copy {copy} is {result.status}: {result.error}")
    if result.truncated:
        raise GoldError(f"the gold query returned more rows than the cap on copy {copy}")


def gold_results(
    gold_sql: str,
    paths: Iterable[str | os.PathLike],
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> list[Result]:
    """Run the gold query on every copy, once, so many predictions can reuse it; raises GoldError if it fails."""
    results = run_on_copies(paths, gold_sql, timeout_s, max_rows)
    for copy, result in enumerate(results):
        _check_gold(result, copy)
    return results


def judge(
    pred_sql: str,
    gold_sql: str,
    paths: Iterable[str | os.PathLike],
    *,
    gold: Sequence[Result] | None = None,
    ordered: bool | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> Verdict:
    """Is the prediction right? It must equal the gold result on every copy, under one column order (rules 1 to 7).

    `gold` takes the output of `gold_results` to skip rerunning the gold query; `ordered` overrides rule 2's reading
    of the gold query. The prediction runs copy by copy and the judge stops at the first copy that proves it wrong;
    the verdict's reason and copy describe that copy, even if a later copy would have failed differently.
    """
    paths = list(paths)
    if gold is None:
        gold = gold_results(gold_sql, paths, timeout_s, max_rows)
    else:
        if len(gold) != len(paths):
            raise ValueError(f"{len(gold)} gold results for {len(paths)} copies")
        for copy, result in enumerate(gold):
            _check_gold(result, copy)
    if ordered is None:
        ordered = outer_order_by(gold_sql)

    common: set | None = None  # the column orders that have worked on every copy so far
    for copy, (path, expected) in enumerate(zip(paths, gold, strict=True)):
        result = run_query(path, pred_sql, timeout_s, max_rows)
        if result.status != OK:
            return Verdict(False, FAILED, copy, f"{result.status}: {result.error}")
        if result.truncated:
            return Verdict(False, TRUNCATED, copy, f"more than {max_rows:,} rows")
        orders = column_matches(expected.rows, result.rows, ordered)
        if orders is None:
            continue
        if not orders:
            detail = _why(canonical_rows(expected.rows), canonical_rows(result.rows), ordered)
            return Verdict(False, MISMATCH, copy, detail)
        common = orders if common is None else common & orders
        if not common:
            return Verdict(False, MISMATCH, copy, "no single column order fits every copy")
    return Verdict(True, MATCH)
