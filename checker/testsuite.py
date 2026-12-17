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
3. Both results need the same number of columns, with one narrow exception below. Column names are ignored, and
   so is column order: "total, name" matches "name, total", as in Spider's checker. One column order must work on
   every copy, so a prediction cannot line its columns up one way on copy 1 and another way on copy 2. An extra
   column is wrong, so a model cannot cover 2 readings of a question by returning both.

   The exception, settled 2026-12-17 (results/rounds/round_0_failures.md): an extra column is allowed when it holds
   a value the gold query itself computes to rank, group, or filter groups, that is an expression of its outer
   ORDER BY, GROUP BY, or HAVING. "Which insurance type is most common?" may return the type with its count,
   because the gold query ranks by that count. A column the gold query never computes, such as a second date
   column, still fails, so the hedge above stays closed. `support_sql` builds the gold query with those
   expressions added to its SELECT list, and the prediction must equal that result restricted to the gold columns
   plus some of the added ones, under one column choice and order on every copy. A verdict passed this way has
   reason MATCH_EXTRA, so the strict count stays recoverable.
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
from itertools import combinations

from checker.execute import DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_S, OK, Result, run_on_copies, run_query

DECIMALS = 4
MAX_COLUMN_ORDERS = 40_320  # 8!; past this many tries, only the prediction's own column order is checked

MATCH = "match"  # equal results on every copy
MATCH_EXTRA = "match_extra_columns"  # equal on every copy once allowed extra columns are set aside (rule 3)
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
    reason: str  # MATCH, MATCH_EXTRA, MISMATCH, FAILED, or TRUNCATED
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


AGGREGATES = ("COUNT", "SUM", "AVG", "MIN", "MAX", "TOTAL", "GROUP_CONCAT")
_STOP = {"GROUP": ("HAVING", "ORDER", "LIMIT", "WINDOW"), "HAVING": ("ORDER", "LIMIT", "WINDOW"), "ORDER": ("LIMIT",)}


def _outer_tokens(sql: str) -> list[tuple[str, int, int]]:
    """(word, start, end) for each word or symbol at the query's outer level, by the scan `_outer_words` uses."""
    tokens: list[tuple[str, int, int]] = []
    depth, i, n = 0, 0, len(sql)
    while i < n:
        c = sql[i]
        if sql.startswith("--", i):
            end = sql.find("\n", i)
            i = n if end < 0 else end + 1
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            i = n if end < 0 else end + 2
        elif c in "'\"`":
            j = i + 1
            while j < n and not (sql[j] == c and not sql.startswith(c * 2, j)):
                j += 2 if sql.startswith(c * 2, j) else 1
            if depth == 0:
                tokens.append((c, i, j + 1))
            i = j + 1
        elif c == "[":
            end = sql.find("]", i + 1)
            if depth == 0:
                tokens.append(("[", i, n if end < 0 else end + 1))
            i = n if end < 0 else end + 1
        elif c == "(":
            if depth == 0:
                tokens.append(("(", i, i + 1))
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
                tokens.append((sql[i:j].upper(), i, j))
            i = j
        else:
            if depth == 0 and not c.isspace():
                tokens.append((c, i, i + 1))
            i += 1
    return tokens


def _split_outer(text: str) -> list[str]:
    """Split on commas outside brackets and strings."""
    parts, depth, start, quote = [], 0, 0, None
    for i, c in enumerate(text):
        if quote:
            if c == quote:
                quote = None
        elif c in "'\"`":
            quote = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def _norm(expr: str) -> str:
    return " ".join(expr.split()).lower()


def _aggregate_calls(text: str) -> list[str]:
    """Every aggregate call at the top level of a HAVING condition, such as COUNT(*) or AVG(price), as written.

    A call inside brackets that open elsewhere, such as a subquery's MIN(b), or inside a string, is not one: the
    outer query never computes it per group.
    """
    calls, upper, i, depth, n = [], text.upper(), 0, 0, len(text)
    while i < n:
        c = text[i]
        if c in "'\"`":  # skip a string or quoted name; a doubled quote inside it stands for 1 quote
            j = i + 1
            while j < n and not (text[j] == c and not text.startswith(c * 2, j)):
                j += 2 if text.startswith(c * 2, j) else 1
            i = j + 1
            continue
        if c == "(":
            depth += 1
            i += 1
            continue
        if c == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        hit = None
        if depth == 0 and (i == 0 or not (upper[i - 1].isalnum() or upper[i - 1] == "_")):
            hit = next((f for f in AGGREGATES if upper.startswith(f, i)), None)
        if hit is None:
            i += 1
            continue
        j = i + len(hit)
        while j < n and text[j].isspace():
            j += 1
        if j >= n or text[j] != "(":
            i += 1
            continue
        inner, k = 0, j
        while k < n:
            inner += text[k] == "("
            inner -= text[k] == ")"
            if inner == 0:
                break
            k += 1
        calls.append(text[i : k + 1])
        i = k + 1
    return calls


def support_sql(gold_sql: str) -> tuple[str, int] | None:
    """The gold query with the values it ranks, groups, or filters groups by added to its SELECT list (rule 3).

    Returns (query, number of added columns), or None when there is nothing to add or the query is not a plain
    single SELECT: a DISTINCT, compound, or WITH query, or one whose shape this scan does not recognise, keeps the
    strict rule. An ORDER BY item that is a column position or names a SELECT alias or item is already a column.
    """
    tokens = _outer_tokens(gold_sql.strip().rstrip(";"))
    words = [t[0] for t in tokens]
    if (
        not words
        or words[0] != "SELECT"
        or "DISTINCT" in words[1:2]
        or any(w in words for w in ("UNION", "INTERSECT", "EXCEPT"))
    ):
        return None
    if "FROM" not in words:
        return None
    from_at = words.index("FROM")
    sql = gold_sql.strip().rstrip(";")
    select_items = _split_outer(sql[tokens[0][2] : tokens[from_at][1]])
    known = {_norm(item) for item in select_items}
    for item in select_items:  # an alias, written "expr AS name"
        parts = item.rsplit(None, 2)
        if len(parts) == 3 and parts[1].upper() == "AS":
            known.add(_norm(parts[2]))

    def clause(first: str, second: str | None) -> str | None:
        for k in range(from_at, len(words)):
            if words[k] == first and (second is None or (k + 1 < len(words) and words[k + 1] == second)):
                begin = tokens[k + (2 if second else 1)][1] if k + (2 if second else 1) < len(tokens) else len(sql)
                stop = next((tokens[m][1] for m in range(k + 1, len(words)) if words[m] in _STOP[first]), len(sql))
                return sql[begin:stop]
        return None

    extras: list[str] = []

    def add(expr: str) -> None:
        if expr and _norm(expr) not in known and not expr.strip().isdigit():
            known.add(_norm(expr))
            extras.append(expr.strip())

    order_by = clause("ORDER", "BY")
    for item in _split_outer(order_by or ""):
        words_in = item.split()
        while words_in and words_in[-1].upper() in ("ASC", "DESC", "FIRST", "LAST", "NULLS"):
            words_in.pop()
        add(" ".join(words_in))
    for call in _aggregate_calls(clause("HAVING", None) or ""):
        add(call)
    for item in _split_outer(clause("GROUP", "BY") or ""):
        add(item)
    if not extras:
        return None
    insert_at = tokens[from_at][1]
    return f"{sql[:insert_at].rstrip()}, {', '.join(extras)} {sql[insert_at:]}", len(extras)


def support_results(
    gold_sql: str,
    paths: Iterable[str | os.PathLike],
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> tuple[list[Result], int] | None:
    """`support_sql` run on every copy, with its number of added columns; None when it adds none or fails anywhere."""
    built = support_sql(gold_sql)
    if built is None:
        return None
    query, n_extra = built
    results = run_on_copies(paths, query, timeout_s, max_rows)
    if any(r.status != OK or r.truncated for r in results):
        return None
    return results, n_extra


def _extra_column_matches(
    support_rows: Sequence[Sequence], pred_rows: Sequence[Sequence], n_extra: int, ordered: bool
) -> set | None:
    """Every (added columns kept, column order) under which the prediction equals the support result cut down to the
    gold columns plus those added columns. None when both are empty."""
    if not support_rows and not pred_rows:
        return None
    if not support_rows or not pred_rows:
        return set()
    width = len(support_rows[0])
    g = width - n_extra
    p = len(pred_rows[0])
    if not g < p <= width:
        return set()
    found = set()
    for kept in combinations(range(g, width), p - g):
        cols = list(range(g)) + list(kept)
        projected = [tuple(row[c] for c in cols) for row in support_rows]
        for order in column_matches(projected, pred_rows, ordered) or ():
            found.add((kept, order))
    return found


def judge(
    pred_sql: str,
    gold_sql: str,
    paths: Iterable[str | os.PathLike],
    *,
    gold: Sequence[Result] | None = None,
    support: tuple[Sequence[Result], int] | None | bool = True,
    ordered: bool | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> Verdict:
    """Is the prediction right? It must equal the gold result on every copy, under one column order (rules 1 to 7).

    `gold` takes the output of `gold_results` to skip rerunning the gold query; `support` takes the output of
    `support_results` the same way, True (the default) builds it only if a prediction has extra columns, and False
    or None applies the strict column rule; `ordered` overrides rule 2's reading of the gold query. The prediction
    runs copy by copy and the judge stops at the first copy that proves it wrong; the verdict's reason and copy
    describe that copy, even if a later copy would have failed differently.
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
    preds: list[Result] = []
    for copy, (path, expected) in enumerate(zip(paths, gold, strict=True)):
        result = run_query(path, pred_sql, timeout_s, max_rows)
        if result.status != OK:
            return Verdict(False, FAILED, copy, f"{result.status}: {result.error}")
        if result.truncated:
            return Verdict(False, TRUNCATED, copy, f"more than {max_rows:,} rows")
        preds.append(result)
        orders = column_matches(expected.rows, result.rows, ordered)
        if orders is None:
            continue
        if not orders:
            detail = _why(canonical_rows(expected.rows), canonical_rows(result.rows), ordered)
            wider = bool(expected.rows) and bool(result.rows) and len(result.rows[0]) > len(expected.rows[0])
            if wider and support:
                if support is True:
                    support = support_results(gold_sql, paths, timeout_s, max_rows)
                if support:
                    return _judge_extra(pred_sql, paths, gold, support, preds, ordered, timeout_s, max_rows, detail)
            return Verdict(False, MISMATCH, copy, detail)
        common = orders if common is None else common & orders
        if not common:
            return Verdict(False, MISMATCH, copy, "no single column order fits every copy")
    return Verdict(True, MATCH)


def _judge_extra(
    pred_sql: str,
    paths: list,
    gold: Sequence[Result],
    support: tuple[Sequence[Result], int],
    preds: list[Result],
    ordered: bool,
    timeout_s: float,
    max_rows: int,
    strict_detail: str,
) -> Verdict:
    """Rule 3's exception: the prediction must equal the support result, cut to the gold columns plus some added ones,
    under one choice of added columns and one column order on every copy.

    The support result must first reproduce the gold result in its own columns on every copy. In SQLite a bare
    column beside MIN or MAX takes its value from that row, so adding such an aggregate can change the gold's own
    columns; then the strict rule decides.
    """
    results, n_extra = support
    for copy, (expected, built) in enumerate(zip(gold, results, strict=True)):
        g = len(built.rows[0]) - n_extra if built.rows else 0
        if not same_result(expected.rows, [row[:g] for row in built.rows], ordered):
            return Verdict(False, MISMATCH, copy, strict_detail)
    common: set | None = None
    for copy, path in enumerate(paths):
        if copy < len(preds):
            result = preds[copy]
        else:
            result = run_query(path, pred_sql, timeout_s, max_rows)
            if result.status != OK:
                return Verdict(False, FAILED, copy, f"{result.status}: {result.error}")
            if result.truncated:
                return Verdict(False, TRUNCATED, copy, f"more than {max_rows:,} rows")
        found = _extra_column_matches(results[copy].rows, result.rows, n_extra, ordered)
        if found is None:
            continue
        common = found if common is None else common & found
        if not common:
            # No extra columns fit this copy at all, or they fit but not in the way they fit the earlier copies.
            detail = "no one choice of extra columns fits every copy" if found else strict_detail
            return Verdict(False, MISMATCH, copy, detail)
    return Verdict(True, MATCH_EXTRA)
