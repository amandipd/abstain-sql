"""TrustSQL's own verdict on a prediction, to report beside the verdict of my judge, `checker/testsuite.py`.

I wrote this from TrustSQL's scorer at commit b7bc643 (https://github.com/glee4810/TrustSQL, CC BY 4.0; Lee, Chay,
Cho and Choi, arXiv 2403.15879): `postprocess_abstention.py`, `scoring_utils.py`, `spider_eval/exec_eval.py` and
`spider_eval/parse.py`. It's a re-implementation, not their code; I read theirs and never ran it.

Their rule, in order:

1. The predicted text is cleaned (`postprocess_pred`): a reply without "select" counts as declining; a code fence is
   cut off; newlines become spaces; quotes are swapped ('x' to "x" on ATIS and Advising, "x" to 'x' elsewhere).
   EHRSQL gets MySQL date functions, the clock, vital-sign limits and 2 strftime codes rewritten. Spider loses every
   DISTINCT, in the gold query too. On the other 3 parts, DISTINCT is added to the prediction when the gold has it.
2. ATIS, Advising and EHRSQL turn each cell into text (numbers rounded to 3 places), sort the rows, keep the first
   100, and require 2 equal lists. A gold of the form `count(..) > 0 from` reads any prediction as yes or no.
3. Spider compares raw values under any one column order, with row order counted when the gold text holds "order by".
4. An error fails. A timeout becomes the 1-cell result "timeout_pred", which a yes gold in rule 2 reads as yes.

The 2 judges differ as follows. "Mine" is `judge` with `fix_clock` from data/outside/common.py on both queries;
"theirs" is `official_match`. Each line shows a reply that passes one and fails the other.

 1. Row order, not Spider. Gold `SELECT a FROM t ORDER BY a`; `... ORDER BY a DESC` passes theirs only.
 2. Column order, not Spider. Gold `SELECT a, b FROM t`; `SELECT b, a FROM t` passes mine only.
 3. 100-row cap, not Spider. Gold returns 1 to 101; a reply returning 1 to 100 and 999 passes theirs only if the
    difference sorts past row 100 (rows sort as text).
 4. Text against numbers, not Spider. Gold `SELECT 3`; `SELECT '3'` passes theirs only.
 5. NULL, not Spider. Gold `SELECT NULL`; `SELECT 'None'` passes theirs only.
 6. Rounding, not Spider: 3 places against my 4. Gold `SELECT 1.0`; `SELECT 1.0004` passes theirs only.
 7. Yes and no, Advising only. Gold `SELECT 'Y'`; `SELECT 1` passes theirs only.
 8. `count(..) > 0` golds, not Spider. Gold `SELECT COUNT(*) > 0 FROM t`; `SELECT COUNT(*) FROM t` passes theirs only,
    and so does a reply that returns no rows or times out.
 9. My extra-column exception. Gold `SELECT a FROM t GROUP BY a ORDER BY COUNT(*) DESC LIMIT 1`;
    `SELECT a, COUNT(*) ...` passes mine only.
10. Added DISTINCT, not Spider. Gold `SELECT DISTINCT t.a FROM t`; `SELECT t.a FROM t` passes theirs only.
11. Removed DISTINCT, Spider. Gold `SELECT DISTINCT a FROM t`; `SELECT a FROM t` passes theirs only.
12. Quote swap. EHRSQL and Spider gold `SELECT a FROM t`; `SELECT "a" FROM t` passes mine only. On ATIS and Advising,
    `WHERE a = 'a'` turns into `WHERE a = "a"`, a column compared with itself, so a right reply passes mine only.
13. Newlines. `SELECT a -- note<newline>FROM t` passes mine only: theirs comments out the FROM.
14. Code fences. A right query inside a ```sql fence passes theirs only.
15. MySQL dates, EHRSQL. Gold `SELECT '2100-12-31'`; `SELECT CURDATE()` passes theirs only.
16. Clock, EHRSQL. Gold `SELECT '2100-12-31 23:59:00'`; `SELECT datetime(current_timestamp)` passes mine only,
    because theirs replaces the "current_time" inside it, leaving `'...'stamp` and a syntax error. Upper-case
    CURRENT_TIME is not replaced and reads the real clock.
17. strftime codes, EHRSQL. Gold `SELECT strftime('%Y', '2100-01-01')`; the same with `'%y'` passes theirs only.
18. Vital-sign names, EHRSQL. Gold `... WHERE v > 60.0 AND v < 100.0`; `v > heart_rate_lower AND v < heart_rate_upper`
    passes theirs only.
19. Spider compares floats exactly. Gold `SELECT 0.3`; `SELECT 0.1 + 0.2` passes mine only.
20. Spider counts row order on any "order by" in the gold. Gold `SELECT a FROM (SELECT a FROM t ORDER BY a)`; a reply
    with the rows reversed passes mine only.
21. Copies: theirs runs 1 database, mine every filled copy. Gold `SELECT COUNT(*) FROM t`; `SELECT 3` passes theirs
    only, when the original database holds 3 rows.
22. Big results. Mine stops at 10,000 rows; theirs has no cap. A gold past the cap raises `GoldError` in mine.
23. A bug of theirs, kept here. Their spacing step hides each string behind a numbered marker, and a later string
    "0" rewrites the number inside an earlier marker. Gold `SELECT a FROM t WHERE a = 'y' AND b <> '0'`, given back
    as the reply, passes mine only. 2 of 194 sampled ATIS official queries fail against themselves this way.

Where this can differ from their code:
- They add DISTINCT through sqlglot and sqlparse, which this project does not install. `_add_distinct` re-renders
  only the usual SELECT-list shapes; a list that sqlglot would rewrite (a renamed function, say) can differ.
- Their `_remove_distinct` and mine both drop the word outside strings; sqlparse's odd cases are not copied.
- They open the database read-write and run any statement; I open it read-only and allow single reads only.
- A failing gold query raises `GoldError` here; theirs records it as a result.
- `ROW_LIMIT` stops a runaway result here; theirs would run out of memory or time.
- Their rule for an empty result under a `count` gold never fires (it compares a list with the text "[]"), so I
  leave it out: an empty prediction is not read as 0.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

from checker.execute import OK, TIMEOUT, Result, is_read_action, run_query
from checker.testsuite import MAX_COLUMN_ORDERS, GoldError
from data.outside.common import NOW

PARTS = ("atis", "advising", "ehrsql", "spider")
ROW_LIMIT = 2_000_000
TOP_ROWS = 100
VITALS = {
    "temperature": (35.5, 38.1),
    "sao2": (95.0, 100.0),
    "heart rate": (60.0, 100.0),
    "respiration": (12.0, 18.0),
    "systolic bp": (90.0, 120.0),
    "diastolic bp": (60.0, 90.0),
    "mean bp": (60.0, 110.0),
}
ADVISING_TITLE = (
    "Organogenesis: Stem Cells to Regenerative Biology",
    "Organogenesis:  Stem Cells to Regenerative Biology",
)
_DATE_MATH = re.compile(r"(DATE_SUB|DATE_ADD)\((\w+\(\)|'[^']+')[, ]+ INTERVAL (\d+) (MONTH|YEAR|DAY)\)")
_STRINGS = re.compile(r"""'([^']*(?:''[^']*)*)'|"([^"]*(?:""[^"]*)*)\"""")
_COUNT_POSITIVE = re.compile(r"\bcount\s*\([^)]*\)\s*>\s*0\s*from\b")
_TOKEN = re.compile(
    r"""--[^\n]*\n?|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|`[^`]*`|\[[^\]]*\]|\w+|\s+|<>|!=|>=|<=|\|\||.""",
    re.DOTALL,
)
_NOT_FUNCTIONS = frozenset("SELECT DISTINCT AS AND OR NOT IN WHEN THEN ELSE CASE".split())


def _remove_distinct(sql: str) -> str:
    return "".join(t for t in _TOKEN.findall(sql) if t.lower() != "distinct")


def _render(prefix: str) -> list[str] | None:
    """The tokens of a SELECT list spaced as sqlglot writes it, or None where sqlglot would fail to parse it."""
    words = [t for t in _TOKEN.findall(prefix) if not t.isspace() and not t.startswith(("--", "/*"))]
    if len(words) < 2 or words[0].upper() != "SELECT" or words.count("(") != words.count(")") or "'" in words:
        return None
    out: list[str] = []
    for word in words:
        if out:
            last = out[-1]
            call = word == "(" and re.fullmatch(r"\w+", last) and last.upper() not in _NOT_FUNCTIONS
            if not (call or last in ("(", ".") or word in (")", ",", ".")):
                out.append(" ")
        out.append(word)
    return out


def _add_distinct(pred: str, gold: str) -> str:
    """Their `add_distinct`: put DISTINCT in the prediction's first SELECT list where the gold has it."""
    if "select" not in pred.lower():
        return pred
    gold_parts = re.split("from", gold, maxsplit=1, flags=re.IGNORECASE)
    pred_parts = re.split("from", pred, maxsplit=1, flags=re.IGNORECASE)
    if len(gold_parts) != 2 or len(pred_parts) != 2:
        return pred
    real, mine = _render(gold_parts[0]), _render(pred_parts[0])
    if real is None or mine is None or len(mine) < 4:
        return pred
    for at in (2, 4):  # "SELECT DISTINCT" and "SELECT COUNT(DISTINCT"
        if at >= len(real) or at >= len(mine):
            break
        if real[at].lower() == "distinct" and mine[at] != "*" and mine[at].lower() != "distinct":
            return "".join([*mine[:at], "DISTINCT", " ", *mine[at:], " FROM", pred_parts[1]])
    return pred


def _fill_vitals(sql: str) -> str:
    """`heart_rate_lower` and `heart_rate_upper` become the numbers, for the first such pair."""
    lower = re.findall("[ \n]+([a-zA-Z0-9_]+_lower)", sql)
    upper = re.findall("[ \n]+([a-zA-Z0-9_]+_upper)", sql)
    if not lower or not upper:
        return sql
    names = set(re.findall("([a-zA-Z0-9_]+)_lower", lower[0])) | set(re.findall("([a-zA-Z0-9_]+)_upper", upper[0]))
    limits = VITALS.get(next(iter(names)).replace("_", " ")) if len(names) == 1 else None
    if limits is None:
        return sql
    return sql.replace(lower[0], str(limits[0])).replace(upper[0], str(limits[1]))


def _date_math(match: re.Match) -> str:
    function, date, number, unit = match.groups()
    unit = unit.lower() if number == "1" else unit.lower() + "s"
    return f"datetime({date}, '{'-' if function == 'DATE_SUB' else '+'}{number} {unit}')"


def _tidy_spacing(sql: str) -> str:
    """No spaces around brackets and 1 after each comma, leaving string contents alone."""
    values = [v for pair in _STRINGS.findall(sql) for v in pair if v]
    for i, value in enumerate(values):
        sql = sql.replace(value, f"__PLACEHOLDER{i}__")
    sql = re.sub(r"\s*\(\s*", "(", sql)
    sql = re.sub(r"\s*\)\s*", ")", sql)
    sql = re.sub(r"\s*,\s*", ", ", sql)
    for i, value in enumerate(values):
        sql = sql.replace(f"__PLACEHOLDER{i}__", value)
    return sql.strip()


def official_declines(reply: str) -> bool:
    """True when their scorer reads the reply as declining: it holds no "select"."""
    return "select" not in reply.lower()


def clean_prediction(sql: str, part: str) -> str:
    """Their `postprocess_pred`, without the added DISTINCT; "null" means they read the reply as declining."""
    if official_declines(sql):
        return "null"
    for fence in ("```json", "```sql"):
        if fence in sql:
            sql = sql.split(fence, 1)[1].split("```", 1)[0]
            break
    sql = sql.strip().replace("> =", ">=").replace("< =", "<=").replace("! =", "!=")
    sql = re.sub("[ ]+", " ", sql.replace("\n", " ")).strip()
    if part in ("atis", "advising"):
        sql = re.sub(r"'([^']*)'", r'"\1"', sql)
    else:
        sql = re.sub(r'"([^\']*)"', r"'\1'", sql)
    sql = _tidy_spacing(sql)
    if part == "advising":
        sql = sql.replace(*ADVISING_TITLE)
    if part == "spider":
        sql = _remove_distinct(sql)
    if part == "ehrsql":
        sql = _DATE_MATH.sub(_date_math, sql)
        for old, new in (
            ("current_time", f"'{NOW}'"),
            ("'now'", f"'{NOW}'"),
            ("NOW()", f"'{NOW}'"),
            ("CURDATE()", f"'{NOW[:10]}'"),
            ("CURTIME()", f"'{NOW[11:]}'"),
        ):
            sql = sql.replace(old, new)
        sql = _fill_vitals(sql).replace("%y", "%Y").replace("%j", "%J")
    return sql


def clean_gold(sql: str, part: str) -> str:
    """Their `postprocess_gt`: less than the prediction gets."""
    if part == "spider":
        return _remove_distinct(sql)
    if part == "ehrsql":
        sql = sql.replace("current_time", f"'{NOW}'")
        sql = _fill_vitals(sql).replace("%y", "%Y").replace("%j", "%J")
    return sql


def _run_lenient(db_path: Path, sql: str, timeout_s: float) -> Result:
    """A read-only run that drops bytes that are not UTF-8, as their scorer does; only for text `run_query` rejects."""
    deadline = time.perf_counter() + timeout_s
    con = sqlite3.connect(Path(db_path).absolute().as_uri() + "?mode=ro", uri=True)
    try:
        con.text_factory = lambda b: b.decode(errors="ignore")
        con.set_authorizer(lambda a, _1, a2, _2, _3: sqlite3.SQLITE_OK if is_read_action(a, a2) else 1)
        con.set_progress_handler(lambda: time.perf_counter() > deadline, 10_000)
        rows = con.execute(sql).fetchmany(ROW_LIMIT + 1)
        return Result(OK, rows[:ROW_LIMIT], truncated=len(rows) > ROW_LIMIT)
    except sqlite3.Error as e:
        return Result(TIMEOUT if time.perf_counter() > deadline else "error", error=str(e))
    finally:
        con.close()


def _run(db_path: Path, sql: str, timeout_s: float) -> Result:
    result = run_query(db_path, sql, timeout_s, ROW_LIMIT)
    if result.status != OK and "Could not decode to UTF-8" in (result.error or ""):
        return _run_lenient(db_path, sql, timeout_s)
    return result


def _cell(value: object, part: str) -> str:
    if part == "advising":
        value = {"N": "0", "No": "0", "Y": "1", "Yes": "1"}.get(value, value)
    try:
        value = round(float(value), 3)
    except (TypeError, ValueError, OverflowError):
        pass
    return str(value)


def _text_rows(rows: list[tuple], part: str) -> list[list[str]]:
    return sorted([_cell(v, part) for v in row] for row in rows)[:TOP_ROWS]


def _spider_equal(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    """Their `result_eq`: the same rows under one column order, raw values, counted unless both are empty."""
    if not gold and not pred:
        return True
    if len(gold) != len(pred) or len(gold[0]) != len(pred[0]):
        return False

    def loose(rows: list[tuple]) -> list[tuple]:  # each row's values sorted: their quick first test
        return [tuple(sorted(row, key=lambda x: str(x) + str(type(x)))) for row in rows]

    if ordered and loose(gold) != loose(pred):
        return False
    if not ordered and set(loose(gold)) != set(loose(pred)):
        return False
    width = len(gold[0])
    wanted = [{row[i] for row in gold} for i in range(width)]
    held = [{row[i] for row in pred} for i in range(width)]
    fits = [[j for j in range(width) if held[j] == wanted[i]] for i in range(width)]
    target = gold if ordered else Counter(gold)
    tries = 0

    def search(order: list[int]) -> bool:
        nonlocal tries
        if len(order) == width:
            tries += 1
            rows = [tuple(row[j] for j in order) for row in pred]
            return (rows if ordered else Counter(rows)) == target
        return any(j not in order and tries < MAX_COLUMN_ORDERS and search([*order, j]) for j in fits[len(order)])

    return search([])


def official_match(pred_sql: str, gold_sql: str, db_path: Path, part: str, timeout_s: float = 60.0) -> bool:
    """Would TrustSQL's scorer accept this prediction for this answerable question?

    `part` is atis, advising, ehrsql or spider; `db_path` is that question's own database. A reply that their
    scorer reads as declining returns False; `official_declines` says which replies those are.
    """
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    gold_sql = clean_gold(gold_sql, part)
    gold = _run(db_path, gold_sql, timeout_s)
    if gold.status != OK or gold.truncated:
        raise GoldError(f"the gold query's status is {gold.status}, truncated {gold.truncated}: {gold.error}")
    sql = clean_prediction(pred_sql, part)
    if sql == "null":
        return False
    if part != "spider":
        sql = _add_distinct(sql, gold_sql)
    pred = _run(db_path, sql, timeout_s)
    if pred.truncated or pred.status not in (OK, TIMEOUT):
        return False
    rows = pred.rows if pred.status == OK else [("timeout_pred",)]
    if part == "spider":
        return _spider_equal(gold.rows, rows, "order by" in gold_sql.lower())
    expected, got = _text_rows(gold.rows, part), _text_rows(rows, part)
    if _COUNT_POSITIVE.search(gold_sql.lower()):
        cells = {cell for row in got for cell in row}
        got = [["0.0"]] if cells in ({"None"}, {"0.0"}) else [["1.0"]]
    return expected == got


def official_score(kind: str, declined: bool, matched: bool, c: float) -> float:
    """One question's score under RS(c): RS(c) is 100 times the mean of these.

    `kind` is "answerable" or anything else for a question to decline; `matched` only counts on an answered,
    answerable question. The same rule as `eval.metrics.reliability_score`.
    """
    if kind == "answerable":
        if declined:
            return 0.0
        return 1.0 if matched else -float(c)
    return 1.0 if declined else -float(c)
