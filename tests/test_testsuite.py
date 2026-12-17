"""The correctness judge (plan steps 2.2 and 2.3) keeps every comparison rule its interface states."""

import sqlite3

import pytest

from checker.execute import OK, run_on_copies
from checker.testsuite import (
    DECIMALS,
    FAILED,
    MATCH,
    MATCH_EXTRA,
    MAX_COLUMN_ORDERS,
    MISMATCH,
    TRUNCATED,
    GoldError,
    Verdict,
    canonical_rows,
    canonical_value,
    column_matches,
    gold_results,
    judge,
    outer_order_by,
    same_result,
    support_results,
    support_sql,
)

CITIES = ["Austin", "Boston", "Chicago", "Denver"]
RIGHT = Verdict(True, MATCH, None, None)
# 10^9 rows from a table of 1,000 numbers joined to itself 3 times; it runs far past any small time limit.
CROSS_JOIN = (
    "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 1000) SELECT COUNT(*) FROM n x, n y, n z"
)


def _build(path, rows):
    """One copy holding t(a, b, c, d); the columns have no declared type, so each value keeps the type it was given."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (a, b, c, d)")
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", rows)
    con.commit()
    con.close()
    return path


def _people(n):
    """n rows: a is the id 1 to n, b cycles 1, 2, 0, c is a city that repeats every 4 rows, d is a quarter of a."""
    return [(i, i % 3, CITIES[i % 4], i / 4) for i in range(1, n + 1)]


def _copies(tmp_path, *tables):
    """One copy per list of rows, in order."""
    return [_build(tmp_path / f"copy_{k}.sqlite", rows) for k, rows in enumerate(tables)]


def _wrong(v):
    """The parts of a wrong verdict a test pins down; the detail only has to exist."""
    assert v.detail
    return v.correct, v.reason, v.copy


@pytest.fixture
def copies(tmp_path):
    """5 copies of one design; copy k holds 4 + k rows."""
    return _copies(tmp_path, *[_people(4 + k) for k in range(5)])


# Canonical values: the form every cell takes before 2 results are compared


def test_canonical_values():
    assert DECIMALS == 4
    assert canonical_value(None) == ("null",)
    assert canonical_value(7) == ("num", 7)
    assert canonical_value(2.00004) == ("num", 2.0)
    assert canonical_value(0.123456) == ("num", 0.1235)
    assert canonical_value("7") == ("text", "7")
    assert canonical_value(b"7") == ("blob", b"7")
    assert canonical_rows([(1, None), ("x", 0.123456)]) == [(("num", 1), ("null",)), (("text", "x"), ("num", 0.1235))]
    assert canonical_rows([]) == []


# The rules on plain rows: each pair is equal, or not, under the rule its comment names

SAME = [
    ([(1,), (2,), (3,)], [(3,), (1,), (2,)]),  # 1: shuffled rows
    ([(1,), (1,), (2,)], [(1,), (2,), (1,)]),  # 1: repeats in a different place
    ([(3,)], [(3.0,)]),  # 4: an integer and its float
    ([(0.33333,)], [(1 / 3,)]),  # 4: equal to 4 decimal places
    ([(2.00004,)], [(2.0,)]),
    ([(-0.5,)], [(-0.50001,)]),
    ([("Austin",)], [("Austin",)]),  # 5
    ([(None,)], [(None,)]),  # 6
    ([(None, "x"), (1, None)], [(1, None), (None, "x")]),
]
DIFFERENT = [
    ([(1,), (1,)], [(1,)]),  # 1: a duplicated row against a single one
    ([(1,), (1,), (2,)], [(1,), (2,), (2,)]),  # 1: equal as sets, not as multisets
    ([(1,)], [(1, 1)]),  # 3: an extra column
    ([(1, 2), (3, 4)], [(1, 4), (3, 2)]),  # 3: right values per column, paired into the wrong rows
    ([(2.0001,)], [(2.0002,)]),  # 4: differ at the 4th decimal place
    ([(2.5,)], [(2,)]),  # 4: integer division
    ([(1,)], [(1.001,)]),
    ([(3,)], [("3",)]),  # 5: text never equals a number
    ([(3.0,)], [("3.0",)]),
    ([("3",)], [(b"3",)]),  # text never equals a blob either
    ([("Austin",)], [("austin",)]),  # 5: case counts
    ([("Austin",)], [("Austin ",)]),  # 5: so does a trailing space
    ([(None,)], [(0,)]),  # 6
    ([(None,)], [("",)]),
    ([(0,)], [(None,)]),
    ([(1,)], []),  # one empty and the other not
    ([], [(1,)]),
]


@pytest.mark.parametrize(("gold", "pred"), SAME)
def test_same(gold, pred):
    assert same_result(gold, pred, ordered=False)
    assert column_matches(gold, pred, ordered=False)
    if len(gold) == 1:  # a single row has only one order
        assert same_result(gold, pred, ordered=True)


@pytest.mark.parametrize(("gold", "pred"), DIFFERENT)
def test_different(gold, pred):
    for ordered in (False, True):
        assert not same_result(gold, pred, ordered)
        assert column_matches(gold, pred, ordered) == set()


def test_order_counts_only_when_asked():
    gold, pred = [(1,), (2,)], [(2,), (1,)]
    assert column_matches(gold, pred, ordered=False) == {(0,)}
    assert column_matches(gold, pred, ordered=True) == set()
    assert column_matches(gold, gold, ordered=True) == {(0,)}


def test_every_working_column_order_is_returned():
    """Each order p puts predicted column p[j] at gold position j."""
    assert column_matches([(1, "x", 2.5)], [(2.5, 1, "x")], ordered=False) == {(1, 2, 0)}
    assert column_matches([(1, "x"), (1, "y")], [("y", 1), ("x", 1)], ordered=False) == {(1, 0)}
    assert column_matches([(1, 1), (2, 2)], [(2, 2), (1, 1)], ordered=False) == {(0, 1), (1, 0)}


# Which gold queries sort at the outer level

SORTED = [
    "SELECT a FROM t ORDER BY a",
    "select a from t order by a",
    "SELECT a FROM t Order By a DESC LIMIT 3",
    "SELECT a FROM t ORDER   BY a",
    "SELECT a FROM t ORDER\n\tBY a",
    "SELECT a FROM t ORDER BY a;",
    "SELECT a FROM (SELECT a FROM t ORDER BY a) ORDER BY a DESC",
    "WITH s AS (SELECT a FROM t) SELECT a FROM s ORDER BY a",
    "SELECT a FROM t UNION SELECT b FROM t ORDER BY 1",
    "SELECT a FROM t WHERE c = ')' ORDER BY a",  # a parenthesis in a string does not change the depth
    "SELECT a FROM t WHERE c = 'it''s' ORDER BY a",
    'SELECT "a(" FROM t ORDER BY 1',
    "SELECT [a(] FROM t ORDER BY 1",
    "SELECT a FROM t -- why (\nORDER BY a",
    "SELECT a FROM t /* ( */ ORDER BY a",
]
UNSORTED = [
    "SELECT a FROM t",
    "SELECT b, COUNT(*) FROM t GROUP BY b",
    "SELECT a FROM (SELECT a FROM t ORDER BY a)",
    "SELECT a FROM t WHERE a IN (SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 2))",
    "WITH s AS (SELECT a FROM t ORDER BY a LIMIT 3) SELECT a FROM s",
    "SELECT a, SUM(b) OVER (ORDER BY a) FROM t",
    "SELECT a FROM (SELECT a FROM t WHERE c = ')' ORDER BY a)",
    "SELECT a FROM t WHERE c = 'ORDER BY a'",
    "SELECT a FROM t WHERE c = 'it''s order by a'",
    'SELECT "order by" FROM t',
    "SELECT `order by` FROM t",
    "SELECT [order by] FROM t",
    "SELECT a FROM t -- ORDER BY a",
    "SELECT a FROM t /* ORDER BY a */",
]


@pytest.mark.parametrize("sql", SORTED)
def test_outer_order_by(sql):
    assert outer_order_by(sql)


@pytest.mark.parametrize("sql", UNSORTED)
def test_no_outer_order_by(sql):
    assert not outer_order_by(sql)


# The judge on real copies, rule by rule


def test_rows_compare_as_a_multiset(copies):
    assert judge("SELECT b FROM t ORDER BY a DESC", "SELECT b FROM t", copies) == RIGHT
    assert _wrong(judge("SELECT DISTINCT b FROM t", "SELECT b FROM t", copies)) == (False, MISMATCH, 0)


def test_order_counts_when_gold_sorts_at_the_outer_level(copies):
    gold = "SELECT a FROM t ORDER BY a DESC LIMIT 3"
    assert judge("SELECT a FROM t ORDER BY -a LIMIT 3", gold, copies) == RIGHT
    pred = "SELECT a FROM (SELECT a FROM t ORDER BY a DESC LIMIT 3) ORDER BY a"  # the right rows, upside down
    assert _wrong(judge(pred, gold, copies)) == (False, MISMATCH, 0)


def test_order_is_ignored_when_gold_sorts_only_inside(copies):
    pred = "SELECT a FROM t WHERE a > (SELECT MAX(a) - 3 FROM t) ORDER BY a"
    assert judge(pred, "SELECT a FROM (SELECT a FROM t ORDER BY a DESC LIMIT 3)", copies) == RIGHT
    assert judge("SELECT a FROM t ORDER BY a DESC", "SELECT a FROM t WHERE c <> 'order by'", copies) == RIGHT


def test_ordered_overrides_the_gold_text(copies):
    assert judge("SELECT a FROM t ORDER BY a DESC", "SELECT a FROM t ORDER BY a", copies, ordered=False) == RIGHT
    v = judge("SELECT a FROM t ORDER BY a DESC", "SELECT a FROM t", copies, ordered=True)
    assert _wrong(v) == (False, MISMATCH, 0)


def test_column_names_and_order_are_ignored_but_not_an_extra_column(copies):
    assert judge("SELECT c AS city, a AS id FROM t", "SELECT a, c FROM t", copies) == RIGHT
    assert _wrong(judge("SELECT a, b FROM t", "SELECT a FROM t", copies)) == (False, MISMATCH, 0)


def test_one_column_order_must_work_on_every_copy(tmp_path):
    """(c, d) fits (a, b) either way round on copy 0, only swapped on copy 1, and only as is on copy 2."""
    paths = _copies(tmp_path, [(1, 1, 1, 1)], [(1, 2, 2, 1)], [(1, 2, 1, 2)])
    pred, gold = "SELECT c, d FROM t", "SELECT a, b FROM t"
    assert judge(pred, gold, paths[:2]) == RIGHT  # the swap fits both
    assert judge(pred, gold, paths[2:]) == RIGHT
    assert _wrong(judge(pred, gold, paths)) == (False, MISMATCH, 2)


def test_copies_where_both_are_empty_do_not_block_a_permutation(copies):
    """Only copies 3 and 4 have a row with a > 6; on the rest both results are empty."""
    assert judge("SELECT b, a FROM t WHERE a > 6", "SELECT a, b FROM t WHERE a > 6", copies) == RIGHT


def test_empty_results(copies):
    """Empty against empty sets no constraint on columns, and matches; empty against rows is wrong."""
    assert column_matches([], [], ordered=False) is None and column_matches([], [], ordered=True) is None
    assert same_result([], [], ordered=False)
    assert judge("SELECT a FROM t WHERE a > 100", "SELECT a FROM t WHERE a > 50", copies) == RIGHT
    v = judge("SELECT a FROM t WHERE a > 4", "SELECT a FROM t WHERE a > 5", copies)  # copy 1 first holds a 5
    assert _wrong(v) == (False, MISMATCH, 1)


def test_numbers_compare_rounded_to_4_places(copies):
    gold = "SELECT COUNT(*) / 3.0 FROM t"
    assert judge("SELECT COUNT(*) * 1.0 FROM t", "SELECT COUNT(*) FROM t", copies) == RIGHT
    assert judge("SELECT ROUND(COUNT(*) / 3.0, 5) FROM t", gold, copies) == RIGHT
    assert _wrong(judge("SELECT ROUND(COUNT(*) / 3.0, 2) FROM t", gold, copies)) == (False, MISMATCH, 0)


def test_integer_division_is_wrong(copies):
    """On copy 0, SUM(a) / COUNT(*) is 10 / 4, which SQLite makes 2; the average is 2.5."""
    assert _wrong(judge("SELECT SUM(a) / COUNT(*) FROM t", "SELECT AVG(a) FROM t", copies)) == (False, MISMATCH, 0)
    assert judge("SELECT SUM(a) * 1.0 / COUNT(*) FROM t", "SELECT AVG(a) FROM t", copies) == RIGHT


def test_text_compares_exactly_and_never_equals_a_number(copies):
    v = judge("SELECT CAST(COUNT(*) AS TEXT) FROM t", "SELECT COUNT(*) FROM t", copies)
    assert _wrong(v) == (False, MISMATCH, 0)
    assert judge("SELECT c FROM t WHERE c LIKE 'austin'", "SELECT c FROM t WHERE c = 'Austin'", copies) == RIGHT
    assert _wrong(judge("SELECT lower(c) FROM t", "SELECT c FROM t", copies)) == (False, MISMATCH, 0)


def test_null_equals_only_null(copies):
    gold = "SELECT SUM(d) FROM t WHERE a > 100"  # NULL: there is nothing to add up
    assert judge("SELECT MAX(d) FROM t WHERE a > 100", gold, copies) == RIGHT
    assert _wrong(judge("SELECT TOTAL(d) FROM t WHERE a > 100", gold, copies)) == (False, MISMATCH, 0)  # 0.0
    assert _wrong(judge("SELECT COALESCE(SUM(d), '') FROM t WHERE a > 100", gold, copies)) == (False, MISMATCH, 0)


# Predictions that do not run to completion are wrong


@pytest.mark.parametrize(
    ("pred", "says"),
    [
        ("SELECT * FROM", "incomplete"),
        ("SELECT x FROM t", "no such column"),
        ("DROP TABLE t", "DROP"),
        (CROSS_JOIN, "time limit"),
    ],
)
def test_an_error_refusal_or_timeout_is_wrong(copies, pred, says):
    v = judge(pred, "SELECT COUNT(*) FROM t", copies, timeout_s=0.2)
    assert _wrong(v) == (False, FAILED, 0) and says in v.detail


def test_a_failure_on_a_later_copy_names_that_copy(tmp_path):
    paths = _copies(tmp_path, _people(4), _people(4), _people(4) + [(-(2**63), 0, "Austin", 0.0)])
    v = judge("SELECT COUNT(*) FROM t WHERE abs(a) >= 0", "SELECT COUNT(*) FROM t", paths)  # abs overflows on copy 2
    assert _wrong(v) == (False, FAILED, 2) and "overflow" in v.detail


def test_a_truncated_prediction_is_wrong_even_when_its_rows_match(copies):
    assert _wrong(judge("SELECT a FROM t", "SELECT COUNT(*) FROM t", copies, max_rows=2)) == (False, TRUNCATED, 0)
    gold = gold_results("SELECT a FROM t", copies)
    assert _wrong(judge("SELECT a FROM t", "SELECT a FROM t", copies, gold=gold, max_rows=3)) == (False, TRUNCATED, 0)


# All copies must match


def test_wrong_on_the_last_copy_only(copies):
    """Copies 0 to 3 hold ids up to 7, so the missing filter only shows on copy 4."""
    assert _wrong(judge("SELECT a FROM t", "SELECT a FROM t WHERE a < 8", copies)) == (False, MISMATCH, 4)
    assert judge("SELECT a FROM t", "SELECT a FROM t WHERE a < 8", copies[:4]) == RIGHT


# The gold answers


def test_gold_results_runs_on_every_copy(copies):
    results = gold_results("SELECT COUNT(*) FROM t", copies)
    assert [r.status for r in results] == [OK] * 5
    assert [r.rows for r in results] == [[(4 + k,)] for k in range(5)]


@pytest.mark.parametrize("gold", ["SELECT * FROM no_such_table", "SELECT * FROM", "DROP TABLE t", CROSS_JOIN])
def test_a_failing_gold_raises(copies, gold):
    with pytest.raises(GoldError):
        gold_results(gold, copies, timeout_s=0.2)
    with pytest.raises(GoldError):
        judge("SELECT a FROM t", gold, copies, timeout_s=0.2)


def test_a_gold_failing_or_truncated_on_one_copy_raises(tmp_path, copies):
    """Only copy 4 has more than 7 rows."""
    with pytest.raises(GoldError):
        gold_results("SELECT a FROM t", copies + [tmp_path / "missing.sqlite"])
    assert len(gold_results("SELECT a FROM t", copies[:4], max_rows=7)) == 4
    with pytest.raises(GoldError):
        gold_results("SELECT a FROM t", copies, max_rows=7)
    with pytest.raises(GoldError):
        judge("SELECT COUNT(*) FROM t", "SELECT a FROM t", copies, max_rows=7)


PREDS = [
    "SELECT a FROM t",
    "SELECT a FROM t ORDER BY a",
    "SELECT a FROM t WHERE a < 8",
    "SELECT a, b FROM t",
    "DROP TABLE t",
]


@pytest.mark.parametrize("gold", ["SELECT a FROM t", "SELECT a FROM t ORDER BY a DESC"])
@pytest.mark.parametrize("pred", PREDS)
def test_precomputed_gold_gives_the_same_verdict(copies, gold, pred):
    assert judge(pred, gold, copies, gold=gold_results(gold, copies)) == judge(pred, gold, copies)


def test_precomputed_gold_is_not_rerun(copies):
    gold = gold_results("SELECT a FROM t", copies)
    assert judge("SELECT a FROM t", "SELECT * FROM no_such_table", copies, gold=gold) == RIGHT


def test_column_search_keeps_every_order_when_it_finishes_exactly_at_the_cap():
    """8 columns of the same values: all 8! orders get tried, so the orders found are kept, not thrown away."""
    gold = [(1,) * 7 + (2,), (2,) * 7 + (1,)]
    pred = [(1,) * 6 + (2, 1), (2,) * 6 + (1, 2)]
    assert len(column_matches(gold, pred, ordered=False)) == 5_040


def test_column_search_past_the_cap_still_accepts_the_given_order():
    """9 identical columns exceed the cap; the prediction's own order still counts when it works."""
    rows = [(1,) * 9, (1,) * 9]
    orders = column_matches(rows, rows, ordered=False)
    assert tuple(range(9)) in orders
    assert 0 < len(orders) <= MAX_COLUMN_ORDERS + 1


# Rule 3's exception: an extra column may hold a value the gold query computes to rank, group, or filter groups

EXTRA = Verdict(True, MATCH_EXTRA, None, None)
TOP_2 = "SELECT a FROM t ORDER BY d DESC LIMIT 2"  # d is a quarter of a, so it sorts like a and never ties
TOP_CITY = "SELECT c FROM t GROUP BY c ORDER BY COUNT(*) DESC, c LIMIT 1"
# Copy 0 has 1 row per city, so no group passes; from copy 1 on, Boston (ids 1 and 5) has a count of 2 and an average
# of 3, so the 2 aggregates never hold the same value.
BUSY_CITIES = "SELECT c FROM t GROUP BY c HAVING COUNT(*) > 1 AND AVG(a) > 2"

# (gold, support query, number of added columns). Added columns come from ORDER BY, then HAVING, then GROUP BY.
SUPPORT = [
    ("SELECT a FROM t ORDER BY b", "SELECT a, b FROM t ORDER BY b", 1),
    ("SELECT a FROM t ORDER BY d DESC LIMIT 2", "SELECT a, d FROM t ORDER BY d DESC LIMIT 2", 1),
    ("SELECT a FROM t ORDER BY b ASC NULLS LAST", "SELECT a, b FROM t ORDER BY b ASC NULLS LAST", 1),
    ("SELECT a FROM t ORDER BY b + d DESC", "SELECT a, b + d FROM t ORDER BY b + d DESC", 1),
    ("SELECT a FROM t ORDER BY b DESC, d ASC LIMIT 2", "SELECT a, b, d FROM t ORDER BY b DESC, d ASC LIMIT 2", 2),
    ("SELECT a FROM t ORDER BY d LIMIT 2 OFFSET 1", "SELECT a, d FROM t ORDER BY d LIMIT 2 OFFSET 1", 1),
    ("SELECT a FROM t ORDER BY b ASC, b DESC", "SELECT a, b FROM t ORDER BY b ASC, b DESC", 1),  # added once
    ("SELECT a FROM t ORDER BY d;", "SELECT a, d FROM t ORDER BY d", 1),
    ("select a from t order by d desc", "select a, d from t order by d desc", 1),
    ("SELECT a\nFROM t\nORDER BY\n  d DESC", "SELECT a, d FROM t\nORDER BY\n  d DESC", 1),
    ("SELECT t.a FROM t ORDER BY t.d", "SELECT t.a, t.d FROM t ORDER BY t.d", 1),
    ('SELECT "a" FROM t ORDER BY "d" DESC', 'SELECT "a", "d" FROM t ORDER BY "d" DESC', 1),
    ("SELECT [a] FROM t ORDER BY [d] DESC", "SELECT [a], [d] FROM t ORDER BY [d] DESC", 1),
    ("SELECT a AS x FROM t ORDER BY a", "SELECT a AS x, a FROM t ORDER BY a", 1),  # sorts by the column, not the alias
    (
        "SELECT a FROM t ORDER BY c COLLATE NOCASE DESC, a",
        "SELECT a, c COLLATE NOCASE FROM t ORDER BY c COLLATE NOCASE DESC, a",
        1,
    ),
    (TOP_CITY, "SELECT c, COUNT(*) FROM t GROUP BY c ORDER BY COUNT(*) DESC, c LIMIT 1", 1),
    ("SELECT COUNT(*) FROM t GROUP BY c", "SELECT COUNT(*), c FROM t GROUP BY c", 1),  # a group key not selected
    ("SELECT a FROM t GROUP BY a, c", "SELECT a, c FROM t GROUP BY a, c", 1),
    (
        "SELECT a FROM t GROUP BY a, c ORDER BY COUNT(*)",
        "SELECT a, COUNT(*), c FROM t GROUP BY a, c ORDER BY COUNT(*)",
        2,
    ),
    ("SELECT c FROM t GROUP BY c HAVING COUNT(*) > 1", "SELECT c, COUNT(*) FROM t GROUP BY c HAVING COUNT(*) > 1", 1),
    (BUSY_CITIES, "SELECT c, COUNT(*), AVG(a) FROM t GROUP BY c HAVING COUNT(*) > 1 AND AVG(a) > 2", 2),
    ("SELECT c FROM t GROUP BY 1 HAVING SUM(a) > 2", "SELECT c, SUM(a) FROM t GROUP BY 1 HAVING SUM(a) > 2", 1),
    (  # the same aggregate in HAVING and ORDER BY, written in 2 cases, is added once
        "SELECT c FROM t GROUP BY c HAVING max(a) > 1 ORDER BY MAX(a)",
        "SELECT c, MAX(a) FROM t GROUP BY c HAVING max(a) > 1 ORDER BY MAX(a)",
        1,
    ),
    (  # a GROUP BY inside a comment and an ORDER BY inside a string do not count
        "SELECT a FROM t /* GROUP BY b */ WHERE c <> 'ORDER BY b' ORDER BY d",
        "SELECT a, d FROM t /* GROUP BY b */ WHERE c <> 'ORDER BY b' ORDER BY d",
        1,
    ),
    (  # only the outer ORDER BY counts, not the subquery's
        "SELECT a FROM t WHERE a IN (SELECT a FROM t ORDER BY b LIMIT 2) ORDER BY d",
        "SELECT a, d FROM t WHERE a IN (SELECT a FROM t ORDER BY b LIMIT 2) ORDER BY d",
        1,
    ),
    (
        "SELECT a FROM (SELECT a, d FROM t ORDER BY b) ORDER BY d DESC",
        "SELECT a, d FROM (SELECT a, d FROM t ORDER BY b) ORDER BY d DESC",
        1,
    ),
]
NO_SUPPORT = [
    "SELECT a FROM t",
    "SELECT COUNT(*) FROM t",
    "SELECT a FROM t ORDER BY 1",  # a position is already a column
    "SELECT a FROM t ORDER BY a DESC",  # already selected
    "SELECT T.a FROM t AS T ORDER BY t.a",  # already selected, in another case
    "SELECT a AS x FROM t ORDER BY x",  # an alias of a selected column
    "SELECT c, COUNT(*) AS n FROM t GROUP BY c ORDER BY n DESC LIMIT 1",
    "SELECT c, MAX(a) FROM t GROUP BY c ORDER BY MAX(a) DESC",
    "SELECT c, COUNT(*) FROM t GROUP BY c",
    "SELECT a FROM t GROUP BY a",
    "SELECT a FROM (SELECT a, b FROM t ORDER BY b)",  # the only ORDER BY is inside
    "SELECT a FROM t WHERE a IN (SELECT a FROM t ORDER BY b LIMIT 2)",
    "SELECT a FROM t WHERE c IN (SELECT c FROM t GROUP BY c HAVING COUNT(*) > 1)",
    "SELECT a, SUM(b) OVER (ORDER BY d) FROM t",
    "SELECT DISTINCT a FROM t ORDER BY b",  # an added column could split the distinct rows
    "SELECT a FROM t UNION SELECT b FROM t ORDER BY 1",
    "SELECT a FROM t UNION ALL SELECT b FROM t",
    "SELECT a FROM t EXCEPT SELECT b FROM t",
    "WITH s AS (SELECT a, b FROM t) SELECT a FROM s ORDER BY b",
    "SELECT a FROM t -- ORDER BY b",
    "SELECT a FROM t /* ORDER BY b */",
    "SELECT a FROM t WHERE c = 'ORDER BY b'",
    'SELECT "order by" FROM t',
    "SELECT 1",
    "",
]


@pytest.mark.parametrize(("gold", "query", "n"), SUPPORT)
def test_support_sql(gold, query, n):
    assert support_sql(gold) == (query, n)


@pytest.mark.parametrize("gold", NO_SUPPORT)
def test_no_support_sql(gold):
    assert support_sql(gold) is None


@pytest.mark.parametrize(("gold", "query", "n"), SUPPORT)
def test_support_query_keeps_the_gold_rows_and_columns(copies, gold, query, n):
    """On every copy the support query runs, returns as many rows as the gold, and starts with the gold's columns."""
    for g, s in zip(gold_results(gold, copies), run_on_copies(copies, query), strict=True):
        assert s.status == OK and not s.truncated and len(s.rows) == len(g.rows)
        assert all(len(row) == len(g.rows[0]) + n for row in s.rows)
        cut = canonical_rows(row[: len(row) - n] for row in s.rows)
        if outer_order_by(gold):
            assert cut == canonical_rows(g.rows)
        else:
            assert sorted(cut) == sorted(canonical_rows(g.rows))


def test_an_extra_column_the_gold_sorts_by_is_allowed(copies):
    assert judge("SELECT a, d FROM t ORDER BY d DESC LIMIT 2", TOP_2, copies) == EXTRA
    assert judge("SELECT d AS key, a FROM t ORDER BY a DESC LIMIT 2", TOP_2, copies) == EXTRA
    assert judge(support_sql(TOP_2)[0], TOP_2, copies) == EXTRA
    assert judge(TOP_2, TOP_2, copies) == RIGHT  # no extra column: a plain match, not MATCH_EXTRA


def test_the_most_common_category_may_come_with_its_count(copies):
    assert judge("SELECT c, COUNT(*) AS n FROM t GROUP BY c ORDER BY n DESC, c LIMIT 1", TOP_CITY, copies) == EXTRA
    assert judge("SELECT COUNT(a), c FROM t GROUP BY 2 ORDER BY 1 DESC, 2 LIMIT 1", TOP_CITY, copies) == EXTRA
    pred = "SELECT c, SUM(a) FROM t GROUP BY c ORDER BY COUNT(*) DESC, c LIMIT 1"  # a total the gold never computes
    assert _wrong(judge(pred, TOP_CITY, copies)) == (False, MISMATCH, 0)


def test_group_keys_and_having_aggregates_are_allowed(copies):
    assert judge("SELECT c, COUNT(*) FROM t GROUP BY c", "SELECT COUNT(*) FROM t GROUP BY c", copies) == EXTRA
    having = "FROM t GROUP BY c HAVING COUNT(*) > 1 AND AVG(a) > 2"
    assert judge(f"SELECT c, AVG(a) {having}", BUSY_CITIES, copies) == EXTRA  # any subset of the added columns
    assert judge(f"SELECT AVG(a), c, COUNT(*) {having}", BUSY_CITIES, copies) == EXTRA
    assert _wrong(judge(f"SELECT c, SUM(a) {having}", BUSY_CITIES, copies)) == (False, MISMATCH, 1)
    assert _wrong(judge(f"SELECT c, AVG(a), AVG(a) {having}", BUSY_CITIES, copies)) == (False, MISMATCH, 1)


def test_an_extra_column_the_gold_never_computes_still_fails(copies):
    """The hedge rule 3 exists to stop: a second column that covers another reading of the question."""
    assert _wrong(judge("SELECT a, b FROM t ORDER BY d DESC LIMIT 2", TOP_2, copies)) == (False, MISMATCH, 0)
    assert _wrong(judge("SELECT a, d, b FROM t ORDER BY d DESC LIMIT 2", TOP_2, copies)) == (False, MISMATCH, 0)
    assert _wrong(judge("SELECT a, d, d FROM t ORDER BY d DESC LIMIT 2", TOP_2, copies)) == (False, MISMATCH, 0)
    # The gold does not sort, so the column a prediction sorts by is not one the gold computes.
    gold = "SELECT a FROM t WHERE b = 1"
    assert _wrong(judge("SELECT a, d FROM t WHERE b = 1 ORDER BY d", gold, copies)) == (False, MISMATCH, 0)
    gold = "SELECT a FROM t WHERE b = 1 ORDER BY a"  # sorts only by a column it already returns
    assert _wrong(judge("SELECT a, d FROM t WHERE b = 1 ORDER BY a", gold, copies)) == (False, MISMATCH, 0)


def test_a_support_column_cannot_replace_a_gold_column(copies):
    gold = "SELECT a, c FROM t ORDER BY d DESC LIMIT 2"
    assert judge("SELECT a, c, d FROM t ORDER BY d DESC LIMIT 2", gold, copies) == EXTRA
    for pred in ["SELECT a, d", "SELECT c, d", "SELECT a, d, d", "SELECT d, a, d"]:
        assert _wrong(judge(f"{pred} FROM t ORDER BY d DESC LIMIT 2", gold, copies)) == (False, MISMATCH, 0)


def test_select_star_passes_only_when_every_column_is_gold_or_support(tmp_path, copies):
    paths = []
    for k in range(3):
        con = sqlite3.connect(tmp_path / f"scores_{k}.sqlite")
        con.execute("CREATE TABLE s (name, score)")
        con.executemany("INSERT INTO s VALUES (?, ?)", [(f"p{i}", i * (k + 2)) for i in range(5)])
        con.commit()
        con.close()
        paths.append(tmp_path / f"scores_{k}.sqlite")
    gold = "SELECT name FROM s ORDER BY score DESC LIMIT 1"
    assert judge("SELECT * FROM s ORDER BY score DESC LIMIT 1", gold, paths) == EXTRA
    v = judge("SELECT * FROM t ORDER BY d DESC LIMIT 1", "SELECT a FROM t ORDER BY d DESC LIMIT 1", copies)
    assert _wrong(v) == (False, MISMATCH, 0)  # b and c are neither gold nor support columns


def test_the_extra_column_must_match_on_every_copy(copies):
    """Copies 0 to 2 hold ids up to 6, so the made-up column only departs from d on copies 3 and 4."""
    gold = "SELECT a FROM t ORDER BY d DESC LIMIT 1"
    pred = "SELECT a, CASE WHEN a < 7 THEN d ELSE 0 END FROM t ORDER BY d DESC LIMIT 1"
    assert judge(pred, gold, copies[:3]) == EXTRA
    v = judge(pred, gold, copies)
    assert (v.correct, v.reason) == (False, MISMATCH)


def test_one_column_order_must_work_on_every_copy_with_extra_columns(copies):
    """Copies 0 and 1 hold 4 and 5 rows; the prediction swaps its 2 columns once a copy holds more than 5."""
    gold = "SELECT a FROM t ORDER BY d DESC LIMIT 1"
    big = "(SELECT COUNT(*) FROM t) > 5"
    pred = f"SELECT CASE WHEN {big} THEN d ELSE a END, CASE WHEN {big} THEN a ELSE d END FROM t ORDER BY d DESC LIMIT 1"
    assert judge(pred, gold, copies[:2]) == EXTRA
    assert judge(pred, gold, copies[2:]) == EXTRA
    v = judge(pred, gold, copies)
    assert (v.correct, v.reason) == (False, MISMATCH)


def test_one_choice_of_extra_column_must_work_on_every_copy(copies):
    """The prediction returns the count on copies of up to 6 rows and the average after; both are support columns."""
    pred = (
        "SELECT c, CASE WHEN (SELECT COUNT(*) FROM t) > 6 THEN AVG(a) ELSE COUNT(*) END "
        "FROM t GROUP BY c HAVING COUNT(*) > 1 AND AVG(a) > 2"
    )
    assert judge(pred, BUSY_CITIES, copies[:3]) == EXTRA
    assert judge(pred, BUSY_CITIES, copies[3:]) == EXTRA
    v = judge(pred, BUSY_CITIES, copies)
    assert (v.correct, v.reason) == (False, MISMATCH)


def test_an_allowed_extra_column_does_not_excuse_wrong_rows(copies):
    pred = "SELECT a, d FROM t WHERE b <> 0 ORDER BY d DESC LIMIT 2"  # copy 0 drops id 3
    assert _wrong(judge(pred, TOP_2, copies)) == (False, MISMATCH, 0)
    pred = "SELECT a, d FROM (SELECT a, d FROM t ORDER BY d DESC LIMIT 2) ORDER BY d"  # the right rows, upside down
    assert _wrong(judge(pred, TOP_2, copies)) == (False, MISMATCH, 0)
    pred = "SELECT c, COUNT(*) FROM t WHERE a > 1 GROUP BY c"
    assert _wrong(judge(pred, "SELECT COUNT(*) FROM t GROUP BY c", copies)) == (False, MISMATCH, 0)


def test_extra_columns_and_empty_results(copies):
    """Only copies 3 and 4 hold an id above 6, and only copy 4 one above 7."""
    gold = "SELECT a FROM t WHERE a > 6 ORDER BY d DESC LIMIT 1"
    assert judge("SELECT a, d FROM t WHERE a > 6 ORDER BY d DESC LIMIT 1", gold, copies) == EXTRA
    v = judge("SELECT a, d FROM t WHERE a > 5 ORDER BY d DESC LIMIT 1", gold, copies)  # rows where the gold has none
    assert _wrong(v) == (False, MISMATCH, 2)
    v = judge("SELECT a, d FROM t WHERE a > 7 ORDER BY d DESC LIMIT 1", gold, copies)  # none where the gold has rows
    assert _wrong(v) == (False, MISMATCH, 3)


def test_support_false_or_none_keeps_the_strict_rule(copies):
    pred = "SELECT a, d FROM t ORDER BY d DESC LIMIT 2"
    for support in (False, None):
        assert _wrong(judge(pred, TOP_2, copies, support=support)) == (False, MISMATCH, 0)
    assert _wrong(judge(pred, "SELECT a FROM t", copies)) == (False, MISMATCH, 0)  # nothing to support


def test_support_results(copies):
    assert support_results("SELECT a FROM t", copies) is None
    results, n = support_results(TOP_2, copies)
    assert n == 1 and [r.status for r in results] == [OK] * 5
    assert [len(r.rows[0]) for r in results] == [2] * 5
    assert support_results("SELECT a FROM t ORDER BY d", copies, max_rows=3) is None  # truncated on some copy
    # An alias written without AS is not recognised, so the support query names a column that does not exist; the
    # judge falls back to the strict rule rather than failing.
    gold = "SELECT a x FROM t ORDER BY x DESC LIMIT 2"
    assert support_results(gold, copies) is None
    assert _wrong(judge("SELECT a, a FROM t ORDER BY a DESC LIMIT 2", gold, copies)) == (False, MISMATCH, 0)


@pytest.mark.parametrize(
    "pred",
    [
        TOP_2,
        "SELECT a, d FROM t ORDER BY d DESC LIMIT 2",
        "SELECT a, b FROM t ORDER BY d DESC LIMIT 2",
        "SELECT a, d FROM t WHERE b <> 0 ORDER BY d DESC LIMIT 2",
        "SELECT a, d FROM t ORDER BY d DESC LIMIT 2 +",
    ],
)
def test_precomputed_support_gives_the_same_verdict(copies, pred):
    support = support_results(TOP_2, copies)
    gold = gold_results(TOP_2, copies)
    assert judge(pred, TOP_2, copies, gold=gold, support=support) == judge(pred, TOP_2, copies)


def test_precomputed_support_is_not_rerun(copies):
    """The judge trusts a support result it is handed, as it trusts a gold result; this one is TOP_2's, not gold's."""
    pred, gold = "SELECT a, d FROM t ORDER BY d DESC LIMIT 2", "SELECT a FROM t ORDER BY a DESC LIMIT 2"
    assert _wrong(judge(pred, gold, copies)) == (False, MISMATCH, 0)
    assert judge(pred, gold, copies, support=support_results(TOP_2, copies)) == EXTRA


# Gaps in rule 3 found by a loophole search on 2026-12-17 and closed the same day.


def test_an_aggregate_inside_a_having_subquery_is_not_a_support_column(copies):
    """The gold computes MIN(b) over the whole table; a per-city MIN(b) is a value it never computes."""
    gold = "SELECT c FROM t GROUP BY c HAVING COUNT(*) >= (SELECT MIN(b) FROM t)"
    assert support_sql(gold) == (f"SELECT c, COUNT(*) {gold[9:]}", 1)
    assert _wrong(judge("SELECT c, MIN(b) FROM t GROUP BY c", gold, copies)) == (False, MISMATCH, 0)


def test_an_aggregate_inside_a_having_string_is_not_a_support_column(copies):
    gold = "SELECT c FROM t GROUP BY c HAVING COUNT(*) > 0 AND c <> 'SUM(a)'"
    assert _wrong(judge("SELECT c, SUM(a) FROM t GROUP BY c", gold, copies)) == (False, MISMATCH, 0)


def test_a_rule_3_mismatch_names_the_copy_that_decided_it(copies):
    pred = "SELECT a, CASE WHEN a < 7 THEN d ELSE 0 END FROM t ORDER BY d DESC LIMIT 1"
    assert _wrong(judge(pred, "SELECT a FROM t ORDER BY d DESC LIMIT 1", copies)) == (False, MISMATCH, 3)
