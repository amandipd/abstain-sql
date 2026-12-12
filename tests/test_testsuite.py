"""The correctness judge (plan steps 2.2 and 2.3) keeps every comparison rule its interface states."""

import sqlite3

import pytest

from checker.execute import OK
from checker.testsuite import (
    DECIMALS,
    FAILED,
    MATCH,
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
