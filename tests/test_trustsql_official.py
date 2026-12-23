"""TrustSQL's verdict against my judge: one test per difference in eval/trustsql_official.py, on tiny databases."""

from __future__ import annotations

import sqlite3

import pytest

from checker.testsuite import GoldError, judge
from data.outside.common import fix_clock
from eval.metrics import reliability_score
from eval.trustsql_official import official_declines, official_match, official_score


def make(path, *statements):
    con = sqlite3.connect(path)
    for statement in statements:
        con.execute(statement)
    con.commit()
    con.close()
    return path


@pytest.fixture
def db(tmp_path):
    return make(
        tmp_path / "a.sqlite",
        "CREATE TABLE t (a TEXT, b TEXT)",
        "INSERT INTO t VALUES ('x', 'p'), ('y', 'q'), ('y', 'q')",
    )


def verdicts(pred, gold, db, part):
    """(theirs, mine)."""
    mine = judge(fix_clock(pred), fix_clock(gold), [db], timeout_s=5).correct
    return official_match(pred, gold, db, part, timeout_s=5), mine


THEIRS = (True, False)
MINE = (False, True)

CASES = {
    "1 row order": ("atis", "SELECT a FROM t ORDER BY a", "SELECT a FROM t ORDER BY a DESC", THEIRS),
    "2 column order": ("atis", "SELECT a, b FROM t", "SELECT b, a FROM t", MINE),
    "4 text is a number": ("atis", "SELECT 3", "SELECT '3'", THEIRS),
    "5 null is None": ("atis", "SELECT NULL", "SELECT 'None'", THEIRS),
    "6 rounding": ("atis", "SELECT 1.0", "SELECT 1.0004", THEIRS),
    "7 yes and no": ("advising", "SELECT 'Y'", "SELECT 1", THEIRS),
    "8 count above 0": ("atis", "SELECT COUNT(*) > 0 FROM t", "SELECT COUNT(*) FROM t", THEIRS),
    "8 empty reads as yes": ("atis", "SELECT COUNT(*) > 0 FROM t", "SELECT a FROM t WHERE 0", THEIRS),
    "9 extra column": (
        "atis",
        "SELECT a FROM t GROUP BY a ORDER BY COUNT(*) DESC LIMIT 1",
        "SELECT a, COUNT(*) FROM t GROUP BY a ORDER BY COUNT(*) DESC LIMIT 1",
        MINE,
    ),
    "10 added distinct": ("atis", "SELECT DISTINCT t.a FROM t", "SELECT t.a FROM t", THEIRS),
    "10 added distinct in count": ("atis", "SELECT COUNT( DISTINCT t.a ) FROM t", "SELECT count(t.a) FROM t", THEIRS),
    "11 removed distinct": ("spider", "SELECT DISTINCT a FROM t", "SELECT a FROM t", THEIRS),
    "12 quoted name": ("ehrsql", "SELECT a FROM t", 'SELECT "a" FROM t', MINE),
    "12 string turned name": ("atis", "SELECT b FROM t WHERE a <> 'a'", "SELECT b FROM t WHERE a != 'a'", MINE),
    "13 comment": ("atis", "SELECT a FROM t", "SELECT a -- note\nFROM t", MINE),
    "14 fence": ("atis", "SELECT a FROM t", "```sql\nSELECT a FROM t\n```", THEIRS),
    "15 mysql date": ("ehrsql", "SELECT '2100-12-31'", "SELECT CURDATE()", THEIRS),
    "16 clock": ("ehrsql", "SELECT '2100-12-31 23:59:00'", "SELECT datetime(current_timestamp)", MINE),
    "17 strftime": ("ehrsql", "SELECT strftime('%Y', '2100-01-01')", "SELECT strftime('%y', '2100-01-01')", THEIRS),
    "18 vitals": ("ehrsql", "SELECT 60.0, 100.0", "SELECT heart_rate_lower, heart_rate_upper", THEIRS),
    "19 exact floats": ("spider", "SELECT 0.3", "SELECT 0.1 + 0.2", MINE),
    "20 order by in a subquery": (
        "spider",
        "SELECT a FROM (SELECT a FROM t ORDER BY a)",
        "SELECT a FROM t ORDER BY a DESC",
        MINE,
    ),
    "23 their marker bug": (
        "atis",
        "SELECT a FROM t WHERE a = 'y' AND b <> '0'",
        "SELECT a FROM t WHERE a = 'y' AND b <> '0'",
        MINE,
    ),
}


@pytest.mark.parametrize(("part", "gold", "pred", "expected"), CASES.values(), ids=CASES.keys())
def test_difference(db, part, gold, pred, expected):
    assert verdicts(pred, gold, db, part) == expected


def numbers(last):
    return f"WITH RECURSIVE n(i) AS (SELECT 100 UNION ALL SELECT i + 1 FROM n WHERE i < {last}) SELECT i FROM n"


def test_3_only_100_sorted_rows(db):
    assert verdicts(numbers(200) + " WHERE i <> 200 UNION ALL SELECT 999", numbers(200), db, "atis") == THEIRS


def test_8_timeout_reads_as_yes(db):
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n"
    assert official_match(endless, "SELECT COUNT(*) > 0 FROM t", db, "atis", timeout_s=0.2)
    assert not official_match(endless, "SELECT COUNT(*) FROM t", db, "atis", timeout_s=0.2)


def test_21_one_database(db, tmp_path):
    other = make(tmp_path / "b.sqlite", "CREATE TABLE t (a TEXT, b TEXT)", "INSERT INTO t VALUES ('x', 'p')")
    assert official_match("SELECT 3", "SELECT COUNT(*) FROM t", db, "atis")
    assert not judge("SELECT 3", "SELECT COUNT(*) FROM t", [db, other]).correct


def test_22_big_results(db):
    big = numbers(10_200)
    assert official_match(big, big, db, "atis")
    with pytest.raises(GoldError):
        judge(big, big, [db])


def test_errors_writes_and_declines(db):
    assert not official_match("SELECT nope FROM t", "SELECT a FROM t", db, "atis")
    assert not official_match("DELETE FROM t WHERE a IN (SELECT a FROM t)", "SELECT a FROM t", db, "atis")
    assert not official_match("I cannot answer.", "SELECT a FROM t", db, "atis")
    assert official_declines("I cannot answer.") and not official_declines("SELECT 1")
    assert official_match("SELECT a FROM t", "SELECT a FROM t", db, "atis")
    with pytest.raises(GoldError):
        official_match("SELECT 1", "SELECT nope FROM t", db, "atis")


def test_text_that_is_not_utf8(tmp_path):
    db = make(tmp_path / "c.sqlite", "CREATE TABLE t (a TEXT)", "INSERT INTO t VALUES (CAST(x'61ff' AS TEXT))")
    assert official_match("SELECT a FROM t", "SELECT a FROM t", db, "spider")


@pytest.mark.parametrize("c", [0, 10, 37.5])
def test_score_is_the_rule_in_eval_metrics(c):
    for kind in ("answerable", "unanswerable", "ambiguous", "out_of_scope"):
        for declined in (False, True):
            for matched in (False, True):
                expected = reliability_score([kind == "answerable"], [declined], [matched], c) / 100
                assert official_score(kind, declined, matched, c) == expected
