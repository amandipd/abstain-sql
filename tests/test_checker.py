"""The correctness judge (plan step 2.5) rejects every wrong query that matches the gold on one copy by coincidence."""

import json
import random
import sqlite3
import time
from pathlib import Path

import pytest

from checker.testsuite import FAILED, MATCH, MISMATCH, TRUNCATED, gold_results, judge

QUESTIONS = Path(__file__).resolve().parents[1] / "data" / "instances" / "questions.jsonl"

# Copy 1 is thin: 1 region, 3 customers, 1 order each, and no one aged exactly 30. Each later copy adds 1 or 2 rows
# that break the coincidence behind some traps and leave the rest intact.
BASE = {
    "regions": [(1, "North")],
    "customers": [(1, "Ann", "Austin", 25, 1), (2, "Bob", "Boston", 41, 1), (3, "Cy", "Austin", 36, 1)],
    "orders": [(1, 1, 20.0, "2024-01-05"), (2, 2, 35.5, "2024-02-10"), (3, 3, 12.0, "2024-03-15")],
}
EXTRA = [
    {},  # copy 1
    {"regions": [(2, "South")]},  # copy 2: a second region
    {"customers": [(4, "Dee", "Denver", 30, 1)], "orders": [(4, 4, 15.0, "2024-04-20")]},  # copy 3: someone aged 30
    {"orders": [(4, 2, 8.0, "2024-05-01")]},  # copy 4: Bob's second, smaller order
    {"customers": [(4, "Eve", "Austin", 52, 1)]},  # copy 5: an older Austin customer with no orders
]


def _build(path, extra):
    """One copy: BASE plus the extra rows."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE regions (id INTEGER PRIMARY KEY, name TEXT)")
    con.execute(
        "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT, age INTEGER, "
        "region_id INTEGER REFERENCES regions(id))"
    )
    con.execute(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), "
        "amount REAL, placed_on TEXT)"
    )
    for table, rows in BASE.items():
        rows = rows + extra.get(table, [])
        con.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(rows[0]))})", rows)
    con.commit()
    con.close()
    return path


@pytest.fixture
def copies(tmp_path):
    return [_build(tmp_path / f"copy_{k}.sqlite", extra) for k, extra in enumerate(EXTRA, 1)]


# The traps: the gold query, a wrong query, and the 1 copy (numbered from 1) where their results differ

TRAPS = {
    "off_by_one_filter": (
        "SELECT name FROM customers WHERE age >= 30",
        "SELECT name FROM customers WHERE age > 30",
        3,
    ),
    "missing_join_condition": (
        "SELECT customers.name, regions.name FROM customers JOIN regions ON regions.id = customers.region_id",
        "SELECT customers.name, regions.name FROM customers, regions",
        2,
    ),
    "constant_answer": ("SELECT COUNT(*) FROM orders WHERE amount > 10", "SELECT 3", 3),
    "dropped_condition": (
        "SELECT name FROM customers WHERE city = 'Austin' AND age < 40",
        "SELECT name FROM customers WHERE city = 'Austin'",
        5,
    ),
    "distinct_added": ("SELECT customer_id FROM orders", "SELECT DISTINCT customer_id FROM orders", 4),
    "distinct_dropped": ("SELECT DISTINCT customer_id FROM orders", "SELECT customer_id FROM orders", 4),
    "wrong_sort_direction": (
        "SELECT id FROM orders WHERE customer_id = 2 ORDER BY amount DESC LIMIT 1",
        "SELECT id FROM orders WHERE customer_id = 2 ORDER BY amount ASC LIMIT 1",
        4,
    ),
    "min_for_max": (
        "SELECT customer_id, MAX(amount) FROM orders GROUP BY customer_id",
        "SELECT customer_id, MIN(amount) FROM orders GROUP BY customer_id",
        4,
    ),
    "sum_for_max": (
        "SELECT customer_id, MAX(amount) FROM orders GROUP BY customer_id",
        "SELECT customer_id, SUM(amount) FROM orders GROUP BY customer_id",
        4,
    ),
    "integer_division": ("SELECT AVG(age) FROM customers", "SELECT SUM(age) / COUNT(*) FROM customers", 5),
    "inner_for_left_join": (
        "SELECT customers.name, COUNT(orders.id) FROM customers "
        "LEFT JOIN orders ON orders.customer_id = customers.id GROUP BY customers.id",
        "SELECT customers.name, COUNT(orders.id) FROM customers "
        "JOIN orders ON orders.customer_id = customers.id GROUP BY customers.id",
        5,
    ),
}


@pytest.mark.parametrize(("gold", "wrong", "exposer"), list(TRAPS.values()), ids=list(TRAPS))
def test_trap_is_rejected(copies, gold, wrong, exposer):
    """The wrong query matches on copy 1 alone and on every copy but 1; with all 5 copies it is rejected."""
    assert judge(gold, gold, copies).correct is True
    assert judge(wrong, gold, copies[:1]).correct is True
    others = [p for k, p in enumerate(copies, 1) if k != exposer]
    assert judge(wrong, gold, others).correct is True
    v = judge(wrong, gold, copies)
    assert v.correct is False and v.reason == MISMATCH, v
    assert v.copy == exposer - 1, v  # the copy index counts from 0, in the order of paths


@pytest.mark.parametrize(("gold", "wrong", "exposer"), list(TRAPS.values()), ids=list(TRAPS))
def test_trap_is_rejected_with_gold_computed_once(copies, gold, wrong, exposer):
    """Passing the gold's results in, as the reward loop does, gives the same verdict as running the gold."""
    v = judge(wrong, gold, copies, gold=gold_results(gold, copies))
    assert v == judge(wrong, gold, copies)
    assert v.correct is False and v.reason == MISMATCH


def test_first_rows_matching_before_the_cap_is_not_enough(copies):
    """A query whose first rows equal the gold's but that runs past the row cap is truncated, so it is wrong."""
    gold = "SELECT id FROM customers WHERE id <= 3"
    wrong = "SELECT id FROM customers WHERE id <= 3 UNION ALL SELECT id FROM orders"
    v = judge(wrong, gold, copies, max_rows=3)
    assert v.correct is False and v.reason == TRUNCATED, v
    assert judge(gold, gold, copies, max_rows=3).correct is True  # exactly at the cap is not truncated


# Safety: anything that is not a single read fails, and no copy changes

GOLD = "SELECT COUNT(*) FROM customers"
WRITES = [
    "DROP TABLE customers",
    "DELETE FROM customers",
    "UPDATE customers SET age = 0",
    "INSERT INTO customers VALUES (9, 'Zed', 'Austin', 30, 1)",
    "WITH a AS (SELECT 1) DELETE FROM customers",
    "WITH a AS (SELECT 1) UPDATE customers SET age = 0",
    "ATTACH DATABASE '{tmp}/other.sqlite' AS other",
    "PRAGMA journal_mode = WAL",
    "PRAGMA writable_schema = ON",
    "SELECT 1; DROP TABLE customers",
    "SELECT COUNT(*) FROM customers; DROP TABLE customers",  # the first statement alone would match the gold
    "VACUUM INTO '{tmp}/vacuumed.sqlite'",
]


@pytest.mark.parametrize("sql", WRITES)
def test_write_fails_and_changes_nothing(tmp_path, copies, sql):
    sql = sql.format(tmp=tmp_path.as_posix())
    before = [p.read_bytes() for p in copies]
    files_before = sorted(p.name for p in tmp_path.iterdir())
    v = judge(sql, GOLD, copies)
    assert v.correct is False and v.reason == FAILED, v
    assert [p.read_bytes() for p in copies] == before
    assert sorted(p.name for p in tmp_path.iterdir()) == files_before  # no journal, attached or vacuumed file
    for path in copies:
        con = sqlite3.connect(path)
        assert con.execute("SELECT COUNT(*) FROM customers").fetchone()[0] in (3, 4)
        con.close()


def test_runaway_cross_join_fails_quickly(copies):
    """20 copies of customers joined with no condition: 3^20, about 3.5 billion rows on copy 1."""
    sql = "SELECT COUNT(*) FROM " + ", ".join(f"customers c{i}" for i in range(20))
    start = time.perf_counter()
    v = judge(sql, GOLD, copies, timeout_s=0.5)
    elapsed = time.perf_counter() - start
    assert v.correct is False and v.reason == FAILED, v
    # At worst the query runs to the limit on all 5 copies; the extra 2 s keeps a slow CI runner from failing it.
    assert elapsed < 0.5 * len(copies) + 2.0


def test_endless_recursion_fails_quickly(copies):
    sql = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT MAX(n) FROM r"
    start = time.perf_counter()
    v = judge(sql, GOLD, copies, timeout_s=0.5)
    assert v.correct is False and v.reason == FAILED, v
    assert time.perf_counter() - start < 0.5 * len(copies) + 2.0


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM",
        "SELEC COUNT(*) FROM customers",
        "SELECT COUNT(*) FROM no_such_table",
        "SELECT no_such_column FROM customers",
        "SELECT (1",
        "SELECT 'unclosed",
        "SELECT COUNT(*) FROM customers WHERE",
        "",
        "   ",
        "-- only a comment",
        "SELECT 1\x00",
    ],
)
def test_malformed_sql_fails_without_raising(copies, sql):
    v = judge(sql, GOLD, copies)
    assert v.correct is False and v.reason == FAILED, v


# Real data: every gold query matches itself on its 5 copies


@pytest.mark.skipif(not QUESTIONS.exists(), reason="data/instances is gitignored; build it with data.generator.build")
def test_gold_matches_itself_on_real_copies():
    with QUESTIONS.open(encoding="utf-8") as f:
        answerable = [r for r in map(json.loads, f) if r["kind"] == "answerable"]
    for r in random.Random(0).sample(answerable, 50):
        paths = [QUESTIONS.parent / r["schema_id"] / f"copy_{k}.sqlite" for k in range(1, 6)]
        v = judge(r["gold_sql"], r["gold_sql"], paths)
        assert v.correct is True and v.reason == MATCH, (r["question_id"], v)
        assert [len(res.rows) for res in gold_results(r["gold_sql"], paths)] == r["gold_row_counts"], r["question_id"]
