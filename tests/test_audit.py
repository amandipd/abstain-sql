"""The sensitivity audit plants exactly the mistakes it claims, one site at a time, and counts them right.

The end-to-end test builds its own 5 tiny filled copies; it never reads data/instances, which git ignores.
"""

import json
import sqlite3

import pytest

from data.generator import audit

# ---------------------------------------------------------------- drop_condition


def test_drop_condition_removes_a_lone_predicate_with_its_where():
    sql = "SELECT COUNT(*) FROM patients WHERE coverage_type = 'uninsured'"
    assert audit.drop_condition(sql) == ["SELECT COUNT(*) FROM patients"]


def test_drop_condition_removes_each_top_level_and_part_in_turn():
    sql = "SELECT COUNT(*) FROM rooms WHERE room_type = 'private' AND daily_rate > 2000"
    assert audit.drop_condition(sql) == [
        "SELECT COUNT(*) FROM rooms WHERE daily_rate > 2000",
        "SELECT COUNT(*) FROM rooms WHERE room_type = 'private'",
    ]


def test_drop_condition_keeps_the_rest_of_the_query():
    sql = "SELECT visit_type, COUNT(*) FROM encounters WHERE charge < 400 GROUP BY visit_type"
    assert audit.drop_condition(sql) == ["SELECT visit_type, COUNT(*) FROM encounters GROUP BY visit_type"]


def test_drop_condition_keeps_between_whole():
    sql = "SELECT COUNT(*) FROM bills WHERE issued_date BETWEEN '2022-08-01' AND '2024-07-31' AND status = 'paid'"
    assert audit.drop_condition(sql) == [
        "SELECT COUNT(*) FROM bills WHERE status = 'paid'",
        "SELECT COUNT(*) FROM bills WHERE issued_date BETWEEN '2022-08-01' AND '2024-07-31'",
    ]


def test_drop_condition_removes_having():
    sql = "SELECT home_city FROM patients GROUP BY home_city HAVING COUNT(*) > 3"
    assert audit.drop_condition(sql) == ["SELECT home_city FROM patients GROUP BY home_city"]


def test_drop_condition_leaves_subqueries_and_strings_alone():
    sql = (
        "SELECT COUNT(*) FROM rooms WHERE room_type = 'ICU AND x' "
        "AND rate > (SELECT AVG(rate) FROM rooms WHERE a = 1 AND b = 2)"
    )
    assert audit.drop_condition(sql) == [
        "SELECT COUNT(*) FROM rooms WHERE rate > (SELECT AVG(rate) FROM rooms WHERE a = 1 AND b = 2)",
        "SELECT COUNT(*) FROM rooms WHERE room_type = 'ICU AND x'",
    ]


def test_drop_condition_skips_a_where_with_a_top_level_or():
    assert audit.drop_condition("SELECT COUNT(*) FROM t WHERE a = 1 OR b = 2") == []
    assert audit.skipped_patterns("SELECT COUNT(*) FROM t WHERE a = 1 OR b = 2") == {"where_with_top_level_or"}


def test_drop_condition_handles_quoted_and_qualified_identifiers():
    sql = 'SELECT COUNT(*) FROM "order" JOIN t ON "order"."id" = t.oid WHERE "order"."total" > 5 AND t.c = 1'
    assert audit.drop_condition(sql) == [
        'SELECT COUNT(*) FROM "order" JOIN t ON "order"."id" = t.oid WHERE t.c = 1',
        'SELECT COUNT(*) FROM "order" JOIN t ON "order"."id" = t.oid WHERE "order"."total" > 5',
    ]


def test_drop_condition_finds_nothing_without_where_or_having():
    assert audit.drop_condition("SELECT AVG(charge) FROM encounters") == []


# ---------------------------------------------------------------- reverse_sort


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT name FROM units ORDER BY budget DESC LIMIT 5", "SELECT name FROM units ORDER BY budget ASC LIMIT 5"),
        ("SELECT name FROM units ORDER BY budget ASC LIMIT 5", "SELECT name FROM units ORDER BY budget DESC LIMIT 5"),
        ("SELECT name FROM units ORDER BY budget LIMIT 5", "SELECT name FROM units ORDER BY budget DESC LIMIT 5"),
        ("SELECT name FROM units ORDER BY budget", "SELECT name FROM units ORDER BY budget DESC"),
        (
            "SELECT t.a FROM t GROUP BY t.id ORDER BY COUNT(*) DESC LIMIT 1",
            "SELECT t.a FROM t GROUP BY t.id ORDER BY COUNT(*) ASC LIMIT 1",
        ),
    ],
)
def test_reverse_sort_flips_or_adds_the_direction(sql, expected):
    assert audit.reverse_sort(sql) == [expected]


def test_reverse_sort_mutates_one_term_at_a_time():
    sql = 'SELECT a FROM t ORDER BY "desc" ASC, b'
    assert audit.reverse_sort(sql) == [
        'SELECT a FROM t ORDER BY "desc" DESC, b',
        'SELECT a FROM t ORDER BY "desc" ASC, b DESC',
    ]


def test_reverse_sort_finds_nothing_without_order_by():
    assert audit.reverse_sort("SELECT a FROM t WHERE x = 'ORDER BY y'") == []


# ---------------------------------------------------------------- strict_inclusive


def test_strict_inclusive_swaps_each_comparison_once():
    sql = "SELECT COUNT(*) FROM t WHERE a > 1 AND b >= 2 AND c < 3 AND d <= 4 AND e = 5 AND f <> 6"
    assert audit.strict_inclusive(sql) == [
        "SELECT COUNT(*) FROM t WHERE a >= 1 AND b >= 2 AND c < 3 AND d <= 4 AND e = 5 AND f <> 6",
        "SELECT COUNT(*) FROM t WHERE a > 1 AND b > 2 AND c < 3 AND d <= 4 AND e = 5 AND f <> 6",
        "SELECT COUNT(*) FROM t WHERE a > 1 AND b >= 2 AND c <= 3 AND d <= 4 AND e = 5 AND f <> 6",
        "SELECT COUNT(*) FROM t WHERE a > 1 AND b >= 2 AND c < 3 AND d < 4 AND e = 5 AND f <> 6",
    ]


def test_strict_inclusive_ignores_operators_inside_strings():
    assert audit.strict_inclusive("SELECT COUNT(*) FROM t WHERE note = 'a > b'") == []


@pytest.mark.parametrize(
    ("sql", "side"),
    [
        ("SELECT COUNT(*) FROM t WHERE price > 5", "number_column"),
        ("SELECT COUNT(*) FROM t WHERE t.price < 2.5", "number_column"),
        ('SELECT COUNT(*) FROM "t" WHERE "t"."price" <= -3', "number_column"),
        ("SELECT COUNT(*) FROM t WHERE 5 < price", "number_column"),
        ("SELECT COUNT(*) FROM t WHERE hired >= '2021-03-01'", "date_column"),
        ("SELECT COUNT(*) FROM t WHERE x.hired < '2021-03-01 08:00:00'", "date_column"),
        ("SELECT city FROM t GROUP BY city HAVING COUNT(*) > 5", "count"),
        ("SELECT city FROM t GROUP BY city HAVING AVG(rate) > 3000", "average"),
        ("SELECT COUNT(*) FROM t WHERE price > (SELECT AVG(price) FROM t)", "computed"),
        ("SELECT COUNT(*) FROM a JOIN b ON a.x >= b.y", "computed"),
        ("SELECT COUNT(*) FROM t WHERE name > 'M'", "other"),
        ("SELECT city FROM t GROUP BY city HAVING SUM(rate) > 3000", "other"),
        ("SELECT COUNT(*) FROM t WHERE price * 2 > 5", "other"),
    ],
)
def test_strict_inclusive_sides(sql, side):
    assert audit.strict_inclusive_sides(sql) == [side]


def test_strict_inclusive_reaches_into_subqueries():
    sql = "SELECT name FROM units WHERE unit_id IN (SELECT unit_id FROM staff WHERE salary > 500000)"
    assert audit.strict_inclusive(sql) == [sql.replace("salary >", "salary >=")]
    assert audit.strict_inclusive_sides(sql) == ["number_column"]


def test_between_endpoint_makes_each_end_exclusive():
    sql = "SELECT COUNT(*) FROM t WHERE c = 'a' AND d BETWEEN '2020-01-01' AND '2020-12-31'"
    assert audit.strict_inclusive(sql) == []
    assert audit.skipped_patterns(sql) == set()
    assert audit.between_endpoint(sql) == [
        "SELECT COUNT(*) FROM t WHERE c = 'a' AND (d > '2020-01-01' AND d <= '2020-12-31')",
        "SELECT COUNT(*) FROM t WHERE c = 'a' AND (d >= '2020-01-01' AND d < '2020-12-31')",
    ]
    assert [f for f, _, _ in audit.plant(sql)].count("between_endpoint") == 2


# ---------------------------------------------------------------- comparing results


def test_orders_rows_looks_only_at_the_outer_query():
    assert audit.orders_rows("SELECT a FROM t ORDER BY a DESC LIMIT 3")
    assert not audit.orders_rows("SELECT a FROM t WHERE a IN (SELECT a FROM u ORDER BY a LIMIT 3)")
    assert not audit.orders_rows("SELECT a FROM t WHERE b = 'ORDER BY'")


def test_normalize_keeps_row_order_only_when_asked():
    rows = [(2, 1.000004), (1, 0.5)]
    assert audit._normalize(rows) == [(1, 0.5), (2, 1.0)]
    assert audit._normalize(rows, ordered=True) == [(2, 1.0), (1, 0.5)]


# ---------------------------------------------------------------- end to end


def _build(root):
    """One design with 5 copies: n hits 3 on every copy, and price never hits 2.5."""
    schema = root / "tiny"
    schema.mkdir()
    for k in range(1, 6):
        con = sqlite3.connect(schema / f"copy_{k}.sqlite")
        con.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, kind TEXT, n INTEGER, price REAL)")
        rows = [(i, f"kind{i}", i, i + 0.11 * k) for i in range(1, 7)]
        con.executemany("INSERT INTO items VALUES (?, ?, ?, ?)", rows)
        con.commit()
        con.close()
    questions = [
        ("q1", "filter/count", "SELECT COUNT(*) FROM items WHERE n > 3"),
        ("q2", "filter/count", "SELECT COUNT(*) FROM items WHERE price > 2.5"),
        ("q3", "order_limit/top", "SELECT kind FROM items ORDER BY n DESC LIMIT 2"),
        ("q4", "aggregate/agg", "SELECT AVG(price) FROM items"),
    ]
    with (root / "questions.jsonl").open("w", encoding="utf-8") as f:
        for qid, template, sql in questions:
            f.write(
                json.dumps(
                    {
                        "question_id": qid,
                        "schema_id": "tiny",
                        "kind": "answerable",
                        "template": template,
                        "gold_sql": sql,
                    }
                )
                + "\n"
            )
        f.write(
            json.dumps(
                {"question_id": "d1", "schema_id": "tiny", "kind": "unanswerable", "template": "x", "gold_sql": None}
            )
            + "\n"
        )


def test_sensitivity_counts_caught_and_uncaught(tmp_path):
    _build(tmp_path)
    summary = audit.sensitivity(root=tmp_path, out=tmp_path / "out", label="t", workers=1)
    fam = summary["by_family"]
    assert summary["answerable_questions"] == 4
    assert (fam["drop_condition"]["planted"], fam["drop_condition"]["caught"]) == (2, 2)
    assert (fam["reverse_sort"]["planted"], fam["reverse_sort"]["caught"]) == (1, 1)
    # n > 3 against n >= 3 shows on every copy; price never equals 2.5, so that swap passes all 5.
    assert (fam["strict_inclusive"]["planted"], fam["strict_inclusive"]["caught"]) == (2, 1)
    assert fam["strict_inclusive"]["copies_showing"] == [1, 0, 0, 0, 0, 1]
    assert fam["strict_inclusive"]["by_left_side"]["number_column"]["planted"] == 2
    assert summary["by_template"]["filter/count"]["strict_inclusive"]["caught"] == 1
    assert summary["not_covered"]["no_mistake_planted"] == 1
    [example] = summary["examples_uncaught"]["strict_inclusive"]
    assert example["mutated_sql"] == "SELECT COUNT(*) FROM items WHERE price >= 2.5"
    written = json.loads((tmp_path / "out" / "sensitivity_t.json").read_text(encoding="utf-8"))
    assert written["by_family"] == fam
