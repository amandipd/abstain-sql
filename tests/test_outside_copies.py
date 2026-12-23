"""Reduced copies of the outside databases (data/outside/copies.py), on small databases built here."""

import random
import sqlite3
from contextlib import closing

import pytest

from data.outside import common, copies

SHOP = """
CREATE TABLE city (city_code TEXT, city_name TEXT);
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, home_city TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers, amount INTEGER, note TEXT);
CREATE TABLE lines (line_no INTEGER, order_id INTEGER, item TEXT, FOREIGN KEY (order_id) REFERENCES orders (id));
CREATE INDEX lines_by_order ON lines (order_id);
CREATE VIEW big AS SELECT * FROM orders WHERE amount > 50;
"""


@pytest.fixture
def shop(tmp_path):
    db = tmp_path / "copy_0.sqlite"
    with closing(sqlite3.connect(db)) as con:
        con.executescript(SHOP)
        con.executemany("INSERT INTO city VALUES (?, ?)", [(f"C{i}", f"City {i}") for i in range(4)])
        con.executemany(
            "INSERT INTO customers VALUES (?, ?, ?)", [(i, f"Name {i}", f"C{i % 4}") for i in range(1, 101)]
        )
        con.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, NULL)", [(i, i % 100 + 1, i * 7 % 100) for i in range(1, 501)]
        )
        con.execute("INSERT INTO orders VALUES (501, NULL, 5, NULL), (502, 999, 5, NULL)")  # no customer, a lost one
        con.executemany("INSERT INTO lines VALUES (?, ?, 'pen')", [(1, i % 500 + 1) for i in range(1500)])
        con.commit()
    return db


def rows(path, sql):
    with closing(sqlite3.connect(path)) as con:
        return con.execute(sql).fetchall()


def made(shop, n=6, seed=0, name="copy"):
    out = [shop.with_name(f"{name}_{k}.sqlite") for k in range(1, n + 1)]
    copies.make_copies(shop, out, seed)
    return out


TABLES = ("city", "customers", "orders", "lines")


def test_a_copy_holds_fewer_rows_and_nothing_new(shop):
    for path in made(shop):
        counts = []
        for t in TABLES:
            before, after = rows(shop, f"SELECT rowid, * FROM {t}"), rows(path, f"SELECT * FROM {t}")
            assert set(after) <= {r[1:] for r in before} and after
            counts.append(len(after) < len(before))
        assert any(counts)


def test_no_child_outlives_its_parent_through_declared_and_guessed_links(shop):
    for path in made(shop, 12):
        assert not rows(path, "SELECT * FROM lines WHERE order_id NOT IN (SELECT id FROM orders)")
        lost = "SELECT id FROM orders WHERE customer_id NOT IN (SELECT id FROM customers)"
        assert set(rows(path, lost)) <= {(502,)}  # already without a customer in the original
        assert not rows(path, "SELECT * FROM customers WHERE home_city NOT IN (SELECT city_code FROM city)")


def test_indexes_and_views_survive_and_the_original_is_untouched(shop):
    before = shop.read_bytes()
    path = made(shop, 1)[0]
    names = "SELECT type, name, sql FROM sqlite_master ORDER BY name"
    assert rows(path, names) == rows(shop, names)
    assert shop.read_bytes() == before
    assert not list(shop.parent.glob("*.part"))


def test_the_same_seed_gives_the_same_rows_and_copies_differ(shop):
    dump = [[rows(p, f"SELECT * FROM {t}") for t in TABLES] for p in made(shop)]
    assert dump == [[rows(p, f"SELECT * FROM {t}") for t in TABLES] for p in made(shop, name="again")]
    assert dump != [[rows(p, f"SELECT * FROM {t}") for t in TABLES] for p in made(shop, seed=1, name="other")]
    assert all(a != b for i, a in enumerate(dump) for b in dump[:i])


def test_a_lookup_loses_less_and_every_table_takes_its_turn():
    sizes = {"day": 7, "flight": 10_000, "fare": 5_000, "empty": 0}
    links = [copies.Link("flight", ("day",), "day", ("day",))]
    plan = copies.recipes(sizes, links, 12, random.Random(0))
    assert {t for shares in plan for t in shares} == {"day", "flight", "fare"}
    for share, shares in zip(copies.SHARES, plan, strict=True):
        for table, kept in shares.items():
            assert kept == pytest.approx(1 - (1 - share) * (copies.LOOKUP_LOSS if table == "day" else 1))


def test_a_column_that_points_at_2_tables_keeps_its_row_while_1_of_them_has_the_value(tmp_path):
    db = tmp_path / "copy_0.sqlite"
    with closing(sqlite3.connect(db)) as con:
        con.executescript("""
            CREATE TABLE labs (row_id INTEGER PRIMARY KEY);
            CREATE TABLE drugs (row_id INTEGER PRIMARY KEY);
            CREATE TABLE cost (event_id INTEGER, FOREIGN KEY (event_id) REFERENCES labs (row_id),
                FOREIGN KEY (event_id) REFERENCES drugs (row_id));
        """)
        con.executemany("INSERT INTO labs VALUES (?)", [(i,) for i in range(1, 101)])
        con.executemany("INSERT INTO drugs VALUES (?)", [(i,) for i in range(1, 41)])
        con.executemany("INSERT INTO cost VALUES (?)", [(i,) for i in range(1, 101)])
        con.commit()
    paths = [tmp_path / f"copy_{k}.sqlite" for k in range(1, 7)]
    copies.make_copies(db, paths, 0)
    both = "SELECT row_id FROM labs UNION SELECT row_id FROM drugs"
    assert not any(rows(p, f"SELECT * FROM cost WHERE event_id NOT IN ({both})") for p in paths)
    only_drugs = "SELECT * FROM cost WHERE event_id NOT IN (SELECT row_id FROM labs)"
    assert any(rows(p, only_drugs) for p in paths)


def small(path, values):
    with closing(sqlite3.connect(path)) as con:
        con.execute("CREATE TABLE t (name TEXT, n INTEGER)")
        con.executemany("INSERT INTO t VALUES (?, ?)", values)
        con.commit()
    return path


def test_usable_copies_skips_empty_zero_null_and_tied_results(tmp_path):
    paths = {
        0: small(tmp_path / "0.sqlite", []),
        1: small(tmp_path / "1.sqlite", [("a", 1), ("b", 2)]),
        2: small(tmp_path / "2.sqlite", []),
        3: small(tmp_path / "3.sqlite", [("a", 2), ("b", 2)]),
    }
    assert copies.usable_copies("SELECT name FROM t", paths, 3) == [0, 1, 3]
    assert copies.usable_copies("SELECT COUNT(*) FROM t", paths, 3) == [0, 1, 3]
    assert copies.usable_copies("SELECT MAX(n) FROM t", paths, 3) == [0, 1, 3]
    assert copies.usable_copies("SELECT COUNT(*), 0 FROM t", paths, 3) == [0, 1, 2, 3]
    assert copies.usable_copies("SELECT name FROM t ORDER BY n DESC LIMIT 1;", paths, 3) == [0, 1]
    assert copies.usable_copies("SELECT nothing FROM t", paths, 3) == [0]


def test_fill_sets_eval_copies_for_every_record(shop, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(common, "OUT", tmp_path)
    folder = tmp_path / "shop__shop"
    folder.mkdir()
    shop.rename(folder / "copy_0.sqlite")
    copies.make_copies(
        common.copy_path("shop__shop", 0), [common.copy_path("shop__shop", k) for k in range(1, copies.COPIES + 1)], 0
    )
    base = {"schema_id": "shop__shop", "part": "atis", "eval_copies": [0]}
    path = tmp_path / "early.jsonl"
    common.write_jsonl(
        path,
        [
            base | {"question_id": "a", "gold_sql": "SELECT COUNT(*) FROM orders"},
            base | {"question_id": "b", "gold_sql": "SELECT name FROM customers WHERE id = -1"},
            base | {"question_id": "c", "gold_sql": None, "eval_copies": []},
        ],
    )

    class Inline:
        def map(self, f, items, chunksize=1):
            return map(f, items)

    copies.fill(path, Inline())
    assert [r["eval_copies"] for r in common.read_jsonl(path)] == [list(range(copies.COPIES + 1)), [0], []]
    printed = capsys.readouterr().out
    assert "1 with copy 0 only" in printed and "SELECT" not in printed


def planted(shop, sql):
    tables = {t: [r[1] for r in rows(shop, f"PRAGMA table_info({t})")] for t in TABLES}
    with closing(sqlite3.connect(shop)) as con:
        return copies.mistakes(con, sql, tables, random.Random(0))


def test_mistakes_change_one_thing_and_leave_joins_alone(shop):
    sql = (
        "SELECT DISTINCT c.name FROM customers AS c JOIN orders AS o ON o.customer_id = c.id "
        "WHERE o.amount BETWEEN 10 AND 20 AND (c.home_city = 'C1' OR c.home_city = \"C2\") ORDER BY c.name LIMIT 3"
    )
    out = planted(shop, sql)
    assert set(out["condition removed"]) == {
        sql.replace("o.amount BETWEEN 10 AND 20", "1=1"),
        sql.replace("c.home_city = 'C1'", "1=0"),
        sql.replace('c.home_city = "C2"', "1=0"),
    }
    assert out["comparison flipped"] == [sql.replace("= 'C1'", "!= 'C1'"), sql.replace('= "C2"', '!= "C2"')]
    assert out["sort reversed"] == [sql.replace("ORDER BY c.name", "ORDER BY c.name DESC")]
    assert sql.replace("SELECT DISTINCT", "SELECT ") in out["distinct or aggregate"]
    changed = [q for q in out["constant changed"] if "= 'C1'" not in q]
    assert changed and all(any(f"'C{i}'" in q for i in (0, 2, 3)) for q in changed)
    for wrongs in out.values():
        for wrong in wrongs:
            rows(shop, wrong)


def test_mistakes_swap_aggregates_and_reverse_a_window_sort(shop):
    sql = (
        "SELECT id, RANK() OVER (ORDER BY COUNT(*) DESC) FROM orders "
        "WHERE amount > 5 GROUP BY id HAVING MAX(amount) < 90"
    )
    out = planted(shop, sql)
    assert out["sort reversed"] == [sql.replace("DESC", "ASC")]
    assert sql.replace("MAX(", "MIN(") in out["distinct or aggregate"]
    assert set(out["comparison flipped"]) == {sql.replace("> 5", "< 5"), sql.replace("< 90", "> 90")}


def test_shaking_keeps_keys_and_every_columns_real_values(shop):
    out = shop.with_name("shaken.sqlite")
    copies.shake(shop, out, 0.5, 0)
    assert rows(out, "SELECT id FROM orders") == rows(shop, "SELECT id FROM orders")
    before, after = (rows(p, "SELECT home_city FROM customers ORDER BY id") for p in (shop, out))
    assert before != after and set(after) <= set(before)


def test_plant_tells_a_lucky_pass_from_an_equivalent_edit(shop, tmp_path, monkeypatch):
    monkeypatch.setattr(common, "OUT", tmp_path)
    folder = tmp_path / "shop__shop"
    folder.mkdir()
    shop.rename(folder / "copy_0.sqlite")
    db = common.copy_path("shop__shop", 0)
    copies.make_copies(db, [common.copy_path("shop__shop", k) for k in range(1, copies.COPIES + 1)], 0)
    for k, rate in enumerate(copies.SHAKEN):
        copies.shake(db, copies._shaken_path("shop__shop", k), rate, k)
    record = {"question_id": "q", "schema_id": "shop__shop", "eval_copies": list(range(copies.COPIES + 1))}
    # Customer i lives in city i % 4, so the city adds nothing on any subset of the rows. Shaking moves customers.
    lucky = copies.plant(
        record | {"gold_sql": "SELECT COUNT(*) FROM customers WHERE home_city = 'C1' AND id % 4 = 1"}, 0, 3
    )
    assert ("condition removed", "missed") in lucky
    same = copies.plant(record | {"gold_sql": "SELECT id FROM customers"}, 0, 3)
    assert same == [("distinct or aggregate", "equivalent")]
    seen = copies.plant(record | {"gold_sql": "SELECT COUNT(*) FROM orders WHERE amount > 50"}, 0, 3)
    assert ("condition removed", "caught") in seen
