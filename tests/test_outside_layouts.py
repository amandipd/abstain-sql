import sqlite3
from contextlib import closing

import pytest

from data.outside import common, layouts
from data.outside.layouts import layout


def make_db(path, script, rows=()):
    with closing(sqlite3.connect(path)) as con:
        con.executescript(script)
        for sql, values in rows:
            con.executemany(sql, values)
        con.commit()
    return path


def run(text):
    """The tables SQLite builds from a layout, in an empty database."""
    with closing(sqlite3.connect(":memory:")) as con:
        con.executescript(text)
        return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid")]


SHOP = """
CREATE TABLE orders (id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id INTEGER, status TEXT, note TEXT,
    FOREIGN KEY (customer_id) REFERENCES customers (id));
CREATE TABLE customers (id INTEGER PRIMARY KEY, city TEXT);
"""


@pytest.fixture
def shop(tmp_path):
    return make_db(
        tmp_path / "shop.sqlite",
        SHOP,
        [
            ("INSERT INTO customers VALUES (?, ?)", [(1, "Austin"), (2, "boston")]),
            ("INSERT INTO orders VALUES (?, 1, ?, NULL)", [(i, "open" if i % 2 else "done") for i in range(1, 31)]),
        ],
    )


def test_plain_layout_matches_the_training_style(shop):
    assert layout(shop, False) == (
        "CREATE TABLE customers (\n  id INTEGER PRIMARY KEY,\n  city TEXT\n);\n\n"
        "CREATE TABLE orders (\n  id INTEGER PRIMARY KEY,\n  customer_id INTEGER,\n  status TEXT,\n  note TEXT,\n"
        "  FOREIGN KEY (customer_id) REFERENCES customers (id)\n);\n"
    )


def test_values_go_after_the_comma_and_skip_primary_keys(shop):
    text = layout(shop, True)
    assert "  id INTEGER PRIMARY KEY,\n  city TEXT -- values: 'Austin', 'boston'\n);" in text
    assert "  customer_id INTEGER, -- values: 1\n" in text
    assert "  status TEXT, -- values: 'done', 'open'\n" in text
    assert "  note TEXT, -- empty\n" in text
    assert run(text) == ["customers", "orders"]


def test_twenty_values_are_listed_and_twenty_one_give_three_fixed_examples(tmp_path):
    schema = "CREATE TABLE t (twenty INTEGER, more INTEGER);"
    rows = [(i % 20, i) for i in range(21)]
    first = make_db(tmp_path / "a.sqlite", schema, [("INSERT INTO t VALUES (?, ?)", rows)])
    second = make_db(tmp_path / "b.sqlite", schema, [("INSERT INTO t VALUES (?, ?)", rows[::-1])])
    text = layout(first, True)
    assert "-- values: " + ", ".join(map(str, range(20))) + "\n" in text
    examples = text.split("-- e.g. ")[1].split("\n")[0].split(", ")
    assert len(examples) == 3 and examples != ["0", "1", "2"]
    assert layout(second, True) == text


def test_hostile_names_and_values_stay_valid_sql(tmp_path):
    values = ["O'Brien", "-- no", "a\nDROP TABLE x;", "semi;colon", 'say "hi"', "x" * 50, "nul\0byte", "r\rn", "*/"]
    db = make_db(
        tmp_path / "odd.sqlite",
        """
        CREATE TABLE "order" ("group" TEXT, "a b" , "x--y" TEXT, "semi;col" REAL, "q""uote" TEXT, "new
line" INT, "current_date" TEXT, "1st" BLOB);
        """,
        [('INSERT INTO "order" ("group", "1st") VALUES (?, ?)', [(v, b"\x00\xff" * 30) for v in values])],
    )
    for with_values in (False, True):
        text = layout(db, with_values)
        with closing(sqlite3.connect(":memory:")) as con:
            con.executescript(text)
            names = [r[1] for r in con.execute('PRAGMA table_info("order")')]
        assert names == ["group", "a b", "x--y", "semi;col", 'q"uote', "new\nline", "current_date", "1st"]
    assert "'O''Brien'" in text
    assert "'a\\nDROP TABLE x;'" in text
    assert "'" + "x" * 40 + "'..." in text
    assert '  "a b", -- empty\n' in text
    assert "X'00FF" in text


def test_composite_keys_and_links_that_point_nowhere(tmp_path):
    db = make_db(
        tmp_path / "links.sqlite",
        """
        CREATE TABLE child (a INT, b INT, gone INT, bad INT, up INT,
            FOREIGN KEY (a, b) REFERENCES PARENT, FOREIGN KEY (gone) REFERENCES missing (id),
            FOREIGN KEY (bad) REFERENCES parent (nope), FOREIGN KEY (up) REFERENCES single);
        CREATE TABLE parent (x INT, y INT, PRIMARY KEY (y, x));
        CREATE TABLE single (k INT PRIMARY KEY);
        """,
        [("INSERT INTO parent VALUES (?, ?)", [(1, 2)])],
    )
    text = layout(db, True)
    assert "  PRIMARY KEY (y, x)\n" in text
    assert "  FOREIGN KEY (a, b) REFERENCES parent (y, x),\n  FOREIGN KEY (up) REFERENCES single (k)\n);" in text
    assert "missing" not in text and "nope" not in text
    assert "  x INT,\n  y INT,\n" in text  # key columns get no values
    assert run(text) == ["parent", "single", "child"]
    for key in [("child", "a"), ("child", "gone"), ("parent", "x"), ("single", "k")]:
        with pytest.raises(ValueError, match="it is a key"):
            layout(db, False, [key])


def test_cycles_end_and_parents_still_come_first(tmp_path):
    db = make_db(
        tmp_path / "cycle.sqlite",
        """
        CREATE TABLE leaf (a INT REFERENCES one (id));
        CREATE TABLE one (id INTEGER PRIMARY KEY, two INT REFERENCES two (id), self INT REFERENCES one (id));
        CREATE TABLE two (id INTEGER PRIMARY KEY, one INT REFERENCES one (id));
        """,
    )
    assert run(layout(db, True)) == ["one", "leaf", "two"]


def test_hidden_columns_and_their_values_are_dropped(shop):
    text = layout(shop, True, [("orders", "status")])
    assert "status" not in text and "'open'" not in text
    with pytest.raises(ValueError, match="no such column"):
        layout(shop, True, [("orders", "nope")])
    with pytest.raises(ValueError, match="it is a key"):
        layout(shop, True, [("customers", "id")])


def test_main_writes_both_layouts(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "OUT", tmp_path)
    assert layouts.main() == 1
    (tmp_path / "atis__atis").mkdir()
    db = make_db(common.copy_path("atis__atis", 0), "CREATE TABLE t (c TEXT); INSERT INTO t VALUES ('é');")
    assert layouts.main() == 0
    for values in (False, True):
        assert common.layout_path("atis__atis", values).read_text(encoding="utf-8") == layout(db, values)
