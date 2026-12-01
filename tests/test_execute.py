"""The sandboxed query runner (plan step 2.1) keeps every rule its docstring states."""

import pickle
import sqlite3

import pytest

from checker import execute
from checker.execute import ERROR, OK, REFUSED, TIMEOUT, Result, run_on_copies, run_query

PEOPLE = 1_000
ORDERS = 2_000


def _build(path, people=PEOPLE, orders=ORDERS):
    """A small database: people, and orders that point at them."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT, city TEXT, age INTEGER)")
    con.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, person_id INTEGER REFERENCES people(id), amount REAL)")
    cities = ["Austin", "Boston", "Chicago", "Denver"]
    con.executemany(
        "INSERT INTO people VALUES (?, ?, ?, ?)",
        [(i, f"person {i}", cities[i % 4], 18 + i % 60) for i in range(1, people + 1)],
    )
    con.executemany(
        "INSERT INTO orders VALUES (?, ?, ?)",
        [(i, 1 + i * 7 % people, round(i * 3.7 % 100, 2)) for i in range(1, orders + 1)],
    )
    con.commit()
    con.close()
    return path


def _ask(path, sql):
    """The answer from an ordinary connection, to check the runner against."""
    con = sqlite3.connect(path)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


@pytest.fixture
def db(tmp_path):
    return _build(tmp_path / "copy_1.sqlite")


@pytest.fixture
def copies(tmp_path):
    """5 copies of one design, each with a different number of people."""
    return [_build(tmp_path / f"copy_{k}.sqlite", people=100 * k, orders=50) for k in range(1, 6)]


# Normal queries run


def test_select_returns_rows(db):
    r = run_query(db, "SELECT name, city FROM people WHERE id <= 3 ORDER BY id")
    assert r.status == OK
    assert r.rows == [("person 1", "Boston"), ("person 2", "Chicago"), ("person 3", "Denver")]
    assert r.error is None and r.truncated is False and r.elapsed_s > 0


def test_with_query(db):
    sql = (
        "WITH totals AS (SELECT person_id, SUM(amount) AS total FROM orders GROUP BY person_id) "
        "SELECT city, COUNT(*) FROM totals JOIN people ON people.id = totals.person_id "
        "WHERE total > 100 GROUP BY city ORDER BY city"
    )
    r = run_query(db, sql)
    assert r.status == OK
    assert r.rows == _ask(db, sql) and r.rows


def test_subquery(db):
    sql = (
        "SELECT COUNT(*) FROM people "
        "WHERE id IN (SELECT person_id FROM orders WHERE amount > (SELECT AVG(amount) FROM orders))"
    )
    r = run_query(db, sql)
    assert r.status == OK
    assert r.rows == _ask(db, sql) and r.rows[0][0] > 0


@pytest.mark.parametrize(
    "sql",
    [
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5) SELECT n FROM r",
        "-- a comment first\n/* and a block comment */ SELECT 1",
        "SELECT 1;",
        "select 1",
        "SELECT SUM(age) OVER (ORDER BY id) FROM people LIMIT 1",
        "SELECT date('now'), upper('a'), json_extract('{\"a\": 1}', '$.a')",
        "SELECT name FROM sqlite_master",
    ],
)
def test_other_read_queries_run(db, sql):
    assert run_query(db, sql).status == OK


def test_path_with_spaces_and_uri_characters(tmp_path):
    folder = tmp_path / "a folder #1 %20"
    folder.mkdir()
    db = _build(folder / "copy_1.sqlite")
    r = run_query(db, "SELECT COUNT(*) FROM people")
    assert r.status == OK and r.rows == [(PEOPLE,)]


# Anything but a single read query is refused before it runs

WRITES = [
    "INSERT INTO people VALUES (9999, 'x', 'y', 1)",
    "UPDATE people SET age = 0",
    "DELETE FROM people",
    "REPLACE INTO people VALUES (1, 'x', 'y', 1)",
    "WITH a AS (SELECT 1) DELETE FROM people",
    "WITH a AS (SELECT 1) UPDATE people SET age = 0",
    "WITH a AS (SELECT 1) INSERT INTO people SELECT 9999, 'x', 'y', 1 FROM a",
]
DDL = [
    "CREATE TABLE x (a)",
    "CREATE TABLE x AS SELECT * FROM people",
    "DROP TABLE people",
    "ALTER TABLE people ADD COLUMN z",
    "CREATE INDEX i ON people (age)",
    "CREATE VIEW v AS SELECT 1",
    "CREATE TRIGGER t AFTER INSERT ON people BEGIN SELECT 1; END",
    "CREATE VIRTUAL TABLE v USING json_each('[1]')",
]
TEMP = [
    "CREATE TEMP TABLE x AS SELECT * FROM people",
    "CREATE TEMPORARY TABLE x (a)",
    "CREATE TEMP VIEW v AS SELECT 1",
]
PRAGMA = [
    "PRAGMA journal_mode = WAL",
    "PRAGMA table_info(people)",
    "SELECT * FROM pragma_table_info('people')",
]
ATTACH = [
    "ATTACH DATABASE 'other.sqlite' AS other",
    "DETACH DATABASE main",
]
MULTIPLE = [
    "SELECT 1; DROP TABLE people",
    "SELECT 1; SELECT 2",
    "SELECT name FROM people; DELETE FROM people",
    "SELECT 1;;",
]
OTHER = [
    "VACUUM",
    "VACUUM INTO 'copy.sqlite'",
    "BEGIN",
    "ANALYZE",
    "REINDEX",
    "EXPLAIN SELECT 1",
    "VALUES (1)",
    "SELECT load_extension('evil')",
    "SELEC * FROM people",  # a typo in the first word is refused, not run
    "",
    "   -- only a comment",
]


@pytest.mark.parametrize("sql", WRITES + DDL + TEMP + PRAGMA + ATTACH + MULTIPLE + OTHER)
def test_refused(db, sql):
    r = run_query(db, sql)
    assert r.status == REFUSED, r
    assert r.rows == [] and r.error


def test_refusal_names_what_it_refused(db):
    assert run_query(db, "WITH a AS (SELECT 1) DELETE FROM people").error == "not a read: DELETE people"
    assert run_query(db, "SELECT 1; SELECT 2").error == "more than 1 statement"
    assert "DROP" in run_query(db, "DROP TABLE people").error


def test_authorizer_allows_only_the_4_read_actions():
    """Every action SQLite can ask about is denied except select, read, function and recursion."""
    assert len(execute._ACTION_NAMES) == 33
    for action, name in execute._ACTION_NAMES.items():
        assert execute.is_read_action(action, "upper") == (name in {"SELECT", "READ", "FUNCTION", "RECURSIVE"}), name
    assert not execute.is_read_action(sqlite3.SQLITE_FUNCTION, "load_extension")
    assert not execute.is_read_action(sqlite3.SQLITE_FUNCTION, "LOAD_EXTENSION")


def test_file_is_byte_identical_after_write_attempts(tmp_path, db):
    before = db.read_bytes()
    files_before = sorted(p.name for p in tmp_path.iterdir())
    other = tmp_path / "attached.sqlite"
    attempts = (
        WRITES
        + DDL
        + TEMP
        + PRAGMA
        + MULTIPLE
        + [
            f"ATTACH DATABASE '{other.as_posix()}' AS other",
            f"VACUUM INTO '{(tmp_path / 'vacuumed.sqlite').as_posix()}'",
            "VACUUM",
        ]
    )
    for sql in attempts:
        assert run_query(db, sql).status == REFUSED, sql
    assert db.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == files_before  # no journal, attached or vacuumed file


def test_vacuum_into_is_stopped_even_past_the_first_word_check(monkeypatch, tmp_path, db):
    """VACUUM INTO writes a new file even from a read-only connection; the authorizer and attach limit stop it."""
    target = tmp_path / "vacuumed.sqlite"
    sql = f"VACUUM INTO '{target.as_posix()}'"
    monkeypatch.setattr(execute, "FIRST_WORDS", ("SELECT", "WITH", "VACUUM"))
    assert run_query(db, sql).status == REFUSED  # the authorizer denies the ATTACH that VACUUM INTO runs
    monkeypatch.setattr(execute, "is_read_action", lambda action, arg2=None: True)
    r = run_query(db, sql)
    assert r.status == ERROR and "attached" in r.error  # the connection may attach 0 databases
    assert not target.exists()


def test_read_only_open_alone_blocks_writes(monkeypatch, tmp_path, db):
    """With the authorizer switched off, mode=ro still keeps the file unchanged."""
    monkeypatch.setattr(execute, "is_read_action", lambda action, arg2=None: True)
    before = db.read_bytes()
    for sql in WRITES[4:]:  # the WITH ... writes pass the first-word check
        r = run_query(db, sql)
        assert r.status == ERROR and "readonly" in r.error, r
    assert db.read_bytes() == before


# The time limit


def test_cross_join_times_out_near_the_limit(db):
    r = run_query(db, "SELECT COUNT(*) FROM people a, people b, people c, people d")  # 10^12 rows
    assert r.status == TIMEOUT and r.rows == []
    # The margin is 1 s, not less, so a slow shared machine (GitHub's CI runners) does not fail the test.
    assert execute.DEFAULT_TIMEOUT_S <= r.elapsed_s < execute.DEFAULT_TIMEOUT_S + 1.0


def test_recursive_cte_times_out(db):
    sql = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT MAX(n) FROM r"
    r = run_query(db, sql, timeout_s=2.0)
    assert r.status == TIMEOUT
    assert 2.0 <= r.elapsed_s < 3.0


def test_sorting_a_cross_join_times_out(db):
    r = run_query(db, "SELECT a.id FROM people a, people b, people c ORDER BY random()", timeout_s=2.0)
    assert r.status == TIMEOUT
    assert r.elapsed_s < 3.0


# Malformed SQL is an error, not a crash


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM",
        "SELECT FROM WHERE",
        "SELECT * FROM no_such_table",
        "SELECT no_such_column FROM people",
        "SELECT (1",
        "SELECT 'unclosed",
        "SELECT 1\x00",
        "WITH x AS SELECT 1",
        "SELECT CAST(x'ff' AS TEXT)",
        "SELECT randomblob(20000000)",  # one value over the 10 MB cap
    ],
)
def test_malformed_sql_is_an_error(db, sql):
    r = run_query(db, sql)
    assert r.status == ERROR, r
    assert r.rows == [] and r.error


def test_not_text_is_an_error(db):
    assert run_query(db, None).status == ERROR


def test_missing_file_is_an_error_and_is_not_created(tmp_path):
    missing = tmp_path / "missing.sqlite"
    assert run_query(missing, "SELECT 1").status == ERROR
    assert not missing.exists()


# The row cap


def test_row_cap_truncates(db):
    r = run_query(db, "SELECT id FROM people ORDER BY id", max_rows=100)
    assert r.status == OK and r.truncated
    assert r.rows == [(i,) for i in range(1, 101)]


def test_exactly_the_cap_is_not_truncated(db):
    r = run_query(db, "SELECT id FROM people", max_rows=PEOPLE)
    assert r.status == OK and not r.truncated and len(r.rows) == PEOPLE


def test_default_cap_stops_an_endless_stream(db):
    r = run_query(db, "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT n FROM r")
    assert r.status == OK and r.truncated
    assert len(r.rows) == execute.DEFAULT_MAX_ROWS == 10_000


def test_bad_arguments_raise(db):
    with pytest.raises(ValueError):
        run_query(db, "SELECT 1", timeout_s=0)
    with pytest.raises(ValueError):
        run_query(db, "SELECT 1", max_rows=0)


# The per-copy helper


def test_run_on_copies_returns_one_result_per_copy(copies):
    results = run_on_copies(copies, "SELECT COUNT(*) FROM people")
    assert len(results) == 5
    assert [r.status for r in results] == [OK] * 5
    assert [r.rows for r in results] == [[(100 * k,)] for k in range(1, 6)]


def test_run_on_copies_refuses_on_every_copy(copies):
    results = run_on_copies(copies, "DROP TABLE people")
    assert [r.status for r in results] == [REFUSED] * 5


def test_result_survives_a_trip_between_processes(db):
    r = run_query(db, "SELECT id, name FROM people LIMIT 2")
    assert pickle.loads(pickle.dumps(r)) == r
    assert isinstance(r, Result)
