"""Copies 6 to 20 (data/generator/eval_copies.py): the filler's own recipe, and only well-defined copies grade."""

import json
import random
import sqlite3

import pytest

from data.generator import build, eval_copies, fill
from data.generator.copies import question_paths


@pytest.fixture(scope="module")
def small_build(tmp_path_factory):
    root = tmp_path_factory.mktemp("build")
    build.build(root, families=["finance"], per_topic=1, copies=5, seed=0, target=12, workers=2, grading_copies=8)
    records = [json.loads(line) for line in (root / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    return root, records


def _rows(path):
    con = sqlite3.connect(path)
    try:
        tables = [t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return {t: con.execute(f"SELECT * FROM {t}").fetchall() for t in tables}
    finally:
        con.close()


def test_extra_copies_follow_the_fillers_own_seed_recipe(small_build):
    """Copy 7 holds exactly the rows `fill --copies 8` would give it; copies 1 to 5 are untouched."""
    root, records = small_build
    folder = root / records[0]["schema_id"]
    schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    expected = fill.fill_copy(schema, random.Random(f"0:{schema['schema_id']}:copy7"))
    assert _rows(folder / "copy_7.sqlite") == {t: rows for t, rows in expected.items()}
    assert not (folder / "copy_9.sqlite").exists()
    first = fill.fill_copy(schema, random.Random(f"0:{schema['schema_id']}:copy1"))
    assert _rows(folder / "copy_1.sqlite") == {t: rows for t, rows in first.items()}


def test_answerable_questions_grade_on_copies_1_to_5_plus_well_defined_extras(small_build):
    root, records = small_build
    for r in records:
        if r["kind"] != "answerable":
            assert r["eval_copies"] is None
            continue
        assert r["eval_copies"][:5] == [1, 2, 3, 4, 5]
        assert all(6 <= k <= 8 for k in r["eval_copies"][5:])
        assert question_paths(root, r, "train") == [root / r["schema_id"] / f"copy_{k}.sqlite" for k in range(1, 6)]
        assert [p.name for p in question_paths(root, r, "eval")] == [f"copy_{k}.sqlite" for k in r["eval_copies"]]


def test_question_paths_refuses_bad_requests(small_build):
    root, records = small_build
    decline = next(r for r in records if r["kind"] != "answerable")
    with pytest.raises(ValueError):
        question_paths(root, decline, "eval")
    with pytest.raises(ValueError):
        question_paths(root, records[0], "grading")


def _db(path, rows):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE depots (depot_id INTEGER PRIMARY KEY, name TEXT, trucks INTEGER)")
    con.executemany("INSERT INTO depots VALUES (?, ?, ?)", rows)
    con.commit()
    con.close()


SCHEMA = {
    "tables": [
        {
            "name": "depots",
            "columns": [
                {"name": "depot_id", "role": "id"},
                {"name": "name", "role": "entity_name"},
                {"name": "trucks", "role": "number"},
            ],
        }
    ]
}
CLEAN = [(1, "North", 5), (2, "South", 9), (3, "East", 2)]


@pytest.mark.parametrize(
    ("sql", "counts", "copy_6", "usable"),
    [
        # a clean extra copy is kept
        ("SELECT name FROM depots ORDER BY trucks DESC LIMIT 1", [1] * 5, CLEAN, True),
        # a tie for the most trucks makes the top-1 answer arbitrary
        ("SELECT name FROM depots ORDER BY trucks DESC LIMIT 1", [1] * 5, [(1, "North", 9), (2, "South", 9)], False),
        # top 2 needs 2 rows
        ("SELECT name FROM depots ORDER BY trucks DESC LIMIT 2", [2] * 5, [(1, "North", 9)], False),
        # a single-row question that returns 2 rows on this copy
        (
            "SELECT name FROM depots WHERE trucks = (SELECT MAX(trucks) FROM depots)",
            [1] * 5,
            [(1, "A", 9), (2, "B", 9)],
            False,
        ),
        # an empty answer
        ("SELECT name FROM depots WHERE trucks > 4", [2] * 5, [(1, "North", 1)], False),
        # a reported name that is not unique on this copy
        ("SELECT name FROM depots WHERE trucks > 4", [2] * 5, [(1, "North", 5), (2, "North", 9)], False),
    ],
)
def test_usable_copies_drops_a_copy_where_the_gold_is_ill_defined(tmp_path, sql, counts, copy_6, usable):
    _db(tmp_path / "copy_6.sqlite", copy_6)
    record = {"gold_sql": sql, "gold_row_counts": counts}
    kept = eval_copies.usable_copies(record, SCHEMA, tmp_path, eval_copies=6)
    assert kept == ([1, 2, 3, 4, 5, 6] if usable else [1, 2, 3, 4, 5])
