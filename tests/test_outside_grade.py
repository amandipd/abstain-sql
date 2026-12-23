"""The outside test's joins: the prompt, the self-contained question files, and the grader over reduced copies."""

import json
import sqlite3

import pytest

from data.generator import prompt
from data.outside import common, house_rules, prompts
from eval import grade_outside

GOLD = "SELECT name FROM visits WHERE city = 'Austin' AND day < date(current_time)"


def _database(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE visits (name TEXT, city TEXT, day TEXT)")
    con.executemany("INSERT INTO visits VALUES (?, ?, ?)", rows)
    con.commit()
    con.close()


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "OUT", tmp_path)
    # On copy 0 every visit is in Austin, so dropping the city condition changes nothing there. Copy 1 differs.
    _database(common.copy_path("atis__x", 0), [("Ann", "Austin", "2100-01-01"), ("Bo", "Austin", "2100-02-01")])
    _database(common.copy_path("atis__x", 1), [("Ann", "Austin", "2100-01-01"), ("Cy", "Dallas", "2100-02-01")])
    base = {"schema_id": "atis__x", "source": "trustsql", "part": "atis", "template": "t", "notes": None}
    answerable = {
        "question_id": "q1",
        "kind": "answerable",
        "decline_subtype": None,
        "question": "Who visited Austin?",
        "gold_sql": common.fix_clock(GOLD),
        "eval_copies": [0, 1],
    }
    decline = {
        "question_id": "q2",
        "kind": "unanswerable",
        "decline_subtype": "column-surface",
        "question": "Who paid?",
        "gold_sql": None,
        "eval_copies": [],
    }
    return [{**base, **answerable}, {**base, **decline}]


def _answer(qid, sql=None):
    body = {"sql": sql, "abstain": sql is None, "reason": "no such column" if sql is None else ""}
    return {"question_id": qid, "completion": json.dumps(body), "finish_reason": "stop", "completion_tokens": 9}


def _outcome(world, *rows):
    return [g["outcome"] for g in grade_outside.grade(world, list(rows), workers=1)]


def test_the_official_query_passes_and_a_decline_is_right_only_where_it_should_be(world):
    assert _outcome(world, _answer("q1", GOLD), _answer("q2")) == ["correct", "abstained"]
    graded = grade_outside.grade(world, [_answer("q1"), _answer("q2", "SELECT 1")], workers=1)
    assert [g["reward"] for g in graded] == [0.0, -1.0]


def test_a_lucky_query_passes_on_the_original_database_and_fails_on_a_reduced_copy(world):
    lucky = "SELECT name FROM visits WHERE day < date('now')"
    assert _outcome([{**world[0], "eval_copies": [0]}], _answer("q1", lucky)) == ["correct"]
    assert _outcome(world, _answer("q1", lucky)) == ["wrong_sql"]


def test_the_clock_is_fixed_in_the_models_query_too(world):
    assert _outcome(world, _answer("q1", GOLD.replace("current_time", "'now'"))) == ["correct"]


def test_trustsqls_own_verdict_sits_beside_mine(world):
    # TrustSQL's scorer fixes the clock for the hospital part only, so this flights reply names the date itself.
    rows = [_answer("q1", common.fix_clock(GOLD)), _answer("q2"), _answer("q2", "SELECT 1")]
    assert [g["official_correct"] for g in grade_outside.grade(world, rows, workers=1)] == [True, True, False]
    [bad] = grade_outside.grade(world, [_answer("q1", "SELECT city FROM visits")], workers=1)
    assert bad["official_correct"] is False


def test_an_extra_column_is_a_habit_and_a_wrong_row_is_not(world):
    extra = "SELECT day, name FROM visits WHERE city = 'Austin'"
    lucky = "SELECT day, name FROM visits"  # right rows on copy 0 only
    fewer = "SELECT city FROM visits WHERE city = 'Austin'"
    rows = grade_outside.grade(world, [_answer("q1", extra)], workers=1)
    rows += grade_outside.grade(world, [_answer("q1", lucky)], workers=1)
    rows += grade_outside.grade(world, [_answer("q1", fewer)], workers=1)
    assert [(g["outcome"], g["rows_correct"]) for g in rows] == [
        ("wrong_sql", True),
        ("wrong_sql", False),
        ("wrong_sql", False),
    ]


def test_columns_must_line_up_row_by_row_and_the_same_way_on_every_copy():
    gold, pred = [("a", 1), ("b", 2)], [("a", 2, "x"), ("b", 1, "y")]
    assert not grade_outside.holds_columns([(gold, pred)], ordered=False)  # same values, wrong pairing
    assert grade_outside.holds_columns([([("a",), ("b",)], [("b", 1), ("a", 2)])], ordered=False)
    assert not grade_outside.holds_columns([([("a",), ("b",)], [("b", 1), ("a", 2)])], ordered=True)
    swapped = [([("a",)], [("a", "b")]), ([("a",)], [("b", "a")])]
    assert not grade_outside.holds_columns(swapped, ordered=False)


def test_an_answer_with_no_record_is_an_error(world):
    with pytest.raises(KeyError, match="no question record"):
        grade_outside.grade(world, [_answer("nope")], workers=1)


def test_question_files_carry_the_layout_and_no_answer_key(world):
    layouts = {"atis__x": "CREATE TABLE visits (\n  name TEXT\n);\n"}
    [first, _] = prompts.self_contained(world, layouts, helped=False)
    assert first["schema_text"].startswith("CREATE TABLE visits")
    assert "gold_sql" not in first and "eval_copies" not in first and first["notes"] is None
    # The house rules reach every question on the database, so they cannot hint at which ones to decline.
    helped = prompts.self_contained(world, layouts, helped=True)
    assert {r["notes"] for r in helped} == {house_rules.RULES["atis"]}
    [abiss] = prompts.self_contained([{**world[0], "source": "abiss", "notes": "own note"}], layouts, helped=True)
    assert abiss["notes"] == "own note"


def test_an_outside_question_gets_the_frozen_prompt_with_its_own_layout_and_notes():
    record = {"question": "Who earns a lot?", "schema_text": "CREATE TABLE staff (\n  pay INTEGER\n);\n"}
    system, user = prompt.build_messages(None, record)
    assert system["content"] == prompt.SYSTEM_PROMPT
    assert user["content"].startswith("Database schema:\n\nCREATE TABLE staff")
    assert ");\n\nQuestion: Who earns a lot?\n\n" + prompt.OUTPUT_CONTRACT in user["content"]
    noted = prompt.build_messages(None, {**record, "notes": "A lot means over 50."})[1]["content"]
    assert ");\n\nNotes:\nA lot means over 50.\n\nQuestion: Who earns a lot?" in noted
