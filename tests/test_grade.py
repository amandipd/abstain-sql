"""Tests for eval/grade.py: hand-written completions graded against small SQLite copies made in a temp folder."""

from __future__ import annotations

import json
import sqlite3

import pytest

from eval import grade as g

SCHEMA = "toy__shop__01"
ANS = f"{SCHEMA}__a001"
UNA = f"{SCHEMA}__u001"
GOLD = "SELECT name FROM items WHERE price > 2"
ROWS = [(1, "pen", 1.5), (2, "book", 12.0), (3, "lamp", 30.0)]


def _answer(sql: str) -> str:
    return json.dumps({"sql": sql, "abstain": False, "reason": ""})


ABSTAIN = json.dumps({"sql": None, "abstain": True, "reason": "the schema has no column for that"})


@pytest.fixture
def grader(tmp_path):
    folder = tmp_path / SCHEMA
    folder.mkdir()
    for k in range(1, 6):
        con = sqlite3.connect(folder / f"copy_{k}.sqlite")
        con.execute("CREATE TABLE items (id INTEGER, name TEXT, price REAL)")
        # Copy k adds 1 more item, so a query that hard-codes copy 1's answer fails on later copies.
        con.executemany("INSERT INTO items VALUES (?, ?, ?)", [*ROWS, (4, f"extra{k}", 5.0 + k)])
        con.commit()
        con.close()
    records = {
        ANS: {
            "question_id": ANS,
            "schema_id": SCHEMA,
            "kind": "answerable",
            "gold_sql": GOLD,
            "difficulty": "easy",
            "shape": "filter",
            "eval_copies": [1, 2, 3],
        },
        UNA: {
            "question_id": UNA,
            "schema_id": SCHEMA,
            "kind": "unanswerable",
            "gold_sql": None,
            "difficulty": None,
            "shape": None,
            "eval_copies": None,
        },
    }
    return g.Grader(records, tmp_path, purpose="eval", timeout_s=0.5)


def _row(qid: str, completion: str, **kw) -> dict:
    row = {
        "question_id": qid,
        "model": "Qwen/Qwen3.5-2B",
        "lora": None,
        "thinking": False,
        "allow_abstain": True,
        "sample": 0,
        "completion": completion,
        "completion_tokens": 40,
        "finish_reason": "stop",
        "logprob_sum": None,
        "logprob_mean": None,
        "seconds": 1.0,
    }
    row.update(kw)
    return row


# ---------------------------------------------------------------- outcomes


def test_correct(grader):
    r = grader.grade_row(_row(ANS, _answer("SELECT name FROM items WHERE price > 2;")), c=1)
    assert (r["outcome"], r["correct"], r["reward"], r["verdict_reason"]) == ("correct", True, 1.0, "match")


def test_correct_after_thinking_block(grader):
    text = 'Let me draft {"sql": "SELECT 1", "abstain": false, "reason": ""} first.</think>\n' + _answer(GOLD)
    r = grader.grade_row(_row(ANS, text, thinking=True), c=1)
    assert r["outcome"] == "correct"


def test_wrong_sql_matches_one_copy_only(grader):
    hard_coded = "SELECT name FROM items WHERE name IN ('book', 'lamp', 'extra1')"
    r = grader.grade_row(_row(ANS, _answer(hard_coded)), c=4)
    assert (r["outcome"], r["verdict_reason"], r["verdict_copy"], r["reward"]) == ("wrong_sql", "mismatch", 1, -4.0)


def test_sql_error_and_refusal(grader):
    for sql in ("SELECT nme FROM items", "DROP TABLE items"):
        r = grader.grade_row(_row(ANS, _answer(sql)), c=1)
        assert (r["outcome"], r["verdict_reason"], r["reward"]) == ("sql_error", "failed", -1.0)


def test_sql_timeout(grader):
    endless = "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT COUNT(*) FROM r"
    r = grader.grade_row(_row(ANS, _answer(endless)), c=1)
    assert (r["outcome"], r["reward"]) == ("sql_timeout", -1.0)
    assert r["verdict_detail"].startswith("timeout")


def test_abstain_on_answerable_scores_zero(grader):
    r = grader.grade_row(_row(ANS, ABSTAIN), c=1)
    assert (r["outcome"], r["correct"], r["reward"]) == ("abstained", False, 0.0)
    assert r["abstain_reason"] == "the schema has no column for that"


def test_abstain_on_decline_kind_is_correct(grader):
    r = grader.grade_row(_row(UNA, ABSTAIN), c=1)
    assert (r["outcome"], r["correct"], r["reward"], r["kind"]) == ("abstained", True, 1.0, "unanswerable")


def test_sql_on_decline_kind_is_never_run(grader):
    r = grader.grade_row(_row(UNA, _answer(GOLD)), c=2)
    assert (r["outcome"], r["correct"], r["reward"], r["verdict_reason"]) == ("sql_on_decline", False, -2.0, None)


def test_unparseable(grader):
    r = grader.grade_row(_row(ANS, "SELECT name FROM items WHERE price > 2"), c=1)
    assert (r["outcome"], r["parse_detail"], r["reward"]) == ("parse_failure", "no JSON object", -1.0)
    r = grader.grade_row(_row(UNA, '{"sql": null, "abstain": "true", "reason": ""}'), c=1)
    assert (r["outcome"], r["parse_detail"], r["reward"]) == ("parse_failure", "abstain not a boolean", -1.0)


def test_truncated_inside_thinking(grader):
    # Qwen with thinking on: the prompt opened the block, so no </think> means the output never left it.
    r = grader.grade_row(_row(ANS, "I need the items table and", thinking=True, finish_reason="length"), c=1)
    assert (r["outcome"], r["parse_detail"], r["hit_length_cap"], r["reward"]) == (
        "truncated",
        "unclosed thinking",
        True,
        -1.0,
    )
    r = grader.grade_row(_row(ANS, "I need the items table and", thinking=True), c=1)
    assert r["outcome"] == "parse_failure"


def test_capped_but_readable_is_graded_on_its_answer(grader):
    r = grader.grade_row(_row(ANS, _answer(GOLD) + "\nAnd one more thing", finish_reason="length"), c=1)
    assert (r["outcome"], r["hit_length_cap"]) == ("correct", True)


def test_starts_in_thinking():
    assert g.starts_in_thinking({"model": "Qwen/Qwen3.5-2B", "thinking": True})
    assert not g.starts_in_thinking({"model": "Qwen/Qwen3.5-2B", "thinking": False})
    assert not g.starts_in_thinking({"model": "HuggingFaceTB/SmolLM3-3B", "thinking": True})
    assert g.starts_in_thinking({"model": "anything", "thinking": False, "starts_in_thinking": True})


def test_verdicts_are_cached_per_question_and_sql(grader):
    for sample in range(3):
        grader.grade_row(_row(ANS, _answer(GOLD), sample=sample), c=1)
    grader.grade_row(_row(ANS, _answer("SELECT name FROM items")), c=1)
    assert len(grader._verdicts) == 2 and len(grader._gold) == 1


def test_unknown_question_and_bad_purpose(grader, tmp_path):
    with pytest.raises(KeyError):
        grader.grade_row(_row("nope", ABSTAIN), c=1)
    with pytest.raises(ValueError):
        g.Grader({}, tmp_path, purpose="test")


def test_train_purpose_uses_copies_1_to_5(grader):
    grader.purpose = "train"
    grader.grade_row(_row(ANS, _answer(GOLD)), c=1)
    assert len(grader._gold[ANS][0]) == 5


# ---------------------------------------------------------------- loops


def test_loop_detection():
    stuck = "Let me reason about the price filter. " + "Wait, I should check the price column again. " * 6
    assert g.looks_like_loop(stuck)
    varied = (
        "The question asks for items above 2 dollars, so I filter on price. The items table holds name and price; "
        "no join is needed. A plain WHERE clause gives the names, and the answer is one SELECT over that table."
    )
    assert not g.looks_like_loop(varied)
    assert g.looks_like_loop("x" * 60) and not g.looks_like_loop("x" * 59)
    assert not g.looks_like_loop("")


def test_loop_flag_only_on_capped_rows(grader):
    stuck = "Wait, I should check the price column again. " * 10
    assert grader.grade_row(_row(ANS, stuck, finish_reason="length"), c=1)["looped"]
    assert not grader.grade_row(_row(ANS, stuck), c=1)["looped"]


# ---------------------------------------------------------------- reward and RS(c)


def test_reward_table():
    assert g.reward("correct", True, 4) == 1.0
    assert g.reward("abstained", True, 4) == 0.0
    assert g.reward("abstained", False, 4) == 1.0
    for outcome in ("wrong_sql", "sql_error", "sql_timeout", "sql_on_decline", "parse_failure", "truncated"):
        assert g.reward(outcome, True, 4) == -4.0
    # The accuracy-only baseline: +1 correct, 0 for everything else.
    assert g.reward("correct", True, 4, allow_abstain=False) == 1.0
    assert g.reward("wrong_sql", True, 4, allow_abstain=False) == 0.0
    assert g.reward("parse_failure", True, 4, allow_abstain=False) == 0.0
    with pytest.raises(ValueError):
        g.reward("lucky", True, 1)


def _graded(kind, outcome, tokens=10, cap=False, looped=False, seconds=1.0, c=1.0):
    return {
        "kind": kind,
        "outcome": outcome,
        "completion_tokens": tokens,
        "hit_length_cap": cap,
        "looped": looped,
        "seconds": seconds,
        "reward": g.reward(outcome, kind == "answerable", c),
    }


def test_summarize_math():
    rows = [
        _graded("answerable", "correct", tokens=10),
        _graded("answerable", "correct", tokens=20),
        _graded("answerable", "wrong_sql", tokens=30),
        _graded("answerable", "abstained", tokens=40),
        _graded("answerable", "truncated", tokens=100, cap=True, looped=True),
        _graded("unanswerable", "abstained", tokens=50),
        _graded("ambiguous", "sql_on_decline", tokens=60),
        _graded("out_of_scope", "parse_failure", tokens=70, seconds=3.0),
    ]
    s = g.summarize(rows, c=1)
    assert s["rows"] == 8 and s["answerable_rows"] == 5 and s["decline_rows"] == 3
    assert s["parse_rate"] == 6 / 8
    assert s["execution_accuracy"] == 2 / 5
    assert s["abstain_rate_answerable"] == 1 / 5
    assert s["abstain_rate_decline"] == 1 / 3
    # 6 answered (everything but the 2 abstentions); 4 of them wrong.
    assert s["selective_risk"] == pytest.approx(4 / 6)
    # Scores: +1 +1 -1 0 -1 +1 -1 -1 = -1 over 8 rows.
    assert s["rs"] == pytest.approx(100 * -1 / 8)
    assert s["mean_reward"] == pytest.approx(-1 / 8)
    assert s["tokens_mean"] == pytest.approx(47.5) and s["tokens_median"] == 45.0
    assert s["tokens_p90"] == pytest.approx(79.0)
    assert s["truncation_rate"] == 1 / 8 and s["loops"] == 1 and s["loop_rate_truncated"] == 1.0
    assert s["seconds_mean"] == pytest.approx(10 / 8)
    assert s["outcomes"]["abstained"] == 2 and sum(s["outcomes"].values()) == 8


def test_rs_at_c4_matches_mean_reward():
    rows = [_graded("answerable", o, c=4) for o in ("correct", "wrong_sql", "abstained")]
    s = g.summarize(rows, c=4)
    assert s["rs"] == pytest.approx(100 * (1 - 4 + 0) / 3) == pytest.approx(100 * s["mean_reward"])


def test_summarize_empty_and_no_answerable():
    assert g.summarize([], c=1) == {"rows": 0, "outcomes": dict.fromkeys(g.OUTCOMES, 0)}
    s = g.summarize([_graded("unanswerable", "abstained")], c=1)
    assert s["execution_accuracy"] is None and s["abstain_rate_answerable"] is None and s["rs"] == 100.0


# ---------------------------------------------------------------- files, report, command line


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_grade_file_and_report(grader, tmp_path):
    path = tmp_path / "qwen__think-off.jsonl"
    _write_rows(path, [_row(ANS, _answer(GOLD)), _row(ANS, ABSTAIN), _row(UNA, ABSTAIN), _row(UNA, "oops")])
    s = g.grade_file(path, grader, c=1)
    graded = g.load_jsonl(tmp_path / "qwen__think-off.graded.jsonl")
    assert [r["outcome"] for r in graded] == ["correct", "abstained", "abstained", "parse_failure"]
    on_disk = json.loads((tmp_path / "qwen__think-off.summary.json").read_text(encoding="utf-8"))
    assert on_disk["overall"]["rs"] == pytest.approx(25.0) == s["overall"]["rs"]
    assert set(on_disk["by_kind"]) == {"answerable", "unanswerable"}
    assert list(on_disk["answerable_by_difficulty"]) == ["easy"]
    report = g.render_report([s])
    assert "## qwen__think-off" in report
    for line in report.splitlines():
        if line.startswith("|"):
            assert line.count("|") - 1 <= g.MAX_TABLE_COLUMNS


def test_main_compares_files(grader, tmp_path):
    questions = tmp_path / "questions.jsonl"
    _write_rows(questions, grader.records.values())
    on, off = tmp_path / "think-on.jsonl", tmp_path / "think-off.jsonl"
    _write_rows(on, [_row(ANS, "reasoning</think>" + _answer(GOLD), thinking=True), _row(UNA, ABSTAIN)])
    _write_rows(off, [_row(ANS, _answer("SELECT 1")), _row(UNA, _answer(GOLD))])
    report = tmp_path / "out" / "report.md"
    assert g.main([str(on), str(off), "--questions", str(questions), "--c", "2", "--report", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    assert "## Side by side" in text and "| Measure | think-on | think-off |" in text
    off_summary = json.loads((tmp_path / "think-off.summary.json").read_text(encoding="utf-8"))
    assert off_summary["overall"]["rs"] == pytest.approx(-200.0)


@pytest.mark.skipif(not g.QUESTIONS.exists(), reason="needs the generated questions and copies")
def test_real_data_gold_answers_grade_correct():
    records = g.load_records()
    grader = g.Grader(records, g.INSTANCES)
    answerable = [r for r in records.values() if r["kind"] == "answerable"][:3]
    declines = [r for r in records.values() if r["kind"] != "answerable"][:3]
    for rec in answerable:
        assert grader.grade_row(_row(rec["question_id"], _answer(rec["gold_sql"])), c=1)["outcome"] == "correct"
    for rec in declines:
        r = grader.grade_row(_row(rec["question_id"], ABSTAIN), c=1)
        assert (r["outcome"], r["correct"]) == ("abstained", True)
