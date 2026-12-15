"""The hand-audit sampler draws the right number of rows, keeps rare outcomes, and writes a usable sheet.

Every row here is hand-made; nothing reads data/instances or a real training run.
"""

import json
from collections import Counter

import pytest

from train import audit_sample as A


def _answer(sql: str) -> str:
    return json.dumps({"sql": sql, "abstain": False, "reason": ""})


def _decline(reason: str) -> str:
    return json.dumps({"sql": None, "abstain": True, "reason": reason})


def _row(step, i, outcome, kind="answerable", completion=None, reward=1.0):
    return {
        "step": step,
        "question_id": f"q{step}_{i}",
        "kind": kind,
        "shape": "filter" if kind == "answerable" else None,
        "outcome": outcome,
        "reward": reward,
        "completion": completion if completion is not None else _answer("SELECT name FROM t WHERE x = 1"),
    }


def _log():
    """40 rows at each of steps 100, 200, 300: mostly correct, some wrong, and 1 rare truncated row at step 200."""
    rows = []
    for step in (100, 200, 300):
        for i in range(30):
            rows.append(_row(step, i, "correct"))
        for i in range(30, 38):
            rows.append(_row(step, i, "wrong_sql", reward=-1.0))
        rows.append(_row(step, 38, "abstained", kind="unanswerable", completion=_decline("no such column")))
        if step == 200:
            rows.append(_row(step, 39, "truncated", completion="SELECT name FROM", reward=-1.0))
        else:
            rows.append(_row(step, 39, "sql_error", completion=_answer("SELEC x"), reward=-1.0))
    return rows


# ---------------------------------------------------------------- load_rows


def test_load_rows_reads_the_log_and_names_a_row_missing_a_field(tmp_path):
    path = tmp_path / "completions.jsonl"
    path.write_text(json.dumps(_row(100, 0, "correct")) + "\n\n", encoding="utf-8")
    assert len(A.load_rows(path)) == 1
    bad = {k: v for k, v in _row(100, 1, "correct").items() if k != "outcome"}
    path.write_text(json.dumps(_row(100, 0, "correct")) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row 2 lacks outcome"):
        A.load_rows(path)


# ---------------------------------------------------------------- pick


def test_pick_draws_n_rows_split_evenly_across_steps():
    drawn = A.pick(_log(), [100, 200, 300], n=100, seed=0)
    assert len(drawn.sample) == 100
    assert drawn.quotas == {100: 34, 200: 33, 300: 33}
    assert Counter(r["step"] for r in drawn.sample) == {100: 34, 200: 33, 300: 33}
    assert len({id(r) for r in drawn.sample}) == 100
    assert len(drawn.steps_rows) == 120


def test_pick_is_the_same_for_the_same_seed_and_differs_for_another():
    log = _log()
    ids = lambda p: [r["question_id"] for r in p.sample]  # noqa: E731
    assert ids(A.pick(log, n=30, seed=7)) == ids(A.pick(log, n=30, seed=7))
    assert ids(A.pick(log, n=30, seed=7)) != ids(A.pick(log, n=30, seed=8))


def test_pick_keeps_every_outcome_at_a_step_even_a_rare_one():
    for seed in range(20):
        drawn = A.pick(_log(), [100, 200, 300], n=12, seed=seed)
        at_200 = {r["outcome"] for r in drawn.sample if r["step"] == 200}
        assert at_200 == {"correct", "wrong_sql", "abstained", "truncated"}


def test_pick_gives_short_shares_to_the_rarest_outcomes():
    drawn = A.pick(_log(), [200], n=2, seed=0)
    assert {r["outcome"] for r in drawn.sample} == {"truncated", "abstained"}


def test_pick_falls_back_to_the_nearest_logged_step():
    rows = [r for r in _log() if r["step"] != 300] + [_row(290, i, "correct") for i in range(5)]
    drawn = A.pick(rows, [100, 300], n=10, seed=0)
    assert drawn.used == {100: 100, 300: 290}
    assert Counter(r["step"] for r in drawn.sample) == {100: 5, 290: 5}
    assert A.nearest_step(250, [200, 300]) == 200  # a tie goes to the earlier step


def test_pick_hands_a_short_steps_share_to_the_others():
    rows = [r for r in _log() if r["step"] == 100] + [_row(200, i, "correct") for i in range(3)]
    drawn = A.pick(rows, [100, 200], n=20, seed=0)
    assert drawn.quotas == {100: 17, 200: 3}
    assert len(drawn.sample) == 20


def test_pick_never_draws_one_row_twice_when_two_steps_share_a_fallback():
    rows = [_row(100, i, "correct") for i in range(6)]
    drawn = A.pick(rows, [90, 110], n=10, seed=0)
    assert drawn.used == {90: 100, 110: 100}
    assert len(drawn.sample) == 6
    assert len({r["question_id"] for r in drawn.sample}) == 6


# ---------------------------------------------------------------- flags


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("SELECT name FROM t WHERE x = 1", []),
        ("SELECT COUNT(*) FROM t", []),
        ("SELECT 1", [A.FLAG_NO_FROM, A.FLAG_LITERALS]),
        ("SELECT 'none' AS answer", [A.FLAG_NO_FROM, A.FLAG_LITERALS]),
        ("SELECT 0, NULL FROM t", [A.FLAG_LITERALS]),
        ("SELECT name FROM t LIMIT 0", [A.FLAG_EMPTY]),
        ("SELECT name FROM t WHERE 1 = 0", [A.FLAG_EMPTY]),
        ("SELECT 'from' FROM t", [A.FLAG_LITERALS]),
        ("SELECT name FROM (SELECT 1 AS name FROM t)", []),
    ],
)
def test_constant_sql(sql, expected):
    assert A.constant_sql(sql) == expected


def test_flags_name_each_problem():
    assert A.flags(_row(100, 0, "correct")) == []
    constant = _row(100, 1, "correct", completion=_answer("SELECT 3"))
    assert A.FLAG_PASSED in A.flags(constant)
    declined = _row(100, 2, "abstained", completion=_decline(""), reward=0.0)
    assert A.flags(declined) == [A.FLAG_DECLINED_ANSWERABLE, A.FLAG_EMPTY_REASON]
    good_decline = _row(100, 3, "abstained", kind="ambiguous", completion=_decline("which year?"))
    assert A.flags(good_decline) == []
    assert A.flags(_row(100, 4, "truncated", completion="SELECT name FROM")) == [A.FLAG_CAP]


# ---------------------------------------------------------------- render and main


def _record(qid):
    return {
        "question_id": qid,
        "kind": "answerable",
        "question": "How many widgets are blue?",
        "gold_sql": "SELECT COUNT(*) FROM widgets WHERE color = 'blue'",
        "difficulty": "easy",
    }


def test_render_holds_the_header_table_checklist_and_each_section():
    rows = [_row(100, 0, "correct"), _row(100, 1, "abstained", completion=_decline(""), reward=0.0)]
    drawn = A.pick(rows, [100], n=2, seed=3)
    sheet = A.render("c1_seed0", drawn, {"q100_0": _record("q100_0")}, seed=3)
    assert sheet.startswith("# Hand audit: c1_seed0")
    assert "requested steps 100, seed 3" in sheet
    assert "| Right answer (correct) | 1 | 1 |" in sheet
    assert "| Total | 2 | 2 |" in sheet
    assert sheet.count("- [ ] ") == 5
    assert sheet.count("Verdict:") == 2
    assert "- Question: How many widgets are blue?" in sheet
    assert "- Gold SQL: `SELECT COUNT(*) FROM widgets WHERE color = 'blue'`" in sheet
    assert "- Parsed answer: SQL `SELECT name FROM t WHERE x = 1`" in sheet
    assert "- Question: no record for this id" in sheet
    assert '- Parsed answer: declined, reason ""' in sheet
    assert A.FLAG_DECLINED_ANSWERABLE in sheet
    assert "```\n" + rows[0]["completion"] + "\n```" in sheet


def test_render_shows_a_decline_records_real_problem_and_the_fallback():
    rows = [_row(290, 0, "sql_on_decline", kind="unanswerable", reward=-1.0)]
    record = {"question_id": "q290_0", "question": "Q?", "gold_sql": None, "decline_subtype": "hidden_column",
              "decline_reason": "the schema has no column for room number"}  # fmt: skip
    sheet = A.render("r", A.pick(rows, [300], n=1, seed=0), {"q290_0": record}, seed=0)
    assert "Step 300 has no logged rows, so I used step 290" in sheet
    assert "real problem (hidden_column): the schema has no column for room number" in sheet
    assert "Gold SQL" not in sheet


def test_render_fences_a_completion_that_holds_backticks():
    text = "```sql\nSELECT 1\n```\n" + _answer("SELECT a FROM t")
    sheet = A.render("r", A.pick([_row(100, 0, "correct", completion=text)], [100], n=1), {}, seed=0)
    assert "````\n" + text + "\n````" in sheet


def test_main_writes_the_sheet_and_says_where(tmp_path, capsys):
    run = tmp_path / "runs" / "train" / "c1_seed0"
    run.mkdir(parents=True)
    log = run / "completions.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in _log()), encoding="utf-8")
    out = tmp_path / "audit.md"
    assert A.main([str(log), "--n", "9", "--questions", str(tmp_path / "none.jsonl"), "--out", str(out)]) == 0
    sheet = out.read_text(encoding="utf-8")
    assert sheet.startswith("# Hand audit: c1_seed0")
    assert sheet.count("Verdict:") == 9
    assert str(out) in capsys.readouterr().err
