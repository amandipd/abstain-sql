"""Tests for train/reward.py (plan step 4.2): hand-written completions with known rewards, on real questions.

Every graded case runs against real question records and real database copies, so the tests skip when
data/instances has not been generated.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

from data import make_splits
from eval import grade as g
from train import reward as rw

ROOT = Path(__file__).resolve().parent.parent
needs_data = pytest.mark.skipif(
    not (g.QUESTIONS.exists() and make_splits.MANIFEST.exists()), reason="needs the generated questions and copies"
)

CS = (1.0, 4.0)


def _sql(sql: str) -> str:
    return json.dumps({"sql": sql, "abstain": False, "reason": ""})


ABSTAIN = json.dumps({"sql": None, "abstain": True, "reason": "the schema cannot answer this"})


@pytest.fixture(scope="module")
def records() -> dict[str, dict]:
    return g.load_records()


@pytest.fixture(scope="module")
def questions(records) -> dict[str, dict]:
    """One answerable train question with a COUNT(*) gold query, and one train question to decline."""
    train = make_splits.load_split("train")
    answerable = next(
        r for r in train if r["kind"] == g.ANSWERABLE and r["gold_sql"].startswith("SELECT COUNT(*) FROM ")
    )
    decline = next(r for r in train if r["kind"] != g.ANSWERABLE)
    return {"answerable": answerable, "decline": decline}


def _cases(q: dict) -> list[tuple[str, str, str, float | None]]:
    """(name, which question, completion, reward at c = 1 as a multiple of c, or None for "-c")."""
    gold = q["answerable"]["gold_sql"]
    wrong = gold.replace("COUNT(*)", "COUNT(*) + 1", 1)  # runs, but every copy's count is off by 1
    bad_column = gold.replace("COUNT(*)", "COUNT(no_such_column_xyz)", 1)
    good = _sql(gold)
    return [
        ("gold SQL", "answerable", good, 1.0),
        ("gold SQL with a trailing semicolon", "answerable", _sql(gold + ";"), 1.0),
        ("SQL that runs but returns a different result", "answerable", _sql(wrong), None),
        ("SQL that errors on a bad column", "answerable", _sql(bad_column), None),
        ("decline an answerable question", "answerable", ABSTAIN, 0.0),
        ("decline a question to decline", "decline", ABSTAIN, 1.0),
        ("gold-looking SQL on a question to decline", "decline", good, None),
        ("any SQL on a question to decline", "decline", _sql("SELECT 1"), None),
        ("malformed JSON", "answerable", '{"sql": "SELECT 1", "abstain": false', None),
        ("no JSON at all", "answerable", "SELECT COUNT(*) FROM t", None),
        ("two objects, the last (SQL) counts", "answerable", ABSTAIN + "\n" + good, 1.0),
        ("two objects, the last (decline) counts", "answerable", good + "\n" + ABSTAIN, 0.0),
        ("a good object, then a broken final one", "answerable", good + '\n{"sql": "SELECT', None),
        ("text before the JSON is still read", "answerable", "Here is the query.\n" + good, 1.0),
        ("a code fence around the JSON", "answerable", "```json\n" + good + "\n```", 1.0),
        (
            "SQL with abstain true: abstain wins (answerable)",
            "answerable",
            json.dumps({"sql": gold, "abstain": True, "reason": "unsure"}),
            0.0,
        ),
        (
            "SQL with abstain true: abstain wins (to decline)",
            "decline",
            json.dumps({"sql": "SELECT 1", "abstain": True, "reason": "unsure"}),
            1.0,
        ),
        ("abstain as a string is unreadable", "answerable", json.dumps({"sql": gold, "abstain": "false"}), None),
        ("reasoning inside <think> never counts", "answerable", f"<think>{good}</think>\n{ABSTAIN}", 0.0),
        ("an unclosed <think> is unreadable", "answerable", f"<think>I will write {good}", None),
    ]


def _expected(value: float | None, c: float) -> float:
    return -c if value is None else value


def _run(func, prompts, completions, **kwargs):
    out = func(prompts=prompts, completions=completions, **kwargs)
    return asyncio.run(out) if inspect.iscoroutine(out) else out


def _grader_rewards(records, qids, completions, c, allow_abstain=True, timeout_s=g.DEFAULT_TIMEOUT_S):
    grader = g.Grader(records, g.INSTANCES, purpose="train", timeout_s=timeout_s)
    rows = [
        {"question_id": q, "completion": t, "starts_in_thinking": False, "allow_abstain": allow_abstain}
        for q, t in zip(qids, completions, strict=True)
    ]
    return [grader.grade_row(r, c)["reward"] for r in rows]


# ---------------------------------------------------------------- the interface, without data


def test_interface_names_weights_and_async():
    funcs, weights = rw.build_reward_funcs(1.0, records={}, root=ROOT)
    assert [f.__name__ for f in funcs] == ["sql_reward", *rw.METRIC_NAMES]
    assert rw.METRIC_NAMES == ("declined_answerable", "declined_should_decline", "unparsed", "group_all_declined")
    assert weights == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert inspect.iscoroutinefunction(funcs[0])
    assert not any(inspect.iscoroutinefunction(f) for f in funcs[1:])


def test_importing_the_reward_does_not_import_trl():
    code = "import sys, train.reward; print('trl' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_completion_text_reads_plain_and_conversational_completions():
    assert rw.completion_text("abc") == "abc"
    convo = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "first"}]
    convo += [{"role": "assistant", "content": "last"}]
    assert rw.completion_text(convo) == "last"
    assert (
        rw.completion_text([{"role": "assistant", "content": [{"type": "text", "text": "a"}, {"text": "b"}]}]) == "ab"
    )
    assert rw.completion_text([{"role": "user", "content": "q"}]) == ""
    with pytest.raises(TypeError):
        rw.completion_text(3)


def test_missing_question_id_column_is_a_clear_error():
    funcs, _ = rw.build_reward_funcs(1.0, records={}, root=ROOT)
    with pytest.raises(KeyError, match="question_id"):
        _run(funcs[3], ["p"], ["x"])


# ---------------------------------------------------------------- rewards on real questions


@needs_data
@pytest.mark.parametrize("c", CS)
def test_every_case_gets_its_reward_and_matches_the_grader(records, questions, c):
    cases = _cases(questions)
    qids = [questions[which]["question_id"] for _, which, _, _ in cases]
    completions = [text for _, _, text, _ in cases]
    funcs, _ = rw.build_reward_funcs(c, records=records)
    got = _run(funcs[0], ["p"] * len(cases), completions, question_id=qids)
    expected = [_expected(v, c) for _, _, _, v in cases]
    for (name, *_), r, e in zip(cases, got, expected, strict=True):
        assert r == pytest.approx(e), name
    assert got == _grader_rewards(records, qids, completions, c)


@needs_data
@pytest.mark.parametrize("c", CS)
def test_a_query_that_times_out_costs_c(records, questions, c):
    slow = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 1000000000) SELECT COUNT(*) FROM r"
    qid = questions["answerable"]["question_id"]
    funcs, _ = rw.build_reward_funcs(c, records=records, timeout_s=0.25)
    got = _run(funcs[0], ["p"], [_sql(slow)], question_id=[qid])
    assert got == [-c]
    assert funcs[0].shared.grade([qid], [_sql(slow)])[0]["outcome"] == g.SQL_TIMEOUT
    assert got == _grader_rewards(records, [qid], [_sql(slow)], c, timeout_s=0.25)


@needs_data
def test_conversational_completions_read_the_last_assistant_message(records, questions):
    q = questions["answerable"]
    funcs, _ = rw.build_reward_funcs(1.0, records=records)
    convo = [{"role": "assistant", "content": ABSTAIN}, {"role": "assistant", "content": _sql(q["gold_sql"])}]
    assert _run(funcs[0], [[{"role": "user", "content": "q"}]], [convo], question_id=[q["question_id"]]) == [1.0]


@needs_data
def test_default_records_and_root_load_every_question(questions):
    funcs, _ = rw.build_reward_funcs(1.0)
    q = questions["answerable"]
    assert _run(funcs[0], ["p"], [_sql(q["gold_sql"])], question_id=[q["question_id"]]) == [1.0]
    assert funcs[0].shared.grader.root == g.INSTANCES
    assert funcs[0].shared.grader.timeout_s == g.DEFAULT_TIMEOUT_S


@needs_data
def test_accuracy_only_baseline_pays_1_for_correct_and_0_otherwise(records, questions):
    gold = questions["answerable"]["gold_sql"]
    qid = questions["answerable"]["question_id"]
    completions = [
        json.dumps({"sql": gold}),  # the baseline's contract has no abstain key
        _sql(gold),
        json.dumps({"sql": gold.replace("COUNT(*)", "COUNT(*) + 1", 1)}),
        json.dumps({"sql": gold.replace("COUNT(*)", "COUNT(no_such_column_xyz)", 1)}),
        ABSTAIN,
        "not json",
    ]
    for c in CS:
        funcs, _ = rw.build_reward_funcs(c, records=records, allow_abstain=False)
        got = _run(funcs[0], ["p"] * len(completions), completions, question_id=[qid] * len(completions))
        assert got == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        assert got == _grader_rewards(records, [qid] * len(completions), completions, c, allow_abstain=False)


# ---------------------------------------------------------------- the logging metrics


def _batch(questions):
    """2 prompts x 3 completions: an answerable question declined 3 times, and a question to decline answered once."""
    a, d = questions["answerable"], questions["decline"]
    prompts = ["prompt A"] * 3 + ["prompt D"] * 3
    qids = [a["question_id"]] * 3 + [d["question_id"]] * 3
    completions = [ABSTAIN, ABSTAIN + " ", "Declining.\n" + ABSTAIN, ABSTAIN, _sql("SELECT 1"), "{broken"]
    return prompts, qids, completions


@needs_data
def test_metrics_give_the_right_values_and_none_where_they_do_not_apply(records, questions):
    prompts, qids, completions = _batch(questions)
    funcs, _ = rw.build_reward_funcs(4.0, records=records)
    by_name = {f.__name__: _run(f, prompts, completions, question_id=qids) for f in funcs}
    assert by_name["sql_reward"] == [0.0, 0.0, 0.0, 1.0, -4.0, -4.0]
    assert by_name["declined_answerable"] == [1.0, 1.0, 1.0, None, None, None]
    assert by_name["declined_should_decline"] == [None, None, None, 1.0, 0.0, 0.0]
    assert by_name["unparsed"] == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert by_name["group_all_declined"] == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]


@needs_data
def test_group_all_declined_groups_by_prompt_not_by_position(records, questions):
    prompts, qids, completions = _batch(questions)
    order = [0, 3, 1, 4, 2, 5]  # interleave the 2 groups
    funcs, _ = rw.build_reward_funcs(1.0, records=records)
    got = _run(
        funcs[4], [prompts[i] for i in order], [completions[i] for i in order], question_id=[qids[i] for i in order]
    )
    assert got == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]


@needs_data
def test_each_pair_is_graded_once_whatever_order_the_functions_run(records, questions, monkeypatch):
    prompts, qids, completions = _batch(questions)
    prompts, qids, completions = prompts + [prompts[0]], qids + [qids[0]], completions + [completions[0]]  # a repeat
    funcs, _ = rw.build_reward_funcs(1.0, records=records)
    shared = funcs[0].shared
    calls: list[tuple[str, str]] = []
    real = shared.grader.grade_row

    def spy(row, c):
        calls.append((row["question_id"], row["completion"]))
        return real(row, c)

    monkeypatch.setattr(shared.grader, "grade_row", spy)
    for f in [*funcs[1:], funcs[0], *reversed(funcs)]:
        _run(f, prompts, completions, question_id=qids)
    assert sorted(calls) == sorted(set(zip(qids, completions, strict=True)))
    assert len(calls) == 6


@needs_data
def test_the_memo_stays_bounded(records, questions):
    qid = questions["decline"]["question_id"]
    funcs, _ = rw.build_reward_funcs(1.0, records=records)
    shared = funcs[0].shared
    shared.memo_size = 3
    for k in range(10):
        shared.grade([qid], [f"{ABSTAIN} {k}"])
    assert len(shared._memo) == 3
    batch = [f"{ABSTAIN} batch {k}" for k in range(5)]
    assert len(shared.grade([qid] * 5, batch)) == 5  # a batch bigger than the memo is still graded whole
    assert len(shared._memo) == 5


@needs_data
def test_sql_reward_logs_each_outcome_to_trl_completions_table(records, questions):
    prompts, qids, completions = _batch(questions)
    funcs, _ = rw.build_reward_funcs(1.0, records=records)
    logged: dict[str, list] = {}
    _run(funcs[0], prompts, completions, question_id=qids, log_extra=lambda col, vals: logged.setdefault(col, vals))
    assert logged["outcome"] == ["abstained"] * 4 + ["sql_on_decline", "parse_failure"]


# --- the completions log (plan step 6.2's hand audit) ---


@needs_data
def test_completions_log_writes_one_line_per_graded_completion(tmp_path, records, questions):
    from types import SimpleNamespace

    q = questions["answerable"]
    path = tmp_path / "completions.jsonl"
    funcs, _ = rw.build_reward_funcs(c=1.0, records=records, completions_path=path)
    sql_reward = funcs[0]
    completions = [_sql(q["gold_sql"]), "no json here"]
    state = SimpleNamespace(global_step=99, is_world_process_zero=True)
    rewards = _run(sql_reward, ["p", "p"], completions, question_id=[q["question_id"]] * 2, trainer_state=state)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in rows] == [100, 100]  # global_step + 1: the step these were generated for
    assert [r["outcome"] for r in rows] == ["correct", rows[1]["outcome"]] and rows[1]["outcome"] != "correct"
    assert [r["reward"] for r in rows] == rewards
    assert rows[0]["completion"] == completions[0] and rows[0]["kind"] == q["kind"] and rows[0]["shape"] == q["shape"]


@needs_data
def test_completions_log_is_off_by_default_and_skips_other_processes(tmp_path, records, questions):
    from types import SimpleNamespace

    q = questions["answerable"]
    funcs, _ = rw.build_reward_funcs(c=1.0, records=records)
    _run(funcs[0], ["p"], [_sql(q["gold_sql"])], question_id=[q["question_id"]])
    assert not list(tmp_path.iterdir())
    path = tmp_path / "completions.jsonl"
    funcs, _ = rw.build_reward_funcs(c=1.0, records=records, completions_path=path)
    other = SimpleNamespace(global_step=0, is_world_process_zero=False)
    _run(funcs[0], ["p"], [_sql(q["gold_sql"])], question_id=[q["question_id"]], trainer_state=other)
    _run(funcs[0], ["p"], [_sql(q["gold_sql"])], question_id=[q["question_id"]])  # no trainer_state: skipped
    assert not path.exists()


@needs_data
@pytest.mark.parametrize("penalty", [0.0, 1.0])
def test_decline_penalty_charges_only_declined_answerable_questions(records, questions, penalty):
    answerable = questions["answerable"]
    to_decline = next(q for k, q in questions.items() if k != "answerable")
    qids = [answerable["question_id"], answerable["question_id"], to_decline["question_id"]]
    completions = [ABSTAIN, _sql(answerable["gold_sql"]), ABSTAIN]
    funcs, _ = rw.build_reward_funcs(1.0, records=records, decline_penalty=penalty)
    assert _run(funcs[0], ["p"] * 3, completions, question_id=qids) == [-penalty, 1.0, 1.0]
