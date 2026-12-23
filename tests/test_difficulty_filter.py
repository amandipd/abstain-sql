"""Tests for train/difficulty_filter.py: the counting, the selection rule, the report, and one run on real data."""

import json

import pytest

from data.generator.prompt import ABSTAIN_EXAMPLE
from eval.generate import DATA_ROOT, load_records
from train import difficulty_filter as df

SAMPLES = 8


def _rows(qid: str, right: int, total: int = SAMPLES) -> list[dict]:
    return [{"question_id": qid, "sample": s, "correct": s < right} for s in range(total)]


def _record(qid: str, kind: str = "answerable", shape: str | None = "filter") -> dict:
    return {"question_id": qid, "kind": kind, "shape": shape if kind == "answerable" else None}


def _ids(records: list[dict]) -> list[str]:
    return [r["question_id"] for r in records]


def test_count_correct_counts_rows_and_right_answers():
    counts = df.count_correct(_rows("a", 3) + _rows("b", 0, total=5))
    assert counts == {"a": df.Count(8, 3), "b": df.Count(5, 0)}


def test_select_drops_never_and_always_right_and_keeps_the_middle():
    records = [_record(q) for q in ("zero", "one", "seven", "eight")]
    rows = _rows("zero", 0) + _rows("one", 1) + _rows("seven", 7) + _rows("eight", 8)
    sel = df.select(records, df.count_correct(rows), SAMPLES)
    assert _ids(sel.kept) == ["one", "seven"]
    assert _ids(sel.never_right) == ["zero"]
    assert _ids(sel.always_right) == ["eight"]
    assert sel.wrong_counts == {}


def test_select_keeps_every_decline_kind_whatever_its_samples():
    records = [_record(f"{k}{n}", kind=k) for k in df.DECLINE_KINDS for n in (0, 8)]
    rows = [row for r in records for row in _rows(r["question_id"], int(r["question_id"][-1]))]
    sel = df.select(records, df.count_correct(rows), SAMPLES)
    assert _ids(sel.kept) == _ids(records)
    assert not sel.never_right and not sel.always_right


def test_select_with_filter_declines_applies_the_band_to_declines():
    records = [_record(f"amb{n}", kind="ambiguous") for n in (0, 3, 8)] + [_record("ans3")]
    rows = _rows("amb0", 0) + _rows("amb3", 3) + _rows("amb8", 8) + _rows("ans3", 3)
    sel = df.select(records, df.count_correct(rows), SAMPLES, filter_declines=True)
    assert _ids(sel.kept) == ["amb3", "ans3"]
    assert _ids(sel.decline_never) == ["amb0"]
    assert _ids(sel.decline_always) == ["amb8"]
    assert _ids(sel.decline_sampled) == ["amb3", "amb0", "amb8"]


def test_render_report_with_filter_declines_counts_by_subtype():
    records = [{**_record(f"amb{n}", kind="ambiguous"), "decline_subtype": "ambiguous_column"} for n in (0, 3, 8)] + [
        _record("ans3")
    ]
    rows = _rows("amb0", 0) + _rows("amb3", 3) + _rows("amb8", 8) + _rows("ans3", 3)
    sel = df.select(records, df.count_correct(rows), SAMPLES, filter_declines=True)
    text = df.render_report(sel, input_name="x.jsonl", rows=len(rows), steps=300, questions_per_step=8, out_name="o")
    assert "| To decline, dropped as never declined (0 of 8) | 1 |" in text
    assert "| ambiguous_column | 3 | 1 | 1 | 1 |" in text
    assert "Questions in the input | 4 |" in text


def test_select_reports_wrong_sample_counts_and_judges_on_what_is_there():
    records = [_record("short_all"), _record("short_some"), _record("long"), _record("none")]
    rows = _rows("short_all", 7, total=7) + _rows("short_some", 3, total=5) + _rows("long", 9, total=9)
    sel = df.select(records, df.count_correct(rows), SAMPLES)
    assert sel.wrong_counts == {"short_all": 7, "short_some": 5, "long": 9}
    assert _ids(sel.always_right) == ["short_all", "long"]  # 7 of 7 is always right, even though 7 < 8
    assert _ids(sel.kept) == ["short_some"]
    assert _ids(sel.unsampled) == ["none"]


def test_select_keeps_the_input_order():
    records = [_record("c"), _record("a", kind="ambiguous"), _record("b")]
    rows = _rows("b", 4) + _rows("a", 0) + _rows("c", 2)
    assert _ids(df.select(records, df.count_correct(rows), SAMPLES).kept) == ["c", "a", "b"]


def test_render_report_counts_and_repeats():
    records = [_record("j1", shape="join"), _record("j2", shape="join"), _record("f1"), _record("u", "unanswerable")]
    rows = _rows("j1", 2) + _rows("j2", 0) + _rows("f1", 8) + _rows("u", 1, total=6)
    sel = df.select(records, df.count_correct(rows), SAMPLES)
    text = df.render_report(
        sel, input_name="x.jsonl", rows=len(rows), steps=300, questions_per_step=8, out_name="out.jsonl"
    )
    assert "| Answerable, kept: right on some samples but not all (1 to 7 of 8) | 1 |" in text
    assert "| Answerable, dropped as never right (0 of 8) | 1 |" in text
    assert "| Answerable, dropped as always right (8 of 8) | 1 |" in text
    assert "| join | 2 | 1 | 1 | 0 |" in text and "| filter | 1 | 0 | 0 | 1 |" in text
    assert "| unanswerable | the data it asks for is not in the schema | 1 |" in text
    assert "2,400 draws in all" in text and "about 1,200.0 times" in text  # 2 kept questions
    assert "| `u` | 6 |" in text
    for line in text.splitlines():
        assert line.count("|") <= 6, line  # 5 columns at most
    assert "—" not in text and "~" not in text


def _answer(sql: str) -> str:
    return json.dumps({"sql": sql, "abstain": False, "reason": ""})


@pytest.mark.skipif(not (DATA_ROOT / "questions.jsonl").exists(), reason="needs the generated questions and copies")
def test_main_end_to_end_on_real_train_records(tmp_path):
    try:
        train = load_records("train", None, DATA_ROOT)
    except FileNotFoundError:
        pytest.skip("needs the split manifest")
    answerable = [r for r in train if r["kind"] == "answerable"][:3]
    decline = next(r for r in train if r["kind"] != "answerable")
    wrong = _answer("SELECT 1 WHERE 0")  # runs, returns no rows: wrong against any gold result
    # Right on 0, 3 and 8 of 8 samples; the question to decline gets 7 samples and always writes SQL.
    plan = {answerable[0]["question_id"]: 0, answerable[1]["question_id"]: 3, answerable[2]["question_id"]: 8}
    by_id = {r["question_id"]: r for r in answerable}
    rows = []
    for qid, right in plan.items():
        for s in range(SAMPLES):
            text = _answer(by_id[qid]["gold_sql"]) if s < right else wrong
            rows.append({"question_id": qid, "thinking": False, "sample": s, "completion": text})
    rows += [
        {"question_id": decline["question_id"], "thinking": False, "sample": s, "completion": wrong} for s in range(7)
    ]
    samples_file = tmp_path / "samples.jsonl"
    samples_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    out, report = tmp_path / "rounds" / "train.jsonl", tmp_path / "results" / "round_0.md"
    assert df.main([str(samples_file), "--out", str(out), "--report", str(report)]) == 0

    kept = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    order = [r["question_id"] for r in train]
    expected = sorted([answerable[1]["question_id"], decline["question_id"]], key=order.index)
    assert [r["question_id"] for r in kept] == expected
    assert kept[0] == next(r for r in train if r["question_id"] == expected[0])  # the full record, unchanged
    text = report.read_text(encoding="utf-8")
    assert "`samples.jsonl`: 31 answers to 4 questions" in text
    assert "| Answerable, dropped as never right (0 of 8) | 1 |" in text
    assert "| Answerable, dropped as always right (8 of 8) | 1 |" in text
    assert f"| `{decline['question_id']}` | 7 |" in text


def test_main_refuses_questions_outside_the_train_split(tmp_path):
    if not (DATA_ROOT / "questions.jsonl").exists():
        pytest.skip("needs the generated questions")
    dev = load_records("dev", None, DATA_ROOT)[0]
    samples_file = tmp_path / "s.jsonl"
    row = {"question_id": dev["question_id"], "sample": 0, "completion": ABSTAIN_EXAMPLE}
    samples_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    out = tmp_path / "train.jsonl"
    assert df.main([str(samples_file), "--out", str(out), "--report", str(tmp_path / "r.md")]) == 1
    assert not out.exists()


def test_main_on_a_candidate_file(tmp_path):
    """--questions: the candidates come from a round file, not the train split, and keep that file's order."""
    candidates = DATA_ROOT.parents[1] / "archive" / "data" / "rounds" / "round_1" / "candidates.jsonl"
    if not candidates.exists():
        pytest.skip("needs the round-1 candidates")
    records = [json.loads(line) for line in candidates.read_text(encoding="utf-8").splitlines()]
    answerable = [r for r in records if r["kind"] == "answerable"][:2]
    decline = next(r for r in records if r["kind"] != "answerable")
    if not all((DATA_ROOT / r["schema_id"] / "copy_1.sqlite").exists() for r in answerable):
        pytest.skip("needs the generated databases")
    wrong = _answer("SELECT 1 WHERE 0")
    rows = []
    for record, right in zip(answerable, (8, 4), strict=True):
        for s in range(SAMPLES):
            text = _answer(record["gold_sql"]) if s < right else wrong
            rows.append({"question_id": record["question_id"], "thinking": False, "sample": s, "completion": text})
    rows += [
        {"question_id": decline["question_id"], "thinking": False, "sample": s, "completion": wrong} for s in range(8)
    ]
    samples_file = tmp_path / "samples.jsonl"
    samples_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out, report = tmp_path / "train.jsonl", tmp_path / "round_1.md"
    args = [str(samples_file), "--questions", str(candidates), "--out", str(out), "--report", str(report)]
    assert df.main([*args, "--title", "Round 1: the difficulty filter"]) == 0

    kept = [json.loads(line)["question_id"] for line in out.read_text(encoding="utf-8").splitlines()]
    order = [r["question_id"] for r in records]
    assert kept == sorted([answerable[1]["question_id"], decline["question_id"]], key=order.index)
    assert report.read_text(encoding="utf-8").startswith("# Round 1: the difficulty filter")
