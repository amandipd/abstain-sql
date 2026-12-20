"""Tests for data/generator/round_0_9b.py, the 9B repair's pile (plan step 7A.3): the exclusions and the mix."""

from __future__ import annotations

import json

from data.generator import round_0_9b as r9


def _rec(qid: str, kind: str = "answerable", twin: str | None = None) -> dict:
    return {"question_id": qid, "kind": kind, "twin_question_id": twin}


def _share(records: list[dict]) -> float:
    return sum(r["kind"] == "answerable" for r in records) / len(records)


def test_mix_keeps_everything_inside_the_band():
    old = [_rec(f"a{i}") for i in range(67)]
    new = [_rec(f"d{i}", "ambiguous") for i in range(33)]
    assert len(r9.mix(old, new)) == 100


def test_mix_trims_declines_when_answerable_share_is_low_loners_first():
    ans = [_rec(f"a{i}") for i in range(50)]
    paired = [_rec(f"p{i}", "ambiguous", twin=f"a{i}") for i in range(10)]
    loners = [_rec(f"d{i}", "ambiguous") for i in range(40)]
    out = r9.mix(ans, paired + loners)
    assert 0.65 <= _share(out) <= 0.70
    assert all(r in out for r in paired)  # only loners went


def test_mix_trims_answerable_when_share_is_high_and_drops_repeats():
    ans = [_rec(f"a{i}") for i in range(90)]
    dec = [_rec(f"d{i}", "out_of_scope") for i in range(10)]
    out = r9.mix(ans + dec, ans[:5])
    assert len({r["question_id"] for r in out}) == len(out)
    assert 0.65 <= _share(out) <= 0.70
    assert all(r in out for r in dec)


def test_mix_is_the_same_for_the_same_seed():
    ans = [_rec(f"a{i}") for i in range(90)]
    dec = [_rec(f"d{i}", "out_of_scope") for i in range(10)]
    assert r9.mix(ans, dec, seed=3) == r9.mix(ans, dec, seed=3)


def test_used_texts_adds_round_1_files(tmp_path):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"question": "Q0?", "gold_sql": "SELECT 0"}) + "\n", encoding="utf-8")
    (tmp_path / "candidates.jsonl").write_text(
        json.dumps({"question": "Q1?", "gold_sql": "SELECT 1"}) + "\n", encoding="utf-8"
    )
    (tmp_path / "probe_dev.jsonl").write_text(
        json.dumps({"question": "Q2?", "gold_sql": None}) + "\n", encoding="utf-8"
    )
    texts, sqls = r9.used_texts(questions, tmp_path)
    assert texts == {"Q0?", "Q1?", "Q2?"}
    assert sqls == {"SELECT 0", "SELECT 1"}


def test_order_without_limit_is_detected():
    assert r9._ORDER_NO_LIMIT.search("SELECT a FROM t ORDER BY b DESC")
    assert not r9._ORDER_NO_LIMIT.search("SELECT a FROM t ORDER BY b DESC LIMIT 3")
    assert not r9._ORDER_NO_LIMIT.search("SELECT a FROM t WHERE b > 1")
