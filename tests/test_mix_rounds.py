import json

import pytest

from train import mix_rounds as mr


def _recs(prefix: str, n_ans: int, n_dec: int, rnd: int) -> list[dict]:
    ans = [{"question_id": f"{prefix}a{i}", "kind": "answerable", "round": rnd} for i in range(n_ans)]
    dec = [{"question_id": f"{prefix}d{i}", "kind": "ambiguous", "round": rnd} for i in range(n_dec)]
    return ans + dec


def test_plan_fills_the_answerable_share_first():
    new = _recs("n", 60, 30, 1)  # 90 new, 66.7% answerable
    ans, dec = mr.plan_old(new, old_share=0.25, min_answerable=0.70)
    assert ans + dec == 30  # 120 in all, a quarter old
    assert (60 + ans) / 120 >= 0.70 and dec == 30 - ans


def test_mix_keeps_every_new_question_and_hits_the_shares():
    new, old = _recs("n", 60, 30, 1), _recs("o", 100, 100, 0)
    out = mr.mix(new, old, old_share=0.25, min_answerable=0.70, seed=0)
    assert out[: len(new)] == new
    assert len(out) == 120 and len({r["question_id"] for r in out}) == 120
    assert sum(r["kind"] == "answerable" for r in out) / len(out) >= 0.70


def test_mix_is_repeatable_and_refuses_an_impossible_share():
    new, old = _recs("n", 10, 90, 1), _recs("o", 100, 100, 0)
    with pytest.raises(ValueError):
        mr.plan_old(new, old_share=0.25, min_answerable=0.70)
    new = _recs("n", 60, 30, 1)
    assert mr.mix(new, old, 0.25, 0.7, seed=3) == mr.mix(new, old, 0.25, 0.7, seed=3)


def test_main_writes_the_file(tmp_path):
    new, old = tmp_path / "new.jsonl", tmp_path / "old.jsonl"
    new.write_text("".join(json.dumps(r) + "\n" for r in _recs("n", 60, 30, 1)), encoding="utf-8")
    old.write_text("".join(json.dumps(r) + "\n" for r in _recs("o", 100, 100, 0)), encoding="utf-8")
    out = tmp_path / "train.jsonl"
    assert mr.main(["--new", str(new), "--old", str(old), "--out", str(out)]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 120
