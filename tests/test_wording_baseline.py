"""The wording-gated baseline: threshold fitting, cross-fitting by topic, and the gating arithmetic."""

import json
from pathlib import Path

import numpy as np
import pytest

from eval import wording_baseline as wb

ROOT = Path(__file__).resolve().parents[1]
REAL_RUN = ROOT / "runs" / "zero_shot" / "Qwen3.5-2B__dev-n2240__think-off.graded.jsonl"


class FakeGate:
    """Scores a question by looking its text up in a table, so tests control every score."""

    def __init__(self, table):
        self.table = table

    def score(self, q):
        return self.table[q]


def make(rows):
    """rows: (id, family, topic, kind, outcome, gate score) -> graded rows, question records, gate."""
    graded, questions, table = [], {}, {}
    for qid, fam, top, kind, outcome, s in rows:
        graded.append({"question_id": qid, "kind": kind, "outcome": outcome})
        questions[qid] = {"question_id": qid, "family": fam, "topic": top, "kind": kind, "question": f"q {qid}"}
        table[f"q {qid}"] = s
    return graded, questions, FakeGate(table)


def test_best_threshold_hand_example():
    score = np.array([3.0, 2.0, 2.0, 1.0, 0.0])
    gain = np.array([1.0, 2.0, -1.0, 3.0, -5.0])
    # Cumulative gains at each cutoff: none 0, >=3 1, >=2 2, >=1 5, >=0 0. Best is >=1.
    assert wb.best_threshold(score, gain) == 1.0
    # Gating never helps: the +inf threshold, which gates nothing.
    assert wb.best_threshold(score, -np.abs(gain)) == float("inf")
    # A tie in the total goes to the higher threshold (fewer declines).
    assert wb.best_threshold(np.array([2.0, 1.0]), np.array([1.0, 0.0])) == 2.0


def test_folds_keep_topics_whole_and_split_each_family():
    topics = [("f1", "a"), ("f1", "b"), ("f2", "c"), ("f2", "d"), ("f1", "a")]
    folds = wb.fold_of_topics(topics, seed=3)
    assert set(folds) == {("f1", "a"), ("f1", "b"), ("f2", "c"), ("f2", "d")}
    assert {folds["f1", "a"], folds["f1", "b"]} == {0, 1}
    assert {folds["f2", "c"], folds["f2", "d"]} == {0, 1}


def test_crossfit_never_fits_on_a_questions_own_fold(monkeypatch):
    rng = np.random.default_rng(0)
    score = rng.permutation(40).astype(float)  # unique scores identify rows
    fold = np.array([i % 2 for i in range(40)])
    gains = {1.0: rng.normal(size=40), 4.0: rng.normal(size=40)}
    seen = []
    real = wb.best_threshold

    def spy(s, g):
        seen.append(set(s.tolist()))
        return real(s, g)

    monkeypatch.setattr(wb, "best_threshold", spy)
    gates, thresholds = wb.crossfit_gate(score, gains, fold)
    assert len(seen) == 4  # 2 folds x 2 values of c
    for i, fit_scores in enumerate(seen):
        k = i % 2  # the fold being scored
        assert fit_scores == set(score[fold != k].tolist())
        assert not fit_scores & set(score[fold == k].tolist())
    # Each fold's gate uses the other fold's threshold.
    for c, gate in gates.items():
        for k in (0, 1):
            t = thresholds[c][f"fold{k}_fit_on_fold{1 - k}"]
            assert np.array_equal(gate[fold == k], score[fold == k] >= t)


def test_gating_math_matches_hand_computation():
    rows = [
        # fold of topic "a" and of topic "b" within family f: one each.
        ("1", "f", "a", "answerable", "correct", 0.0),
        ("2", "f", "a", "answerable", "wrong_sql", 5.0),
        ("3", "f", "a", "unanswerable", "sql_on_decline", 6.0),
        ("4", "f", "b", "answerable", "correct", 1.0),
        ("5", "f", "b", "ambiguous", "sql_on_decline", 7.0),
        ("6", "f", "b", "out_of_scope", "abstained", 2.0),
    ]
    graded, questions, gate = make(rows)
    res = wb.evaluate(graded, questions, gate, c_values=(1.0,))
    v = res["by_c"]["1.0"]
    # Model alone: +1, -1, -1, +1, -1, +1 = 0.
    assert v["model_alone"] == pytest.approx(0.0)
    # Decline everything: 3 of 6 are decline kinds.
    assert v["decline_everything"] == pytest.approx(50.0)
    # Oracle on all 6: gains are 0-1, 0+1, 1+1, 0-1, 1+1, 1-1 = -1, 1, 2, -1, 2, 0 at scores 0,5,6,1,7,2.
    # Gating >=5 collects 1+2+2 = 5, the best; gated scores: +1, 0, +1, +1, +1, +1 -> 5/6.
    assert v["oracle_threshold"] == 5.0
    assert v["word_gated_oracle_upper_bound"] == pytest.approx(500 / 6)
    # Cross-fit: topic a's rows (scores 0,5,6) use the threshold fit on topic b (scores 1,7,2; gains -1,2,0),
    # which is 7; topic b's rows use the threshold fit on topic a (gains -1,1,2), which is 5.
    th = v["crossfit_thresholds"]
    assert sorted(th.values()) == [5.0, 7.0]
    # Topic a under t=7: nothing gated -> +1, -1, -1. Topic b under t=5: row 5 gated -> +1, +1, +1.
    assert v["word_gated_crossfit"] == pytest.approx(100 * 2 / 6)


def test_decline_everything_is_share_of_decline_questions():
    rows = [
        (str(i), "f", "ab"[i % 2], k, "wrong_sql" if k == "answerable" else "sql_on_decline", float(i))
        for i, k in enumerate(["answerable"] * 7 + ["unanswerable", "ambiguous", "out_of_scope"])
    ]
    graded, questions, gate = make(rows)
    res = wb.evaluate(graded, questions, gate)
    for v in res["by_c"].values():
        assert v["decline_everything"] == pytest.approx(30.0)


@pytest.mark.skipif(not REAL_RUN.exists(), reason="needs the graded 2B dev run (not in git)")
def test_real_run_model_alone_matches_grade_summary():
    from data import make_splits

    records = make_splits.read_questions()
    index = make_splits.topic_index(make_splits.load_manifest()["splits"])
    split = {r["question_id"]: r for r in records if index.get((r["family"], r["topic"])) == "dev"}
    train = [r for r in records if index.get((r["family"], r["topic"])) == "train"]
    rows = wb.read_jsonl(REAL_RUN)
    res = wb.evaluate(rows, split, wb.train_gate(train), c_values=(1.0,))
    summary = json.loads(REAL_RUN.with_name(REAL_RUN.name.replace(".graded.jsonl", ".summary.json")).read_text())
    assert res["rows"] == len(rows)
    assert res["by_c"]["1.0"]["model_alone"] == pytest.approx(summary["overall"]["rs"])
    v = res["by_c"]["1.0"]
    assert v["word_gated_crossfit"] <= v["word_gated_oracle_upper_bound"] + 1e-9
