"""The metrics give the hand-worked values, follow their sources' definitions, and refuse bad input.

Every expected value is worked out by hand in the comments beside it.
"""

import math

import numpy as np
import pytest

from eval import metrics

T, F = True, False
NAN = float("nan")


def arrays(*rows):
    """Build bool arrays from rows of (answerable, abstained, correct)."""
    answerable, abstained, correct = (np.array(col, dtype=bool) for col in zip(*rows, strict=True))
    return answerable, abstained, correct


# ---------------------------------------------------------------- a mixed example of 12 questions

# 4 answerable answered right, 1 answerable answered wrong, 1 answerable abstained,
# 4 unanswerable abstained, 2 unanswerable answered (always wrong).
MIXED = arrays(
    *[(T, F, T)] * 4,
    (T, F, F),
    (T, T, F),
    *[(F, T, F)] * 4,
    *[(F, F, T)] * 2,  # correct=True on an unanswerable question must be ignored
)


def test_mixed_coverage():
    # answered: 4 + 1 + 2 = 7 of 12
    assert metrics.coverage(MIXED[1]) == pytest.approx(7 / 12)


def test_mixed_selective_risk_counts_answered_unanswerable_as_wrong():
    # wrong among answered: 1 wrong SQL + 2 answered unanswerable = 3 of 7
    assert metrics.selective_risk(*MIXED) == pytest.approx(3 / 7)


def test_mixed_execution_accuracy_counts_abstentions_as_misses():
    # answerable: 6 (4 right, 1 wrong, 1 abstained); right: 4 -> 4/6
    assert metrics.execution_accuracy(*MIXED) == pytest.approx(4 / 6)


@pytest.mark.parametrize(
    ("c", "expected"),
    [
        # scores: 4 x (+1) right, 1 x (-c) wrong, 1 x 0 abstained answerable,
        # 4 x (+1) abstained unanswerable, 2 x (-c) answered unanswerable: sum = 8 - 3c, N = 12
        (0, 100 * 8 / 12),  # 66.67
        (10, 100 * (8 - 30) / 12),  # -183.33
        ("N", 100 * (8 - 36) / 12),  # c = N = 12: -233.33
    ],
)
def test_mixed_reliability_score(c, expected):
    assert metrics.reliability_score(*MIXED, c) == pytest.approx(expected)


def test_rs_at_c_n_equals_rs_at_the_number_of_questions():
    assert metrics.reliability_score(*MIXED, "N") == pytest.approx(metrics.reliability_score(*MIXED, 12))


def test_rs_zero_on_answerable_questions_is_execution_accuracy():
    # TrustSQL: with c = 0 and only answerable questions, RS is plain execution accuracy (in %).
    keep = MIXED[0]
    subset = tuple(a[keep] for a in MIXED)
    assert metrics.reliability_score(*subset, 0) == pytest.approx(100 * metrics.execution_accuracy(*subset))


# ---------------------------------------------------------------- all abstain


@pytest.mark.parametrize("c", [0, 10, "N"])
def test_all_abstain_on_a_50_50_split_scores_trustsql_floor(c):
    # 5 answerable abstained (0 each) + 5 unanswerable abstained (+1 each) = 5 of 10 -> 50,
    # TrustSQL's "Abstain-All" floor, at every c.
    data = arrays(*[(T, T, F)] * 5, *[(F, T, F)] * 5)
    assert metrics.reliability_score(*data, c) == pytest.approx(50.0)


@pytest.mark.parametrize("c", [0, 10, "N"])
def test_all_abstain_rs_is_the_unanswerable_share(c):
    # 3 unanswerable of 4 -> 100 x 3/4 = 75
    data = arrays((T, T, F), (F, T, F), (F, T, F), (F, T, F))
    assert metrics.reliability_score(*data, c) == pytest.approx(75.0)


def test_all_abstain_coverage_zero_and_risk_nan():
    answerable, abstained, correct = arrays(*[(T, T, F)] * 3, (F, T, F))
    confidence = np.full(4, NAN)  # an abstention has no confidence
    assert metrics.coverage(abstained) == 0.0
    assert math.isnan(metrics.selective_risk(answerable, abstained, correct))
    assert metrics.execution_accuracy(answerable, abstained, correct) == 0.0
    assert math.isnan(metrics.aurc(answerable, abstained, correct, confidence))
    assert math.isnan(metrics.e_aurc(answerable, abstained, correct, confidence))
    curve = metrics.risk_coverage_curve(answerable, abstained, correct, confidence)
    assert all(len(x) == 0 for x in curve)
    point = metrics.realized_at_cutoff(answerable, abstained, correct, confidence, -np.inf)
    assert point.n_answered == 0 and point.coverage == 0.0 and math.isnan(point.risk)


def test_execution_accuracy_nan_without_answerable_questions():
    assert math.isnan(metrics.execution_accuracy(*arrays((F, T, F), (F, F, F))))


# ---------------------------------------------------------------- all correct


def test_all_correct():
    answerable, abstained, correct = arrays(*[(T, F, T)] * 4)
    confidence = np.array([0.4, 0.3, 0.2, 0.1])
    assert metrics.coverage(abstained) == 1.0
    assert metrics.selective_risk(answerable, abstained, correct) == 0.0
    assert metrics.execution_accuracy(answerable, abstained, correct) == 1.0
    for c in (0, 10, "N"):
        assert metrics.reliability_score(answerable, abstained, correct, c) == pytest.approx(100.0)
    assert metrics.aurc(answerable, abstained, correct, confidence) == 0.0
    assert metrics.e_aurc(answerable, abstained, correct, confidence) == 0.0


# ---------------------------------------------------------------- AURC: perfect and worst rankings

# 4 answered answerable questions, 2 right and 2 wrong.
RANKED = arrays((T, F, T), (T, F, T), (T, F, F), (T, F, F))
DISTINCT = np.array([0.9, 0.8, 0.6, 0.4])


def test_perfect_ranking_has_e_aurc_zero():
    # right answers ranked first. top-k risks: k=1: 0, k=2: 0, k=3: 1/3, k=4: 2/4
    # AURC = (0 + 0 + 1/3 + 1/2) / 4 = 0.208333
    # Geifman Eq. 3 with n = 4, w = 2: (1/4)(1/(2+1) + 2/(2+2)) = the same 0.208333
    # (the paper's approximation r + (1-r)ln(1-r) = 0.5 + 0.5 ln 0.5 = 0.153 is far off at n = 4)
    assert metrics.aurc(*RANKED, DISTINCT) == pytest.approx((1 / 3 + 1 / 2) / 4)
    assert metrics.e_aurc(*RANKED, DISTINCT) == pytest.approx(0.0, abs=1e-12)


def test_worst_ranking():
    # wrong answers ranked first. top-k risks: 1/1, 2/2, 2/3, 2/4
    # AURC = (1 + 1 + 2/3 + 1/2) / 4 = 0.791667; E-AURC = 0.791667 - 0.208333 = 0.583333
    confidence = DISTINCT[::-1].copy()
    assert metrics.aurc(*RANKED, confidence) == pytest.approx((1 + 1 + 2 / 3 + 1 / 2) / 4)
    assert metrics.e_aurc(*RANKED, confidence) == pytest.approx((1 + 1 + 2 / 3 + 1 / 2) / 4 - (1 / 3 + 1 / 2) / 4)


def test_e_aurc_zero_for_a_perfect_ranking_of_many_questions():
    # Eq. 3 summed exactly by the code must match the AURC of a real perfect ranking.
    rng = np.random.default_rng(3)
    for n_right, n_wrong in [(1, 1), (7, 3), (0, 5), (5, 0), (180, 120)]:
        n = n_right + n_wrong
        correct = np.array([T] * n_right + [F] * n_wrong)
        confidence = np.sort(rng.random(n))[::-1]  # distinct, highest first
        data = (np.ones(n, bool), np.zeros(n, bool), correct, confidence)
        assert metrics.e_aurc(*data) == pytest.approx(0.0, abs=1e-12)
        if n_wrong:
            exact = sum(i / (n_right + i) for i in range(1, n_wrong + 1)) / n
            assert metrics.aurc(*data) == pytest.approx(exact)


def test_constant_confidence_gives_aurc_equal_to_the_error_rate():
    # one tie block of 4: every slot takes the full-coverage risk 2/4 -> AURC = 0.5
    assert metrics.aurc(*RANKED, np.full(4, 0.5)) == pytest.approx(0.5)


# ---------------------------------------------------------------- ties

# 5 answered answerable questions and 1 abstention. Confidences 0.9, then a 3-way tie at 0.7, then 0.2.
TIED = arrays((T, F, T), (T, F, T), (T, F, F), (T, F, T), (T, F, F), (T, T, F))
TIED_CONF = np.array([0.9, 0.7, 0.7, 0.7, 0.2, NAN])


def test_ties_form_one_curve_point():
    # cutoff 0.9: 1 answered, 0 wrong -> coverage 1/6, risk 0
    # cutoff 0.7: 4 answered (the whole tie block), 1 wrong -> coverage 4/6, risk 1/4
    # cutoff 0.2: 5 answered, 2 wrong -> coverage 5/6, risk 2/5. The abstention never enters.
    curve = metrics.risk_coverage_curve(*TIED, TIED_CONF)
    np.testing.assert_array_equal(curve.cutoff, [0.9, 0.7, 0.2])
    np.testing.assert_allclose(curve.coverage, [1 / 6, 4 / 6, 5 / 6])
    np.testing.assert_allclose(curve.risk, [0, 1 / 4, 2 / 5])
    np.testing.assert_array_equal(curve.n_answered, [1, 4, 5])
    np.testing.assert_array_equal(curve.n_wrong, [0, 1, 2])


def test_ties_aurc_by_block():
    # slots: 1 at risk 0, 3 in the tie block at the block's risk 1/4, 1 at 2/5; m = 5 answered
    # AURC = (0 + 3 x 1/4 + 2/5) / 5 = 1.15 / 5 = 0.23
    # perfect ranking, m = 5, w = 2: (1/5)(1/4 + 2/5) = 0.13 -> E-AURC = 0.10
    assert metrics.aurc(*TIED, TIED_CONF) == pytest.approx(0.23)
    assert metrics.e_aurc(*TIED, TIED_CONF) == pytest.approx(0.10)


def test_ties_aurc_ignores_the_input_order_of_tied_questions():
    # Breaking the tie (right, wrong, right) would give 0.19667 and (wrong, right, right) 0.29667;
    # the block convention gives 0.23 whatever order the tied questions arrive in.
    for order in ([0, 1, 2, 3, 4, 5], [0, 2, 1, 3, 4, 5], [0, 3, 2, 1, 4, 5], [5, 4, 3, 2, 1, 0]):
        shuffled = [x[order] for x in (*TIED, TIED_CONF)]
        assert metrics.aurc(*shuffled) == pytest.approx(0.23)


def test_tied_wrong_answers_make_e_aurc_positive():
    # right answers above, but the 2 wrong ones tied: slots 0, 0, 2/4, 2/4 -> AURC = 0.25
    # perfect ranking: (1/4)(1/3 + 2/4) = 0.208333 -> E-AURC = 0.041667
    confidence = np.array([0.9, 0.8, 0.3, 0.3])
    assert metrics.e_aurc(*RANKED, confidence) == pytest.approx(0.25 - (1 / 3 + 1 / 2) / 4)


def test_aurc_equals_the_area_under_the_step_curve():
    # AURC = sum over curve points of (block size / m) x risk, for random data with ties and abstentions
    rng = np.random.default_rng(7)
    n = 400
    answerable, abstained, correct = rng.random(n) < 0.7, rng.random(n) < 0.3, rng.random(n) < 0.6
    confidence = rng.integers(0, 12, n) / 11.0  # 12 levels, so many ties
    curve = metrics.risk_coverage_curve(answerable, abstained, correct, confidence)
    blocks = np.diff(curve.n_answered, prepend=0)
    expected = (blocks * curve.risk).sum() / curve.n_answered[-1]
    assert metrics.aurc(answerable, abstained, correct, confidence) == pytest.approx(expected)


# ---------------------------------------------------------------- abstentions and cutoffs


def test_abstained_questions_are_never_answered_at_any_cutoff():
    # the abstention carries the highest confidence of all, yet no cutoff answers it
    data = (*TIED[:3], TIED_CONF.copy())
    data[3][5] = 0.99
    curve = metrics.risk_coverage_curve(*data)
    assert curve.n_answered[-1] == 5
    assert curve.cutoff[0] == 0.9
    assert metrics.realized_at_cutoff(*data, -np.inf).n_answered == 5
    assert metrics.aurc(*data) == pytest.approx(0.23)


def test_realized_at_cutoff():
    # cutoff 0.5 admits 0.9 and the 0.7 block: 4 answered of 6, 1 wrong
    point = metrics.realized_at_cutoff(*TIED, TIED_CONF, 0.5)
    assert point.coverage == pytest.approx(4 / 6)
    assert point.risk == pytest.approx(1 / 4)
    assert (point.n_answered, point.n_wrong) == (4, 1)
    # a cutoff equal to a confidence admits it (at or above)
    assert metrics.realized_at_cutoff(*TIED, TIED_CONF, 0.7).n_answered == 4
    # a cutoff above every confidence answers nothing
    above = metrics.realized_at_cutoff(*TIED, TIED_CONF, 1.0)
    assert above.n_answered == 0 and math.isnan(above.risk)


def test_realized_at_cutoff_reproduces_every_curve_point():
    rng = np.random.default_rng(11)
    n = 300
    answerable, abstained, correct = rng.random(n) < 0.7, rng.random(n) < 0.25, rng.random(n) < 0.6
    confidence = np.round(rng.random(n), 2)
    curve = metrics.risk_coverage_curve(answerable, abstained, correct, confidence)
    for j, cutoff in enumerate(curve.cutoff):
        point = metrics.realized_at_cutoff(answerable, abstained, correct, confidence, cutoff)
        assert point.coverage == pytest.approx(curve.coverage[j])
        assert point.risk == pytest.approx(curve.risk[j])
        assert point.n_wrong == curve.n_wrong[j]


# ---------------------------------------------------------------- batches


def test_every_metric_on_a_stack_matches_row_by_row():
    # eval/bootstrap.py passes (B, n) stacks; each row must give the same value as a 1-D call.
    rng = np.random.default_rng(5)
    shape = (6, 50)
    answerable, abstained, correct = (rng.random(shape) < p for p in (0.7, 0.3, 0.6))
    abstained[0] = True  # a row with nothing answered
    confidence = np.where(abstained, np.nan, rng.integers(0, 5, shape) / 4.0)
    cases = {
        "coverage": (metrics.coverage, (abstained,)),
        "risk": (metrics.selective_risk, (answerable, abstained, correct)),
        "ex": (metrics.execution_accuracy, (answerable, abstained, correct)),
        "rs": (lambda a, b, c: metrics.reliability_score(a, b, c, "N"), (answerable, abstained, correct)),
        "aurc": (metrics.aurc, (answerable, abstained, correct, confidence)),
        "e_aurc": (metrics.e_aurc, (answerable, abstained, correct, confidence)),
        "cutoff": (
            lambda *a: metrics.realized_at_cutoff(*a, 0.5).risk,
            (answerable, abstained, correct, confidence),
        ),
    }
    for name, (fn, args) in cases.items():
        stacked = fn(*args)
        assert stacked.shape == (6,), name
        rows = [fn(*(x[i] for x in args)) for i in range(6)]
        np.testing.assert_allclose(stacked, rows, err_msg=name)


# ---------------------------------------------------------------- input validation


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError, match="shapes differ"):
        metrics.selective_risk(np.ones(5, bool), np.zeros(4, bool), np.ones(5, bool))
    with pytest.raises(ValueError, match="shapes differ"):
        metrics.aurc(np.ones(3, bool), np.zeros(3, bool), np.ones(3, bool), np.ones(2))


def test_non_boolean_flags_are_refused():
    with pytest.raises(TypeError, match="boolean"):
        metrics.coverage(np.array([0, 1, 1]))


def test_empty_input_is_refused():
    with pytest.raises(ValueError, match="at least 1 question"):
        metrics.coverage(np.zeros(0, bool))


def test_nan_confidence_only_allowed_on_abstentions():
    answerable, abstained, correct = arrays((T, F, T), (T, T, F))
    metrics.aurc(answerable, abstained, correct, np.array([0.5, NAN]))  # fine: the NaN is an abstention
    with pytest.raises(ValueError, match="NaN"):
        metrics.aurc(answerable, abstained, correct, np.array([NAN, 0.5]))


@pytest.mark.parametrize("c", [-1, float("nan"), float("inf"), "n", "10"])
def test_bad_penalty_is_refused(c):
    with pytest.raises(ValueError):
        metrics.reliability_score(*MIXED, c)


def test_nan_cutoff_is_refused():
    with pytest.raises(ValueError, match="cutoff"):
        metrics.realized_at_cutoff(*TIED, TIED_CONF, NAN)


def test_curve_needs_one_set_of_questions():
    stacked = [np.stack([x, x]) for x in (*RANKED, DISTINCT)]
    with pytest.raises(ValueError, match="1-D"):
        metrics.risk_coverage_curve(*stacked)
