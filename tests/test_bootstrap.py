"""The bootstrap covers a known value at about its stated rate, repeats exactly under a seed, and pairs correctly.

The simulations use loose bounds, several standard errors wide, so they fail only when something is
really broken.
"""

import math

import numpy as np
import pytest

from eval import bootstrap, metrics


def mixed_questions(n, rng):
    """Random answerable, abstained, correct, and confidence arrays for n questions."""
    answerable = rng.random(n) < 0.7
    abstained = rng.random(n) < 0.3
    correct = rng.random(n) < 0.6
    confidence = np.where(abstained, np.nan, rng.integers(0, 20, n) / 19.0)
    return answerable, abstained, correct, confidence


# ---------------------------------------------------------------- the interval covers a known value


def test_percentile_interval_covers_a_known_coverage_about_95_percent_of_the_time():
    # 300 simulated test sets of 201 questions, each abstained with probability 0.3, so the true
    # coverage is 0.7. A 95% interval should contain 0.7 in about 285 of the 300. The standard error
    # of that rate is sqrt(0.95 x 0.05 / 300) = 0.013, so 0.89 to 0.99 allows about 4 of them.
    # 201 rather than 200 keeps 0.7 off the grid of reachable values (k/201), so no interval
    # contains it only by landing exactly on it.
    rng = np.random.default_rng(2026)
    hits = 0
    for run in range(300):
        abstained = rng.random(201) < 0.3
        ci = bootstrap.percentile_ci(metrics.coverage, abstained, n_resamples=1000, rng=run)
        hits += ci.low <= 0.7 <= ci.high
    assert 0.89 <= hits / 300 <= 0.99


def test_estimate_is_the_metric_on_the_real_data():
    # 3 of 4 answered -> coverage 0.75, whatever the re-draws give
    abstained = np.array([False, False, False, True])
    ci = bootstrap.percentile_ci(metrics.coverage, abstained, n_resamples=50)
    assert ci.estimate == 0.75
    assert ci.low <= ci.estimate <= ci.high


def test_constant_data_gives_a_zero_width_interval():
    # every question answered right: every re-draw has risk 0
    ones = np.ones(30, bool)
    ci = bootstrap.percentile_ci(metrics.selective_risk, ones, ~ones, ones, n_resamples=200)
    assert (ci.estimate, ci.low, ci.high) == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------- determinism


def test_same_seed_gives_identical_replicates():
    data = mixed_questions(500, np.random.default_rng(0))
    first = bootstrap.percentile_ci(metrics.aurc, *data, n_resamples=300, rng=42)
    second = bootstrap.percentile_ci(metrics.aurc, *data, n_resamples=300, rng=42)
    other = bootstrap.percentile_ci(metrics.aurc, *data, n_resamples=300, rng=43)
    np.testing.assert_array_equal(first.replicates, second.replicates)
    assert (first.low, first.high) == (second.low, second.high)
    assert not np.array_equal(first.replicates, other.replicates)


def test_a_generator_works_as_the_seed():
    data = mixed_questions(100, np.random.default_rng(0))
    from_int = bootstrap.percentile_ci(metrics.selective_risk, *data[:3], n_resamples=100, rng=9)
    from_gen = bootstrap.percentile_ci(metrics.selective_risk, *data[:3], n_resamples=100, rng=np.random.default_rng(9))
    np.testing.assert_array_equal(from_int.replicates, from_gen.replicates)


def test_vectorized_and_one_at_a_time_agree_exactly():
    # Both paths consume the same random draws, so the batched metrics must match a plain loop.
    data = mixed_questions(300, np.random.default_rng(1))
    for metric in (metrics.aurc, metrics.e_aurc):
        fast = bootstrap.percentile_ci(metric, *data, n_resamples=200, rng=5)
        slow = bootstrap.percentile_ci(metric, *data, n_resamples=200, rng=5, vectorized=False)
        np.testing.assert_allclose(fast.replicates, slow.replicates)


def test_many_batches_give_the_requested_number_of_replicates():
    # 2,000 questions x 4 arrays means about 250 re-draws per batch, so 1,001 re-draws span 5 batches
    data = mixed_questions(2000, np.random.default_rng(2))
    ci = bootstrap.percentile_ci(metrics.aurc, *data, n_resamples=1001, rng=0)
    assert ci.replicates.shape == (1001,)


# ---------------------------------------------------------------- undefined re-draws


def test_nan_replicates_are_counted_and_left_out():
    # 1 answered question of 3. A re-draw misses it with probability (2/3)^3 = 8/27 = 0.296, and then
    # selective risk is NaN. With 5,000 re-draws the share's standard error is 0.0065.
    answerable = np.array([True, True, True])
    abstained = np.array([False, True, True])
    correct = np.array([True, False, False])
    ci = bootstrap.percentile_ci(metrics.selective_risk, answerable, abstained, correct, n_resamples=5000)
    assert ci.n_undefined / 5000 == pytest.approx(8 / 27, abs=0.03)
    assert (ci.low, ci.high) == (0.0, 0.0)


def test_every_replicate_undefined_gives_a_nan_interval():
    everything_abstained = np.ones(5, bool)
    ci = bootstrap.percentile_ci(
        metrics.selective_risk, ~everything_abstained, everything_abstained, everything_abstained, n_resamples=20
    )
    assert math.isnan(ci.estimate) and math.isnan(ci.low) and math.isnan(ci.high)
    assert ci.n_undefined == 20


# ---------------------------------------------------------------- paired difference


def test_a_model_compared_with_itself_differs_by_zero():
    data = mixed_questions(400, np.random.default_rng(3))
    diff = bootstrap.paired_difference(metrics.aurc, data, data, n_resamples=500)
    assert diff.estimate == 0.0
    assert (diff.low, diff.high) == (0.0, 0.0)
    assert np.all(diff.replicates == 0.0)
    assert diff.share_at_or_below_zero == 1.0


def test_a_model_always_right_beats_one_always_wrong_on_every_redraw():
    # every question answerable and answered; A always right, B always wrong:
    # execution accuracy 1 - 0 = 1 on every re-draw, so the share at or below 0 is 0
    n = 50
    answerable, answered = np.ones(n, bool), np.zeros(n, bool)
    a = (answerable, answered, np.ones(n, bool))
    b = (answerable, answered, np.zeros(n, bool))
    diff = bootstrap.paired_difference(metrics.execution_accuracy, a, b, n_resamples=300)
    assert (diff.estimate, diff.low, diff.high) == (1.0, 1.0, 1.0)
    assert diff.share_at_or_below_zero == 0.0


def test_pairing_is_tighter_than_separate_intervals():
    # B is A with 10 of 400 right answers turned wrong. Paired re-draws keep the shared questions
    # aligned, so the difference's interval is far narrower than either model's own interval.
    rng = np.random.default_rng(4)
    n = 400
    answerable, abstained = np.ones(n, bool), np.zeros(n, bool)
    correct_a = rng.random(n) < 0.6
    correct_b = correct_a.copy()
    correct_b[np.flatnonzero(correct_a)[:10]] = False
    a, b = (answerable, abstained, correct_a), (answerable, abstained, correct_b)
    diff = bootstrap.paired_difference(metrics.execution_accuracy, a, b, n_resamples=2000)
    alone = bootstrap.percentile_ci(metrics.execution_accuracy, *a, n_resamples=2000)
    assert diff.estimate == pytest.approx(10 / n)
    assert (diff.high - diff.low) < 0.5 * (alone.high - alone.low)
    assert diff.share_at_or_below_zero < 0.01


def test_paired_needs_the_same_questions():
    with pytest.raises(ValueError, match="same questions"):
        bootstrap.paired_difference(metrics.coverage, (np.zeros(5, bool),), (np.zeros(4, bool),))


# ---------------------------------------------------------------- hierarchical: seeds, then questions


def test_seeds_are_redrawn():
    # seed A answers everything (coverage 1), seed B nothing (coverage 0). With 2 seeds a re-draw
    # holds (A, A), (A, B), (B, A), or (B, B), so its mean coverage is 1, 0.5, or 0 with
    # probabilities 1/4, 1/2, 1/4. With 4,000 re-draws each share's standard error is under 0.008.
    abstained = np.array([[False] * 20, [True] * 20])
    ci = bootstrap.hierarchical_ci(metrics.coverage, abstained, n_resamples=4000)
    assert ci.estimate == 0.5
    values, counts = np.unique(ci.replicates, return_counts=True)
    np.testing.assert_array_equal(values, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(counts / 4000, [0.25, 0.5, 0.25], atol=0.04)


def test_questions_are_redrawn_within_seeds():
    # 1 seed: the interval comes from re-drawing questions alone, so it must have width
    abstained = np.random.default_rng(6).random((1, 300)) < 0.3
    ci = bootstrap.hierarchical_ci(metrics.coverage, abstained, n_resamples=1000)
    assert ci.high - ci.low > 0.05


def test_shared_questions_keep_the_spread_that_per_seed_questions_divide():
    # 2 identical seeds. Shared re-draws score both seeds on one question set, so their mean has the
    # spread of 1 seed. Per-seed re-draws average 2 independent question sets, halving the variance.
    # Expected variance ratio 2; 2,000 re-draws each put it within about 1.6 to 2.5.
    one_seed = np.random.default_rng(7).random(300) < 0.3
    abstained = np.stack([one_seed, one_seed])
    shared = bootstrap.hierarchical_ci(metrics.coverage, abstained, n_resamples=2000, rng=1)
    per_seed = bootstrap.hierarchical_ci(metrics.coverage, abstained, n_resamples=2000, rng=1, questions="per_seed")
    ratio = shared.replicates.var() / per_seed.replicates.var()
    assert 1.6 <= ratio <= 2.5


def test_one_dimensional_arrays_are_shared_by_every_seed():
    # answerable is a property of the question, so it may be passed once for all seeds
    rng = np.random.default_rng(8)
    answerable = rng.random(200) < 0.7
    abstained = rng.random((3, 200)) < 0.3
    correct = rng.random((3, 200)) < 0.6
    ci = bootstrap.hierarchical_ci(metrics.selective_risk, answerable, abstained, correct, n_resamples=300)
    per_seed = [metrics.selective_risk(answerable, abstained[s], correct[s]) for s in range(3)]
    assert ci.estimate == pytest.approx(np.mean(per_seed))
    assert ci.low <= ci.estimate <= ci.high


def test_hierarchical_vectorized_and_one_at_a_time_agree():
    rng = np.random.default_rng(9)
    answerable = rng.random(150) < 0.7
    abstained = rng.random((2, 150)) < 0.3
    correct = rng.random((2, 150)) < 0.6
    confidence = np.where(abstained, np.nan, rng.random((2, 150)))
    args = (metrics.aurc, answerable, abstained, correct, confidence)
    fast = bootstrap.hierarchical_ci(*args, n_resamples=100, rng=3)
    slow = bootstrap.hierarchical_ci(*args, n_resamples=100, rng=3, vectorized=False)
    np.testing.assert_allclose(fast.replicates, slow.replicates)


def test_hierarchical_refuses_mismatched_seeds_or_questions():
    with pytest.raises(ValueError, match="same seeds"):
        bootstrap.hierarchical_ci(metrics.coverage, np.zeros((2, 5), bool), np.zeros((3, 5), bool))
    with pytest.raises(ValueError, match="same seeds"):
        bootstrap.hierarchical_ci(metrics.coverage, np.zeros((2, 5), bool), np.zeros(4, bool))
    with pytest.raises(ValueError, match="shared"):
        bootstrap.hierarchical_ci(metrics.coverage, np.zeros((2, 5), bool), questions="nested")


# ---------------------------------------------------------------- input validation


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError, match="common"):
        bootstrap.percentile_ci(metrics.selective_risk, np.ones(5, bool), np.zeros(4, bool), np.ones(5, bool))


@pytest.mark.parametrize("confidence", [0, 1, 1.5, -0.1])
def test_confidence_must_lie_between_0_and_1(confidence):
    with pytest.raises(ValueError, match="confidence"):
        bootstrap.percentile_ci(metrics.coverage, np.zeros(5, bool), confidence=confidence)


@pytest.mark.parametrize("n_resamples", [0, -5, 2.5])
def test_resample_count_must_be_a_positive_whole_number(n_resamples):
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap.percentile_ci(metrics.coverage, np.zeros(5, bool), n_resamples=n_resamples)


def test_a_metric_that_ignores_the_batch_axis_is_caught():
    def overall_share(abstained):  # reduces over every axis, not just the last
        return float(np.mean(~abstained))

    with pytest.raises(ValueError, match="vectorized=False"):
        bootstrap.percentile_ci(overall_share, np.zeros(5, bool), n_resamples=10)
    ci = bootstrap.percentile_ci(overall_share, np.zeros(5, bool), n_resamples=10, vectorized=False)
    assert ci.estimate == 1.0
