"""Bootstrap error bars for any metric: over questions, over seeds and questions, and paired. See plan.md step 12.1.

A bootstrap re-draws the test questions with replacement many times, recomputes the metric on each
re-draw, and reads the error bar off the spread of those values. I use the percentile interval: the 95%
interval runs from the 2.5th to the 97.5th percentile of the re-drawn values.

Every function takes a metric and the per-question arrays it needs, in the order it takes them:

    percentile_ci(metrics.selective_risk, answerable, abstained, correct)
    percentile_ci(lambda a, ab, c: metrics.reliability_score(a, ab, c, "N"), answerable, abstained, correct)

The metric must reduce over the last axis, so a (B, n) stack of re-drawn question sets gives B values in
one call; every function in eval/metrics.py does. That lets me evaluate a few hundred re-draws at once
instead of looping in Python: 10,000 re-draws of 3,000 questions take seconds. For a metric that handles
only 1-D arrays, pass vectorized=False and I call it once per re-draw instead.

Some metrics are undefined on some re-draws: selective risk is NaN when a re-draw holds no answered
question. I keep those NaN values in `replicates`, count them in `n_undefined`, and compute the interval
from the rest. A large count means the interval describes only the re-draws where the metric exists, so
check it before quoting the interval.

The seed-and-question design follows the Multi-Bootstrap of Sellam et al., "The MultiBERTs: BERT
Reproductions for Robustness Analysis", ICLR 2022, arXiv:2106.16163, Section 3.2, fetched and read on
2026-12-01: each re-draw picks seeds with replacement and one set of questions with replacement, scores
every picked seed on that same set, and averages over seeds. Its p-value for a paired comparison is the
share of re-draws where the difference falls on the wrong side of 0.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = ["Difference", "Interval", "hierarchical_ci", "paired_difference", "percentile_ci"]

# Array elements gathered per batch of re-draws: about 16 MB per array, small enough for the laptop.
_BATCH_ELEMENTS = 2_000_000


@dataclass(frozen=True)
class Interval:
    """A metric's value on the real data and its percentile interval.

    `estimate` is the metric on the questions as given, not the mean of the re-draws. `replicates` holds
    the metric on each re-draw, NaN where it was undefined; `low` and `high` come from the defined ones.
    """

    estimate: float
    low: float
    high: float
    confidence: float
    replicates: np.ndarray

    @property
    def n_undefined(self) -> int:
        """How many re-draws gave NaN and were left out of the interval."""
        return int(np.isnan(self.replicates).sum())


@dataclass(frozen=True)
class Difference:
    """Model A's metric minus model B's on the same questions, with its interval.

    `share_at_or_below_zero` is the share of defined re-draws where A minus B is 0 or below. When higher
    is better (accuracy, coverage, RS), it is a one-sided p-value for "A beats B": small means the win
    holds up under re-drawing. When lower is better (selective risk, AURC), swap A and B, so the model
    claimed to be better comes second.
    """

    estimate: float
    low: float
    high: float
    confidence: float
    share_at_or_below_zero: float
    replicates: np.ndarray

    @property
    def n_undefined(self) -> int:
        """How many re-draws gave NaN and were left out of the interval and the share."""
        return int(np.isnan(self.replicates).sum())


def percentile_ci(
    metric: Callable[..., object],
    *arrays,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    rng: np.random.Generator | int = 0,
    vectorized: bool = True,
) -> Interval:
    """Percentile interval for a metric over questions, from one model run.

    Each re-draw picks n of the n questions with replacement and keeps every array aligned, so a
    question's answerable, abstained, correct, and confidence values travel together. `rng` is a seed or
    a numpy Generator; the same seed gives the same re-draws and the same interval.
    """
    _check_settings(n_resamples, confidence)
    data, n = _per_question(arrays, "arrays")
    gen = np.random.default_rng(rng)
    estimate = float(_evaluate(metric, [a[None] for a in data], vectorized)[0])
    replicates = np.concatenate(
        [
            _evaluate(metric, [a[idx] for a in data], vectorized)
            for idx in (gen.integers(0, n, size=(b, n)) for b in _batches(n_resamples, n * len(data)))
        ]
    )
    return _interval(estimate, replicates, confidence)


def hierarchical_ci(
    metric: Callable[..., object],
    *arrays,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    rng: np.random.Generator | int = 0,
    questions: Literal["shared", "per_seed"] = "shared",
    vectorized: bool = True,
) -> Interval:
    """Percentile interval for a metric averaged over training seeds, re-drawing seeds and questions.

    Each array has shape (S, n): one row per seed, the same n questions in the same order in every row.
    A 1-D array of n is shared by every seed, which suits `answerable`. Each re-draw picks S seeds with
    replacement, then re-draws questions, scores each picked seed, and averages the S scores. The
    estimate is the plain mean over seeds of the metric on the full question set.

    `questions` decides how questions are re-drawn, and the two settings answer different questions:

    - "shared" (the default) picks one set of questions per re-draw and scores every picked seed on it,
      the Multi-Bootstrap design (Sellam et al. 2022, Section 3.2). Every seed answers the same test
      questions, so a hard question is hard for all of them; sharing the re-draw keeps that, and the
      interval covers both a fresh test set and fresh seeds.
    - "per_seed" re-draws questions separately for each picked seed, the literal reading of plan step
      12.1. It treats each seed's questions as an independent sample, which they are not here, so its
      question-level spread shrinks by about the number of seeds and the interval comes out too narrow.

    With 2 seeds, a re-draw holds seeds (A, A), (A, B), or (B, B), so the seed part of the interval is
    coarse; plan step 12.2 reports both seeds as well.
    """
    _check_settings(n_resamples, confidence)
    if questions not in ("shared", "per_seed"):
        raise ValueError(f'questions must be "shared" or "per_seed", got {questions!r}')
    data, n_seeds, n = _per_seed(arrays)
    gen = np.random.default_rng(rng)
    estimate = float(np.mean(_evaluate(metric, data, vectorized)))
    batches = []
    for b in _batches(n_resamples, n_seeds * n * len(data)):
        seeds = gen.integers(0, n_seeds, size=(b, n_seeds, 1))
        picks = gen.integers(0, n, size=(b, 1 if questions == "shared" else n_seeds, n))
        batches.append(_evaluate(metric, [a[seeds, picks] for a in data], vectorized).mean(axis=-1))
    return _interval(estimate, np.concatenate(batches), confidence)


def paired_difference(
    metric: Callable[..., object],
    a: Sequence,
    b: Sequence,
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    rng: np.random.Generator | int = 0,
    vectorized: bool = True,
) -> Difference:
    """Paired bootstrap of metric(A) minus metric(B), where both models answered the same questions.

    `a` and `b` are each model's per-question arrays in the metric's argument order, aligned so entry i
    is the same question in both. Each re-draw picks one set of questions and scores both models on it,
    so the luck of which questions were drawn cancels in the difference; that is what makes a paired
    comparison tighter than two separate intervals. A model compared with itself gives 0 on every re-draw.
    """
    _check_settings(n_resamples, confidence)
    data_a, n = _per_question(a, "a")
    data_b, n_b = _per_question(b, "b")
    if n_b != n:
        raise ValueError(f"both models must answer the same questions, but a has {n} and b has {n_b}")
    gen = np.random.default_rng(rng)

    def score(data, idx):
        return _evaluate(metric, [x[idx] for x in data], vectorized)

    full = np.arange(n)[None]
    estimate = float(score(data_a, full)[0] - score(data_b, full)[0])
    batches = []
    for size in _batches(n_resamples, n * (len(data_a) + len(data_b))):
        idx = gen.integers(0, n, size=(size, n))
        batches.append(score(data_a, idx) - score(data_b, idx))
    replicates = np.concatenate(batches)
    interval = _interval(estimate, replicates, confidence)
    defined = replicates[~np.isnan(replicates)]
    share = float(np.mean(defined <= 0)) if defined.size else float("nan")
    return Difference(estimate, interval.low, interval.high, confidence, share, replicates)


# ---------------------------------------------------------------- internals


def _check_settings(n_resamples: int, confidence: float) -> None:
    if not isinstance(n_resamples, int | np.integer) or n_resamples < 1:
        raise ValueError(f"n_resamples must be a whole number of at least 1, got {n_resamples!r}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must lie strictly between 0 and 1, got {confidence!r}")


def _per_question(arrays: Sequence, label: str) -> tuple[list[np.ndarray], int]:
    """1-D arrays of one common length n >= 1."""
    data = [np.asarray(x) for x in arrays]
    if not data:
        raise ValueError(f"{label}: pass at least 1 per-question array")
    shapes = [x.shape for x in data]
    if any(len(s) != 1 for s in shapes) or len(set(shapes)) > 1 or shapes[0][0] == 0:
        raise ValueError(f"{label}: need 1-D arrays of one common, nonzero length, got shapes {shapes}")
    return data, shapes[0][0]


def _per_seed(arrays: Sequence) -> tuple[list[np.ndarray], int, int]:
    """(S, n) arrays, with 1-D arrays of n broadcast across the S seeds."""
    data = [np.asarray(x) for x in arrays]
    if not data:
        raise ValueError("pass at least 1 per-question array")
    shapes = [x.shape for x in data]
    if any(x.ndim not in (1, 2) for x in data):
        raise ValueError(f"need (seeds, questions) or (questions,) arrays, got shapes {shapes}")
    n_values = {s[-1] for s in shapes}
    seed_counts = {s[0] for s in shapes if len(s) == 2}
    if len(n_values) > 1 or len(seed_counts) > 1:
        raise ValueError(f"every array needs the same seeds and the same questions, got shapes {shapes}")
    n = n_values.pop()
    n_seeds = seed_counts.pop() if seed_counts else 1
    if n == 0 or n_seeds == 0:
        raise ValueError(f"need at least 1 seed and 1 question, got shapes {shapes}")
    return [np.broadcast_to(x, (n_seeds, n)) for x in data], n_seeds, n


def _batches(n_resamples: int, elements_per_resample: int) -> Iterator[int]:
    """Batch sizes that sum to n_resamples, each gathering at most about _BATCH_ELEMENTS elements."""
    size = max(1, _BATCH_ELEMENTS // elements_per_resample)
    for start in range(0, n_resamples, size):
        yield min(size, n_resamples - start)


def _evaluate(metric: Callable[..., object], batch: list[np.ndarray], vectorized: bool) -> np.ndarray:
    """The metric on arrays of shape (..., n): one value per leading index."""
    lead = batch[0].shape[:-1]
    if vectorized:
        values = np.asarray(metric(*batch), dtype=float)
        if values.shape != lead:
            raise ValueError(
                f"the metric returned shape {values.shape} for inputs of shape {batch[0].shape}; it must reduce "
                "over the last axis only, or pass vectorized=False to call it once per re-draw"
            )
        return values
    values = np.empty(lead)
    for pos in np.ndindex(lead):
        values[pos] = metric(*(x[pos] for x in batch))
    return values


def _interval(estimate: float, replicates: np.ndarray, confidence: float) -> Interval:
    defined = replicates[~np.isnan(replicates)]
    if defined.size == 0:
        low = high = float("nan")
    else:
        low, high = np.percentile(defined, [50 * (1 - confidence), 50 * (1 + confidence)])
    return Interval(estimate, float(low), float(high), confidence, replicates)
