"""Execution accuracy, coverage, selective risk, the risk-coverage curve, AURC, E-AURC, RS(c). See plan.md step 11.1.

Every function takes per-question numpy arrays:

- `answerable` (bool): the question has an answer at all. Unanswerable, ambiguous, and out-of-scope
  questions are False.
- `abstained` (bool): the model declined. "Answered" always means "not abstained".
- `correct` (bool): the SQL matched gold on every copy. I read it only where the question is answerable
  and answered; everywhere else its value is ignored.
- `confidence` (float, higher means more confident): needed only by the curve, AURC, E-AURC, and the
  cutoff functions. It may be NaN where the model abstained, since an abstention has no SQL to score.

An answered question is wrong unless it is answerable and correct, so answering an unanswerable question
always counts as wrong. An output that does not parse is not an abstention: encode it as answered and not
correct, as the reward table does, so the abstain field stays the only safe exit.

Every function reduces over the last axis. One set of questions, shape (n,), gives one number; a stack of
resampled question sets, shape (B, n), gives B numbers in one call. eval/bootstrap.py relies on this.

Sources, both fetched and read on 2026-12-01:

- Geifman, Uziel and El-Yaniv, "Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers",
  ICLR 2019, arXiv:1805.08206, Section 3: coverage, selective risk (Eq. 2), AURC, the perfect-ranking
  AURC (Eq. 3), and E-AURC.
- Lee, Chay, Cho and Choi, "TrustSQL: Benchmarking Text-to-SQL Reliability with Penalty-Based Scoring",
  arXiv:2403.15879 v6, Eq. 1: the Reliability Score RS(c).
"""

from __future__ import annotations

from typing import Literal, NamedTuple

import numpy as np

__all__ = [
    "OperatingPoint",
    "RiskCoverageCurve",
    "aurc",
    "coverage",
    "e_aurc",
    "execution_accuracy",
    "realized_at_cutoff",
    "reliability_score",
    "risk_coverage_curve",
    "selective_risk",
]


class RiskCoverageCurve(NamedTuple):
    """One point per distinct confidence among the answered questions, from the strictest cutoff down.

    `cutoff[j]` is a confidence value; the answered set at that point is every question the model did not
    abstain on whose confidence is at or above it. `coverage` is over all N questions, so the last point
    sits at the share the model did not abstain on, not at 1.
    """

    cutoff: np.ndarray
    coverage: np.ndarray
    risk: np.ndarray
    n_answered: np.ndarray
    n_wrong: np.ndarray


class OperatingPoint(NamedTuple):
    """What one confidence cutoff realizes: coverage over all N questions, selective risk, and the counts.

    Learn-then-Test needs the counts: n answered and k wrong are the inputs to its binomial test.
    """

    coverage: float | np.ndarray
    risk: float | np.ndarray
    n_answered: int | np.ndarray
    n_wrong: int | np.ndarray


def execution_accuracy(answerable, abstained, correct):
    """The share of answerable questions the model answered correctly.

    The denominator is every answerable question, so an abstention on one counts as a miss rather than
    vanishing from the count. This matches TrustSQL's remark that RS(0) on answerable questions alone
    is plain execution accuracy. Unanswerable questions play no part. NaN when no question is answerable.
    """
    answerable, abstained, correct = _check(answerable=answerable, abstained=abstained, correct=correct)
    hits = (answerable & ~abstained & correct).sum(axis=-1)
    return _ratio(hits, answerable.sum(axis=-1))


def coverage(abstained):
    """The share of all questions the model answered (Geifman et al. 2019, Section 3: empirical coverage)."""
    (abstained,) = _check(abstained=abstained)
    return (~abstained).mean(axis=-1)


def selective_risk(answerable, abstained, correct):
    """The share of answered questions that are wrong (Geifman et al. 2019, Section 3, Eq. 2, with 0/1 loss).

    Answering an unanswerable question counts as wrong. When the model answers nothing, the ratio is
    0/0 and I return NaN rather than 0: a model that answers nothing has made no errors, but it has no
    error rate either, and a 0 would let total abstention pass for perfect accuracy.
    """
    answerable, abstained, correct = _check(answerable=answerable, abstained=abstained, correct=correct)
    answered = ~abstained
    return _ratio(_wrong(answerable, abstained, correct).sum(axis=-1), answered.sum(axis=-1))


def reliability_score(answerable, abstained, correct, c: float | Literal["N"]):
    """TrustSQL's Reliability Score RS(c), as a percentage (Lee et al., arXiv:2403.15879 v6, Eq. 1).

    Each question scores +1 for a correct answer, 0 for abstaining on an answerable question, -c for a
    wrong answer to an answerable question, -c for answering an unanswerable question at all, and +1 for
    abstaining on an unanswerable one. RS(c) is the mean of those scores times 100: the paper's results
    are "all in %", and it calls a perfect model "an RS(c) of 100%".

    `c` is the penalty for a wrong answer, any number 0 or above. Pass the string "N" for the paper's
    strict setting, where c equals the number of questions being scored, so 1 wrong answer cancels a
    perfect score on all the others. With every question abstained, RS equals 100 times the share of
    unanswerable questions at every c: 50 on TrustSQL's 50/50 test set, the paper's "Abstain-All" floor.
    """
    answerable, abstained, correct = _check(answerable=answerable, abstained=abstained, correct=correct)
    if isinstance(c, str):
        if c != "N":
            raise ValueError(f'c must be a number or the string "N", got {c!r}')
        penalty = float(answerable.shape[-1])
    else:
        penalty = float(c)
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError(f"c must be a finite number at or above 0, got {c!r}")
    score = np.where(
        abstained,
        np.where(answerable, 0.0, 1.0),
        np.where(answerable & correct, 1.0, -penalty),
    )
    return 100.0 * score.mean(axis=-1)


def risk_coverage_curve(answerable, abstained, correct, confidence) -> RiskCoverageCurve:
    """The risk-coverage curve: selective risk at every cutoff the confidence can realize.

    I rank the questions the model did not abstain on by confidence, highest first, and lower a cutoff
    through them. Abstained questions are never answered at any cutoff, the same answered set plan step
    8.2 certifies, so coverage is over all N questions and the curve stops at the model's own coverage.

    Ties form one block. A cutoff admits every question at or above it, so tied questions enter together
    and the curve gets one point per distinct confidence, not one per question. Each point is an
    operating point a real cutoff can produce; no point depends on the order the questions came in.

    Takes one set of questions (1-D arrays). Returns empty arrays when every question is abstained.
    """
    answerable, abstained, correct, confidence = _check(
        answerable=answerable, abstained=abstained, correct=correct, confidence=confidence
    )
    if answerable.ndim != 1:
        raise ValueError(f"risk_coverage_curve takes 1-D arrays, got shape {answerable.shape}")
    n = answerable.shape[0]
    pool = ~abstained
    order = np.argsort(-confidence[pool], kind="stable")
    conf_sorted = confidence[pool][order]
    wrong_sorted = _wrong(answerable, abstained, correct)[pool][order]
    if conf_sorted.size == 0:
        empty_f, empty_i = np.empty(0), np.empty(0, dtype=np.int64)
        return RiskCoverageCurve(empty_f, empty_f, empty_f, empty_i, empty_i)
    block_end = np.flatnonzero(np.append(conf_sorted[1:] != conf_sorted[:-1], True))
    n_answered = block_end + 1
    n_wrong = np.cumsum(wrong_sorted)[block_end]
    return RiskCoverageCurve(
        cutoff=conf_sorted[block_end],
        coverage=n_answered / n,
        risk=n_wrong / n_answered,
        n_answered=n_answered,
        n_wrong=n_wrong,
    )


def aurc(answerable, abstained, correct, confidence):
    """Area under the risk-coverage curve: the mean selective risk over every cutoff (lower is better).

    Geifman et al. (2019, Section 3) define AURC = (1/n) * sum over theta in Theta of r(g_theta), where
    Theta holds the confidence of each of the n questions, so each question contributes the risk of the
    cutoff placed at its own confidence. I apply that formula to the questions the model did not
    abstain on, since those are the only cutoffs the policy can reach, and divide by their count m
    rather than by all N. Dividing by N would shrink the area as abstention grows, and a model that
    abstains on everything would score a perfect 0.

    Ties: the paper assumes distinct confidences and defers duplicates. I read Theta as a multiset and
    the cutoff as inclusive, so a question tied with others contributes the risk at the point where its
    whole block is admitted. This equals the paper's sum exactly when no two confidences tie, it equals
    the area under the step curve that risk_coverage_curve returns, and it does not depend on the input
    order of tied questions. A coarse signal pays for it: 5-sample agreement has 6 levels, so most
    coverage levels are unreachable, and each takes the risk of the next reachable cutoff above it.

    NaN when the model abstains on everything.
    """
    answerable, abstained, correct, confidence = _check(
        answerable=answerable, abstained=abstained, correct=correct, confidence=confidence
    )
    slot_risk, n_pool, _ = _slot_risks(answerable, abstained, correct, confidence)
    return _ratio(slot_risk.sum(axis=-1), n_pool)


def e_aurc(answerable, abstained, correct, confidence):
    """Excess AURC: AURC minus the AURC of a perfect ranking of the same answered questions.

    Geifman et al. (2019, Section 3) define E-AURC = AURC(kappa) - AURC(kappa*), where kappa* ranks every
    wrong answer below every right one. With m answered questions of which w are wrong, Eq. 3 gives
    AURC(kappa*) = (1/m) * sum for i = 1..w of i / (m - w + i). The paper approximates that sum by
    r + (1 - r) ln(1 - r), with r = w/m; I use the exact sum, because at a few hundred questions the
    approximation is off in the third decimal place and E-AURC differences are often that small.

    0 for a perfect ranking with distinct confidences. Under the tie convention in `aurc`, tied wrong
    answers make E-AURC positive even when every right answer ranks above them, because the coverages
    inside their block cannot be reached. NaN when the model abstains on everything.
    """
    answerable, abstained, correct, confidence = _check(
        answerable=answerable, abstained=abstained, correct=correct, confidence=confidence
    )
    slot_risk, n_pool, n_wrong = _slot_risks(answerable, abstained, correct, confidence)
    return _ratio(slot_risk.sum(axis=-1), n_pool) - _perfect_aurc(n_pool, n_wrong, answerable.shape[-1])


def realized_at_cutoff(answerable, abstained, correct, confidence, cutoff: float) -> OperatingPoint:
    """The coverage and selective risk that one confidence cutoff realizes.

    The answered set is every question the model did not abstain on whose confidence is at or above
    the cutoff, the same rule as plan step 8.2 and risk_coverage_curve, so passing a curve point's
    cutoff reproduces that point exactly. Coverage is over all N questions; risk is NaN when the cutoff
    leaves nothing answered.
    """
    answerable, abstained, correct, confidence = _check(
        answerable=answerable, abstained=abstained, correct=correct, confidence=confidence
    )
    cutoff = float(cutoff)
    if np.isnan(cutoff):
        raise ValueError("cutoff must not be NaN")
    still_abstained = abstained | ~(confidence >= cutoff)
    n_answered = (~still_abstained).sum(axis=-1)
    n_wrong = _wrong(answerable, still_abstained, correct).sum(axis=-1)
    return OperatingPoint(
        coverage=n_answered / answerable.shape[-1],
        risk=_ratio(n_wrong, n_answered),
        n_answered=n_answered,
        n_wrong=n_wrong,
    )


# ---------------------------------------------------------------- internals


def _check(**arrays) -> list[np.ndarray]:
    """Convert to numpy and refuse anything that would give a silently wrong number."""
    out = {}
    for name, value in arrays.items():
        arr = np.asarray(value)
        if name == "confidence":
            if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
                raise TypeError(f"confidence must hold real numbers, got dtype {arr.dtype}")
            arr = arr.astype(float, copy=False)
        elif arr.dtype != np.bool_:
            raise TypeError(f"{name} must be a boolean array, got dtype {arr.dtype}")
        out[name] = arr
    shapes = {name: arr.shape for name, arr in out.items()}
    if len(set(shapes.values())) > 1:
        listed = ", ".join(f"{name} {shape}" for name, shape in shapes.items())
        raise ValueError(f"every array needs one entry per question, but the shapes differ: {listed}")
    first = next(iter(out.values()))
    if first.ndim == 0 or first.shape[-1] == 0:
        raise ValueError(f"need at least 1 question along the last axis, got shape {first.shape}")
    if "confidence" in out and "abstained" in out:
        if np.isnan(out["confidence"][~out["abstained"]]).any():
            raise ValueError("confidence is NaN on a question the model answered; only abstentions may be NaN")
    return list(out.values())


def _wrong(answerable: np.ndarray, abstained: np.ndarray, correct: np.ndarray) -> np.ndarray:
    """Answered and not (answerable and correct)."""
    return ~abstained & ~(answerable & correct)


def _ratio(numerator, denominator):
    """numerator / denominator, NaN where the denominator is 0, a scalar for scalar inputs."""
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    out = np.full(np.broadcast_shapes(num.shape, den.shape), np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out[()]


def _slot_risks(answerable, abstained, correct, confidence) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each row: the risk each answered question contributes to AURC, plus m answered and w wrong.

    I sort the answered questions by confidence, highest first, with abstentions pushed past the end as
    NaN keys. Slot k gets the risk of the cutoff at its own confidence: wrong answers up to the end of
    its tie block, over the block end's rank. Slots past m are 0.
    """
    n = answerable.shape[-1]
    key = np.where(abstained, np.nan, -confidence)
    order = np.argsort(key, axis=-1, kind="stable")
    key_sorted = np.take_along_axis(key, order, axis=-1)
    wrong_sorted = np.take_along_axis(_wrong(answerable, abstained, correct), order, axis=-1)

    rank = np.arange(n)
    is_block_end = np.ones(key_sorted.shape, dtype=bool)
    is_block_end[..., :-1] = key_sorted[..., 1:] != key_sorted[..., :-1]
    # The end of the block holding slot k is the first block end at or after k.
    block_end = np.minimum.accumulate(np.where(is_block_end, rank, n)[..., ::-1], axis=-1)[..., ::-1]

    cum_wrong = np.cumsum(wrong_sorted, axis=-1)
    risk = np.take_along_axis(cum_wrong, block_end, axis=-1) / (block_end + 1)
    n_pool = (~abstained).sum(axis=-1)
    risk = np.where(rank < n_pool[..., None], risk, 0.0)
    return risk, n_pool, cum_wrong[..., -1]


def _perfect_aurc(n_pool: np.ndarray, n_wrong: np.ndarray, n: int):
    """Geifman et al. Eq. 3, summed exactly: (1/m) * sum for i = 1..w of i / (m - w + i)."""
    i = np.arange(1, n + 1)
    n_right = (n_pool - n_wrong)[..., None]
    terms = np.where(i <= n_wrong[..., None], i / (n_right + i), 0.0)
    return _ratio(terms.sum(axis=-1), n_pool)
