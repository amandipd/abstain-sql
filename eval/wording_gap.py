"""Does a trained model beat the same model untrained with a word-spotter in front of it?

    python -m eval.wording_gap UNTRAINED.graded.jsonl TRAINED.graded.jsonl [TRAINED ...] [--split dev]

The word-spotter is eval/wording_baseline.py's gate: it reads only the question's words, never the schema, and declines
when they look like a question to decline. Its threshold is fit on one half of the topics and applied to the other. For
each trained model this prints RS(c) beside the gated untrained model's and the paired 95% bootstrap interval of the
gap. If the interval includes 0, the trained model has not shown it learned more than word-spotting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data import make_splits
from eval.bootstrap import paired_difference
from eval.wording_baseline import C_VALUES, crossfit_gate, fold_of_topics, read_jsonl, row_scores, train_gate


def mean_score(values: np.ndarray) -> np.ndarray:
    return 100 * values.mean(axis=-1)


def aligned(path: Path, ids: list[str]) -> list[str]:
    outcome = {r["question_id"]: r["outcome"] for r in read_jsonl(path)}
    return [outcome[i] for i in ids]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("untrained", type=Path)
    ap.add_argument("trained", type=Path, nargs="+")
    ap.add_argument("--split", default="dev")
    args = ap.parse_args(argv)
    gate = train_gate(make_splits.load_split("train"))
    questions = {r["question_id"]: r for r in make_splits.load_split(args.split)}
    ids = [r["question_id"] for r in read_jsonl(args.untrained) if r["question_id"] in questions]
    recs = [questions[i] for i in ids]
    answerable = np.array([r["kind"] == "answerable" for r in recs])
    score = np.array([gate.score(r["question"]) for r in recs])
    folds = fold_of_topics([(r["family"], r["topic"]) for r in recs])
    fold = np.array([folds[r["family"], r["topic"]] for r in recs])
    base = {c: row_scores(answerable, aligned(args.untrained, ids), c) for c in C_VALUES}
    gates, _ = crossfit_gate(score, {c: d - m for c, (m, d) in base.items()}, fold)
    gated = {c: np.where(gates[c], base[c][1], base[c][0]) for c in C_VALUES}
    for path in args.trained:
        outcome = aligned(path, ids)
        print(path.name.split("__")[0])
        for c in C_VALUES:
            mine = row_scores(answerable, outcome, c)[0]
            d = paired_difference(mean_score, [mine], [gated[c]])
            print(
                f"  c={c:g}: trained {mean_score(mine):.1f}, word-spotter + untrained {mean_score(gated[c]):.1f}, "
                f"gap {d.estimate:+.1f} ({d.low:+.1f} to {d.high:+.1f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
