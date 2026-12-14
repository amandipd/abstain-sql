"""A wording-gated reliability baseline: decline from the question's words alone, otherwise answer.

A trained model could score well by spotting decline words rather than reading the schema. This baseline
measures how far that shortcut alone gets. It trains the "any decline vs answerable" naive Bayes classifier
from experiments/wording_tells/probe.py (it counts words and word pairs, never the schema) on the train
split's question text. Then, for each question in a graded run, it gates: if the classifier's decline score
is at or above a threshold, the baseline declines; otherwise it keeps the untrained model's graded answer.
A trained model that beats this clearly has learned more than word-spotting.

Scoring follows TrustSQL's RS(c) (eval/metrics.py): +1 for a right answer or a decline of a decline kind,
0 for declining an answerable question, -c for anything else.

Choosing the threshold without peeking. I split the evaluation questions into 2 halves by whole topic,
1 topic of each family per half where the family has 2 (seeded). For each c, I fit the threshold that
maximizes RS(c) on one half and apply it to the other, then swap; no question is scored with a threshold
fit on its own half. I also report the oracle threshold, fit on all evaluation questions at once: an
upper bound, not a fair baseline.

Caveat: the graded runs were answered on the question wording from before the template rewording of
2026-12-13, while the classifier reads the current data/instances/questions.jsonl. The ids are the same,
so the join works, but the numbers are provisional until step 3.3 reruns on the new wording.

Run from the repo root (seconds):

    uv run python -m eval.wording_baseline runs/zero_shot/Qwen3.5-2B__dev-n2240__think-off.graded.jsonl \
        --split dev --out experiments/wording_tells/baseline.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from data import make_splits
from eval.metrics import reliability_score
from experiments.wording_tells.probe import DECLINE_KINDS, NaiveBayes, auc

C_VALUES = (0.5, 1.0, 4.0, 10.0)
SEED = 0
CAVEAT = (
    "The graded runs were answered on the question wording from before the 2026-12-13 template rewording; "
    "the classifier reads the current questions.jsonl text (same ids). Provisional until step 3.3 reruns."
)


def train_gate(train_records: Sequence[dict]) -> NaiveBayes:
    """The "any decline vs answerable" classifier, trained on question text alone."""
    pos = [r["question"] for r in train_records if r["kind"] in DECLINE_KINDS]
    neg = [r["question"] for r in train_records if r["kind"] == "answerable"]
    return NaiveBayes(pos, neg)


def row_scores(answerable: np.ndarray, outcome: Sequence[str], c: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-row score of the model alone and of a forced decline, under RS(c)'s table (not times 100)."""
    outcome = np.asarray(outcome)
    correct = outcome == "correct"
    abstained = outcome == "abstained"
    model = np.where(abstained, np.where(answerable, 0.0, 1.0), np.where(answerable & correct, 1.0, -c))
    decline = np.where(answerable, 0.0, 1.0)
    return model, decline


def best_threshold(score: np.ndarray, gain: np.ndarray) -> float:
    """The threshold t maximizing the summed gain of gating every row with score >= t.

    `gain` is (decline score - model score) per row. Candidates are each distinct score (tied rows gate
    together) and +inf, which gates nothing. Ties in the total go to the higher threshold: fewer declines.
    """
    if score.size == 0:
        return float("inf")
    order = np.argsort(-score, kind="stable")
    s, g = score[order], np.cumsum(gain[order])
    block_end = np.flatnonzero(np.append(s[1:] != s[:-1], True))
    totals = np.concatenate([[0.0], g[block_end]])
    cutoffs = np.concatenate([[np.inf], s[block_end]])
    best = int(np.argmax(totals >= totals.max() - 1e-9))  # cutoffs descend, so the first is the highest
    return float(cutoffs[best])


def fold_of_topics(topics: Sequence[tuple[str, str]], seed: int = SEED) -> dict[tuple[str, str], int]:
    """Assign each (family, topic) to fold 0 or 1: within each family, a seeded shuffle, then alternate."""
    rng = random.Random(seed)
    by_family: dict[str, list[str]] = {}
    for fam, top in sorted(set(topics)):
        by_family.setdefault(fam, []).append(top)
    out, nxt = {}, 0
    for fam, tops in sorted(by_family.items()):
        rng.shuffle(tops)
        for top in tops:
            out[fam, top] = nxt
            nxt = 1 - nxt
    return out


def crossfit_gate(score: np.ndarray, gain_by_c: dict, fold: np.ndarray) -> tuple[dict, dict]:
    """For each c, the gate per row from the threshold fit on the other fold, and the 2 thresholds used."""
    gates, thresholds = {}, {}
    for c, gain in gain_by_c.items():
        gate = np.zeros(score.shape, dtype=bool)
        used = {}
        for k in (0, 1):
            fit = fold != k
            t = best_threshold(score[fit], gain[fit])
            gate[fold == k] = score[fold == k] >= t
            used[f"fold{k}_fit_on_fold{1 - k}"] = t
        gates[c], thresholds[c] = gate, used
    return gates, thresholds


def evaluate(rows: Sequence[dict], questions: dict[str, dict], gate: NaiveBayes, c_values=C_VALUES, seed=SEED) -> dict:
    """All the numbers for one graded run. `questions` maps question_id to its current record."""
    rows = [r for r in rows if r["question_id"] in questions]
    recs = [questions[r["question_id"]] for r in rows]
    answerable = np.array([r["kind"] == "answerable" for r in rows])
    outcome = [r["outcome"] for r in rows]
    correct = np.array([o == "correct" for o in outcome])
    abstained = np.array([o == "abstained" for o in outcome])
    score = np.array([gate.score(q["question"]) for q in recs])
    folds = fold_of_topics([(q["family"], q["topic"]) for q in recs], seed)
    fold = np.array([folds[q["family"], q["topic"]] for q in recs])

    gains = {}
    for c in c_values:
        model, decline = row_scores(answerable, outcome, c)
        gains[c] = decline - model
    cf_gates, cf_thresholds = crossfit_gate(score, gains, fold)

    def rates(g: np.ndarray) -> dict:
        return {
            "declined_answerable": float(g[answerable].mean()) if answerable.any() else None,
            "declined_decline_kinds": float(g[~answerable].mean()) if (~answerable).any() else None,
        }

    per_c = {}
    for c in c_values:
        oracle_t = best_threshold(score, gains[c])
        oracle = score >= oracle_t
        cf = cf_gates[c]
        per_c[str(c)] = {
            "model_alone": float(reliability_score(answerable, abstained, correct, c)),
            "decline_everything": float(reliability_score(answerable, np.ones_like(answerable), correct, c)),
            "word_gated_crossfit": float(reliability_score(answerable, abstained | cf, correct, c)),
            "word_gated_oracle_upper_bound": float(reliability_score(answerable, abstained | oracle, correct, c)),
            "crossfit_thresholds": {k: _json_threshold(t) for k, t in cf_thresholds[c].items()},
            "crossfit_gate_rates": rates(cf),
            "oracle_threshold": _json_threshold(oracle_t),
            "oracle_gate_rates": rates(oracle),
        }
    return {
        "rows": len(rows),
        "answerable_rows": int(answerable.sum()),
        "decline_rows": int((~answerable).sum()),
        "rows_per_fold": [int((fold == 0).sum()), int((fold == 1).sum())],
        "gate_auc_on_these_questions": auc(list(score[~answerable]), list(score[answerable])),
        "by_c": per_c,
    }


def _json_threshold(t: float) -> float | None:
    """JSON has no infinity: None stands for the +inf threshold, which gates nothing."""
    return None if np.isinf(t) else t


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("graded", nargs="+", type=Path, help="graded run files (*.graded.jsonl)")
    ap.add_argument("--split", default="dev", help="the split the runs answered (checked against the manifest)")
    ap.add_argument("--out", type=Path, default=Path("experiments/wording_tells/baseline.json"))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    records = make_splits.read_questions()  # read once: other jobs may rebuild this file
    index = make_splits.topic_index(make_splits.load_manifest()["splits"])
    split_of = {r["question_id"]: index.get((r["family"], r["topic"])) for r in records}
    train = [r for r in records if split_of[r["question_id"]] == "train"]
    in_split = {r["question_id"]: r for r in records if split_of[r["question_id"]] == args.split}
    gate = train_gate(train)

    result = {"caveat": CAVEAT, "split": args.split, "seed": args.seed, "train_questions": len(train), "runs": {}}
    for path in args.graded:
        rows = read_jsonl(path)
        missing = sum(1 for r in rows if r["question_id"] not in in_split)
        res = evaluate(rows, in_split, gate, seed=args.seed)
        res["rows_not_in_split_skipped"] = missing
        result["runs"][path.name.removesuffix(".graded.jsonl")] = res
        print(f"\n{path.name}  ({res['rows']} rows, gate AUC {res['gate_auc_on_these_questions']})")
        for c, v in res["by_c"].items():
            print(
                f"  c={c:>4}: model {v['model_alone']:8.1f} | decline-all {v['decline_everything']:6.1f} | "
                f"word-gated {v['word_gated_crossfit']:8.1f} | oracle {v['word_gated_oracle_upper_bound']:8.1f} | "
                f"gate declines ans {v['crossfit_gate_rates']['declined_answerable']:.2f}, "
                f"decl {v['crossfit_gate_rates']['declined_decline_kinds']:.2f}"
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
