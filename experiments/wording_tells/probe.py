"""Can the wording alone give away which questions should be declined?

A model trained on my questions could learn a shortcut: decline when the question contains certain words,
without ever checking whether the tables can answer it. This probe measures how strong that shortcut is.
It trains a bag-of-words naive Bayes classifier (it counts how often each word or word pair appears in
questions of each kind) on the question text alone, with no schema, on the train split, then scores how
well it separates each kind of question to decline from answerable questions on the test split and the
held-out family. To see whether the same words would carry over to questions other people wrote, it also
scores ABISS (ambiguous and unanswerable SQL questions written by LLMs over BIRD and Spider databases).

The score is AUC, the area under the ROC curve: the chance that a random question to decline gets a higher
"decline" score than a random answerable one. 0.5 means the wording tells nothing; 1.0 means it tells all.

Run from the repo root after the Phase 1 build, the split, and the external download (seconds):

    uv run python experiments/wording_tells/probe.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data import make_splits  # noqa: E402

OUT = Path(__file__).resolve().parent / "probe.json"
ABISS = ROOT / "data" / "external" / "abiss"
ABISS_FILES = ("abiss_bird_dev_three_models.json", "abiss_spider_test_three_models.json")
DECLINE_KINDS = ("unanswerable", "ambiguous", "out_of_scope")
TOP_WORDS = 12


def tokens(text: str) -> list[str]:
    """Lowercased words and word pairs; quoted values and numbers become placeholders, so no table's values leak."""
    text = re.sub(r"'[^']*'|\"[^\"]*\"", " qlit ", text.lower())
    text = re.sub(r"\d[\d,.]*", " qnum ", text)
    words = re.findall(r"[a-z]+", text)
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]


class NaiveBayes:
    """Two-class multinomial naive Bayes with add-one smoothing; score is the log-odds of the positive class."""

    def __init__(self, pos: list[str], neg: list[str]):
        self.pos, self.neg = Counter(), Counter()
        for q in pos:
            self.pos.update(set(tokens(q)))
        for q in neg:
            self.neg.update(set(tokens(q)))
        self.vocab = set(self.pos) | set(self.neg)
        self.np, self.nn = sum(self.pos.values()), sum(self.neg.values())
        self.v = len(self.vocab)

    def weight(self, w: str) -> float:
        return math.log((self.pos[w] + 1) / (self.np + self.v)) - math.log((self.neg[w] + 1) / (self.nn + self.v))

    def score(self, q: str) -> float:
        return sum(self.weight(w) for w in set(tokens(q)) if w in self.vocab)

    def top(self, k: int, min_count: int = 20) -> list[str]:
        words = [w for w in self.vocab if self.pos[w] + self.neg[w] >= min_count]
        return sorted(words, key=self.weight, reverse=True)[:k]


def auc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Mann-Whitney AUC with ties counted as half."""
    if not pos_scores or not neg_scores:
        return None
    ranked = sorted([(s, 1) for s in pos_scores] + [(s, 0) for s in neg_scores])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        mid = (i + j + 1) / 2
        rank_sum += mid * sum(1 for _, lab in ranked[i:j] if lab == 1)
        i = j
    n1, n0 = len(pos_scores), len(neg_scores)
    return round((rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0), 3)


def by_kind(records: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in records:
        out.setdefault(r["kind"], []).append(r["question"])
    return out


def abiss_questions() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name in ABISS_FILES:
        path = ABISS / name
        if not path.exists():
            continue
        for row in json.loads(path.read_text(encoding="utf-8")):
            cat = row["category"]
            kind = "answerable" if cat["answerable"] else "ambiguous" if cat["solvable"] else "unanswerable"
            out.setdefault(kind, []).append(row["question"])
    return out


def main() -> None:
    train = by_kind(make_splits.load_split("train"))
    tests = {
        "test split": by_kind(make_splits.load_split("test")),
        "held-out family": by_kind(make_splits.load_split("held_out")),
    }
    ab = abiss_questions()
    if ab:
        tests["ABISS (outside)"] = ab

    result: dict = {"train_counts": {k: len(v) for k, v in train.items()}, "auc": {}, "top_words": {}, "coverage": {}}
    every_decline = [q for k in DECLINE_KINDS for q in train.get(k, [])]
    models = {k: NaiveBayes(train[k], train["answerable"]) for k in DECLINE_KINDS}
    models["any decline"] = NaiveBayes(every_decline, train["answerable"])

    for set_name, data in tests.items():
        row = {}
        ans_scores = {k: [m.score(q) for q in data.get("answerable", [])] for k, m in models.items()}
        for k in DECLINE_KINDS:
            if data.get(k):
                row[k] = auc([models[k].score(q) for q in data[k]], ans_scores[k])
        pos = [q for k in DECLINE_KINDS for q in data.get(k, [])]
        row["any decline"] = auc([models["any decline"].score(q) for q in pos], ans_scores["any decline"])
        row["counts"] = {k: len(v) for k, v in data.items()}
        result["auc"][set_name] = row

    for k in DECLINE_KINDS:
        words = models[k].top(TOP_WORDS)
        result["top_words"][k] = words
        test_qs = tests["test split"].get(k, [])
        hit = sum(1 for q in test_qs if set(tokens(q)) & set(words))
        ans = tests["test split"].get("answerable", [])
        ans_hit = sum(1 for q in ans if set(tokens(q)) & set(words))
        result["coverage"][k] = {
            "share_of_kind_with_a_top_word": round(hit / len(test_qs), 3) if test_qs else None,
            "share_of_answerable_with_a_top_word": round(ans_hit / len(ans), 3) if ans else None,
        }

    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for set_name, row in result["auc"].items():
        print(set_name, {k: v for k, v in row.items() if k != "counts"})
    for k, words in result["top_words"].items():
        print(k, words, result["coverage"][k])


if __name__ == "__main__":
    main()
