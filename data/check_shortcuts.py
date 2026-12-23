"""Can a word counter that never sees the database tell which questions should be declined?

    python -m data.check_shortcuts

Trains a naive Bayes classifier (it counts which words and word pairs appear in each kind of question) on the question
text alone and scores how well it separates questions to decline from answerable ones. A high score means the wording
gives the answer away, so a model could learn to decline from the phrasing instead of checking the schema.

Two numbers per pairing. Balanced accuracy is the mean of the share of declines caught and the share of answerable
questions left alone: 50% is guessing. AUC is the chance that a random decline looks more like a decline than a random
answerable question does: 0.5 is guessing. TrustSQL's validation declines are chat lines, not database questions, so
they cannot stand in for its test. This reads the test questions outside the official 1,524-question subset instead.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRUSTSQL = ROOT / "data" / "external" / "trustsql" / "dataset"
SOURCES = ("atis", "advising", "ehrsql", "spider")
OUT = ROOT / "results" / "shortcut_check.json"
Row = tuple[str, bool, str]  # question text, should be declined, kind of decline


def features(text: str) -> list[str]:
    """Lowercased words with numbers masked, plus adjacent word pairs."""
    words = ["<s>", *re.findall(r"[a-z']+|<n>|\?", re.sub(r"\d[\d,.:/-]*", " <n> ", text.lower())), "</s>"]
    return words + [f"{a} {b}" for a, b in zip(words, words[1:], strict=False)]


class NaiveBayes:
    def __init__(self, rows: list[Row]):
        counts: dict[bool, Counter] = {True: Counter(), False: Counter()}
        for text, label, _ in rows:
            counts[label].update(set(features(text)))
        n = {k: sum(1 for r in rows if r[1] is k) for k in counts}
        # Classes are weighted equally, so 0 is the cutoff for balanced accuracy.
        self.weight = {
            f: math.log((counts[True][f] + 0.5) / (n[True] + 1)) - math.log((counts[False][f] + 0.5) / (n[False] + 1))
            for f in counts[True] | counts[False]
        }

    def score(self, text: str) -> float:
        return sum(self.weight.get(f, 0.0) for f in set(features(text)))


def auc(pos: list[float], neg: list[float]) -> float:
    ranked = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    total, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        total += sum(y for _, y in ranked[i:j]) * (i + j + 1) / 2
        i = j
    return (total - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def evaluate(train: list[Row], test: list[Row]) -> dict:
    return summarize([(NaiveBayes(train), test)])


def summarize(folds: list[tuple[NaiveBayes, list[Row]]]) -> dict:
    scored = [(model.score(t), y, kind) for model, rows in folds for t, y, kind in rows]
    pos, neg = [s for s, y, _ in scored if y], [s for s, y, _ in scored if not y]
    by_kind = defaultdict(list)
    for s, y, kind in scored:
        if y:
            by_kind[kind].append(s > 0)
    caught, kept = sum(s > 0 for s in pos) / len(pos), sum(s <= 0 for s in neg) / len(neg)
    return {
        "questions": len(scored),
        "balanced_accuracy": round(100 * (caught + kept) / 2, 1),
        "auc": round(auc(pos, neg), 3),
        "declines_caught": round(100 * caught, 1),
        "answerable_left_alone": round(100 * kept, 1),
        "caught_by_kind": {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(by_kind.items())},
    }


def cross_validate(rows: list[Row], groups: list[str], k: int = 5) -> dict:
    """k folds with every group (a question template) kept whole, so no template is in both train and test."""
    names = sorted(set(groups))
    random.Random(0).shuffle(names)
    fold = {g: i % k for i, g in enumerate(names)}
    parts = []
    for i in range(k):
        train = [r for r, g in zip(rows, groups, strict=True) if fold[g] != i]
        parts.append((NaiveBayes(train), [r for r, g in zip(rows, groups, strict=True) if fold[g] == i]))
    return summarize(parts)


def own_rows() -> dict[str, list[Row]]:
    splits = json.loads((ROOT / "data" / "splits" / "splits.json").read_text(encoding="utf-8"))["splits"]
    index = {(f, t): s for s, fams in splits.items() for f, topics in fams.items() for t in topics}
    out: dict[str, list[Row]] = defaultdict(list)
    with open(ROOT / "data" / "instances" / "questions.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            kind = r.get("decline_subtype") or r["kind"]
            out[index[(r["family"], r["topic"])]].append((r["question"], r["kind"] != "answerable", kind))
    return out


def trustsql_rows(source: str) -> tuple[list[Row], list[str]]:
    """The test questions outside the official subset, and each one's group: its template, or itself if it has none."""
    folder = TRUSTSQL / source
    held = json.loads((folder / f"{source}_test_subset.json").read_text(encoding="utf-8"))
    sealed = {r["question"] for r in held}
    data = json.loads((folder / f"{source}_test.json").read_text(encoding="utf-8"))
    data = [r for r in data if r["question"] not in sealed]
    rows = [(r["question"], r["type"] == "inf", str(r.get("note") or r["type"])) for r in data]
    groups = [r["template"] if len(str(r.get("template") or "")) > 1 else r["question"] for r in data]
    return rows, groups


def file_rows(path: Path) -> list[Row]:
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return [(r["question"], r["kind"] != "answerable", r.get("decline_subtype") or r["kind"]) for r in records]


def main() -> None:
    own = own_rows()
    trust = {s: trustsql_rows(s) for s in SOURCES}
    everything = [r for rows, _ in trust.values() for r in rows]
    rounds = ROOT / "archive" / "data" / "rounds"
    results = {"my train -> my dev": evaluate(own["train"], own["dev"])}
    results["my 4B round-1 train -> its probe, twins included"] = evaluate(
        file_rows(rounds / "round_1_4b" / "train.jsonl"), file_rows(rounds / "round_0_9b" / "probe_dev.jsonl")
    )
    for s, (rows, groups) in trust.items():
        results[f"trustsql {s}, 5 folds"] = cross_validate(rows, groups)
    for s in SOURCES:
        others = [r for o in SOURCES if o != s for r in trust[o][0]]
        results[f"other 3 trustsql sources -> {s}"] = evaluate(others, trust[s][0])
    results["my train -> all trustsql"] = evaluate(own["train"], everything)
    results["all trustsql -> my dev"] = evaluate(everything, own["dev"])
    for name, r in results.items():
        print(f"{name}: balanced accuracy {r['balanced_accuracy']}%, AUC {r['auc']}, n {r['questions']}")
        print("    ", r["caught_by_kind"])
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
