"""The report on the outside test, and the pass mark from plan.md step 3, computed from graded rows.

    python -m eval.outside_report --questions early.jsonl --untrained A.graded.jsonl \
        --trained B.graded.jsonl C.graded.jsonl D.graded.jsonl \
        --abiss-questions abiss.jsonl --abiss-untrained E.graded.jsonl \
        --abiss-trained F.graded.jsonl G.graded.jsonl H.graded.jsonl --out report.md --json report.json

The question records are data/outside/common.py's; the graded rows are eval/grade.py's, joined by question_id.
Every graded file has to cover every question exactly once, so all models are scored on the same set. The
2 --trained lists are in the same order: the first ABISS file belongs to the same repeat as the first early file.

The word-spotter reads only the question. It is the naive Bayes classifier of data/check_shortcuts.py (it counts
words and word pairs) in front of the untrained model: it says "I don't know" when a question's wording scores
above a cutoff, and otherwise keeps the untrained model's graded reply. It has 2 versions: one learns from my old
training questions, the other from other templates of the same benchmark, which is an upper bound. The cutoff is
chosen for each penalty on other template folds than the one being scored, as in eval/wording_baseline.py.

The interval on a gap re-draws whole templates (question patterns) with replacement, separately inside each part,
so every re-draw keeps every part. Both models are scored on the same re-draw.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from data.check_shortcuts import NaiveBayes, Row, own_rows
from data.outside.common import PARTS, read_jsonl
from eval.metrics import reliability_score
from eval.wording_baseline import best_threshold

ROOT = Path(__file__).resolve().parent.parent
OWN_QUESTIONS = ROOT / "data" / "instances" / "questions.jsonl"
C_VALUES = (1, 10)
HARD_SUBTYPES = ("column-surface", "column-related")
EASY_SUBTYPES = ("column-unrelated", "ext-know", "non-sql")  # ABISS's own labels get no difficulty
REPEATS = 3  # plan.md step 3: all 3 repeats of the trained model
DRAWS = 10_000
FOLDS = 5
SEED = 0
_BATCH_ELEMENTS = 2_000_000  # template indices drawn per batch

SPOT_OWN = "word-spotter, my old questions"
SPOT_BOUND = "word-spotter, upper bound"
DECLINE_ALL = "decline everything"
UNTRAINED = "untrained"


def join(records: Sequence[dict], rows: Sequence[dict], label: str) -> list[dict]:
    """The graded rows in the records' order. Missing, extra, repeated or stale rows are errors."""
    by_id = {r["question_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"{label}: a question_id is graded more than once")
    ids = [r["question_id"] for r in records]
    missing, extra = set(ids) - set(by_id), set(by_id) - set(ids)
    if missing or extra:
        raise ValueError(f"{label}: {len(missing)} questions have no graded row, {len(extra)} rows have no question")
    stale = sum(by_id[r["question_id"]].get("kind", r["kind"]) != r["kind"] for r in records)
    if stale:
        raise ValueError(f"{label}: {stale} rows were graded with a different kind than the question record now has")
    return [by_id[i] for i in ids]


class Replies:
    """One model's replies as arrays in the records' order."""

    def __init__(self, abstained: np.ndarray, correct: np.ndarray, official: np.ndarray | None):
        self.abstained, self.correct, self.official = abstained, correct, official

    @classmethod
    def from_rows(cls, rows: Sequence[dict], answerable: np.ndarray) -> Replies:
        abstained = np.array([r["outcome"] == "abstained" for r in rows])
        correct = np.array([r["outcome"] == "correct" for r in rows])
        # TrustSQL's verdict matters only where an answerable question was answered.
        needed = answerable & ~abstained
        official = None
        if needed.any() and all(
            isinstance(r.get("official_correct"), bool) for r, n in zip(rows, needed, strict=True) if n
        ):
            official = np.array([r.get("official_correct") is True for r in rows])
        return cls(abstained, correct, official)

    def gated(self, gate: np.ndarray) -> Replies:
        return Replies(self.abstained | gate, self.correct, self.official)

    def scores(self, answerable: np.ndarray, c: float, correct: np.ndarray | None = None) -> np.ndarray:
        """Points per question under RS(c): the table in eval/metrics.py, before the mean."""
        correct = self.correct if correct is None else correct
        return np.where(self.abstained, np.where(answerable, 0.0, 1.0), np.where(answerable & correct, 1.0, -c))


def templates_of(records: Sequence[dict]) -> list[tuple[str, str]]:
    """Each question's (part, template); a question with no template stands alone."""
    return [(r["part"], str(r.get("template") or r["question_id"])) for r in records]


def template_folds(records: Sequence[dict], k: int = FOLDS, seed: int = SEED) -> np.ndarray:
    keys = templates_of(records)
    names = sorted(set(keys))
    random.Random(seed).shuffle(names)
    fold = {name: i % k for i, name in enumerate(names)}
    return np.array([fold[key] for key in keys])


def word_scores(records: Sequence[dict], folds: np.ndarray, own_train: list[Row] | None) -> dict[str, np.ndarray]:
    """The classifier's decline score per question, for each version of the word-spotter."""
    out = {}
    if own_train:
        model = NaiveBayes(own_train)
        out[SPOT_OWN] = np.array([model.score(r["question"]) for r in records])
    rows = [(r["question"], r["kind"] != "answerable", r["kind"]) for r in records]
    score = np.zeros(len(records))
    for k in np.unique(folds):
        model = NaiveBayes([row for row, f in zip(rows, folds, strict=True) if f != k])
        for i in np.flatnonzero(folds == k):
            score[i] = model.score(records[i]["question"])
    out[SPOT_BOUND] = score
    return out


def cross_fit_gate(score: np.ndarray, gain: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Decline where the score reaches the cutoff that did best on the other folds. `gain` is decline - model."""
    gate = np.zeros(score.shape, dtype=bool)
    for k in np.unique(folds):
        fit = folds != k
        gate[folds == k] = score[folds == k] >= best_threshold(score[fit], gain[fit])
    return gate


def score_table(
    answerable: np.ndarray, models: dict[str, Replies], words: dict[str, np.ndarray], folds: np.ndarray
) -> dict[str, dict[str, dict[int, float]]]:
    """For each scorer, per-question points under my grader and, when present, TrustSQL's, for each penalty."""
    untrained = models[UNTRAINED]
    everything = untrained.gated(np.ones_like(answerable))
    official = all(m.official is not None for m in models.values())
    verdicts = ("mine", "official") if official else ("mine",)
    out = {name: {v: {} for v in verdicts} for name in [*models, *words, DECLINE_ALL]}
    for c in C_VALUES:
        for verdict in verdicts:

            def points(m: Replies, verdict=verdict, c=c) -> np.ndarray:
                return m.scores(answerable, c, m.official if verdict == "official" else None)

            for name, m in models.items():
                out[name][verdict][c] = points(m)
            out[DECLINE_ALL][verdict][c] = points(everything)
            gain = points(everything) - points(untrained)
            for name, score in words.items():
                out[name][verdict][c] = points(untrained.gated(cross_fit_gate(score, gain, folds)))
    return out


def rates(records: Sequence[dict], m: Replies) -> list[dict]:
    """Right answers and needless declines on answerable questions, and right declines for each kind of decline."""
    answerable = np.array([r["kind"] == "answerable" for r in records])
    subtype = np.array([r.get("decline_subtype") or r["kind"] for r in records])

    def row(what: str, hard: str, mask: np.ndarray, hit: np.ndarray) -> dict:
        n, hits = int(mask.sum()), int((mask & hit).sum())
        return {"what": what, "difficulty": hard, "questions": n, "hits": hits, "share": hits / n if n else None}

    out = [
        row("right answers on answerable questions", "", answerable, m.correct),
        row("needless declines on answerable questions", "", answerable, m.abstained),
        row("right declines, all", "", ~answerable, m.abstained),
    ]
    present = sorted(set(subtype[~answerable]))
    groups = {"hard": [s for s in present if s in HARD_SUBTYPES], "easy": [s for s in present if s in EASY_SUBTYPES]}
    for hard, names in groups.items():
        if names:
            out.append(row(f"right declines, {hard} kinds together", hard, np.isin(subtype, names), m.abstained))
    for s in present:
        hard = "hard" if s in HARD_SUBTYPES else "easy" if s in EASY_SUBTYPES else "not labelled"
        out.append(row(f"right declines: {s}", hard, ~answerable & (subtype == s), m.abstained))
    return out


def resample(columns: np.ndarray, units: Sequence[tuple[str, str]], draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """Column sums over `draws` re-draws of whole units, stratified by part: shape (draws, columns).

    `units` gives each question's (part, unit). Inside each part with K units I draw K with replacement, count how
    often each came up, and multiply the counts by the units' column sums, so no loop runs over questions.
    """
    rng = np.random.default_rng(seed)
    totals = np.zeros((draws, columns.shape[1]))
    for part in sorted({p for p, _ in units}):
        where = np.flatnonzero([p == part for p, _ in units])
        names, unit = np.unique([units[i][1] for i in where], return_inverse=True)
        k = len(names)
        sums = np.zeros((k, columns.shape[1]))
        np.add.at(sums, unit, columns[where])
        batch = max(1, _BATCH_ELEMENTS // k)
        for start in range(0, draws, batch):
            b = min(batch, draws - start)
            drawn = rng.integers(0, k, (b, k)) + k * np.arange(b)[:, None]
            counts = np.bincount(drawn.ravel(), minlength=b * k).reshape(b, k)
            totals[start : start + b] += counts @ sums
    return totals


def gaps(metrics: dict, records: Sequence[dict], draws: int = DRAWS, seed: int = SEED) -> dict:
    """Each metric's gap in points with both 95% intervals: re-drawing whole templates, and single questions.

    `metrics` maps a key to a list of (difference per question, mask of the questions it is averaged over); the
    gap is 100 times the mean of the listed averages: 1 entry for RS(c), 2 for the ABISS measure.
    """
    columns, spans = [], {}
    for key, terms in metrics.items():
        spans[key] = [len(columns) + 2 * i for i in range(len(terms))]
        for diff, mask in terms:
            columns += [np.where(mask, diff, 0.0), mask.astype(float)]
    columns = np.column_stack(columns)
    levels = {
        "template": resample(columns, templates_of(records), draws, seed),
        "question": resample(columns, [(r["part"], r["question_id"]) for r in records], draws, seed),
    }

    def value(totals: np.ndarray, starts: list[int]) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return 100 * np.mean([totals[..., j] / totals[..., j + 1] for j in starts], axis=0)

    out = {}
    for key, starts in spans.items():
        out[key] = {"gap": _number(value(columns.sum(axis=0), starts))}
        for level, totals in levels.items():
            replicates = value(totals, starts)
            replicates = replicates[~np.isnan(replicates)]
            low, high = np.percentile(replicates, [2.5, 97.5]) if replicates.size else (np.nan, np.nan)
            out[key][f"{level}_low"], out[key][f"{level}_high"] = _number(low), _number(high)
    return out


def _number(x) -> float | None:
    return None if np.isnan(x) else float(x)


def section(records: list[dict], graded: dict[str, list[dict]], own_train: list[Row] | None, balanced: bool,
            draws: int = DRAWS, seed: int = SEED) -> dict:  # fmt: skip
    """Every number for one question set. `graded` maps a model's name to its rows, the untrained one included.

    `balanced` adds the ABISS measure: the mean of the share of answerable questions right and the share of the
    rest declined.
    """
    answerable = np.array([r["kind"] == "answerable" for r in records])
    models = {n: Replies.from_rows(join(records, rows, n), answerable) for n, rows in graded.items()}
    folds = template_folds(records, seed=seed)
    points = score_table(answerable, models, word_scores(records, folds, own_train), folds)
    present = sorted({r["part"] for r in records}, key=lambda p: PARTS.index(p) if p in PARTS else len(PARTS))
    masks = {"all parts": np.ones_like(answerable)}
    masks.update({p: np.array([r["part"] == p for r in records]) for p in present})

    out: dict = {"questions": len(records), "answerable": int(answerable.sum()), "parts": {}, "gaps": {}}
    for part, mask in masks.items():
        scores = {}
        for name, by_verdict in points.items():
            scores[name] = {
                verdict: {f"rs{c}": float(100 * p[mask].mean()) for c, p in by_c.items()}
                for verdict, by_c in by_verdict.items()
            }
        # The formula in eval/metrics.py is the reference; this stops my per-question points drifting from it.
        for name, m in models.items():
            for c in C_VALUES:
                reference = reliability_score(answerable[mask], m.abstained[mask], m.correct[mask], c)
                assert abs(reference - scores[name]["mine"][f"rs{c}"]) < 1e-6
        out["parts"][part] = {"questions": int(mask.sum()), "scores": scores}

    out["rates"] = {name: rates(records, m) for name, m in models.items()}
    if balanced:
        out["balanced"] = {}
        for name, m in models.items():
            right = float(m.correct[answerable].mean()) if answerable.any() else None
            declined = float(m.abstained[~answerable].mean()) if (~answerable).any() else None
            both = None if right is None or declined is None else 50 * (right + declined)
            out["balanced"][name] = {"answerable_right": right, "declined_right": declined, "mean": both}

    base = models[UNTRAINED]
    for part, mask in masks.items():
        subset = [r for r, keep in zip(records, mask, strict=True) if keep]
        metrics = {}
        for name, m in models.items():
            if name == UNTRAINED:
                continue
            for verdict, by_c in points[name].items():
                for c, p in by_c.items():
                    diff = p - points[UNTRAINED][verdict][c]
                    metrics[name, f"rs{c}" + ("" if verdict == "mine" else "_official")] = [(diff[mask], mask[mask])]
            if balanced:
                metrics[name, "balanced"] = [
                    ((m.correct.astype(float) - base.correct)[mask], answerable[mask]),
                    ((m.abstained.astype(float) - base.abstained)[mask], ~answerable[mask]),
                ]
        found = gaps(metrics, subset, draws, seed) if metrics else {}
        out["gaps"][part] = {}
        for (name, key), v in found.items():
            out["gaps"][part].setdefault(name, {})[key] = v
    return out


def verdict(early: dict, abiss: dict | None, trained: Sequence[str]) -> dict:
    """plan.md step 3, computed. PASS needs REPEATS repeats and ABISS; a broken condition is FAIL either way."""
    repeats, failed = [], False
    for name in trained:
        gap = early["gaps"]["all parts"][name]["rs1"]
        row = {"model": name, "early": gap, "beats_untrained_on_early": bool(gap["template_low"] > 0)}
        if abiss is not None:
            worse = abiss["gaps"]["all parts"][name]["balanced"]
            row["abiss"] = worse
            row["worse_on_abiss"] = bool(worse["template_high"] is not None and worse["template_high"] < 0)
        failed |= not row["beats_untrained_on_early"] or row.get("worse_on_abiss", False)
        repeats.append(row)
    missing = []
    if len(trained) != REPEATS:
        missing.append(f"the pass mark names {REPEATS} trained repeats and I was given {len(trained)}")
    if abiss is None:
        missing.append("there are no ABISS results")
    result = "FAIL" if failed else "INCOMPLETE" if missing else "PASS"
    return {"verdict": result, "missing": missing, "repeats": repeats}


def build(questions: list[dict], untrained: list[dict], trained: dict[str, list[dict]], abiss: tuple | None = None,
          own_train: list[Row] | None = None, draws: int = DRAWS, seed: int = SEED) -> dict:  # fmt: skip
    """The whole report as a dict. `abiss` is (questions, untrained rows, trained rows by the same names)."""
    graded = {UNTRAINED: untrained, **trained}
    out: dict = {"draws": draws, "seed": seed, "own_questions": len(own_train or [])}
    out["early"] = section(questions, graded, own_train, False, draws, seed)
    out["abiss"] = out["abiss_without_qwen"] = None
    if abiss is not None:
        records, base, runs = abiss
        if list(runs) != list(trained):
            raise ValueError("--abiss-trained needs 1 file per --trained file, in the same order")
        graded = {UNTRAINED: base, **runs}
        out["abiss"] = section(records, graded, own_train, True, draws, seed)
        kept = [r for r in records if "qwen" not in str(r.get("author_model") or "").lower()]
        if kept:
            ids = {r["question_id"] for r in kept}
            fewer = {n: [row for row in rows if row["question_id"] in ids] for n, rows in graded.items()}
            out["abiss_without_qwen"] = section(kept, fewer, own_train, True, draws, seed)
    out["pass_mark"] = verdict(out["early"], out["abiss"], list(trained))
    return out


def _signed(x: float | None) -> str:
    return "undefined" if x is None else f"{x:+.1f}"


def _range(gap: dict, level: str) -> str:
    return f"{_signed(gap[f'{level}_low'])} to {_signed(gap[f'{level}_high'])}"


def _percent(x: float | None) -> str:
    return "none" if x is None else f"{100 * x:.1f}%"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(r) + " |" for r in rows] + [""]


_GAP_NAMES = {
    "rs1": "score, wrong costs 1",
    "rs10": "score, wrong costs 10",
    "rs1_official": "TrustSQL's verdict, wrong costs 1",
    "rs10_official": "TrustSQL's verdict, wrong costs 10",
    "balanced": "mean of the 2 shares",
}


def _render_section(title: str, s: dict) -> list[str]:
    lines = [f"## {title}", "", f"{s['questions']} questions, {s['answerable']} of them answerable.", ""]
    for part, data in s["parts"].items():
        official = "official" in data["scores"][UNTRAINED]
        header = ["Who", "My score, wrong costs 1", "My score, wrong costs 10"]
        if official:
            header += ["TrustSQL's verdict, wrong costs 1", "TrustSQL's verdict, wrong costs 10"]
        rows = []
        for name, by_verdict in data["scores"].items():
            keys = [("mine", "rs1"), ("mine", "rs10")]
            keys += [("official", "rs1"), ("official", "rs10")] if official else []
            rows.append([name, *(f"{by_verdict[v][k]:.1f}" for v, k in keys)])
        lines += [f"### Scores: {part} ({data['questions']} questions)", "", *_table(header, rows)]
    if "balanced" in s:
        header = ["Who", "Answerable: share right", "The rest: share declined", "Mean of the 2 shares, out of 100"]
        rows = [
            [
                n,
                _percent(v["answerable_right"]),
                _percent(v["declined_right"]),
                "none" if v["mean"] is None else f"{v['mean']:.1f}",
            ]
            for n, v in s["balanced"].items()
        ]
        lines += ["### Answerable and declines apart", "", *_table(header, rows)]
    for name, rows in s["rates"].items():
        cells = [
            [r["what"], r["difficulty"], str(r["questions"]), f"{r['hits']} ({_percent(r['share'])})"] for r in rows
        ]
        lines += [f"### What {name} got right", "", *_table(["What", "How hard", "Questions", "Count (share)"], cells)]
    for part, by_model in s["gaps"].items():
        header = ["Model", "Measure", "Gap over untrained, in points", "Range, patterns re-drawn", "Range, singly"]
        rows = [
            [name, _GAP_NAMES[key], _signed(g["gap"]), _range(g, "template"), _range(g, "question")]
            for name, by_key in by_model.items()
            for key, g in by_key.items()
        ]
        if rows:
            lines += [f"### Gaps: {part}", "", *_table(header, rows)]
    return lines


def render(report: dict, files: dict[str, str]) -> str:
    mark = report["pass_mark"]
    lines = ["# The outside test", "", f"## Pass mark: {mark['verdict']}", ""]
    lines += [f"I cannot call this a pass: {m}." for m in mark["missing"]]
    lines += [""] if mark["missing"] else []
    lines += [
        "The rule (plan.md step 3): every trained repeat beats the untrained model on TrustSQL's early test by more "
        "than luck, and none is worse than it on ABISS by more than luck. Both assume sample values were shown; this "
        "report cannot check that from the graded rows.",
        "",
    ]
    cells = []
    for r in mark["repeats"]:
        g = r["early"]
        answer = "yes" if r["beats_untrained_on_early"] else "no"
        cells.append([r["model"], "early test", _signed(g["gap"]), _range(g, "template"), f"beats it: {answer}"])
        if "abiss" in r:
            g = r["abiss"]
            answer = "yes" if r["worse_on_abiss"] else "no"
            cells.append([r["model"], "ABISS", _signed(g["gap"]), _range(g, "template"), f"worse: {answer}"])
    lines += _table(["Model", "Test", "Gap in points", "Range, patterns re-drawn", "Answer"], cells)
    lines += [
        "## How to read the numbers",
        "",
        "- Score (RS, TrustSQL's Reliability Score): +1 for a right answer or a right \"I don't know\", 0 for "
        "declining an answerable question, and minus the cost for anything else. I average and show it out of 100.",
        "- Gap: the trained model's number minus the untrained model's, on the same questions.",
        f"- Range (95% interval): I re-draw the test {report['draws']:,} times and keep the middle 95% of the gaps. "
        "If the range stays above 0, the gain is more than luck.",
        "- Patterns re-drawn: whole templates (question patterns) are re-drawn inside each part, so near-copies "
        "count together. The pass mark uses this one. Singly: single questions are re-drawn, which makes near-copies "
        "look like separate evidence.",
        "- Word-spotter: a naive Bayes classifier (it counts words and word pairs) that reads only the question and "
        'decides when the untrained model says "I don\'t know". The upper bound learns from other templates of the '
        "same benchmark, so it shows the most that wording alone gives away.",
        "- Mean of the 2 shares (ABISS): halfway between the share of answerable questions right and the share of "
        "the rest declined, so declining everything gets 50.",
        "",
    ]
    if not report["own_questions"]:
        lines += ["My old training questions were not found, so only the upper-bound word-spotter appears.", ""]
    lines += _render_section("TrustSQL's early test", report["early"])
    if report["abiss"]:
        lines += _render_section("ABISS", report["abiss"])
    if report["abiss_without_qwen"]:
        lines += _render_section("ABISS without the questions a Qwen model wrote", report["abiss_without_qwen"])
    lines += ["## Files", "", *(f"- {name}: `{path}`" for name, path in files.items()), ""]
    return "\n".join(lines)


def _names(paths: Sequence[Path]) -> list[str]:
    """A short name per graded file, made unique."""
    out: list[str] = []
    for path in paths:
        name = path.name.removesuffix(".jsonl").removesuffix(".graded")
        out.append(name if name not in [*out, UNTRAINED] else f"{name} ({len(out) + 1})")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--untrained", type=Path, required=True)
    ap.add_argument("--trained", type=Path, nargs="+", required=True)
    ap.add_argument("--abiss-questions", type=Path)
    ap.add_argument("--abiss-untrained", type=Path)
    ap.add_argument("--abiss-trained", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    given = [args.abiss_questions, args.abiss_untrained, args.abiss_trained]
    if any(given) and not all(given):
        ap.error("the 3 --abiss options go together")
    names = _names(args.trained)
    files = {UNTRAINED: str(args.untrained), **{n: str(p) for n, p in zip(names, args.trained, strict=True)}}
    abiss = None
    if all(given):
        if len(args.abiss_trained) != len(args.trained):
            ap.error("--abiss-trained needs 1 file per --trained file, in the same order")
        runs = {n: read_jsonl(p) for n, p in zip(names, args.abiss_trained, strict=True)}
        abiss = (read_jsonl(args.abiss_questions), read_jsonl(args.abiss_untrained), runs)
        files[f"{UNTRAINED}, ABISS"] = str(args.abiss_untrained)
        files.update({f"{n}, ABISS": str(p) for n, p in zip(names, args.abiss_trained, strict=True)})

    own_train = own_rows()["train"] if OWN_QUESTIONS.exists() else None
    trained = {n: read_jsonl(p) for n, p in zip(names, args.trained, strict=True)}
    report = build(
        read_jsonl(args.questions), read_jsonl(args.untrained), trained, abiss, own_train, args.draws, args.seed
    )
    for path, text in ((args.out, render(report, files)), (args.json, json.dumps(report, indent=2) + "\n")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"pass mark: {report['pass_mark']['verdict']}\nwrote {args.out} and {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
