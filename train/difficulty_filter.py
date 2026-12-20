"""Filter round 0's training questions by how hard the untrained model finds them (plan step 6.0).

GRPO (group relative policy optimization, the training method) scores each of a question's 8 answers against
the other 7. When all 8 are right, or all 8 are wrong, every answer scores the same and the question teaches
nothing. So before round 0 I sample 8 answers per training question from the untrained 2B and keep the
answerable questions it gets right on 1 to 7 of them, as DAPO (a GRPO recipe that drops such questions) and
SQL-Trail do. Every question to decline stays.

The sampling runs on a GPU with the existing runner, from the repo root. Thinking off, temperature 1.0 and a
512-token cap match the training run; `--n 0` means every question in the train split:

    python -m modal run infra/modal_app.py::zero_shot --model Qwen/Qwen3.5-2B --split train --n 0 --samples 8 \\
        --temperature 1.0 --max-tokens 512 --thinking off --timeout-minutes 120

It writes runs/zero_shot/Qwen3.5-2B__train__think-off.jsonl and its .meta.json. The name carries no sample
count, so it would overwrite an earlier train-split run of the same model with thinking off. Then, on the laptop:

    uv run python -m train.difficulty_filter runs/zero_shot/Qwen3.5-2B__train__think-off.jsonl

I grade every answer with eval/grade.py's Grader on copies 1 to 5, the copies the training reward judges on,
and write 2 files: the kept question records, in questions.jsonl order, to data/rounds/round_0/train.jsonl
(train/configs/round0_2b_c1.yaml reads it), and a markdown report to results/rounds/round_0.md. A question with
a sample count other than `--samples` is reported, not fatal: I apply the same rule to the samples it has.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from data import make_splits
from eval.grade import ANSWERABLE, KINDS, QUESTIONS, SHAPES, Grader, load_jsonl, load_records

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "rounds" / "round_0" / "train.jsonl"
DEFAULT_REPORT = ROOT / "results" / "rounds" / "round_0.md"
DECLINE_KINDS = tuple(k for k in KINDS if k != ANSWERABLE)
TRAIN_SPLIT = "train"

# What the sampling should have used: the training run's settings (train/configs/round0_2b_c1.yaml).
EXPECTED_TEMPERATURE = 1.0
EXPECTED_MAX_TOKENS = 512

KIND_GLOSS = {
    "unanswerable": "the data it asks for is not in the schema",
    "ambiguous": "it has more than one fair reading",
    "out_of_scope": "it asks for something a query cannot give, such as a forecast",
}
SHOWN_SAMPLE_PROBLEMS = 20  # questions listed by name in the report's sample-count section


# ---------------------------------------------------------------- the pure parts


@dataclass(frozen=True)
class Count:
    """One question's samples: how many rows it had and how many were right."""

    samples: int
    correct: int


def count_correct(graded_rows: Iterable[dict]) -> dict[str, Count]:
    """Per question_id, its row count and how many rows grade_row marked correct, in first-seen order."""
    samples: Counter = Counter()
    correct: Counter = Counter()
    for row in graded_rows:
        qid = row["question_id"]
        samples[qid] += 1
        correct[qid] += bool(row["correct"])
    return {qid: Count(n, correct[qid]) for qid, n in samples.items()}


@dataclass
class Selection:
    """The filter's verdict on each question, records kept in the order they came in."""

    samples: int
    kept: list[dict] = field(default_factory=list)
    never_right: list[dict] = field(default_factory=list)  # answerable, right on 0 samples
    always_right: list[dict] = field(default_factory=list)  # answerable, right on every sample
    decline_never: list[dict] = field(default_factory=list)  # to decline, declined on 0 samples (filter_declines)
    decline_always: list[dict] = field(default_factory=list)  # to decline, declined on every sample (filter_declines)
    filter_declines: bool = False
    unsampled: list[dict] = field(default_factory=list)  # no rows at all, so not kept
    wrong_counts: dict[str, int] = field(default_factory=dict)  # question_id -> its sample count, if not `samples`

    @property
    def kept_answerable(self) -> list[dict]:
        return [r for r in self.kept if r["kind"] == ANSWERABLE]

    @property
    def kept_decline(self) -> list[dict]:
        return [r for r in self.kept if r["kind"] != ANSWERABLE]

    @property
    def answerable_sampled(self) -> list[dict]:
        return self.kept_answerable + self.never_right + self.always_right

    @property
    def decline_sampled(self) -> list[dict]:
        return self.kept_decline + self.decline_never + self.decline_always


def select(records: Sequence[dict], counts: dict[str, Count], samples: int, filter_declines: bool = False) -> Selection:
    """Keep answerable questions right on some but not all samples, and every question to decline.

    records: the candidate question records, in the order to keep them. A question whose sample count differs
    from `samples` is judged on the samples it has and listed in wrong_counts; one with no samples is not kept.
    filter_declines: apply the same band to questions to decline (plan step 7A.3, the 9B repair), where "right"
    means declined: one declined on no sample or on every sample is dropped too.
    """
    out = Selection(samples=samples, filter_declines=filter_declines)
    for record in records:
        count = counts.get(record["question_id"])
        if count is None or count.samples == 0:
            out.unsampled.append(record)
            continue
        if count.samples != samples:
            out.wrong_counts[record["question_id"]] = count.samples
        if record["kind"] != ANSWERABLE:
            if not filter_declines or 0 < count.correct < count.samples:
                out.kept.append(record)
            elif count.correct == 0:
                out.decline_never.append(record)
            else:
                out.decline_always.append(record)
        elif count.correct == 0:
            out.never_right.append(record)
        elif count.correct == count.samples:
            out.always_right.append(record)
        else:
            out.kept.append(record)
    return out


def _n(x: int) -> str:
    return f"{x:,}"


def _times(draws: int, pool: int) -> str:
    """How many times each of `pool` questions comes up on average in `draws` draws, in words."""
    if pool == 0:
        return "there is nothing to draw from, so the run cannot start"
    per = draws / pool
    if per < 1:
        return f"each comes up about {per:.2f} times on average: the run never reaches some of them"
    return f"each comes up about {per:,.1f} times on average"


def _questions(n: int) -> str:
    return f"{n:,} question" + ("" if n == 1 else "s")


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]], text_columns: int = 1) -> str:
    """A markdown table: the first `text_columns` columns aligned left, the counts after them right."""
    align = "|" + "---|" * text_columns + "---:|" * (len(headers) - text_columns)
    return "\n".join(["| " + " | ".join(headers) + " |", align] + ["| " + " | ".join(r) + " |" for r in rows])


def render_report(
    sel: Selection,
    *,
    input_name: str,
    rows: int,
    steps: int,
    questions_per_step: int,
    out_name: str,
    model: str | None = None,
    settings: dict | None = None,
    not_sampled: int = 0,
    title: str = "Round 0: the difficulty filter",
) -> str:
    """The markdown report: totals, answerable questions by shape, declines by kind, repeats, and sample problems.

    settings: the sampling run's temperature, max_tokens and thinking, from its meta file, when there is one.
    not_sampled: train-split questions with no rows in the input at all.
    """
    k = sel.samples
    answerable, kept_ans, kept_dec = sel.answerable_sampled, sel.kept_answerable, sel.kept_decline
    questions = len(answerable) + len(sel.decline_sampled)
    draws = steps * questions_per_step
    model_text = model or "the untrained model"

    setup = (
        f"I sampled {k} answers per training question from {model_text} and graded each one on database copies "
        f"1 to 5, the copies the training reward judges on. The input is `{input_name}`: {_n(rows)} answers to "
        f"{_n(questions)} questions."
    )
    if settings:
        thinking = "on" if settings.get("thinking") else "off"
        setup += (
            f" Its meta file says thinking {thinking}, temperature {settings.get('temperature')} and a cap of "
            f"{settings.get('max_tokens')} tokens per answer; training uses thinking off, temperature "
            f"{EXPECTED_TEMPERATURE:g} and {EXPECTED_MAX_TOKENS}."
        )
    declines_rule = (
        "and applied the same band to the questions to decline, where right means declined (plan step 7A.3)."
        if sel.filter_declines
        else "and kept every question to decline, as plan step 6.0 says."
    )
    out = [
        f"# {title}",
        "",
        setup,
        "",
        "GRPO (group relative policy optimization, the training method) scores each answer against the other "
        "answers to the same question. When all of them are right, or all wrong, they score the same and the "
        f"question teaches nothing. So I kept the answerable questions the model got right on 1 to {k - 1} of its "
        f"{k} samples, as DAPO (a GRPO recipe that drops such questions) does, {declines_rule}",
        "",
        "## Totals",
        "",
        _table(
            ["What", "Questions"],
            [
                ["Questions in the input", _n(questions)],
                ["Answerable questions sampled", _n(len(answerable))],
                [f"Answerable, kept: right on some samples but not all (1 to {k - 1} of {k})", _n(len(kept_ans))],
                [f"Answerable, dropped as never right (0 of {k})", _n(len(sel.never_right))],
                [f"Answerable, dropped as always right ({k} of {k})", _n(len(sel.always_right))],
                *(
                    [
                        [f"To decline, kept: declined on 1 to {k - 1} of {k}", _n(len(kept_dec))],
                        [f"To decline, dropped as never declined (0 of {k})", _n(len(sel.decline_never))],
                        [f"To decline, dropped as always declined ({k} of {k})", _n(len(sel.decline_always))],
                    ]
                    if sel.filter_declines
                    else [["Questions to decline, all kept", _n(len(kept_dec))]]
                ),
                [f"Kept in total, written to `{out_name}`", _n(len(sel.kept))],
            ],
        ),
        "",
        f"The filter keeps {len(kept_ans) / len(answerable):.1%} of the answerable questions."
        if answerable
        else "No answerable question was sampled.",
        "",
        "## Answerable questions by shape",
        "",
        "Shape is the kind of SQL a question needs, such as a filter or a join. Each cell counts questions.",
        "",
    ]
    shapes = Counter(r.get("shape") or "unknown" for r in answerable)
    order = [s for s in SHAPES if s in shapes] + sorted(s for s in shapes if s not in SHAPES)
    by = {
        name: Counter(r.get("shape") or "unknown" for r in group)
        for name, group in (("kept", kept_ans), ("never", sel.never_right), ("always", sel.always_right))
    }
    out += [
        _table(
            ["Shape", "Sampled", "Kept", f"Never right (0 of {k})", f"Always right ({k} of {k})"],
            [[s, _n(shapes[s]), _n(by["kept"][s]), _n(by["never"][s]), _n(by["always"][s])] for s in order],
        ),
        "",
        "## Questions to decline by kind",
        "",
    ]
    if sel.filter_declines:
        subs = Counter(r.get("decline_subtype") or r["kind"] for r in sel.decline_sampled)
        dby = {
            name: Counter(r.get("decline_subtype") or r["kind"] for r in group)
            for name, group in (("kept", kept_dec), ("never", sel.decline_never), ("always", sel.decline_always))
        }
        out += [
            "The subtype says why a question must be declined, such as `ambiguous_column`: a plain word fits 2 "
            "columns. Each cell counts questions.",
            "",
            _table(
                ["Subtype", "Sampled", "Kept", f"Never declined (0 of {k})", f"Always declined ({k} of {k})"],
                [[x, _n(subs[x]), _n(dby["kept"][x]), _n(dby["never"][x]), _n(dby["always"][x])] for x in sorted(subs)],
            ),
            "",
        ]
    else:
        kinds = Counter(r["kind"] for r in kept_dec)
        kind_order = [x for x in DECLINE_KINDS if x in kinds] + sorted(x for x in kinds if x not in DECLINE_KINDS)
        out += [
            "I kept all of them, whatever the samples showed.",
            "",
            _table(
                ["Kind", "What it means", "Questions kept"],
                [[x, KIND_GLOSS.get(x, ""), _n(kinds[x])] for x in kind_order],
                text_columns=2,
            ),
            "",
        ]
    out += [
        "## How often a run repeats a question",
        "",
        f"A {_n(steps)}-step run draws {questions_per_step} questions per step, {_n(draws)} draws in all. The "
        f"abstention runs draw from all {_questions(len(sel.kept))} kept, so {_times(draws, len(sel.kept))}. "
        f"The accuracy-only baseline draws from the kept answerable ones alone, {_questions(len(kept_ans))}, so "
        f"{_times(draws, len(kept_ans))}.",
        "",
        "## Sample counts",
        "",
    ]
    if sel.wrong_counts:
        shown = list(sel.wrong_counts.items())[:SHOWN_SAMPLE_PROBLEMS]
        out += [
            f"{_questions(len(sel.wrong_counts))} had a number of samples other than {k}. I judged each on the "
            "samples it had, with the same rule: kept if right on some but not all."
            + (f" The first {len(shown)}:" if len(sel.wrong_counts) > len(shown) else ""),
            "",
            _table(["Question", "Samples"], [[f"`{q}`", _n(n)] for q, n in shown]),
        ]
    else:
        out.append(f"Every question had exactly {k} samples.")
    if not_sampled:
        out += [
            "",
            f"{_questions(not_sampled)} from the train split have no answers in the input, so the filter never "
            "saw them and none of them is kept.",
        ]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- files and the command line


def _meta(path: Path) -> dict | None:
    """The sampling run's settings from `<input>.meta.json`, or None when there is no meta file."""
    meta = path.with_name(path.name.removesuffix(".jsonl") + ".meta.json")
    if not meta.exists():
        return None
    return json.loads(meta.read_text(encoding="utf-8")).get("settings")


def _setting_warnings(settings: dict | None, rows: Sequence[dict], samples: int) -> list[str]:
    warnings = []
    if any(r.get("thinking") for r in rows):
        warnings.append("some rows were sampled with thinking on; training runs with thinking off")
    if settings:
        if settings.get("temperature") != EXPECTED_TEMPERATURE:
            warnings.append(f"temperature {settings.get('temperature')}, not {EXPECTED_TEMPERATURE:g}")
        if settings.get("max_tokens") != EXPECTED_MAX_TOKENS:
            warnings.append(f"max tokens {settings.get('max_tokens')}, not {EXPECTED_MAX_TOKENS}")
        if settings.get("samples") != samples:
            warnings.append(f"the run asked for {settings.get('samples')} samples, not {samples}")
    return warnings


def _shown_path(path: Path) -> str:
    """The path relative to the repo root when it lies inside it, with forward slashes."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def write_records(path: Path, records: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m train.difficulty_filter", description=__doc__.split("\n\n")[0])
    p.add_argument("input", type=Path, help="eval/generate.py output on the train split, several samples each")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where to write the kept question records")
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="where to write the markdown report")
    p.add_argument("--samples", type=int, default=8, help="samples each question should have (default 8)")
    p.add_argument("--steps", type=int, default=300, help="training steps per run (default 300)")
    p.add_argument("--questions-per-step", type=int, default=8, help="questions drawn per step (default 8)")
    p.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="a candidate file such as data/rounds/round_1/candidates.jsonl; every question in it is a candidate, "
        "graded on the round-0 databases, instead of the train split of questions.jsonl",
    )
    p.add_argument("--title", default="Round 0: the difficulty filter", help="the report's heading")
    p.add_argument(
        "--filter-declines",
        action="store_true",
        help="apply the 1-to-(samples-1) band to questions to decline too, right meaning declined (step 7A.3)",
    )
    p.add_argument(
        "--counts", type=Path, default=None, help="also write each question's sample and right counts as JSON"
    )
    args = p.parse_args(argv)
    if args.samples < 2:
        p.error("--samples must be at least 2, or no question can be right on some samples but not all")

    rows = load_jsonl(args.input)
    if not rows:
        print(f"{args.input} has no rows", file=sys.stderr)
        return 1
    if args.questions:
        records = load_records(args.questions)
        train = load_jsonl(args.questions)  # the candidate file's own order
        pool = f"the candidates in {args.questions.name}"
    else:
        records = load_records(QUESTIONS)
        train = make_splits.load_split(TRAIN_SPLIT, questions_path=QUESTIONS)
        pool = "the train split"
    train_ids = {r["question_id"] for r in train}
    outside = sorted({r["question_id"] for r in rows} - train_ids)
    if outside:
        print(f"{len(outside)} questions are not in {pool}, e.g. {outside[0]}; refusing", file=sys.stderr)
        return 1
    settings = _meta(args.input)
    for w in _setting_warnings(settings, rows, args.samples):
        print(f"warning: {w}", file=sys.stderr)

    grader = Grader(records, QUESTIONS.parent, purpose="train")
    graded = []
    for i, row in enumerate(rows, 1):
        graded.append(grader.grade_row(row, c=1.0))
        if i % 2000 == 0:
            print(f"graded {i:,} of {len(rows):,}", file=sys.stderr)
    counts = count_correct(graded)
    sampled = [r for r in train if r["question_id"] in counts]  # questions.jsonl order
    sel = select(sampled, counts, args.samples, filter_declines=args.filter_declines)
    if args.counts:
        args.counts.parent.mkdir(parents=True, exist_ok=True)
        args.counts.write_text(
            json.dumps({q: [c.samples, c.correct] for q, c in counts.items()}) + "\n", encoding="utf-8"
        )
    for qid, n in sel.wrong_counts.items():
        print(f"warning: {qid} has {n} samples, not {args.samples}", file=sys.stderr)
    if not sel.kept:
        print("no question survives the filter; wrote nothing", file=sys.stderr)
        return 1

    write_records(args.out, sel.kept)
    report = render_report(
        sel,
        input_name=args.input.name,
        rows=len(rows),
        steps=args.steps,
        questions_per_step=args.questions_per_step,
        out_name=_shown_path(args.out),
        model=rows[0].get("model"),
        settings=settings,
        not_sampled=len(train) - len(sampled),
        title=args.title,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")

    draws = args.steps * args.questions_per_step
    print(
        f"kept {len(sel.kept):,} questions ({len(sel.kept_answerable):,} answerable, "
        f"{len(sel.kept_decline):,} to decline); dropped {len(sel.never_right):,} never right and "
        f"{len(sel.always_right):,} always right. A {args.steps}-step run draws {draws:,}, "
        f"about {draws / len(sel.kept):.1f} per kept question.\n"
        f"wrote {args.out} and {args.report}"
    )
    if sel.wrong_counts:
        print(f"{len(sel.wrong_counts):,} questions had a sample count other than {args.samples}; see the report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
