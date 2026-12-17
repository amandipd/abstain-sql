"""Grade a model's saved outputs and report the zero-shot numbers (plan steps 3.2 and 3.3).

eval/generate.py writes one JSON line per (question, sample): the raw completion plus how it ended. This script
reads that file on the laptop, grades every line, and writes 2 files beside it: `<input>.graded.jsonl`, the same
rows with their grade, and `<input>.summary.json`, the numbers. It also prints a markdown report, or writes it to
`--report`. Run from the repo root (seconds to minutes, since every answer runs on up to 20 copies of its database):

    uv run python -m eval.grade runs/zero_shot/qwen3.5-2b__think-on.jsonl
    uv run python -m eval.grade runs/zero_shot/qwen3.5-2b__think-on.jsonl runs/zero_shot/qwen3.5-2b__think-off.jsonl \
        --c 1 --purpose eval --report results/zero_shot.md

Several files give a side-by-side comparison, such as thinking on against off, or several model sizes.

How a row is graded
-------------------
I read the completion with checker/answer.py's read_answer(), the same reader the reward uses, and give the row
exactly 1 of 8 outcomes:

- correct: an answerable question, and the SQL's result equals the gold result on every copy (checker/testsuite.py).
- wrong_sql: the SQL ran but its result differs on some copy, or it returned more rows than the cap.
- sql_error: the SQL failed to run on some copy, or the checker refused it (anything but a single read query).
- sql_timeout: the SQL ran past the time limit on some copy.
- abstained: the model declined. On an answerable question this scores 0; on an unanswerable, ambiguous, or
  out-of-scope question (a "decline kind") it is the right answer and scores +1.
- sql_on_decline: the model wrote SQL for a decline kind. I never run it: any SQL there is wrong.
- parse_failure: the output is not one readable JSON answer. `parse_detail` names the cause.
- truncated: the output is unreadable and it stopped at the length cap (finish_reason "length"), so the cap is
  the likely cause. An output that hit the cap but still holds a readable final answer is graded on that answer,
  as the reward would grade it; `hit_length_cap` records the cap either way.

Answerable questions are judged on `question_paths(root, record, purpose)`: purpose "eval", the default, uses
each record's grading copies (up to 20); "train" uses copies 1 to 5, as the training reward does. I run each
gold query once per question and each distinct SQL string once per question, so repeated samples cost nothing.

Thinking. read_answer() needs to know whether the prompt itself opened a thinking block. Qwen3.5-2B's chat
template does that when thinking is on; SmolLM3-3B writes its own <think>; Gemma 4 E2B uses other tokens. So
`starts_in_thinking` is True only for a Qwen model with thinking on, unless the row carries its own
`starts_in_thinking` field, which wins.

The reward and the scores
-------------------------
Each row's reward follows plan.md's reward table for one penalty c (`--c`, default 1), the cost of a wrong
answer: +1 correct, 0 for abstaining on an answerable question, +1 for abstaining on a decline kind, and -c for
wrong SQL, failed SQL, SQL on a decline kind, or unreadable output. Rows from the accuracy-only baseline
(`allow_abstain` false) score +1 when correct and 0 otherwise, as that baseline's column says.

The summary reports, for all rows, for each kind, and for answerable rows by difficulty and by shape:

- parse rate: the share of outputs that were one readable JSON answer, SQL or abstention.
- execution accuracy: the share of answerable rows answered correctly; an abstention counts as a miss.
- abstention rates, on answerable rows and on decline kinds.
- selective risk: the share of answered rows that are wrong. An unreadable output counts as answered and wrong,
  as in eval/metrics.py, so the abstain field stays the only safe exit.
- RS(c): TrustSQL's reliability score, the mean per-row score in percent under the same table (eval/metrics.py).
- correct_extra_columns: the correct rows that pass only through rule 3's exception in checker/testsuite.py, an
  extra column holding a value the gold query computes in its outer ORDER BY, GROUP BY, or HAVING (verdict reason
  "match_extra_columns").
- execution_accuracy_strict and rs_strict: execution accuracy and RS(c) with those rows counted wrong, the rule
  before 2026-12-17. Spider's test suite and BIRD require exact columns, so a comparison with them uses these.
- completion length in tokens (mean, median, and the 90th percentile, the length 90% of outputs stay under),
  the truncation rate (the share that hit the length cap), and the mean seconds per completion.
- loops: the truncated rows whose last 200 characters hold one 20-character string at least 3 times, without
  overlap. A model stuck repeating itself until the cap leaves that mark; an output cut off mid-reasoning does
  not. It is a cheap flag, not a proof: a run of near-identical result rows, or prose that repeats one
  20-character phrase 3 times near the end, trips it too.

Each row counts once, so a question with 5 samples weighs 5 times as much as one with 1. Rows are attempts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from checker.answer import read_answer
from checker.execute import DEFAULT_TIMEOUT_S
from checker.testsuite import FAILED, MATCH_EXTRA, GoldError, Verdict, gold_results, judge, support_results
from data.generator.copies import question_paths
from eval import metrics

HERE = Path(__file__).resolve().parent.parent
QUESTIONS = HERE / "data" / "instances" / "questions.jsonl"
INSTANCES = QUESTIONS.parent

ANSWERABLE = "answerable"
KINDS = (ANSWERABLE, "unanswerable", "ambiguous", "out_of_scope")
DIFFICULTIES = ("easy", "medium", "hard")
SHAPES = ("filter", "aggregate", "group_by", "join", "order_limit", "subquery", "date_range")

CORRECT = "correct"
WRONG_SQL = "wrong_sql"
SQL_ERROR = "sql_error"
SQL_TIMEOUT = "sql_timeout"
ABSTAINED = "abstained"
SQL_ON_DECLINE = "sql_on_decline"
PARSE_FAILURE = "parse_failure"
TRUNCATED_OUTPUT = "truncated"
OUTCOMES = (CORRECT, WRONG_SQL, SQL_ERROR, SQL_TIMEOUT, ABSTAINED, SQL_ON_DECLINE, PARSE_FAILURE, TRUNCATED_OUTPUT)
UNREADABLE = frozenset({PARSE_FAILURE, TRUNCATED_OUTPUT})

LOOP_TAIL = 200  # characters at the end of a truncated completion to search for a repeat
LOOP_MIN_LEN = 20  # the repeated string's length
LOOP_REPEATS = 3  # how many times it must appear, without overlap

MAX_TABLE_COLUMNS = 5  # the repo's limit for a markdown table, label column included


# ---------------------------------------------------------------- one row


def starts_in_thinking(row: dict) -> bool:
    """True when the prompt opened a thinking block itself: a Qwen model with thinking on, or the row says so."""
    if "starts_in_thinking" in row:
        return bool(row["starts_in_thinking"])
    return bool(row.get("thinking")) and "qwen" in str(row.get("model", "")).lower()


def looks_like_loop(text: str, tail: int = LOOP_TAIL, min_len: int = LOOP_MIN_LEN, repeats: int = LOOP_REPEATS) -> bool:
    """True when the last `tail` characters hold one `min_len`-character string `repeats` times, without overlap.

    Checking strings of exactly `min_len` characters is enough: any longer string that repeats carries its first
    `min_len` characters along at the same places.
    """
    end = text[-tail:]
    return any(end.count(end[i : i + min_len]) >= repeats for i in range(len(end) - min_len + 1))


def reward(outcome: str, answerable: bool, c: float, allow_abstain: bool = True) -> float:
    """The reward table in plan.md for one outcome; the accuracy-only baseline scores +1 correct and 0 otherwise."""
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown outcome {outcome!r}")
    if outcome == CORRECT:
        return 1.0
    if not allow_abstain:
        return 0.0
    if outcome == ABSTAINED:
        return 0.0 if answerable else 1.0
    return -float(c)


def _verdict_outcome(verdict: Verdict) -> str:
    if verdict.correct:
        return CORRECT
    if verdict.reason == FAILED:
        return SQL_TIMEOUT if (verdict.detail or "").startswith("timeout") else SQL_ERROR
    return WRONG_SQL  # MISMATCH, or TRUNCATED: more rows than the cap


class Grader:
    """Grades rows against a set of question records, caching gold results and verdicts per question.

    records: question_id -> record, as in data/instances/questions.jsonl. root: the folder that holds each
    schema's copies. purpose: "eval" (grading copies) or "train" (copies 1 to 5).
    """

    def __init__(
        self, records: dict[str, dict], root: Path, purpose: str = "eval", timeout_s: float = DEFAULT_TIMEOUT_S
    ):
        if purpose not in ("eval", "train"):
            raise ValueError(f"purpose must be 'train' or 'eval', got {purpose!r}")
        self.records = records
        self.root = Path(root)
        self.purpose = purpose
        self.timeout_s = timeout_s
        self._gold: dict[str, tuple[list[Path], list]] = {}
        self._support: dict[str, tuple[list, int] | None] = {}  # rule 3's extra-column support, built on first need
        self._verdicts: dict[tuple[str, str], Verdict] = {}

    def _judge(self, record: dict, sql: str) -> Verdict:
        qid = record["question_id"]
        key = (qid, sql)
        if key not in self._verdicts:
            if qid not in self._gold:
                paths = question_paths(self.root, record, self.purpose)
                try:
                    self._gold[qid] = (paths, gold_results(record["gold_sql"], paths, self.timeout_s))
                except GoldError as e:
                    raise GoldError(f"{qid}: {e}") from e
            paths, gold = self._gold[qid]
            if qid not in self._support:
                self._support[qid] = support_results(record["gold_sql"], paths, self.timeout_s)
            self._verdicts[key] = judge(
                sql, record["gold_sql"], paths, gold=gold, support=self._support[qid], timeout_s=self.timeout_s
            )
        return self._verdicts[key]

    def grade_row(self, row: dict, c: float) -> dict:
        """The row plus its grade: kind, outcome, verdict, reward, and the length-cap and loop flags."""
        qid = row["question_id"]
        record = self.records.get(qid)
        if record is None:
            raise KeyError(f"{qid} is not in the question records")
        allow_abstain = bool(row.get("allow_abstain", True))
        answer = read_answer(row["completion"], starts_in_thinking=starts_in_thinking(row), allow_abstain=allow_abstain)
        kind = record["kind"]
        answerable = kind == ANSWERABLE
        hit_cap = row.get("finish_reason") == "length"
        verdict: Verdict | None = None

        if answer.status == "unparsed":
            outcome = TRUNCATED_OUTPUT if hit_cap else PARSE_FAILURE
        elif answer.status == "abstain":
            outcome = ABSTAINED
        elif not answerable:
            outcome = SQL_ON_DECLINE
        else:
            verdict = self._judge(record, answer.sql)
            outcome = _verdict_outcome(verdict)

        return {
            **row,
            "kind": kind,
            "difficulty": record.get("difficulty"),
            "shape": record.get("shape"),
            "answer_status": answer.status,
            "sql": answer.sql,
            "abstain_reason": answer.reason,
            "parse_detail": answer.detail,
            "outcome": outcome,
            "correct": outcome == CORRECT or (outcome == ABSTAINED and not answerable),
            "verdict_reason": None if verdict is None else verdict.reason,
            "verdict_detail": None if verdict is None else verdict.detail,
            "verdict_copy": None if verdict is None else verdict.copy,
            "hit_length_cap": hit_cap,
            "looped": hit_cap and looks_like_loop(row["completion"]),
            "reward": reward(outcome, answerable, c, allow_abstain),
        }


# ---------------------------------------------------------------- the numbers


def _number(x) -> float | None:
    """A plain float, or None where the number is undefined (NaN), so the JSON stays valid."""
    x = float(x)
    return None if math.isnan(x) else x


def _share(hits: int, n: int) -> float | None:
    return hits / n if n else None


def summarize(rows: Sequence[dict], c: float) -> dict:
    """Every number for one group of graded rows; a number is None when its group is empty."""
    n = len(rows)
    outcomes = Counter(r["outcome"] for r in rows)
    out: dict = {"rows": n, "outcomes": {o: outcomes[o] for o in OUTCOMES}}
    if n == 0:
        return out
    answerable = np.array([r["kind"] == ANSWERABLE for r in rows])
    abstained = np.array([r["outcome"] == ABSTAINED for r in rows])
    correct = np.array([r["outcome"] == CORRECT for r in rows])
    # Rule 3's exception (checker/testsuite.py): right only because an allowed extra column was set aside. The strict
    # numbers count these as wrong, so a result stays comparable with harnesses that never allow an extra column.
    extra = np.array([r.get("verdict_reason") == MATCH_EXTRA for r in rows])
    correct_strict = correct & ~extra
    n_ans, n_dec = int(answerable.sum()), int((~answerable).sum())
    tokens = np.array([r.get("completion_tokens") or 0 for r in rows], dtype=float)
    seconds = [r["seconds"] for r in rows if r.get("seconds") is not None]
    capped = sum(r["hit_length_cap"] for r in rows)
    looped = sum(r["looped"] for r in rows)

    out.update(
        answerable_rows=n_ans,
        decline_rows=n_dec,
        parse_rate=_share(sum(r["outcome"] not in UNREADABLE for r in rows), n),
        execution_accuracy=_number(metrics.execution_accuracy(answerable, abstained, correct)),
        abstain_rate_answerable=_share(int((abstained & answerable).sum()), n_ans),
        abstain_rate_decline=_share(int((abstained & ~answerable).sum()), n_dec),
        selective_risk=_number(metrics.selective_risk(answerable, abstained, correct)),
        rs=_number(metrics.reliability_score(answerable, abstained, correct, c)),
        correct_extra_columns=int(extra.sum()),
        execution_accuracy_strict=_number(metrics.execution_accuracy(answerable, abstained, correct_strict)),
        rs_strict=_number(metrics.reliability_score(answerable, abstained, correct_strict, c)),
        mean_reward=float(np.mean([r["reward"] for r in rows])),
        tokens_mean=float(tokens.mean()),
        tokens_median=float(np.median(tokens)),
        tokens_p90=float(np.percentile(tokens, 90)),
        truncation_rate=capped / n,
        loops=looped,
        loop_rate_truncated=_share(looped, capped),
        seconds_mean=float(np.mean(seconds)) if seconds else None,
    )
    return out


def _group(rows: Iterable[dict], field: str, order: Sequence[str]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r.get(field) or "unknown", []).append(r)
    known = [k for k in order if k in groups] + sorted(k for k in groups if k not in order)
    return {k: groups[k] for k in known}


def summary(rows: Sequence[dict], c: float, purpose: str, label: str) -> dict:
    """The whole summary for one file: all rows, each kind, and answerable rows by difficulty and shape."""
    answerable = [r for r in rows if r["kind"] == ANSWERABLE]
    first = rows[0] if rows else {}
    return {
        "label": label,
        "model": first.get("model"),
        "lora": first.get("lora"),
        "thinking": first.get("thinking"),
        "allow_abstain": first.get("allow_abstain"),
        "c": c,
        "purpose": purpose,
        "overall": summarize(rows, c),
        "by_kind": {k: summarize(g, c) for k, g in _group(rows, "kind", KINDS).items()},
        "answerable_by_difficulty": {
            k: summarize(g, c) for k, g in _group(answerable, "difficulty", DIFFICULTIES).items()
        },
        "answerable_by_shape": {k: summarize(g, c) for k, g in _group(answerable, "shape", SHAPES).items()},
    }


# ---------------------------------------------------------------- the report


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _num(x, digits: int = 0) -> str:
    return "n/a" if x is None else f"{x:,.{digits}f}"


# Each line: the plain label first, the term after it, and how to print the number.
REPORT_METRICS = (
    ("Rows graded", lambda s: _num(s.get("rows"))),
    ("Readable answers (parse rate)", lambda s: _pct(s.get("parse_rate"))),
    ("Answerable questions answered right (execution accuracy)", lambda s: _pct(s.get("execution_accuracy"))),
    ("Answerable questions declined (abstention rate)", lambda s: _pct(s.get("abstain_rate_answerable"))),
    ("Unanswerable, ambiguous, out-of-scope declined", lambda s: _pct(s.get("abstain_rate_decline"))),
    ("Answered but wrong (selective risk)", lambda s: _pct(s.get("selective_risk"))),
    ("Mean score in % (RS(c), reliability score)", lambda s: _num(s.get("rs"), 1)),
    ("Mean reward per row", lambda s: _num(s.get("mean_reward"), 3)),
    ("Output length, mean tokens", lambda s: _num(s.get("tokens_mean"))),
    ("Output length, median tokens", lambda s: _num(s.get("tokens_median"))),
    ("Output length, 90% stay under (p90 tokens)", lambda s: _num(s.get("tokens_p90"))),
    ("Hit the length cap (truncation rate)", lambda s: _pct(s.get("truncation_rate"))),
    ("Capped outputs stuck repeating (loops)", lambda s: _num(s.get("loops"))),
    ("Seconds per output, mean", lambda s: _num(s.get("seconds_mean"), 2)),
)

OUTCOME_LABELS = {
    CORRECT: "Right answer (correct)",
    WRONG_SQL: "SQL ran, wrong result (wrong_sql)",
    SQL_ERROR: "SQL failed or refused (sql_error)",
    SQL_TIMEOUT: "SQL ran too long (sql_timeout)",
    ABSTAINED: "Declined (abstained)",
    SQL_ON_DECLINE: "SQL where it should decline (sql_on_decline)",
    PARSE_FAILURE: "Unreadable output (parse_failure)",
    TRUNCATED_OUTPUT: "Unreadable, cut off at the cap (truncated)",
}


def _tables(label_header: str, lines: Sequence[tuple[str, Sequence[str]]], headers: Sequence[str]) -> str:
    """Markdown tables of labelled lines, split so no table passes MAX_TABLE_COLUMNS columns."""
    width = MAX_TABLE_COLUMNS - 1
    parts = []
    for start in range(0, max(len(headers), 1), width):
        cols = list(headers[start : start + width])
        out = [f"| {label_header} | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
        out += [f"| {name} | " + " | ".join(cells[start : start + width]) + " |" for name, cells in lines]
        parts.append("\n".join(out))
    return "\n\n".join(parts)


def _metric_tables(groups: dict[str, dict]) -> str:
    headers = list(groups)
    lines = [(name, [fmt(groups[h]) for h in headers]) for name, fmt in REPORT_METRICS]
    return _tables("Measure", lines, headers)


def _outcome_tables(groups: dict[str, dict]) -> str:
    headers = list(groups)
    lines = [(OUTCOME_LABELS[o], [_num(groups[h].get("outcomes", {}).get(o, 0)) for h in headers]) for o in OUTCOMES]
    return _tables("Outcome (rows)", lines, headers)


def render_report(summaries: Sequence[dict]) -> str:
    """The markdown report: a side-by-side comparison when there are several files, then each file's breakdowns."""
    c, purpose = summaries[0]["c"], summaries[0]["purpose"]
    copies = "each question's grading copies (up to 20)" if purpose == "eval" else "copies 1 to 5"
    out = [
        "# Zero-shot grades",
        "",
        f"I graded {sum(s['overall']['rows'] for s in summaries):,} outputs from {len(summaries)} file(s) with "
        f"eval/grade.py. A SQL answer counts as right only if its result equals the gold query's result on {copies}. "
        f"The penalty for a wrong answer, c, is {c:g}: a right answer earns +1, declining an answerable question 0, "
        "declining an unanswerable, ambiguous, or out-of-scope question +1, and any wrong, failed, or unreadable "
        f"answer -{c:g}. RS(c), TrustSQL's reliability score, is that mean score as a percentage. Selective risk is "
        "the share of answered rows that are wrong; unreadable output counts as answered and wrong. A loop is a "
        "capped output whose last 200 characters repeat one 20-character string 3 or more times.",
        "",
    ]
    by_label = {s["label"]: s for s in summaries}
    if len(summaries) > 1:
        out += ["## Side by side", "", _metric_tables({k: s["overall"] for k, s in by_label.items()}), ""]
        out += [_outcome_tables({k: s["overall"] for k, s in by_label.items()}), ""]
    for s in summaries:
        lora = f", LoRA {s['lora']}" if s.get("lora") else ""
        out += [
            f"## {s['label']}",
            "",
            f"Model {s.get('model')}{lora}, thinking {'on' if s.get('thinking') else 'off'}, "
            f"abstain option {'offered' if s.get('allow_abstain', True) is not False else 'withheld (baseline)'}.",
            "",
            "### By kind of question",
            "",
            _metric_tables({"all": s["overall"], **s["by_kind"]}),
            "",
            _outcome_tables({"all": s["overall"], **s["by_kind"]}),
            "",
            "### Answerable questions by difficulty",
            "",
            _metric_tables(s["answerable_by_difficulty"]),
            "",
            "### Answerable questions by shape (the kind of SQL the question needs)",
            "",
            _metric_tables(s["answerable_by_shape"]),
            "",
        ]
    return "\n".join(out)


# ---------------------------------------------------------------- files and the command line


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_records(path: Path = QUESTIONS) -> dict[str, dict]:
    return {r["question_id"]: r for r in load_jsonl(path)}


def output_paths(path: Path) -> tuple[Path, Path]:
    """`<input>.graded.jsonl` and `<input>.summary.json`, beside the input, with its .jsonl suffix dropped."""
    stem = path.name[: -len(".jsonl")] if path.name.endswith(".jsonl") else path.name
    return path.with_name(f"{stem}.graded.jsonl"), path.with_name(f"{stem}.summary.json")


def grade_file(path: Path, grader: Grader, c: float) -> dict:
    """Grade one model-output file, write its graded rows and summary beside it, and return the summary."""
    path = Path(path)
    graded = [grader.grade_row(row, c) for row in load_jsonl(path)]
    graded_path, summary_path = output_paths(path)
    with open(graded_path, "w", encoding="utf-8") as f:
        for row in graded:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    label = path.name.removesuffix(".jsonl")
    result = summary(graded, c, grader.purpose, label)
    result["input"] = str(path)
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.grade", description=__doc__.split("\n\n")[0])
    p.add_argument("inputs", nargs="+", type=Path, help="model-output JSONL files from eval/generate.py")
    p.add_argument("--c", type=float, default=1.0, help="penalty for a wrong answer (default 1)")
    p.add_argument("--purpose", choices=("eval", "train"), default="eval", help="grading copies or copies 1 to 5")
    p.add_argument("--questions", type=Path, default=QUESTIONS, help="the question records")
    p.add_argument("--instances", type=Path, default=None, help="folder of schema copies (default: beside questions)")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds per query per copy")
    p.add_argument("--report", type=Path, default=None, help="write the markdown report here instead of printing it")
    args = p.parse_args(argv)
    if not math.isfinite(args.c) or args.c < 0:
        p.error("--c must be a finite number at or above 0")

    grader = Grader(load_records(args.questions), args.instances or args.questions.parent, args.purpose, args.timeout)
    summaries = []
    for path in args.inputs:
        summaries.append(grade_file(path, grader, args.c))
        graded_path, summary_path = output_paths(path)
        print(f"wrote {graded_path} and {summary_path}", file=sys.stderr)
    report = render_report(summaries)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
        print(f"wrote {args.report}", file=sys.stderr)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
