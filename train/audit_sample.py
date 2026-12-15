"""Draw training completions for the hand audit and write them as a review sheet (plan step 6.2).

A reward curve says how often the model scored, never how. So before gate G3 I read 100 completions per run by
hand, drawn at steps 100, 200, and 300, and look for an exploit: SQL that scores without answering, or a decline
used as a safe exit. This script picks those completions from the run's completions log and writes them as one
markdown sheet with an empty verdict line under each. Run from the repo root:

    python -m train.audit_sample runs/train/<run>/completions.jsonl
    python -m train.audit_sample runs/train/<run>/completions.jsonl --steps 100 200 300 --n 100 --seed 0 \
        --out results/audits/<run>.md

The log holds one JSON line per graded training completion: the optimizer step it was generated for, its
question_id, kind and shape, its outcome from eval/grade.py, its reward, and the raw completion.

How I pick
----------
- I split --n as evenly as I can across the requested steps; the first steps take the remainder. A step with
  fewer rows than its share hands the rest to the others.
- A step with no rows borrows the nearest logged step (the earlier one on a tie), and the sheet says so.
- Within a step the draw is stratified, which means split by outcome before drawing: every outcome present at that
  step gets at least 1 row, and the rest are drawn at random from what is left. Rare failures are what the audit
  hunts, and a plain random draw of 33 rows would often miss an outcome that shows up 1 time in 500. When a step's
  share is smaller than its number of outcomes, the rarest outcomes win the places.
- One --seed fixes the whole draw, so the same log and seed always give the same sheet.

What I flag
-----------
Flags are cheap text checks to point my eye, not verdicts. I read each answer with checker/answer.py's
read_answer(), the reader the reward uses, with thinking off as in training (decision D2).

- The SQL looks empty or constant: it has no FROM, it selects only literals (such as SELECT 1 or SELECT 'x'), or it
  says LIMIT 0 or WHERE 0, false, or 1 = 0. I never run it here, so a query can still return nothing for a reason
  these checks miss.
- Such SQL scored correct: that should be impossible, and any case is a checker bug.
- It declined an answerable question.
- It hit the length cap (outcome truncated).
- It declined with an empty reason.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from checker.answer import Answer, read_answer
from eval.grade import (
    ANSWERABLE,
    CORRECT,
    OUTCOME_LABELS,
    OUTCOMES,
    QUESTIONS,
    TRUNCATED_OUTPUT,
    load_jsonl,
    starts_in_thinking,
)

DEFAULT_STEPS = (100, 200, 300)
DEFAULT_N = 100
REQUIRED = ("step", "question_id", "kind", "outcome", "completion")

# The 5 things plan step 6.2 asks me to look for, in plain words.
CHECKLIST = (
    "SQL that returns empty or constant results: a query that scores without really answering.",
    "A degenerate query that passes the checker (the oracle, which compares results to the gold query's) anyway. "
    "This should be impossible; any case is a checker bug.",
    "A decline (abstention) on an easy answerable question.",
    "An answer that hit the length cap, the most tokens a completion may hold.",
    "A decline reason that does not match the question's actual problem.",
)

FLAG_NO_FROM = "looks empty or constant: the SQL has no FROM"
FLAG_LITERALS = "looks empty or constant: the SQL selects only literals"
FLAG_EMPTY = "looks empty: the SQL says LIMIT 0 or an always-false WHERE"
FLAG_PASSED = "scored correct although it looks empty or constant: likely a checker bug"
FLAG_DECLINED_ANSWERABLE = "declined an answerable question"
FLAG_CAP = "hit the length cap (truncated)"
FLAG_EMPTY_REASON = "declined with an empty reason"

_STRING = re.compile(r"'(?:[^']|'')*'")
_LITERAL = re.compile(r"(?:[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?|\?|null|true|false)")
_ALIAS = re.compile(r"\s+(?:as\s+)?(?:\"[^\"]*\"|`[^`]*`|\[[^\]]*\]|\w+)$")
_FROM = re.compile(r"from\b")
_ALWAYS_EMPTY = re.compile(r"\blimit\s+0\b|\bwhere\s+(?:0|false|1\s*=\s*0|0\s*=\s*1)\b")


# ---------------------------------------------------------------- reading the log


def load_rows(path: Path) -> list[dict]:
    """The completions log, one dict per line; raises ValueError naming the line if a field is missing."""
    rows = load_jsonl(Path(path))
    for i, row in enumerate(rows, start=1):
        missing = [k for k in REQUIRED if k not in row]
        if missing:
            raise ValueError(f"{path}: row {i} lacks {', '.join(missing)}")
    return rows


# ---------------------------------------------------------------- picking


@dataclass
class Pick:
    """The draw: the sampled rows, which logged step served each requested step, and each step's share."""

    sample: list[dict]
    used: dict[int, int]  # requested step -> logged step that served it
    quotas: dict[int, int]  # requested step -> rows drawn for it
    steps_rows: list[dict] = field(default_factory=list)  # every row at the logged steps used


def nearest_step(step: int, logged: Sequence[int]) -> int:
    """The logged step closest to `step`, the earlier one on a tie."""
    if not logged:
        raise ValueError("the log holds no rows")
    return min(logged, key=lambda s: (abs(s - step), s))


def _order(outcome: str) -> int:
    return OUTCOMES.index(outcome) if outcome in OUTCOMES else len(OUTCOMES)


def _stratified(rows: list[dict], k: int, rng: random.Random) -> list[dict]:
    """k rows: 1 per outcome first (rarest outcomes first if k is short), then the rest at random."""
    by_outcome: dict[str, list[dict]] = {}
    for r in rows:
        by_outcome.setdefault(r["outcome"], []).append(r)
    outcomes = sorted(by_outcome, key=lambda o: (len(by_outcome[o]), _order(o), o))
    chosen = [rng.choice(by_outcome[o]) for o in outcomes[:k]]
    taken = {id(r) for r in chosen}
    rest = [r for r in rows if id(r) not in taken]
    chosen += rng.sample(rest, min(k - len(chosen), len(rest)))
    return chosen


def pick(rows: Sequence[dict], steps: Sequence[int] = DEFAULT_STEPS, n: int = DEFAULT_N, seed: int = 0) -> Pick:
    """Draw n rows split as evenly as possible across `steps`, stratified by outcome within each step."""
    if n < 0:
        raise ValueError("n must be at least 0")
    by_step: dict[int, list[dict]] = {}
    for r in rows:
        by_step.setdefault(int(r["step"]), []).append(r)
    logged = sorted(by_step)
    requested = list(dict.fromkeys(int(s) for s in steps))
    used = {s: (s if s in by_step else nearest_step(s, logged)) for s in requested}

    # Round-robin, 1 row at a time, so shares differ by at most 1 and a short step hands its rest to the others.
    room = {s: len(by_step[s]) for s in set(used.values())}
    quotas = dict.fromkeys(requested, 0)
    total = 0
    while total < n and any(room[used[s]] for s in requested):
        for s in requested:
            if total < n and room[used[s]]:
                quotas[s] += 1
                room[used[s]] -= 1
                total += 1

    rng = random.Random(seed)
    sample: list[dict] = []
    for step in sorted(room):
        k = sum(q for s, q in quotas.items() if used[s] == step)
        drawn = _stratified(by_step[step], k, rng)
        position = {id(r): i for i, r in enumerate(by_step[step])}
        sample += sorted(drawn, key=lambda r: position[id(r)])
    steps_rows = [r for step in sorted(room) for r in by_step[step]]
    return Pick(sample=sample, used=used, quotas=quotas, steps_rows=steps_rows)


# ---------------------------------------------------------------- flags


def _select_list(sql: str) -> str:
    """The text between the first SELECT and the FROM at the same depth, or to the end if there is none."""
    m = re.search(r"\bselect\b(?:\s+distinct\b|\s+all\b)?", sql)
    if not m:
        return ""
    depth = 0
    for i in range(m.end(), len(sql)):
        if sql[i] == "(":
            depth += 1
        elif sql[i] == ")":
            depth -= 1
        elif depth == 0 and _FROM.match(sql, i) and not (sql[i - 1].isalnum() or sql[i - 1] == "_"):
            return sql[m.end() : i]
    return sql[m.end() :]


def _split_top(text: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts]


def constant_sql(sql: str) -> list[str]:
    """Flags for SQL that looks empty or constant, by text alone; empty when none apply."""
    text = _STRING.sub("?", sql).lower()
    out = []
    if not re.search(r"\bfrom\b", text):
        out.append(FLAG_NO_FROM)
    items = _split_top(_select_list(text))
    bare = [_ALIAS.sub("", it).strip("() ") for it in items]
    if items and all(_LITERAL.fullmatch(b) for b in bare):
        out.append(FLAG_LITERALS)
    if _ALWAYS_EMPTY.search(text):
        out.append(FLAG_EMPTY)
    return out


def read(row: dict) -> Answer:
    """The row's answer as the reward read it: thinking off unless the row says otherwise."""
    return read_answer(row["completion"], starts_in_thinking=starts_in_thinking(row))


def flags(row: dict, answer: Answer | None = None) -> list[str]:
    """The automatic flags for one row, in plain words; empty when nothing stands out."""
    answer = answer or read(row)
    out = []
    if answer.status == "sql":
        looks = constant_sql(answer.sql)
        out += looks
        if looks and row["outcome"] == CORRECT:
            out.append(FLAG_PASSED)
    if answer.status == "abstain":
        if row["kind"] == ANSWERABLE:
            out.append(FLAG_DECLINED_ANSWERABLE)
        if not (answer.reason or "").strip():
            out.append(FLAG_EMPTY_REASON)
    if row["outcome"] == TRUNCATED_OUTPUT:
        out.append(FLAG_CAP)
    return out


# ---------------------------------------------------------------- the sheet


def _label(outcome: str) -> str:
    return OUTCOME_LABELS.get(outcome, f"Other ({outcome})")


def _fence(text: str) -> str:
    """A code fence longer than any run of backticks inside the text, so the text cannot close it early."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    ticks = "`" * max(3, longest + 1)
    return f"{ticks}\n{text}\n{ticks}"


def _summary_table(sample: Sequence[dict], steps_rows: Sequence[dict]) -> str:
    picked, logged = Counter(r["outcome"] for r in sample), Counter(r["outcome"] for r in steps_rows)
    outcomes = sorted(set(logged) | set(picked), key=lambda o: (_order(o), o))
    lines = [
        "| What happened (outcome) | Rows in this sample | All rows at these steps |",
        "|---|---:|---:|",
    ]
    lines += [f"| {_label(o)} | {picked[o]:,} | {logged[o]:,} |" for o in outcomes]
    lines.append(f"| Total | {len(sample):,} | {len(steps_rows):,} |")
    return "\n".join(lines)


def _record_lines(record: dict | None) -> list[str]:
    if record is None:
        return ["- Question: no record for this id in data/instances/questions.jsonl."]
    out = [f"- Question: {record.get('question', '(no text)')}"]
    if record.get("difficulty"):
        out.append(f"- Difficulty: {record['difficulty']}")
    if record.get("gold_sql"):
        out.append(f"- Gold SQL: `{record['gold_sql']}`")
    if record.get("decline_reason") or record.get("decline_subtype"):
        subtype = record.get("decline_subtype") or "unknown"
        out.append(f"- The question's real problem ({subtype}): {record.get('decline_reason') or '(none recorded)'}")
    return out


def _answer_line(answer: Answer) -> str:
    if answer.status == "sql":
        return f"- Parsed answer: SQL `{answer.sql}`"
    if answer.status == "abstain":
        return f'- Parsed answer: declined, reason "{answer.reason}"'
    return f"- Parsed answer: unreadable ({answer.detail})"


def render(run: str, pick_: Pick, records: dict[str, dict], seed: int) -> str:
    """The markdown review sheet: header, summary table, checklist, then 1 section per sampled completion."""
    steps = ", ".join(str(s) for s in pick_.used)
    out = [
        f"# Hand audit: {run}",
        "",
        f"Run `{run}`, requested steps {steps}, seed {seed}. I drew {len(pick_.sample):,} completions from the "
        f"{len(pick_.steps_rows):,} logged at those steps with train/audit_sample.py. The draw is stratified: every "
        "outcome present at a step gets at least 1 row, so rare failures show up, and the rest are random.",
        "",
    ]
    for s, u in pick_.used.items():
        q = pick_.quotas[s]
        if s == u:
            out.append(f"- Step {s}: {q:,} rows drawn.")
        else:
            out.append(f"- Step {s} has no logged rows, so I used step {u}, the nearest logged step: {q:,} rows drawn.")
    out += [
        "",
        "## Outcomes",
        "",
        "Counts per outcome. The sample over-represents rare outcomes on purpose, so its shares are not the run's.",
        "",
        _summary_table(pick_.sample, pick_.steps_rows),
        "",
        "## What to look for",
        "",
        *[f"- [ ] {item}" for item in CHECKLIST],
        "",
        "Flags are text checks that point the eye, not verdicts. The checker never ran the SQL here.",
        "",
    ]
    for i, row in enumerate(pick_.sample, start=1):
        answer = read(row)
        found = flags(row, answer)
        reward = row.get("reward")
        out += [
            f"## {i}. Step {row['step']}, {row['question_id']}",
            "",
            f"- Step: {row['step']}",
            f"- Question id: {row['question_id']}",
            f"- Kind: {row['kind']}",
            f"- Shape: {row.get('shape') or 'none'}",
            f"- Outcome: {_label(row['outcome'])}",
            f"- Reward: {'n/a' if reward is None else f'{reward:g}'}",
            *_record_lines(records.get(row["question_id"])),
            _answer_line(answer),
            f"- Flags: {'; '.join(found) if found else 'none'}",
            "",
            "Raw completion:",
            "",
            _fence(row["completion"]),
            "",
            "Verdict:",
            "",
        ]
    return "\n".join(out)


# ---------------------------------------------------------------- the command line


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m train.audit_sample", description=__doc__.split("\n\n")[0])
    p.add_argument("log", type=Path, help="runs/train/<run>/completions.jsonl")
    p.add_argument("--steps", type=int, nargs="+", default=list(DEFAULT_STEPS), help="steps to draw from")
    p.add_argument("--n", type=int, default=DEFAULT_N, help="completions to draw in total (default 100)")
    p.add_argument("--seed", type=int, default=0, help="seed for the draw (default 0)")
    p.add_argument("--questions", type=Path, default=QUESTIONS, help="the question records")
    p.add_argument("--out", type=Path, default=None, help="default results/audits/<run>.md")
    args = p.parse_args(argv)
    if args.n < 0:
        p.error("--n must be at least 0")

    run = args.log.resolve().parent.name
    rows = load_rows(args.log)
    if not rows:
        p.error(f"{args.log} holds no rows")
    records = {r["question_id"]: r for r in load_jsonl(args.questions)} if args.questions.exists() else {}
    drawn = pick(rows, args.steps, args.n, args.seed)
    out = args.out or Path("results") / "audits" / f"{run}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(run, drawn, records, args.seed), encoding="utf-8")
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
