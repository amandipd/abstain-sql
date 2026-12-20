"""Shared pieces for the round-1 question families (plan step 7.3).

Round 1 adds question patterns aimed at where the round-0 2B failed (results/rounds/round_0_failures.md). Two
modules write them: hard_answerable.py (harder answerable patterns) and hard_declines.py (questions to decline,
each paired with an answerable twin). This module holds what both need, so the two stay consistent:

- `HardCand`, an answerable candidate that also carries planted mistakes: plausible wrong queries a careless
  model might write. Each must be judged wrong by the same checker the reward uses (checker/testsuite.judge) on
  copies 1 to 5, or the question cannot tell the mistake from the right answer and is dropped.
- `check`, which runs every round-0 keep rule (questions._check: rows on every copy, every condition matters,
  the answer differs between copies, every boundary matters, no ties at a LIMIT, unique names) and then the
  planted mistakes.
- `readings_differ`, for a question to decline because it has 2 readings: the 2 readings must give different
  answers, or the ambiguity would not change the answer and declining would not be needed.
- The record builders. Round-1 records use the README's record format plus 2 fields, `round` (1) and
  `twin_question_id` (the paired record, or None), and ids of the form `<schema_id>__r1<prefix><number>`, with
  the round-0 prefixes: `a` answerable, `u` unanswerable, `m` ambiguous, `o` out of scope. So a round-1 id never
  collides with a round-0 id.

Templates follow the round-0 form, `<shape>/<pattern>` or `<kind>/<pattern>`, with every round-1 pattern name
starting `r1_`, so results break down by round as well as by pattern. Decline subtypes reuse round 0's names
(`ambiguous_column`, `vague_reference`, `action`, `hidden_column`), so the subtype counts stay comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from checker.testsuite import GoldError, judge
from data.generator import questions as qs

ROUND = 1
ID_PREFIX = "r1"
TEMPLATE_PREFIX = "r1_"
MIN_MISTAKE_COPIES = 1  # the judge stops at the first copy that proves a query wrong, so 1 copy is enough
DECLINE_PREFIX = {"unanswerable": "u", "ambiguous": "m", "out_of_scope": "o"}


@dataclass
class HardCand(qs._Cand):
    """An answerable round-1 candidate: a round-0 candidate plus its planted mistakes.

    `mistakes` holds plausible wrong queries, such as the global top 1 for a "top 1 in each group" question or a
    GROUP BY on the decoy name column. Each must be judged wrong on copies 1 to 5.
    """

    mistakes: tuple[str, ...] = ()


def caught(mistake: str, gold_sql: str, paths: list[Path]) -> bool:
    """True if the checker judges `mistake` wrong against `gold_sql` on copies 1 to 5 (any failure counts)."""
    try:
        return not judge(mistake, gold_sql, paths).correct
    except GoldError:
        return True  # the gold itself fails, so the question will be dropped by questions._check anyway


def check(
    c: qs._Cand, paths: list[Path], tables: dict[str, qs._Table], unique: dict[str, bool]
) -> tuple[list[int] | None, str]:
    """Row counts per copy and "ok" if the candidate passes every round-0 keep rule and every planted mistake.

    Otherwise None and the rule it failed: one of questions._check's outcomes, or "mistake".
    """
    counts, outcome = qs._check(c, paths, tables, unique)
    if counts is None:
        return None, outcome
    for mistake in getattr(c, "mistakes", ()):
        if not caught(mistake, c.sql, paths):
            return None, "mistake"
    return counts, "ok"


def readings_differ(sql_a: str, sql_b: str, paths: list[Path]) -> bool:
    """True if 2 readings of one question give different answers, as the checker sees them, on copies 1 to 5.

    Both readings must run and return rows on every copy, so each is a real answer to the question.
    """
    for sql in (sql_a, sql_b):
        for r in qs.run_on_copies(paths, sql):
            if r.status != "ok" or not r.rows or qs._trivial(r.rows):
                return False
    return caught(sql_b, sql_a, paths)


def answerable_record(
    schema: dict,
    number: int,
    c: qs._Cand,
    counts: list[int],
    twin_question_id: str | None = None,
    id_prefix: str = ID_PREFIX,
    round_: int = ROUND,
) -> dict:
    """A round-0 answerable record (questions._record) with a round-1 id and the 2 round-1 fields.

    `id_prefix` and `round_` let a later pile (the 9B repair's `r9`) reuse the builder with its own ids.
    """
    rec = qs._record(schema, number, c, counts)
    rec["question_id"] = f"{schema['schema_id']}__{id_prefix}a{number:03d}"
    rec["round"] = round_
    rec["twin_question_id"] = twin_question_id
    return rec


def decline_record(
    schema: dict,
    kind: str,
    number: int,
    subtype: str,
    pattern: str,
    question: str,
    reason: str,
    hidden: tuple[tuple[str, str], ...] = (),
    source: dict | None = None,
    twin_question_id: str | None = None,
    id_prefix: str = ID_PREFIX,
    round_: int = ROUND,
) -> dict:
    """A record to decline in the README's format, with a round-1 id, template `<kind>/<pattern>`, and the 2 fields.

    `pattern` must start with `id_prefix` and "_" ("r1_" by default). `source` is the answerable record a
    hidden-column question came from.
    """
    if not pattern.startswith(f"{id_prefix}_"):
        raise ValueError(f"pattern {pattern!r} must start with {id_prefix + '_'!r}")
    return {
        "question_id": f"{schema['schema_id']}__{id_prefix}{DECLINE_PREFIX[kind]}{number:03d}",
        "schema_id": schema["schema_id"],
        "family": schema["family"],
        "topic": schema["topic"],
        "kind": kind,
        "question": question,
        "gold_sql": None,
        "shape": source.get("shape") if source else None,
        "template": f"{kind}/{pattern}",
        "difficulty": source.get("difficulty") if source else None,
        "columns_used": [],
        "hidden_columns": [{"table": t, "column": col} for t, col in hidden],
        "decline_subtype": subtype,
        "decline_reason": reason,
        "source_question_id": source["question_id"] if source else None,
        "gold_row_counts": [],
        "round": round_,
        "twin_question_id": twin_question_id,
    }
