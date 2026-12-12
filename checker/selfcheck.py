"""Check the judge against the whole built dataset; writes results/checker_selfcheck.json (plan steps 2.3 and 2.5).

3 checks over every answerable question in data/instances/questions.jsonl:

- Every gold query, judged as a prediction against itself on its 5 copies, must be correct.
- Rule 2's ORDER BY reading (`outer_order_by`) must agree with the audit's token-level reading and with the question
  template: only the order_limit shape sorts.
- Every planted mistake from the answer audit (data/generator/audit.py: a dropped condition, a reversed sort, a `>`
  swapped with `>=`, a `BETWEEN` end made exclusive) is judged, and the rejections are counted by kind. The counts
  should equal the audit's own, since the judge applies the same 5-copy, multiset, 4-place comparison.

Run from the repo root, after the Phase 1 build (about a minute):

    uv run python -m checker.selfcheck
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from checker.testsuite import gold_results, judge, outer_order_by
from data.generator import audit
from data.generator.copies import copy_paths

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = ROOT / "data" / "instances"
OUT = ROOT / "results" / "checker_selfcheck.json"


def planted(sql: str) -> list[tuple[str, str]]:
    """Every planted mistake the answer audit makes from one gold query, as (kind, SQL)."""
    out = [("drop_condition", m) for m in audit.drop_condition(sql)]
    out += [("reverse_sort", m) for m in audit.reverse_sort(sql)]
    sides = audit.strict_inclusive_sides(sql)
    out += [(f"strict_inclusive/{s}", m) for s, m in zip(sides, audit.strict_inclusive(sql), strict=True)]
    out += [("between_endpoint", m) for m in audit.between_endpoint(sql)]
    return out


def run(instances: Path = INSTANCES, out: Path = OUT) -> dict:
    records = [json.loads(line) for line in (instances / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    answerable = [r for r in records if r["kind"] == "answerable"]
    self_correct = order_disagreements = 0
    self_seconds = 0.0
    total, rejected = Counter(), Counter()
    started = time.perf_counter()
    for r in answerable:
        sql = r["gold_sql"]
        paths = copy_paths(instances / r["schema_id"])  # the 5 training copies the audit used
        gold = gold_results(sql, paths)
        ordered = outer_order_by(sql)
        order_disagreements += ordered != audit.orders_rows(sql) or ordered != (r["shape"] == "order_limit")
        t = time.perf_counter()
        self_correct += judge(sql, sql, paths, gold=gold).correct
        self_seconds += time.perf_counter() - t
        for kind, mutant in planted(sql):
            total[kind] += 1
            rejected[kind] += not judge(mutant, sql, paths, gold=gold).correct
    summary = {
        "answerable": len(answerable),
        "gold_correct_against_itself": self_correct,
        "order_flag_disagreements": order_disagreements,
        "mean_ms_per_judgement": round(1000 * self_seconds / len(answerable), 2),
        "planted_mistakes": {k: {"rejected": rejected[k], "total": total[k]} for k in sorted(total)},
        "seconds": round(time.perf_counter() - started, 1),
    }
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
