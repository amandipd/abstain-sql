"""Part 1: how many of the 5 copies catch each planted mistake from the answer audit?

A mistake caught by only 1 copy is caught with no room to spare: drop that copy and it slips through. For each kind
of planted mistake this counts how many of the 5 copies expose it, then works out how many would slip through if
the judge used only k of the 5 copies, picked at random. Writes experiments/copies/margin.json.

Run from the repo root after the Phase 1 build (about a minute):

    uv run python experiments/copies/margin.py
"""

import json
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from checker.execute import OK, run_on_copies  # noqa: E402
from checker.selfcheck import planted  # noqa: E402
from checker.testsuite import gold_results, outer_order_by, same_result  # noqa: E402

INSTANCES = ROOT / "data" / "instances"
OUT = Path(__file__).with_name("margin.json")
BOUNDARY = ("strict_inclusive/number_column", "strict_inclusive/date_column", "strict_inclusive/count")


def group(kind: str) -> str:
    if kind in BOUNDARY or kind == "between_endpoint":
        return "off_by_one_boundary"
    if kind.startswith("strict_inclusive/"):
        return "boundary_on_average_or_subquery (exempt)"
    return kind


def main() -> dict:
    records = [json.loads(line) for line in (INSTANCES / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    catches: dict[str, Counter] = defaultdict(Counter)  # kind -> how many copies caught each mistake
    for r in records:
        if r["kind"] != "answerable":
            continue
        sql = r["gold_sql"]
        paths = [INSTANCES / r["schema_id"] / f"copy_{k}.sqlite" for k in range(1, 6)]
        gold, ordered = gold_results(sql, paths), outer_order_by(sql)
        for kind, mutant in planted(sql):
            results = run_on_copies(paths, mutant)
            n = sum(
                p.status != OK or p.truncated or not same_result(g.rows, p.rows, ordered)
                for g, p in zip(gold, results, strict=True)
            )
            catches[group(kind)][n] += 1
    summary = {}
    for kind, c in sorted(catches.items()):
        total = sum(c.values())
        # chance a mistake caught by n of 5 copies is missed by k copies picked at random: C(5-n, k) / C(5, k)
        missed = {k: sum(c[n] * comb(5 - n, k) / comb(5, k) for n in range(1, 6)) for k in range(1, 6)}
        slip = {k: round(100 * m / total, 1) for k, m in missed.items()}
        summary[kind] = {
            "mistakes": total,
            "caught_by_n_of_5_copies": {n: c[n] for n in range(6)},
            "percent_slipping_through_with_k_random_copies": slip,
        }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
