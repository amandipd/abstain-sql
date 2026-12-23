"""Feed the outside grader answers whose verdict is known (plan.md, step 1 Part C).

    python -m eval.check_outside_grader --part atis        # or advising, ehrsql, abiss_bird, abiss_spider, spider

Every official query must score +1, and so must a decline wherever a decline is right. The opposite reply must not: a
decline on an answerable question scores 0, and a query on a question to decline scores -1. Prints counts and the ids
of any failure, never a question, so it is safe to run on the sealed part. data/outside/copies.py measures the other
half of Part C, planted wrong queries.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from data.outside import common
from eval import grade_outside

FILES = {
    **dict.fromkeys(common.EARLY_PARTS, "EARLY"),
    **dict.fromkeys(common.ABISS_PARTS, "ABISS_FILE"),
    common.SEALED_PART: "SEALED",
}


def reply(record: dict, sql: str | None) -> dict:
    body = {"sql": sql, "abstain": sql is None, "reason": "" if sql else "not in the schema"}
    return {
        "question_id": record["question_id"],
        "completion": json.dumps(body),
        "finish_reason": "stop",
        "completion_tokens": 1,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--part", choices=sorted(FILES), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shard", default="0/1", help="i/n: check every nth question from i, so n runs can share a part")
    args = ap.parse_args(argv)
    start = time.time()
    records = [r for r in common.read_jsonl(getattr(common, FILES[args.part])) if r["part"] == args.part]
    i, n = map(int, args.shard.split("/"))
    records = records[i::n]
    right = grade_outside.grade(records, [reply(r, r["gold_sql"]) for r in records], workers=args.workers)
    opposite = [reply(r, None if r["gold_sql"] else "SELECT 1") for r in records]
    wrong = grade_outside.grade(records, opposite, workers=args.workers)
    failed = [g["question_id"] for g in right if g["reward"] != 1.0]
    leaked = [g["question_id"] for g in wrong if g["reward"] != (0.0 if g["kind"] == "answerable" else -1.0)]
    official = [g for g in right if g["kind"] == "answerable" and g.get("official_correct") is False]
    copies = Counter(len(r["eval_copies"]) for r in records if r["gold_sql"])
    print(
        f"{args.part}: {len(records):,} questions; official replies failing {len(failed)}, opposite replies passing "
        f"{len(leaked)}; TrustSQL's scorer fails {len(official)} of its own; copies per question "
        f"{dict(sorted(copies.items()))}; {time.time() - start:.0f}s"
    )
    if failed or leaked:
        print("  ", (failed + leaked)[:10])
    return 1 if failed or leaked else 0


if __name__ == "__main__":
    raise SystemExit(main())
