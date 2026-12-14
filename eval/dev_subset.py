"""A fixed, balanced subset of the dev split for "before" scores and gate checks (plan steps 3.3 and 7.6).

The 50-question test drive (step 3.2) sampled by kind only, so it happened to hold no top-N questions. This
subset fixes that: 20 answerable questions from each of the 7 SQL shapes (140) and 20 from each of the 3
decline kinds (60), 200 in all, keeping the 70% answerable share. The question ids go to
data/splits/dev200.json, a small file kept in git, so every later run and every frontier baseline (gate G6)
answers exactly the same 200 questions. It also writes the full records to a JSONL file for upload.

Run from the repo root after the generator and the split (seconds):

    uv run python -m eval.dev_subset
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from data import make_splits

ROOT = Path(__file__).resolve().parent.parent
IDS_OUT = ROOT / "data" / "splits" / "dev200.json"
RECORDS_OUT = ROOT / "runs" / "subsets" / "dev200.jsonl"

SHAPES = ("aggregate", "date_range", "filter", "group_by", "join", "order_limit", "subquery")
DECLINE_KINDS = ("ambiguous", "out_of_scope", "unanswerable")
PER_SHAPE = 20
PER_DECLINE_KIND = 20
SEED = 0


def stratum(record: dict) -> str:
    """The group a record is balanced within: its SQL shape if answerable, else its decline kind."""
    return record["shape"] if record["kind"] == "answerable" else record["kind"]


def balanced_subset(
    records: list[dict], per_shape: int = PER_SHAPE, per_decline: int = PER_DECLINE_KIND, seed: int = SEED
) -> list[dict]:
    """per_shape answerable records from each shape and per_decline from each decline kind, in input order."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        groups[stratum(r)].append(i)
    wanted = {**{s: per_shape for s in SHAPES}, **{k: per_decline for k in DECLINE_KINDS}}
    keep: list[int] = []
    for name, n in wanted.items():
        pool = groups.get(name, [])
        if len(pool) < n:
            raise ValueError(f"{name}: {len(pool)} records, need {n}")
        keep += random.Random(f"{seed}:{name}").sample(pool, n)
    return [records[i] for i in sorted(keep)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--ids-out", type=Path, default=IDS_OUT)
    ap.add_argument("--records-out", type=Path, default=RECORDS_OUT)
    args = ap.parse_args(argv)

    subset = balanced_subset(make_splits.load_split(args.split), seed=args.seed)
    args.ids_out.write_text(
        json.dumps(
            {"split": args.split, "seed": args.seed, "question_ids": [r["question_id"] for r in subset]}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    args.records_out.parent.mkdir(parents=True, exist_ok=True)
    with args.records_out.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in subset)
    print(f"{len(subset)} questions -> {args.ids_out} and {args.records_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
