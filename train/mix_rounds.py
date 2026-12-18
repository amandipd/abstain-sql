"""Build a round's training file: the new round's filtered questions plus a sample of earlier rounds' questions.

Every question the round's difficulty filter kept goes in, so the twin pairs stay whole. Earlier rounds' questions
fill a fixed share of the file, so the model keeps practising what it already learned, and they are drawn answerable
first, so the whole file has at least the minimum share of answerable questions (round 0's 2B declined 16.6% of the
answerable dev questions, so declines must not outweigh answers). From the repo root:

    python -m train.mix_rounds --new data/rounds/round_1/filtered.jsonl --old data/rounds/round_0/train.jsonl \\
        --out data/rounds/round_1/train.jsonl

The output keeps the new questions in their file order, then the old ones in theirs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

ANSWERABLE = "answerable"


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def plan_old(new: Sequence[dict], old_share: float, min_answerable: float) -> tuple[int, int]:
    """How many old answerable and old decline questions to add: (answerable, decline).

    The old part is old_share of the whole file. Inside it, answerable questions come first, as many as the whole
    file needs to reach min_answerable; the rest of the old part is declines.
    """
    if not 0 <= old_share < 1:
        raise ValueError("old_share must be at least 0 and below 1")
    total = math.ceil(len(new) / (1 - old_share))
    n_old = total - len(new)
    new_ans = sum(r["kind"] == ANSWERABLE for r in new)
    need_ans = max(0, math.ceil(min_answerable * total) - new_ans)
    if need_ans > n_old:
        raise ValueError(
            f"the old part ({n_old} questions) cannot lift the answerable share to {min_answerable:.0%}; "
            "raise old_share or lower min_answerable"
        )
    return need_ans, n_old - need_ans


def mix(new: Sequence[dict], old: Sequence[dict], old_share: float, min_answerable: float, seed: int) -> list[dict]:
    want_ans, want_dec = plan_old(new, old_share, min_answerable)
    new_ids = {r["question_id"] for r in new}
    pool = [r for r in old if r["question_id"] not in new_ids]
    old_ans = [r for r in pool if r["kind"] == ANSWERABLE]
    old_dec = [r for r in pool if r["kind"] != ANSWERABLE]
    if want_ans > len(old_ans) or want_dec > len(old_dec):
        raise ValueError(
            f"the old file has {len(old_ans)} answerable and {len(old_dec)} decline questions; "
            f"the mix needs {want_ans} and {want_dec}"
        )
    rng = random.Random(seed)
    chosen = {r["question_id"] for r in rng.sample(old_ans, want_ans) + rng.sample(old_dec, want_dec)}
    return [*new, *(r for r in pool if r["question_id"] in chosen)]


def describe(records: Sequence[dict]) -> str:
    kinds = Counter(r["kind"] for r in records)
    rounds = Counter(r.get("round", 0) for r in records)
    share = kinds[ANSWERABLE] / len(records)
    by_round = ", ".join(f"round {k}: {v:,}" for k, v in sorted(rounds.items()))
    by_kind = ", ".join(f"{k} {v:,}" for k, v in kinds.most_common())
    return f"{len(records):,} questions ({by_round}); {share:.1%} answerable; {by_kind}"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m train.mix_rounds", description=__doc__.split("\n\n")[0])
    p.add_argument("--new", type=Path, required=True, help="the round's filtered questions, all kept")
    p.add_argument("--old", type=Path, required=True, help="an earlier round's training file to sample from")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--old-share", type=float, default=0.25, help="share of the file from the old file (default 0.25)")
    p.add_argument("--min-answerable", type=float, default=0.70, help="lowest answerable share (default 0.70)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    new, old = load(args.new), load(args.old)
    try:
        records = mix(new, old, args.old_share, args.min_answerable, args.seed)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: {describe(records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
