"""Pick the 100 TrustSQL questions people check by hand, without showing the official reply (plan.md, step 1 Part D).

    python -m data.outside.label_check

Draws from the early test only: about 33 each from flights, courses and hospital, half answerable and half to decline,
declines spread over their 5 kinds, and at most 1 question per template, so near-copies do not count twice. The first
30 are the ones I answer; Claude agents answer all 100. Writes 2 files under data/external/outside/check/:

    blind.jsonl   a number, the question, and the database's name; nothing that hints at the official reply
    key.jsonl     the same numbers with the official reply; nobody opens it until every answer is in

SEEN holds questions whose official reply came up while I was planning this check. They are never drawn.
"""

from __future__ import annotations

import random
from collections import defaultdict

from data.outside import common

SEED = 20261222
TOTAL, MINE = 100, 30
SEEN = (
    "upper-level cs courses",
    "soc 515",
    "earliest flight from boston",
    "fluid",
    "license numbers of the trucks",
    "average latitude",
    "untreated hypertension",
    "course descriptions into an audio",
    "readi-cat",
)


def pick(records: list[dict], total: int, seed: int = SEED) -> list[dict]:
    """`total` records: parts in turn, answerable and declines in turn, subtypes in turn, templates never repeated."""
    rng = random.Random(seed)
    pools: dict[tuple[str, bool], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if not any(s in r["question"].lower() for s in SEEN):
            decline = r["kind"] != "answerable"
            pools[r["part"], decline][r["decline_subtype"] or "answerable"].append(r)
    parts = sorted({part for part, _ in pools})
    turns = {key: rng.sample(sorted(kinds), len(kinds)) for key, kinds in sorted(pools.items())}
    for _, kinds in sorted(pools.items()):
        for rows in kinds.values():
            rows.sort(key=lambda r: r["question_id"])
            rng.shuffle(rows)
    chosen, used, taken = [], set(), defaultdict(int)
    while len(chosen) < total:
        i = len(chosen)
        key = (parts[i % len(parts)], (i // len(parts)) % 2 == 1)
        subtype = turns[key][taken[key] % len(turns[key])]
        taken[key] += 1
        rows = pools[key][subtype]
        while rows and (rows[-1]["part"], rows[-1]["template"]) in used:
            rows.pop()
        if rows:
            r = rows.pop()
            used.add((r["part"], r["template"]))
            chosen.append(r)
        elif not any(pools[key].values()):
            raise ValueError(f"{key} ran out of questions")
    return chosen


def split(chosen: list[dict], mine: int, seed: int = SEED) -> list[dict]:
    """My questions first, then the rest, each half shuffled so the order says nothing about the reply."""
    first, rest = list(chosen[:mine]), list(chosen[mine:])
    rng = random.Random(seed + 1)
    rng.shuffle(first)
    rng.shuffle(rest)
    return first + rest


def main() -> int:
    chosen = split(pick(common.read_jsonl(common.EARLY), TOTAL), MINE)
    folder = common.OUT / "check"
    blind = [
        {"n": n, "part": r["part"], "schema_id": r["schema_id"], "question": r["question"]}
        for n, r in enumerate(chosen, 1)
    ]
    keys = ("question_id", "kind", "decline_subtype", "gold_sql", "template")
    common.write_jsonl(folder / "blind.jsonl", blind)
    common.write_jsonl(folder / "key.jsonl", [{"n": n, **{k: r[k] for k in keys}} for n, r in enumerate(chosen, 1)])
    print(f"wrote {len(chosen)} questions to {folder}; the first {MINE} are mine")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
