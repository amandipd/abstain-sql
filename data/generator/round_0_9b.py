"""Assemble the 9B repair's candidate pile (plan step 7A.3): the questions the 9B's difficulty filter will sample.

The 9B's first round 0 taught it almost nothing. 75% of its training groups had all 8 answers score the same,
because the untrained 9B got 2,468 of 3,200 answerable round-0 questions right on every sample, and it never
declined 96 of the 137 questions where a plain word fits 2 columns. So the repair trains it only on questions it
gets right on 1 to 7 of 8 samples, answerable and decline alike, from 3 sources:

1. Round 0's own training questions that already sit in that band for the 9B. These need no new sampling: the
   first filter run's samples are re-graded with `train.difficulty_filter --filter-declines`, which writes
   `archive/data/rounds/round_0_9b/from_round0.jsonl`.
2. Round 1's 3,814 harder training candidates (`archive/data/rounds/round_1/candidates.jsonl`), built for the 2B and
   never sampled from the 9B.
3. New questions for the 9B: r9_answerable.py (harder answerable families) and r9_declines.py (more questions
   where a word fits 2 columns, in frames round 1 did not use, and more action requests), each decline paired
   with an answerable twin.

This module writes sources 2 and 3 together to `candidates.jsonl`, which goes to the GPU for 8 samples each, and
the new families on the dev topics to `probe_dev.jsonl`, never trained on, which shows family by family whether
the repair moved what it aimed at. A new question is dropped if its text or gold query appears in round 0 (any
split) or in round 1's candidates or probe, and the round-1 checks apply to every new record: no 2 tables
linked by 2 routes, twin links both ways, no shared texts, `eval_copies` as round 1 sets them.

Run from the repo root (a few minutes):

    uv run python -m data.generator.round_0_9b
    uv run python -m data.generator.round_0_9b --designs 20   # a quick look

After the GPU samples the pile and `train.difficulty_filter --questions ... --filter-declines` writes the kept
candidates, `--mix` joins them with source 1 into the training file. Every kept question goes in; only if the
answerable share falls outside 65% to 70% does it drop questions of the larger side, at random with a fixed seed,
questions without a twin first, so that pairs stay whole where it can:

    uv run python -m data.generator.round_0_9b --mix archive/data/rounds/round_0_9b/filtered.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from data import make_splits
from data.generator import copies as cp
from data.generator import eval_copies, r9_answerable, r9_declines, round1

ROOT = Path(__file__).resolve().parent.parent.parent
INSTANCES = ROOT / "data" / "instances"
ROUND_1 = ROOT / "archive" / "data" / "rounds" / "round_1"
OUT = ROOT / "archive" / "data" / "rounds" / "round_0_9b"
CANDIDATES = "candidates.jsonl"
PROBE = "probe_dev.jsonl"
SUMMARY = "summary.json"
TARGET_ANSWERABLE = 16  # new harder answerable questions per design
TARGET_PAIRS = 12  # new decline-and-twin pairs per design
SPLITS_WRITTEN = ("train", "dev")
FROM_ROUND_0 = "from_round0.jsonl"
TRAIN = "train.jsonl"
MIN_ANSWERABLE, MAX_ANSWERABLE = 0.65, 0.70  # the plan's answerable share, from in-band questions only


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def used_texts(questions: Path = make_splits.QUESTIONS, round_1: Path = ROUND_1) -> tuple[set[str], set[str]]:
    """Every question text and gold query in round 0 (all splits) and in round 1's candidates and probe."""
    texts, sqls = round1.round0_texts(questions)
    for name in (round1.CANDIDATES, round1.PROBE):
        path = round_1 / name
        if path.exists():
            for r in load_jsonl(path):
                texts.add(r["question"])
                if r.get("gold_sql"):
                    sqls.add(r["gold_sql"])
    return texts, sqls


_ORDER_NO_LIMIT = re.compile(r"\bORDER\s+BY\b(?![\s\S]*\bLIMIT\b)", re.IGNORECASE)


def graded_copies(record: dict, schema: dict, folder: Path) -> list[int]:
    """round1.graded_copies, minus 2 more kinds of extra copy (6 to 20) where the gold answer is not well defined.

    - A gold that sorts every row with no LIMIT: questions._check rules out ties in the sort on copies 1 to 5
      only, and a tie on another copy would make the gold's row order one choice among several.
    - A tie at a rank an r9 question names, such as the 2nd highest (r9_answerable.extra_copy_ok).

    Copies 1 to 5 are the ones training grades on, and they already pass both checks.
    """
    keep = round1.graded_copies(record, schema, folder)
    if _ORDER_NO_LIMIT.search(record["gold_sql"]):
        keep = [k for k in keep if k <= eval_copies.TRAIN_COPIES]
    return [
        k
        for k in keep
        if k <= eval_copies.TRAIN_COPIES or r9_answerable.extra_copy_ok(record, folder / f"copy_{k}.sqlite")
    ]


def _design(args: tuple[str, int, int, int, frozenset, frozenset]) -> tuple[list[dict], dict[str, Counter]]:
    folder, seed, target, pairs, texts, sqls = args
    folder = Path(folder)
    schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    paths = cp.copy_paths(folder)
    answerable, a_out = r9_answerable.generate(
        schema, paths, seed=seed, target=target, exclude_sql=sqls, exclude_questions=texts
    )
    taken_texts = texts | {r["question"] for r in answerable}
    taken_sqls = sqls | {r["gold_sql"] for r in answerable}
    declines, d_out = r9_declines.generate(
        schema, paths, seed=seed, target_pairs=pairs, exclude_sql=taken_sqls, exclude_questions=taken_texts
    )
    records = round1.drop_two_route_pairs(answerable + declines, schema)
    for r in records:
        r["eval_copies"] = graded_copies(r, schema, folder) if r["kind"] == "answerable" else None
    return records, {"answerable": Counter(a_out), "declines": Counter(d_out)}


def build(
    root: Path = INSTANCES,
    out: Path = OUT,
    round_1: Path = ROUND_1,
    seed: int = 0,
    target: int = TARGET_ANSWERABLE,
    pairs: int = TARGET_PAIRS,
    designs: int | None = None,
    workers: int = 8,
) -> dict:
    man = make_splits.load_manifest()
    index = make_splits.topic_index(man["splits"])
    texts, sqls = used_texts(root / "questions.jsonl", round_1)
    folders = []
    for folder in sorted(root.iterdir()):
        if not (folder / "schema.json").exists():
            continue
        schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
        split = index.get((schema["family"], schema["topic"]))
        if split in SPLITS_WRITTEN:
            folders.append((folder, split))
    if designs is not None:
        random.Random(seed).shuffle(folders)
        folders = sorted(folders[:designs])
    jobs = [(str(f), seed, target, pairs, frozenset(texts), frozenset(sqls)) for f, _ in folders]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_design, jobs, chunksize=1))

    new: dict[str, list[dict]] = {s: [] for s in SPLITS_WRITTEN}
    outcomes = {"answerable": Counter(), "declines": Counter()}
    for (_, split), (records, out_counts) in zip(folders, results, strict=True):
        new[split].extend(records)
        for part, counter in out_counts.items():
            outcomes[part].update(counter)

    old = load_jsonl(round_1 / round1.CANDIDATES) if designs is None else []
    files = {
        CANDIDATES: sorted(new["train"], key=lambda r: r["question_id"]) + old,
        PROBE: sorted(new["dev"], key=lambda r: r["question_id"]),
    }
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"seed": seed, "target_answerable": target, "target_pairs": pairs}
    for name, records in files.items():
        round1.check_records(records)
        with (out / name).open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary["train_new"] = round1.summarize(files[CANDIDATES][: len(new["train"])])
    summary["train_from_round_1"] = len(old)
    summary["candidates"] = len(files[CANDIDATES])
    summary["probe_dev"] = round1.summarize(files[PROBE])
    summary["outcomes"] = {k: dict(v.most_common()) for k, v in outcomes.items()}
    (out / SUMMARY).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def mix(
    old: list[dict], new: list[dict], seed: int = 0, low: float = MIN_ANSWERABLE, high: float = MAX_ANSWERABLE
) -> list[dict]:
    """Join source 1 and the filtered pile; trim the larger side only if the answerable share leaves [low, high].

    Returns the records in input order (old, then new). A question id seen twice is kept once.
    """
    seen: set[str] = set()
    records = []
    for r in [*old, *new]:
        if r["question_id"] not in seen:
            seen.add(r["question_id"])
            records.append(r)
    ans = [r for r in records if r["kind"] == "answerable"]
    dec = [r for r in records if r["kind"] != "answerable"]
    if not records:
        return []
    share = len(ans) / len(records)
    drop_from, keep_n = None, None
    if share > high:  # too many answerable: keep a = high * (a' + d), so a' = high * d / (1 - high)
        drop_from, keep_n = ans, int(high * len(dec) / (1 - high))
    elif share < low:  # too many to decline: d' = a * (1 - low) / low
        drop_from, keep_n = dec, int(len(ans) * (1 - low) / low)
    if drop_from is None:
        return records
    rng = random.Random(f"{seed}:round_0_9b:mix")
    order = list(drop_from)
    rng.shuffle(order)
    order.sort(key=lambda r: r.get("twin_question_id") is not None)  # loners first; sort is stable
    dropped = {r["question_id"] for r in order[: len(drop_from) - keep_n]}
    return [r for r in records if r["question_id"] not in dropped]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Assemble the 9B repair's candidate pile and its dev probe.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target", type=int, default=TARGET_ANSWERABLE, help="new answerable questions per design")
    p.add_argument("--pairs", type=int, default=TARGET_PAIRS, help="new decline-and-twin pairs per design")
    p.add_argument("--designs", type=int, default=None, help="only this many designs, for a quick look")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--mix", type=Path, default=None, help="the filtered pile: write the training file and stop")
    args = p.parse_args(argv)
    if args.mix:
        records = mix(load_jsonl(args.out / FROM_ROUND_0), load_jsonl(args.mix), seed=args.seed)
        with (args.out / TRAIN).open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        kinds = Counter(r["kind"] == "answerable" for r in records)
        print(f"wrote {len(records):,} questions to {args.out / TRAIN}, {kinds[True] / len(records):.1%} answerable")
        return 0
    summary = build(
        out=args.out, seed=args.seed, target=args.target, pairs=args.pairs, designs=args.designs, workers=args.workers
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
