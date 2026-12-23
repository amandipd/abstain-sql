"""Assemble round 1's new questions (plan step 7.3): the candidates to filter, and a dev probe.

Round 1 adds question patterns aimed at where the round-0 2B failed (results/rounds/round_0_failures.md).
hard_answerable.py writes the harder answerable patterns; hard_declines.py writes questions to decline, each
paired with an answerable twin that states the missing piece. This module runs both over every design and
writes 2 files:

- `archive/data/rounds/round_1/candidates.jsonl`: every new question on a training topic. These go to the difficulty
  filter (train/difficulty_filter.py, plan step 6.0's rule), which keeps the answerable ones the trained
  round-0 2B gets right on 1 to 7 of 8 samples.
- `archive/data/rounds/round_1/probe_dev.jsonl`: the same patterns on the dev topics. It is never trained on. It shows
  whether round 1 fixed the failures it aimed at, family by family; the 2,240 dev questions stay the main score
  and stay unchanged, so every round compares with round 0.

A new question is dropped if its text or its gold query already appears anywhere in round 0's questions, in any
split, and the declines module never repeats a question text or query the answerable module already used.
Every answerable record gets `eval_copies` the way round 0's do, so dev grading uses copies 1 to 20 where the
gold answer is well defined.

Run from the repo root after the round-0 build (a few minutes):

    uv run python -m data.generator.round1
    uv run python -m data.generator.round1 --designs 20   # a quick look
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
from data.generator import eval_copies, hard_answerable, hard_declines

ROOT = Path(__file__).resolve().parent.parent.parent
INSTANCES = ROOT / "data" / "instances"
OUT = ROOT / "archive" / "data" / "rounds" / "round_1"
CANDIDATES = "candidates.jsonl"
PROBE = "probe_dev.jsonl"
SUMMARY = "summary.json"
TARGET_ANSWERABLE = 12  # harder answerable questions per design
TARGET_PAIRS = 6  # decline-and-twin pairs per design
SPLITS_WRITTEN = ("train", "dev")


def round0_texts(path: Path = make_splits.QUESTIONS) -> tuple[set[str], set[str]]:
    """Every round-0 question text and gold query, across all splits."""
    texts, sqls = set(), set()
    for r in make_splits.read_questions(path):
        texts.add(r["question"])
        if r["gold_sql"]:
            sqls.add(r["gold_sql"])
    return texts, sqls


def _design(args: tuple[str, int, int, int, frozenset, frozenset]) -> tuple[list[dict], dict[str, Counter]]:
    folder, seed, target, pairs, texts, sqls = args
    folder = Path(folder)
    schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    paths = cp.copy_paths(folder)
    answerable, a_out = hard_answerable.generate(
        schema, paths, seed=seed, target=target, exclude_sql=sqls, exclude_questions=texts
    )
    used_texts = texts | {r["question"] for r in answerable}
    used_sqls = sqls | {r["gold_sql"] for r in answerable}
    declines, d_out = hard_declines.generate(
        schema, paths, seed=seed, target_pairs=pairs, exclude_sql=used_sqls, exclude_questions=used_texts
    )
    records = drop_two_route_pairs(answerable + declines, schema)
    for r in records:
        r["eval_copies"] = graded_copies(r, schema, folder) if r["kind"] == "answerable" else None
    return records, {"answerable": Counter(a_out), "declines": Counter(d_out)}


_TABLE_REF = re.compile(r'\b(?:FROM|JOIN)\s+"?(\w+)', re.IGNORECASE)


def drop_two_route_pairs(records: list[dict], schema: dict) -> list[dict]:
    """Drop every answerable record, and its twin, whose gold reads 2 tables that links connect by 2 or more routes.

    "Labs that have a project ..." has 2 readings when a project reaches a lab directly and also through its lead
    researcher. hard_answerable skips such pairs itself; this applies the same rule to every module's records.
    """
    d = hard_answerable.design(schema)
    tables = {t.name: t for t in d.tables}
    drop: set[str] = set()
    for r in records:
        if r["kind"] != "answerable":
            continue
        names = [n for n in dict.fromkeys(_TABLE_REF.findall(r["gold_sql"])) if n in tables]
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                ta, tb = tables[a], tables[b]
                if hard_answerable._routes(d, ta, tb) > 1 or hard_answerable._routes(d, tb, ta) > 1:
                    drop.add(r["question_id"])
                    if r.get("twin_question_id"):
                        drop.add(r["twin_question_id"])
    return [r for r in records if r["question_id"] not in drop]


def _person_tables(record: dict, schema: dict) -> list[tuple[str, str, str]]:
    """(table, first name column, last name column) for every table whose first and last names the gold reads."""
    used = {(c["table"], c["column"]) for c in record["columns_used"]}
    out = []
    for t in schema["tables"]:
        first = [c["name"] for c in t["columns"] if c["role"] == "first_name"]
        last = [c["name"] for c in t["columns"] if c["role"] == "last_name"]
        if first and last and (t["name"], first[0]) in used and (t["name"], last[0]) in used:
            out.append((t["name"], first[0], last[0]))
    return out


def graded_copies(record: dict, schema: dict, folder: Path) -> list[int]:
    """eval_copies.usable_copies, minus 2 more kinds of extra copy (6 to 20) where the gold answer is not well defined.

    - A tie at the top of a group in a "top 1 in each group" question (hard_answerable.extra_copy_ok): the
      question asks for one row per group.
    - 2 people with the same first and last name, when the gold reports names: an answer that removes repeated
      rows would then be graded wrong. usable_copies checks entity names only; copies 1 to 5 already pass the
      full check in questions._names_unique.
    - An answer of one row holding only 0 or NULL, such as a count that finds nothing: copies 1 to 5 already
      rule it out (questions._trivial), and on an extra copy it would grade a wrong filter as right.
    """
    keep = eval_copies.usable_copies(record, schema, folder)
    copy_ok = getattr(hard_answerable, "extra_copy_ok", None)
    people = _person_tables(record, schema)
    out = []
    for k in keep:
        if k <= eval_copies.TRAIN_COPIES:
            out.append(k)
            continue
        path = folder / f"copy_{k}.sqlite"
        if copy_ok is not None and not copy_ok(record, path):
            continue
        gold = cp.run_readonly(path, record["gold_sql"])
        if gold.status != "ok" or len(gold.rows) == 1 and all(v is None or v == 0 for v in gold.rows[0]):
            continue  # a count of 0 cannot tell a right filter from a wrong one that also finds nothing
        dup = False
        for table, first, last in people:
            sql = (
                f'SELECT COUNT(*) = (SELECT COUNT(*) FROM (SELECT DISTINCT "{first}", "{last}" FROM "{table}")) '
                f'FROM "{table}"'
            )
            r = cp.run_readonly(path, sql)
            if r.status != "ok" or r.rows != [(1,)]:
                dup = True
        if not dup:
            out.append(k)
    return out


def check_records(records: list[dict]) -> None:
    """Raise if ids repeat, a twin link is one-way, or 2 records share a text outside a hidden-column pair."""
    by_id = {}
    for r in records:
        if r["question_id"] in by_id:
            raise ValueError(f"repeated question_id {r['question_id']}")
        by_id[r["question_id"]] = r
    for r in records:
        twin = r.get("twin_question_id")
        if twin is not None and (twin not in by_id or by_id[twin].get("twin_question_id") != r["question_id"]):
            raise ValueError(f"{r['question_id']}: twin link to {twin} is missing or one-way")
    seen: dict[tuple[str, str], str] = {}
    for r in records:
        key = (r["schema_id"], r["question"])
        if key in seen:
            other = by_id[seen[key]]
            pair = {r["twin_question_id"], other["twin_question_id"]} == {r["question_id"], other["question_id"]}
            hidden = "hidden_column" in (r["decline_subtype"], other["decline_subtype"])
            if not (pair and hidden):
                raise ValueError(f"{r['question_id']} and {seen[key]} share a question text")
        seen[key] = r["question_id"]


def summarize(records: list[dict]) -> dict:
    kinds = Counter(r["kind"] for r in records)
    answerable = [r for r in records if r["kind"] == "answerable"]
    return {
        "questions": len(records),
        "designs": len({r["schema_id"] for r in records}),
        "by_kind": dict(kinds),
        "answerable_share": round(kinds["answerable"] / len(records), 3) if records else 0,
        "twins": sum(1 for r in records if r.get("twin_question_id")),
        "by_template": dict(sorted(Counter(r["template"] for r in records).items())),
        "by_decline_subtype": dict(Counter(r["decline_subtype"] for r in records if r["kind"] != "answerable")),
        "answerable_by_shape": dict(Counter(r["shape"] for r in answerable)),
        "answerable_by_difficulty": dict(Counter(r["difficulty"] for r in answerable)),
        "by_family": dict(Counter(r["family"] for r in records)),
    }


def build(
    root: Path = INSTANCES,
    out: Path = OUT,
    seed: int = 0,
    target: int = TARGET_ANSWERABLE,
    pairs: int = TARGET_PAIRS,
    designs: int | None = None,
    workers: int = 8,
) -> dict:
    man = make_splits.load_manifest()
    index = make_splits.topic_index(man["splits"])
    texts, sqls = round0_texts(root / "questions.jsonl")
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

    by_split: dict[str, list[dict]] = {s: [] for s in SPLITS_WRITTEN}
    outcomes = {"answerable": Counter(), "declines": Counter()}
    for (_, split), (records, out_counts) in zip(folders, results, strict=True):
        by_split[split].extend(records)
        for part, counter in out_counts.items():
            outcomes[part].update(counter)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"seed": seed, "target_answerable": target, "target_pairs": pairs}
    for split, name in (("train", CANDIDATES), ("dev", PROBE)):
        records = sorted(by_split[split], key=lambda r: r["question_id"])
        check_records(records)
        with (out / name).open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[split] = summarize(records)
    summary["outcomes"] = {k: dict(v.most_common()) for k, v in outcomes.items()}
    (out / SUMMARY).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Assemble round 1's new questions: the candidates and a dev probe.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target", type=int, default=TARGET_ANSWERABLE, help="harder answerable questions per design")
    p.add_argument("--pairs", type=int, default=TARGET_PAIRS, help="decline-and-twin pairs per design")
    p.add_argument("--designs", type=int, default=None, help="only this many designs, for a quick look")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    summary = build(
        out=args.out, seed=args.seed, target=args.target, pairs=args.pairs, designs=args.designs, workers=args.workers
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
