"""Split the questions into piles by whole topic (plan step 3.1).

Designs from one topic share its table list, so they are near-copies; a topic
therefore goes whole into one pile, and the model is always tested on topics it
never trained on. One family is held out of every pile: it is the test of a
whole area the model never saw, and the Phase 9 shift experiment calibrates on
one family and tests on another. Each other family gives its topics, in a
seeded shuffle, to train, dev, calibration, and test (4, 2, 2, 2 of 10), so
every pile has the same mix of families.

The default holds out energy_and_natural_resources, the family farthest from
every external test set. `--held-out` picks another family for a rotation run
(decision D9); give it its own `--out` file.

Writes data/splits/splits.json, a small manifest kept in git. Run from the repo
root after the generator (seconds):

    uv run python -m data.make_splits
    uv run python -m data.make_splits --held-out healthcare --out data/splits/held_out_healthcare.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from data.generator.schemas import load_families

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "instances" / "questions.jsonl"
MANIFEST = HERE / "splits" / "splits.json"

HELD_OUT_FAMILY = "energy_and_natural_resources"
HELD_OUT = "held_out"
PER_FAMILY = {"train": 4, "dev": 2, "calibration": 2, "test": 2}
SPLITS = (*PER_FAMILY, HELD_OUT)
SEED = 0


def family_topics(families: dict | None = None) -> dict[str, list[str]]:
    """Each family's topic names, in families.yaml order."""
    families = load_families() if families is None else families
    return {f: [t["name"] for t in spec["topics"]] for f, spec in families.items()}


def assign(
    topics: dict[str, list[str]], held_out: str = HELD_OUT_FAMILY, seed: int = SEED
) -> dict[str, dict[str, list[str]]]:
    """Map each split to {family: [topics]}. The held-out family goes whole to held_out."""
    if held_out not in topics:
        raise ValueError(f"unknown family {held_out!r}; expected one of {sorted(topics)}")
    need = sum(PER_FAMILY.values())
    out: dict[str, dict[str, list[str]]] = {s: {} for s in SPLITS}
    for family, names in topics.items():
        if len(set(names)) != len(names):
            raise ValueError(f"{family}: repeated topic names")
        if family == held_out:
            out[HELD_OUT][family] = sorted(names)
            continue
        if len(names) != need:
            raise ValueError(f"{family}: {len(names)} topics, need {need}")
        order = sorted(names)
        random.Random(f"{seed}:{held_out}:{family}").shuffle(order)
        start = 0
        for split, n in PER_FAMILY.items():
            out[split][family] = sorted(order[start : start + n])
            start += n
    return out


def topic_index(assignment: dict[str, dict[str, list[str]]]) -> dict[tuple[str, str], str]:
    """(family, topic) -> split; raises if a topic sits in 2 splits."""
    index: dict[tuple[str, str], str] = {}
    for split, by_family in assignment.items():
        for family, names in by_family.items():
            for name in names:
                if (family, name) in index:
                    raise ValueError(f"{family}/{name} is in {index[family, name]} and {split}")
                index[family, name] = split
    return index


def read_questions(path: Path = QUESTIONS) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def manifest(records: list[dict], assignment: dict, held_out: str, seed: int) -> dict:
    """The split file: settings, topics per split, and question counts per split and kind."""
    index = topic_index(assignment)
    counts: dict[str, Counter] = {s: Counter() for s in SPLITS}
    missing = sorted({(r["family"], r["topic"]) for r in records} - set(index))
    if missing:
        raise ValueError(f"{len(missing)} topics have questions but no split, e.g. {missing[0]}")
    for r in records:
        split = index[r["family"], r["topic"]]
        counts[split]["questions"] += 1
        counts[split][r["kind"]] += 1
    return {
        "held_out_family": held_out,
        "seed": seed,
        "topics_per_family": PER_FAMILY,
        "splits": {s: assignment[s] for s in SPLITS},
        "counts": {s: dict(sorted(counts[s].items())) for s in SPLITS},
    }


def load_manifest(path: Path = MANIFEST) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def split_of(record: dict, man: dict) -> str:
    """Which split a question record belongs to."""
    return topic_index(man["splits"])[record["family"], record["topic"]]


def load_split(name: str, manifest_path: Path = MANIFEST, questions_path: Path = QUESTIONS) -> list[dict]:
    """The question records of one split, in questions.jsonl order."""
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}; expected one of {SPLITS}")
    index = topic_index(load_manifest(manifest_path)["splits"])
    return [r for r in read_questions(questions_path) if index.get((r["family"], r["topic"])) == name]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--held-out", default=HELD_OUT_FAMILY, help="family kept out of every pile")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--questions", type=Path, default=QUESTIONS)
    ap.add_argument("--out", type=Path, default=MANIFEST)
    args = ap.parse_args(argv)

    assignment = assign(family_topics(), args.held_out, args.seed)
    man = manifest(read_questions(args.questions), assignment, args.held_out, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    for split in SPLITS:
        c = man["counts"][split]
        n_topics = sum(len(v) for v in man["splits"][split].values())
        n_q, n_a = c.get("questions", 0), c.get("answerable", 0)
        print(f"{split:12} {n_topics:3} topics  {n_q:6,} questions  {n_a:6,} answerable")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
