"""Audit that questions and their gold answers match (Phase 1 quality check).

Two audits, both reproducible from this file:

1. Template audit: 2 examples of every template (the pattern that made a
   question), so each pattern behind all 13,440 questions is read at least once.
   A reviewer judges each with the gold answer visible.
2. Differential audit: 200 random answerable questions, about equally many per
   shape. Independent writers see only the schema and the question, never the
   gold, and write their own SQL; `compare` runs both on all 5 filled copies and
   lists every disagreement for a reviewer to classify.

Steps, from the repo root:

    uv run python -m data.generator.audit prepare      # writes results/audit/ inputs
    uv run python -m data.generator.audit compare      # after the writers answer
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from data.generator import copies as cp
from data.generator import prompt
from data.generator.schemas import DEFAULT_OUT

AUDIT_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "audit"
SEED = 20261127
DIFFERENTIAL_SIZE = 200
WRITERS = 4
PER_TEMPLATE = 2


def _load(root: Path) -> list[dict]:
    with (root / "questions.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _schema(root: Path, schema_id: str) -> dict:
    return json.loads((root / schema_id / "schema.json").read_text(encoding="utf-8"))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def prepare(root: Path = DEFAULT_OUT, out: Path = AUDIT_DIR) -> dict:
    records = _load(root)
    rng = random.Random(SEED)

    by_template: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_template[r["template"]].append(r)
    template_sample = []
    for template in sorted(by_template):
        for r in rng.sample(by_template[template], min(PER_TEMPLATE, len(by_template[template]))):
            schema = _schema(root, r["schema_id"])
            template_sample.append(r | {"schema_shown": prompt.render_schema(schema, r["hidden_columns"])})
    _write_jsonl(out / "template_sample.jsonl", template_sample)

    by_shape: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if r["kind"] == "answerable":
            by_shape[r["shape"]].append(r)
    shapes = sorted(by_shape)
    picks: list[dict] = []
    for i, shape in enumerate(shapes):  # as equal per shape as 200 allows
        n = DIFFERENTIAL_SIZE // len(shapes) + (1 if i < DIFFERENTIAL_SIZE % len(shapes) else 0)
        picks += rng.sample(by_shape[shape], n)
    rng.shuffle(picks)
    _write_jsonl(out / "differential_gold.jsonl", picks)
    for w in range(WRITERS):
        chunk = picks[w::WRITERS]
        blind = [
            {
                "question_id": r["question_id"],
                "schema_id": r["schema_id"],
                "question": r["question"],
                "schema_shown": prompt.render_schema(_schema(root, r["schema_id"]), []),
            }
            for r in chunk
        ]
        _write_jsonl(out / f"differential_input_{w + 1}.jsonl", blind)
    return {"templates": len(by_template), "template_sample": len(template_sample), "differential": len(picks)}


def _normalize(rows: list[tuple] | None) -> list[tuple] | None:
    """Rows as a sorted list, with decimals rounded to 4 places, so row order and float noise don't count."""
    if rows is None:
        return None
    norm = [tuple(round(v, 4) if isinstance(v, float) else v for v in row) for row in rows]
    return sorted(norm, key=repr)


def compare(root: Path = DEFAULT_OUT, out: Path = AUDIT_DIR) -> dict:
    gold = {
        r["question_id"]: r for r in (json.loads(x) for x in (out / "differential_gold.jsonl").open(encoding="utf-8"))
    }
    answers = {}
    for w in range(WRITERS):
        path = out / f"differential_answers_{w + 1}.jsonl"
        for line in path.open(encoding="utf-8"):
            a = json.loads(line)
            answers[a["question_id"]] = a["sql"]
    rows, agree = [], 0
    for qid, g in gold.items():
        paths = cp.copy_paths(root / g["schema_id"])
        gold_res = [_normalize(r.rows) for r in cp.run_on_copies(paths, g["gold_sql"])]
        sql = answers.get(qid)
        writer_res = [_normalize(r.rows) for r in cp.run_on_copies(paths, sql)] if sql else [None] * len(paths)
        same = sql is not None and gold_res == writer_res
        agree += same
        if not same:
            rows.append(
                {
                    "question_id": qid,
                    "question": g["question"],
                    "shape": g["shape"],
                    "template": g["template"],
                    "gold_sql": g["gold_sql"],
                    "writer_sql": sql,
                    "gold_result_copy1": (gold_res[0] or [])[:5],
                    "writer_result_copy1": (writer_res[0] or [])[:5]
                    if writer_res[0] is not None
                    else "error or no answer",
                    "copies_that_differ": sum(1 for a, b in zip(gold_res, writer_res, strict=True) if a != b),
                }
            )
    _write_jsonl(out / "differential_disagreements.jsonl", rows)
    summary = {"compared": len(gold), "answered": len(answers), "agree": agree, "disagree": len(rows)}
    (out / "differential_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit questions against their gold answers.")
    parser.add_argument("step", choices=["prepare", "compare"])
    args = parser.parse_args(argv)
    print(json.dumps(prepare() if args.step == "prepare" else compare(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
