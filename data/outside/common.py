"""The format every part of the outside test shares (plan.md, step 1).

Everything is written under data/external/outside/, which git ignores, so the benchmarks are never republished:

    <schema_id>/copy_0.sqlite        the benchmark's own database
    <schema_id>/copy_1.sqlite ...    the same database with random rows deleted (data/outside/copies.py)
    <schema_id>/layout_plain.sql     the CREATE TABLE text a model sees (data/outside/layouts.py)
    <schema_id>/layout_values.sql    the same with sample values beside each column
    early.jsonl                      TrustSQL's flights, courses and hospital parts
    abiss.jsonl                      ABISS, its BIRD and Spider halves
    sealed_spider.jsonl              TrustSQL's Spider part: no model answers it before plan step 6

One record per question:

    question_id      "<part>__<the benchmark's own id>", unique across all files
    schema_id        the database's folder name, "<part>__<db_id>"
    source, part     "trustsql" or "abiss", and one of PARTS
    kind             "answerable", "unanswerable", "ambiguous" or "out_of_scope", as in my own questions
    decline_subtype  the benchmark's own label for a question to decline, else None
    question         word for word
    notes            ABISS's evidence text when it has any, else None
    gold_sql         the official query with its clock fixed (fix_clock), or None for a question to decline
    template         what the question was built from, so near-copies can be counted together
    difficulty       the benchmark's own label, or None
    author_model     the model that wrote an ABISS question, else None
    eval_copies      the copy numbers it is graded on, copy 0 always among them; [] for a question to decline
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "data" / "external"
TRUSTSQL = EXTERNAL / "trustsql" / "dataset"
ABISS = EXTERNAL / "abiss"
OUT = EXTERNAL / "outside"

EARLY_PARTS = ("atis", "advising", "ehrsql")
SEALED_PART = "spider"
ABISS_PARTS = ("abiss_bird", "abiss_spider")
PARTS = (*EARLY_PARTS, SEALED_PART, *ABISS_PARTS)

EARLY = OUT / "early.jsonl"
ABISS_FILE = OUT / "abiss.jsonl"
SEALED = OUT / "sealed_spider.jsonl"

NOW = "2100-12-31 23:59:00"  # the moment TrustSQL's own scorer calls now
TIMEOUT_S = 60.0  # TrustSQL's own limit for one query


def fix_clock(sql: str) -> str:
    """The query with SQLite's clock set to NOW, as TrustSQL's scorer does, for official and model queries alike."""
    sql = re.sub(r"\bcurrent_timestamp\b|\bcurrent_time\b", f"'{NOW}'", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\bcurrent_date\b", f"'{NOW[:10]}'", sql, flags=re.IGNORECASE)
    return re.sub(r"(['\"])now\1", f"'{NOW}'", sql, flags=re.IGNORECASE)


def folder(schema_id: str) -> Path:
    return OUT / schema_id


def copy_path(schema_id: str, k: int) -> Path:
    return folder(schema_id) / f"copy_{k}.sqlite"


def layout_path(schema_id: str, values: bool) -> Path:
    return folder(schema_id) / ("layout_values.sql" if values else "layout_plain.sql")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
