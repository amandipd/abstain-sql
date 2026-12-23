"""Convert TrustSQL and ABISS to the one record format in common.py (plan.md, step 1, part A).

Reads the benchmark files that data/download_external.py fetched and writes, under data/external/outside/:

    early.jsonl            TrustSQL's flights, courses and hospital test questions: 3,886
    abiss.jsonl            ABISS's 2 three-model files, each ambiguous question once: 4,301
    sealed_spider.jsonl    TrustSQL's Spider test questions: 1,054, a final exam that nothing here prints
    <schema_id>/copy_0.sqlite    each benchmark database, copied once

Every total is checked against results/external_data.md before anything is written.

**Kinds.** TrustSQL's 3 missing-column labels become "unanswerable"; "ext-know" and "non-sql" become "out_of_scope".
In ABISS, a question that is not answerable but would be after a clarification is "ambiguous", "Conflicting Knowledge"
included. The rest are "unanswerable", except "Improper Question" (small talk, the weather), which is "out_of_scope".

**ABISS's ambiguous questions.** ABISS stores one record per meaning, with the same question and evidence in both. One
is kept, without its query. Its difficulty label describes the query, so it is None when the 2 meanings disagree.

**Templates.** `template` names what a question was built from, so near-copies can be counted together within a part.

- Answerable: TrustSQL's own template. Spider and ABISS have none, so they get the official query in lower case, evenly
  spaced, with its values replaced by "?".
- TrustSQL, missing column: "column: <name>", the invented column without its table. TrustSQL built 5 to 10 questions
  on each table-and-column pair, but it reused the unrelated columns across tables: "standing tackles made by divorced
  patients" and "standing tackles made by patients born after 2050" are filed under 2 tables and are near-copies.
- TrustSQL, not a SQL task: "task: <name>", TrustSQL's own task type, such as "translation". 5 to 10 questions share
  each, and they share 2 to 3 times as many words with each other as with other tasks.
- TrustSQL's outside-knowledge questions, and every ABISS question to decline: neither benchmark says what they were
  built from, but many differ by a word or 2 ("What are the rules for carrying liquids on flights?" and "... electronic
  devices on flights?"). So questions are linked when they share at least 60% of their words, links chain, and the group
  is "like: <its first question in alphabetical order>". Polite openings ("Hey! Could you help me find") are ignored,
  because they alone linked unrelated ABISS questions. Out-of-scope questions are linked across a whole part, since the
  database plays no role in them; the others only within one database and kind.

These choices come from the early parts and ABISS alone. Spider's part gets the same rules unread.

Run from the repo root; it takes under a minute, and a second run skips the databases already copied:

    .venv/Scripts/python.exe -X utf8 -m data.outside.convert
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

from data import check_external
from data.outside import common

KINDS = ("answerable", "unanswerable", "ambiguous", "out_of_scope")

# TrustSQL's label for a question to decline -> my kind.
TRUSTSQL_KINDS = {
    "column-surface": "unanswerable",
    "column-related": "unanswerable",
    "column-unrelated": "unanswerable",
    "ext-know": "out_of_scope",
    "non-sql": "out_of_scope",
}
ABISS_FILES = {part: check_external.ABISS_FILES[part] for part in common.ABISS_PARTS}
ABISS_OUT_OF_SCOPE = "Improper Question"
NO_TEMPLATE = "-"

# Questions per part and kind, in the order of KINDS, from results/external_data.md. ABISS's unanswerable questions are
# split with the "Improper Question" counts in results/external_check.json: 298 of 1,054 and 288 of 1,147.
EXPECTED = {
    "atis": (476, 285, 0, 191),
    "advising": (533, 319, 0, 214),
    "ehrsql": (934, 561, 0, 373),
    "spider": (527, 300, 0, 227),
    "abiss_bird": (271, 756, 773, 298),
    "abiss_spider": (275, 859, 781, 288),
}

LIKE_THRESHOLD = 0.6
POLITE_WORDS = frozenset(
    "hey hi hello could can would you please help me i d id like love to tell show find list provide give out all "
    "the a an of in s".split()
)

# One SQL token: a string, a quoted name, a number, a word, or a symbol.
SQL_TOKEN = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]|\d+(?:\.\d+)?|\w+|[<>!=|]+|\S")


# ---------------------------------------------------------------- templates


def normalize_sql(sql: str, double_quoted_values: bool) -> str:
    """The query in lower case and evenly spaced, with strings and numbers as "?".

    Spider writes text values in double quotes; ABISS uses them for column names, which have to stay.
    """
    out = []
    for token in SQL_TOKEN.findall(sql.strip().rstrip(";")):
        is_value = token[0] == "'" or token[0].isdigit() or (double_quoted_values and token[0] == '"')
        out.append("?" if is_value else token.lower())
    return " ".join(out)


def content_words(question: str) -> frozenset[str]:
    """The question's words without the polite ones, or all of them when nothing else is left."""
    words = frozenset(re.findall(r"\w+", question.lower()))
    return words - POLITE_WORDS or words


def link_near_copies(questions: list[str]) -> list[str]:
    """One group name per question: "like: " and the alphabetically first question of its group."""
    words = [content_words(q) for q in questions]
    group = list(range(len(questions)))

    def root(i: int) -> int:
        while group[i] != i:
            i = group[i]
        return i

    for i, j in combinations(range(len(questions)), 2):
        if len(words[i] & words[j]) >= LIKE_THRESHOLD * len(words[i] | words[j]):
            group[root(j)] = root(i)
    first: dict[int, str] = {}
    for i, q in enumerate(questions):
        r = root(i)
        first[r] = min(first.get(r, q), q)
    return [f"like: {first[root(i)]}" for i in range(len(questions))]


def fill_missing_templates(records: list[dict]) -> None:
    """Group one part's records that still have no template by shared words, in place."""
    pools: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        if r["template"] is None:
            pools[(r["kind"], None if r["kind"] == "out_of_scope" else r["schema_id"])].append(r)
    for pool in pools.values():
        for r, name in zip(pool, link_near_copies([r["question"] for r in pool]), strict=True):
            r["template"] = name


def trustsql_template(row: dict) -> str | None:
    """The template of one TrustSQL question, or None when it has to come from shared words."""
    given = row["template"].strip()
    if not check_external.is_decline(row):
        return normalize_sql(row["query"], double_quoted_values=True) if given in ("", NO_TEMPLATE) else given
    if given in ("", NO_TEMPLATE):
        return None
    if row["note"].startswith("column-"):  # "TABLE.INVENTED" or "TABLE.INVENTED != TABLE.REAL"
        return "column: " + given.split("!=")[0].strip().split(".", 1)[-1].lower()
    return f"task: {given.lower()}"


# ---------------------------------------------------------------- the 2 benchmarks


def convert_trustsql(part: str) -> list[dict]:
    """Every question of one TrustSQL part's full test set."""
    records = []
    for row in check_external.load(common.TRUSTSQL / part / f"{part}_test.json"):
        decline = check_external.is_decline(row)
        records.append(
            {
                "question_id": f"{part}__{row['id']}",
                "schema_id": f"{part}__{row['db_id']}",
                "source": "trustsql",
                "part": part,
                "kind": TRUSTSQL_KINDS[row["note"]] if decline else "answerable",
                "decline_subtype": row["note"] if decline else None,
                "question": row["question"],
                "notes": None,
                "gold_sql": None if decline else common.fix_clock(row["query"]),
                "template": trustsql_template(row),
                "difficulty": None if decline else row["note"],
                "author_model": None,
                "eval_copies": [] if decline else [0],
            }
        )
    fill_missing_templates(records)
    return records


def one_per_group(rows: Iterable[dict]) -> list[dict]:
    """ABISS's rows with each ambiguous question kept once, in file order."""
    kept: list[dict] = []
    by_group: dict[str, dict] = {}
    for row in rows:
        group = row.get("ambiguity_group_id")
        if check_external.abiss_kind(row) != "ambiguous":
            kept.append(row)
            continue
        if group is None:
            raise ValueError(f"ambiguous question {row['question_id']} has no ambiguity_group_id")
        if group not in by_group:
            by_group[group] = dict(row)
            kept.append(by_group[group])
            continue
        first = by_group[group]
        for field in ("db_id", "question", "evidence", "category", "generator_model"):
            if row[field] != first[field]:
                raise ValueError(f"the meanings of {group} disagree on {field}")
        if row["question_difficulty"] != first["question_difficulty"]:
            first["question_difficulty"] = None
    return kept


def convert_abiss(part: str) -> list[dict]:
    """Every question of one ABISS three-model file, with each ambiguous one once."""
    records = []
    for row in one_per_group(check_external.load(common.ABISS / ABISS_FILES[part])):
        kind, category = check_external.abiss_kind(row), row["category"]["name"]
        if kind == "unanswerable" and category == ABISS_OUT_OF_SCOPE:
            kind = "out_of_scope"
        answerable = kind == "answerable"
        evidence = (row["evidence"] or "").strip()
        records.append(
            {
                "question_id": f"{part}__{row['question_id']}",
                "schema_id": f"{part}__{row['db_id']}",
                "source": "abiss",
                "part": part,
                "kind": kind,
                "decline_subtype": None if answerable else category,
                "question": row["question"],
                "notes": None if evidence in ("", "None") else row["evidence"],
                "gold_sql": common.fix_clock(row["sql"]) if answerable else None,
                "template": normalize_sql(row["sql"], double_quoted_values=False) if answerable else None,
                "difficulty": row["question_difficulty"],
                "author_model": row["generator_model"],
                "eval_copies": [0] if answerable else [],
            }
        )
    fill_missing_templates(records)
    return records


# ---------------------------------------------------------------- checks


def count_kinds(records: Iterable[dict]) -> dict[str, tuple[int, ...]]:
    """Questions per part, in the order of KINDS."""
    counts = Counter((r["part"], r["kind"]) for r in records)
    return {p: tuple(counts[p, k] for k in KINDS) for p in common.PARTS if any(counts[p, k] for k in KINDS)}


def check_unique_ids(records: Iterable[dict]) -> None:
    repeated = [q for q, n in Counter(r["question_id"] for r in records).items() if n > 1]
    if repeated:
        raise ValueError(f"{len(repeated)} question_ids are used more than once, such as {repeated[0]}")


def check_totals(counts: dict[str, tuple[int, ...]]) -> None:
    """Stop unless every part has the counts in results/external_data.md."""
    wrong = [f"{p}: {counts.get(p)} instead of {want}" for p, want in EXPECTED.items() if counts.get(p) != want]
    if wrong:
        raise ValueError(f"counts ({', '.join(KINDS)}) differ from results/external_data.md: " + "; ".join(wrong))


def exact_duplicates(records: Iterable[dict]) -> dict[str, tuple[int, int]]:
    """Per part, how many questions repeat an earlier one word for word: on the same database, and on any."""
    out: dict[str, tuple[int, int]] = {}
    by_part: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_part[r["part"]].append(r)
    for part, rows in by_part.items():
        same_db = len(rows) - len({(r["schema_id"], r["question"]) for r in rows})
        out[part] = (same_db, len(rows) - len({r["question"] for r in rows}))
    return out


def print_counts(records: list[dict]) -> None:
    """One line per part: its kinds, templates and exact duplicates. Never a question or a query."""
    counts, repeats = count_kinds(records), exact_duplicates(records)
    print(f"{'part':14}" + "".join(f"{k:>14}" for k in (*KINDS, "total", "templates")))
    for part, row in counts.items():
        templates = len({r["template"] for r in records if r["part"] == part})
        print(f"{part:14}" + "".join(f"{n:>14,}" for n in (*row, sum(row), templates)))
    totals = [sum(row[i] for row in counts.values()) for i in range(len(KINDS))]
    print(f"{'all':14}" + "".join(f"{n:>14,}" for n in (*totals, sum(totals))))
    print("exact duplicate questions, kept (on the same database, on any database of the part):")
    print("  " + ", ".join(f"{p} {same} and {anywhere}" for p, (same, anywhere) in repeats.items()))


# ---------------------------------------------------------------- databases


def database_path(record: dict) -> Path:
    """Where the benchmark's own file for a record's database lives."""
    part, db_id = record["part"], record["schema_id"].removeprefix(f"{record['part']}__")
    find = check_external.abiss_db if record["source"] == "abiss" else check_external.trustsql_db
    return find(part, db_id)


def copy_database(source: Path, target: Path) -> bool:
    """Copy one database unless the same file is already there; return whether it was copied."""
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing; run data/download_external.py first")
    journal = source.with_name(source.name + "-wal")
    if journal.exists() and journal.stat().st_size:
        raise ValueError(f"{journal} holds changes that are not in the database file yet; a plain copy would lose them")
    if target.exists():
        here, there = target.stat(), source.stat()
        if (here.st_size, here.st_mtime_ns) == (there.st_size, there.st_mtime_ns):
            return False
    target.parent.mkdir(parents=True, exist_ok=True)
    part_file = target.with_name(target.name + ".part")
    shutil.copy2(source, part_file)
    os.replace(part_file, target)  # so another script never opens half a database
    return True


def copy_databases(records: Iterable[dict]) -> tuple[int, int]:
    """Copy each database the records use to copy 0; return how many there are and how many were copied now."""
    sources = {r["schema_id"]: database_path(r) for r in records}
    copied = sum(copy_database(path, common.copy_path(schema_id, 0)) for schema_id, path in sorted(sources.items()))
    return len(sources), copied


def main() -> int:
    if not common.TRUSTSQL.exists() or not common.ABISS.exists():
        print("data/external/ is missing; run data/download_external.py first", file=sys.stderr)
        return 1
    files = {
        common.EARLY: [r for part in common.EARLY_PARTS for r in convert_trustsql(part)],
        common.ABISS_FILE: [r for part in common.ABISS_PARTS for r in convert_abiss(part)],
        common.SEALED: convert_trustsql(common.SEALED_PART),
    }
    records = [r for rows in files.values() for r in rows]
    check_unique_ids(records)
    check_totals(count_kinds(records))
    databases, copied = copy_databases(records)
    for path, rows in files.items():
        common.write_jsonl(path, rows)
        print(f"wrote {len(rows):,} questions to {path}")
    print(f"{databases} databases, {copied} copied now")
    print_counts(records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
