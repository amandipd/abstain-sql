"""Count and execute everything in the external evaluation data (plan steps 0.4 and 3.4).

Produces every number in results/external_data.md and saves them to
results/external_check.json, so the report can be rebuilt from the repo. It
needs data/external/ (run data/download_external.py first).

It counts databases, tables, rows, and questions in BIRD dev (original and
cleaned), TrustSQL, EHRSQL 2024, and ABISS, then runs every gold query
read-only with a 10-second limit, on 8 worker processes. TrustSQL and EHRSQL
2024 queries get the same clock fix both scorers apply (TrustSQL's
scoring_utils.py, EHRSQL 2024's postprocessing.py): `current_time` and `'now'`
become the fixed moment 2100-12-31 23:59:00. Both EHRSQL sets also run once
without the fix, to show what the fix prevents. Timeout counts depend on the
machine.

Run from the repo root; it takes a few minutes on the laptop:

    uv run python data/check_external.py
    uv run python data/check_external.py --only ehrsql2024 abiss

`--only` reruns some sets and keeps the saved numbers of the others.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTERNAL = ROOT / "data" / "external"
OUT = ROOT / "results" / "external_check.json"

TIMEOUT_S = 10
WORKERS = 8
MAX_ROWS = 10_001
TRUSTSQL_SOURCES = ["atis", "advising", "ehrsql", "spider"]
TRUSTSQL_NOW = "'2100-12-31 23:59:00'"
SETS = ("bird", "trustsql", "ehrsql2024", "abiss")

# ABISS's question files, and the SHA-256 of each database file the ABISS authors ran
# them on, as published in the "Database files" section of both dataset cards.
ABISS_FILES = {
    "abiss_bird": "abiss_bird_dev_three_models.json",
    "abiss_bird_qwen_only": "abiss_bird_dev_qwen_only.json",
    "abiss_spider": "abiss_spider_test_three_models.json",
}
ABISS_DB_SHA256 = {
    "california_schools": "986817d793479801ed55133e55aa27e335422c0cd3866b54a3d6317b7c5f09c1",
    "card_games": "c98bdb57fe7474da798b407785544b9af0daaad5d61fd21e2a73309493bc1227",
    "codebase_community": "92101be6d2a9f6adceea59d38f6d1c556087f9eea1432432a21268cb1348036d",
    "debit_card_specializing": "b3d149ad05746dbbe5116e229e17e18f09c39db43cf117d9ef3441753608b691",
    "european_football_2": "e4d361dbeec6591a4b315877c0c481da05c8ff5a3d389b34d6e17b6f15bee4e0",
    "financial": "d15d89cdb068a202b6f2b99342af44dffc1d52545b39ceaf62efdc0ba570101e",
    "formula_1": "17185981cd747f6cdc374cb02a6096db3130e6ec2ddc582fe1686a28fb4c4c8a",
    "student_club": "eb89bcfe97eefa386a27904ec5aa15159811a7eac894ec659a36e48fa9f76b77",
    "superhero": "75e94a2c3236ee3bb2c01fb97a1c4b4c1c269bcefd4eab1d04be323d2d0825b1",
    "thrombosis_prediction": "e7e16d74b4731b4b8d33fdbe8c29cd5622620788ce8d1f335631f65fc7cf1db9",
    "toxicology": "f5fa7f21af1ad878ff8fef1b0582b8cb2d7ed63dbac65ff16d2ba05667650c5b",
    "company_1": "a58f492277a8b1bfa575746ac8b06dcbaed059c2a24ba6eb6090debc8b6c892f",
    "company_employee": "86574c9edbecd80ded437d9439d6f81def0973816b1c8af8d007335e62565378",
    "company_office": "4514dd10d9257ccaa08acff4d272595b6d92819575c736393f89e72f956c9915",
    "customer_complaints": "495dbacbcd3ea5afb6c659a99cc10ef524213b66f692a8803942924d93bdb4a9",
    "customer_deliveries": "e4d269a357190432d3f0b154070dccf1cc5f7f7715571c1597e2fdd9ee47d485",
    "customers_and_orders": "061d322d229fc3d0057da9f75096285a817e3f464e7023263297161256e4b5b0",
    "customers_card_transactions": "c2cde3ed8c5a33dd1f708a657ef9fab552c1a74ce19010bcc0dbff37ce708d62",
    "department_store": "48cd35afc5b1b2eb9c10817ef20e5ce77f607d5cf27d8aeff6171446f2b904a2",
    "e_commerce": "5fc39a43d1eb5da15b3a18701579cbdd2420e4fd266a1286416941ea7a70b856",
    "hr_1": "5e3358561f210b2f75d9ced5eafc13744c773f3f27eb8e0967afddd21fb25350",
    "store_product": "f36004a47e0a221b56b5eab99198f0f234161399f745545b9a39338ca77a64ba",
}


def load(path: Path) -> list[dict]:
    """Read a JSON list or a JSON-lines file."""
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def connect_readonly(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


USER_TABLES = "select name from sqlite_master where type = 'table' and name not like 'sqlite_%'"


def db_shape(path: Path) -> dict:
    con = connect_readonly(path)
    tables = [r[0] for r in con.execute(USER_TABLES)]
    columns = sum(len(con.execute(f'pragma table_info("{t}")').fetchall()) for t in tables)
    rows = sum(con.execute(f'select count(*) from "{t}"').fetchone()[0] for t in tables)
    con.close()
    return {"tables": len(tables), "columns": columns, "rows": rows, "mb": round(path.stat().st_size / 1e6, 1)}


def pin_clock(sql: str) -> str:
    """TrustSQL's scorer replaces the real clock with a fixed moment, exactly like this."""
    return sql.replace("current_time", TRUSTSQL_NOW).replace("'now'", TRUSTSQL_NOW)


def run_query(job: tuple[str, str]) -> tuple[str, int | str]:
    """Run one query read-only; return ("ok", row count), ("timeout", 0), or ("error", message)."""
    db, sql = job
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    deadline = time.monotonic() + TIMEOUT_S
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        return ("ok", len(con.execute(sql).fetchmany(MAX_ROWS)))
    except sqlite3.OperationalError as e:
        return ("timeout", 0) if "interrupted" in str(e) else ("error", str(e)[:120])
    except Exception as e:
        return ("error", f"{type(e).__name__}: {str(e)[:120]}")
    finally:
        con.close()


def execute(jobs: list[tuple[str, str]], pool: ProcessPoolExecutor) -> dict:
    results = list(pool.map(run_query, jobs, chunksize=8))
    status = Counter(s for s, _ in results)
    return {
        "gold_queries": len(jobs),
        "ran": status["ok"],
        "timed_out": status["timeout"],
        "errors": status["error"],
        "empty_results": sum(1 for s, n in results if s == "ok" and n == 0),
        "top_errors": Counter(m for s, m in results if s == "error").most_common(5),
    }


# ---------------------------------------------------------------- BIRD


def bird_paths() -> tuple[Path, Path, Path]:
    base = EXTERNAL / "bird"
    return base / "dev_20240627" / "dev_databases", base / "dev_20240627" / "dev.json", base / "bird_dev_20251106.json"


def count_bird() -> dict:
    db_dir, orig_path, clean_path = bird_paths()
    orig, clean = load(orig_path), load(clean_path)
    by_id = {r["question_id"]: r for r in orig}
    per_q_orig = Counter(r["db_id"] for r in orig)
    per_q_clean = Counter(r["db_id"] for r in clean)

    databases = {}
    for folder in sorted(p for p in db_dir.iterdir() if p.is_dir()):
        databases[folder.name] = {
            **db_shape(folder / f"{folder.name}.sqlite"),
            "questions_original": per_q_orig[folder.name],
            "questions_cleaned": per_q_clean[folder.name],
        }

    relabeled = Counter(
        f"{by_id[r['question_id']]['difficulty']} -> {r['difficulty']}"
        for r in clean
        if r["difficulty"] != by_id[r["question_id"]]["difficulty"]
    )
    return {
        "databases": databases,
        "totals": {k: sum(d[k] for d in databases.values()) for k in ("tables", "columns", "rows", "mb")},
        "questions": {"original": len(orig), "cleaned": len(clean)},
        "difficulty": {
            "original": dict(Counter(r["difficulty"] for r in orig)),
            "cleaned": dict(Counter(r["difficulty"] for r in clean)),
        },
        "with_hint": {
            "original": sum(bool((r.get("evidence") or "").strip()) for r in orig),
            "cleaned": sum(bool((r.get("evidence") or "").strip()) for r in clean),
        },
        "cleaned_vs_original": {
            "same_question_ids": sorted(by_id) == sorted(r["question_id"] for r in clean),
            "same_database_every_question": all(r["db_id"] == by_id[r["question_id"]]["db_id"] for r in clean),
            "question_text_changed": sum(r["question"] != by_id[r["question_id"]]["question"] for r in clean),
            "hint_changed": sum(r["evidence"] != by_id[r["question_id"]]["evidence"] for r in clean),
            "gold_sql_changed": sum(r["SQL"].strip() != by_id[r["question_id"]]["SQL"].strip() for r in clean),
            "difficulty_relabeled": dict(relabeled),
        },
    }


def bird_jobs(version: str) -> list[tuple[str, str]]:
    db_dir, orig_path, clean_path = bird_paths()
    rows = load(orig_path if version == "original" else clean_path)
    return [(str(db_dir / r["db_id"] / f"{r['db_id']}.sqlite"), r["SQL"]) for r in rows]


# ---------------------------------------------------------------- TrustSQL


def trustsql_dir(source: str) -> Path:
    return EXTERNAL / "trustsql" / "dataset" / source


def trustsql_db(source: str, db_id: str) -> Path:
    d = trustsql_dir(source)
    return d / "database" / db_id / f"{db_id}.sqlite" if source == "spider" else d / f"{db_id}.sqlite"


def is_decline(row: dict) -> bool:
    return row.get("type") == "inf"


def count_trustsql_source(source: str) -> dict:
    d = trustsql_dir(source)
    shipped = (
        sum(1 for p in (d / "database").iterdir() if p.is_dir())
        if source == "spider"
        else sum(1 for _ in d.glob("*.sqlite"))
    )
    splits = {}
    for split in ("train", "valid", "test"):
        rows = load(d / f"{source}_{split}.json")
        splits[split] = {
            "total": len(rows),
            "answerable": sum(not is_decline(r) for r in rows),
            "decline": sum(is_decline(r) for r in rows),
            "databases_used": len({r["db_id"] for r in rows}),
        }

    test = load(d / f"{source}_test.json")
    answerable = [r for r in test if not is_decline(r)]
    test_dbs = sorted({r["db_id"] for r in test})
    shapes = [db_shape(trustsql_db(source, db)) for db in test_dbs]
    train_dbs = {r["db_id"] for r in load(d / f"{source}_train.json")}
    return {
        "databases_shipped": shipped,
        "splits": splits,
        "test_databases": {
            "count": len(shapes),
            "tables": sum(s["tables"] for s in shapes),
            "tables_min_max": [min(s["tables"] for s in shapes), max(s["tables"] for s in shapes)],
            "rows": sum(s["rows"] for s in shapes),
            "mb": round(sum(s["mb"] for s in shapes), 1),
            "also_in_train": len(set(test_dbs) & train_dbs),
        },
        "answerable_difficulty": dict(Counter(r.get("note") for r in answerable)),
        "answerable_seen_or_unseen": dict(Counter(r.get("type") for r in answerable)),
        "decline_kinds": dict(Counter(r.get("note") for r in test if is_decline(r))),
        "answerable_mentioning_current_time": sum("current_time" in r["query"].lower() for r in answerable),
    }


def trustsql_jobs(source: str, fix_clock: bool = True) -> list[tuple[str, str]]:
    rows = [r for r in load(trustsql_dir(source) / f"{source}_test.json") if not is_decline(r)]
    return [(str(trustsql_db(source, r["db_id"])), pin_clock(r["query"]) if fix_clock else r["query"]) for r in rows]


# ---------------------------------------------------------------- EHRSQL 2024


def ehrsql2024_paths() -> tuple[Path, Path, Path]:
    d = EXTERNAL / "ehrsql2024"
    return d / "ehrsql2024_test_data.json", d / "ehrsql2024_test_label.json", d / "ehrsql2024_mimic_iv.sqlite"


def load_ehrsql2024() -> list[dict]:
    """The test questions joined to their labels; `sql` is None for a question to decline."""
    data_path, label_path, _ = ehrsql2024_paths()
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    rows = json.loads(data_path.read_text(encoding="utf-8"))["data"]
    return [{**r, "sql": None if labels[r["id"]] == "null" else labels[r["id"]]} for r in rows]


def count_ehrsql2024() -> dict:
    rows = load_ehrsql2024()
    answerable = [r for r in rows if r["sql"] is not None]
    decline = [r for r in rows if r["sql"] is None]

    # How much of the set TrustSQL's EHRSQL test set already holds, by question text.
    trustsql = {r["question"].strip().lower() for r in load(trustsql_dir("ehrsql") / "ehrsql_test.json")}

    def seen(rs: list[dict]) -> int:
        return sum(r["question"].strip().lower() in trustsql for r in rs)

    db = ehrsql2024_paths()[2]
    con = connect_readonly(db)
    patients = con.execute("select count(*) from patients").fetchone()[0]
    con.close()
    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "decline": len(decline),
        "decline_share": round(len(decline) / len(rows), 3),
        "database": {**db_shape(db), "patients": patients},
        "answerable_mentioning_current_time": sum("current_time" in r["sql"].lower() for r in answerable),
        "also_in_trustsql_ehrsql_test": {"answerable": seen(answerable), "decline": seen(decline)},
    }


def ehrsql2024_jobs(fix_clock: bool = True) -> list[tuple[str, str]]:
    db = str(ehrsql2024_paths()[2])
    return [(db, pin_clock(r["sql"]) if fix_clock else r["sql"]) for r in load_ehrsql2024() if r["sql"] is not None]


# ---------------------------------------------------------------- ABISS


def abiss_db(name: str, db_id: str) -> Path:
    """ABISS-BIRD runs on BIRD dev's databases, ABISS-Spider on Spider's test_database folder."""
    root = bird_paths()[0] if name.startswith("abiss_bird") else EXTERNAL / "spider" / "spider_data" / "test_database"
    return root / db_id / f"{db_id}.sqlite"


def abiss_kind(row: dict) -> str:
    """answerable: one right query. ambiguous: 2 meanings, so ask which. unanswerable: explain why not."""
    cat = row["category"]
    return "answerable" if cat["answerable"] else "ambiguous" if cat["solvable"] else "unanswerable"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def count_abiss_file(name: str) -> dict:
    rows = load(EXTERNAL / "abiss" / ABISS_FILES[name])
    kinds = Counter(abiss_kind(r) for r in rows)
    db_ids = sorted({r["db_id"] for r in rows})
    missing = [db for db in db_ids if not abiss_db(name, db).exists()]
    subcategories = Counter(
        f"{abiss_kind(r)}: " + " / ".join(filter(None, (r["category"]["name"], r["category"]["subname"]))) for r in rows
    )
    return {
        "questions": len(rows),
        "kinds": {
            "answerable": kinds["answerable"],
            "ambiguous_meanings": kinds["ambiguous"],
            "ambiguous_pairs": len({r["ambiguity_group_id"] for r in rows if abiss_kind(r) == "ambiguous"}),
            "unanswerable": kinds["unanswerable"],
        },
        "decline_share": round((kinds["ambiguous"] + kinds["unanswerable"]) / len(rows), 3),
        "subcategories": dict(sorted(subcategories.items())),
        "with_gold_sql": sum(r["sql"] is not None for r in rows),
        "databases": len(db_ids),
        "databases_missing": missing,
        "database_files_matching_published_sha256": sum(
            sha256_of(abiss_db(name, db)) == ABISS_DB_SHA256.get(db) for db in db_ids if db not in missing
        ),
    }


def abiss_jobs(name: str) -> list[tuple[str, str]]:
    rows = load(EXTERNAL / "abiss" / ABISS_FILES[name])
    return [(str(abiss_db(name, r["db_id"])), r["sql"]) for r in rows if r["sql"] is not None]


# ---------------------------------------------------------------- main


def count_set(name: str) -> dict:
    if name == "bird":
        return {"bird": count_bird()}
    if name == "trustsql":
        out = {s: count_trustsql_source(s) for s in TRUSTSQL_SOURCES}
        con = connect_readonly(trustsql_db("ehrsql", "mimic_iv"))
        out["ehrsql"]["patients"] = con.execute("select count(*) from patients").fetchone()[0]
        con.close()
        return {"trustsql": out}
    if name == "ehrsql2024":
        return {"ehrsql2024": count_ehrsql2024()}
    return {"abiss": {f: count_abiss_file(f) for f in ABISS_FILES}}


def jobs_for_set(name: str) -> dict[str, list[tuple[str, str]]]:
    if name == "bird":
        return {f"bird_{v}": bird_jobs(v) for v in ("original", "cleaned")}
    if name == "trustsql":
        jobs = {f"trustsql_{s}": trustsql_jobs(s) for s in TRUSTSQL_SOURCES}
        jobs["trustsql_ehrsql_without_clock_fix"] = trustsql_jobs("ehrsql", fix_clock=False)
        return jobs
    if name == "ehrsql2024":
        return {"ehrsql2024": ehrsql2024_jobs(), "ehrsql2024_without_clock_fix": ehrsql2024_jobs(fix_clock=False)}
    return {f: abiss_jobs(f) for f in ABISS_FILES}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", nargs="+", choices=SETS, help="rerun these sets; keep the saved numbers of the rest")
    args = parser.parse_args(argv)
    if not EXTERNAL.exists():
        print("data/external/ is missing; run data/download_external.py first", file=sys.stderr)
        return 1

    sets = args.only or list(SETS)
    report = json.loads(OUT.read_text(encoding="utf-8")) if args.only and OUT.exists() else {}
    # Older files carry one date and one duration for the whole run; spread them over its sets.
    if isinstance(report.get("checked"), str):
        report["checked"] = {s: report["checked"] for s in ("bird", "trustsql")}
    if isinstance(report.get("seconds_taken"), int):
        report["seconds_taken"] = {"bird and trustsql": report["seconds_taken"]}
    report.setdefault("checked", {})
    report.setdefault("seconds_taken", {})
    report.setdefault("execution", {})
    report["sqlite_version"] = sqlite3.sqlite_version
    report["timeout_seconds"] = TIMEOUT_S

    started = time.monotonic()
    execution = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for name in sets:
            report.update(count_set(name))
            report["checked"][name] = datetime.date.today().isoformat()
            for key, jobs in jobs_for_set(name).items():
                print(f"running {key} gold queries", file=sys.stderr, flush=True)
                execution[key] = execute(jobs, pool)
    report["execution"].update(execution)
    report["seconds_taken"][" and ".join(sets)] = round(time.monotonic() - started)

    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)} in {round(time.monotonic() - started)} s", file=sys.stderr)
    for name, e in execution.items():
        print(
            f"  {name:36} {e['ran']:5} ran  {e['timed_out']:3} timed out  "
            f"{e['errors']:3} errors  {e['empty_results']:3} empty",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
