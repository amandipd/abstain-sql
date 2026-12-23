"""Extra copies of each outside database with random rows deleted, so a lucky wrong query fails (plan.md, Part E).

TrustSQL and ABISS ship 1 copy of each database, and a wrong query can return the right rows on it by accident. I
write 12 more copies of each, and a reply has to match the official query on all of them.

**How a copy loses rows.** Each copy thins 30% of the tables and leaves the rest whole, because a question about 1
patient or 1 route comes back empty when every table is thinned at once. The tables take turns, so each is thinned in
3 or 4 of the 12 copies. The share of rows kept runs from 80% down to 5%. A lookup table, meaning one that other
tables point at and that has under 2% of the rows of the largest, loses only a quarter as much. A deleted row takes
every row that points at it, so no copy holds a flight with no airport. That matters for fairness: a right query may
skip a join it does not need, and it still has to match.

**Links.** TrustSQL's flights and courses databases declare no foreign keys, so `find_links` also reads links from
column names and checks them against the values.

**Which copies a question is graded on.** Copy 0 always. Another copy counts when the official query runs inside the
limits there, returns something other than nothing, a single 0 or a single NULL, and has no tie at its LIMIT: a tie
gives a question 2 right answers. Counting the empty copies too would catch more (flights 6.5%, courses 10.5%, hospital
8.0% left), but a right query can say "none" another way, with a 0 where the official query returns no row.

**What this cannot catch.** Deleting rows never separates 2 queries that agree on every subset of the data. If only
Delta flies from Boston to Philadelphia, dropping "on Delta" changes nothing on any copy. Mistakes still judged correct,
on copy 0 alone -> on all copies (22 December 2026, --seed 11): flights 12.7% -> 9.8%, courses 20.9% -> 14.5%, hospital
17.5% -> 13.6%, ABISS BIRD 7.1% -> 5.3%, ABISS Spider 10.4% -> 9.4%. I compared 10 ways to thin the tables on
samples of 60 to 275 questions, though not every way on every part. At 12 copies they landed within about 3 points of
each other: the limit is deletion itself, not the design.

    python -m data.outside.copies                    # write the copies, then set eval_copies in the 3 files
    python -m data.outside.copies --keep             # after rerunning convert.py: keep the copies, set eval_copies
    python -m data.outside.copies --measure atis     # plant mistakes and count how many still pass

**The measurement.** `mistakes` makes wrong queries from official ones by 1 small edit. Some edits change nothing, such
as removing a condition another one implies. To set those aside I also run each survivor on "shaken" copies, where a
share of the cells is swapped for other real values of the same column (`shake`). A mistake that never differs on any
shaken or reduced copy is counted as equivalent. That is a judgement, not a proof: a few real mistakes hide there, and
a few edits counted as real only matter for data this world never holds.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sqlite3
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from math import ceil
from pathlib import Path

from checker.execute import OK, Result, run_query
from checker.testsuite import FAILED, judge
from data.outside import common

COPIES = 12
SHARES = (0.7, 0.5, 0.3, 0.6, 0.4, 0.2, 0.1, 0.8, 0.35, 0.15, 0.05, 0.25)  # rows a thinned table keeps, by copy
THINNED = 0.3  # share of the tables each copy thins
LOOKUP = 0.02  # a table others point at is a lookup below this share of the largest table's rows
LOOKUP_LOSS = 0.25  # a lookup loses this fraction of what another table would
SEED = 0
WORKERS = 8
GENERIC = {"id", "rowid", "name", "code", "type", "year", "date", "number", "key", "value", "description"}
CONTAINED = 0.9  # share of a child column's values a parent must hold before I treat 2 columns as linked


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@dataclass(frozen=True)
class Link:
    """child(columns) points at parent(parent_columns)."""

    child: str
    columns: tuple[str, ...]
    parent: str
    parent_columns: tuple[str, ...]
    any_parent: bool = False  # the column points at a different table row by row, so losing 1 parent is not enough


def _flat(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _named_after(column: str, table: str, key: str) -> bool:
    """Does a column's name say it points at `table`.`key`: FROM_AIRPORT, PRE_COURSE_ID, SEMESTER, FLIGHT_DAYS?"""
    c, t, k = _flat(column), _flat(table), _flat(key)
    if k not in GENERIC and c.endswith(k):
        return True
    if t in GENERIC:
        return False
    singular = t[:-1] if t.endswith("s") else t
    return any(c.endswith(end) for end in (t, singular, t + k, singular + k))


def _columns(con: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in con.execute(f"PRAGMA src.table_xinfo({quote(table)})") if r[6] == 0]


def _declared(con: sqlite3.Connection, tables: dict[str, list[str]]) -> list[Link]:
    by_lower = {t.lower(): t for t in tables}
    links = []
    for child, columns in tables.items():
        mine = {c.lower(): c for c in columns}
        groups: dict[int, list] = {}
        for row in con.execute(f"PRAGMA src.foreign_key_list({quote(child)})"):
            groups.setdefault(row[0], []).append(row)
        for rows in groups.values():
            parent = by_lower.get(rows[0][2].lower())
            if parent is None:
                continue
            theirs = {c.lower(): c for c in tables[parent]}
            info = con.execute(f"PRAGMA src.table_info({quote(parent)})")
            keys = [r[1] for r in sorted(info, key=lambda r: r[5]) if r[5]]
            to = [r[4] for r in sorted(rows, key=lambda r: r[1])]
            to = keys if None in to else to
            cols = [r[3] for r in sorted(rows, key=lambda r: r[1])]
            if len(to) == len(cols) and all(c.lower() in mine for c in cols) and all(c.lower() in theirs for c in to):
                links.append(
                    Link(child, tuple(mine[c.lower()] for c in cols), parent, tuple(theirs[c.lower()] for c in to))
                )
    return links


def _held(con: sqlite3.Connection, link: Link) -> float:
    """The share of the child's distinct values that the parent holds; 0 when the child column is empty."""
    cols, theirs = ", ".join(map(quote, link.columns)), ", ".join(map(quote, link.parent_columns))
    filled = " AND ".join(f"{quote(c)} IS NOT NULL" for c in link.columns)
    child, parent = quote(link.child), quote(link.parent)
    values = f"SELECT DISTINCT {cols} FROM src.{child} WHERE {filled}"
    total = con.execute(f"SELECT COUNT(*) FROM ({values})").fetchone()[0]
    inside = f"SELECT COUNT(*) FROM ({values}) WHERE ({cols}) IN (SELECT {theirs} FROM src.{parent})"
    return con.execute(inside).fetchone()[0] / total if total else 0.0


def find_links(con: sqlite3.Connection, tables: dict[str, list[str]], sizes: dict[str, int]) -> list[Link]:
    """Declared foreign keys, plus the ones the layout forgot, read from names and values.

    TrustSQL's flights and courses databases declare none. A column counts as linked when its name points at another
    table or its key and that table holds at least 90% of its values. The parent's column must be unique, or the
    parent the smaller table: DAYS holds several rows for each days code.
    """
    links = [k for k in _declared(con, tables) if sizes[k.child]]
    taken = {(k.child, k.columns) for k in links}
    unique: dict[tuple[str, str], bool] = {}

    def is_unique(table: str, column: str) -> bool:
        if (table, column) not in unique:
            sql = f"SELECT COUNT(DISTINCT {quote(column)}) = COUNT(*) FROM src.{quote(table)}"
            unique[table, column] = bool(con.execute(sql).fetchone()[0])
        return unique[table, column]

    for child, columns in tables.items():
        for column in columns:
            if (child, (column,)) in taken or not sizes[child]:
                continue
            named = [
                Link(child, (column,), parent, (key,))
                for parent in tables
                if parent != child and sizes[parent]
                for key in tables[parent]
                if _named_after(column, parent, key)
            ]
            keys = [k for k in named if is_unique(k.parent, k.parent_columns[0]) and _held(con, k) >= CONTAINED]
            groups = sorted((k for k in named if sizes[k.parent] < sizes[child]), key=lambda k: sizes[k.parent])
            links += keys or [k for k in groups if _held(con, k) >= CONTAINED][:1]
    parents = Counter((k.child, k.columns) for k in links)
    mixed = {
        c
        for c, n in parents.items()
        if n > 1 and len(c[1]) == 1 and any(_held(con, k) < CONTAINED for k in links if c == (k.child, k.columns))
    }
    return [Link(k.child, k.columns, k.parent, k.parent_columns, (k.child, k.columns) in mixed) for k in links]


def recipes(sizes: dict[str, int], links: list[Link], n: int, rng: random.Random) -> list[dict[str, float]]:
    """For each of n copies, the share of rows each thinned table keeps; tables left out stay whole."""
    filled = [t for t, rows in sizes.items() if rows > 1]
    parents = {k.parent for k in links}
    largest = max(sizes.values(), default=0)
    deck: list[str] = []
    out = []
    for k in range(n):
        share = SHARES[k % len(SHARES)]
        chosen: dict[str, float] = {}
        while len(chosen) < ceil(THINNED * len(filled)):
            if not deck:
                deck = rng.sample(filled, len(filled))
            table = deck.pop()
            lookup = table in parents and sizes[table] < LOOKUP * largest
            chosen[table] = 1 - (1 - share) * (LOOKUP_LOSS if lookup else 1)
        out.append(chosen)
    return out


def _thin(
    con: sqlite3.Connection, sizes: dict[str, int], links: list[Link], shares: dict[str, float], rng: random.Random
) -> dict[str, str]:
    """Fill a temp table per table with the rows it loses: a random draw, then every child of a lost parent."""
    names = {t: f"temp.gone_{i}" for i, t in enumerate(sizes)}
    con.create_function("drawn", 1, lambda share: rng.random() >= share)
    for t, gone in names.items():
        con.execute(f"CREATE TABLE {gone} (id INTEGER PRIMARY KEY)")
        if t not in shares:
            continue
        rows = f"SELECT rowid FROM src.{quote(t)}"
        con.execute(f"INSERT INTO {gone} {rows} WHERE drawn(?) ORDER BY rowid", (shares[t],))
        lost = con.execute(f"SELECT COUNT(*) FROM {gone}").fetchone()[0]
        pick = f"{rows} ORDER BY rowid LIMIT 1 OFFSET {rng.randrange(sizes[t])}"
        if lost == 0:  # a tiny table can draw nothing or everything; lose 1 row or keep 1
            con.execute(f"INSERT INTO {gone} {pick}")
        elif lost == sizes[t]:
            con.execute(f"DELETE FROM {gone} WHERE id = ({pick})")
    queue = list(shares)
    while queue:
        parent = queue.pop(0)
        for link in links:
            if link.parent != parent:
                continue
            mine, theirs = ", ".join(map(quote, link.columns)), ", ".join(map(quote, link.parent_columns))
            rows = f"SELECT {theirs} FROM src.{quote(parent)} WHERE rowid"
            con.execute("DROP TABLE IF EXISTS temp.lost")
            con.execute(
                f"CREATE TABLE temp.lost AS {rows} IN (SELECT id FROM {names[parent]}) "
                f"EXCEPT {rows} NOT IN (SELECT id FROM {names[parent]})"
            )
            still = ""
            if link.any_parent:  # keep the child while another of the tables it may point at still holds its value
                for other in links:
                    if (other.child, other.columns) == (link.child, link.columns) and other.parent != parent:
                        key = quote(other.parent_columns[0])
                        still += (
                            f" AND {mine} NOT IN (SELECT {key} FROM src.{quote(other.parent)} WHERE {key} IS NOT NULL "
                            f"AND rowid NOT IN (SELECT id FROM {names[other.parent]}))"
                        )
            hit = con.execute(
                f"INSERT OR IGNORE INTO {names[link.child]} "
                f"SELECT rowid FROM src.{quote(link.child)} WHERE ({mine}) IN (SELECT * FROM temp.lost){still}"
            ).rowcount
            if hit > 0 and link.child not in queue:
                queue.append(link.child)
    return names


def _open(db: Path, out: Path) -> sqlite3.Connection:
    """A connection whose main database is the new file `out`, with the source attached read-only as src."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    source = sqlite3.connect(db.absolute().as_uri() + "?mode=ro", uri=True)
    encoding = source.execute("PRAGMA encoding").fetchone()[0]
    source.close()
    con = sqlite3.connect(out.absolute().as_uri(), uri=True, isolation_level=None)
    con.execute(f"PRAGMA encoding = '{encoding}'")
    con.execute("PRAGMA journal_mode = OFF")
    con.execute("PRAGMA synchronous = OFF")
    con.execute("PRAGMA temp_store = MEMORY")
    con.execute("ATTACH ? AS src", (db.absolute().as_uri() + "?mode=ro",))
    return con


def _shape(con: sqlite3.Connection) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Each ordinary table's stored columns and row count."""
    sql = "SELECT name FROM src.sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite!_%' ESCAPE '!'"
    names = [t for (t,) in con.execute(sql)]
    sizes = {t: con.execute(f"SELECT COUNT(*) FROM src.{quote(t)}").fetchone()[0] for t in names}
    return {t: _columns(con, t) for t in names}, sizes


def _write(con: sqlite3.Connection, tables: dict[str, list[str]], select: Callable[[str], str], how: str = "") -> None:
    """Create the source's tables in main, fill each with `select`, then add the source's indexes and views."""
    made = con.execute("SELECT type, name, sql FROM src.sqlite_master WHERE sql IS NOT NULL").fetchall()
    con.execute("BEGIN")
    for kind, name, sql in made:
        if kind == "table" and name in tables:
            con.execute(sql)
            cols = ", ".join(map(quote, tables[name]))
            con.execute(f"INSERT {how} INTO main.{quote(name)} ({cols}) {select(name)}")
    for wanted in ("index", "view", "trigger"):
        for kind, _, sql in made:
            if kind == wanted:
                con.execute(sql)
    con.execute("COMMIT")


def _write_copy(db: Path, out: Path, links: list[Link], shares: dict[str, float], seed: str) -> None:
    """One reduced copy, written beside its final name and then moved, so nobody reads half a file."""
    part = out.with_name(out.name + ".part")
    with closing(_open(db, part)) as con:
        tables, sizes = _shape(con)
        gone = _thin(con, sizes, links, shares, random.Random(seed))

        def select(table: str) -> str:
            cols = ", ".join(map(quote, tables[table]))
            kept = f"rowid NOT IN (SELECT id FROM {gone[table]})"
            return f"SELECT {cols} FROM src.{quote(table)} WHERE {kept} ORDER BY rowid"

        _write(con, tables, select)
    os.replace(part, out)


def _jobs(db: Path, out: list[Path], seed: int) -> list[tuple]:
    """The arguments of `_write_copy` for each copy of one database."""
    with closing(sqlite3.connect("file::memory:", uri=True)) as con:
        con.execute("ATTACH ? AS src", (db.absolute().as_uri() + "?mode=ro",))
        tables, sizes = _shape(con)
        links = find_links(con, tables, sizes)
    shares = recipes(sizes, links, len(out), random.Random(f"{seed}:recipes"))
    return [
        (db, path, links, kept, f"{seed}:copy{k}") for k, (path, kept) in enumerate(zip(out, shares, strict=True), 1)
    ]


def make_copies(db: Path, out: list[Path], seed: int) -> None:
    """Write one reduced copy of `db` to each path in `out`; the same seed gives the same rows."""
    for job in _jobs(db, out, seed):
        _write_copy(*job)


# ---- which copies a question is graded on ---------------------------------------------------------------------------

_LIMIT_AT_END = re.compile(r"\s+LIMIT\s+\d+(?:\s*(?:,|OFFSET)\s*\d+)?\s*;?\s*$", re.IGNORECASE)


def informative(result: Result) -> bool:
    """The query ran inside the limits and returned something other than nothing, a single 0 or a single NULL."""
    if result.status != OK or result.truncated or not result.rows:
        return False
    return len(result.rows) > 1 or len(result.rows[0]) > 1 or result.rows[0][0] not in (0, None)


def tied(path: Path, sql: str, timeout_s: float) -> bool:
    """Does a tie decide which rows make the query's final LIMIT? 2 opposite tie-breaks then disagree."""
    limit = _LIMIT_AT_END.search(sql)
    if not limit or not re.search(r"\bORDER\s+BY\b", sql, re.IGNORECASE):
        return False
    up, down = (
        run_query(path, f"{sql[: limit.start()]}, 1 {way}{limit.group()}", timeout_s) for way in ("ASC", "DESC")
    )
    return up.status == OK and down.status == OK and up.rows != down.rows


def usable_copies(sql: str, paths: dict[int, Path], timeout_s: float = common.TIMEOUT_S) -> list[int]:
    """Copy 0, plus every reduced copy where the official query's answer is informative and free of ties."""
    keep = [0]
    for k, path in paths.items():
        if k and informative(run_query(path, sql, timeout_s)) and not tied(path, sql, timeout_s):
            keep.append(k)
    return keep


def _usable(record: dict) -> list[int]:
    if not record["gold_sql"]:
        return []
    paths = {k: common.copy_path(record["schema_id"], k) for k in range(1, COPIES + 1)}
    return usable_copies(record["gold_sql"], paths)


def fill(path: Path, pool: ProcessPoolExecutor) -> None:
    """Set eval_copies on every record of one file, and print how many copies its questions end with."""
    records = common.read_jsonl(path)
    for record, copies in zip(records, pool.map(_usable, records, chunksize=4), strict=True):
        record["eval_copies"] = copies
    part = path.with_name(path.name + ".part")
    common.write_jsonl(part, records)
    os.replace(part, path)
    for name in dict.fromkeys(r["part"] for r in records):
        counts = [len(r["eval_copies"]) for r in records if r["part"] == name and r["eval_copies"]]
        spread = " ".join(f"{n}:{c}" for n, c in sorted(Counter(counts).items()))
        print(
            f"{name}: {len(counts)} questions, {sum(counts) / max(len(counts), 1):.1f} copies each on average, "
            f"{counts.count(1)} with copy 0 only. Questions by number of copies: {spread}",
            flush=True,
        )


# ---- shaken copies, for the measurement only ------------------------------------------------------------------------


def shake(db: Path, out: Path, rate: float, seed: int) -> None:
    """The same rows with a share of the cells swapped for another real value of their column; keys stay.

    Only the measurement uses this. Deleting rows can never separate 2 queries that agree on every subset of the
    data, such as "flights from Boston to Philadelphia on Delta" when only Delta flies there. Here another airline
    turns up on that route, so a query that still agrees is probably the same query.
    """
    rng = random.Random(f"shake:{seed}")
    part = out.with_name(out.name + ".part")
    con = _open(db, part)
    tables, sizes = _shape(con)
    links = find_links(con, tables, sizes)
    keys = {(k.parent, c) for k in links for c in k.parent_columns if len(k.parent_columns) == 1}
    for t in tables:
        info = con.execute(f"PRAGMA src.table_info({quote(t)})").fetchall()
        keys |= {(t, r[1]) for r in info if r[5]}
        for index in con.execute(f"PRAGMA src.index_list({quote(t)})").fetchall():
            if index[2]:
                keys |= {(t, r[2]) for r in con.execute(f"PRAGMA src.index_info({quote(index[1])})")}
        con.execute(f"CREATE TABLE temp.{quote('rows_' + t)} (n INTEGER PRIMARY KEY, id INTEGER)")
        con.execute(f"INSERT INTO temp.{quote('rows_' + t)} (id) SELECT rowid FROM src.{quote(t)} ORDER BY rowid")
    # A column that repeats is no key, even when another table points at it.
    keys = {(t, c) for t, c in keys if _repeats(con, t, c) < 0.5}
    con.create_function("swapped", 0, lambda: rng.random() < rate)
    con.create_function("pick", 1, lambda n: rng.randrange(n) + 1)

    def select(table: str) -> str:
        cells = []
        for c in tables[table]:
            q = quote(c)
            other = (
                f"(SELECT {q} FROM src.{quote(table)} WHERE rowid = "
                f"(SELECT id FROM temp.{quote('rows_' + table)} WHERE n = pick({sizes[table]}) + 0 * t.rowid))"
            )
            cells.append(q if (table, c) in keys else f"CASE WHEN swapped() THEN {other} ELSE {q} END")
        return f"SELECT {', '.join(cells)} FROM src.{quote(table)} AS t ORDER BY rowid"

    _write(con, tables, select, "OR IGNORE")
    con.close()
    os.replace(part, out)


def _repeats(con: sqlite3.Connection, table: str, column: str) -> float:
    """The share of rows whose value in this column is a repeat."""
    sql = f"SELECT 1.0 - COUNT(DISTINCT {quote(column)}) * 1.0 / MAX(COUNT(*), 1) FROM src.{quote(table)}"
    return con.execute(sql).fetchone()[0]


# ---- planted mistakes -----------------------------------------------------------------------------------------------

_TOKEN = re.compile(
    r"\s+|--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]"
    r"|\d+(?:\.\d+)?|\w+|<=|>=|<>|!=|==|\|\||.",
    re.DOTALL,
)
_ENDS = {
    *("GROUP", "ORDER", "LIMIT", "UNION", "INTERSECT", "EXCEPT", "HAVING", "WHERE", "THEN", "WINDOW", "END", "ELSE"),
    *("JOIN", "INNER", "LEFT", "RIGHT", "FULL", "CROSS", "NATURAL", "SELECT", "FROM", ";", ",", "ON", "WHEN"),
}
_FLIPS = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "=": "!=", "==": "!=", "!=": "=", "<>": "="}
_SWAPS = {"MIN": "MAX", "MAX": "MIN", "SUM": "AVG", "AVG": "SUM"}
KINDS = ("condition removed", "comparison flipped", "sort reversed", "constant changed", "distinct or aggregate")


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int
    group: int  # the bracket pair it sits in; 0 is the outer level

    @property
    def word(self) -> str:
        return self.text.upper()


def _tokens(sql: str) -> tuple[list[Token], dict[int, int]]:
    """The query's tokens, and the position of each bracket pair's opening token."""
    out: list[Token] = []
    opened = {0: -1}
    stack = [0]
    for m in _TOKEN.finditer(sql):
        text = m.group()
        if text.isspace() or text.startswith(("--", "/*")):
            continue
        if text == ")" and len(stack) > 1:
            stack.pop()
        out.append(Token(text, m.start(), m.end(), stack[-1]))
        if text == "(":
            group = len(opened)
            opened[group] = len(out) - 1
            stack.append(group)
    return out, opened


@dataclass(frozen=True)
class Condition:
    tokens: tuple[Token, ...]  # those at its own level; a bracket's contents are left out
    start: int
    end: int
    either: bool  # its neighbours are joined by OR


def _conditions(tokens: list[Token], opened: dict[int, int]) -> list[Condition]:
    """Every single condition in a WHERE, HAVING, ON or CASE, at any depth."""
    found = []
    for group in opened:
        level = [t for t in tokens if t.group == group]
        words = [t.word for t in level]
        # A bracket with no SELECT that holds AND or OR, or that follows WHERE, AND, OR or NOT, is itself a condition.
        before = tokens[opened[group] - 1].word if group and opened[group] else ""
        inside = bool(group) and "SELECT" not in words and before in ("WHERE", "AND", "OR", "NOT", "ON", "HAVING", "(")
        run: list[Token] = []
        parts: list[tuple[list[Token], str]] = []
        between = False

        def close(joined: str, run: list[Token], parts: list) -> None:
            if run:
                parts.append((run, joined))

        def flush(parts: list) -> None:
            for i, (part, after) in enumerate(parts):
                before_it = parts[i - 1][1] if i else ""
                either = "OR" in (before_it, after) and "AND" not in (before_it, after)
                found.append(Condition(tuple(part), part[0].start, part[-1].end, either))

        for t in level:
            w = t.word
            if w in _ENDS:
                close("", run, parts)
                flush(parts)
                run, parts, between = [], [], False
                inside = w in ("WHERE", "HAVING", "ON", "WHEN")
            elif not inside:
                continue
            elif w == "BETWEEN":
                between = True
                run.append(t)
            elif w == "AND" and between:
                between = False
                run.append(t)
            elif w in ("AND", "OR"):
                close(w, run, parts)
                run = []
            else:
                run.append(t)
        close("", run, parts)
        flush(parts)
    return found


def _is_literal(token: Token, names: set[str]) -> bool:
    text = token.text
    return text[0] == "'" or text[0].isdigit() or (text[0] == '"' and text[1:-1].lower() not in names)


def _aliases(tokens: list[Token], tables: dict[str, list[str]]) -> dict[str, str]:
    """Lower-case alias or table name -> table, over the whole query."""
    by_lower = {t.lower(): t for t in tables}
    out = {}
    for i, t in enumerate(tokens):
        table = by_lower.get(t.text.strip('"`[]').lower())
        if table is None or i == 0 or tokens[i - 1].word not in ("FROM", "JOIN", ","):
            continue
        out[t.text.strip('"`[]').lower()] = table
        j = i + 1
        if j < len(tokens) and tokens[j].word == "AS":
            j += 1
        if j < len(tokens) and re.fullmatch(r"\w+", tokens[j].text) and tokens[j].word not in _ENDS:
            out[tokens[j].text.lower()] = table
    return out


def _other_value(
    con: sqlite3.Connection, sql: str, left: tuple[int, int], literal: str, like: bool, aliases: dict, tables: dict, rng
) -> str | None:
    """Another real value of what the condition compares, written as SQL: a column, or 1 column inside a function."""
    text = sql[left[0] : left[1]]
    used = {}
    for m in re.finditer(r"(?:(\w+)\s*\.\s*)?([`\"\[]?)(\w[\w ()/%-]*?|\w+)[`\"\]]?(?=\W|$)", text):
        owner, column = (m.group(1) or "").lower(), m.group(3).lower()
        if owner in aliases:
            used[owner] = aliases[owner]
        elif not owner:
            home = next((t for t in aliases.values() if column in (c.lower() for c in tables[t])), None)
            if home:
                used[home.lower()] = home
    if len(used) != 1 or re.search(r"\b(SELECT|COUNT|SUM|AVG|MIN|MAX)\b", text, re.IGNORECASE):
        return None
    ((alias, table),) = used.items()
    query = f"SELECT DISTINCT {text} FROM {quote(table)} AS {quote(alias)} WHERE {text} IS NOT NULL LIMIT 5000"
    try:
        values = [v for (v,) in con.execute(query) if isinstance(v, int | float | str) and v != ""]
    except (sqlite3.Error, UnicodeDecodeError):
        return None
    now = literal[1:-1].strip("%") if literal[0] in "'\"" else literal
    values = [v for v in values if str(v).lower() != now.lower() and not (like and now.lower() in str(v).lower())]
    if not values:
        return None
    value = rng.choice(values)
    if like:
        value = literal[1:-1].replace(now, str(value)) if now else str(value)
    return str(value) if isinstance(value, int | float) else "'" + value.replace("'", "''") + "'"


def mistakes(con: sqlite3.Connection, sql: str, tables: dict[str, list[str]], rng: random.Random) -> dict[str, list]:
    """Every wrong query I can make from an official one by 1 small edit, by kind."""
    tokens, opened = _tokens(sql)
    names = {t.lower() for t in tables} | {c.lower() for cols in tables.values() for c in cols}
    names |= {t.text.strip('"`[]').lower() for i, t in enumerate(tokens) if i and tokens[i - 1].word == "AS"}
    aliases = _aliases(tokens, tables)
    out: dict[str, list[str]] = {k: [] for k in KINDS}

    def edit(kind: str, start: int, end: int, new: str) -> None:
        out[kind].append(sql[:start] + new + sql[end:])

    for c in _conditions(tokens, opened):
        words = [t.word for t in c.tokens]
        at = next((i for i, w in enumerate(words) if w in _FLIPS), None)
        tests = at is not None or any(w in ("LIKE", "IN", "BETWEEN", "IS", "EXISTS", "GLOB") for w in words)
        if not tests:
            continue
        # A plain column = column is a link between tables, not a condition on the data.
        link = at is not None and words[at] in ("=", "==") and all(re.fullmatch(r"\w+|\.|=|==", w) for w in words)
        link = link and not any(_is_literal(t, names) for t in c.tokens)
        if link:
            continue
        edit(KINDS[0], c.start, c.end, "1=0" if c.either else "1=1")
        if at is not None:
            edit(KINDS[1], c.tokens[at].start, c.tokens[at].end, _FLIPS[words[at]])
        for i, t in enumerate(c.tokens):
            if i and _is_literal(t, names) and words[i - 1] in (*_FLIPS, "LIKE", "BETWEEN"):
                stop = i - 1 - (words[i - 2] == "NOT" if i > 1 else 0)
                left = (c.start, c.tokens[stop].start)
                new = _other_value(con, sql, left, t.text, words[i - 1] == "LIKE", aliases, tables, rng)
                if new is not None:
                    edit(KINDS[3], t.start, t.end, new)

    for i, t in enumerate(tokens[:-1]):
        following = tokens[i + 1]
        if t.word == "ORDER" and following.word == "BY":
            level = [x for x in tokens[i + 2 :] if x.group == t.group]
            item = []
            for x in level:
                if x.word in (",", "LIMIT", ";", "ROWS", "RANGE", "UNION", "NULLS"):
                    break
                item.append(x)
            if item and item[-1].word in ("ASC", "DESC"):
                edit(KINDS[2], item[-1].start, item[-1].end, "ASC" if item[-1].word == "DESC" else "DESC")
            elif item:
                edit(KINDS[2], item[-1].end, item[-1].end, " DESC")
        elif t.word in _SWAPS and following.text == "(":
            edit(KINDS[4], t.start, t.end, _SWAPS[t.word])
        elif t.word == "COUNT" and following.text == "(" and i + 2 < len(tokens):
            if tokens[i + 2].word == "DISTINCT":
                edit(KINDS[4], tokens[i + 2].start, tokens[i + 2].end, "")
            elif tokens[i + 2].text != "*" and not tokens[i + 2].text.isdigit():
                edit(KINDS[4], tokens[i + 2].start, tokens[i + 2].start, "DISTINCT ")
        elif t.word == "SELECT" and following.word == "DISTINCT":
            edit(KINDS[4], following.start, following.end, "")
        elif t.word == "SELECT" and i == 0 and following.word not in ("COUNT", *_SWAPS):
            edit(KINDS[4], t.end, t.end, " DISTINCT")
    return out


# ---- the measurement ------------------------------------------------------------------------------------------------

SHAKEN = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)  # share of the cells swapped in each shaken copy
SHAKEN_MAX_BYTES = 50_000_000  # shaking a larger database takes minutes, so the measurement skips it
PER_KIND = 2  # mistakes planted per question and kind


def _shaken_path(schema_id: str, k: int) -> Path:
    return common.OUT / "shaken" / schema_id / f"shaken_{k}.sqlite"


def plant(record: dict, seed: int, timeout_s: float) -> list[tuple[str, str]]:
    """(kind, outcome) for each mistake planted in 1 official query.

    "caught": differs on copy 0. "caught by copies": differs on a reduced copy the question is graded on. "caught if
    empty": differs only on a copy where the official result is empty, 0 or NULL, which grading leaves out. "missed":
    differs only on a shaken copy. "equivalent": never differs. A query that errors or times out is left out.
    """
    sql, schema_id = record["gold_sql"], record["schema_id"]
    db = common.copy_path(schema_id, 0)
    rng = random.Random(f"{seed}:{record['question_id']}")
    gold = {("copy", 0): run_query(db, sql, timeout_s)}
    if gold["copy", 0].status != OK or gold["copy", 0].truncated:
        return []
    with closing(sqlite3.connect(db.absolute().as_uri() + "?mode=ro", uri=True)) as con:
        names = [t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        tables = {t: [r[1] for r in con.execute(f"PRAGMA table_info({quote(t)})")] for t in names}
        planted = mistakes(con, sql, tables, rng)
    paths = {("copy", k): common.copy_path(schema_id, k) for k in range(COPIES + 1)}
    paths |= {("shaken", k): _shaken_path(schema_id, k) for k in range(len(SHAKEN))}

    def differs(wrong: str, where: tuple[str, int]) -> bool:
        if where not in gold:
            gold[where] = run_query(paths[where], sql, timeout_s)
        if gold[where].status != OK or gold[where].truncated:
            return False
        verdict = judge(wrong, sql, [paths[where]], gold=[gold[where]], timeout_s=timeout_s)
        return not verdict.correct and verdict.reason != FAILED

    out = []
    graded = set(record["eval_copies"])
    for kind, wrongs in planted.items():
        for wrong in rng.sample(wrongs, min(len(wrongs), PER_KIND)):
            first = judge(wrong, sql, [db], gold=[gold["copy", 0]], timeout_s=timeout_s)
            if first.reason == FAILED:
                continue
            if not first.correct:
                outcome = "caught"
            elif any(differs(wrong, ("copy", k)) for k in sorted(graded - {0})):
                outcome = "caught by copies"
            elif any(differs(wrong, ("copy", k)) for k in range(1, COPIES + 1) if k not in graded):
                outcome = "caught if empty"
            elif any(differs(wrong, ("shaken", k)) for k in range(len(SHAKEN))):
                outcome = "missed"
            else:
                outcome = "equivalent"
            out.append((kind, outcome))
    return out


def measure(part: str, questions: int, seed: int, timeout_s: float, workers: int) -> dict[str, Counter]:
    """Plant mistakes in a sample of one part's official queries; count the outcomes by kind."""
    path = common.EARLY if part in common.EARLY_PARTS else common.ABISS_FILE
    records = [r for r in common.read_jsonl(path) if r["part"] == part and r["gold_sql"]]
    records = [r for r in records if common.copy_path(r["schema_id"], 0).stat().st_size <= SHAKEN_MAX_BYTES]
    records = random.Random(seed).sample(records, min(questions, len(records)))
    with ProcessPoolExecutor(workers) as pool:
        for schema_id in {r["schema_id"] for r in records}:
            for k, rate in enumerate(SHAKEN):
                if not _shaken_path(schema_id, k).exists():
                    pool.submit(shake, common.copy_path(schema_id, 0), _shaken_path(schema_id, k), rate, k)
        pool.shutdown(wait=True)
    counts = {k: Counter() for k in KINDS}
    with ProcessPoolExecutor(workers) as pool:
        for outcomes in pool.map(partial(plant, seed=seed, timeout_s=timeout_s), records):
            for kind, outcome in outcomes:
                counts[kind][outcome] += 1
    print(f"{part}: {len(records)} questions")
    for kind, c in (*counts.items(), ("all", sum(counts.values(), Counter()))):
        real = c.total() - c["equivalent"]
        if not real:
            continue
        after = c["caught if empty"] + c["missed"]
        before = after + c["caught by copies"]
        print(
            f"  {kind}: {real} real mistakes, still judged correct on copy 0 alone {before} ({before / real:.1%}), "
            f"on all copies {after} ({after / real:.1%}), if empty results counted too {c['missed']} "
            f"({c['missed'] / real:.1%}); {c['equivalent']} set aside as equivalent"
        )
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--keep", action="store_true", help="use the copies already written, and only set eval_copies")
    ap.add_argument("--measure", choices=(*common.EARLY_PARTS, *common.ABISS_PARTS), help="plant mistakes in one part")
    ap.add_argument("--questions", type=int, default=100, help="questions sampled for --measure")
    ap.add_argument("--timeout", type=float, default=3.0, help="seconds per query for --measure")
    ap.add_argument("--seed", type=int, default=SEED, help="sample for --measure; the copies always use seed 0")
    ap.add_argument("--workers", type=int, default=WORKERS)
    args = ap.parse_args(argv)
    if args.measure:
        measure(args.measure, args.questions, args.seed, args.timeout, args.workers)
        return 0
    with ProcessPoolExecutor(args.workers) as pool:
        if not args.keep:
            dbs = sorted(common.OUT.glob("*/copy_0.sqlite"), key=lambda p: -p.stat().st_size)
            outs = [[common.copy_path(db.parent.name, k) for k in range(1, COPIES + 1)] for db in dbs]
            planned = [pool.submit(_jobs, db, out, SEED) for db, out in zip(dbs, outs, strict=True)]
            for done in [pool.submit(_write_copy, *job) for plan in planned for job in plan.result()]:
                done.result()
            size = sum(p.stat().st_size for out in outs for p in out)
            print(f"{len(dbs)} databases, {COPIES} copies each, {size / 1e9:.1f} GB", flush=True)
        for path in (common.EARLY, common.ABISS_FILE, common.SEALED):
            fill(path, pool)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
