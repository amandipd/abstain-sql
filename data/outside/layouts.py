"""The CREATE TABLE text a model sees for each outside database, with and without sample values (plan step 1).

    python -m data.outside.layouts

For every folder under common.OUT that holds copy_0.sqlite this writes layout_plain.sql and layout_values.sql, in the
style of data/generator/schemas.py `to_sql`, which my models trained on. The values layout adds a comment after each
column that is not a primary key: all of its values when it has 20 or fewer, else 3 examples.
"""

from __future__ import annotations

import hashlib
import heapq
import re
import sqlite3
from collections.abc import Collection
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import cache
from pathlib import Path

from data.outside import common

MAX_LISTED = 20  # a column with this many distinct values or fewer has all of them shown
EXAMPLES = 3
MAX_CHARS = 40  # where one value is cut

_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PLAIN_TYPE = re.compile(r"[A-Za-z_][A-Za-z0-9_ ]*(\(\s*[-+]?\d+\s*(,\s*[-+]?\d+\s*)?\))?")
_CONSTANTS = {"true", "false", "current_date", "current_time", "current_timestamp"}  # parse as names, read as values


@cache
def quote(name: str) -> str:
    """The name as it is, or in double quotes when SQLite would not read it bare."""
    if _PLAIN_NAME.fullmatch(name) and name.lower() not in _CONSTANTS:
        with closing(sqlite3.connect(":memory:")) as con:
            try:  # a reserved word fails here
                con.execute(f"CREATE TABLE {name} ({name} INT)")
                con.execute(f"SELECT {name}.{name} FROM {name} WHERE {name} = 1")
                return name
            except sqlite3.Error:
                pass
    return '"' + name.replace('"', '""') + '"'


def _read_tables(con: sqlite3.Connection) -> dict[str, dict]:
    """Each table's columns, primary key and foreign keys, in the order the tables were created."""
    names = [
        row[0]
        for row in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid")
        if not row[0].lower().startswith("sqlite_")
    ]
    tables = {}
    for name in names:
        info = con.execute(f"PRAGMA table_xinfo({quote(name)})").fetchall()
        info = [row for row in info if row[6] != 1]  # 1 marks a virtual table's hidden column
        tables[name] = {
            "columns": [(row[1], row[2]) for row in info],
            "pk": [row[1] for row in sorted(info, key=lambda row: row[5]) if row[5]],
        }

    table_names = {name.lower(): name for name in names}
    for name, table in tables.items():
        links: dict[int, list] = {}
        for row in con.execute(f"PRAGMA foreign_key_list({quote(name)})"):
            links.setdefault(row[0], []).append(row)
        own = {c.lower(): c for c, _ in table["columns"]}
        table["fks"], table["links_from"] = [], set()
        for key in sorted(links, reverse=True):  # SQLite numbers them last-declared first
            rows = sorted(links[key], key=lambda row: row[1])
            sources = [own.get(row[3].lower()) for row in rows]
            table["links_from"].update(c for c in sources if c)
            parent = table_names.get(rows[0][2].lower())
            if parent is None or None in sources:
                continue  # the link points nowhere, so the model is not shown it
            targets = [row[4] for row in rows]
            if None in targets:  # "REFERENCES parent" with no column means the parent's primary key
                targets = tables[parent]["pk"]
            theirs = {c.lower(): c for c, _ in tables[parent]["columns"]}
            targets = [theirs.get(c.lower()) for c in targets]
            if len(targets) != len(sources) or None in targets:
                continue
            link = (tuple(sources), parent, tuple(targets))
            if link not in table["fks"]:
                table["fks"].append(link)
    return tables


def _order(tables: dict[str, dict]) -> list[str]:
    """Parents before children; inside a cycle of links, the table created first goes first."""
    parents = {name: {link[1] for link in t["fks"]} - {name} for name, t in tables.items()}
    left, done = list(tables), []

    def in_cycle(start: str) -> bool:
        seen, stack = set(), list(parents[start])
        while stack:
            name = stack.pop()
            if name == start:
                return True
            if name not in seen and name in left:
                seen.add(name)
                stack.extend(parents[name])
        return False

    while left:
        ready = next((n for n in left if parents[n] <= set(done)), None)
        if ready is None:  # every table left waits on another, so some of them form a cycle
            ready = next(n for n in left if in_cycle(n))
        left.remove(ready)
        done.append(ready)
    return done


def _show(value: object) -> str:
    """One value on one line: text as an SQL string, numbers bare, long values cut and marked with "..."."""
    if isinstance(value, str):
        cut = "..." if len(value) > MAX_CHARS else ""
        text = value[:MAX_CHARS].replace("'", "''")
        text = text.replace("\n", "\\n").replace("\r", "\\r").replace("\0", "\\0")  # a newline ends a comment
        return f"'{text}'{cut}"
    if isinstance(value, bytes):
        value = f"X'{value.hex().upper()}'"
    text = str(value)
    return text[:MAX_CHARS] + ("..." if len(text) > MAX_CHARS else "")


def _hash(value: object) -> bytes:
    return hashlib.blake2b(repr(value).encode("utf-8", "surrogatepass"), digest_size=8).digest()


def _sample(con: sqlite3.Connection, table: str, column: str) -> str:
    """The comment for one column, from its distinct non-null values."""
    col = quote(column)
    # COLLATE BINARY keeps 'a' and 'A' apart even in a column declared NOCASE.
    query = f"SELECT DISTINCT {col} COLLATE BINARY AS v FROM {quote(table)} WHERE {col} IS NOT NULL"
    first = con.execute(f"{query} LIMIT {MAX_LISTED + 1}").fetchall()
    if not first:
        return "-- empty"
    if len(first) <= MAX_LISTED:
        values = [row[0] for row in con.execute(f"{query} ORDER BY v")]
        return "-- values: " + ", ".join(map(_show, values))
    values = heapq.nsmallest(EXAMPLES, (row[0] for row in con.execute(query)), key=_hash)
    return "-- e.g. " + ", ".join(map(_show, values))


def layout(db_path: Path, values: bool, hidden: Collection[tuple[str, str]] = ()) -> str:
    """The database's CREATE TABLE text, with each (table, column) in hidden removed.

    Raises ValueError if a hidden column does not exist or is a primary or foreign key, or if hiding leaves a table
    with no columns.
    """
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.text_factory = lambda raw: raw.decode("utf-8", "replace")  # some benchmark text is not valid UTF-8
        con.execute("PRAGMA mmap_size = 2000000000")  # every column is a full scan, so read the file from memory
        con.execute("PRAGMA cache_size = -500000")
        tables = _read_tables(con)

        columns = {(name, c) for name, t in tables.items() for c, _ in t["columns"]}
        keys = {(name, c) for name, t in tables.items() for c in (*t["pk"], *t["links_from"])}
        keys |= {(parent, c) for t in tables.values() for _, parent, targets in t["fks"] for c in targets}
        hidden = set(hidden)
        for table, column in sorted(hidden):
            if (table, column) not in columns:
                raise ValueError(f"cannot hide {table}.{column}: no such column")
            if (table, column) in keys:
                raise ValueError(f"cannot hide {table}.{column}: it is a key")

        statements = []
        for name in _order(tables):
            table = tables[name]
            pk = table["pk"]
            lines = []  # (SQL, comment)
            for column, kind in table["columns"]:
                if (name, column) in hidden:
                    continue
                line = f"  {quote(column)}"
                if kind:
                    line += f" {kind}" if _PLAIN_TYPE.fullmatch(kind) else f" {quote(kind)}"
                if pk == [column]:
                    line += " PRIMARY KEY"
                lines.append((line, _sample(con, name, column) if values and column not in pk else ""))
            if not lines:
                raise ValueError(f"cannot hide every column of {name}")
            if len(pk) > 1:
                lines.append((f"  PRIMARY KEY ({', '.join(map(quote, pk))})", ""))
            for sources, parent, targets in table["fks"]:
                lines.append(
                    (
                        f"  FOREIGN KEY ({', '.join(map(quote, sources))}) "
                        f"REFERENCES {quote(parent)} ({', '.join(map(quote, targets))})",
                        "",
                    )
                )
            body = "\n".join(
                line + ("," if i < len(lines) - 1 else "") + (f" {comment}" if comment else "")
                for i, (line, comment) in enumerate(lines)
            )
            statements.append(f"CREATE TABLE {quote(name)} (\n{body}\n);")
    return "\n\n".join(statements) + "\n"


def _write(db: Path) -> str:
    """Both layout files for one database folder, and the line that reports their sizes."""
    sizes = []
    for values, name in ((False, "layout_plain.sql"), (True, "layout_values.sql")):
        text = layout(db, values)
        (db.parent / name).write_text(text, encoding="utf-8", newline="\n")
        sizes.append(len(text))
    return f"{db.parent.name}: plain {sizes[0]:,} characters, with values {sizes[1]:,}"


def main() -> int:
    databases = sorted(common.OUT.glob("*/copy_0.sqlite"))
    if not databases:
        print(f"no copy_0.sqlite under {common.OUT}")
        return 1
    with ProcessPoolExecutor() as pool:  # one database each: the run takes about as long as the slowest one
        for line in pool.map(_write, databases):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
