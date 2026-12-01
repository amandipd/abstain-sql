"""Run one model-written SQL query on one filled copy, sandboxed, and say what happened (plan step 2.1).

The reward runs the model's SQL millions of times across worker processes, so I treat every query as hostile.
5 rules decide what a query can do.

1. The file opens read-only. Every copy opens through a SQLite URI (a `file:` address that carries open options)
   with `mode=ro`, so no statement can change it: a DROP, UPDATE, INSERT or ATTACH that got past rule 2 would still
   fail. A missing file is an error rather than a new empty database.

2. Only a single read query runs; everything else is refused before it runs. 3 checks, in order:
   - The first word, after any leading comments, must be SELECT or WITH. A typo in that word is refused too.
   - SQLite's authorizer, a callback SQLite consults for every action while it compiles a statement, allows 4
     actions: select, read a column, call a function, and recurse inside WITH RECURSIVE. It denies the rest, so
     writes (INSERT, UPDATE, DELETE, including `WITH ... DELETE`), DDL (statements that create or change tables,
     such as CREATE and DROP; temporary tables included), PRAGMA (SQLite's settings commands, and their
     `pragma_*` table forms), ATTACH, DETACH and transactions fail while compiling, before a single row is read.
     The one function it denies is `load_extension`, which would load native code.
   - Exactly 1 statement. Python's sqlite3 refuses a second statement while compiling the first, so
     `SELECT 1; DROP TABLE t` runs nothing.
   The first-word check is not redundant: SQLite consults the authorizer for VACUUM only once VACUUM is already
   running, and `VACUUM INTO` writes a new file even from a read-only connection. The authorizer still stops it
   there; the first-word check stops it earlier. As a backstop, the connection can attach 0 databases.

3. A time limit. A progress handler, a callback SQLite runs every 10,000 steps of its virtual machine, interrupts
   the query once it has run past the limit: 3 seconds by default. Plan step 2.1 sets 2 to 5 seconds for the training
   reward; external evaluation needs 60 (results/external_data.md), so I don't clamp the value. The clock covers
   opening, compiling, running and fetching rows, so it stops a runaway cross join and an endless WITH RECURSIVE.

4. A cap on what comes back. At most 10,000 rows by default; past the cap, the result keeps the first 10,000 and is
   marked truncated, still with status "ok". A query that streams rows forever stops at the cap; one that must
   finish its work before the first row, like `SELECT COUNT(*)` over a cross join, stops at the time limit. No
   single text or blob value may exceed 10 MB, so a query cannot balloon memory by building one huge string.

5. A result, never an exception. Every call returns a `Result`: status "ok" (rows, maybe truncated), "error"
   (SQLite rejected or failed the query; malformed SQL lands here), "timeout", or "refused" (rule 2), plus the error
   text and the seconds it took. Only a bad argument from the caller, such as a time limit of 0, raises.

Each call opens and closes its own connection and shares nothing, so it's safe in a process pool.

This module only runs queries. Deciding whether a result is right belongs to `checker/testsuite.py` (plan steps 2.2
to 2.4); a truncated result is the oracle's to judge.
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

OK = "ok"
ERROR = "error"
TIMEOUT = "timeout"
REFUSED = "refused"

DEFAULT_TIMEOUT_S = 3.0
DEFAULT_MAX_ROWS = 10_000
MAX_VALUE_BYTES = 10_000_000
PROGRESS_STEPS = 10_000  # virtual-machine steps between checks of the clock

FIRST_WORDS = ("SELECT", "WITH")
_READ_ACTIONS = frozenset(
    {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
)
_DENIED_FUNCTIONS = frozenset({"load_extension"})
# Python's sqlite3 raises ProgrammingError with this text when the SQL holds a second statement.
_MULTIPLE_STATEMENTS = "You can only execute one statement at a time."

# The authorizer's action codes, by name, so a refusal can say what it refused (sqlite.org/c3ref/c_alter_table.html).
_ACTION_NAMES = {
    getattr(sqlite3, f"SQLITE_{name}"): name
    for name in (
        "CREATE_INDEX CREATE_TABLE CREATE_TEMP_INDEX CREATE_TEMP_TABLE CREATE_TEMP_TRIGGER CREATE_TEMP_VIEW "
        "CREATE_TRIGGER CREATE_VIEW DELETE DROP_INDEX DROP_TABLE DROP_TEMP_INDEX DROP_TEMP_TABLE DROP_TEMP_TRIGGER "
        "DROP_TEMP_VIEW DROP_TRIGGER DROP_VIEW INSERT PRAGMA READ SELECT TRANSACTION UPDATE ATTACH DETACH ALTER_TABLE "
        "REINDEX ANALYZE CREATE_VTABLE DROP_VTABLE FUNCTION SAVEPOINT RECURSIVE"
    ).split()
}


@dataclass(frozen=True)
class Result:
    """What happened when one query ran on one copy."""

    status: str  # "ok", "error", "timeout", or "refused"
    rows: list[tuple] = field(default_factory=list)  # empty unless status is "ok"
    error: str | None = None  # why it failed or was refused; None when status is "ok"
    truncated: bool = False  # True when the query had more rows than the cap
    elapsed_s: float = 0.0  # seconds from the call to the connection closing


def is_read_action(action: int, arg2: str | None = None) -> bool:
    """The authorizer's rule: True for the 4 read actions, except a call to `load_extension`."""
    if action not in _READ_ACTIONS:
        return False
    return not (action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _DENIED_FUNCTIONS)


def first_word(sql: str) -> str:
    """The first word of the SQL in upper case, skipping whitespace and comments; "" if there is none."""
    i, n = 0, len(sql)
    while i < n:
        if sql[i].isspace():
            i += 1
        elif sql.startswith("--", i):
            end = sql.find("\n", i)
            i = n if end < 0 else end + 1
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            i = n if end < 0 else end + 2
        else:
            break
    j = i
    while j < n and (sql[j].isalnum() or sql[j] == "_"):
        j += 1
    return sql[i:j].upper()


def run_query(
    path: str | os.PathLike, sql: str, timeout_s: float = DEFAULT_TIMEOUT_S, max_rows: int = DEFAULT_MAX_ROWS
) -> Result:
    """Run one query on one copy under the module's 5 rules; never raises for anything in the SQL."""
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}")
    if max_rows < 1:
        raise ValueError(f"max_rows must be at least 1, got {max_rows}")
    start = time.perf_counter()

    if not isinstance(sql, str):
        return Result(
            ERROR, error=f"the query is {type(sql).__name__}, not text", elapsed_s=time.perf_counter() - start
        )
    word = first_word(sql)
    if word not in FIRST_WORDS:
        error = f"not a SELECT or WITH query: it starts with {word!r}" if word else "no statement"
        return Result(REFUSED, error=error, elapsed_s=time.perf_counter() - start)

    file = Path(path)
    try:
        con = sqlite3.connect(file.absolute().as_uri() + "?mode=ro", uri=True, isolation_level=None)
    except sqlite3.Error as e:
        return Result(ERROR, error=f"cannot open {file.name}: {e}", elapsed_s=time.perf_counter() - start)

    denied: list[str] = []
    timed_out = False
    deadline = start + timeout_s

    def authorize(action: int, arg1: str | None, arg2: str | None, _db: str | None, _source: str | None) -> int:
        if is_read_action(action, arg2):
            return sqlite3.SQLITE_OK
        target = " ".join(a for a in (arg1, arg2) if a)
        denied.append(f"{_ACTION_NAMES.get(action, action)} {target}".strip())
        return sqlite3.SQLITE_DENY

    def progress() -> int:
        nonlocal timed_out
        if time.perf_counter() > deadline:
            timed_out = True
            return 1  # non-zero tells SQLite to interrupt the query
        return 0

    rows: list[tuple] = []
    error = None
    truncated = False
    try:
        con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        con.set_authorizer(authorize)
        con.set_progress_handler(progress, PROGRESS_STEPS)
        fetched = con.execute(sql).fetchmany(max_rows + 1)
        status, rows, truncated = OK, fetched[:max_rows], len(fetched) > max_rows
    except Exception as e:  # anything the SQL triggers becomes a status, never a crash
        if denied:
            status, error = REFUSED, "not a read: " + ", ".join(denied)
        elif isinstance(e, sqlite3.ProgrammingError) and str(e) == _MULTIPLE_STATEMENTS:
            status, error = REFUSED, "more than 1 statement"
        elif timed_out:
            status, error = TIMEOUT, f"stopped at the {timeout_s:g} s time limit"
        else:
            status, error = ERROR, f"{type(e).__name__}: {e}"
    finally:
        con.close()
    return Result(status, rows, error, truncated, time.perf_counter() - start)


def run_on_copies(
    paths: Iterable[str | os.PathLike],
    sql: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> list[Result]:
    """Run one query on every copy, in order, with a fresh connection each time; one Result per copy."""
    return [run_query(p, sql, timeout_s, max_rows) for p in paths]
