"""Audit that questions and their gold answers match (Phase 1 quality check).

Three audits, all reproducible from this file:

1. Template audit: 2 examples of every template (the pattern that made a
   question), so each pattern behind all 13,440 questions is read at least once.
   A reviewer judges each with the gold answer visible.
2. Differential audit: 200 random answerable questions, about equally many per
   shape. Independent writers see only the schema and the question, never the
   gold, and write their own SQL; `compare` runs both on all 5 filled copies and
   lists every disagreement for a reviewer to classify.
3. Sensitivity audit: how strong the 5-copy check is. I plant known mistakes in
   every answerable gold query, one site at a time, and count how many the check
   catches: a mistake is caught when its result differs from the gold result on
   at least 1 of the 5 copies, or when it errors. The families are a dropped
   WHERE predicate or HAVING clause, a reversed sort, and a strict comparison
   swapped for an inclusive one (`>` for `>=`, `<` for `<=`, and back).

Steps, from the repo root:

    uv run python -m data.generator.audit prepare      # writes results/audit/ inputs
    uv run python -m data.generator.audit compare      # after the writers answer
    uv run python -m data.generator.audit sensitivity --label before
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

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


def _normalize(rows: list[tuple] | None, ordered: bool = False) -> list[tuple] | None:
    """Rows with decimals rounded to 4 places, so float noise doesn't count.

    Sorted too, so row order doesn't count, unless `ordered` says the order is part of the answer.
    """
    if rows is None:
        return None
    norm = [tuple(round(v, 4) if isinstance(v, float) else v for v in row) for row in rows]
    return norm if ordered else sorted(norm, key=repr)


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


# ---------------------------------------------------------------- sensitivity

FAMILIES = ("drop_condition", "reverse_sort", "strict_inclusive", "between_endpoint")
# What a swapped comparison checks, named by its left side; "computed" means it compares against no literal.
SIDES = ("number_column", "date_column", "count", "average", "computed", "other")
EXAMPLES_PER_FAMILY = 3

_TOKEN = re.compile(
    r"""
    (?P<ws>\s+|--[^\n]*|/\*.*?\*/)
  | (?P<str>'(?:[^']|'')*')
  | (?P<qid>"(?:[^"]|"")*"|`(?:[^`]|``)*`|\[[^\]]*\])
  | (?P<num>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)
  | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
  | (?P<op>->>|->|<<|>>|<=|>=|<>|!=|==|\|\||[-+*/%<>=(),.;&|~])
  | (?P<other>.)
    """,
    re.VERBOSE | re.DOTALL,
)
_DATE = re.compile(r"\d{4}-\d{2}(-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?)?")
_SWAP = {">": ">=", ">=": ">", "<": "<=", "<=": "<"}
_ARITH = {"+", "-", "*", "/", "%", "||", "&", "|", "<<", ">>"}
_CLAUSE_WORDS = {"WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "OFFSET", "WINDOW", "UNION", "INTERSECT", "EXCEPT"}
_CLAUSE_WORDS |= {"ROWS", "RANGE", "GROUPS"}  # a window frame ends a window's ORDER BY
_LITERALS = {"number", "date", "string"}
_NAMES = {"word", "qid"}


class _Tok(NamedTuple):
    kind: str  # "str", "qid" (quoted identifier), "num", "word", "op", or "other"
    text: str
    start: int
    end: int
    depth: int  # parentheses around the token; a "(" or ")" sits outside its own pair


def _tokens(sql: str) -> list[_Tok]:
    """SQL as tokens with their place in the text; whitespace and comments dropped."""
    toks, depth = [], 0
    for m in _TOKEN.finditer(sql):
        kind, text = m.lastgroup or "other", m.group()
        if kind == "ws":
            continue
        if text == ")":
            depth -= 1
        toks.append(_Tok(kind, text, m.start(), m.end(), depth))
        if text == "(":
            depth += 1
    return toks


def _kw(tok: _Tok, *words: str) -> bool:
    return tok.kind == "word" and tok.text.upper() in words


def _clause_end(toks: list[_Tok], i: int, depth: int) -> int:
    """Index of the first token from i on that closes a clause at this depth."""
    while i < len(toks):
        t = toks[i]
        if t.depth < depth or (t.depth == depth and (t.text == ";" or _kw(t, *_CLAUSE_WORDS))):
            return i
        i += 1
    return i


def _conjuncts(toks: list[_Tok], lo: int, hi: int, depth: int) -> list[tuple[int, int]] | None:
    """First and last token of each top-level AND part of toks[lo:hi].

    None when a top-level OR makes a part unsafe to drop on its own. The AND inside
    BETWEEN x AND y, or inside a CASE, does not split.
    """
    parts, first, between, case = [], lo, False, 0
    for j in range(lo, hi):
        t = toks[j]
        if t.depth != depth:
            continue
        if _kw(t, "CASE"):
            case += 1
        elif _kw(t, "END"):
            case -= 1
        elif case:
            continue
        elif _kw(t, "OR"):
            return None
        elif _kw(t, "BETWEEN"):
            between = True
        elif _kw(t, "AND") and between:
            between = False
        elif _kw(t, "AND"):
            parts.append((first, j - 1))
            first = j + 1
    parts.append((first, hi - 1))
    return parts if all(a <= b for a, b in parts) else None


def _terms(toks: list[_Tok], lo: int, hi: int, depth: int) -> list[tuple[int, int]]:
    """First and last token of each comma-separated term of toks[lo:hi]."""
    parts, first = [], lo
    for j in range(lo, hi):
        if toks[j].depth == depth and toks[j].text == ",":
            parts.append((first, j - 1))
            first = j + 1
    parts.append((first, hi - 1))
    return [(a, b) for a, b in parts if a <= b]


def drop_condition(sql: str) -> list[str]:
    """One mutation per top-level AND part of the outer WHERE, and one without the outer HAVING clause.

    A WHERE with a single part loses the whole clause.
    """
    toks, out = _tokens(sql), []
    for i, t in enumerate(toks):
        if t.depth != 0 or not _kw(t, "WHERE", "HAVING"):
            continue
        end = _clause_end(toks, i + 1, 0)
        if end == i + 1:
            continue
        parts = _conjuncts(toks, i + 1, end, 0) if _kw(t, "WHERE") else [(i + 1, end - 1)]
        if parts is None:
            continue
        if len(parts) == 1:
            cut_from = toks[i - 1].end if i else t.start
            out.append(sql[:cut_from] + sql[toks[end - 1].end :])
            continue
        for k, (first, last) in enumerate(parts):
            if k + 1 < len(parts):  # this part and the AND after it
                out.append(sql[: toks[first].start] + sql[toks[parts[k + 1][0]].start :])
            else:  # the AND before the last part, and the part
                out.append(sql[: toks[parts[k - 1][1]].end] + sql[toks[last].end :])
    return out


def reverse_sort(sql: str) -> list[str]:
    """One mutation per ORDER BY term, at any depth: DESC and ASC swapped, or DESC added where no direction is set."""
    toks, out = _tokens(sql), []
    for i in range(len(toks) - 1):
        if not (_kw(toks[i], "ORDER") and _kw(toks[i + 1], "BY")):
            continue
        depth = toks[i].depth
        for first, last in _terms(toks, i + 2, _clause_end(toks, i + 2, depth), depth):
            span = [j for j in range(first, last + 1) if toks[j].depth == depth]
            direction = next((j for j in span if _kw(toks[j], "ASC", "DESC")), None)
            if direction is not None:
                flipped = "ASC" if _kw(toks[direction], "DESC") else "DESC"
                out.append(sql[: toks[direction].start] + flipped + sql[toks[direction].end :])
            else:
                nulls = next((j for j in span if _kw(toks[j], "NULLS")), None)
                at = toks[last if nulls is None else nulls - 1].end
                out.append(sql[:at] + " DESC" + sql[at:])
    return out


def _close(toks: list[_Tok], j: int) -> int:
    """Index of the ")" that closes the "(" at j."""
    return next(
        (k for k in range(j + 1, len(toks)) if toks[k].text == ")" and toks[k].depth == toks[j].depth), len(toks) - 1
    )


def _open(toks: list[_Tok], k: int) -> int:
    """Index of the "(" that the ")" at k closes."""
    return next((j for j in range(k - 1, -1, -1) if toks[j].text == "(" and toks[j].depth == toks[k].depth), 0)


def _literal(tok: _Tok) -> str:
    """The kind of a number or string token: "number", "date" or "string"."""
    if tok.kind == "num":
        return "number"
    return "date" if _DATE.fullmatch(tok.text[1:-1]) else "string"


def _right_operand(toks: list[_Tok], i: int) -> str:
    """What follows the comparison at toks[i]: a literal kind, "column", "count", "average", "subquery" or "expr"."""
    j = i + 1
    if j + 1 < len(toks) and toks[j].text in ("-", "+") and toks[j + 1].kind == "num":
        j += 1  # a signed number, such as -5
    if j >= len(toks):
        return "expr"
    t, last = toks[j], j
    if t.kind in ("num", "str"):
        kind = _literal(t)
    elif t.text == "(":
        last = _close(toks, j)
        kind = "subquery" if j + 1 < len(toks) and _kw(toks[j + 1], "SELECT") else "expr"
    elif t.kind in _NAMES and j + 1 < len(toks) and toks[j + 1].text == "(":
        last = _close(toks, j + 1)
        kind = "count" if _kw(t, "COUNT") else "average" if _kw(t, "AVG") else "expr"
    elif t.kind in _NAMES:
        while last + 2 < len(toks) and toks[last + 1].text == "." and toks[last + 2].kind in _NAMES:
            last += 2
        kind = "column"
    else:
        return "expr"
    return "expr" if last + 1 < len(toks) and toks[last + 1].text in _ARITH else kind


def _left_operand(toks: list[_Tok], i: int) -> str:
    """What precedes the comparison at toks[i], in the same kinds as _right_operand."""
    first = i - 1
    if first < 0:
        return "expr"
    t = toks[first]
    if t.kind in ("num", "str"):
        kind = _literal(t)
    elif t.text == ")":
        first = _open(toks, first)
        if first > 0 and _kw(toks[first - 1], "COUNT", "AVG"):
            first -= 1
            kind = "count" if _kw(toks[first], "COUNT") else "average"
        else:
            kind = "subquery" if _kw(toks[first + 1], "SELECT") else "expr"
    elif t.kind in _NAMES and not _kw(t, "END"):
        while first >= 2 and toks[first - 1].text == "." and toks[first - 2].kind in _NAMES:
            first -= 2
        kind = "column"
    else:
        return "expr"
    return "expr" if first > 0 and toks[first - 1].text in _ARITH else kind


def _side(toks: list[_Tok], i: int) -> str:
    """Which of SIDES the comparison at toks[i] falls in."""
    left, right = _left_operand(toks, i), _right_operand(toks, i)
    if (left in _LITERALS) == (right in _LITERALS):
        return "other" if left in _LITERALS else "computed"
    literal, other = (right, left) if right in _LITERALS else (left, right)
    if other == "column":
        return {"number": "number_column", "date": "date_column"}.get(literal, "other")
    return other if other in ("count", "average") else "other"


def _comparisons(toks: list[_Tok]) -> list[int]:
    return [i for i, t in enumerate(toks) if t.kind == "op" and t.text in _SWAP]


def strict_inclusive(sql: str) -> list[str]:
    """One mutation per range comparison, at any depth: > and >= swapped, < and <= swapped."""
    toks = _tokens(sql)
    return [sql[: toks[i].start] + _SWAP[toks[i].text] + sql[toks[i].end :] for i in _comparisons(toks)]


def strict_inclusive_sides(sql: str) -> list[str]:
    """Which of SIDES each strict_inclusive mutation falls in, in the same order."""
    toks = _tokens(sql)
    return [_side(toks, i) for i in _comparisons(toks)]


_BETWEEN = re.compile(r"([\w\".]+) BETWEEN ('[^']*'|-?\d+(?:\.\d+)?) AND ('[^']*'|-?\d+(?:\.\d+)?)")


def between_endpoint(sql: str) -> list[str]:
    """Two mutations per BETWEEN: the low end made exclusive, then the high end ("through May 31" read as "before")."""
    out = []
    for m in _BETWEEN.finditer(sql):
        col, lo, hi = m.groups()
        for loose in (f"({col} > {lo} AND {col} <= {hi})", f"({col} >= {lo} AND {col} < {hi})"):
            out.append(sql[: m.start()] + loose + sql[m.end() :])
    return out


def orders_rows(sql: str) -> bool:
    """Whether the outer query sets its row order, so results must match row for row."""
    toks = _tokens(sql)
    return any(a.depth == 0 and _kw(a, "ORDER") and _kw(b, "BY") for a, b in pairwise(toks))


def skipped_patterns(sql: str) -> set[str]:
    """Patterns in a query where no family plants a mistake."""
    toks, found = _tokens(sql), set()
    for i, t in enumerate(toks):
        if t.depth == 0 and _kw(t, "WHERE"):
            end = _clause_end(toks, i + 1, 0)
            if end > i + 1 and _conjuncts(toks, i + 1, end, 0) is None:
                found.add("where_with_top_level_or")  # drop_condition leaves this WHERE alone
    return found


def plant(sql: str) -> list[tuple[str, str | None, str]]:
    """Every planted mistake in one query, as (family, side for strict_inclusive or None, mutated SQL)."""
    planted: list[tuple[str, str | None, str]] = [("drop_condition", None, m) for m in drop_condition(sql)]
    planted += [("reverse_sort", None, m) for m in reverse_sort(sql)]
    sides = strict_inclusive_sides(sql)
    planted += [("strict_inclusive", s, m) for s, m in zip(sides, strict_inclusive(sql), strict=True)]
    planted += [("between_endpoint", None, m) for m in between_endpoint(sql)]
    return planted


def _sensitivity_worker(task: tuple[str, str, list[dict]]) -> list[dict]:
    """Plant every mistake in one design's answerable questions and run each on the design's 5 copies.

    It sits at module level so a process pool can start it on Windows.
    """
    root, schema_id, records = task
    paths = cp.copy_paths(Path(root) / schema_id)
    out = []
    for r in records:
        sql, ordered = r["gold_sql"], orders_rows(r["gold_sql"])
        gold = cp.run_on_copies(paths, sql)
        checked = {"question_id": r["question_id"], "gold_failed": any(g.status != "ok" for g in gold), "mutations": []}
        out.append(checked)
        if checked["gold_failed"]:
            continue
        gold_rows = [_normalize(g.rows, ordered) for g in gold]
        for family, side, mutated in plant(sql):
            res = cp.run_on_copies(paths, mutated)
            showing = sum(
                m.status != "ok" or _normalize(m.rows, ordered) != g for g, m in zip(gold_rows, res, strict=True)
            )
            checked["mutations"].append({"family": family, "side": side, "mutated_sql": mutated, "showing": showing})
    return out


def _family_table() -> dict:
    def bucket() -> dict:
        return {"planted": 0, "caught": 0, "copies_showing": [0] * (cp.COPIES + 1)}

    table = {f: bucket() for f in FAMILIES}
    table["strict_inclusive"]["by_left_side"] = {s: bucket() for s in SIDES}
    return table


def _tally(table: dict, family: str, side: str | None, showing: int) -> None:
    buckets = [table[family]] + ([table[family]["by_left_side"][side]] if side else [])
    for b in buckets:
        b["planted"] += 1
        b["caught"] += showing > 0
        b["copies_showing"][showing] += 1


def _examples(uncaught: list[dict], k: int) -> list[dict]:
    """Up to k uncaught mistakes, preferring a left side, then a template, not shown yet."""
    picked: list[dict] = []
    for key in ("side", "template", None):
        for m in uncaught:
            if len(picked) == k:
                return picked
            if m not in picked and (key is None or all(p.get(key) != m.get(key) for p in picked)):
                picked.append(m)
    return picked


def sensitivity(
    root: Path = DEFAULT_OUT, out: Path = AUDIT_DIR, label: str = "current", workers: int | None = None
) -> dict:
    """Plant mistakes in every answerable gold query and count how many the 5-copy check catches."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
        raise ValueError(f"label {label!r} must be letters, digits, '_', '.' or '-'")
    started = time.perf_counter()
    raw = (root / "questions.jsonl").read_bytes()
    records = [r for r in map(json.loads, raw.decode("utf-8").splitlines()) if r["kind"] == "answerable"]
    by_id = {r["question_id"]: r for r in records}
    by_schema: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_schema[r["schema_id"]].append({k: r[k] for k in ("question_id", "template", "gold_sql")})
    tasks = [(str(root), s, rs) for s, rs in sorted(by_schema.items())]
    workers = workers or os.cpu_count() or 1
    with ProcessPoolExecutor(max_workers=workers) as ex:
        checked = sorted(
            (q for chunk in ex.map(_sensitivity_worker, tasks) for q in chunk), key=lambda q: q["question_id"]
        )

    by_family = _family_table()
    by_template: dict[str, dict] = defaultdict(_family_table)
    uncaught: dict[str, list[dict]] = defaultdict(list)
    not_covered = {"gold_failed": 0, "no_mistake_planted": 0, "where_with_top_level_or": 0}
    for q in checked:
        r = by_id[q["question_id"]]
        for pattern in skipped_patterns(r["gold_sql"]):
            not_covered[pattern] += 1
        if q["gold_failed"]:
            not_covered["gold_failed"] += 1
        elif not q["mutations"]:
            not_covered["no_mistake_planted"] += 1
        for m in q["mutations"]:
            _tally(by_family, m["family"], m["side"], m["showing"])
            _tally(by_template[r["template"]], m["family"], m["side"], m["showing"])
            if m["showing"] == 0:
                example = {"question_id": r["question_id"], "template": r["template"]}
                example |= {"side": m["side"]} if m["side"] else {}
                uncaught[m["family"]].append(example | {"gold_sql": r["gold_sql"], "mutated_sql": m["mutated_sql"]})

    summary = {
        "label": label,
        "questions_sha256": hashlib.sha256(raw).hexdigest(),
        "answerable_questions": len(records),
        "workers": workers,
        "seconds": round(time.perf_counter() - started, 1),
        "notes": {
            "caught": "the mistake's result differs from the gold result on at least 1 of the 5 copies, or it errors",
            "copies_showing": "entry k counts mistakes whose result differs, or errors, on exactly k of the 5 copies",
            "by_left_side": "strict_inclusive split by what is compared; computed means against no literal",
            "not_covered": "answerable questions where a family has nothing to mutate or the gold query fails",
        },
        "not_covered": not_covered,
        "by_family": by_family,
        "by_template": {t: by_template[t] for t in sorted(by_template)},
        "examples_uncaught": {f: _examples(uncaught[f], EXAMPLES_PER_FAMILY) for f in FAMILIES},
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"sensitivity_{label}.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit questions against their gold answers.")
    parser.add_argument("step", choices=["prepare", "compare", "sensitivity"])
    parser.add_argument(
        "--label", default="current", help="sensitivity only: names results/audit/sensitivity_<label>.json"
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT, help="sensitivity only: folder holding the data")
    args = parser.parse_args(argv)
    if args.step == "sensitivity":
        summary = sensitivity(root=args.root, label=args.label)
        shown = {k: v for k, v in summary.items() if k not in ("notes", "by_template", "examples_uncaught")}
        print(json.dumps(shown, indent=2))
        print(f"wrote {AUDIT_DIR / f'sensitivity_{args.label}.json'}")
        return 0
    print(json.dumps(prepare() if args.step == "prepare" else compare(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
