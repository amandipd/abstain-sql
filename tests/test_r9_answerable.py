"""The 9B's harder answerable generator keeps every round-0 rule and catches every planted mistake.

The tests build their own filled copies with the real design builder and filler, so they never read
data/instances, which git ignores. A small hand-built database then checks each family's gold query against an
answer I compute in Python from the same rows, without the query's own construct (a LEFT JOIN, julianday, a
correlated subquery, strftime), so a gold query that misreads its question fails here.
"""

import datetime
import random
import re
import sqlite3
from collections import Counter, defaultdict

import pytest

from data.generator import fill
from data.generator import hard_common as hc
from data.generator import questions as qs
from data.generator import r9_answerable as r9
from data.generator import schemas as gen
from data.generator.copies import run_on_copies

DESIGNS = 4


@pytest.fixture(scope="module")
def designs(tmp_path_factory):
    """4 real designs with 5 copies each, from different families, each with a link and a table with 2 dates."""
    root = tmp_path_factory.mktemp("r9_designs")
    picked, families = [], set()
    for s in gen.generate(per_topic=1, seed=0):
        d = qs._Design(s)
        two_dates = any(len(t.role("date")) >= 2 for t in d.tables)
        if two_dates and d.links and s["family"] not in families:
            families.add(s["family"])
            picked.append(s)
        if len(picked) == DESIGNS:
            break
    out = []
    for s in picked:
        fill.fill_schema(s, root / s["schema_id"])
        out.append((s, sorted((root / s["schema_id"]).glob("copy_*.sqlite"))))
    return out


@pytest.fixture(scope="module")
def records(designs):
    return {s["schema_id"]: r9.generate(s, paths)[0] for s, paths in designs}


def _candidates(schema: dict, seed: int = 0) -> dict[str, hc.HardCand]:
    """Every candidate the builders wrote for a design, by gold SQL."""
    slots = r9._slots(r9.design(schema), schema["schema_id"], seed)
    return {c.sql: c for pool in slots.values() for slot in pool for c in slot}


def test_every_record_passes_the_keep_rules_again(designs, records):
    for schema, paths in designs:
        tables = {t.name: t for t in r9.design(schema).tables}
        cands, unique = _candidates(schema), {}
        rs = records[schema["schema_id"]]
        assert len(rs) == r9.DEFAULT_TARGET, schema["schema_id"]
        for r in rs:
            counts, outcome = hc.check(cands[r["gold_sql"]], paths, tables, unique)
            assert outcome == "ok", (r["question"], outcome)
            assert counts == r["gold_row_counts"]
            assert [len(x.rows) for x in run_on_copies(paths, r["gold_sql"])] == counts


def test_every_planted_mistake_is_judged_wrong(designs, records):
    planted = 0
    for schema, paths in designs:
        cands = _candidates(schema)
        for r in records[schema["schema_id"]]:
            c = cands[r["gold_sql"]]
            assert c.mistakes, r["template"]
            for m in c.mistakes:
                assert hc.caught(m, c.sql, paths), (r["question"], m)
                planted += 1
    assert planted >= sum(len(rs) for rs in records.values())


def test_ids_templates_and_round_fields(records):
    for schema_id, rs in records.items():
        assert [r["question_id"] for r in rs] == [f"{schema_id}__r9a{i:03d}" for i in range(1, len(rs) + 1)]
        for r in rs:
            assert r["kind"] == "answerable" and r["round"] == 0 and r["twin_question_id"] is None
            assert r["shape"] in qs.SHAPES
            assert r["template"].startswith(f"{r['shape']}/r9_"), r["template"]
            assert r9.family(r) in r9.POOLS
            assert r["difficulty"] in ("easy", "medium", "hard")
            assert r["question"].endswith(("?", ".")) and "SELECT" not in r["question"]
            assert "(%)" not in r["question"], r["question"]
            assert min(r["gold_row_counts"]) > 0
        assert len({r["gold_sql"] for r in rs}) == len({r["question"] for r in rs}) == len(rs)


def test_most_pools_yield_on_4_designs(records):
    pools = Counter(r9.family(r) for rs in records.values() for r in rs)
    assert len(pools) >= 8, pools


def test_same_seed_same_records_and_another_seed_differs(designs, records):
    schema, paths = designs[0]
    assert r9.generate(schema, paths)[0] == records[schema["schema_id"]]
    assert r9.generate(schema, paths, seed=1)[0] != records[schema["schema_id"]]


def test_excluded_sql_and_questions_are_skipped(designs, records):
    schema, paths = designs[0]
    first = records[schema["schema_id"]]
    sqls, texts = {first[0]["gold_sql"]}, {first[1]["question"]}
    again, _ = r9.generate(schema, paths, exclude_sql=sqls, exclude_questions=texts)
    assert again and not {r["gold_sql"] for r in again} & sqls and not {r["question"] for r in again} & texts


def test_numbers_stay_below_the_declines_ids(designs, monkeypatch):
    """r9_declines.py numbers from 501, so this module caps its own numbers at MAX_NUMBER."""
    assert r9.MAX_NUMBER == 500
    schema, paths = designs[1]
    monkeypatch.setattr(r9, "MAX_NUMBER", 3)
    rs, _ = r9.generate(schema, paths, target=10)
    assert len(rs) == 3


def test_extra_copy_ok_holds_on_copies_1_to_5(designs, records):
    seen = 0
    for schema, paths in designs:
        for r in records[schema["schema_id"]]:
            assert all(r9.extra_copy_ok(r, p) for p in paths), r["gold_sql"]
            seen += r["template"].endswith("/r9_nth_highest")
    assert seen


def test_prior_texts_reads_every_file_that_exists(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text('{"question": "Q1", "gold_sql": "SELECT 1"}\n\n{"question": "Q2", "gold_sql": null}\n')
    b.write_text('{"question": "Q3", "gold_sql": "SELECT 3"}\n')
    texts, sqls = r9.prior_texts((a, b, tmp_path / "missing.jsonl"))
    assert texts == {"Q1", "Q2", "Q3"} and sqls == {"SELECT 1", "SELECT 3"}


# ---------------------------------------------------------------- a hand-built database, one check per family


def _date(name, lo, hi):
    return {"name": name, "type": "date", "role": "date", "min": lo, "max": hi}


TINY = {
    "schema_id": "test__shops__01",
    "family": "test",
    "topic": "shops",
    "tables": [
        {
            "name": "regions",
            "primary_key": "region_id",
            "columns": [
                {"name": "region_id", "type": "integer", "role": "id"},
                {"name": "name", "type": "text", "role": "entity_name", "kind": "region"},
                {"name": "climate", "type": "text", "role": "category", "values": ["dry", "wet"]},
            ],
        },
        {
            "name": "stores",
            "primary_key": "store_id",
            "columns": [
                {"name": "store_id", "type": "integer", "role": "id"},
                {
                    "name": "region_id",
                    "type": "integer",
                    "role": "fk",
                    "references": {"table": "regions", "column": "region_id"},
                },
                {"name": "name", "type": "text", "role": "entity_name", "kind": "store"},
                {"name": "city", "type": "text", "role": "category", "values": ["Austin", "Boston", "Denver"]},
                {"name": "revenue", "type": "real", "role": "number", "min": 0, "max": 1000},
                {"name": "is_open", "type": "integer", "role": "flag"},
            ],
        },
        {
            "name": "orders",
            "primary_key": "order_id",
            "columns": [
                {"name": "order_id", "type": "integer", "role": "id"},
                {
                    "name": "store_id",
                    "type": "integer",
                    "role": "fk",
                    "references": {"table": "stores", "column": "store_id"},
                },
                {"name": "status", "type": "text", "role": "category", "values": ["late", "done"]},
                {"name": "amount", "type": "real", "role": "number", "min": 1, "max": 500},
                _date("order_date", "2019-01-01", "2022-12-31"),
                _date("ship_date", "2019-01-05", "2023-06-30"),
            ],
        },
    ],
}
PK = {"regions": "region_id", "stores": "store_id", "orders": "order_id"}
PARENT = {"orders": ("stores", "store_id"), "stores": ("regions", "region_id")}
NAME = {"regions": "name", "stores": "name"}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """One database: 4 regions, 14 stores (store 14 has no orders), 60 orders, no ties in any number."""
    path = tmp_path_factory.mktemp("tiny") / "copy_1.sqlite"
    rng = random.Random(0)
    con = sqlite3.connect(path)
    con.executescript(gen.to_sql(TINY))
    con.executemany(
        "INSERT INTO regions VALUES (?, ?, ?)", [(i, f"region {i}", ["dry", "wet"][i % 2]) for i in (1, 2, 3, 4)]
    )
    revenues = rng.sample(range(1, 1000), 14)
    stores = [
        (i, 1 + i % 4, f"store {i}", ["Austin", "Boston", "Denver"][i % 3], float(revenues[i - 1]), i % 2)
        for i in range(1, 15)
    ]
    con.executemany("INSERT INTO stores VALUES (?, ?, ?, ?, ?, ?)", stores)
    amounts = rng.sample(range(1, 500), 60)
    start = datetime.date(2019, 1, 1).toordinal()
    orders = []
    for i in range(1, 61):
        placed = datetime.date.fromordinal(start + rng.randrange(4 * 365))
        shipped = placed + datetime.timedelta(days=rng.randrange(-40, 400))  # a few ship before they are placed
        status = ["late", "done"][i % 3 == 0]
        orders.append((i, 1 + i % 13, status, float(amounts[i - 1]), placed.isoformat(), shipped.isoformat()))
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)
    con.commit()
    con.close()
    return path


def _rows(path, sql):
    con = sqlite3.connect(path)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _matching(path, table, cond):
    """The ids of the rows of one table that pass a condition, read by a plain filter."""
    return {r[0] for r in _rows(path, f"SELECT {PK[table]} FROM {table} WHERE {cond}")}


@pytest.fixture(scope="module")
def data(tiny):
    """Every table as a dict of row dicts, by primary key."""
    con = sqlite3.connect(tiny)
    con.row_factory = sqlite3.Row
    try:
        return {t: {r[PK[t]]: dict(r) for r in con.execute(f"SELECT * FROM {t}")} for t in PK}
    finally:
        con.close()


def _tiny_cands(builder, versions: int = 6):
    d = r9.design(TINY)
    out = []
    for k in range(versions):
        out += builder(d, random.Random(f"tiny:{k}"))
    return out


def _same(a, b):
    def norm(rows):
        return Counter(tuple(round(v, 6) if isinstance(v, float) else v for v in row) for row in rows)

    return norm(a) == norm(b)


def _differs(path, mistake, expected):
    """True if a planted mistake gives another answer on the tiny database. One small database can match a
    mistake by chance (a cutoff no row passes); hard_common.check catches those on the 5 real copies."""
    return not _same(_rows(path, mistake), expected)


AGGS = {"MAX": max, "MIN": min, "SUM": sum, "AVG": lambda xs: sum(xs) / len(xs)}


def test_tiny_avg_of_counts(tiny, data):
    seen = Counter()
    for c in _tiny_cands(r9._avg_of_counts):
        parent, fk = PARENT[c.table]
        ids = _matching(tiny, c.table, c.conditions[0]) if c.conditions else set(data[c.table])
        per = {p: 0 for p in data[parent]}  # every parent, those with no matching child at 0
        for i in ids:
            per[data[c.table][i][fk]] += 1
        if "grp" in c.sql:
            col = c.columns[0][1]
            groups = defaultdict(list)
            for p, n in per.items():
                groups[data[parent][p][col]].append(n)
            expected = [(g, sum(ns) / len(ns)) for g, ns in groups.items()]
        else:
            expected = [(sum(per.values()) / len(per),)]
        assert _same(_rows(tiny, c.sql), expected), c.sql
        if c.table == "orders":  # store 14 has no orders, so every mistake shows
            assert all(_differs(tiny, m, expected) for m in c.mistakes), c.sql
        seen["grp" in c.sql, bool(c.conditions)] += 1
    assert len(seen) == 3


def test_tiny_share(tiny, data):
    seen, shown = Counter(), Counter()
    for c in _tiny_cands(r9._share):
        scale = 1.0 if re.search(r"\b1\.0 \*", c.sql) else 100.0
        if c.shape == "aggregate":
            expected = [(scale * len(_matching(tiny, c.table, c.conditions[0])) / len(data[c.table]),)]
        elif c.shape == "group_by":
            col = c.columns[0][1]
            cond = re.search(r"CASE WHEN (.+) THEN 1", c.sql).group(1)
            hits = _matching(tiny, c.table, cond)
            groups = defaultdict(list)
            for i, row in data[c.table].items():
                groups[row[col]].append(i in hits)
            expected = [(g, scale * sum(xs) / len(xs)) for g, xs in groups.items()]
        else:  # parents with a matching child, out of every parent
            child = "orders" if "FROM orders WHERE" in c.sql else "stores"
            fk = PARENT[child][1]
            having = {data[child][i][fk] for i in _matching(tiny, child, c.conditions[1])}
            expected = [(scale * len(having) / len(data[c.table]),)]
        assert _same(_rows(tiny, c.sql), expected), c.sql
        if not qs._trivial(expected):  # the keep rules drop a share of 0 or a count that finds nothing
            shown.update(_differs(tiny, m, expected) for m in c.mistakes)
        seen[c.shape] += 1
    assert set(seen) == {"aggregate", "group_by", "subquery"}
    assert shown[True] >= 3 * shown[False], shown  # most mistakes show even on 1 small database


def test_tiny_by_year_and_month(tiny, data):
    seen, shown = Counter(), Counter()
    for c in _tiny_cands(r9._by_period):
        col = re.search(r"strftime\('%Y(?:-%m)?', (\w+)\)", c.sql).group(1)
        width = 7 if c.template == "r9_by_month" else 4
        window = re.search(r"BETWEEN '([\d-]+)' AND '([\d-]+)'", c.sql)
        conds = [x for x in c.conditions if "BETWEEN" not in x]
        ids = _matching(tiny, c.table, conds[0]) if conds else set(data[c.table])
        groups = defaultdict(list)
        for i in ids:
            row = data[c.table][i]
            if window and not window.group(1) <= row[col] <= window.group(2):
                continue
            m = re.search(r"(SUM|AVG|MIN|MAX)\((\w+)\)", c.sql)
            groups[row[col][:width]].append(row[m.group(2)] if m else 1)
        agg = AGGS[m.group(1)] if (m := re.search(r"(SUM|AVG|MIN|MAX)\(", c.sql)) else len
        expected = [(k, agg(xs)) for k, xs in groups.items()]
        assert _same(_rows(tiny, c.sql), expected), c.sql
        if not qs._trivial(expected):  # the keep rules drop a share of 0 or a count that finds nothing
            shown.update(_differs(tiny, m, expected) for m in c.mistakes)
        assert ("'YYYY-MM' text" if width == 7 else "4-digit text") in c.question
        seen[c.template] += 1
    assert seen["r9_by_year"] and seen["r9_by_month"]
    assert shown[True] >= 3 * shown[False], shown  # most mistakes show even on 1 small database


def test_tiny_days_between(tiny, data):
    seen, shown = Counter(), Counter()
    for c in _tiny_cands(r9._days_between):
        later, earlier = re.search(r"julianday\((\w+)\) - julianday\((\w+)\)", c.sql).groups()
        assert (later, earlier) == ("ship_date", "order_date"), c.sql  # the later-starting column comes second

        def gap(row, later=later, earlier=earlier):
            return (datetime.date.fromisoformat(row[later]) - datetime.date.fromisoformat(row[earlier])).days

        orders = data["orders"].values()
        if "AVG(" in c.sql and c.grouped:
            groups = defaultdict(list)
            for row in orders:
                groups[row["status"]].append(gap(row))
            expected = [(g, sum(xs) / len(xs)) for g, xs in groups.items()]
        elif "AVG(" in c.sql:
            expected = [(sum(gap(r) for r in orders) / len(orders),)]
        else:
            n = int(re.search(r"> (\d+)$", c.sql).group(1))
            expected = [(sum(gap(r) > n for r in orders),)]
        assert _same(_rows(tiny, c.sql), expected), c.sql
        if not qs._trivial(expected):  # the keep rules drop a share of 0 or a count that finds nothing
            shown.update(_differs(tiny, m, expected) for m in c.mistakes)
        assert re.search(r"\bafter\b|\bfrom the\b", c.question) and " between " not in c.question, c.question
        seen["AVG(" in c.sql, c.grouped] += 1
    assert len(seen) == 3
    assert shown[True] >= 3 * shown[False], shown  # most mistakes show even on 1 small database


def test_tiny_both_and_neither(tiny, data):
    seen = Counter()
    for c in _tiny_cands(r9._both_neither):
        child = "orders" if "FROM orders WHERE" in c.sql else "stores"
        fk = PARENT[child][1]
        x, y = c.conditions[2], c.conditions[3]
        with_x = {data[child][i][fk] for i in _matching(tiny, child, x)}
        with_y = {data[child][i][fk] for i in _matching(tiny, child, y)}
        if c.template == "r9_both":
            keep = with_x & with_y
        else:
            keep = set(data[c.table]) - with_x - with_y
            assert re.search(r"including any [\w ]+ with no [\w ]+ at all", c.question), c.question
        expected = [(data[c.table][p][NAME[c.table]],) for p in keep]
        assert _same(_rows(tiny, c.sql), expected), c.sql
        seen[c.template] += 1
    assert seen["r9_both"] and seen["r9_neither"]


def test_tiny_above_group_avg(tiny, data):
    seen, shown = Counter(), Counter()
    for c in _tiny_cands(r9._above_group_avg):
        table = c.table
        num = c.columns[-1][1]
        key = re.search(rf"WHERE {r9.PEER}\.(\w+) = ", c.sql).group(1)
        op = ">" if f".{num} > (" in c.sql else "<"
        groups = defaultdict(list)
        for row in data[table].values():
            groups[row[key]].append(row[num])
        avg = {k: sum(xs) / len(xs) for k, xs in groups.items()}
        rows = [r for r in data[table].values() if (r[num] > avg[r[key]] if op == ">" else r[num] < avg[r[key]])]
        if c.sql.startswith("SELECT COUNT(*)"):
            expected = [(len(rows),)]
        else:
            expected = [(r[NAME[table]],) for r in rows]
        assert _same(_rows(tiny, c.sql), expected), c.sql
        if not qs._trivial(expected):  # the keep rules drop a share of 0 or a count that finds nothing
            shown.update(_differs(tiny, m, expected) for m in c.mistakes)
        seen[key] += 1
    assert len(seen) >= 2  # by a category column and by a parent
    assert shown[True] >= 3 * shown[False], shown  # most mistakes show even on 1 small database


def test_tiny_nth_highest(tiny, data):
    seen = Counter()
    for c in _tiny_cands(r9._nth_highest):
        num = c.columns[-1][1]
        if " OFFSET " in c.sql and " WHERE " not in c.sql:
            desc = " DESC " in c.sql
            k = int(c.sql.rsplit(" ", 1)[1])
            ranked = sorted(data[c.table].values(), key=lambda r: r[num], reverse=desc)
            expected = [(ranked[k][NAME[c.table]],)]
            seen["overall"] += 1
        else:
            desc = f"{r9.PEER}.{num} > " in c.sql
            key = re.search(rf"WHERE {r9.PEER}\.(\w+) = ", c.sql).group(1)
            groups = defaultdict(list)
            for row in data[c.table].values():
                groups[row[key]].append(row)
            expected = []
            for k, rows in groups.items():
                if len(rows) < 2:
                    continue
                second = sorted(rows, key=lambda r: r[num], reverse=desc)[1]
                if c.joins:  # the parent's name, then the child's
                    parent, fk = PARENT[c.table]
                    expected.append((data[parent][k][NAME[parent]], second[NAME[c.table]]))
                else:
                    expected.append((k, second[NAME[c.table]]))
            seen["per group"] += 1
        assert _same(_rows(tiny, c.sql), expected), c.sql
        assert all(_differs(tiny, m, expected) for m in c.mistakes), c.sql
    assert seen["overall"] and seen["per group"]


def test_tiny_count_distinct(tiny, data):
    seen = 0
    for c in _tiny_cands(r9._count_distinct):
        parent, fk = PARENT[c.table]
        kids = _matching(tiny, c.table, c.conditions[0])
        if len(c.conditions) == 2:  # different parents that pass their own condition and have a matching child
            ok = _matching(tiny, parent, c.conditions[1])
            expected = [(len({data[c.table][i][fk] for i in kids} & ok),)]
        else:  # different values of a parent's category among the parents of matching children
            col = c.columns[0][1]
            expected = [(len({data[parent][data[c.table][i][fk]][col] for i in kids}),)]
        assert _same(_rows(tiny, c.sql), expected), c.sql
        seen += 1
    assert seen


# ---------------------------------------------------------------- grading copies and wording


def test_extra_copy_ok_finds_ties_at_the_ranks_a_question_names(tmp_path):
    d = r9.design(TINY)
    cands = r9._nth_highest(d, random.Random(0))
    overall = next(c for c in cands if " OFFSET " in c.sql and " WHERE " not in c.sql and c.table == "stores")
    per_city = next(c for c in cands if " WHERE " in c.sql and c.table == "stores")
    paths = []
    for tie in (False, True):
        path = tmp_path / f"copy_{int(tie)}.sqlite"
        con = sqlite3.connect(path)
        con.executescript(gen.to_sql(TINY))
        con.execute("INSERT INTO regions VALUES (1, 'region 1', 'dry')")
        revenue = [50.0, 40.0, 30.0, 20.0, 10.0, 5.0] if not tie else [50.0, 50.0, 50.0, 50.0, 50.0, 50.0]
        rows = [(i + 1, 1, f"store {i + 1}", "Austin", v, 1) for i, v in enumerate(revenue)]
        con.executemany("INSERT INTO stores VALUES (?, ?, ?, ?, ?, ?)", rows)
        con.commit()
        con.close()
        paths.append(path)
    for c in (overall, per_city):
        record = {"question_id": "x", "template": f"{c.shape}/{c.template}", "gold_sql": c.sql}
        assert r9.extra_copy_ok(record, paths[0]) and not r9.extra_copy_ok(record, paths[1]), c.sql
    assert r9.extra_copy_ok({"template": "subquery/r9_both", "gold_sql": "SELECT 1"}, paths[1])


def test_wording_fixes():
    assert r9.tidy("whose defect rate (%) is above 5?") == "whose defect rate is above 5%?"
    assert r9.tidy("with a defect rate (%) under 12.5.") == "with a defect rate under 12.5%."
    assert r9.tidy("the second highest gross return (%)?") == "the second highest gross return?"
    assert r9.tidy("a short review time (under 1 hours)?") == "a short review time (under 1 hour)?"
