"""The round-1 answerable generator (plan step 7.3) keeps every round-0 rule and catches every planted mistake.

The tests build their own filled copies with the real design builder and filler, so they never read
data/instances, which git ignores. A small hand-built database then checks each family's gold query against an
answer I compute in Python from the same rows, without the query's own construct (EXISTS, a correlated
subquery, HAVING), so a gold query that misreads its question fails here.
"""

import random
import re
import sqlite3
from collections import Counter, defaultdict

import pytest

from data.generator import fill
from data.generator import hard_answerable as ha
from data.generator import hard_common as hc
from data.generator import questions as qs
from data.generator import schemas as gen
from data.generator.copies import run_on_copies

DESIGNS = 4


@pytest.fixture(scope="module")
def designs(tmp_path_factory):
    """4 real designs with 5 copies each, every one with a 2-step join chain so every family can yield."""
    root = tmp_path_factory.mktemp("r1_designs")
    picked, families = [], set()
    for s in gen.generate(per_topic=1, seed=0):
        d = qs._Design(s)
        chain = any(up.child is lo.parent for lo in d.links for up in d.links)
        if chain and s["family"] not in families:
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
    return {s["schema_id"]: ha.generate(s, paths)[0] for s, paths in designs}


def _candidates(schema: dict, seed: int = 0) -> dict[str, hc.HardCand]:
    """Every candidate the builders wrote for a design, by gold SQL."""
    slots = ha._slots(ha.design(schema), schema["schema_id"], seed)
    return {c.sql: c for pool in slots.values() for slot in pool for item in slot for c in item}


def test_every_record_passes_the_keep_rules_again(designs, records):
    for schema, paths in designs:
        tables = {t.name: t for t in ha.design(schema).tables}
        cands, unique = _candidates(schema), {}
        rs = records[schema["schema_id"]]
        assert len(rs) == ha.DEFAULT_TARGET, schema["schema_id"]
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
        assert [r["question_id"] for r in rs] == [f"{schema_id}__r1a{i:03d}" for i in range(1, len(rs) + 1)]
        for r in rs:
            assert r["kind"] == "answerable" and r["round"] == 1
            assert r["shape"] in qs.SHAPES
            assert r["template"].startswith(f"{r['shape']}/r1_"), r["template"]
            assert r["template"].split("/", 1)[1] in ha.FAMILY_OF_TEMPLATE
            assert r["difficulty"] in ("easy", "medium", "hard")
            assert r["question"].endswith(("?", ".")) and "SELECT" not in r["question"]
            assert min(r["gold_row_counts"]) > 0
        assert len({r["gold_sql"] for r in rs}) == len({r["question"] for r in rs}) == len(rs)


def test_twins_are_linked_both_ways_and_adjacent(records):
    pairs = 0
    for rs in records.values():
        by_id = {r["question_id"]: r for r in rs}
        for i, r in enumerate(rs):
            twin = r["twin_question_id"]
            pattern = r["template"].split("/", 1)[1]
            if twin is None:
                assert pattern not in ("r1_twin_count", "r1_twin_which")
                continue
            assert by_id[twin]["twin_question_id"] == r["question_id"]
            if pattern == "r1_twin_count":
                pairs += 1
                which = rs[i + 1]
                assert which["question_id"] == twin and which["template"].endswith("/r1_twin_which")
    assert pairs >= 1


def test_every_family_yields_somewhere(records):
    families = Counter(ha.family(r) for rs in records.values() for r in rs)
    assert set(families) == set(ha.POOLS), families


def test_same_seed_same_records_and_another_seed_differs(designs, records):
    schema, paths = designs[0]
    assert ha.generate(schema, paths)[0] == records[schema["schema_id"]]
    assert ha.generate(schema, paths, seed=1)[0] != records[schema["schema_id"]]


def test_excluded_sql_and_questions_are_skipped(designs, records):
    schema, paths = designs[0]
    first = records[schema["schema_id"]]
    sqls, texts = {first[0]["gold_sql"]}, {first[1]["question"]}
    again, _ = ha.generate(schema, paths, exclude_sql=sqls, exclude_questions=texts)
    assert again and not {r["gold_sql"] for r in again} & sqls and not {r["question"] for r in again} & texts


@pytest.mark.parametrize("target", [1, 3, 5])
def test_target_is_kept_and_twins_never_split(designs, target):
    schema, paths = designs[1]
    rs, outcomes = ha.generate(schema, paths, target=target)
    assert len(rs) <= target and outcomes["ok"] >= len(rs)
    ids = {r["question_id"] for r in rs}
    assert all(r["twin_question_id"] in ids for r in rs if r["twin_question_id"])


# ---------------------------------------------------------------- a hand-built database, one check per family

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
            ],
        },
    ],
}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """One database: 4 regions, 14 stores (store 14 has no orders), 60 orders, no ties in any value."""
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
    orders = [(i, 1 + i % 13, ["late", "done"][i % 3 == 0], float(amounts[i - 1])) for i in range(1, 61)]
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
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
    pk = {"regions": "region_id", "stores": "store_id", "orders": "order_id"}[table]
    return {r[0] for r in _rows(path, f"SELECT {pk} FROM {table} WHERE {cond}")}


@pytest.fixture(scope="module")
def tiny_data(tiny):
    return {
        "regions": {r[0]: r for r in _rows(tiny, "SELECT * FROM regions")},
        "stores": {r[0]: r for r in _rows(tiny, "SELECT * FROM stores")},
        "orders": {r[0]: r for r in _rows(tiny, "SELECT * FROM orders")},
    }


def _tiny_cands(builder):
    d = ha.design(TINY)
    out = []
    for k in range(4):
        out += ha._items(builder, d, random.Random(f"tiny:{k}"))
    return out


def _same(a, b):
    return Counter(map(tuple, a)) == Counter(map(tuple, b))


AGGS = {"MAX": max, "MIN": min, "SUM": sum, "AVG": lambda xs: sum(xs) / len(xs)}


def test_tiny_top1_per_group(tiny, tiny_data):
    seen = Counter()
    stores = tiny_data["stores"].values()
    for (c,) in _tiny_cands(ha._top1_per_group):
        pick = max if "MAX(" in c.sql else min
        groups = defaultdict(list)
        if " JOIN " in c.sql:  # the top store under each region, by revenue
            for s in stores:
                groups[tiny_data["regions"][s[1]][1]].append(s)
        else:  # the top store in each city
            for s in stores:
                groups[s[3]].append(s)
        expected = [(key, pick(rows, key=lambda s: s[4])[2]) for key, rows in groups.items()]
        assert _same(_rows(tiny, c.sql), expected), c.sql
        assert all(not _same(_rows(tiny, m), expected) for m in c.mistakes)
        seen[" JOIN " in c.sql] += 1
    assert seen[True] and seen[False]


def test_tiny_group_by_parent(tiny, tiny_data):
    seen = 0
    for (c,) in _tiny_cands(ha._group_by_parent):
        child, (parent, parent_col) = c.table, c.columns[0]
        col = {"climate": 2, "city": 3}[parent_col]
        group_of = {i: tiny_data[parent][row[1]][col] for i, row in tiny_data[child].items()}  # fk is column 1
        if c.conditions:  # a count of the matching child rows per group
            expected = list(Counter(group_of[i] for i in _matching(tiny, child, c.conditions[0])).items())
        else:  # an aggregate of the child's number per group
            agg = c.sql.split(", ", 1)[1].split("(", 1)[0]
            num = {"stores": 4, "orders": 3}[child]
            values = defaultdict(list)
            for i, row in tiny_data[child].items():
                values[group_of[i]].append(row[num])
            expected = [(g, AGGS[agg](xs)) for g, xs in values.items()]
        got = [(g, round(v, 6)) for g, v in _rows(tiny, c.sql)]
        assert _same(got, [(g, round(v, 6)) for g, v in expected]), c.sql
        seen += 1
    assert seen


def test_tiny_exists_and_not_exists(tiny, tiny_data):
    seen = Counter()
    for (c,) in _tiny_cands(ha._exists):
        child = "orders" if "FROM orders WHERE" in c.sql else "stores"
        parent = c.table
        cond = c.conditions[1]
        having = {tiny_data[child][i][1] for i in _matching(tiny, child, cond)}
        names = {pk: row[1] if parent == "regions" else row[2] for pk, row in tiny_data[parent].items()}
        if c.template == "r1_exists":
            expected = [(names[pk],) for pk in names if pk in having]
        else:
            expected = [(names[pk],) for pk in names if pk not in having]
        assert _same(_rows(tiny, c.sql), expected), c.sql
        seen[c.template] += 1
    assert seen["r1_exists"] and seen["r1_not_exists"]


def test_tiny_where_and_having(tiny, tiny_data):
    seen = 0
    for (c,) in _tiny_cands(ha._where_and_having):
        if not c.sql.endswith(tuple(f"COUNT(*) > {k}" for k in range(30))):
            continue
        k = int(c.sql.rsplit(" ", 1)[1])
        child = c.sql.split(" FROM ", 1)[1].split(" ", 1)[0]
        ids = _matching(tiny, child, c.conditions[0])
        if " JOIN " in c.sql:  # parents with more than k matching children; the fk is column 1
            per = Counter(tiny_data[child][i][1] for i in ids)
            name = {"regions": 1, "stores": 2}[c.table]
            expected = [(tiny_data[c.table][s][name],) for s, n in per.items() if n > k]
        else:
            col = c.columns[0][1]
            idx = {"stores": {"city": 3}, "orders": {"status": 2}, "regions": {"climate": 2}}[c.table][col]
            per = Counter(tiny_data[c.table][i][idx] for i in ids)
            expected = [(v,) for v, n in per.items() if n > k]
        assert _same(_rows(tiny, c.sql), expected), c.sql
        seen += 1
    assert seen


def test_tiny_two_step_join(tiny, tiny_data):
    seen = 0
    for (c,) in _tiny_cands(ha._two_step_join):
        region_of_order = {o: tiny_data["stores"][row[1]][1] for o, row in tiny_data["orders"].items()}
        if c.sql.startswith("SELECT regions.climate"):
            expected = Counter(tiny_data["regions"][r][2] for r in region_of_order.values())
        elif c.sql.startswith("SELECT regions.name"):
            expected = Counter(tiny_data["regions"][r][1] for r in region_of_order.values())
        else:
            g, p = _matching(tiny, "orders", c.conditions[0]), _matching(tiny, "regions", c.conditions[1])
            assert _rows(tiny, c.sql) == [(sum(1 for o in g if region_of_order[o] in p),)], c.sql
            seen += 1
            continue
        assert _same(_rows(tiny, c.sql), list(expected.items())), c.sql
        seen += 1
    assert seen


def test_tiny_count_which_twins(tiny):
    seen = 0
    for count, which in _tiny_cands(ha._count_which_twins):
        assert (count.template, which.template) == ("r1_twin_count", "r1_twin_which")
        assert count.conditions == which.conditions
        assert _rows(tiny, count.sql) == [(len(_rows(tiny, which.sql)),)]
        assert which.sql in count.mistakes and count.sql in which.mistakes
        seen += 1
    assert seen


# ---------------------------------------------------------------- fixes from the hand review of the full build


def _table(name, pk, *columns):
    return {"name": name, "primary_key": pk, "columns": [{"name": pk, "type": "integer", "role": "id"}, *columns]}


def _fk(name, table):
    return {"name": name, "type": "integer", "role": "fk", "references": {"table": table, "column": name}}


TWO_ROUTES = {
    "schema_id": "test__social__01",
    "family": "test",
    "topic": "social",
    "tables": [
        _table(
            "users",
            "user_id",
            {"name": "handle", "type": "text", "role": "entity_name", "kind": "user"},
            {"name": "country", "type": "text", "role": "category", "values": ["US", "FR"]},
        ),
        _table(
            "posts",
            "post_id",
            _fk("user_id", "users"),
            {"name": "title", "type": "text", "role": "entity_name", "kind": "post"},
            {"name": "likes", "type": "integer", "role": "number", "min": 0, "max": 1000},
        ),
        _table(
            "moderation_reports",
            "report_id",
            _fk("post_id", "posts"),
            {**_fk("reporter_id", "users"), "references": {"table": "users", "column": "user_id"}},
            {"name": "reason", "type": "text", "role": "category", "values": ["spam", "abuse"]},
            {"name": "review_hours", "type": "real", "role": "number", "min": 0, "max": 48},
        ),
    ],
}


def test_a_child_with_2_routes_to_a_parent_is_never_paired_with_it():
    """moderation_reports reaches users as the reporter and as the post's author, so "users with a report" has
    2 readings; no family may ask it, while posts -> users (1 route) still yields."""
    d = ha.design(TWO_ROUTES)
    t = {x.name: x for x in d.tables}
    assert ha._routes(d, t["moderation_reports"], t["users"]) == 2
    assert ha._routes(d, t["posts"], t["users"]) == 1
    pairs = {(link.child.name, link.parent.name) for link in ha._links(d)}
    assert ("moderation_reports", "users") not in pairs and ("posts", "users") in pairs
    users_from_reports = 0
    for k in range(4):
        rng = random.Random(f"routes:{k}")
        for builder in ha.FAMILIES.values():
            for item in ha._items(builder, d, rng):
                for c in item:
                    users_from_reports += "moderation_reports" in c.sql and "users" in c.sql
    assert users_from_reports == 0


def test_extra_copy_ok_finds_a_tie_at_the_top_of_a_group(tmp_path):
    d = ha.design(TINY)
    (c,) = next(x for x in ha._items(ha._top1_per_group, d, random.Random(0)) if " JOIN " not in x[0].sql)
    record = {"question_id": "x", "template": f"{c.shape}/{c.template}", "gold_sql": c.sql}
    paths = []
    for tie in (False, True):
        path = tmp_path / f"copy_{int(tie)}.sqlite"
        con = sqlite3.connect(path)
        con.executescript(gen.to_sql(TINY))
        con.execute("INSERT INTO regions VALUES (1, 'region 1', 'dry')")
        rows = [(1, 1, "store 1", "Austin", 10.0, 1), (2, 1, "store 2", "Austin", 20.0 if not tie else 10.0, 0)]
        rows += [(3, 1, "store 3", "Boston", 5.0, 1), (4, 1, "store 4", "Denver", 7.0, 1)]
        con.executemany("INSERT INTO stores VALUES (?, ?, ?, ?, ?, ?)", rows)
        con.commit()
        con.close()
        paths.append(path)
    # 2 Austin stores at 10 tie at the top whether the gold takes the highest or the lowest.
    assert ha.extra_copy_ok(record, paths[0]) and not ha.extra_copy_ok(record, paths[1])
    assert ha.extra_copy_ok({"template": "join/r1_two_step_join", "gold_sql": "SELECT 1"}, paths[1])


def test_extra_copy_ok_holds_on_copies_1_to_5_for_every_kept_record(designs, records):
    for schema, paths in designs:
        for r in records[schema["schema_id"]]:
            assert all(ha.extra_copy_ok(r, p) for p in paths), r["gold_sql"]


def test_wording_fixes():
    assert ha.tidy("with a short time to review (under 1 hours)?") == "with a short time to review (under 1 hour)?"
    assert ha.tidy("over 21 hours, or 1.1 hours, or 1,000 hours") == "over 21 hours, or 1.1 hours, or 1,000 hours"
    diag = {
        **TINY,
        "tables": [_table("diagnoses", "diagnosis_id", {"name": "severe", "type": "integer", "role": "flag"})],
    }
    assert ha.design(diag).tables[0].sing == "diagnosis"
    pets = _table("renters", "renter_id", {"name": "has_pets", "type": "integer", "role": "flag"})
    t = next(x for x in ha.design({**TINY, "tables": [pets]}).tables)
    (cond,) = ha._conds(t, random.Random(0))
    assert "the pets flag" in cond.has and "has pets" not in cond.has + cond.whose
    assert "AVG" not in ha._aggs({"name": "avg_lead_time_days", "type": "real", "role": "number"})
    assert "AVG" in ha._aggs({"name": "lead_time_days", "type": "real", "role": "number"})


def test_no_clumsy_join_wording(records):
    for rs in records.values():
        for r in rs:
            text = r["question"]
            assert "skipping any" not in text and "mean of the average" not in text, text
            assert not re.search(r"\bof our .* are there for each\b", text), text


def test_every_not_exists_question_says_parents_with_no_children_count():
    """NOT EXISTS keeps parents with no children at all; every phrasing must say so, or leaving them out reads right."""
    d = ha.design(TINY)
    seen = 0
    for k in range(40):
        for (c,) in ha._items(ha._exists, d, random.Random(f"clause:{k}")):
            if c.template == "r1_not_exists":
                assert re.search(r"(including any|counting) \w+ (with|that have) no \w+ at all", c.question), c.question
                seen += 1
    assert seen >= 40
    for count, which in _tiny_cands(ha._count_which_twins):
        assert "NOT EXISTS" not in count.sql + which.sql  # twins only ask the EXISTS reading
