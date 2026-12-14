"""The answerable-question generator (plan step 1.4) keeps every rule the README sets for a record.

The tests build their own filled copies: a few generated designs plus one small
hand-written design, each filled 5 times with random rows that keep the README's
guarantees. They never read data/instances, which git ignores.
"""

import datetime
import json
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path

import pytest

from data.generator import questions as qg
from data.generator import schemas as gen
from data.generator.copies import copy_paths, run_on_copies

RECORD_FIELDS = [
    "question_id",
    "schema_id",
    "family",
    "topic",
    "kind",
    "question",
    "gold_sql",
    "shape",
    "template",
    "difficulty",
    "columns_used",
    "hidden_columns",
    "decline_subtype",
    "decline_reason",
    "source_question_id",
    "gold_row_counts",
]
FIRST = ["Ava", "Liam", "Mei", "Omar", "Priya", "Lucas", "Hana", "Noah"]
LAST = ["Garcia", "Santos", "Petrov", "Nguyen", "Okafor", "Smith", "Kim", "Rossi"]


def _values(col: dict, n: int, parent_rows: dict[str, int], rng: random.Random) -> list:
    role = col["role"]
    if role == "id":
        return list(range(1, n + 1))
    if role == "fk":
        return [rng.randint(1, parent_rows[col["references"]["table"]]) for _ in range(n)]
    if role == "category":
        out = list(col["values"]) + [rng.choice(col["values"]) for _ in range(n - len(col["values"]))]
        rng.shuffle(out)
        return out
    if role == "number":
        lo, hi = col["min"], col["max"]
        if col["type"] == "integer":
            return [rng.randint(int(lo), int(hi)) for _ in range(n)]
        return [round(rng.uniform(lo, hi), 2) for _ in range(n)]
    if role == "date":
        lo = datetime.date.fromisoformat(col["min"]).toordinal()
        hi = datetime.date.fromisoformat(col["max"]).toordinal()
        return [datetime.date.fromordinal(rng.randint(lo, hi)).isoformat() for _ in range(n)]
    if role == "flag":
        return [rng.randint(0, 1) for _ in range(n)]
    if role == "first_name":
        return [rng.choice(FIRST) for _ in range(n)]
    if role == "last_name":
        return [rng.choice(LAST) for _ in range(n)]
    return [f"{col.get('kind', 'item')} {i}" for i in range(1, n + 1)]  # entity_name, unique


def fill(schema: dict, folder: Path, seed: int = 0) -> list[Path]:
    """5 copies with 25-60 rows a table: every category value present, numbers and dates in range."""
    folder.mkdir(parents=True, exist_ok=True)
    for k, path in enumerate(copy_paths(folder), start=1):
        rng = random.Random(f"{seed}:{schema['schema_id']}:{k}")
        con = sqlite3.connect(path)
        con.executescript(gen.to_sql(schema))
        rows: dict[str, int] = {}
        for t in schema["tables"]:
            widest = max((len(c["values"]) for c in t["columns"] if c["role"] == "category"), default=0)
            n = max(rng.randint(25, 60), widest)
            columns = [_values(c, n, rows, rng) for c in t["columns"]]
            marks = ", ".join("?" for _ in t["columns"])
            con.executemany(f"INSERT INTO {t['name']} VALUES ({marks})", list(zip(*columns, strict=True)))
            rows[t["name"]] = n
        con.commit()
        con.close()
    return copy_paths(folder)


HOTELS = {
    "schema_id": "test__hotels__01",
    "family": "test",
    "topic": "hotels",
    "tables": [
        {
            "name": "hotels",
            "primary_key": "hotel_id",
            "columns": [
                {"name": "hotel_id", "type": "integer", "role": "id"},
                {"name": "name", "type": "text", "role": "entity_name", "kind": "hotel"},
                {"name": "city", "type": "text", "role": "category", "values": ["Austin", "Denver", "Boston"]},
                {"name": "stars", "type": "integer", "role": "number", "min": 1, "max": 5},
            ],
        },
        {
            "name": "bookings",
            "primary_key": "booking_id",
            "columns": [
                {"name": "booking_id", "type": "integer", "role": "id"},
                {
                    "name": "hotel_id",
                    "type": "integer",
                    "role": "fk",
                    "references": {"table": "hotels", "column": "hotel_id"},
                },
                {"name": "channel", "type": "text", "role": "category", "values": ["web", "phone", "agent"]},
                {"name": "total_cost", "type": "real", "role": "number", "min": 50, "max": 5000},
                {"name": "booked_date", "type": "date", "role": "date", "min": "2020-01-01", "max": "2024-12-31"},
            ],
        },
    ],
}


@pytest.fixture(scope="module")
def designs(tmp_path_factory):
    root = tmp_path_factory.mktemp("designs")
    schemas = gen.generate(families=["healthcare", "finance"], per_topic=1, seed=0)
    return [(s, fill(s, root / s["schema_id"])) for s in schemas]


@pytest.fixture(scope="module")
def records(designs):
    return {s["schema_id"]: qg.answerable_questions(s, paths) for s, paths in designs}


def _all(records):
    return [r for rs in records.values() for r in rs]


def test_record_format_matches_readme(designs, records):
    for schema, _ in designs:
        rs = records[schema["schema_id"]]
        assert rs, schema["schema_id"]
        for i, r in enumerate(rs, start=1):
            assert list(r) == RECORD_FIELDS
            assert r["question_id"] == f"{schema['schema_id']}__a{i:03d}"
            assert (r["schema_id"], r["family"], r["topic"]) == (schema["schema_id"], schema["family"], schema["topic"])
            assert r["kind"] == "answerable"
            assert r["shape"] in qg.SHAPES
            assert r["difficulty"] in ("easy", "medium", "hard")
            assert r["hidden_columns"] == []
            assert r["decline_subtype"] is r["decline_reason"] is r["source_question_id"] is None
            assert len(r["gold_row_counts"]) == 5 and min(r["gold_row_counts"]) > 0
            assert r["question"].endswith(("?", ".")) and "SELECT" not in r["question"]
            json.dumps(r)  # plain JSON


def test_twenty_per_design_and_every_shape_appears(records):
    assert all(len(rs) == qg.DEFAULT_TARGET for rs in records.values())
    shapes = Counter(r["shape"] for r in _all(records))
    assert set(shapes) == set(qg.SHAPES), shapes
    assert set(Counter(r["difficulty"] for r in _all(records))) == {"easy", "medium", "hard"}


def test_same_seed_same_records_and_another_seed_differs(designs, records):
    schema, paths = designs[0]
    assert qg.answerable_questions(schema, paths) == records[schema["schema_id"]]
    assert qg.answerable_questions(schema, paths, seed=1) != records[schema["schema_id"]]


def test_gold_queries_return_rows_on_every_copy(designs, records):
    for schema, paths in designs:
        for r in records[schema["schema_id"]]:
            results = run_on_copies(paths, r["gold_sql"])
            assert all(x.status == "ok" for x in results), (r["gold_sql"], results)
            assert [len(x.rows) for x in results] == r["gold_row_counts"]


def test_no_duplicate_sql_or_question_within_a_design(records):
    for rs in records.values():
        assert len({r["gold_sql"] for r in rs}) == len(rs)
        assert len({r["question"] for r in rs}) == len(rs)


def test_no_ties_in_order_limit_answers(designs, records):
    checked = 0
    for schema, paths in designs:
        for r in records[schema["schema_id"]]:
            m = re.search(r" ORDER BY (.+) (DESC|ASC) LIMIT (\d+)$", r["gold_sql"])
            if not m:
                continue
            sql, n = r["gold_sql"], int(m.group(3))
            tie_sql = f"SELECT {m.group(1)} {sql[sql.index(' FROM ') + 1 : sql.rindex(' LIMIT ')]} LIMIT {n + 1}"
            for x in run_on_copies(paths, tie_sql):
                values = [row[0] for row in x.rows]
                assert len(values) == len(set(values)), (r["gold_sql"], values)
            assert r["shape"] == "order_limit" and r["gold_row_counts"] == [n] * 5
            checked += 1
    assert checked


def test_a_tie_at_the_cutoff_is_rejected(tmp_path):
    paths = fill(HOTELS, tmp_path / "ties")
    for path in paths:  # give the top 2 hotels the same, highest stars
        con = sqlite3.connect(path)
        con.execute("UPDATE hotels SET stars = 4 WHERE stars = 5")
        con.execute("UPDATE hotels SET stars = 5 WHERE hotel_id IN (1, 2)")
        con.commit()
        con.close()
    design = qg._Design(HOTELS)
    tables = {t.name: t for t in design.tables}

    def top(n):
        sql = f"SELECT name FROM hotels ORDER BY stars DESC LIMIT {n}"
        tie = f"SELECT stars FROM hotels ORDER BY stars DESC LIMIT {n + 1}"
        return qg._Cand("order_limit", "top", "hotels", sql, "?", [], limit=n, tie_sql=tie)

    assert qg._validate(top(1), paths, tables, {}) is None  # 5, 5: tie at the cutoff
    assert qg._validate(top(2), paths, tables, {}) is None  # 5, 5, 4...: tie inside the top 2
    single = qg._Cand("aggregate", "agg", "bookings", "SELECT MAX(total_cost) FROM bookings", "?", [])
    assert qg._validate(single, paths, tables, {}) == [1] * 5


def test_columns_used_on_known_queries():
    design = qg._Design(HOTELS)
    joins = qg._join(design, random.Random(0))
    by_template = {c.template: c for c in joins}
    group = by_template["group_count"]
    assert group.sql == (
        "SELECT hotels.city, COUNT(*) FROM bookings JOIN hotels ON bookings.hotel_id = hotels.hotel_id "
        "GROUP BY hotels.city"
    )
    assert qg._record(HOTELS, 1, group, [3] * 5)["columns_used"] == [{"table": "hotels", "column": "city"}]
    agg = by_template["agg"]
    used = qg._record(HOTELS, 1, agg, [1] * 5)["columns_used"]
    assert used[0] == {"table": "bookings", "column": "total_cost"}
    assert used[1]["table"] == "hotels" and used[1]["column"] in ("city", "stars")
    assert {c.difficulty for c in joins if c.template == "group_count"} == {"hard"}
    assert {c.difficulty for c in joins if c.template == "count"} == {"medium"}


def test_columns_used_matches_the_columns_each_query_reads(designs, records):
    for schema, _ in designs:
        tables = {t["name"]: t for t in schema["tables"]}
        for r in records[schema["schema_id"]]:
            tokens = set(re.findall(r"[a-z_][a-z0-9_]*", re.sub(r"'[^']*'", "", r["gold_sql"])))
            read = {
                c["name"]
                for name, t in tables.items()
                if name in tokens
                for c in t["columns"]
                if c["role"] not in ("id", "fk") and c["name"] in tokens
            }
            assert {c["column"] for c in r["columns_used"]} == read, r["gold_sql"]
            assert all(c["table"] in tokens for c in r["columns_used"]), r["gold_sql"]


def test_literals_come_from_the_schema(designs, records):
    for schema, _ in designs:
        values = {v for t in schema["tables"] for c in t["columns"] for v in c.get("values") or []}
        for r in records[schema["schema_id"]]:
            for literal in re.findall(r"'([^']*)'", r["gold_sql"]):
                is_date_part = re.fullmatch(r"%Y|\d{4}(-\d{2}-\d{2})?", literal)
                assert is_date_part or literal in values, (literal, r["gold_sql"])


def test_plain_words():
    assert qg.words("land_area_km2") == "land area (square km)"
    assert qg.words("avg_weight_g") == "average weight (grams)"
    assert qg.words("dissolved_oxygen_mg_l") == "dissolved oxygen (mg/L)"
    assert qg.plural_words("facility type") == "facility types"
    assert qg.plural_words("status") == "statuses"
    assert qg.plural_words("category") == "categories"
    assert qg._nouns("facilities") == ("facility", "facilities", "facility")
    assert qg._nouns("staff") == ("staff member", "staff members", "staff")
    assert qg._nouns("inventory") == ("inventory record", "inventory records", "inventory")
    assert qg._some("page views") == "page views" and qg._some("capacity") == "a capacity"
    assert qg._is("number of tracks") == "is" and qg._is("vesting years") == "are"
    assert qg.fmt_number(1300000, {"name": "population"}) == "1,300,000"
    assert qg.fmt_number(1990, {"name": "founded_year"}) == "1990"
    assert qg.fmt_date("2021-03-01") == "March 1, 2021"


def test_plural_words_pluralizes_the_head_and_keeps_plurals():
    assert qg.plural_words("line of business") == "lines of business"
    assert qg.plural_words("level of care") == "levels of care"
    assert qg.plural_words("pet species") == "pet species"
    assert qg.plural_words("species") == "species"
    assert qg.plural_words("duties") == "duties"
    assert qg.plural_words("measures") == "measures"
    assert qg.plural_words("diagnosis") == "diagnoses"
    assert qg.plural_words("account status") == "account statuses"


def _template_names(role: str) -> set[str]:
    return {
        n
        for family in gen.families_with_templates()
        for template in gen.load_templates(family).values()
        for t in template["tables"]
        for c in t["columns"]
        if c["role"] == role
        for n in c.get("names") or []
    }


def test_no_category_plural_is_broken():
    """'specieses', 'dutieses', 'line of businesses' came from adding -es to the last word of every phrase."""
    for name in _template_names("category"):
        phrase = qg.cat_words(name)
        plural = qg.plural_words(phrase)
        last = phrase.split(" of ")[0].split(" ")[-1]
        if last in qg.SAME_PLURAL or qg._reads_plural(last):
            assert plural == phrase, (name, plural)
        if " of " in phrase:
            assert plural.endswith(" of " + phrase.split(" of ", 1)[1]), (name, plural)


def test_number_columns_read_as_noun_phrases():
    """A number column's name becomes a noun phrase, never the name pasted in: 'whose vehicles affected is'."""
    cases = {
        "vehicles_affected": ("number of vehicles affected", "vehicles affected"),
        "pages": ("number of pages", "pages"),
        "units_available": ("number of units available", "units available"),
        "flight_hours": ("number of flight hours", "flight hours"),
        "years_experience": ("number of years of experience", "years of experience"),
        "total_acres": ("total number of acres", "total acres"),
        "max_guests": ("maximum number of guests", None),
        "reads_millions": ("number of reads (millions)", "reads"),
        "num_people": ("number of people", "people"),
        "quantity_bushels": ("quantity (bushels)", None),
        "square_feet": ("floor area (square feet)", None),
        "fico_score": ("FICO score", None),
        "founded_year": ("year founded", None),
        "first_held_year": ("year first held", None),
        "age_years": ("age (years)", None),
        "dwell_hours": ("dwell time (hours)", None),
        "contract_months": ("contract length (months)", None),
        "days_to_decision": ("time to decision (days)", None),
        "minutes_late": ("delay (minutes)", None),
        "price_per_m3": ("price per cubic meter", None),
        "gross_earnings": ("gross earnings", None),
        "rights_fee": ("rights fee", None),
        "parts_cost": ("parts cost", None),
        "co2_emissions_tonnes": ("CO2 emissions (tonnes)", None),
    }
    for name, (noun, count) in cases.items():
        assert (qg.num_words(name), qg.count_words(name)) == (noun, count), name


def test_every_number_column_in_the_templates_gets_a_noun_phrase():
    for name in _template_names("number"):
        noun = qg.num_words(name)
        assert noun and "_" not in noun and "number of number" not in noun, (name, noun)
        count = qg.count_words(name)
        assert count is None or ("number of" in noun and count.split(" ")[-1] in noun), (name, noun, count)


def test_date_columns_read_as_date_nouns():
    cases = {
        "first_published": "first published date",
        "offered_since": "first offered date",
        "customer_since": "customer start date",
        "contract_start": "contract start date",
        "sent_on": "sent date",
        "birth_date": "birth date",
        "billing_month": "billing month",
        "date_of_birth": "date of birth",
    }
    for name, phrase in cases.items():
        assert qg.date_words(name) == phrase, name
    for name in _template_names("date"):
        assert re.search(r"\b(date|day|week|month|birth)\b", qg.date_words(name)), name


def test_category_columns_read_as_countable_nouns():
    assert qg.cat_words("management") == "management type"
    assert qg.cat_words("paid_with") == "payment method"
    assert qg.cat_words("facility_type") == "facility type"
    reserves = qg._Table("reserves", "reserve_id", [], "reserve", "reserves", "reserve")
    assert reserves.qual({"name": "management", "role": "category"}) == "reserve management type"


def test_superlatives_fit_the_column():
    score, year = {"name": "fico_score", "type": "integer"}, {"name": "founded_year", "type": "integer"}
    pages, capacity = {"name": "pages", "type": "integer"}, {"name": "capacity", "type": "integer"}
    assert qg._most(score, True, "largest", many=True) == "highest FICO scores"
    assert qg._most(score, False, "smallest") == "lowest FICO score"
    assert qg._most(year, True, "largest") == "latest year founded"
    assert qg._most(year, False, "lowest") == "earliest year founded"
    assert qg._most(pages, True, "largest") == "most pages"
    assert qg._most(pages, False, "lowest") == "fewest pages"
    assert qg._most(capacity, True, "largest", many=True) == "largest capacities"
    assert qg._plural_noun("attendance") == "attendance"  # a mass noun stays singular
    rng = random.Random(0)
    assert qg._agg_phrase("MIN", year, rng) == "earliest year founded"
    assert qg._agg_phrase("SUM", pages, rng) == "total number of pages"
    assert qg._agg_phrase("AVG", {"name": "avg_dwell_hours"}, rng) == "mean of the average dwell time (hours)"


def test_agg_phrase_draws_exactly_as_before():
    """The same seed must give the same queries, so the aggregate word is drawn whenever it always was."""
    for name, agg, draws in [("total_hours", "SUM", False), ("avg_rating", "AVG", False), ("hours", "SUM", True)]:
        rng, ref = random.Random(1), random.Random(1)
        qg._agg_phrase(agg, {"name": name}, rng)
        if draws:
            ref.choice(qg.AGG_WORDS[agg])
        assert rng.random() == ref.random(), name


def _cond_design() -> qg._Design:
    return qg._Design(
        {
            "tables": [
                {
                    "name": "works",
                    "primary_key": "work_id",
                    "columns": [
                        {"name": "work_id", "type": "integer", "role": "id"},
                        {"name": "pages", "type": "integer", "role": "number", "min": 40, "max": 1500},
                        {"name": "founded_year", "type": "integer", "role": "number", "min": 1800, "max": 2020},
                        {"name": "price", "type": "real", "role": "number", "min": 5, "max": 90},
                    ],
                }
            ]
        }
    )


def test_number_conditions_read_naturally():
    works = _cond_design().tables[0]
    compare = r"(above|over|greater than|below|under|less than)"
    for seed in range(20):
        pages, year, price = (qg._num_cond(works, c, random.Random(seed), False) for c in works.columns[1:])
        count = r"(more than|over|fewer than|under)"
        plain, level = rf"{count} [\d,]+ pages", rf"a (high|low) number of pages \({count} [\d,]+\)"
        assert re.fullmatch(rf"{plain}|{level}", pages.has), pages.has
        assert pages.whose == f"with {pages.has}"
        assert re.fullmatch(r"whose year founded is (before|after) \d{4}", year.whose), year.whose
        assert re.fullmatch(
            rf"whose price is {compare} [\d,.]+|with a (high|low) price \({compare} [\d,.]+\)", price.whose
        ), price.whose


def test_high_and_low_always_carry_their_cutoff():
    """'a high price (above 50)' is the answerable twin of a vague 'high price': the cutoff is always named."""
    works = _cond_design().tables[0]
    columns = [
        {"name": name, "type": "integer", "role": "number", "min": 1, "max": top}
        for name in ("pages", "price", "floor_area", "transit_days")
        for top in range(100, 5000, 50)
    ]
    seen = Counter()
    for seed in range(4):
        for col in columns:
            c = qg._num_cond(works, col, random.Random(seed), False)
            for adj in ("high", "low", "large", "small", "long", "short"):
                if re.search(rf"\b{adj}\b", c.has):
                    seen[adj] += 1
                    assert re.search(
                        r"\((?:above|over|greater than|below|under|less than|more than|fewer than) ", c.has
                    )
                    assert (adj in ("high", "large", "long")) == (">" in c.sql), (c.has, c.sql)
    assert all(seen[adj] for adj in ("high", "low", "large", "small", "long", "short")), seen


def test_wording_variety_never_moves_a_query(designs, monkeypatch):
    """The varied wordings draw from their own generator, so every query and literal stays as it was drawn."""
    schema, _ = designs[0]
    varied = qg._slots(qg._Design(schema), schema["schema_id"], 0)
    for share in ("POSSESSIVE_SHARE", "ORDER_SHARE", "EVERY_SHARE", "LEVEL_SHARE", "PAST_SHARE", *TWIN_SHARES):
        monkeypatch.setattr(qg, share, 0.0)
    plain = qg._slots(qg._Design(schema), schema["schema_id"], 0)
    for shape in qg.SHAPES:
        assert [[c.sql for c in s] for s in varied[shape]] == [[c.sql for c in s] for s in plain[shape]]
    questions = [
        (a.question, b.question)
        for shape in qg.SHAPES
        for sa, sb in zip(varied[shape], plain[shape], strict=True)
        for a, b in zip(sa, sb, strict=True)
    ]
    assert any(a != b for a, b in questions) and any(a == b for a, b in questions)


def test_wording_variety_reaches_the_kept_questions(records):
    """Words that once appeared only in questions to decline now appear in answerable ones too."""
    text = [r["question"] for r in _all(records)]
    for pattern in (r"\bour\b", r"\bevery\b", r"\b(highest|lowest|latest|earliest|most common) first\b"):
        assert any(re.search(pattern, q) for q in text), pattern
    assert not any(re.search(r"\bour our\b|\bof of\b|\bthe the\b", q) for q in text)


def test_possessive_rewrites_keep_the_subject():
    options = qg._our_options("How many orders are there whose status is 'open'?", "orders")
    assert options == [
        "How many orders do we have whose status is 'open'?",
        "How many of our orders are there whose status is 'open'?",
    ]
    assert qg._our_options("Which 5 drivers have the most trips? Give their names.", "drivers") == [
        "Which 5 of our drivers have the most trips? Give their names."
    ]
    assert qg._our_options("What is the average number of orders per day?", "orders") == []


def test_past_tense_verbs_come_from_participle_date_names():
    assert qg._past_verb("shipped_on") == "shipped"
    assert qg._past_verb("first_published") == "first published"
    assert qg._past_verb("date_hired") == "hired"
    assert qg._past_verb("created_at") == "created"
    assert qg._past_verb("birth_date") is None
    assert qg._past_verb("account_created") is None
    assert qg._past_verb("due_date") is None


def test_people_are_their_and_things_are_its():
    names = [{"name": "first_name", "role": "first_name"}, {"name": "last_name", "role": "last_name"}]
    person = qg._Table("members", "member_id", names, "member", "members", "member")
    thing = qg._Table("hotels", "hotel_id", [{"name": "name", "role": "entity_name"}], "hotel", "hotels", "hotel")
    assert (person.poss, thing.poss) == ("their", "its")


def test_sums_of_per_row_limits_are_dropped_without_moving_other_queries():
    """SUM(max_guests) has no clear meaning; dropping it after the shuffle leaves every other query in place."""

    def cand(sql: str, template: str) -> qg._Cand:
        return qg._Cand("order_limit", template, "t", sql, sql, [])

    sums = [cand("SELECT SUM(rooms.max_guests) FROM rooms", "join_top_sum")]
    others = [[cand(f"SELECT {i} FROM t", "top")] for i in range(5)]
    with_limit = qg._spread([*others[:2], sums, *others[2:]], random.Random(3))
    with_kept = qg._spread(
        [*others[:2], [cand("SELECT SUM(rooms.guests) FROM rooms", "join_top_sum")], *others[2:]], random.Random(3)
    )
    assert all("max_" not in s[0].sql for s in with_limit) and len(with_limit) == 5
    assert [s[0].sql for s in with_limit] == [s[0].sql for s in with_kept if "SUM" not in s[0].sql]


def test_thresholds_are_round_and_inside_the_range():
    for col in [
        {"name": "capacity", "type": "integer", "min": 20, "max": 1500},
        {"name": "population", "type": "integer", "min": 20000, "max": 2500000},
        {"name": "commission", "type": "real", "min": 0.1, "max": 0.2},
        {"name": "model_year", "type": "integer", "min": 2008, "max": 2025},
        {"name": "fee", "type": "real", "min": 0, "max": 5000},
    ]:
        for quantile in (0.3, 0.5, 0.7):
            v = qg.threshold(col, quantile)
            assert col["min"] < v < col["max"], (col, v)
    assert qg.threshold({"name": "capacity", "type": "integer", "min": 20, "max": 1500}, 0.5) == 800


def test_year_cutoffs_are_round_plausible_years():
    def year(lo, hi, name="founded_year"):
        return {"name": name, "type": "integer", "min": lo, "max": hi}

    for quantile in (0.05, 0.3, 0.5, 0.7, 0.95):
        made = qg.threshold(year(-3000, 2020, "year_made"), quantile)
        assert 1000 < made < 2020 and made % 100 == 0, made  # a century from 1000 on, never "less than 10"
        founded = qg.threshold(year(1850, 2022), quantile)
        assert 1850 < founded < 2022 and founded % 10 == 0, founded
        model = qg.threshold(year(2008, 2025, "model_year"), quantile)
        assert 2008 < model < 2025 and model % 5 == 0, model
    # A rate is not a calendar year: it gets an ordinary round number, written with a comma.
    rate = {"name": "carloads_per_year", "type": "integer", "min": 50, "max": 250000}
    assert not qg.is_calendar_year(rate) and qg.fmt_number(4000, rate) == "4,000"


def test_without_removes_exactly_one_condition():
    sql = "SELECT COUNT(*) FROM t WHERE a = 1 AND b > 5"
    assert qg.without(sql, "a = 1") == "SELECT COUNT(*) FROM t WHERE b > 5"
    assert qg.without(sql, "b > 5") == "SELECT COUNT(*) FROM t WHERE a = 1"
    nested = "SELECT COUNT(*) FROM p WHERE pid IN (SELECT pid FROM c WHERE x > 50)"
    assert qg.without(nested, "x > 50") == "SELECT COUNT(*) FROM p WHERE pid IN (SELECT pid FROM c)"
    assert qg.without("SELECT c FROM t GROUP BY c HAVING COUNT(*) > 5", "COUNT(*) > 5") == "SELECT c FROM t GROUP BY c"
    with pytest.raises(ValueError):
        qg.without("SELECT COUNT(*) FROM t WHERE x > 50", "x > 5")  # a prefix of the literal is not the condition


def test_a_condition_that_never_matters_is_rejected(tmp_path):
    paths = fill(HOTELS, tmp_path / "idle")
    design = qg._Design(HOTELS)
    tables = {t.name: t for t in design.tables}
    # Every hotel has at least 1 star, so the filter changes nothing on any copy.
    idle = qg._Cand("filter", "count", "hotels", "SELECT COUNT(*) FROM hotels WHERE stars >= 1", "?", [])
    idle.conditions = ("stars >= 1",)
    assert qg._check(idle, paths, tables, {}) == (None, "condition")
    assert qg._check(idle, paths, tables, {}, conditions=False)[1] == "idle"
    real = qg._Cand("filter", "count", "hotels", "SELECT COUNT(*) FROM hotels WHERE city = 'Austin'", "?", [])
    real.conditions = ("city = 'Austin'",)
    assert qg._check(real, paths, tables, {})[1] == "ok"


def test_near_misses_move_each_boundary_by_one_step():
    sql = 'SELECT COUNT(*) FROM t WHERE "t"."x" > 500 AND y = 1 AND z <= 2.5'
    assert qg.near_misses(sql) == [
        'SELECT COUNT(*) FROM t WHERE "t"."x" >= 500 AND y = 1 AND z <= 2.5',
        'SELECT COUNT(*) FROM t WHERE "t"."x" > 500 AND y = 1 AND z < 2.5',
    ]
    assert qg.near_misses("SELECT c FROM t GROUP BY c HAVING COUNT(*) > 5") == [
        "SELECT c FROM t GROUP BY c HAVING COUNT(*) >= 5"
    ]
    assert qg.near_misses("SELECT COUNT(*) FROM t WHERE d BETWEEN '2014-04-01' AND '2021-05-31'") == [
        "SELECT COUNT(*) FROM t WHERE (d > '2014-04-01' AND d <= '2021-05-31')",
        "SELECT COUNT(*) FROM t WHERE (d >= '2014-04-01' AND d < '2021-05-31')",
    ]
    nested = "SELECT n FROM t WHERE id IN (SELECT a FROM u WHERE u.v < 2.5)"
    assert qg.near_misses(nested) == ["SELECT n FROM t WHERE id IN (SELECT a FROM u WHERE u.v <= 2.5)"]
    # Averages and subqueries are exempt; equality and category filters have no boundary.
    assert qg.near_misses("SELECT c FROM t GROUP BY c HAVING AVG(x) > 5") == []
    assert qg.near_misses("SELECT n FROM t WHERE x > (SELECT AVG(x) FROM t)") == []
    assert qg.near_misses("SELECT n FROM t WHERE c = 'a' AND strftime('%Y', d) = '2021'") == []


def test_a_boundary_no_copy_can_tell_apart_is_rejected(tmp_path):
    paths = fill(HOTELS, tmp_path / "boundary")
    for path in paths:  # no hotel has exactly 3 stars, so "more than 3" and "at least 3" agree
        con = sqlite3.connect(path)
        con.execute("UPDATE hotels SET stars = 4 WHERE stars = 3")
        con.commit()
        con.close()
    tables = {t.name: t for t in qg._Design(HOTELS).tables}
    blind = qg._Cand("filter", "list", "hotels", "SELECT name FROM hotels WHERE stars > 3", "?", [])
    assert qg._check(blind, paths, tables, {}) == (None, "boundary")
    seen = qg._Cand("filter", "list", "hotels", "SELECT name FROM hotels WHERE stars > 4", "?", [])
    assert qg._check(seen, paths, tables, {})[1] == "ok"


def test_an_answer_that_never_changes_is_rejected(tmp_path):
    paths = fill(HOTELS, tmp_path / "constant")
    tables = {t.name: t for t in qg._Design(HOTELS).tables}
    # Every copy lists all 3 cities, so a model that answered "3" without reading the data would pass.
    constant = qg._Cand("aggregate", "distinct", "hotels", "SELECT COUNT(DISTINCT city) FROM hotels", "?", [])
    assert qg._check(constant, paths, tables, {}) == (None, "constant")


def test_kept_answers_vary_and_every_boundary_matters(designs, records):
    checked = 0
    for schema, paths in designs:
        for r in records[schema["schema_id"]]:
            gold = [qg._answer(x.rows) for x in run_on_copies(paths, r["gold_sql"])]
            assert any(g != gold[0] for g in gold[1:]), r["gold_sql"]
            for loose in qg.near_misses(r["gold_sql"]):
                assert [qg._answer(x.rows) for x in run_on_copies(paths, loose)] != gold, loose
                checked += 1
    assert checked


def _conditions(sql: str) -> list[str]:
    """Each WHERE predicate and HAVING clause, parsed from the SQL text independently of the generator."""
    out = []
    for m in re.finditer(r" WHERE ", sql):
        depth, i = 0, m.end()
        while i < len(sql) and not (depth == 0 and (sql[i] == ")" or sql.startswith((" GROUP BY ", " ORDER BY "), i))):
            depth += {"(": 1, ")": -1}.get(sql[i], 0)
            i = sql.index("'", i + 1) + 1 if sql[i] == "'" else i + 1
        text = re.sub(r"BETWEEN ('[^']*') AND", r"BETWEEN \1 &AND&", sql[m.end() : i])  # keep BETWEEN whole
        parts, depth, buf = [], 0, ""
        for piece in re.split(r"( AND |[()])", text):
            depth += {"(": 1, ")": -1}.get(piece, 0)
            if piece == " AND " and depth == 0:
                parts.append(buf)
                buf = ""
            else:
                buf += piece
        out += [p.replace("&AND&", "AND") for p in [*parts, buf]]
    if " HAVING " in sql:
        out.append(sql.split(" HAVING ", 1)[1])
    return out


def test_every_condition_changes_the_answer_on_2_copies(designs, records):
    checked = 0
    for schema, paths in designs:
        for r in records[schema["schema_id"]]:
            base = run_on_copies(paths, r["gold_sql"])
            for condition in _conditions(r["gold_sql"]):
                loose = run_on_copies(paths, qg.without(r["gold_sql"], condition))
                changed = sum(qg._answer(a.rows) != qg._answer(b.rows) for a, b in zip(base, loose, strict=True))
                assert changed >= qg.MIN_COPIES_CHANGED, (r["gold_sql"], condition)
                checked += 1
    assert checked


TWIN_SHARES = ("BEST_SHARE", "RECENT_SHARE", "LONG_SHARE", "SPAN_SHARE", "FUTURE_SHARE")
TWIN_SCHEMA = {
    "schema_id": "twins",
    "tables": [
        {
            "name": "drivers",
            "primary_key": "driver_id",
            "columns": [
                {"name": "driver_id", "type": "integer", "role": "id"},
                {"name": "name", "type": "text", "role": "entity_name", "kind": "driver"},
                {"name": "region", "type": "text", "role": "category", "values": ["North", "South", "East"]},
                {"name": "avg_rating", "type": "real", "role": "number", "min": 1, "max": 5},
                {"name": "tickets_sold", "type": "integer", "role": "number", "min": 10, "max": 5000},
                {"name": "delay_minutes", "type": "integer", "role": "number", "min": 0, "max": 300},
                {"name": "transit_days", "type": "integer", "role": "number", "min": 1, "max": 40},
                {"name": "hire_date", "type": "date", "role": "date", "min": "2010-01-01", "max": "2025-12-31"},
            ],
        },
        {
            "name": "invoices",
            "primary_key": "invoice_id",
            "columns": [
                {"name": "invoice_id", "type": "integer", "role": "id"},
                {
                    "name": "driver_id",
                    "type": "integer",
                    "role": "fk",
                    "references": {"table": "drivers", "column": "driver_id"},
                },
                {"name": "status", "type": "text", "role": "category", "values": ["open", "paid", "late"]},
                {"name": "revenue", "type": "real", "role": "number", "min": 10, "max": 9000},
                {"name": "due_date", "type": "date", "role": "date", "min": "2024-01-01", "max": "2029-12-31"},
                {"name": "shipped_date", "type": "date", "role": "date", "min": "2015-01-01", "max": "2025-12-31"},
            ],
        },
    ],
}
BEST_WORDS = re.compile(r"\b(best-selling|best|strongest|top-performing|top performer|most successful)\b")


def _twin_slots(schema: dict, share: float, monkeypatch, seed: int = 0) -> dict:
    for name in TWIN_SHARES:
        monkeypatch.setattr(qg, name, share)
    return qg._slots(qg._Design(schema), schema["schema_id"], seed)


def _cands(slots: dict) -> list:
    return [c for shape in qg.SHAPES for slot in slots[shape] for c in slot]


def test_twins_never_change_a_query(designs, monkeypatch):
    """Every twin wording draws from its own generator: with every twin forced on or off, the queries match."""
    for schema in [TWIN_SCHEMA, *(s for s, _ in designs)]:
        on = _cands(_twin_slots(schema, 1.0, monkeypatch))
        off = _cands(_twin_slots(schema, 0.0, monkeypatch))
        assert [c.sql for c in on] == [c.sql for c in off]
        assert [c.columns for c in on] == [c.columns for c in off]
    changed = [a.question for a, b in zip(on, off, strict=True) if a.question != b.question]
    assert changed


def test_best_twins_only_rank_a_good_measure_from_the_top(monkeypatch):
    """'best' and 'strongest' always mean the highest value of a good measure the question names after 'by';
    a measure where lower is better is ranked from the bottom and the question says 'by lowest'."""
    seen = Counter()
    for seed in range(4):
        for c in _cands(_twin_slots(TWIN_SCHEMA, 1.0, monkeypatch, seed)):
            m = BEST_WORDS.search(c.question)
            if not m:
                continue
            seen[m.group(1)] += 1
            ranked = re.search(r"ORDER BY (?:SUM\()?(?:\w+\.)?(\w+)\)? (DESC|ASC) LIMIT \d+$", c.sql) or re.search(
                r"= \(SELECT (MAX|MIN)\((\w+)\) FROM \w+\)", c.sql
            )
            assert ranked, (c.question, c.sql)
            if ranked.group(1) in ("MAX", "MIN"):
                column, top = ranked.group(2), ranked.group(1) == "MAX"
            else:
                column, top = ranked.group(1), ranked.group(2) == "DESC"
            nw = qg.num_words(column)
            if top:
                assert qg.good_measure(column), (c.question, c.sql)
                assert f" by {nw}" in c.question or f"total {nw}" in c.question, c.question
            else:
                assert qg.lower_better(column) and f" by lowest {nw}" in c.question, (c.question, c.sql)
                seen["lowest"] += 1
    assert {"best", "strongest", "best-selling", "lowest"} <= set(seen), seen
    for name in ("delay_minutes", "transit_days", "total_cost", "plaque_score", "votes_against", "founded_year"):
        assert not qg.good_measure(name), name
    for name in ("avg_rating", "tickets_sold", "credit_score", "revenue", "survival_pct", "on_time_rate"):
        assert qg.good_measure(name), name
    for name in ("delay_minutes", "total_cost", "defects_found"):
        assert qg.lower_better(name), name
    for name in ("avg_rating", "transit_days", "list_price", "target_cost", "admission_fee"):
        assert not qg.lower_better(name), name


def test_will_twins_only_on_planned_dates(monkeypatch):
    """'will' and 'next' describe a record's scheduled event, so they appear only on due, scheduled, or expiry dates."""
    seen = Counter()
    for seed in range(4):
        for c in _cands(_twin_slots(TWIN_SCHEMA, 1.0, monkeypatch, seed)):
            if not re.search(r"\b(will|next)\b", c.question):
                continue
            seen[c.template] += 1
            dates = [col for _, col in c.columns if col.endswith("_date")]
            assert dates and all(qg.planned_event(d) for d in dates), (c.question, c.sql)
            assert "due_date" in c.sql
            assert "status" not in c.question, c.question  # "whose status is 'paid' will fall due" contradicts
    assert seen
    assert qg.planned_event("due_date") == "fall due"
    assert qg.planned_event("lease_expires") == "expire"
    assert qg.planned_event("contract_end") == "end"
    for name in ("hire_date", "shipped_date", "created_at", "period_end", "week_ending"):
        assert qg.planned_event(name) is None, name


def test_recent_and_long_twins_state_their_cutoff(monkeypatch):
    """'recent' always comes with an on-or-after date; 'long' and 'short' with a number of time units."""
    seen = Counter()
    for c in _cands(_twin_slots(TWIN_SCHEMA, 1.0, monkeypatch)):
        if re.search(r"\brecent(ly)?\b", c.question):
            seen["recent"] += 1
            after = re.search(r"on or after \w+ \d+, \d{4}", c.question) and ">= '" in c.sql
            window = "most recent " in c.question and " BETWEEN '" in c.sql and " through " in c.question
            assert after or window, c.question
            assert "due_date" not in c.sql
        for m in re.finditer(
            r"\b(long|short) [\w ]+\((?:over|above|greater than|under|below|less than) [\d,]+ (\w+)\)", c.question
        ):
            seen[m.group(1)] += 1
            assert m.group(2) in qg.TIME_UNITS
        if "over the " in c.question.lower() and " years from " in c.question:
            seen["span"] += 1
            assert " BETWEEN '" in c.sql
    assert all(seen[k] for k in ("recent", "long", "span")), seen
