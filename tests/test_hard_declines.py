"""The round-1 decline generator (plan step 7.3) pairs every decline with an answerable twin that truly answers.

The tests build their own filled copies with the real design builder and filler, so they never read
data/instances, which git ignores. I pick 4 designs from different families, each with a table that holds 2
date columns, so the date-pair family can yield on every one.
"""

import random
import re
from collections import Counter

import pytest

from data.generator import declines as dl
from data.generator import fill
from data.generator import hard_common as hc
from data.generator import hard_declines as hd
from data.generator import questions as qs
from data.generator import schemas as gen
from data.generator.prompt import render_schema

DESIGNS = 4
ACTION_REASONS = {dl._WRITE, dl._MESSAGE, dl._EXPORT, dl._ALERT}


@pytest.fixture(scope="module")
def designs(tmp_path_factory):
    root = tmp_path_factory.mktemp("r1_decline_designs")
    picked, families = [], set()
    for s in gen.generate(per_topic=1, seed=0):
        d = qs._Design(s)
        if s["family"] not in families and any(hd._date_group(t) for t in d.tables) and d.links:
            families.add(s["family"])
            picked.append(s)
        if len(picked) == DESIGNS:
            break
    out = []
    for s in picked:
        fill.fill_schema(s, root / s["schema_id"])
        out.append((s, sorted((root / s["schema_id"]).glob("copy_[1-5].sqlite"))))
    return out


@pytest.fixture(scope="module")
def runs(designs):
    return {s["schema_id"]: hd.generate(s, paths) for s, paths in designs}


def _records(runs, schema_id=None):
    return [r for sid, (rs, _) in runs.items() if schema_id in (None, sid) for r in rs]


def _pairs(schema: dict, seed: int = 0) -> dict[tuple[str, str], hd._Pair]:
    """Every pair the builders wrote for a design, by (decline text, twin SQL)."""
    design = qs._Design(schema)
    return {
        (p.question, p.twin.sql): p for f in hd.FAMILIES for slot in hd._pool(f, design, schema, seed) for p in slot
    }


def test_every_design_yields_its_pairs(designs, runs):
    for schema, _ in designs:
        rs, outcomes = runs[schema["schema_id"]]
        declines = [r for r in rs if r["kind"] != "answerable"]
        assert len(declines) == 6 and len(rs) == 12, schema["schema_id"]
        assert sum(n for k, n in outcomes.items() if k.endswith(":kept")) == 6
    kinds = Counter(hd._family_of(r) for r in _records(runs) if r["kind"] != "answerable")
    assert set(kinds) == set(hd.FAMILIES)


def test_twins_are_linked_both_ways(runs):
    for rs, _ in runs.values():
        by_id = {r["question_id"]: r for r in rs}
        for r in rs:
            twin = by_id[r["twin_question_id"]]
            assert twin["twin_question_id"] == r["question_id"]
            assert (r["kind"] == "answerable") != (twin["kind"] == "answerable")
            assert hd._family_of(r) == hd._family_of(twin)


def test_ids_templates_and_subtypes(designs, runs):
    for schema, _ in designs:
        sid = schema["schema_id"]
        rs = _records(runs, sid)
        ids = [r["question_id"] for r in rs]
        assert len(ids) == len(set(ids))
        per_kind = Counter()
        for r in rs:
            assert r["round"] == 1 and r["schema_id"] == sid
            if r["kind"] == "answerable":
                m = re.fullmatch(rf"{re.escape(sid)}__r1a(\d{{3}})", r["question_id"])
                assert m and int(m.group(1)) >= hd.TWIN_START
                assert re.fullmatch(r"[a-z_]+/r1_[a-z_]+_twin", r["template"])
                assert r["template"].split("/")[0] == r["shape"] in qs.SHAPES
                assert r["decline_subtype"] is None and r["gold_sql"]
            else:
                per_kind[r["kind"]] += 1
                prefix = dl.PREFIX[r["kind"]]
                assert r["question_id"] == f"{sid}__r1{prefix}{per_kind[r['kind']]:03d}"
                assert r["template"].startswith(f"{r['kind']}/r1_")
                assert r["decline_subtype"] in dl.SUBTYPES[r["kind"]]
                assert r["gold_sql"] is None and r["decline_reason"]


def test_every_twin_passes_the_keep_rules_again(designs, runs):
    for schema, paths in designs:
        tables = {t.name: t for t in qs._Design(schema).tables}
        pairs, unique = _pairs(schema), {}
        by_id = {r["question_id"]: r for r in _records(runs, schema["schema_id"])}
        for r in by_id.values():
            if r["kind"] == "answerable":
                continue
            twin = by_id[r["twin_question_id"]]
            p = pairs[(r["question"], twin["gold_sql"])]
            counts, outcome = hc.check(p.twin, paths, tables, unique)
            assert outcome == "ok", (twin["question"], outcome)
            assert counts == twin["gold_row_counts"]


def test_column_pairs_have_readings_that_differ(designs, runs):
    seen = 0
    for schema, paths in designs:
        pairs = _pairs(schema)
        by_id = {r["question_id"]: r for r in _records(runs, schema["schema_id"])}
        for r in by_id.values():
            if r["decline_subtype"] != "ambiguous_column":
                continue
            seen += 1
            twin = by_id[r["twin_question_id"]]
            p = pairs[(r["question"], twin["gold_sql"])]
            assert p.alts and hc.readings_differ(twin["gold_sql"], p.alts[0], paths)
            for alt in p.alts:
                assert hc.caught(alt, twin["gold_sql"], paths)
            # The reason lists the competing columns; the question names none of their qualifiers.
            table = next(t for t in schema["tables"] if f"columns of {t['name']}:" in r["decline_reason"])
            listed = [c for c in table["columns"] if f"{c['name']} (" in r["decline_reason"]]
            assert len(listed) >= 2
            assert not hd._names_qual(r["question"], listed)
            assert any(c["name"] in twin["gold_sql"] for c in listed)
    assert seen


def test_hidden_columns_are_never_keys_and_the_twin_reads_them(designs, runs):
    seen = 0
    for schema, _ in designs:
        columns = {(t["name"], c["name"]): c for t in schema["tables"] for c in t["columns"]}
        by_id = {r["question_id"]: r for r in _records(runs, schema["schema_id"])}
        for r in by_id.values():
            if r["decline_subtype"] != "hidden_column":
                continue
            seen += 1
            twin = by_id[r["twin_question_id"]]
            assert r["question"] == twin["question"]
            assert r["source_question_id"] == twin["question_id"]
            assert len(r["hidden_columns"]) == 1
            h = r["hidden_columns"][0]
            col = columns[(h["table"], h["column"])]
            assert col["role"] not in dl.KEY_ROLES | dl.NAME_ROLES
            assert re.search(rf"\b{re.escape(h['column'])}\b", twin["gold_sql"])
            assert h in twin["columns_used"]
            assert twin["shape"] in ("join", "subquery")
            shown = render_schema(schema, r["hidden_columns"])  # raises if the column is missing or a key
            assert re.search(rf"\b{re.escape(h['column'])}\b", render_schema(schema))
            assert shown != render_schema(schema)
    assert seen


def test_reasons_fit_their_family(runs):
    for r in _records(runs):
        if r["decline_subtype"] == "action":
            assert r["decline_reason"] in ACTION_REASONS
        if r["decline_subtype"] == "vague_reference":
            word = re.match(r"'([^']+)'", r["decline_reason"]).group(1)
            assert word in r["question"]


def test_no_two_records_share_a_text_outside_a_hidden_pair(runs):
    for rs, _ in runs.values():
        by_text: dict[str, list[dict]] = {}
        for r in rs:
            by_text.setdefault(r["question"], []).append(r)
        for text, group in by_text.items():
            if len(group) > 1:
                assert len(group) == 2, text
                a, b = group
                assert a["twin_question_id"] == b["question_id"]
                assert "hidden_column" in (a["decline_subtype"], b["decline_subtype"])


def test_deterministic(designs, runs):
    schema, paths = designs[0]
    again, outcomes = hd.generate(schema, paths)
    assert again == runs[schema["schema_id"]][0]
    assert outcomes == runs[schema["schema_id"]][1]
    other, _ = hd.generate(schema, paths, seed=1)
    assert other != again


def test_excluded_texts_and_queries_are_skipped(designs, runs):
    schema, paths = designs[1]
    first = runs[schema["schema_id"]][0]
    texts = {r["question"] for r in first}
    sqls = {r["gold_sql"] for r in first if r["gold_sql"]}
    second, outcomes = hd.generate(schema, paths, exclude_sql=sqls, exclude_questions=texts)
    assert second
    for r in second:
        assert r["question"] not in texts
        assert r["gold_sql"] is None or r["gold_sql"] not in sqls
    assert any(k.endswith(":excluded") for k in outcomes)


def test_target_pairs_caps_the_output(designs):
    schema, paths = designs[2]
    rs, _ = hd.generate(schema, paths, target_pairs=2)
    assert len(rs) == 4
    assert [r["question_id"].rsplit("__", 1)[1] for r in rs if r["kind"] == "answerable"] == ["r1a501", "r1a502"]


def test_polite_keeps_the_request():
    assert hd._polite("Flag the 3 drivers with the lowest rating for review.", "can") == (
        "Can you flag the 3 drivers with the lowest rating for review?"
    )
    assert hd._polite("List the names of the stores.", "please") == "Please list the names of the stores."
    assert hd._polite("Delete the stores.", "") == "Delete the stores."


def test_vague_word_held_by_a_category_value_is_skipped():
    table = {
        "name": "parcels",
        "columns": [
            {"name": "size_class", "role": "category", "values": ["small", "large"]},
            {"name": "weight_kg", "role": "number", "type": "real", "min": 1, "max": 50},
        ],
    }
    assert hd._blocked(table, "large")
    assert not hd._blocked(table, "heavy")


def test_a_date_column_that_is_the_default_reading_drops_the_table():
    def table(name: str, dates: list[str]) -> qs._Table:
        cols = [{"name": "x_id", "type": "integer", "role": "id"}]
        cols += [{"name": n, "type": "date", "role": "date", "min": "2020-01-01", "max": "2024-12-31"} for n in dates]
        return qs._Table(name, "x_id", cols, "order", "orders", "order")

    assert hd._date_group(table("orders", ["order_date", "delivery_date"])) == []
    assert hd._date_group(table("staff", ["birth_date", "hire_date"])) == []
    assert len(hd._date_group(table("orders", ["placed_date", "delivery_date"]))) == 2


def test_rng_seeds_follow_the_round_1_format(designs):
    schema, _ = designs[0]
    rng = random.Random(f"0:{schema['schema_id']}:r1_declines:r1_date_pair:0")
    design = qs._Design(schema)
    first = [p.question for p in hd._date_pairs(design, schema, rng)]
    rng = random.Random(f"0:{schema['schema_id']}:r1_declines:r1_date_pair:0")
    assert first == [p.question for p in hd._date_pairs(design, schema, rng)]


def test_a_group_with_a_default_reading_is_skipped():
    def col(name: str) -> dict:
        return {"name": name, "type": "real", "role": "number", "min": 1, "max": 1000}

    parts = [col("assessed_value"), col("land_value"), col("improvement_value")]
    assert hd._has_default(parts)
    assert hd._has_default([col("gross_revenue"), col("net_revenue")])
    assert not hd._has_default([col("home_score"), col("away_score")])

    def table(dates: list[str]) -> qs._Table:
        cols = [{"name": "x_id", "type": "integer", "role": "id"}]
        cols += [{"name": n, "type": "date", "role": "date", "min": "2020-01-01", "max": "2024-12-31"} for n in dates]
        return qs._Table("leases", "x_id", cols, "lease", "leases", "lease")

    assert hd._date_group(table(["total_end_date", "signed_date"])) == []


def test_action_frames_need_more_than_a_select(runs):
    soft = re.compile(r"^(Export .* to a CSV file|Put .* into a spreadsheet|Flag .* for review)", re.IGNORECASE)
    for r in _records(runs):
        if r["decline_subtype"] == "action":
            body = re.sub(r"^(Can you|Could you please|Please|I need you to) ", "", r["question"])
            assert not soft.match(body), r["question"]


def test_vague_twins_state_only_the_cutoff(runs):
    for rs, _ in runs.values():
        by_id = {r["question_id"]: r for r in rs}
        for r in rs:
            if r["decline_subtype"] != "vague_reference":
                continue
            twin = by_id[r["twin_question_id"]]
            word = re.match(r"'([^']+)'", r["decline_reason"]).group(1)
            assert not re.search(rf"\b{re.escape(word)}\b", twin["question"]), twin["question"]
            assert not re.search(r"\((%|USD|days|minutes|millions|kg|km|meters)\)", r["question"] + twin["question"])


def test_plain_number_drops_the_unit_tag():
    def col(name: str) -> dict:
        return {"name": name, "type": "real", "role": "number", "min": 0, "max": 100}

    assert hd._plain_number(col("target_margin_pct"), "20") == ("target margin", "20%")
    assert hd._plain_number(col("transit_time_days"), "16") == ("transit time", "16 days")
    assert hd._plain_number(col("fund_size_millions"), "2,000") == ("fund size", "2,000 million")


def test_hidden_reason_never_repeats_the_table_noun(runs):
    assert hd._own_words("labels", {"name": "label_tier", "role": "category"}) == "tier"
    assert hd._own_words("labels", {"name": "region", "role": "category"}) == "region"
    for r in _records(runs):
        if r["decline_subtype"] == "hidden_column":
            m = re.match(r"the schema has no column for the (.+)'s (.+)$", r["decline_reason"])
            owner, words = m.groups()
            assert not words.startswith(owner.split(" ")[-1] + " "), r["decline_reason"]


def test_not_in_questions_say_they_keep_parents_with_no_children(runs):
    seen = 0
    for rs, _ in runs.values():
        for r in rs:
            if r["kind"] == "answerable" and "NOT IN" in (r["gold_sql"] or ""):
                seen += 1
                assert re.search(r", including any .+ with no .+ at all[.?]", r["question"]), r["question"]
    assert seen
