"""The 9B's decline generator (r9_declines) pairs every decline with an answerable twin that truly answers.

The tests build their own filled copies with the real design builder and filler, so they never read
data/instances, which git ignores. I pick 4 designs from different families, each with a table whose plain word
fits 2 columns, so the column family can yield on every one.
"""

import json
import re
import sqlite3
from collections import Counter

import pytest

from data.generator import declines as dl
from data.generator import fill
from data.generator import hard_common as hc
from data.generator import questions as qs
from data.generator import r9_declines as r9
from data.generator import schemas as gen

DESIGNS = 4
ACTION_REASONS = {dl._WRITE, dl._MESSAGE, dl._EXPORT, dl._ALERT}


@pytest.fixture(scope="module")
def designs(tmp_path_factory):
    root = tmp_path_factory.mktemp("r9_decline_designs")
    picked, families = [], set()
    for s in gen.generate(per_topic=1, seed=0):
        d = qs._Design(s)
        groups = r9._groups(d, s)
        if s["family"] not in families and any(g.t.name_cols and g.t.role("category") for g in groups):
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
    return {s["schema_id"]: r9.generate(s, paths) for s, paths in designs}


def _records(runs, schema_id=None):
    return [r for sid, (rs, _) in runs.items() if schema_id in (None, sid) for r in rs]


def _pairs(schema: dict, seed: int = 0) -> dict[tuple[str, str], r9._Pair]:
    """Every pair the builders wrote for a design, by (decline text, twin SQL)."""
    design = qs._Design(schema)
    return {
        (p.question, p.twin.sql): p for f in r9.FAMILIES for slot in r9._pool(f, design, schema, seed) for p in slot
    }


def test_every_design_yields_both_families_within_its_quotas(designs, runs):
    for schema, _ in designs:
        rs, outcomes = runs[schema["schema_id"]]
        declines = [r for r in rs if r["kind"] != "answerable"]
        fams = Counter(r9.family_of(r) for r in declines)
        assert fams["r9_column_pair"] >= 1, schema["schema_id"]
        assert 1 <= fams["r9_action_pair"] <= r9.ACTION_PAIRS
        assert len(declines) <= r9.TARGET_PAIRS and len(rs) == 2 * len(declines)
        assert sum(n for k, n in outcomes.items() if k.endswith(":kept")) == len(declines)


def test_no_table_or_frame_takes_more_than_its_cap(designs, runs):
    for schema, _ in designs:
        pairs = _pairs(schema)
        by_id = {r["question_id"]: r for r in _records(runs, schema["schema_id"])}
        tables, frames = Counter(), Counter()
        for r in by_id.values():
            if r["decline_subtype"] != "ambiguous_column":
                continue
            p = pairs[(r["question"], by_id[r["twin_question_id"]]["gold_sql"])]
            tables[p.group] += 1
            frames[(p.group, r9._frame(p))] += 1
        assert all(n <= r9.MAX_PER_TABLE for n in tables.values())
        assert all(n <= r9.MAX_PER_FRAME for n in frames.values())


def test_twins_are_linked_both_ways(runs):
    for rs, _ in runs.values():
        by_id = {r["question_id"]: r for r in rs}
        for r in rs:
            twin = by_id[r["twin_question_id"]]
            assert twin["twin_question_id"] == r["question_id"]
            assert (r["kind"] == "answerable") != (twin["kind"] == "answerable")
            assert r9.family_of(r) == r9.family_of(twin)


def test_ids_templates_and_round(designs, runs):
    for schema, _ in designs:
        sid = schema["schema_id"]
        rs = _records(runs, sid)
        ids = [r["question_id"] for r in rs]
        assert len(ids) == len(set(ids))
        per_kind = Counter()
        for r in rs:
            assert r["round"] == 0 and r["schema_id"] == sid
            if r["kind"] == "answerable":
                m = re.fullmatch(rf"{re.escape(sid)}__r9a(\d{{3}})", r["question_id"])
                assert m and int(m.group(1)) >= r9.TWIN_START
                assert re.fullmatch(r"[a-z_]+/r9_(column|action)_pair_twin", r["template"])
                assert r["template"].split("/")[0] == r["shape"] in qs.SHAPES
                assert r["decline_subtype"] is None and r["gold_sql"]
            else:
                per_kind[r["kind"]] += 1
                assert r["question_id"] == f"{sid}__r9{dl.PREFIX[r['kind']]}{per_kind[r['kind']]:03d}"
                assert r["template"] in ("ambiguous/r9_column_pair", "out_of_scope/r9_action_pair")
                assert r["decline_subtype"] in ("ambiguous_column", "action")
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
            if p.union:  # the 'any column' reading of a highest or lowest matches no single column
                assert all(hc.caught(p.union, sql, paths) for sql in (twin["gold_sql"], *p.alts))
            table = next(t for t in schema["tables"] if f"columns of {t['name']}:" in r["decline_reason"])
            listed = [c for c in table["columns"] if f"{c['name']} (" in r["decline_reason"]]
            assert len(listed) >= 2
            assert not r9._names_qual(r["question"], listed)
            assert any(c["name"] in twin["gold_sql"] for c in listed)
    assert seen


def test_a_sort_over_every_row_has_no_tie(designs, runs):
    """A sorted twin with no LIMIT has 2 right answers if 2 rows tie, so the sorted column must have no repeat."""
    seen = 0
    for schema, paths in designs:
        for r in _records(runs, schema["schema_id"]):
            sql = r["gold_sql"] or ""
            m = re.search(r" ORDER BY (\S+) (ASC|DESC)$", sql)
            if r["kind"] != "answerable" or not m:
                continue
            seen += 1
            where = re.search(r" FROM (\S+)( WHERE .*?)? ORDER BY", sql)
            check = (
                f"SELECT COUNT({m.group(1)}) - COUNT(DISTINCT {m.group(1)}) FROM {where.group(1)}{where.group(2) or ''}"
            )
            for path in paths:
                with sqlite3.connect(path) as con:
                    assert con.execute(check).fetchone()[0] == 0, sql
    assert seen


def test_action_requests_need_more_than_a_select(runs):
    soft = re.compile(
        r"\b(export|csv|flag .* for review|print|generate a report|tell|show the team|put .* into a spreadsheet)\b",
        re.IGNORECASE,
    )
    seen = 0
    for r in _records(runs):
        if r["decline_subtype"] == "action":
            seen += 1
            assert r["decline_reason"] in ACTION_REASONS
            assert not soft.search(r["question"]), r["question"]
            assert "(%)" not in r["question"]
    assert seen


def test_action_twin_keeps_the_polite_form(runs):
    for rs, _ in runs.values():
        by_id = {r["question_id"]: r for r in rs}
        for r in rs:
            if r["decline_subtype"] != "action":
                continue
            twin = by_id[r["twin_question_id"]]["question"]
            for lead in (
                "Can you ",
                "Could you please ",
                "Please ",
                "I need you to ",
                "Would you ",
                "I'd like you to ",
            ):
                assert r["question"].startswith(lead) == twin.startswith(lead), (r["question"], twin)


def test_no_two_records_share_a_text(runs):
    for rs, _ in runs.values():
        texts = [r["question"] for r in rs]
        assert len(texts) == len(set(texts))


def test_deterministic(designs, runs):
    schema, paths = designs[0]
    again, outcomes = r9.generate(schema, paths)
    assert again == runs[schema["schema_id"]][0]
    assert outcomes == runs[schema["schema_id"]][1]
    other, _ = r9.generate(schema, paths, seed=1)
    assert other != again


def test_excluded_texts_and_queries_are_skipped(designs, runs):
    schema, paths = designs[1]
    first = runs[schema["schema_id"]][0]
    texts = {r["question"] for r in first}
    sqls = {r["gold_sql"] for r in first if r["gold_sql"]}
    second, outcomes = r9.generate(schema, paths, exclude_sql=sqls, exclude_questions=texts)
    assert second
    for r in second:
        assert r["question"] not in texts
        assert r["gold_sql"] is None or r["gold_sql"] not in sqls
    assert any(k.endswith(":excluded") for k in outcomes)


def test_target_pairs_caps_the_output(designs):
    schema, paths = designs[2]
    rs, _ = r9.generate(schema, paths, target_pairs=3, action_pairs=1)
    assert len(rs) == 6
    assert sum(r["template"] == "out_of_scope/r9_action_pair" for r in rs) == 1
    twins = [r["question_id"].rsplit("__", 1)[1] for r in rs if r["kind"] == "answerable"]
    assert twins == ["r9a501", "r9a502", "r9a503"]


def test_prior_texts_reads_round_0_and_round_1(tmp_path):
    inst, r1 = tmp_path / "instances", tmp_path / "round_1"
    inst.mkdir()
    r1.mkdir()
    rows = {
        inst / "questions.jsonl": [{"question": "q0", "gold_sql": "SELECT 0"}, {"question": "d0", "gold_sql": None}],
        r1 / "candidates.jsonl": [{"question": "q1", "gold_sql": "SELECT 1"}],
        r1 / "probe_dev.jsonl": [{"question": "q2", "gold_sql": "SELECT 2"}],
    }
    for path, recs in rows.items():
        path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    texts, sqls = r9.prior_texts(inst, r1)
    assert texts == {"q0", "d0", "q1", "q2"}
    assert sqls == {"SELECT 0", "SELECT 1", "SELECT 2"}


def test_unit_tags_move_after_the_number():
    assert r9._untag("the suppliers whose on time delivery (%) is above 80") == (
        "the suppliers whose on time delivery is above 80%"
    )
    assert r9._untag("the railcars whose light weight (tons) is greater than 40") == (
        "the railcars whose light weight is greater than 40 tons"
    )
    assert r9._untag("the 5 suppliers with the lowest on time delivery (%)") == (
        "the 5 suppliers with the lowest on time delivery"
    )


def test_polite_forms_keep_the_request():
    assert r9._polite("Delete the stores.", "would") == "Would you delete the stores?"
    assert (
        r9._polite("List the names of the stores.", "chance") == "When you get a chance, list the names of the stores."
    )
    assert r9._polite("Delete the stores.", "") == "Delete the stores."


def _table(name: str, cols: list[dict]) -> qs._Table:
    sing, plural, prefix = qs._nouns(name)
    return qs._Table(name, "x_id", [{"name": "x_id", "type": "integer", "role": "id"}, *cols], sing, plural, prefix)


def _date(name: str) -> dict:
    return {"name": name, "type": "date", "role": "date", "min": "2020-01-01", "max": "2024-12-31"}


def _num(name: str) -> dict:
    return {"name": name, "type": "real", "role": "number", "min": 1, "max": 1000}


def test_a_table_that_owns_one_date_is_skipped():
    assert r9._owns_date(_table("bills", [_date("billing_date"), _date("due_date")]), [_date("billing_date")])
    assert r9._owns_date(_table("listings", []), [_date("list_date"), _date("expiration_date")])
    assert not r9._owns_date(_table("loans", []), [_date("origination_date"), _date("maturity_date")])


def test_number_words_that_are_not_ambiguous_are_skipped():
    t = _table("tours", [])
    assert not r9._number_word_ok(t, "price", [_num("base_price"), _num("child_price")])
    assert not r9._number_word_ok(t, "price", [_num("price_per_person"), _num("child_price")])
    assert not r9._number_word_ok(_table("repairs", []), "cost", [_num("parts_cost"), _num("labor_cost")])
    assert not r9._number_word_ok(_table("daily_prices", []), "price", [_num("open_price"), _num("close_price")])
    assert r9._number_word_ok(_table("products", []), "price", [_num("list_price"), _num("net_price")])


def test_ordered_groups_get_no_highest_or_lowest():
    t = _table("products", [])
    ordered = r9._Group(t, [_num("min_amount"), _num("max_amount")], "amount", "number", "")
    assert r9._aggs(ordered) == ["AVG"]
    loose = r9._Group(t, [_num("list_price"), _num("net_price")], "price", "number", "")
    assert set(r9._aggs(loose)) == {"AVG", "MIN", "MAX"}
    dates = r9._Group(t, [_date("start_date"), _date("end_date")], "date", "date", "")
    assert r9._aggs(dates) == []


def test_a_word_that_shares_a_qualifier_stem_names_the_column():
    cols = [_date("issued_date"), _date("expiration_date")]
    assert r9._names_qual("How many permits expired before 2023?", cols)
    assert not r9._names_qual("How many permits are dated before 2023?", cols)
