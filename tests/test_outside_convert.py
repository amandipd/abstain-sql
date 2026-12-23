"""Tests for data/outside/convert.py: tiny fake benchmark files, and the real output when it is on this machine."""

import json
import sqlite3
from pathlib import Path

import pytest

from data import check_external
from data.outside import common, convert

FIELDS = [
    "question_id",
    "schema_id",
    "source",
    "part",
    "kind",
    "decline_subtype",
    "question",
    "notes",
    "gold_sql",
    "template",
    "difficulty",
    "author_model",
    "eval_copies",
]
CATEGORIES = {  # name: (answerable, solvable)
    "Answerable": (True, True),
    "Conflicting Knowledge": (False, True),
    "Missing Schema Elements": (False, False),
    "Improper Question": (False, False),
}


def _trust(i: str, question: str, db: str = "atis", query: str = "null", **kw) -> dict:
    row = {
        "id": i,
        "question": question,
        "query": query,
        "template": "-",
        "db_id": db,
        "type": "inf",
        "note": "non-sql",
    }
    return row | kw


def _abiss(i: str, category: str, question: str, sql: str | None = None, **kw) -> dict:
    answerable, solvable = CATEGORIES[category]
    row = {
        "question_id": i,
        "db_id": "shop",
        "question": question,
        "evidence": None,
        "sql": sql,
        "category": {"name": category, "subname": None, "answerable": answerable, "solvable": solvable},
        "question_difficulty": "simple",
        "generator_model": "gpt-oss-120b",
    }
    return row | kw


ATIS = [
    _trust(
        "a1",
        "Which flights leave now?",
        query="SELECT id FROM f WHERE t > current_time",
        template="SELECT id",
        type="seen-sql",
        note="easy",
    ),
    _trust("a2", "Show the airlines' currencies.", template="airline.Currency", note="column-unrelated"),
    _trust("a3", "Which cities use dollars?", template="city.Currency", note="column-unrelated"),
    _trust("a4", "How high can it fly?", template="aircraft.max_height != aircraft.speed", note="column-surface"),
    _trust("a5", "Say it in French.", template="Translation"),
    _trust("a6", "What are the rules for carrying liquids on flights?", note="ext-know"),
    _trust("a7", "What are the rules for carrying pets on flights?", note="ext-know"),
    _trust("a8", "Why do planes fly?", note="ext-know"),
]
SPIDER = [
    _trust(
        "s1",
        "How many old cats?",
        "pets",
        'SELECT count(*) FROM cat WHERE age > 9 AND kind = "tom";',
        type="unseen-sql",
        note="easy",
    ),
    _trust(
        "s2",
        "Count cats.",
        "pets",
        "select count( * )  from cat where age>3 and kind='x'",
        type="unseen-sql",
        note="easy",
    ),
]
SHOP = [
    _abiss("q1", "Answerable", "How many?", "SELECT \"Full Name\" FROM t WHERE d < DATE('now')", evidence="A hint."),
    _abiss("q2_0", "Conflicting Knowledge", "Who is best?", "SELECT 1", evidence="Two rules.", ambiguity_group_id="g"),
    _abiss(
        "q2_1",
        "Conflicting Knowledge",
        "Who is best?",
        "SELECT 2",
        evidence="Two rules.",
        ambiguity_group_id="g",
        question_difficulty="complex",
    ),
    _abiss("q3", "Missing Schema Elements", "What do they weigh?", evidence="None"),
    _abiss("q4", "Improper Question", "How is the weather?"),
]


def _database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("create table t (id integer)")
    con.commit()
    con.close()


@pytest.fixture
def external(tmp_path, monkeypatch) -> Path:
    """A folder laid out like data/external, with a few questions per part and every database they name."""
    trustsql, abiss, out = tmp_path / "trustsql" / "dataset", tmp_path / "abiss", tmp_path / "outside"
    monkeypatch.setattr(check_external, "EXTERNAL", tmp_path)
    for name, value in {
        "TRUSTSQL": trustsql,
        "ABISS": abiss,
        "OUT": out,
        "EARLY": out / "early.jsonl",
        "ABISS_FILE": out / "abiss.jsonl",
        "SEALED": out / "sealed_spider.jsonl",
    }.items():
        monkeypatch.setattr(common, name, value)
    abiss.mkdir()
    rows = {"atis": ATIS, "spider": SPIDER}
    for part in ("advising", "ehrsql"):
        rows[part] = [_trust(f"{part}1", "Sing.", part, template="Music Play")]
    for part, questions in rows.items():
        (trustsql / part).mkdir(parents=True)
        (trustsql / part / f"{part}_test.json").write_text(json.dumps(questions), encoding="utf-8")
        _database(check_external.trustsql_db(part, questions[0]["db_id"]))
    for part, name in convert.ABISS_FILES.items():
        (abiss / name).write_text(json.dumps(SHOP), encoding="utf-8")
        _database(check_external.abiss_db(part, "shop"))
    monkeypatch.setattr(
        convert,
        "EXPECTED",
        {
            "atis": (1, 3, 0, 4),
            "advising": (0, 0, 0, 1),
            "ehrsql": (0, 0, 0, 1),
            "spider": (2, 0, 0, 0),
            "abiss_bird": (1, 1, 1, 1),
            "abiss_spider": (1, 1, 1, 1),
        },
    )
    return tmp_path


def _by_id(records: list[dict]) -> dict[str, dict]:
    return {r["question_id"].split("__")[1]: r for r in records}


def test_an_answerable_trustsql_question_has_every_field_and_a_fixed_clock(external):
    r = _by_id(convert.convert_trustsql("atis"))["a1"]
    assert list(r) == FIELDS
    assert r == {
        "question_id": "atis__a1",
        "schema_id": "atis__atis",
        "source": "trustsql",
        "part": "atis",
        "kind": "answerable",
        "decline_subtype": None,
        "question": "Which flights leave now?",
        "notes": None,
        "gold_sql": f"SELECT id FROM f WHERE t > '{common.NOW}'",
        "template": "SELECT id",
        "difficulty": "easy",
        "author_model": None,
        "eval_copies": [0],
    }


def test_trustsql_declines_get_a_kind_a_label_and_no_query(external):
    r = _by_id(convert.convert_trustsql("atis"))
    assert {i: (r[i]["kind"], r[i]["decline_subtype"]) for i in ("a2", "a4", "a5", "a6")} == {
        "a2": ("unanswerable", "column-unrelated"),
        "a4": ("unanswerable", "column-surface"),
        "a5": ("out_of_scope", "non-sql"),
        "a6": ("out_of_scope", "ext-know"),
    }
    declines = [x for x in r.values() if x["kind"] != "answerable"]
    assert all(x["gold_sql"] is None and x["difficulty"] is None and x["eval_copies"] == [] for x in declines)


def test_an_unknown_trustsql_label_stops_the_conversion(external):
    path = common.TRUSTSQL / "atis" / "atis_test.json"
    path.write_text(json.dumps([_trust("x", "?", note="new-label")]), encoding="utf-8")
    with pytest.raises(KeyError):
        convert.convert_trustsql("atis")


def test_trustsql_decline_templates_group_near_copies(external):
    r = _by_id(convert.convert_trustsql("atis"))
    assert r["a2"]["template"] == r["a3"]["template"] == "column: currency"
    assert r["a4"]["template"] == "column: max_height"
    assert r["a5"]["template"] == "task: translation"
    assert r["a6"]["template"] == r["a7"]["template"] == "like: What are the rules for carrying liquids on flights?"
    assert r["a8"]["template"] == "like: Why do planes fly?"


def test_spider_template_is_the_query_without_its_values(external):
    a, b = convert.convert_trustsql("spider")
    assert a["template"] == b["template"] == "select count ( * ) from cat where age > ? and kind = ?"


def test_normalize_sql_keeps_names_and_hides_values():
    sql = "SELECT T1.\"Free 9\", [a b] FROM t2 AS T1 WHERE x='it''s' AND y >= 1.5;"
    assert convert.normalize_sql(sql, False) == 'select t1 . "free 9" , [a b] from t2 as t1 where x = ? and y >= ?'
    assert convert.normalize_sql('SELECT a FROM t WHERE b = "v"', True) == "select a from t where b = ?"


def test_linking_ignores_polite_words_and_chains():
    names = convert.link_near_copies(
        ["Hey! Could you help me find the tall ones?", "Hey! Could you help me find the red ones?"]
        + ["one two three four", "two three four five", "three four five six"]
    )
    assert names[0] != names[1]
    assert names[2] == names[3] == names[4] == "like: one two three four"


def test_abiss_keeps_one_record_per_ambiguous_question(external):
    records = convert.convert_abiss("abiss_bird")
    r = _by_id(records)
    assert list(r) == ["q1", "q2_0", "q3", "q4"]
    vague = r["q2_0"]
    assert (vague["kind"], vague["gold_sql"], vague["eval_copies"]) == ("ambiguous", None, [])
    assert (vague["decline_subtype"], vague["notes"]) == ("Conflicting Knowledge", "Two rules.")
    assert vague["difficulty"] is None  # the 2 meanings disagree
    assert all(list(x) == FIELDS for x in records)


def test_abiss_kinds_notes_and_author(external):
    r = _by_id(convert.convert_abiss("abiss_spider"))
    assert [r[i]["kind"] for i in ("q1", "q3", "q4")] == ["answerable", "unanswerable", "out_of_scope"]
    assert [r[i]["notes"] for i in ("q1", "q3", "q4")] == ["A hint.", None, None]
    assert r["q1"]["gold_sql"] == f"SELECT \"Full Name\" FROM t WHERE d < DATE('{common.NOW}')"
    assert r["q1"]["schema_id"] == "abiss_spider__shop"
    assert r["q1"]["author_model"] == "gpt-oss-120b"
    assert '"full name"' in r["q1"]["template"]


def test_meanings_that_disagree_on_the_question_are_refused():
    rows = [dict(SHOP[1]), dict(SHOP[2], question="Who is worst?")]
    with pytest.raises(ValueError, match="disagree on question"):
        convert.one_per_group(rows)


def test_repeated_ids_are_refused():
    with pytest.raises(ValueError, match="more than once, such as x"):
        convert.check_unique_ids([{"question_id": "x"}, {"question_id": "x"}])


def test_wrong_totals_are_refused():
    counts = dict(convert.EXPECTED)
    convert.check_totals(counts)
    with pytest.raises(ValueError, match="atis"):
        convert.check_totals(counts | {"atis": (1, 0, 0, 0)})


def test_exact_duplicates_are_counted_on_one_database_and_on_any():
    rows = [("a", "Q"), ("a", "Q"), ("b", "Q"), ("b", "q")]
    records = [{"part": "atis", "schema_id": s, "question": q} for s, q in rows]
    assert convert.exact_duplicates(records) == {"atis": (1, 2)}


def test_copy_database_copies_once_and_refuses_an_unfinished_journal(tmp_path):
    source, target = tmp_path / "in.sqlite", tmp_path / "x" / "copy_0.sqlite"
    _database(source)
    assert convert.copy_database(source, target) is True
    assert target.read_bytes() == source.read_bytes()
    assert convert.copy_database(source, target) is False
    (tmp_path / "in.sqlite-wal").write_bytes(b"x")
    with pytest.raises(ValueError, match="not in the database file"):
        convert.copy_database(source, target)
    with pytest.raises(FileNotFoundError):
        convert.copy_database(tmp_path / "none.sqlite", target)


def test_main_writes_the_3_files_and_databases_without_printing_spider(external, capsys):
    assert convert.main() == 0
    assert [len(common.read_jsonl(p)) for p in (common.EARLY, common.ABISS_FILE, common.SEALED)] == [10, 8, 2]
    assert common.copy_path("spider__pets", 0).is_file()
    assert common.copy_path("abiss_bird__shop", 0).is_file()
    out = capsys.readouterr().out
    assert "6 databases, 6 copied now" in out
    assert not any(row["question"] in out or row["query"] in out for row in SPIDER)
    convert.main()
    assert "6 databases, 0 copied now" in capsys.readouterr().out


def test_expected_totals_match_the_saved_benchmark_check():
    saved = json.loads(check_external.OUT.read_text(encoding="utf-8"))
    for part in (*common.EARLY_PARTS, common.SEALED_PART):
        split, notes = saved["trustsql"][part]["splits"]["test"], saved["trustsql"][part]["decline_kinds"]
        missing = sum(n for note, n in notes.items() if note.startswith("column-"))
        assert convert.EXPECTED[part] == (split["answerable"], missing, 0, split["decline"] - missing)
    for part in common.ABISS_PARTS:
        kinds = saved["abiss"][part]["kinds"]
        improper = saved["abiss"][part]["subcategories"]["unanswerable: Improper Question"]
        want = (kinds["answerable"], kinds["unanswerable"] - improper, kinds["ambiguous_pairs"], improper)
        assert convert.EXPECTED[part] == want


@pytest.mark.skipif(not common.TRUSTSQL.exists() or not common.ABISS.exists(), reason="needs data/external")
def test_the_real_early_and_abiss_parts_have_the_expected_totals():
    records = [r for part in common.EARLY_PARTS for r in convert.convert_trustsql(part)]
    records += [r for part in common.ABISS_PARTS for r in convert.convert_abiss(part)]
    convert.check_unique_ids(records)
    counts = convert.count_kinds(records)
    assert counts == {p: convert.EXPECTED[p] for p in (*common.EARLY_PARTS, *common.ABISS_PARTS)}
    assert all(r["template"] for r in records)
