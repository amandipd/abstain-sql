"""Tests for data/generator/round1.py, the round-1 assembler (plan step 7.3)."""

from __future__ import annotations

import pytest

from data.generator import round1


def _rec(qid: str, question: str, kind: str = "answerable", twin: str | None = None, subtype: str | None = None):
    return {
        "question_id": qid,
        "schema_id": "s",
        "family": "f",
        "kind": kind,
        "question": question,
        "template": "join/r1_x" if kind == "answerable" else f"{kind}/r1_x",
        "shape": "join" if kind == "answerable" else None,
        "difficulty": "hard" if kind == "answerable" else None,
        "decline_subtype": subtype,
        "twin_question_id": twin,
    }


def test_check_records_accepts_linked_twins():
    round1.check_records(
        [
            _rec("s__r1a501", "List the orders.", twin="s__r1o001"),
            _rec("s__r1o001", "Delete the orders.", "out_of_scope", twin="s__r1a501", subtype="action"),
        ]
    )


def test_check_records_rejects_repeated_ids():
    with pytest.raises(ValueError, match="repeated"):
        round1.check_records([_rec("s__r1a001", "A?"), _rec("s__r1a001", "B?")])


def test_check_records_rejects_one_way_twin():
    with pytest.raises(ValueError, match="one-way"):
        round1.check_records([_rec("s__r1a001", "A?", twin="s__r1m001"), _rec("s__r1m001", "B?", "ambiguous")])


def test_check_records_allows_shared_text_only_for_hidden_column_pairs():
    pair = [
        _rec("s__r1a501", "Which stores are in Ohio?", twin="s__r1u001"),
        _rec("s__r1u001", "Which stores are in Ohio?", "unanswerable", twin="s__r1a501", subtype="hidden_column"),
    ]
    round1.check_records(pair)
    with pytest.raises(ValueError, match="share a question text"):
        round1.check_records([_rec("s__r1a001", "Same?"), _rec("s__r1a002", "Same?")])


def test_summarize_counts_kinds_and_twins():
    s = round1.summarize(
        [
            _rec("s__r1a001", "A?"),
            _rec("s__r1a501", "B?", twin="s__r1m001"),
            _rec("s__r1m001", "C?", "ambiguous", twin="s__r1a501", subtype="ambiguous_column"),
        ]
    )
    assert s["questions"] == 3
    assert s["by_kind"] == {"answerable": 2, "ambiguous": 1}
    assert s["twins"] == 2
    assert s["answerable_share"] == pytest.approx(0.667)


def test_person_tables_needs_both_names_read():
    schema = {
        "tables": [
            {
                "name": "drivers",
                "columns": [
                    {"name": "driver_id", "role": "id"},
                    {"name": "first_name", "role": "first_name"},
                    {"name": "last_name", "role": "last_name"},
                ],
            }
        ]
    }
    both = {"columns_used": [{"table": "drivers", "column": "first_name"}, {"table": "drivers", "column": "last_name"}]}
    one = {"columns_used": [{"table": "drivers", "column": "last_name"}]}
    assert round1._person_tables(both, schema) == [("drivers", "first_name", "last_name")]
    assert round1._person_tables(one, schema) == []
