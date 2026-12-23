"""The 100 checked questions are balanced, never repeat a template, and never show the official reply."""

import json
from collections import Counter

from data.outside import common, label_check


def _records():
    rows = []
    for part in common.EARLY_PARTS:
        for i in range(200):
            decline = i % 2 == 1
            rows.append(
                {
                    "question_id": f"{part}__{i}",
                    "schema_id": f"{part}__db",
                    "part": part,
                    "kind": "unanswerable" if decline else "answerable",
                    "decline_subtype": f"kind{i % 5}" if decline else None,
                    "question": f"question {i} about {part}",
                    "gold_sql": None if decline else f"SELECT {i}",
                    "template": f"t{i // 3}",
                }
            )
    return rows


def test_the_pick_is_balanced_and_repeats_no_template():
    chosen = label_check.pick(_records(), 100)
    assert len({r["question_id"] for r in chosen}) == 100
    assert len({(r["part"], r["template"]) for r in chosen}) == 100
    assert max(Counter(r["part"] for r in chosen).values()) <= 34
    assert Counter(r["kind"] for r in chosen[:30]) == {"answerable": 15, "unanswerable": 15}
    assert set(Counter(r["decline_subtype"] for r in chosen if r["decline_subtype"])) == {f"kind{i}" for i in range(5)}


def test_questions_whose_reply_was_seen_are_never_drawn():
    rows = _records()
    for r in rows[:50]:
        r["question"] = "What are the upper-level CS courses?"
    assert not any("upper-level" in r["question"] for r in label_check.pick(rows, 100))


def test_the_blind_file_holds_nothing_about_the_reply(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "OUT", tmp_path)
    monkeypatch.setattr(common, "EARLY", tmp_path / "early.jsonl")
    common.write_jsonl(tmp_path / "early.jsonl", _records())
    label_check.main()
    blind = [json.loads(line) for line in (tmp_path / "check" / "blind.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [set(r) for r in blind] == [{"n", "part", "schema_id", "question"}] * 100
    key = common.read_jsonl(tmp_path / "check" / "key.jsonl")
    assert [r["n"] for r in key] == [r["n"] for r in blind] == list(range(1, 101))
