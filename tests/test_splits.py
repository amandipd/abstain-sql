"""Tests for the topic split (plan step 3.1)."""

from __future__ import annotations

import json

import pytest

from data import make_splits as ms

TOPICS = {f"fam{i}": [f"t{i}_{j}" for j in range(10)] for i in range(4)}


def test_every_topic_lands_in_exactly_one_split():
    assignment = ms.assign(TOPICS, "fam0")
    index = ms.topic_index(assignment)
    assert set(index) == {(f, t) for f, names in TOPICS.items() for t in names}


def test_held_out_family_goes_whole_to_held_out():
    assignment = ms.assign(TOPICS, "fam2")
    assert assignment[ms.HELD_OUT] == {"fam2": sorted(TOPICS["fam2"])}
    for split in ms.PER_FAMILY:
        assert "fam2" not in assignment[split]


def test_each_other_family_gives_4_2_2_2():
    assignment = ms.assign(TOPICS, "fam0")
    for family in ("fam1", "fam2", "fam3"):
        sizes = {s: len(assignment[s][family]) for s in ms.PER_FAMILY}
        assert sizes == ms.PER_FAMILY


def test_same_seed_same_split_and_seed_matters():
    assert ms.assign(TOPICS, "fam0", seed=0) == ms.assign(TOPICS, "fam0", seed=0)
    assert any(ms.assign(TOPICS, "fam0", seed=s) != ms.assign(TOPICS, "fam0", seed=0) for s in range(1, 6))


def test_split_ignores_topic_order_in_the_file():
    reordered = {f: list(reversed(names)) for f, names in TOPICS.items()}
    assert ms.assign(reordered, "fam1") == ms.assign(TOPICS, "fam1")


def test_unknown_held_out_family_raises():
    with pytest.raises(ValueError, match="unknown family"):
        ms.assign(TOPICS, "nope")


def test_wrong_topic_count_raises():
    short = {**TOPICS, "fam3": TOPICS["fam3"][:9]}
    with pytest.raises(ValueError, match="9 topics"):
        ms.assign(short, "fam0")


def test_repeated_topic_names_raise():
    dup = {**TOPICS, "fam3": ["x"] * 10}
    with pytest.raises(ValueError, match="repeated"):
        ms.assign(dup, "fam0")


def test_topic_in_two_splits_raises():
    with pytest.raises(ValueError, match="is in"):
        ms.topic_index({"train": {"f": ["a"]}, "test": {"f": ["a"]}})


def _records(assignment):
    out = []
    for by_family in assignment.values():
        for family, names in by_family.items():
            for name in names:
                out.append({"family": family, "topic": name, "kind": "answerable"})
                out.append({"family": family, "topic": name, "kind": "ambiguous"})
    return out


def test_manifest_counts_and_split_of():
    assignment = ms.assign(TOPICS, "fam0")
    records = _records(assignment)
    man = ms.manifest(records, assignment, "fam0", 0)
    assert man["counts"]["train"] == {"ambiguous": 12, "answerable": 12, "questions": 24}
    assert man["counts"][ms.HELD_OUT]["questions"] == 20
    assert all(ms.split_of(r, man) in ms.SPLITS for r in records)


def test_manifest_rejects_question_without_a_split():
    assignment = ms.assign(TOPICS, "fam0")
    records = [*_records(assignment), {"family": "fam9", "topic": "x", "kind": "answerable"}]
    with pytest.raises(ValueError, match="no split"):
        ms.manifest(records, assignment, "fam0", 0)


def test_load_split_round_trip(tmp_path):
    assignment = ms.assign(TOPICS, "fam0")
    records = _records(assignment)
    questions = tmp_path / "q.jsonl"
    questions.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    man_path = tmp_path / "s.json"
    man_path.write_text(json.dumps(ms.manifest(records, assignment, "fam0", 0)), encoding="utf-8")
    loaded = {s: ms.load_split(s, man_path, questions) for s in ms.SPLITS}
    assert sum(len(v) for v in loaded.values()) == len(records)
    assert {(r["family"], r["topic"]) for r in loaded["test"]} == {
        (f, t) for f, names in assignment["test"].items() for t in names
    }
    with pytest.raises(ValueError, match="unknown split"):
        ms.load_split("nope", man_path, questions)


def test_committed_manifest_matches_families_yaml():
    """data/splits/splits.json is what the script makes from families.yaml today."""
    man = ms.load_manifest()
    expected = ms.assign(ms.family_topics(), man["held_out_family"], man["seed"])
    assert man["held_out_family"] == ms.HELD_OUT_FAMILY
    assert man["splits"] == expected
    assert man["topics_per_family"] == ms.PER_FAMILY


@pytest.mark.skipif(not ms.QUESTIONS.exists(), reason="needs the generated questions")
def test_real_split_sizes_and_no_design_crosses_splits():
    man = ms.load_manifest()
    records = ms.read_questions()
    split_of_design: dict[str, str] = {}
    for r in records:
        split = ms.split_of(r, man)
        assert split_of_design.setdefault(r["schema_id"], split) == split
    assert man["counts"]["train"]["questions"] == 4480
    for split in ("dev", "calibration", "test", ms.HELD_OUT):
        assert man["counts"][split]["questions"] == 2240
        assert man["counts"][split]["answerable"] == 1600
