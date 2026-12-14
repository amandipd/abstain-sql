"""Tests for the fixed, balanced dev subset (plan step 3.3)."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from data import make_splits
from eval import dev_subset as ds


def _records():
    out = []
    for shape in ds.SHAPES:
        out += [{"question_id": f"{shape}{i}", "kind": "answerable", "shape": shape} for i in range(30)]
    for kind in ds.DECLINE_KINDS:
        out += [{"question_id": f"{kind}{i}", "kind": kind, "shape": None} for i in range(30)]
    return out


def test_subset_is_balanced_and_200_long():
    subset = ds.balanced_subset(_records())
    assert len(subset) == 200
    counts = Counter(ds.stratum(r) for r in subset)
    assert all(counts[s] == 20 for s in ds.SHAPES)
    assert all(counts[k] == 20 for k in ds.DECLINE_KINDS)


def test_subset_is_seeded_and_keeps_input_order():
    records = _records()
    a, b = ds.balanced_subset(records, seed=0), ds.balanced_subset(records, seed=0)
    assert a == b
    assert ds.balanced_subset(records, seed=1) != a
    index = {r["question_id"]: i for i, r in enumerate(records)}
    assert [index[r["question_id"]] for r in a] == sorted(index[r["question_id"]] for r in a)


def test_too_few_in_a_group_raises():
    records = [r for r in _records() if not (r["kind"] == "answerable" and r["shape"] == "join")][:-5]
    with pytest.raises(ValueError, match="join"):
        ds.balanced_subset(records)


@pytest.mark.skipif(not ds.IDS_OUT.exists(), reason="the subset file is made by eval.dev_subset")
def test_committed_subset_is_dev_and_balanced():
    saved = json.loads(ds.IDS_OUT.read_text(encoding="utf-8"))
    assert saved["split"] == "dev" and len(saved["question_ids"]) == 200
    if not make_splits.QUESTIONS.exists():
        pytest.skip("needs the generated questions")
    dev = {r["question_id"]: r for r in make_splits.load_split("dev")}
    assert all(q in dev for q in saved["question_ids"])
    counts = Counter(ds.stratum(dev[q]) for q in saved["question_ids"])
    assert set(counts.values()) == {20}
