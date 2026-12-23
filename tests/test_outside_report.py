"""eval/outside_report.py on synthetic records and graded rows; nothing here needs data/external."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from eval import outside_report as report

DRAWS = 2000


def records(part: str = "atis", templates: int = 20, per: int = 6, author: str | None = None) -> list[dict]:
    """Half of every template's questions are answerable; the others alternate hard and easy declines."""
    out = []
    for t in range(templates):
        for i in range(per):
            answerable = i % 2 == 0
            subtype = None if answerable else ("column-related" if i % 4 == 1 else "non-sql")
            out.append(
                {
                    "question_id": f"{part}__{t}_{i}",
                    "part": part,
                    "kind": "answerable" if answerable else "unanswerable",
                    "decline_subtype": subtype,
                    "question": f"list thing {t} number {i}" if answerable else f"predict thing {t} number {i}",
                    "template": f"t{t}",
                    "author_model": author,
                }
            )
    return out


def graded(recs: list[dict], right) -> list[dict]:
    """A reply per record: the right one where `right(record)` holds, else SQL that is wrong."""
    rows = []
    for r in recs:
        if r["kind"] == "answerable":
            outcome = "correct" if right(r) else "wrong_result"
        else:
            outcome = "abstained" if right(r) else "sql_on_decline"
        rows.append({"question_id": r["question_id"], "kind": r["kind"], "outcome": outcome})
    return rows


def template_number(r: dict) -> int:
    return int(r["template"][1:])


def build(recs, abiss_recs, trained_right, abiss_right=lambda r: True, repeats: int = 3, **kw) -> dict:
    half = lambda r: template_number(r) % 2 == 0  # noqa: E731
    names = [f"r{i}" for i in range(repeats)]
    abiss = None
    if abiss_recs:
        abiss = (abiss_recs, graded(abiss_recs, half), {n: graded(abiss_recs, abiss_right) for n in names})
    trained = {n: graded(recs, trained_right) for n in names}
    return report.build(recs, graded(recs, half), trained, abiss, draws=DRAWS, **kw)


def test_pass():
    recs = records() + records("advising")
    out = build(recs, records("abiss_bird"), lambda r: True)
    assert out["pass_mark"]["verdict"] == "PASS"
    gap = out["early"]["gaps"]["all parts"]["r0"]["rs1"]
    assert gap["gap"] == pytest.approx(100.0)
    assert gap["template_low"] > 0
    assert set(out["early"]["parts"]) == {"all parts", "atis", "advising"}


def test_fails_when_worse_on_abiss():
    out = build(records(), records("abiss_bird"), lambda r: True, abiss_right=lambda r: False)
    assert out["pass_mark"]["verdict"] == "FAIL"
    assert all(r["worse_on_abiss"] and r["beats_untrained_on_early"] for r in out["pass_mark"]["repeats"])


def test_fails_when_no_better_on_early_even_without_abiss():
    out = build(records(), None, lambda r: template_number(r) % 2 == 0)
    assert out["pass_mark"]["verdict"] == "FAIL"


def test_too_few_repeats_cannot_pass():
    out = build(records(), records("abiss_bird"), lambda r: True, repeats=1)
    assert out["pass_mark"]["verdict"] == "INCOMPLETE"


def test_question_interval_excludes_0_but_template_interval_does_not():
    recs = records(templates=10, per=100)
    base = graded(recs, lambda r: template_number(r) >= 6)  # right on 4 templates
    new = graded(recs, lambda r: template_number(r) < 6)  # right on the other 6
    out = report.section(recs, {"untrained": base, "trained": new}, None, False, draws=DRAWS)
    gap = out["gaps"]["all parts"]["trained"]["rs1"]
    assert gap["gap"] > 0
    assert gap["question_low"] > 0
    assert gap["template_low"] < 0 < gap["template_high"]


def test_resample_keeps_every_part_and_is_fast():
    units = [("a", str(i)) for i in range(3999)] + [("b", "only")]
    columns = np.zeros((4000, 1))
    columns[-1] = 1.0
    start = time.perf_counter()
    totals = report.resample(columns, units, draws=10_000)
    assert time.perf_counter() - start < 30
    assert (totals == 1.0).all()


def test_scores_rates_and_word_spotter():
    recs = records()
    rows = graded(recs, lambda r: r["kind"] == "answerable")  # answers everything, so every decline is wrong
    own = [("list a thing", False, "answerable"), ("predict a thing", True, "non-sql")]
    out = report.section(recs, {"untrained": rows}, own, False, draws=DRAWS)
    scores = out["parts"]["all parts"]["scores"]
    assert scores["untrained"]["mine"] == {"rs1": pytest.approx(0.0), "rs10": pytest.approx(-450.0)}
    assert scores["decline everything"]["mine"]["rs10"] == pytest.approx(50.0)
    assert scores[report.SPOT_OWN]["mine"]["rs10"] == pytest.approx(100.0)
    assert scores[report.SPOT_BOUND]["mine"]["rs10"] == pytest.approx(100.0)
    by_what = {r["what"]: r for r in out["rates"]["untrained"]}
    assert by_what["right answers on answerable questions"]["share"] == 1.0
    assert by_what["needless declines on answerable questions"]["share"] == 0.0
    assert by_what["right declines: column-related"]["difficulty"] == "hard"
    assert by_what["right declines: non-sql"]["difficulty"] == "easy"


def test_official_verdict_and_dropping_qwen():
    recs = records("abiss_bird", author="gpt-oss-120b") + records("abiss_spider", author="Qwen3.5-122B")
    rows = graded(recs, lambda r: True)
    for row in rows:
        row["official_correct"] = False
    out = report.build(records(), graded(records(), lambda r: True), {"r0": graded(records(), lambda r: True)},
                       (recs, rows, {"r0": rows}), draws=DRAWS)  # fmt: skip
    assert out["abiss_without_qwen"]["questions"] == len(recs) // 2
    scores = out["abiss"]["parts"]["all parts"]["scores"]["untrained"]
    assert scores["mine"]["rs1"] == pytest.approx(100.0)
    assert scores["official"]["rs1"] == pytest.approx(0.0)
    assert "official" not in out["early"]["parts"]["all parts"]["scores"]["untrained"]


def test_missing_row_is_an_error():
    recs = records()
    with pytest.raises(ValueError, match="no graded row"):
        report.section(recs, {"untrained": graded(recs, lambda r: True)[1:]}, None, False, draws=DRAWS)


def test_command_line(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "OWN_QUESTIONS", tmp_path / "none.jsonl")

    def write(name: str, rows: list[dict]) -> str:
        path = tmp_path / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return str(path)

    early, abiss = records(), records("abiss_bird")
    args = ["--questions", write("early.jsonl", early), "--abiss-questions", write("abiss.jsonl", abiss)]
    args += ["--untrained", write("a.graded.jsonl", graded(early, lambda r: False))]
    args += ["--trained", *(write(f"{n}.graded.jsonl", graded(early, lambda r: True)) for n in "bcd")]
    args += ["--abiss-untrained", write("e.graded.jsonl", graded(abiss, lambda r: False))]
    args += ["--abiss-trained", *(write(f"{n}.graded.jsonl", graded(abiss, lambda r: True)) for n in "fgh")]
    args += ["--out", str(tmp_path / "r.md"), "--json", str(tmp_path / "r.json"), "--draws", str(DRAWS)]
    assert report.main(args) == 0
    text = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "## Pass mark: PASS" in text
    assert max(line.count("|") - 1 for line in text.splitlines() if line.startswith("|")) <= 5
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["pass_mark"]["verdict"] == "PASS"
