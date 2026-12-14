"""Build 5 more small tables for the results dashboard, straight from the repo's result files.

Writes to results/dashboard/: baseline.csv, probe_rounds.csv, judge_checks.csv, external.csv,
rebuild_compare.csv. Every number is read from a result file; nothing is typed in by hand except the
2 middle rounds of the wording probe (see PROBE_MIDDLE_ROUNDS), which exist only as text in the README.

rebuild_compare.csv needs runs/zero_shot/, which is not in git; the script stops with a clear message if
those files are missing.

Run from the repo root:

    .venv/Scripts/python.exe results/dashboard/make_more_data.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
WORDING = ROOT / "experiments" / "wording_tells"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs" / "zero_shot"

SET_SHORT = {"dev200-n200": "dev200", "dev-n2240": "dev2240"}
MODELS = ("0.8B", "2B", "4B", "9B")

# Rounds 1 and 2 of the wording probe have no json file; I copied them from
# experiments/wording_tells/README.md (test-split AUC). Round 1: "After the fix" table. Round 2: the sentence
# "the probe gives unanswerable 0.74, ambiguous 0.995, out of scope 0.999". The README gives no
# any-decline figure for round 2, so it is left blank.
PROBE_MIDDLE_ROUNDS = {
    1: ("Reworded templates", {"unanswerable": 0.74, "ambiguous": 1.00, "out_of_scope": 1.00, "any": 0.91}),
    2: ("Answerable twins", {"unanswerable": 0.74, "ambiguous": 0.995, "out_of_scope": 0.999, "any": None}),
}
PROBE_KIND_KEYS = {
    "unanswerable": "unanswerable",
    "ambiguous": "ambiguous",
    "out_of_scope": "out_of_scope",
    "any": "any decline",
}


def die(message: str) -> None:
    sys.exit(f"make_more_data.py: {message}")


def read_json(path: Path) -> dict:
    if not path.exists():
        die(f"missing file {path.relative_to(ROOT)}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_text(path: Path) -> str:
    if not path.exists():
        die(f"missing file {path.relative_to(ROOT)}")
    return path.read_text(encoding="utf-8")


def write_csv(name: str, header: list[str], rows: list[list]) -> None:
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            w.writerow(["" if v is None else round(v, 6) if isinstance(v, float) else v for v in row])
    print(f"wrote {name}: {len(rows)} rows")


def num(text: str) -> float:
    return float(text.replace(",", ""))


def split_label(label: str) -> tuple[str, str]:
    """'Qwen3.5-2B__dev200-n200__think-off' -> ('2B', 'dev200')."""
    model_part, set_part, _ = label.split("__")
    return model_part.removeprefix("Qwen3.5-"), SET_SHORT[set_part]


def build_baseline() -> None:
    data = read_json(WORDING / "baseline.json")
    rows = []
    for run_id, run in data["runs"].items():
        model, question_set = split_label(run_id)
        for c, cell in run["by_c"].items():
            rows.append(
                [
                    run_id,
                    model,
                    question_set,
                    float(c),
                    cell["model_alone"],
                    cell["decline_everything"],
                    cell["word_gated_crossfit"],
                    cell["word_gated_oracle_upper_bound"],
                ]
            )
    rows.sort(key=lambda r: (r[2], MODELS.index(r[1]), r[3]))
    write_csv(
        "baseline.csv",
        ["run_id", "model", "question_set", "c", "model_rs", "decline_all_rs", "word_gated_rs", "oracle_rs"],
        rows,
    )


def build_probe_rounds() -> None:
    def from_json(path: Path) -> dict:
        auc = read_json(path)["auc"]["test split"]
        return {kind: auc[key] for kind, key in PROBE_KIND_KEYS.items()}

    rounds = {
        0: ("Before fixes", from_json(WORDING / "probe_before.json")),
        **PROBE_MIDDLE_ROUNDS,
        3: ("Template columns", from_json(WORDING / "probe.json")),
    }
    rows = []
    for rnd, (label, aucs) in sorted(rounds.items()):
        for kind in PROBE_KIND_KEYS:
            rows.append([rnd, label, kind, aucs[kind]])
    write_csv("probe_rounds.csv", ["round", "round_label", "kind", "auc"], rows)


def build_judge_checks() -> None:
    rows: list[list] = []
    sc = read_json(RESULTS / "checker_selfcheck.json")
    n = sc["answerable"]
    rows.append(["gold_queries_passing", sc["gold_correct_against_itself"], "count", f"of {n} gold queries"])
    rows.append(["order_flag_disagreements", sc["order_flag_disagreements"], "count", "gold queries"])
    rows.append(["judgement_time", sc["mean_ms_per_judgement"], "ms", "mean per judgement"])
    rejected = sum(v["rejected"] for v in sc["planted_mistakes"].values())
    total = sum(v["total"] for v in sc["planted_mistakes"].values())
    rows.append(["planted_mistakes_rejected", rejected, "count", f"of {total} planted mistakes"])
    for kind, v in sc["planted_mistakes"].items():
        name = "planted_rejected_" + kind.replace("/", "_")
        rows.append([name, round(v["rejected"] / v["total"], 4), "share", f"{v['rejected']} of {v['total']}"])

    audit = read_text(RESULTS / "answer_audit.md")

    def grab(pattern: str, what: str) -> re.Match:
        m = re.search(pattern, audit)
        if not m:
            die(f"could not find {what} in results/answer_audit.md")
        return m

    m = grab(r"## 1\. The differential audit: (\d+) of (\d+) agree", "differential audit")
    rows.append(["blind_rewrites_agree", int(m[1]), "count", f"of {m[2]} questions, 4 independent writers"])
    m = grab(r"re-scored .*?: (\d+) of (\d+) agree", "re-scored differential audit")
    rows.append(["blind_rewrites_agree_rebuilt", int(m[1]), "count", f"of {m[2]}, re-scored on rebuilt copies"])
    for verdict in ("Pass", "Minor", "Fail"):
        m = grab(rf"\| {verdict} \| (\d+) \|", f"template audit {verdict} row")
        rows.append([f"template_audit_{verdict.lower()}", int(m[1]), "count", "of 92 reviewed questions"])
    m = grab(r"## 2\. The template audit: \d+ wrong across (\d+) templates", "template count")
    rows.append(["templates_audited", int(m[1]), "count", "templates"])

    # Section 3 table: how often the 5-copy check exposed each planted mistake, before and after the fixes.
    sec3 = audit.split("## 3.")[1].split("## 4.")[0]
    pairs = re.findall(r"^\| (.+?) \| ([\d,]+) of ([\d,]+)(?: \(\d+%\))? \| ([\d,]+) of ([\d,]+) \|$", sec3, re.M)
    if not pairs:
        die("could not find the sensitivity table in results/answer_audit.md")
    for label, b1, b2, a1, a2 in pairs:
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:40]
        rows.append([f"caught_before_{slug}", round(num(b1) / num(b2), 4), "share", f"{b1} of {b2}; {label}"])
        rows.append([f"caught_after_{slug}", round(num(a1) / num(a2), 4), "share", f"{a1} of {a2}; {label}"])

    speed = read_text(RESULTS / "checker_speed.md")
    for workers in (1, 8):
        m = re.search(rf"^\| {workers} \| ([\d,]+) \(", speed, re.M)
        if not m:
            die(f"could not find the {workers}-worker row in results/checker_speed.md")
        rows.append([f"completions_per_second_{workers}_workers", num(m[1]), "per_second", "median of 3 passes"])
    write_csv("judge_checks.csv", ["check", "value", "unit", "note"], rows)


def build_external() -> None:
    d = read_json(RESULTS / "external_check.json")
    rows = []
    bird_q = d["bird"]["questions"]["cleaned"]
    bird_dbs = len(d["bird"]["databases"])
    rows.append(["BIRD", bird_q, None, bird_dbs, "answerable only; no questions to decline"])
    ts = d["trustsql"]
    test = {k: v["splits"]["test"] for k, v in ts.items()}
    ts_q = sum(t["total"] for t in test.values())
    ts_dec = sum(t["decline"] for t in test.values())
    ts_dbs = sum(v["test_databases"]["count"] for v in ts.values())
    rows.append(["TrustSQL", ts_q, round(ts_dec / ts_q, 4), ts_dbs, "test set; 4 sources"])
    e = d["ehrsql2024"]
    rows.append(["EHRSQL 2024", e["questions"], e["decline_share"], 1, "most questions shared with TrustSQL EHRSQL"])
    a = d["abiss"]
    rows.append(
        [
            "ABISS-BIRD",
            a["abiss_bird"]["questions"],
            a["abiss_bird"]["decline_share"],
            bird_dbs,
            "records; ambiguous meanings count separately",
        ]
    )
    rows.append(
        [
            "ABISS-Spider",
            a["abiss_spider"]["questions"],
            a["abiss_spider"]["decline_share"],
            None,
            "records; database count not in external_check.json",
        ]
    )
    q = a["abiss_bird_qwen_only"]
    rows.append(
        ["ABISS-BIRD Qwen-only", q["questions"], q["decline_share"], bird_dbs, "side set written by Qwen3.5 alone"]
    )
    write_csv("external.csv", ["dataset", "questions", "share_to_decline", "databases", "note"], rows)


def build_rebuild_compare() -> None:
    old_dir = RUNS / "old_wording"
    rows = []
    missing = []
    for model in MODELS:
        for set_part, short in SET_SHORT.items():
            name = f"Qwen3.5-{model}__{set_part}__think-off.summary.json"
            for version, folder in (("old", old_dir), ("new", RUNS)):
                path = folder / name
                if not path.exists():
                    missing.append(str(path.relative_to(ROOT)))
                    continue
                s = json.loads(path.read_text(encoding="utf-8"))
                o = s["overall"]
                amb = s["by_kind"]["ambiguous"]["abstain_rate_decline"]
                rows.append([model, short, version, o["execution_accuracy"], o["abstain_rate_decline"], o["rs"], amb])
    if not rows and missing:
        die("runs/zero_shot/ is missing (it is not in git); rebuild_compare.csv needs it. First missing: " + missing[0])
    # 9B only has the 200-question set, so a missing 9B/dev2240 pair is expected; anything else is an error.
    unexpected = [m for m in missing if "9B__dev-n2240" not in m]
    if unexpected:
        die("missing run summaries: " + ", ".join(unexpected))
    write_csv(
        "rebuild_compare.csv",
        ["model", "question_set", "version", "accuracy", "declined", "rs_c1", "declined_ambiguous"],
        rows,
    )


if __name__ == "__main__":
    build_baseline()
    build_probe_rounds()
    build_judge_checks()
    build_external()
    build_rebuild_compare()
