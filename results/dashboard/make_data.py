"""Rebuild the dashboard's 4 data tables from the graded runs in runs/zero_shot/.

The dashboard page reads 5 CSV files: runs.csv, by_shape.csv,
by_kind.csv, and outcomes.csv come from this script; costs.csv is copied by hand from results/spend.md. Each
run's `*.summary.json` and `*.graded.jsonl` come from eval/grade.py, so rerun that first for any new run.

Run from the repo root:

    uv run python results/dashboard/make_data.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "zero_shot"
OUT = Path(__file__).resolve().parent

SETS = {"dev-n50": "Test drive (50)", "dev200-n200": "Balanced 200", "dev-n2240": "Full practice set (2,240)"}
SHORT = {"dev-n50": "dev50", "dev200-n200": "dev200", "dev-n2240": "dev2240"}
ORDER = {"0.8B": 0, "2B": 1, "4B": 2, "9B": 3}
PENALTIES = (0.5, 1, 4, 10)


def reliability(graded: list[dict], c: float) -> float:
    """TrustSQL's RS(c) times 100: +1 right answer or right decline, 0 declining an answerable question, -c else."""
    total = 0.0
    for r in graded:
        if r["outcome"] == "correct":
            total += 1
        elif r["outcome"] == "abstained":
            total += 1 if r["kind"] != "answerable" else 0
        else:
            total -= c
    return round(100 * total / len(graded), 1)


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    runs, shapes, kinds, outcomes = [], [], [], []
    for summary_path in sorted(RUNS.glob("Qwen3.5-*.summary.json")):
        name = summary_path.name.removesuffix(".summary.json")
        model, set_key, think = name.removeprefix("Qwen3.5-").split("__")
        if set_key not in SETS:
            continue
        thinking = "on" if think.startswith("think-on") else "off"
        cap = 4096 if "cap4096" in think else 1024
        run_id = f"{model}_{SHORT[set_key]}_{thinking}" + ("-cap4096" if cap == 4096 else "")
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        o = s["overall"]
        graded = [json.loads(line) for line in summary_path.with_name(name + ".graded.jsonl").open(encoding="utf-8")]
        label = SETS[set_key]
        runs.append(
            {
                "run_id": run_id,
                "model": model,
                "size_b": float(model[:-1]),
                "question_set": label,
                "questions": o["rows"],
                "thinking": thinking,
                "token_cap": cap,
                "accuracy_pct": round(100 * o["execution_accuracy"], 1),
                "declined_pct": round(100 * o["abstain_rate_decline"], 1),
                "declined_answerable_pct": round(100 * o["abstain_rate_answerable"], 1),
                "usable_format_pct": round(100 * o["parse_rate"], 1),
                "wrong_among_answered_pct": round(100 * o["selective_risk"], 1),
                **{f"rs_c{str(c).replace('.', '_')}": reliability(graded, c) for c in PENALTIES},
                "decline_all_rs": round(100 * o["decline_rows"] / o["rows"], 1),
                "mean_tokens": round(o["tokens_mean"]),
                "cut_off_pct": round(100 * o["truncation_rate"], 1),
                "loops": o["loops"],
            }
        )
        base = {"run_id": run_id, "model": model, "question_set": label, "thinking": thinking}
        for shape, v in s["answerable_by_shape"].items():
            if v.get("execution_accuracy") is not None:
                shapes.append({**base, "shape": shape, "accuracy_pct": round(100 * v["execution_accuracy"], 1)})
        for kind, v in s["by_kind"].items():
            if kind != "answerable":
                kinds.append(
                    {
                        **base,
                        "kind": kind.replace("_", " "),
                        "declined_pct": round(100 * v["abstain_rate_decline"], 1),
                        "questions": v["rows"],
                    }
                )
        for outcome, n in (o.get("outcomes") or {}).items():
            outcomes.append({**base, "outcome": outcome, "count": n})
    runs.sort(key=lambda r: (r["questions"], ORDER[r["model"]], r["thinking"], r["token_cap"]))
    write(OUT / "runs.csv", runs)
    write(OUT / "by_shape.csv", shapes)
    write(OUT / "by_kind.csv", kinds)
    write(OUT / "outcomes.csv", outcomes)
    print(f"{len(runs)} runs -> {OUT}")


if __name__ == "__main__":
    main()
