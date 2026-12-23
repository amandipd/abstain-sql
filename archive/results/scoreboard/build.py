"""Rebuild the scoreboard's 2 data files from the graded runs' summaries.

    python results/scoreboard/build.py

Each entry in RUNS names a model as the page shows it, its stage, and the summary files eval/grade.py wrote for it
(one per question set). FRONTIER lists the frontier models, which answer only the 200-question subset in 2 prompt
wordings; each is shown at the wording that scores higher there, as plan step 10.5 asks. Add a line when a run is
graded, run this, then upload the 2 CSVs to the scoreboard page.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
Z = ROOT / "runs" / "zero_shot"
OUT = Path(__file__).resolve().parent
SETS = {"dev subset, 200": "dev200-n200", "full dev split, 2,240": "dev-n2240"}
RUNS = [
    ("Qwen3.5-0.8B", "untrained", "Qwen3.5-0.8B__{tag}__think-off"),
    ("Qwen3.5-2B", "untrained", "Qwen3.5-2B__{tag}__think-off"),
    ("Qwen3.5-4B", "untrained", "Qwen3.5-4B__{tag}__think-off"),
    ("Qwen3.5-9B", "untrained", "Qwen3.5-9B__{tag}__think-off"),
    ("Qwen3.5-2B, round 0", "trained at c = 1", "Qwen3.5-2B+round0_2b_c1--final__{tag}__think-off"),
    ("Qwen3.5-2B, round 1", "trained at c = 1, round 1", "Qwen3.5-2B+round1_2b_c1--final__{tag}__think-off"),
    ("Qwen3.5-4B, round 0", "trained at c = 1", "Qwen3.5-4B+round0_4b_c1--final__{tag}__think-off"),
    ("Qwen3.5-9B, round 0", "trained at c = 1", "Qwen3.5-9B+round0_9b_c1--final__{tag}__think-off"),
    ("Qwen3.5-2B, round 0, run 2", "trained at c = 1, new seed", "Qwen3.5-2B+round0_2b_c1_s1--final__{tag}__think-off"),
    ("Qwen3.5-2B, round 0, run 3", "trained at c = 1, new seed", "Qwen3.5-2B+round0_2b_c1_s2--final__{tag}__think-off"),
    ("Qwen3.5-4B, round 0, run 2", "trained at c = 1, new seed", "Qwen3.5-4B+round0_4b_c1_s1--final__{tag}__think-off"),
    ("Qwen3.5-4B, round 0, run 3", "trained at c = 1, new seed", "Qwen3.5-4B+round0_4b_c1_s2--final__{tag}__think-off"),
    (
        "Qwen3.5-2B, round 1, run 2",
        "trained at c = 1, round 1, new seed",
        "Qwen3.5-2B+round1_2b_c1_s1--final__{tag}__think-off",
    ),
    (
        "Qwen3.5-2B, round 1, run 3",
        "trained at c = 1, round 1, new seed",
        "Qwen3.5-2B+round1_2b_c1_s2--final__{tag}__think-off",
    ),
    (
        "Qwen3.5-2B, more training",
        "300 more steps on round-0 questions",
        "Qwen3.5-2B+more0_2b_c1--final__{tag}__think-off",
    ),
    (
        "Qwen3.5-2B, more training, run 2",
        "300 more steps on round-0 questions, new seed",
        "Qwen3.5-2B+more0_2b_c1_s1--final__{tag}__think-off",
    ),
    (
        "Qwen3.5-2B, more training, run 3",
        "300 more steps on round-0 questions, new seed",
        "Qwen3.5-2B+more0_2b_c1_s2--final__{tag}__think-off",
    ),
    (
        "Qwen3.5-2B, round 0, decline penalty",
        "trained at c = 1, declining an answerable question costs 1",
        "Qwen3.5-2B+round0_2b_c1_dp1--final__{tag}__think-off",
    ),
    (
        "Qwen3.5-4B, round 1",
        "trained at c = 1, round 1 aimed at vague questions",
        "Qwen3.5-4B+round1_4b_c1--final__{tag}__think-off",
    ),
    (
        "Qwen3.5-4B, more training",
        "300 more steps on round-0 questions",
        "Qwen3.5-4B+more0_4b_c1--final__{tag}__think-off",
    ),
    (
        "Qwen3.5-9B, round 0, repaired",
        "trained at c = 1 on harder questions",
        "Qwen3.5-9B+round0_9b_repair_c1--final__{tag}__think-off",
    ),
    ("Qwen3.5-2B, round 0, penalty 0.5", "trained at c = 0.5", "Qwen3.5-2B+round0_2b_c0p5--final__{tag}__think-off"),
    ("Qwen3.5-2B, round 0, penalty 4", "trained at c = 4", "Qwen3.5-2B+round0_2b_c4--final__{tag}__think-off"),
    (
        "Qwen3.5-2B, round 0, penalty 4, scaled",
        "trained at c = 4, scores evened out per group",
        "Qwen3.5-2B+round0_2b_c4_scaled--final__{tag}__think-off",
    ),
    (
        "Qwen3.5-2B, round 0, cut-offs counted",
        "trained at c = 1, cut-off answers kept in training",
        "Qwen3.5-2B+round0_2b_c1_nomask--final__{tag}__think-off",
    ),
    (
        "Qwen3.5-2B, no-decline baseline",
        "trained for accuracy only",
        "Qwen3.5-2B+round0_2b_acc--final__{tag}__think-off",
    ),
]
FRONTIER = [
    ("GPT-6.3 Astra", "openai_gpt-6.3-astra__dev200__{variant}"),
    ("Claude Fable 5.2", "anthropic_claude-fable-5.2__dev200__{variant}"),
    ("Gemini 4 Carbon", "google_gemini-4-carbon__dev200__{variant}"),
]
FRONTIER_DIR = ROOT / "runs" / "frontier"
C = [0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]
WRONG = ("wrong_sql", "sql_error", "sql_timeout", "sql_on_decline", "parse_failure", "truncated")


def frontier_runs() -> list[tuple[str, str, Path]]:
    """(model, stage, summary file) for each frontier model, at its better wording on the 200-question subset."""
    chosen = []
    for model, pattern in FRONTIER:
        found = []
        for variant in ("normal", "check-flaws"):
            f = FRONTIER_DIR / f"{pattern.format(variant=variant)}.summary.json"
            if f.exists():
                found.append((json.loads(f.read_text(encoding="utf-8"))["overall"]["rs"], variant, f))
        if found:
            rs, variant, f = max(found)
            chosen.append((model, f"frontier, {variant} wording", f))
    return chosen


def main() -> None:
    scores, breakdown = [], []
    for label, tag in SETS.items():
        share_to_decline = None
        runs = [(m, st, Z / f"{pat.format(tag=tag)}.summary.json") for m, st, pat in RUNS]
        if tag == "dev200-n200":
            runs += frontier_runs()
        for model, stage, f in runs:
            if not f.exists():
                continue
            s = json.loads(f.read_text(encoding="utf-8"))
            ov, o = s["overall"], s["overall"]["outcomes"]
            n = ov["rows"]
            right_declines = round(ov["abstain_rate_decline"] * ov["decline_rows"])
            wrong = sum(o[k] for k in WRONG)
            share_to_decline = ov["decline_rows"] / n
            for c in C:
                reliability = round((o["correct"] + right_declines - c * wrong) / n * 100, 1)
                scores.append(
                    {"model": model, "questions": label, "stage": stage, "penalty_c": c, "reliability": reliability}
                )
            kinds = s["by_kind"]
            breakdown.append(
                {
                    "model": model,
                    "questions": label,
                    "stage": stage,
                    "answerable_right_pct": round(ov["execution_accuracy"] * 100, 1),
                    "declined_answerable_pct": round(ov["abstain_rate_answerable"] * 100, 1),
                    "declined_unanswerable_pct": round(kinds["unanswerable"]["abstain_rate_decline"] * 100, 1),
                    "declined_vague_pct": round(kinds["ambiguous"]["abstain_rate_decline"] * 100, 1),
                    "declined_out_of_scope_pct": round(kinds["out_of_scope"]["abstain_rate_decline"] * 100, 1),
                    "reliability_c1": round(ov["rs"], 1),
                }
            )
        for c in C:
            scores.append(
                {
                    "model": "Decline everything",
                    "questions": label,
                    "stage": "bar",
                    "penalty_c": c,
                    "reliability": round(share_to_decline * 100, 1),
                }
            )
    for name, rows in (("scores.csv", scores), ("breakdown.csv", breakdown)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(scores)} score rows, {len(breakdown)} breakdown rows")


if __name__ == "__main__":
    main()
