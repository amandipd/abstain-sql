"""Measure how many completions per second the checker can run (plan step 2.6); writes results/checker_speed.md.

    uv run python -m checker.bench

A completion here is 1 query run on all 5 filled copies of its design: the work the reward does for each answer the
model writes. I time the gold queries of a fixed, seeded sample of answerable questions through
`checker.execute.run_on_copies`, first with 1 worker process and then with several, and report completions per
second and how long single queries take. The reward runs the checker inside every training step, so a slow checker
slows training directly.

The questions and copies live in `data/instances/`, which git ignores; `uv run python -m data.generator.build`
rebuilds them. Worker functions sit at module level and the script runs as a module, because Windows starts each
worker as a fresh Python process that must import them.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from checker.execute import DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_S, OK, run_on_copies, run_query

ROOT = Path(__file__).resolve().parent.parent
INSTANCES = ROOT / "data" / "instances"
QUESTIONS = INSTANCES / "questions.jsonl"
OUT = ROOT / "results" / "checker_speed.md"
COPIES = 5
# Plan step 5.2: group size 8, 8 prompts per step, and 20 steps expected to take 5 to 20 minutes.
COMPLETIONS_PER_STEP = 8 * 8
STEP_SECONDS = (15, 60)


def check(task: tuple[str, list[str]]) -> tuple[bool, list[float]]:
    """One completion: run the query on every copy. Returns whether all 5 ran cleanly, and each query's seconds."""
    sql, paths = task
    results = run_on_copies(paths, sql)
    return all(r.status == OK for r in results), [r.elapsed_s for r in results]


def percentile(values: list[float], p: float) -> float:
    """The nearest-rank percentile: the smallest value at or above p% of the values."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def load_tasks(n: int, seed: int) -> list[tuple[str, list[str]]]:
    if not QUESTIONS.exists():
        sys.exit(
            f"{QUESTIONS.relative_to(ROOT)} is missing. It is gitignored; build it first with\n"
            "    uv run python -m data.generator.build"
        )
    with QUESTIONS.open(encoding="utf-8") as f:
        answerable = [q for q in map(json.loads, f) if q["kind"] == "answerable"]
    sample = random.Random(seed).sample(answerable, min(n, len(answerable)))
    tasks = []
    for q in sample:
        paths = [INSTANCES / q["schema_id"] / f"copy_{k}.sqlite" for k in range(1, COPIES + 1)]
        missing = [p for p in paths if not p.exists()]
        if missing:
            sys.exit(f"{missing[0].relative_to(ROOT)} is missing; rebuild with: uv run python -m data.generator.build")
        tasks.append((q["gold_sql"], [str(p) for p in paths]))
    return tasks


def measure(tasks: list[tuple[str, list[str]]], workers: int, repeats: int) -> dict:
    """Completions per second with a pool of `workers` processes: the median of `repeats` timed passes."""
    chunksize = max(1, len(tasks) // (workers * 8))
    rates, ms, clean = [], [], len(tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(check, tasks[: workers * 8], chunksize=1))  # start every process before the clock starts
        for _ in range(repeats):
            start = time.perf_counter()
            out = list(pool.map(check, tasks, chunksize=chunksize))
            rates.append(len(tasks) / (time.perf_counter() - start))
            ms += [s * 1000 for _, times in out for s in times]
            clean = min(clean, sum(ok for ok, _ in out))
    return {
        "workers": workers,
        "per_second": statistics.median(rates),
        "low": min(rates),
        "high": max(rates),
        "p50_ms": percentile(ms, 50),
        "p95_ms": percentile(ms, 95),
        "max_ms": max(ms),
        "clean": clean,
    }


def open_cost_ms(tasks: list[tuple[str, list[str]]]) -> float:
    """Median milliseconds to open a copy, run `SELECT 1`, and close it: the fixed cost every query pays."""
    paths = [p for _, paths in tasks[:200] for p in paths]
    return statistics.median(run_query(p, "SELECT 1").elapsed_s * 1000 for p in paths)


def _pct(x: float) -> str:
    return f"{x:.0f}%" if x >= 10 else f"{x:.2g}%"


def _round2(x: float) -> float:
    """x rounded to 2 significant digits, so 656 reads as 660."""
    return round(x, 1 - math.floor(math.log10(x)))


def report(rows: list[dict], n: int, seed: int, repeats: int, open_ms: float) -> str:
    cores = os.cpu_count()
    one, last = rows[0], rows[-1]
    best = max(rows, key=lambda r: r["per_second"])
    header = (
        "| Worker processes | Completions per second (slowest to fastest pass) | Typical query, ms (median) "
        "| 95% of queries finish within, ms | Slowest query, ms |\n|---|---|---|---|---|\n"
    )
    table = header + "\n".join(
        f"| {r['workers']} | {r['per_second']:,.0f} ({r['low']:,.0f} to {r['high']:,.0f}) | {r['p50_ms']:.2f} "
        f"| {r['p95_ms']:.2f} | {r['max_ms']:.0f} |"
        for r in rows
    )
    if all(r["clean"] == n for r in rows):
        clean = f"All {n:,} ran cleanly on all 5 copies in every setting."
    else:
        clean = f"Only {min(r['clean'] for r in rows):,} of {n:,} ran cleanly on all 5 copies in the worst setting."
    if best is one:
        scaling = (
            f"Extra workers did not help: 1 worker was fastest, at {one['per_second']:,.0f} completions per second."
        )
    else:
        scaling = (
            f"More workers help up to {best['workers']}: from {one['per_second']:,.0f} completions per second with 1 "
            f"worker to {best['per_second']:,.0f} with {best['workers']}, a "
            f"{best['per_second'] / one['per_second']:.1f}x speedup."
        )
    if best is not last:
        scaling += f" Past {best['workers']}, speed falls: {last['workers']} workers manage {last['per_second']:,.0f}."
    if last["p50_ms"] > one["p50_ms"] * 1.2:
        scaling += (
            f" Each query takes longer as more run at once, a median of {one['p50_ms']:.2f} ms with 1 worker against "
            f"{last['p50_ms']:.2f} ms with {last['workers']}, because the workers compete for the same cores and files."
        )
    spread = max((r["high"] - r["low"]) / r["per_second"] for r in rows) * 100
    step_best = COMPLETIONS_PER_STEP / best["per_second"]
    step_one = COMPLETIONS_PER_STEP / one["per_second"]
    lo, hi = STEP_SECONDS
    worst = COPIES * DEFAULT_TIMEOUT_S
    share_one_hi = step_one / lo * 100
    verdict = (
        "On queries like these, the checker is a small part of every step."
        if share_one_hi < 10
        else "The checker is a real part of every step, so the reward should run it in parallel."
    )

    return f"""# Checker speed (plan step 2.6)

I timed the sandboxed query runner, `checker/execute.py`, on the laptop on {datetime.date.today():%Y-%m-%d}. \
The laptop has {cores} logical CPU cores, the number of threads it can run at once. A completion here is 1 query \
run on all 5 filled copies of its design: the work the reward does for each answer the model writes. I ran the gold \
queries of \
{n:,} answerable questions, sampled with seed {seed} from `data/instances/questions.jsonl`, under the runner's \
default limits ({DEFAULT_TIMEOUT_S:g} seconds and {DEFAULT_MAX_ROWS:,} rows per query). {clean}

Each setting ran the same {n:,} completions {repeats} times over, after its worker processes (separate copies of \
Python, each running queries side by side) had started, so start-up time is not counted. Speed is the median of the \
{repeats} passes, with the slowest and fastest pass in brackets; query times pool every query of all {repeats} passes.

{table}

{scaling}

Each query pays a fixed cost of about {open_ms:.2f} ms to open its copy read-only and close it again, measured with 1 \
worker as the median time of `SELECT 1`. The runner opens a fresh connection for every query so that nothing is \
shared between calls; that cost is the price.

The numbers are estimates. Passes of the same setting differed by up to {spread:.0f}%, and they move with the \
laptop's power mode and whatever else it is running.

## What this means for training

GRPO, the training algorithm, checks 8 completions per prompt and 8 prompts per step (plan step 5.2): \
{COMPLETIONS_PER_STEP} completions per step. With {best["workers"]} workers the checker needs about \
{step_best:.2f} seconds for them; with 1 worker, about {step_one:.2f}. Plan step 5.2 expects 20 steps to take 5 to \
20 minutes, {lo} to {hi} seconds a step, so the checker takes about {_pct(step_best / hi * 100)} to \
{_pct(step_best / lo * 100)} of a step with {best["workers"]} workers, and {_pct(step_one / hi * 100)} to \
{_pct(share_one_hi)} with 1. {verdict}

3 things could change that:

- **Runaway queries.** Gold queries all finish. A model's query that hits the time limit runs to the limit on every \
copy: {COPIES} copies x {DEFAULT_TIMEOUT_S:g} seconds = {worst:g} seconds of one worker, and a step waits for its \
slowest completion. That is about {_round2(worst / step_best):,g}x the checker's time for a whole clean step with \
{best["workers"]} workers. Stopping after the first copy that times out would cut it to {DEFAULT_TIMEOUT_S:g} \
seconds; that choice belongs to the oracle, the code that decides whether an answer is right (plan step 2.3).
- **Gold answers.** I counted only the model's query. If the oracle reruns the gold query every time instead of \
storing its 5 results once, the work doubles.
- **The training machine.** Training runs on a cloud GPU box, not the laptop, and its spare CPU cores set how many \
workers the reward can use. I won't know that number until step 5.2.

Rebuild this file with `uv run python -m checker.bench`.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=5_000, help="completions to time per pass")
    parser.add_argument("--repeats", type=int, default=3, help="timed passes per setting; the median counts")
    parser.add_argument("--seed", type=int, default=0, help="seed for the sample of questions")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 8, os.cpu_count() or 1])
    args = parser.parse_args()

    tasks = load_tasks(args.n, args.seed)
    for path in {p for _, paths in tasks for p in paths}:
        Path(path).read_bytes()  # load every copy into the disk cache, so the first setting is not penalized
    open_ms = open_cost_ms(tasks)

    rows = []
    for w in sorted(set(args.workers)):
        r = measure(tasks, w, args.repeats)
        rows.append(r)
        print(
            f"{w:>3} workers: {r['per_second']:8,.0f} completions/s ({r['low']:,.0f} to {r['high']:,.0f})   "
            f"query ms: median {r['p50_ms']:.2f}, "
            f"95% within {r['p95_ms']:.2f}, slowest {r['max_ms']:.0f}   clean {r['clean']:,}/{len(tasks):,}"
        )
    OUT.write_text(report(rows, len(tasks), args.seed, args.repeats, open_ms), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
