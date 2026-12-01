# Checker speed (plan step 2.6)

I timed the sandboxed query runner, `checker/execute.py`, on the laptop on 2026-12-01. The laptop has 22 logical CPU cores, the number of threads it can run at once. A completion here is 1 query run on all 5 filled copies of its design: the work the reward does for each answer the model writes. I ran the gold queries of 5,000 answerable questions, sampled with seed 0 from `data/instances/questions.jsonl`, under the runner's default limits (3 seconds and 10,000 rows per query). All 5,000 ran cleanly on all 5 copies in every setting.

Each setting ran the same 5,000 completions 3 times over, after its worker processes (separate copies of Python, each running queries side by side) had started, so start-up time is not counted. Speed is the median of the 3 passes, with the slowest and fastest pass in brackets; query times pool every query of all 3 passes.

| Worker processes | Completions per second (slowest to fastest pass) | Typical query, ms (median) | 95% of queries finish within, ms | Slowest query, ms |
|---|---|---|---|---|
| 1 | 600 (592 to 611) | 0.30 | 0.49 | 6 |
| 4 | 2,095 (2,058 to 2,114) | 0.35 | 0.55 | 12 |
| 8 | 2,770 (2,053 to 2,830) | 0.56 | 1.10 | 13 |
| 22 | 1,002 (980 to 1,084) | 4.11 | 5.61 | 31 |

More workers help up to 8: from 600 completions per second with 1 worker to 2,770 with 8, a 4.6x speedup. Past 8, speed falls: 22 workers manage 1,002. Each query takes longer as more run at once, a median of 0.30 ms with 1 worker against 4.11 ms with 22, because the workers compete for the same cores and files.

Each query pays a fixed cost of about 0.20 ms to open its copy read-only and close it again, measured with 1 worker as the median time of `SELECT 1`. The runner opens a fresh connection for every query so that nothing is shared between calls; that cost is the price.

The numbers are estimates. Passes of the same setting differed by up to 28%, and they move with the laptop's power mode and whatever else it is running.

## What this means for training

GRPO, the training algorithm, checks 8 completions per prompt and 8 prompts per step (plan step 5.2): 64 completions per step. With 8 workers the checker needs about 0.02 seconds for them; with 1 worker, about 0.11. Plan step 5.2 expects 20 steps to take 5 to 20 minutes, 15 to 60 seconds a step, so the checker takes about 0.039% to 0.15% of a step with 8 workers, and 0.18% to 0.71% with 1. On queries like these, the checker is a small part of every step.

3 things could change that:

- **Runaway queries.** Gold queries all finish. A model's query that hits the time limit runs to the limit on every copy: 5 copies x 3 seconds = 15 seconds of one worker, and a step waits for its slowest completion. That is about 650x the checker's time for a whole clean step with 8 workers. Stopping after the first copy that times out would cut it to 3 seconds; that choice belongs to the oracle, the code that decides whether an answer is right (plan step 2.3).
- **Gold answers.** I counted only the model's query. If the oracle reruns the gold query every time instead of storing its 5 results once, the work doubles.
- **The training machine.** Training runs on a cloud GPU box, not the laptop, and its spare CPU cores set how many workers the reward can use. I won't know that number until step 5.2.

Rebuild this file with `uv run python -m checker.bench`.
