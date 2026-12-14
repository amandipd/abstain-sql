# Results dashboard: untrained Qwen3.5 on SQL

This folder holds the data and page behind the dashboard "Untrained Qwen3.5 SQL results". It covers every Modal run of steps 3.2 and 3.3: 16 runs of the untrained 0.8B, 2B, 4B, and 9B models on 3 question sets, graded by `eval/grade.py`. The step 3.3 runs (200 and 2,240 questions) are the 2026-12-14 reruns on the rebuilt questions; the 50-question test drive of step 3.2 ran on the questions from before the rebuild and stays as a record.

| File | What it holds |
|---|---|
| `runs.csv` | 1 row per run: accuracy, decline rate, format, reliability at 4 penalties, length |
| `by_shape.csv` | Share of answerable questions right, per run and kind of SQL query |
| `by_kind.csv` | Share of unanswerable, ambiguous, and out-of-scope questions declined, per run |
| `outcomes.csv` | How many answers in each run fell into each grading outcome |
| `costs.csv` | Modal credit per step, copied by hand from `results/spend.md` |
| `index.html` | The dashboard page: 4 headline numbers, 7 charts, and a table of every run |

Reliability is TrustSQL's RS(c): +1 for a right answer or a right decline, 0 for declining an answerable question, −c for anything wrong, unreadable, or cut off, averaged and times 100. `decline_all_rs` is what declining every question would score on that set.

`make_data.py` rebuilds the first 4 CSVs from the graded runs in `runs/zero_shot/`, which stay out of git; the page itself only runs inside the dashboard, which supplies `dash` and `d3`. The written findings are in `results/zero_shot_test_drive.md` and `results/before_scores.md`.
