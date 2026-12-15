# What the whole project costs, 2026-12-14

I priced every planned piece of work from the smoke test's measured speed (`results/smoke_test.md`), not from the planning guesses in `results/spend.md`. Every figure is an estimate except the amount already spent. I give 2 prices for GPU work: Modal, where the $30 of free credit a month pays, and RunPod, a cheaper GPU rental site that would be paid in cash.

## What one training run costs

A run is 300 training steps on one A100 GPU, about 4 minutes of model loading included.

| Model | Seconds per step | Hours per run | Modal ($2.91 an hour) | RunPod ($1.79 an hour) |
|---|---|---|---|---|
| 0.8B | about 20 | about 1.8 | about $5.15 | about $3.17 |
| 2B (main model) | about 25 | about 2.2 | about $6.29 | about $3.87 |
| 4B | about 48 | about 4.1 | about $11.80 | about $7.27 |

## Already spent

About $4.10 of Modal credit, $0 cash: the zero-shot "before" scores, the dry run, and the smoke test.

## GPU work still to do

| Piece | What it is | Runs | Modal | RunPod |
|---|---|---|---|---|
| First 2 real runs (Phase 6) | The 2B trained once with no reward for declining, once at c = 1 | 2 | about $13 | about $8 |
| Improvement rounds (Phase 7) | Up to 3 rounds on the 2B, 3 repeats each with different randomness | 9 | about $57 | about $35 |
| Penalty sweep (Phase 12) | The 2B at a lower and a higher penalty for wrong answers, plus 1 variant | 3 | about $19 | about $12 |
| Other sizes | The 0.8B and the 4B: 4 runs each | 8 | about $68 | about $42 |
| Scoring the models | Every model answering the dev and test questions after each round | many short ones | about $5–15 | about $5–15 |
| **GPU total** | | **22** | **about $161–171** | **about $101–111** |

The scoring row is a guess I have not re-measured; scoring passes so far cost cents each. The 0.8B and 4B together cost more than every 2B run combined, because the 4B is slow and the 0.8B barely beats the 2B's speed.

## Frontier models (cash)

The frontier models (one Claude, one GPT-6, Gemini 3.1 Pro) answer the same questions through each company's API, which charges per token read and written. I send them in bulk at the half-price batch rate, with reasoning off.

| Piece | What it is | Cost for all 3 models |
|---|---|---|
| Gate G6 check (Phase 7) | 200 dev questions each | about $3–12 |
| Test-split comparison (Phase 10) | 2,240 test questions each | about $24–60 |
| **Frontier total** | | **about $27–72** |

## Totals

| Path | GPU | Frontier | Total |
|---|---|---|---|
| All GPU work on Modal | about $161–171 (free credit) | about $27–72 (cash) | about $188–243 |
| All GPU work on RunPod | about $101–111 (cash) | about $27–72 (cash) | about $128–183 |

The cash difference is larger than the totals suggest. On Modal, if the $30 a month credit holds, the GPU work costs no cash but takes about 5 to 6 months of credit, and the cash is only the frontier models, about $27–72. On RunPod, everything is cash, about $128–183, but the GPU work can finish in weeks.

## Optional extras, not in the totals

| Extra | What it adds | Modal | RunPod or API |
|---|---|---|---|
| 5 answers per question from each frontier model | A confidence score from how often its 5 answers agree (decision D11) | n/a | about $96–240 |
| Held-out topic rotation (decision D9) | 5 more 2B runs, each holding out a different topic | about $31 | about $19 |
| Outside benchmarks for the frontier models | TrustSQL, EHRSQL, ABISS, BIRD; ABISS alone is about 4 times the test split | not priced | not priced |
| LLM-written questions ablation | Training on questions a language model wrote instead of my templates | not priced | not priced |

## What would bring it down

1. A faster training step. The 0.8B is only 20% faster per step than the 2B, so a large share of each step is probably fixed work outside the model, such as grading on 2 CPU cores. Every GPU row above shrinks if that is cut.
2. A cheaper model from each frontier company, such as Sonnet in place of Opus.
3. Fewer repeats: 2 repeats per round instead of 3 saves 3 runs, about $19 on Modal.
4. Shorter runs where the reward has stopped climbing before step 300.

## A plan under $90 (added the same day)

2 readings of "under $90". Cash under $90 already holds on the Modal path: the GPU work draws on the free credit, and the cash is only the frontier models, about $27–72. Total list price under $90 needs cuts. The lean plan below gets there on RunPod's prices; each cut names what it costs the paper.

| Piece | Full plan | Lean plan | Lean cost (RunPod) | What the paper loses |
|---|---|---|---|---|
| First 2 real 2B runs | 2 runs | 2 runs | about $8 | nothing |
| 2B improvement rounds | 3 rounds x 3 repeats | 3 rounds x 1, then 2 extra repeats of the last round only | about $19 | spread across repeats is measured on the final model only |
| 2B penalty sweep | 3 runs | 2 runs (low and high penalty) | about $8 | the rescaled-reward variant |
| 0.8B and 4B | 4 runs each | 2 runs each (no-decline baseline and final data at c = 1) | about $21 | the size comparison covers the end point, not every round |
| Scoring | about $5–15 | about $5 | about $5 | nothing; scoring passes cost cents |
| Frontier models | 2,240 test questions, top models | 200-question check plus 2,240 test questions on each company's mid-size model (such as Sonnet) | about $15–35 (estimate) | the comparison is against mid-size frontier models, which a reviewer may call weaker |
| **Total** | **about $128–183** | | **about $76–96** | |

Only part of that range clears $90, so the lean plan needs one of 2 more things to be safe. The speed-up test: about 15 seconds of each 25-second step looks like fixed work outside the model, and cutting a third of each step's time would bring the training rows from about $56 to about $37, for a total of about $57–77. Or 200-step runs where the reward has flattened, which cuts training by about a third on its own. Both together put the total near $50–65.
