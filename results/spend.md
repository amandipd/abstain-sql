# Spend log

Every dollar this project spends goes here, the day it is spent. The core budget is $30–50 of cash, covering cloud GPU time on Modal or RunPod and the API calls to frontier models. The estimates below include training 3 model sizes, extra seeds, and 3 frontier baselines. Nothing above $1 gets spent before the smoke test passes (gate G2), and every cloud session and API batch gets an explicit go-ahead before it starts.

**Spent so far: about $24.70 cash (estimate: about $19.80 of Thunder GPU time over 6 machines, all deleted, and about $4.90 of OpenRouter frontier calls, before card fees), plus about $7.85 of Modal credit, against a $30–50 core cash budget.**

## Sessions

One line per cloud session or API batch. Dollars are the list price, even when Modal's free credit pays; I mark those "(credit)" so both the true cost and the cash cost stay visible.

| Date | Platform and GPU | Minutes | Dollars | Purpose |
|---|---|---|---|---|
| 2026-12-11 | Modal, L4 | about 15 | about 0.25 (credit, estimate) | Step 3.2 test drive, 0.8B and 4B, stopped before finishing: 1 failed install, 1 failed engine start (FlashInfer sampler needs nvcc; fixed with VLLM_USE_FLASHINFER_SAMPLER=0), then stopped by hand. No answers saved. Dollars estimated from Modal list prices; check the dashboard. |
| 2026-12-12 | Modal, L4 (0.8B, 2B, 4B) and L40S (9B) | about 34 | about 0.72 (credit, upper bound) | Step 3.2 test drive: 4 Qwen3.5 sizes, 50 dev questions each, thinking on and off. All finished. Results in results/zero_shot_test_drive.md. |
| 2026-12-12 | Modal, L4 | about 5 | about 0.08 (credit, upper bound) | Step 3.2: 2B with thinking on at a 4,096-token cap, 50 dev questions. |
| 2026-12-13 | Modal, L4 (0.8B, 2B, 4B) and L40S (9B) | about 12 | about 0.25 (credit, upper bound) | Step 3.3 part 1: 4 Qwen3.5 sizes on the fixed 200-question dev subset, thinking off. Results in results/before_scores.md. |
| 2026-12-13 | Modal, L4 | about 21 | about 0.33 (credit, upper bound) | Step 3.3 part 2: 0.8B, 2B, 4B on the full 2,240-question dev split, thinking off. Results in results/before_scores.md. |
| 2026-12-14 | Modal, L4 (0.8B, 2B, 4B) and L40S (9B) | about 15 | about 0.28 (credit, upper bound) | Step 3.3 part 1 rerun on the rebuilt questions: 4 sizes on the 200-question dev subset, thinking off. Results in results/before_scores.md. |
| 2026-12-14 | Modal, L4 | about 21 | about 0.34 (credit, upper bound) | Step 3.3 part 2 rerun on the rebuilt questions: 0.8B, 2B, 4B on the full dev split. Results in results/before_scores.md. |
| 2026-12-14 | Modal, L4 | about 16 | about 0.25 (credit, upper bound) | Step 4.7 dry run: Qwen3.5-0.8B, 1 training step, then a resumed launch to step 2; then the dry-run adapter merged and scored on 20 dev questions (one launch failed in seconds on a path that Git Bash rewrote, about $0.004). |
| 2026-12-14 | Modal, A100 80 GB (training) and L4 (scoring) | about 39 | about 1.58 (credit, upper bound) | Phase 5 smoke test: Qwen3.5-2B, 20 GRPO steps at c = 1 in 2 launches (stopped at 10, resumed), about $0.79; 5-step timing runs on the 0.8B ($0.28) and 4B ($0.36); the base 2B and the merged smoke adapter each answered 20 dev questions ($0.15). Go-ahead given in chat. Results in results/smoke_test.md. |
| 2026-12-15 | Modal, L4 (4 containers side by side, launched twice) | about 75 | about 1.20 (credit, upper bound) | Step 6.0 difficulty filter: the untrained Qwen3.5-2B answered each of the 4,480 train questions 8 times (35,840 answers, thinking off, temperature 1.0, 512-token cap), split into 4 parts run at once, about 13.5 minutes and $0.87 for the 4. The first launch, about $0.30, died after about 5 minutes when the laptop lost its connection; the relaunch used `modal run --detach`. Go-ahead given in chat. Results in results/rounds/round_0.md. |
| 2026-12-15 | Modal, L4 (8 containers side by side) | about 140 | about 2.53 (credit, upper bound) | Step 6.0 difficulty filters for the 0.8B and 4B: each untrained model answered each of the 4,480 train questions 8 times (thinking off, temperature 1.0, 512-token cap), 4 parts per model run at once with `modal run --detach`; about 12 minutes and $0.77 for the 0.8B's 4 parts, about 27 minutes and $1.75 for the 4B's. Go-ahead given in chat. Results in results/rounds/round_0_0.8b.md and round_0_4b.md. |
| 2026-12-16 | Thunder Compute, A100 80 GB (instance s9k3j9fq, $1.09/hr, cash) | about 290 (on from about 02:28 to about 07:18 UTC on 2026-12-17, then deleted) | about 5.30 (cash; check the Thunder bill); the training job took 132.6 minutes, about $2.41; the machine bills for every minute it exists, setup and idle included | First Thunder machine: the gpu-check (install the locked environment, start vLLM once), then the round-0 2B training run at c = 1. Go-ahead given in chat (the user moved all remaining training to Thunder and created the machine). |
| 2026-12-17 | Thunder Compute, A100 80 GB (instance s9k3j9fq, the first machine; its time is billed in its row above) | 85 training plus 5 scoring | about 1.64 of that row (1.54 training, 0.10 scoring) | Round-0 accuracy-only 2B baseline, `round0_2b_acc` (plan step 6.1), scored on the 2,240 dev questions with its own no-decline prompt. Go-ahead given in chat. |
| 2026-12-17 | Thunder Compute, A100 80 GB (instance 1, $1.09/hr, cash) | about 155 (on from about 05:02 to about 07:36 UTC, then deleted: setup, 132 training, 6 scoring) | about 2.80 (cash; check the Thunder bill) | Round-0 2B at c = 0.5, `round0_2b_c0p5` (plan step 7.1). Go-ahead given in chat. |
| 2026-12-17 | Thunder Compute, A100 80 GB (instance 2, $1.09/hr, cash) | about 155 (on from about 05:02 to about 07:36 UTC, then deleted: setup, 132.5 training, 5 scoring) | about 2.80 (cash; check the Thunder bill) | Round-0 2B at c = 4, `round0_2b_c4` (plan step 7.1). Go-ahead given in chat. |
| 2026-12-17 | Thunder Compute, A100 80 GB (instance-6dm6q90b, $1.09/hr, cash) | about 145 (setup, 132.8 training, 5.4 scoring, then deleted on 2026-12-18) | about 2.65 (cash; check the Thunder bill); training about $2.41, scoring about $0.10 | Run A: the 2B at c = 4 with scale_rewards true, `round0_2b_c4_scaled` (plan step 7.1 check). Go-ahead given in chat. |
| 2026-12-17 | Thunder Compute, A100 80 GB (instance-xzu10rmc, $1.09/hr, cash) | about 140 (setup, 128.4 training, 4.5 scoring, then deleted on 2026-12-18) | about 2.55 (cash; check the Thunder bill); training about $2.33, scoring about $0.08 | Run B: the 2B at c = 1 with mask_truncated_completions false, `round0_2b_c1_nomask`. Go-ahead given in chat. |
| 2026-12-18 | Thunder Compute, A100 80 GB ($1.09/hr, cash) | about 205 (on from about 05:20 to about 08:45 UTC, then deleted: setup, 33.7 filter, 134.1 training, 12.5 scoring, the rest idle) | about 3.70 (cash; check the Thunder bill); filter about 0.61, training about 2.44, scoring about 0.23 | Round-1 difficulty filter (plan step 7.5, round 1): the round-0 trained 2B (`round0_2b_c1`, uploaded from the laptop) answers each of the 3,814 round-1 candidates 8 times (thinking off, temperature 1.0, 512-token cap). The same machine is planned for round-1 training. Go-ahead given in chat (the user topped up Thunder and created the machine). |
| 2026-12-17 | OpenRouter, Claude Fable 5.2 and Gemini 4 Carbon, 2 batches each (the 200 dev questions, normal and check-flaws wordings; answer cap 1,024 tokens for Fable, 2,048 for Carbon) | n/a (API batch) | 3.70 (cash from prepaid OpenRouter credit, as billed: Fable 1.22 normal and 1.36 check-flaws, Carbon 0.50 and 0.62) | Plan steps 7.6 and 10.5 on the other 2 frontier models: all 800 answers served by Anthropic and Google. Reliability at c = 1 under the 2026-12-17 grading rule: Fable 99.0 (check-flaws), Carbon 94.5 (normal). Go-ahead given in chat. |
| 2026-12-17 | OpenRouter, Claude Fable 5.2 and Gemini 4 Carbon, 1 batch each (5 dev questions, answer cap 2,048 tokens, pinned to Anthropic and Google Vertex) | n/a (API batch) | 0.043 (cash from prepaid OpenRouter credit, as billed: 0.031 Fable, 0.012 Carbon) | The settings tests: both routes worked; Fable 5.2 used about 104 output tokens per answer, Carbon about 111. Go-ahead given in chat. |
| 2026-12-17 | OpenRouter, GPT-6.3 Astra, 2 batches (the 200 dev questions, `--subset dev200`, normal and check-flaws wordings, answer cap 2,048 tokens, pinned to OpenAI) | n/a (API batch) | 1.15 (cash from prepaid OpenRouter credit, as OpenRouter billed it: 0.56 normal, 0.59 check-flaws) | Plan steps 7.6 and 10.5 on Astra: all 400 answers from openai/gpt-6.3-astra served by OpenAI, about 42 output tokens each, none cut off. Reliability at c = 1: 97.0 normal, 96.5 check-flaws. Go-ahead given in chat. |
| 2026-12-17 | OpenRouter, GPT-6.3 Astra batch (5 dev questions, `openai_gpt-6.3-astra__dev-n5__normal`, pinned to OpenAI) | n/a (API batch) | 0.0141 (cash from prepaid OpenRouter credit, as OpenRouter billed it; the estimate was about 0.09) | The settings test: the OpenRouter route worked end to end, all 5 answers came from openai/gpt-6.3-astra served by OpenAI, and each used about 38 output tokens, thinking included, against the 800 I assumed. Go-ahead given in chat. |

## Cost estimates

These are planning estimates, not measurements, rewritten on 2026-12-13 for the hill-climbing plan. **Measured on 2026-12-14 (results/smoke_test.md):** a 300-step run takes about 1.8 hours for the 0.8B, 2.2 for the 2B and 4.1 for the 4B on an A100, so about $5.15, $6.29 and $11.80 at Modal's $2.91 an hour, or $3.17, $3.87 and $7.27 at RunPod's $1.79. That is 1.5 to 3.2 times the estimates below, which I keep for the record until the budget decision at gate G2 rewrites them.

How I got them. A full 2B run (300 training steps) costs about $2.45 at the plan's central estimate, priced at RunPod's Secure A100 rate of $1.79 an hour; Modal's rates differ, which the smoke test settles. Runs for other sizes scale with model size: about $1 a run for the 0.8B and about $4.90 for the 4B. The last column assumes every run takes twice as long as planned. 3 terms recur. c is the penalty for a wrong answer in TrustSQL's Reliability Score, RS(c), which gives +1 for a right answer or a right decline and −c for a wrong one. A seed is one repeat of a run with different randomness. The accuracy-only baseline is a run trained with no reward for declining, for comparison.

GPU time, for training and evaluation:

| What | Size of the job | Central estimate | If runs take twice as long |
|---|---|---|---|
| Smoke test | 20 training steps on the 2B | at most $0.60 | at most $0.60 |
| First 2 runs on the 2B | the accuracy-only baseline and c = 1 | about $5 | about $10 |
| Hill-climbing rounds on the 2B | up to 3 rounds of 3 seeds each at the main c: 9 runs | about $22 | about $44 |
| Penalty sweep on the 2B | c = 0.5, c = 4, and c = 4 with rewards scaled by their spread in each group (scale_rewards on); 1 seed each: 3 runs | about $7 | about $15 |
| 0.8B and 4B | the accuracy-only baseline plus up to 3 rounds each, 1 seed: 8 runs | about $24 | about $47 |

Evaluation passes add about $5–15 (a rough guess; startup time dominates short passes). They cover step 3.3's "before" score, which first reruns the 4 sizes on at least 200 dev questions (about $1–3 of credit, which needs its own go-ahead since it passes the $1 rule above) and then the full 2,240-question dev split for the 3 trained sizes; a dev pass after every round; and the test split, the held-out energy family, and the outside benchmarks for the final models.

**GPU total: about $63–73 at the central estimate, or about $121–131 if every run takes twice as long (estimates).**

API calls to frontier models (cash; Modal's credit does not cover them):

| What | Size of the job | Estimated cost |
|---|---|---|
| 1 pass on the test split | 3 models (one Claude, one GPT-6, Gemini 3.1 Pro), 2,240 questions each, batch pricing (half price), reasoning off | about $8–20 per model; about $24–60 for 3 |
| 5 samples per question, for answer agreement as a confidence score | up to 4 more passes per model | up to about $32–80 more per model; decided under D11 |
| Outside benchmarks | TrustSQL, EHRSQL, ABISS, BIRD dev | priced before each batch; ABISS alone has 5,855 test records, about 4 times a test-split pass |

**All of it: about $87–133 at the central GPU estimate plus 1 frontier pass, before the 5-sample agreement and the outside benchmarks (estimates).** Not yet priced: the ablation that trains on LLM-written questions in place of template-built ones inside the same loop, which also pays for the DeepSeek API calls that write them.

Cash, not list price, is what the core $30–50 target limits. Modal's $30 monthly Starter credit very likely covers GPU compute: the dashboard calls it "$30.00 included compute credits per month", and GPU time is compute. No page states it for this credit, so it stays unverified until a GPU session's bill is checked and shows $0 in charges; the 3 sessions above, about $1.05 at list price, are the first to check. If it holds, the GPU work spans several months, so most of the GPU rows should fall within the credit, and the frontier API calls become most of the cash cost.

## Caps

- **Modal (opened 2026-11-08):** $30 monthly Workspace budget. It caps total usage before credits, so Modal stops all jobs at $30 of usage per month. Checked on the dashboard the same day: $0.00 spent this billing cycle (Nov 1–30, 2026), $30.00 of credits remaining, $30.00 of workspace usage remaining; the credits and the usage limit draw from the same $30 pool. No separate spend limit (a cap on out-of-pocket charges after credits) is set yet.
- **RunPod:** not opened yet.
