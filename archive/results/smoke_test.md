# Smoke test (plan Phase 5), 2026-12-14

I trained Qwen3.5-2B for 20 GRPO steps at c = 1 on a Modal A100 80 GB, stopped it at step 10, and resumed it to step 20 in a second launch. In parallel I ran 5-step timing runs on the 0.8B and the 4B, so their costs are measured rather than scaled by size. Then I merged the 2B's adapter (the small trained add-on) into the model and had it answer the same 20 dev questions as the untrained 2B. Every job finished on its first launch. The whole session cost about $1.58 of Modal credit.

Settings for all 3 runs: 8 questions a step, 8 answers each (64 answers a step), thinking off, answers capped at 512 tokens, LoRA rank 16, learning rate 1e-6, vLLM colocated at 30% of GPU memory. Configs: `train/configs/smoke_{0p8b,2b,4b}_c1.yaml`. Per-step numbers: `runs/train/<run>/metrics.jsonl`, summarized in `runs/train/smoke_summary.json`.

## The 6 checks (plan step 5.3)

| Check | Result | Evidence |
|---|---|---|
| vLLM runs the 2B | Pass | All 20 steps generated answers; no text-only fallback was needed |
| Scores differ inside a group of 8 | Pass | 70% of groups had a spread on average; a group with no spread teaches nothing |
| Every early-warning number logs | Pass | Reward, length, both decline rates, unreadable share, all-declined share: every step |
| Save and resume | Pass | Launch 2 resumed from checkpoint-10 and logged steps 11 to 20 with no gap |
| Scoring sees the trained model | Pass, with a caveat | 11 of 20 merged answers differ from the base's; the floor is 4 |
| Peak GPU memory | Measured, question still open | 28.5 GB on the A100; see below |

The caveat on check 5: most of the 11 differences sit in the free-text `reason` field, and the score is unchanged (both models: 10 of 20 answerable questions right, mean score −20 at c = 1). 20 steps at a learning rate of 1e-6 should barely move the model, so part of the difference may come from rounding when the merge writes the weights in bf16 (16-bit numbers) rather than from training. It still proves the merged model is not silently the base model, which is what the check exists for. One trained answer now loops (repeats one SQL clause until the cap) on a question the base declined; 1 answer in 20 is too few to read anything into.

The memory question: 28.5 GB includes vLLM's fixed reservation of 30% of the card, 24 GB on an 80 GB A100. On a 24 GB RTX 4090 that reservation would have to shrink, so this number does not settle whether the 4090 can run the rounds. A short run on a 24 GB card would.

## Speed and cost

| Model | Seconds per step | Peak memory | 300-step run on Modal ($2.91/h) | Same on RunPod A100 ($1.79/h) |
|---|---|---|---|---|
| 0.8B | about 20 | 25.2 GB | about $5.15 | about $3.17 |
| 2B | about 25 | 28.5 GB | about $6.29 | about $3.87 |
| 4B | about 48 | 35.8 GB | about $11.80 | about $7.27 |

Each run cost about 4 minutes of model loading on top of the steps. The plan assumed $1.00, $2.45 and $4.90 a run, priced at RunPod's rate, so the measured runs take 1.5 to 3.2 times as long as planned. The 0.8B is the worst miss: it is only 20% faster per step than the 2B despite being less than half the size, which points to a fixed cost per step that does not shrink with the model. 2 candidates: the reward grades 64 answers on 5 database copies each with only 2 CPU cores in the container, and vLLM pauses and reloads its weights around every training step. Answer length is not the cause: the 2B's answers averaged about 115 tokens and only 3% hit the 512-token cap, so the plan's fallback of cutting the cap to 256 would save little.

## What the training numbers show (and do not)

The 2B's mean reward went from −0.54 over steps 1 to 5 to −0.30 over steps 16 to 20, and its unreadable share from 25% to 21%. Each step draws different questions and 20 steps is far too few, so I read this as noise, not learning. The 2B almost never declined: 0 to 4% of answerable questions, and 0 to 12% of the questions it should decline. No group was ever all declines, and the collapse alarm never fired.

The 4B's groups had no spread half the time (50% against 30% for the 2B): it gets many training questions right on all 8 tries, so those questions teach it nothing. Step 6.0's difficulty filter, which keeps only questions the model sometimes gets right and sometimes wrong, matters most for the 4B.

## Gate G2 (plan step 5.5)

The technical half passes: Qwen3.5-2B stays the main model, with no switch to SmolLM3-3B. The budget half needs a decision. The 2B's round 0 (4 runs) plus 3 more rounds (9 runs) is 13 runs: about $82 at Modal's price or about $50 at RunPod's, against $30 of Modal credit a month and a $30–50 cash budget. 3 ways to close the gap, cheapest in effort first: find and cut the fixed per-step cost (more CPU cores for the reward is a one-line change on Modal); spread the runs across several months of Modal credit; or shorten runs below 300 steps where the reward curve has flattened.

## Is the grading the fixed cost? No (checked 2026-12-15)

I timed the reward's grading on the laptop: 64 real answers from the 2B's dev pass, each judged on copies 1 to 5 by a fresh grader with no cached verdicts. With 2 threads, as the Modal container had 2 CPU cores, a batch took about 0.33 seconds (median of 6 batches); with 16 threads, about 0.16. Against a 25-second step that is about 1%, so more CPU cores would save almost nothing. The fixed part of each step is somewhere else: likely candidates are copying the updated LoRA weights into vLLM before each generation, and the 8 forward and backward passes of gradient accumulation (8 micro-batches of 8 answers). A profiled step on the GPU would say which; until then, the measured 25 seconds a step stands in every cost estimate.
