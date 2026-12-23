# What is left to run, and what it costs (22 December 2026)

**Replaced later the same day by [new_plan.md](../../plan.md):** TrustSQL becomes the main test and climbing the 4B the main goal. This file stays as the record of the earlier cut.

I cut this plan down on 22 December to what one claim needs. Spent so far: about $102.00 cash, about $97.10 of it Thunder GPU time and about $4.90 of frontier API calls ([spend.md](../../results/spend.md)). The Thunder balance is $8.73. Every cost below is an estimate; GPU time is $1.09 an hour on a Thunder A100 80 GB, and each machine adds about 20 to 30 minutes of setup.

## The claim

Rewarding "I don't know" teaches small models to decline. The gain comes from more training, not from questions aimed at the model's mistakes, and it stops at questions whose plain word fits 2 columns.

The 23 machines so far support each part of that on my own dev questions. What they do not show is whether a simpler method does the same job, whether the habit carries over to real databases, and how it holds up on the final test. The steps below answer those 3 questions and nothing else.

## The steps, in order

| # | Step | What it answers | Runs on | Cost |
|---|---|---|---|---:|
| 1 | Agreement baseline on the untrained 2B, 4B and 9B (7A.9): decline when 8 tries disagree | does reward training beat a method with no training | GPU | about $6.00 |
| 2 | SFT baseline on the 2B (7A.10), 300 steps on the round-0 questions | does reward training beat copying the right answers | GPU | about $2.00 |
| 3 | Score the new runs on dev (7A.11) | the numbers for steps 1 and 2 | GPU | about $4.00 |
| 4 | TrustSQL's real databases (7A.11) | does declining carry over beyond my templates | GPU | about $3.00 |
| 5 | Reworded-prompt check (11.4) | do the results depend on the exact wording | GPU | about $2.00 |
| 6 | Final test against the 3 frontier models (7A.11, 10.4), once, on the final models | the headline comparison, on the 600 held-out test questions | API | about $28.00 |

SFT (supervised fine-tuning, training the model to copy the right SQL or the right decline) has no training script yet; I write it on the laptop first, at no cost.

Then the free laptop work: certify each final model's error rate (Phase 8), test that certificate on topics it was not set on (Phase 9), and write it up (Phase 14).

**Why the baselines go first.** They can change the claim. If declining on disagreement matches reward training, the paper becomes a comparison of 2 ways to reach the same declines, and I want to know that before spending $28 on the final test.

**The rule, set before any result.** Reward training beats a baseline at a given size only if the paired 95% interval (the range the true gap very likely falls in, from re-drawing the same dev questions) sits above 0 at c = 1. The agreement baseline is compared with the best trained model of the same size; the SFT baseline with the 2B's round 0, which had the same 300 steps. A tie is reported as a tie.

## Held until the baselines are in

A supervised warm-up for the 4B, about $8: show it examples of declining column-ambiguous questions, then GRPO. It is the best shot at Gemini 4 Carbon's score, because the 4B almost never produces that decline for reward training to reinforce. The claim stands without it.

## Cut

| Cut | Why | Saves |
|---|---|---:|
| 2B at c = 0.5, 2 more seeds (7A.8) | the claim does not depend on the training penalty; the c = 0.5 and c = 4 results stay reported as 1-seed results | about $6.00 |
| Longer 2B training | the 4B already shows that more steps still pay | about $6.00 |
| Rounds 2 and 3, and the random-questions control | round 1 tied plain extra training on the 2B and the 4B | about $25 to $40 |
| Seeds of the 4B round 1 | it tied its control | about $23.00 |
| 9B seeds (7A.12) | the repair did not move the 9B | about $14.00 |

## Totals

| Bucket | Cost |
|---|---:|
| Steps 1 to 5, GPU | about $17.00 |
| Step 6, frontier API calls | about $28.00 |
| Left to spend | about $45.00 |
| Left to spend, with the warm-up | about $53.00 |

The project would end at about $147 cash, or about $155 with the warm-up.
