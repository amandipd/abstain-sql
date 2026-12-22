# What is left to run, and what it costs (22 December 2026)

Spent so far: about $102.00 cash, about $97.10 of it Thunder GPU time and about $4.90 of frontier API calls ([spend.md](spend.md)). The Thunder balance is $8.73. Every cost below is an estimate; GPU time is $1.09 an hour on a Thunder A100 80 GB, and each machine adds about 20 to 30 minutes of setup.

The plan changed in 2 ways since 19 December. Rounds 2 and 3 and the random-questions control are dropped, because the 2B's round 1 tied plain extra training; that saves about $25 to $40. A 4B round aimed at vague questions is added, because the 4B is the size closest to the frontier models ([its plan](rounds/round_1_4b_plan.md)).

## The experiments

| # | Experiment | What it answers | Machines | Cost |
|---|---|---|---:|---:|
| 1 | Done 22 December: 4B round 1 on vague questions, plus a 300-more-steps control | it tied the control (86.7 against 87.0); [results](rounds/round_1_4b_results.md) | 2 | $13.70, spent |
| 2 | 2B at c = 0.5, 2 more seeds (7A.8) | does the training penalty change anything | 2 | about $6.00 |
| 3 | SFT baseline on the 2B (7A.10) | does reward training beat copying the right answers | 1 | about $2.00 |
| 4 | Agreement baseline on the untrained 2B, 4B and 9B (7A.9) | does reward training beat declining when 8 tries disagree | 1 to 3 | about $6.00 |
| 5 | Score every new checkpoint on dev (7A.11) | the numbers for 2 to 4 | on the same machines | about $4.00 |
| 6 | The models on TrustSQL's real databases (7A.11) | does declining carry over beyond my templates | 1 | about $3.00 |
| 7 | Reworded-prompt check (11.4) | do the results depend on the exact wording | 1 | about $2.00 |
| 8 | Final test against the 3 frontier models (7A.11, 10.4) | the headline comparison, on the 600 held-out test questions | API only | about $28.00 |

SFT (supervised fine-tuning, training the model to copy the right SQL or the right decline) has no training script yet; I write it on the laptop first, at no cost.

## Only if a result earns it

| Experiment | Runs only if | Cost |
|---|---|---:|
| 2 more seeds of the 4B round 1 and its control | not earned: round 1 tied the control | $0 |
| 2B trained 300 steps past the control (600 in all) | wanted, to see if more training keeps paying | about $3.00 a run |

## Free work on the laptop

- Certify each final model's error rate (Phase 8): pick a confidence cutoff that guarantees, with 95% confidence, a set maximum share of wrong answers among the questions it answers.
- The shift test (Phase 9): does that guarantee hold on question topics it was not calibrated on.
- Figures, the write-up, and the release (Phase 14).

## Totals

| Bucket | Cost |
|---|---:|
| Core experiments 2 to 7, GPU | about $23.00 |
| Experiment 8, frontier API calls | about $28.00 |
| Core total still to spend | about $51.00 |
| With 2 longer 2B runs | about $57.00 |

The project would end at about $153 cash with the core plan, and about $159 with everything.

## The order

1. **Batch A, next:** experiments 2 and 3 on 3 machines side by side, about $8.00, plus about $2 of setup.
2. **Batch B:** experiments 4 and 6, about $9.00, on 1 to 3 machines.
3. **Last:** experiments 7 and 8, once the final models are chosen; the frontier test runs once, on the final models only.

The 4B result adds one candidate that is not in the plan: a short supervised warm-up that teaches the 4B to decline column-ambiguous questions, then GRPO, since reward training cannot reinforce a decline the model never gives. It would cost about $8 and needs a go-ahead.
