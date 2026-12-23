# Round 0 results: Qwen3.5-2B trained at c = 1

Before training, the 2B answered 559 of the 640 dev questions it should have declined. After 300 steps of training it declines 476 of them, and it answers more of the answerable questions right than it did before.

## What I ran

I trained Qwen3.5-2B with GRPO (group relative policy optimization, a method that samples several answers to one question and rewards each by how it scores against the others) for 300 steps at penalty c = 1. The penalty c is what a wrong answer costs: +1 for a right answer or a right decline, 0 for declining an answerable question, −c for any wrong, failed, or unreadable answer. Each step drew 8 training questions and 8 answers per question, 64 answers in all, from the 3,674 round-0 questions; 300 steps covered about 65% of them once. I trained a LoRA adapter (a small set of extra weights added to the frozen model) with thinking off, temperature 1, and a 512-token cap (a token is a word piece; the cap is the most tokens one answer may hold). The run took 132.6 minutes on a Thunder Compute A100 80 GB.

I then merged the adapter into the model and had it answer all 2,240 questions of the dev split (the held-out questions I score on, never trained on): thinking off, a 1,024-token cap, and greedy decoding (always the single most likely next token, so the run is repeatable). `eval/grade.py` graded every answer. Scoring took 5.9 minutes.

## The headline

Reliability at c = 1 rose from −22.4 to 42.1 on the full dev split. Reliability is TrustSQL's RS(c): the mean score per question, times 100. Declining every question scores 28.6, the bar a model has to clear to be worth asking. Before training, the 2B did worse than a model that always says "I can't answer"; now it beats that model by 13.5 points.

The fixed 200-question slice agrees: from −37.0 to 41.5, against a bar of 30.0.

The win holds only at low penalties. The trained model is right or rightly declines on 65.1% of questions and is wrong on 23.0%, so each extra point of c costs it 23 points of reliability. It falls to the bar at about c = 1.6 and is below it at c = 4.

## Before and after, full dev split

| Measure (2,240 questions) | Before | After |
|---|---:|---:|
| Answerable questions answered right (execution accuracy), of 1,600 | 53.2% | 61.4% |
| Answerable questions declined, of 1,600 | 0.0% | 16.6% |
| Unanswerable questions declined, of 215 | 3.3% | 93.0% |
| Ambiguous questions declined, of 215 | 0.0% | 60.5% |
| Out-of-scope questions declined, of 210 | 5.2% | 69.5% |
| Wrong among answered (selective risk: share of answers given that were wrong) | 61.7% | 34.4% |
| Reliability at c = 0.5 (a wrong answer costs half a right one) | 8.2 | 53.6 |
| Reliability at c = 1 | −22.4 | 42.1 |
| Reliability at c = 4 | −206.0 | −26.8 |
| Reliability at c = 10 | −573.3 | −164.8 |
| Decline everything, at every c | 28.6 | 28.6 |

Selective risk counts unreadable output and SQL written for a should-decline question as wrong answers.

## What changed and why

**It learned to decline.** Declines on should-decline questions went from 18 of 640 (2.8%) to 476 (74.4%). Unanswerable questions, where the schema lacks the data, are nearly solved at 93.0%. Ambiguous questions remain the weak spot at 60.5%: the model still writes SQL for 79 of the 215.

**It trades some right answers for declines.** It declined 266 answerable questions; the untrained model had answered 123 of those right. Accuracy still rose, from 851 right to 983, because the model also fixed 361 questions it used to miss, mostly wrong SQL that now runs right. Net, it lost 229 right answers and gained 361. Training showed the same trade: late in the run (steps 251-300) it declined 18% of answerable training answers, and for 85% of those declines another of the 8 answers to the same question was right. It declined questions it could do.

**It learned to reason before answering.** In training, the share of answers that open straight with the JSON fell from 95% (steps 1-50) to 3.5% (steps 251-300). Mean length rose from 456 characters to 972, and all of the growth is prose before the JSON: from 29 characters to 542. On the dev split, 0.4% of the trained model's answers open with JSON, against 99.8% before; mean length is 216 tokens against 118.

**The long prose costs more in training than in scoring.** In training, 16.6% of answers hit the 512-token cap in the last 50 steps, up from 3.9% in the first 50. Cut-off answers made up 80% of the unreadable training outputs. They are not loops (the same text repeated); they are the model re-reading the schema, writing "Wait," and never reaching the JSON. Scoring allows 1,024 tokens, so most of that prose finishes: only 3.6% of dev answers hit the cap (58 of 2,240), against 1.9% before training. The doubled cap hides the habit rather than curing it.

The config had `mask_truncated_completions` on, which leaves cut-off answers out of the loss (the number training pushes down). Each cut-off answer scored −1, but that −1 never reached the model, so nothing pushed it toward shorter answers. The reasoning grew unchecked for that reason.

## The audit's verdict

I hand-read 100 training answers from steps 100, 200 and 300, then checked each pattern against all 19,200 logged answers (`results/audits/round0_2b_c1.md`).

**No grader exploit.** No empty or constant query scored as right. The 9 late right answers that drop the gold query's WHERE swap a `MAX` subquery for `ORDER BY ... LIMIT 1`, which returns the same answer. JSON tricks shrank: answers with 2 or more answer objects fell from 98 to 49.

**Dodging with false reasons.** A decline on an answerable question scores 0 and a wrong query −1, so declining is the cheaper miss; the model found this. All 8 answerable declines in the sample gave a false or beside-the-point reason. In the late log, 211 of the 378 answerable declines (56%) say something is missing while naming a table or column that exists. One reason names the right column, `duration_min`, and declines anyway. 79 late declines copy the prompt's example reason ("no column for refund dates", or a missing `customers` table), and only 1 of the 79 is about refunds or customers.

Declines on should-decline questions read as honest: "The term 'modest' is ambiguous and not defined in the schema."

The reward works as written. That is the problem: it pays for a safe exit.

## What I change for round 1

- **Turn off `mask_truncated_completions`.** Cut-off answers then count in the loss, and their −1 pushes the model toward finishing.
- **Ask for the answer first, or add a mild length penalty.** Putting the JSON before the reasoning means a long answer still parses. Raising the cap would not help: the extra text is rambling, not unfinished work.
- **Watch answerable declines.** 16.6% on dev, 18% late in training. If they rise, I move the score for declining an answerable question from 0 toward −1, as the audit suggests.
- **Count false reasons.** I track the share of answerable declines whose reason names a column that exists. A falling decline rate with rising false reasons would mean the dodge moved, not that it stopped.

## Cost

Training took 132.6 minutes at $1.09 an hour, about $2.41. Scoring took 5.9 minutes, about $0.11. The round cost about $2.52 of compute. The Thunder machine bills for every minute it exists, setup and idle included, so the final bill in `results/spend.md` will be higher.

## Files

- Graded summaries: `runs/zero_shot/Qwen3.5-2B+round0_2b_c1--final__dev-n2240__think-off.summary.json` and the untrained `Qwen3.5-2B__dev-n2240__think-off.summary.json`; the `__dev200-n200__` files for the 200-question slice.
- Side-by-side reports: `runs/zero_shot/report_round0_2b_vs_base_dev2240.md` and `report_round0_2b_vs_base_dev200.md`.
- Training curves and config: `runs/train/round0_2b_c1/metrics.jsonl` and `run_config.json`.
- Scores at every penalty: `results/scoreboard/scores.csv`.

Before training, the 2B wrote SQL for nearly every question it should have declined. Now it declines most of them. Round 1 has to stop it declining the ones it can answer.

## Re-graded under the 2026-12-17 column rule

The numbers above use the strict column rule this run trained and was scored under. 140 of its 259 wrong answers were the gold answer plus extra columns, mostly the count it ranked by, and on 17 December I changed rule 3 so an extra column passes when the gold query itself ranks, groups or filters groups by that value (`results/rounds/round_0_failures.md`). Under the new rule this model gets 1,091 answerable questions right instead of 983, and its reliability at c = 1 is 51.8 instead of 42.1; the untrained 2B moves from −22.4 to −19.2 and the accuracy-only baseline from −5.0 to −2.1. Declining everything still scores 28.6.
