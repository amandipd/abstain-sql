# Round 0: the difficulty filter

I sampled 8 answers per training question from Qwen/Qwen3.5-2B and graded each one on database copies 1 to 5, the copies the training reward judges on. The input is `Qwen3.5-2B__train__think-off.jsonl`: 35,840 answers to 4,480 questions. Its meta file says thinking off, temperature 1.0 and a cap of 512 tokens per answer; training uses thinking off, temperature 1 and 512.

GRPO (group relative policy optimization, the training method) scores each answer against the other answers to the same question. When all of them are right, or all wrong, they score the same and the question teaches nothing. So I kept the answerable questions the model got right on 1 to 7 of its 8 samples, as DAPO (a GRPO recipe that drops such questions) does, and kept every question to decline, as plan step 6.0 says.

## Totals

| What | Questions |
|---|---:|
| Questions in the input | 4,480 |
| Answerable questions sampled | 3,200 |
| Answerable, kept: right on some samples but not all (1 to 7 of 8) | 2,394 |
| Answerable, dropped as never right (0 of 8) | 732 |
| Answerable, dropped as always right (8 of 8) | 74 |
| Questions to decline, all kept | 1,280 |
| Kept in total, written to `data/rounds/round_0/train.jsonl` | 3,674 |

The filter keeps 74.8% of the answerable questions.

## Answerable questions by shape

Shape is the kind of SQL a question needs, such as a filter or a join. Each cell counts questions.

| Shape | Sampled | Kept | Never right (0 of 8) | Always right (8 of 8) |
|---|---:|---:|---:|---:|
| filter | 464 | 375 | 48 | 41 |
| aggregate | 463 | 313 | 146 | 4 |
| group_by | 459 | 297 | 159 | 3 |
| join | 447 | 348 | 95 | 4 |
| order_limit | 460 | 329 | 128 | 3 |
| subquery | 455 | 362 | 87 | 6 |
| date_range | 452 | 370 | 69 | 13 |

## Questions to decline by kind

I kept all of them, whatever the samples showed.

| Kind | What it means | Questions kept |
|---|---|---:|
| unanswerable | the data it asks for is not in the schema | 430 |
| ambiguous | it has more than one fair reading | 426 |
| out_of_scope | it asks for something a query cannot give, such as a forecast | 424 |

## How often a run repeats a question

A 300-step run draws 8 questions per step, 2,400 draws in all. The abstention runs draw from all 3,674 questions kept, so each comes up about 0.65 times on average: the run never reaches some of them. The accuracy-only baseline draws from the kept answerable ones alone, 2,394 questions, so each comes up about 1.0 times on average.

## Sample counts

Every question had exactly 8 samples.

## Questions to decline that teach nothing yet

I kept every question to decline, as plan step 6.0 says, but the same logic that drops answerable questions applies to them: a group teaches nothing when all 8 answers score the same. The untrained 2B rarely declines, so most of its answers to these questions are SQL, which scores −1 like any wrong answer. I counted its declines per question (graded on copies 1 to 5, 2026-12-15):

| Kind | Questions | Declined on 0 of 8 samples | Declined on 8 of 8 | Some spread (1 to 7 of 8) |
|---|---:|---:|---:|---:|
| ambiguous | 426 | 342 | 0 | 84 |
| out_of_scope | 424 | 232 | 2 | 190 |
| unanswerable | 430 | 204 | 1 | 225 |
| **All** | **1,280** | **778** | **3** | **499** |

So 781 of the 3,674 kept questions, about 21%, give no learning signal at the start of training. I keep them anyway, for 2 reasons. The model changes as it trains: once declining starts paying off on the 499 questions where it sometimes declines, it should begin declining some of the others, and then they teach. And dropping them would remove 342 of the 426 ambiguous questions, so the model would barely see ambiguity, the kind it is worst at. The cost is that about 1 group in 5 is wasted early in the run; `frac_reward_zero_std` in metrics.jsonl will show whether that share falls as training goes on.
