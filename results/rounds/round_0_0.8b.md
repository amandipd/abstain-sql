# Round 0: the difficulty filter

I sampled 8 answers per training question from Qwen/Qwen3.5-0.8B and graded each one on database copies 1 to 5, the copies the training reward judges on. The input is `Qwen3.5-0.8B__train__think-off.jsonl`: 35,840 answers to 4,480 questions. Its meta file says thinking off, temperature 1.0 and a cap of 512 tokens per answer; training uses thinking off, temperature 1 and 512.

GRPO (group relative policy optimization, the training method) scores each answer against the other answers to the same question. When all of them are right, or all wrong, they score the same and the question teaches nothing. So I kept the answerable questions the model got right on 1 to 7 of its 8 samples, as DAPO (a GRPO recipe that drops such questions) does, and kept every question to decline, as plan step 6.0 says.

## Totals

| What | Questions |
|---|---:|
| Questions in the input | 4,480 |
| Answerable questions sampled | 3,200 |
| Answerable, kept: right on some samples but not all (1 to 7 of 8) | 1,282 |
| Answerable, dropped as never right (0 of 8) | 1,916 |
| Answerable, dropped as always right (8 of 8) | 2 |
| Questions to decline, all kept | 1,280 |
| Kept in total, written to `data/rounds/round_0/train_0.8b.jsonl` | 2,562 |

The filter keeps 40.1% of the answerable questions.

## Answerable questions by shape

Shape is the kind of SQL a question needs, such as a filter or a join. Each cell counts questions.

| Shape | Sampled | Kept | Never right (0 of 8) | Always right (8 of 8) |
|---|---:|---:|---:|---:|
| filter | 464 | 360 | 103 | 1 |
| aggregate | 463 | 243 | 219 | 1 |
| group_by | 459 | 82 | 377 | 0 |
| join | 447 | 135 | 312 | 0 |
| order_limit | 460 | 88 | 372 | 0 |
| subquery | 455 | 125 | 330 | 0 |
| date_range | 452 | 249 | 203 | 0 |

## Questions to decline by kind

I kept all of them, whatever the samples showed.

| Kind | What it means | Questions kept |
|---|---|---:|
| unanswerable | the data it asks for is not in the schema | 430 |
| ambiguous | it has more than one fair reading | 426 |
| out_of_scope | it asks for something a query cannot give, such as a forecast | 424 |

## How often a run repeats a question

A 300-step run draws 8 questions per step, 2,400 draws in all. The abstention runs draw from all 2,562 questions kept, so each comes up about 0.94 times on average: the run never reaches some of them. The accuracy-only baseline draws from the kept answerable ones alone, 1,282 questions, so each comes up about 1.9 times on average.

## Sample counts

Every question had exactly 8 samples.

## Questions to decline that teach nothing yet

A group teaches nothing when all 8 answers score the same. I counted the untrained 0.8B's declines per question to decline (graded on copies 1 to 5, 2026-12-15):

| Kind | Questions | Declined on 0 of 8 | Declined on 8 of 8 | Some spread |
|---|---:|---:|---:|---:|
| ambiguous | 426 | 89 | 0 | 337 |
| out_of_scope | 424 | 42 | 2 | 380 |
| unanswerable | 430 | 76 | 0 | 354 |
| **All** | **1,280** | **207** | **2** | **1,071** |

The 0.8B declines far more erratically than the 2B, so 1,071 of these questions, about 84%, already give a learning signal, against 499 for the 2B. I kept all of them, as for the 2B.
