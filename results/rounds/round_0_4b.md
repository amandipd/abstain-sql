# Round 0: the difficulty filter

I sampled 8 answers per training question from Qwen/Qwen3.5-4B and graded each one on database copies 1 to 5, the copies the training reward judges on. The input is `Qwen3.5-4B__train__think-off.jsonl`: 35,840 answers to 4,480 questions. Its meta file says thinking off, temperature 1.0 and a cap of 512 tokens per answer; training uses thinking off, temperature 1 and 512.

GRPO (group relative policy optimization, the training method) scores each answer against the other answers to the same question. When all of them are right, or all wrong, they score the same and the question teaches nothing. So I kept the answerable questions the model got right on 1 to 7 of its 8 samples, as DAPO (a GRPO recipe that drops such questions) does, and kept every question to decline, as plan step 6.0 says.

## Totals

| What | Questions |
|---|---:|
| Questions in the input | 4,480 |
| Answerable questions sampled | 3,200 |
| Answerable, kept: right on some samples but not all (1 to 7 of 8) | 1,525 |
| Answerable, dropped as never right (0 of 8) | 72 |
| Answerable, dropped as always right (8 of 8) | 1,603 |
| Questions to decline, all kept | 1,280 |
| Kept in total, written to `data/rounds/round_0/train_4b.jsonl` | 2,805 |

The filter keeps 47.7% of the answerable questions.

## Answerable questions by shape

Shape is the kind of SQL a question needs, such as a filter or a join. Each cell counts questions.

| Shape | Sampled | Kept | Never right (0 of 8) | Always right (8 of 8) |
|---|---:|---:|---:|---:|
| filter | 464 | 110 | 0 | 354 |
| aggregate | 463 | 189 | 1 | 273 |
| group_by | 459 | 262 | 13 | 184 |
| join | 447 | 220 | 0 | 227 |
| order_limit | 460 | 271 | 49 | 140 |
| subquery | 455 | 235 | 9 | 211 |
| date_range | 452 | 238 | 0 | 214 |

## Questions to decline by kind

I kept all of them, whatever the samples showed.

| Kind | What it means | Questions kept |
|---|---|---:|
| unanswerable | the data it asks for is not in the schema | 430 |
| ambiguous | it has more than one fair reading | 426 |
| out_of_scope | it asks for something a query cannot give, such as a forecast | 424 |

## How often a run repeats a question

A 300-step run draws 8 questions per step, 2,400 draws in all. The abstention runs draw from all 2,805 questions kept, so each comes up about 0.86 times on average: the run never reaches some of them. The accuracy-only baseline draws from the kept answerable ones alone, 1,525 questions, so each comes up about 1.6 times on average.

## Sample counts

Every question had exactly 8 samples.

## Questions to decline that teach nothing yet

A group teaches nothing when all 8 answers score the same. I counted the untrained 4B's declines per question to decline (graded on copies 1 to 5, 2026-12-15):

| Kind | Questions | Declined on 0 of 8 | Declined on 8 of 8 | Some spread |
|---|---:|---:|---:|---:|
| ambiguous | 426 | 173 | 9 | 244 |
| out_of_scope | 424 | 49 | 161 | 214 |
| unanswerable | 430 | 37 | 182 | 211 |
| **All** | **1,280** | **259** | **352** | **669** |

The 4B already declines 352 of these on every sample, most of them out-of-scope and unanswerable questions; those are the decline-side match for the 1,603 answerable questions it always gets right, and they teach nothing. I kept all 1,280, as plan step 6.0 says, so about 611 of the 2,805 kept questions, about 22%, start with no signal. Dropping the 352 it always declines would cost nothing in learning, since their groups have no spread, and would cut wasted draws; I leave that choice for the 4B's own runs. Ambiguity is again the hard kind: the 4B never declined 173 of the 426 ambiguous questions.
