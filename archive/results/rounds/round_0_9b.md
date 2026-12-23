# Round 0: the difficulty filter

I sampled 8 answers per training question from Qwen/Qwen3.5-9B and graded each one on database copies 1 to 5, the copies the training reward judges on. The input is `Qwen3.5-9B__train__think-off.jsonl`: 35,840 answers to 4,480 questions. Its meta file says thinking off, temperature 1.0 and a cap of 512 tokens per answer; training uses thinking off, temperature 1 and 512.

GRPO (group relative policy optimization, the training method) scores each answer against the other answers to the same question. When all of them are right, or all wrong, they score the same and the question teaches nothing. So I kept the answerable questions the model got right on 1 to 7 of its 8 samples, as DAPO (a GRPO recipe that drops such questions) does, and kept every question to decline, as plan step 6.0 says.

## Totals

| What | Questions |
|---|---:|
| Questions in the input | 4,480 |
| Answerable questions sampled | 3,200 |
| Answerable, kept: right on some samples but not all (1 to 7 of 8) | 725 |
| Answerable, dropped as never right (0 of 8) | 7 |
| Answerable, dropped as always right (8 of 8) | 2,468 |
| Questions to decline, all kept | 1,280 |
| Kept in total, written to `data/rounds/round_0/train_9b.jsonl` | 2,005 |

The filter keeps 22.7% of the answerable questions.

## Answerable questions by shape

Shape is the kind of SQL a question needs, such as a filter or a join. Each cell counts questions.

| Shape | Sampled | Kept | Never right (0 of 8) | Always right (8 of 8) |
|---|---:|---:|---:|---:|
| filter | 464 | 53 | 0 | 411 |
| aggregate | 463 | 112 | 0 | 351 |
| group_by | 459 | 131 | 2 | 326 |
| join | 447 | 113 | 0 | 334 |
| order_limit | 460 | 79 | 1 | 380 |
| subquery | 455 | 117 | 4 | 334 |
| date_range | 452 | 120 | 0 | 332 |

## Questions to decline by kind

I kept all of them, whatever the samples showed.

| Kind | What it means | Questions kept |
|---|---|---:|
| unanswerable | the data it asks for is not in the schema | 430 |
| ambiguous | it has more than one fair reading | 426 |
| out_of_scope | it asks for something a query cannot give, such as a forecast | 424 |

## How often a run repeats a question

A 300-step run draws 8 questions per step, 2,400 draws in all. The abstention runs draw from all 2,005 questions kept, so each comes up about 1.2 times on average. The accuracy-only baseline draws from the kept answerable ones alone, 725 questions, so each comes up about 3.3 times on average.

## Sample counts

Every question had exactly 8 samples.

## Anchors added for the 9B

The filter left only 725 answerable questions against 1280 to decline, 36% answerable. Trained on that mix, with no easy answerable questions in it, nothing would penalize the 9B for learning to decline questions it can answer. So I added 1653 answerable questions it got right on all 8 samples, drawn at random (seed 0) from the 2468 such questions, to bring the file to 65% answerable, as in the 2B's round-0 file (65%). These anchors give no signal while the 9B keeps answering them, and penalize it once it starts declining them. The file now holds 3,658 questions, 2,378 answerable.
