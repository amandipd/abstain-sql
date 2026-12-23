# The 9B repair: round 0's questions, both ends filtered

I sampled 8 answers per training question from Qwen/Qwen3.5-9B and graded each one on database copies 1 to 5, the copies the training reward judges on. The input is `Qwen3.5-9B__train__think-off.jsonl`: 35,840 answers to 4,480 questions. Its meta file says thinking off, temperature 1.0 and a cap of 512 tokens per answer; training uses thinking off, temperature 1 and 512.

GRPO (group relative policy optimization, the training method) scores each answer against the other answers to the same question. When all of them are right, or all wrong, they score the same and the question teaches nothing. So I kept the answerable questions the model got right on 1 to 7 of its 8 samples, as DAPO (a GRPO recipe that drops such questions) does, and applied the same band to the questions to decline, where right means declined (plan step 7A.3).

## Totals

| What | Questions |
|---|---:|
| Questions in the input | 4,480 |
| Answerable questions sampled | 3,200 |
| Answerable, kept: right on some samples but not all (1 to 7 of 8) | 725 |
| Answerable, dropped as never right (0 of 8) | 7 |
| Answerable, dropped as always right (8 of 8) | 2,468 |
| To decline, kept: declined on 1 to 7 of 8 | 392 |
| To decline, dropped as never declined (0 of 8) | 163 |
| To decline, dropped as always declined (8 of 8) | 725 |
| Kept in total, written to `data/rounds/round_0_9b/from_round0.jsonl` | 1,117 |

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

The subtype says why a question must be declined, such as `ambiguous_column`: a plain word fits 2 columns. Each cell counts questions.

| Subtype | Sampled | Kept | Never declined (0 of 8) | Always declined (8 of 8) |
|---|---:|---:|---:|---:|
| action | 102 | 51 | 11 | 40 |
| ambiguous_column | 137 | 39 | 98 | 0 |
| analysis | 102 | 40 | 2 | 60 |
| forecast | 107 | 54 | 4 | 49 |
| hidden_column | 220 | 50 | 24 | 146 |
| missing_attribute | 210 | 24 | 16 | 170 |
| outside_knowledge | 113 | 9 | 1 | 103 |
| undefined_metric | 141 | 59 | 4 | 78 |
| vague_reference | 148 | 66 | 3 | 79 |

## How often a run repeats a question

A 300-step run draws 8 questions per step, 2,400 draws in all. The abstention runs draw from all 1,117 questions kept, so each comes up about 2.1 times on average. The accuracy-only baseline draws from the kept answerable ones alone, 725 questions, so each comes up about 3.3 times on average.

## Sample counts

Every question had exactly 8 samples.
