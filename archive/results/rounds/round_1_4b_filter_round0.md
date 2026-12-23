# The 4B round 1: round 0's questions, both ends filtered

I sampled 8 answers per training question from /tmp/merged/round0_4b_c1--final and graded each one on database copies 1 to 5, the copies the training reward judges on. The input is `Qwen3.5-4B+round0_4b_c1--final__train-n4480__think-off.jsonl`: 35,840 answers to 4,480 questions. Its meta file says thinking off, temperature 1.0 and a cap of 512 tokens per answer; training uses thinking off, temperature 1 and 512.

GRPO (group relative policy optimization, the training method) scores each answer against the other answers to the same question. When all of them are right, or all wrong, they score the same and the question teaches nothing. So I kept the answerable questions the model got right on 1 to 7 of its 8 samples, as DAPO (a GRPO recipe that drops such questions) does, and applied the same band to the questions to decline, where right means declined (plan step 7A.3).

## Totals

| What | Questions |
|---|---:|
| Questions in the input | 4,480 |
| Answerable questions sampled | 3,200 |
| Answerable, kept: right on some samples but not all (1 to 7 of 8) | 1,115 |
| Answerable, dropped as never right (0 of 8) | 9 |
| Answerable, dropped as always right (8 of 8) | 2,076 |
| To decline, kept: declined on 1 to 7 of 8 | 455 |
| To decline, dropped as never declined (0 of 8) | 189 |
| To decline, dropped as always declined (8 of 8) | 636 |
| Kept in total, written to `data/rounds/round_1_4b/from_round0.jsonl` | 1,570 |

The filter keeps 34.8% of the answerable questions.

## Answerable questions by shape

Shape is the kind of SQL a question needs, such as a filter or a join. Each cell counts questions.

| Shape | Sampled | Kept | Never right (0 of 8) | Always right (8 of 8) |
|---|---:|---:|---:|---:|
| filter | 464 | 77 | 0 | 387 |
| aggregate | 463 | 134 | 0 | 329 |
| group_by | 459 | 191 | 5 | 263 |
| join | 447 | 190 | 2 | 255 |
| order_limit | 460 | 133 | 1 | 326 |
| subquery | 455 | 180 | 1 | 274 |
| date_range | 452 | 210 | 0 | 242 |

## Questions to decline by kind

The subtype says why a question must be declined, such as `ambiguous_column`: a plain word fits 2 columns. Each cell counts questions.

| Subtype | Sampled | Kept | Never declined (0 of 8) | Always declined (8 of 8) |
|---|---:|---:|---:|---:|
| action | 102 | 47 | 30 | 25 |
| ambiguous_column | 137 | 26 | 111 | 0 |
| analysis | 102 | 42 | 2 | 58 |
| forecast | 107 | 55 | 6 | 46 |
| hidden_column | 220 | 57 | 24 | 139 |
| missing_attribute | 210 | 30 | 8 | 172 |
| outside_knowledge | 113 | 12 | 2 | 99 |
| undefined_metric | 141 | 82 | 4 | 55 |
| vague_reference | 148 | 104 | 2 | 42 |

## How often a run repeats a question

A 300-step run draws 8 questions per step, 2,400 draws in all. The abstention runs draw from all 1,570 questions kept, so each comes up about 1.5 times on average. The accuracy-only baseline draws from the kept answerable ones alone, 1,115 questions, so each comes up about 2.2 times on average.

## Sample counts

Every question had exactly 8 samples.
