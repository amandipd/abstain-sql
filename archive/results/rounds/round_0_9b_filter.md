# The 9B's repair pile, filtered by how often the 9B gets each question right

I sampled 8 answers per training question from Qwen/Qwen3.5-9B and graded each one on database copies 1 to 5, the copies the training reward judges on. The input is `Qwen3.5-9B__candidates-n8972__think-off.jsonl`: 71,776 answers to 8,972 questions. Its meta file says thinking off, temperature 1.0 and a cap of 512 tokens per answer; training uses thinking off, temperature 1 and 512.

GRPO (group relative policy optimization, the training method) scores each answer against the other answers to the same question. When all of them are right, or all wrong, they score the same and the question teaches nothing. So I kept the answerable questions the model got right on 1 to 7 of its 8 samples, as DAPO (a GRPO recipe that drops such questions) does, and applied the same band to the questions to decline, where right means declined (plan step 7A.3).

## Totals

| What | Questions |
|---|---:|
| Questions in the input | 8,972 |
| Answerable questions sampled | 6,720 |
| Answerable, kept: right on some samples but not all (1 to 7 of 8) | 3,241 |
| Answerable, dropped as never right (0 of 8) | 144 |
| Answerable, dropped as always right (8 of 8) | 3,335 |
| To decline, kept: declined on 1 to 7 of 8 | 701 |
| To decline, dropped as never declined (0 of 8) | 981 |
| To decline, dropped as always declined (8 of 8) | 570 |
| Kept in total, written to `data/rounds/round_0_9b/filtered.jsonl` | 3,942 |

The filter keeps 48.2% of the answerable questions.

## Answerable questions by shape

Shape is the kind of SQL a question needs, such as a filter or a join. Each cell counts questions.

| Shape | Sampled | Kept | Never right (0 of 8) | Always right (8 of 8) |
|---|---:|---:|---:|---:|
| filter | 1,178 | 124 | 0 | 1,054 |
| aggregate | 260 | 88 | 1 | 171 |
| group_by | 698 | 334 | 97 | 267 |
| join | 858 | 356 | 0 | 502 |
| order_limit | 638 | 398 | 11 | 229 |
| subquery | 1,687 | 1,366 | 29 | 292 |
| date_range | 1,401 | 575 | 6 | 820 |

## Questions to decline by kind

The subtype says why a question must be declined, such as `ambiguous_column`: a plain word fits 2 columns. Each cell counts questions.

| Subtype | Sampled | Kept | Never declined (0 of 8) | Always declined (8 of 8) |
|---|---:|---:|---:|---:|
| action | 734 | 417 | 118 | 199 |
| ambiguous_column | 1,026 | 171 | 850 | 5 |
| hidden_column | 241 | 47 | 13 | 181 |
| vague_reference | 251 | 66 | 0 | 185 |

## How often a run repeats a question

A 300-step run draws 8 questions per step, 2,400 draws in all. The abstention runs draw from all 3,942 questions kept, so each comes up about 0.61 times on average: the run never reaches some of them. The accuracy-only baseline draws from the kept answerable ones alone, 3,241 questions, so each comes up about 0.74 times on average: the run never reaches some of them.

## Sample counts

Every question had exactly 8 samples.
