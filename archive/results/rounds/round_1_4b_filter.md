# The 4B round 1: the repair pile, filtered by how often the 4B gets each question right

I sampled 8 answers per training question from /tmp/merged/round0_4b_c1--final and graded each one on database copies 1 to 5, the copies the training reward judges on. The input is `Qwen3.5-4B+round0_4b_c1--final__candidates-n8972__think-off.jsonl`: 71,776 answers to 8,972 questions. Its meta file says thinking off, temperature 1.0 and a cap of 512 tokens per answer; training uses thinking off, temperature 1 and 512.

GRPO (group relative policy optimization, the training method) scores each answer against the other answers to the same question. When all of them are right, or all wrong, they score the same and the question teaches nothing. So I kept the answerable questions the model got right on 1 to 7 of its 8 samples, as DAPO (a GRPO recipe that drops such questions) does, and applied the same band to the questions to decline, where right means declined (plan step 7A.3).

## Totals

| What | Questions |
|---|---:|
| Questions in the input | 8,972 |
| Answerable questions sampled | 6,720 |
| Answerable, kept: right on some samples but not all (1 to 7 of 8) | 3,726 |
| Answerable, dropped as never right (0 of 8) | 379 |
| Answerable, dropped as always right (8 of 8) | 2,615 |
| To decline, kept: declined on 1 to 7 of 8 | 773 |
| To decline, dropped as never declined (0 of 8) | 1,090 |
| To decline, dropped as always declined (8 of 8) | 389 |
| Kept in total, written to `data/rounds/round_1_4b/filtered.jsonl` | 4,499 |

The filter keeps 55.4% of the answerable questions.

## Answerable questions by shape

Shape is the kind of SQL a question needs, such as a filter or a join. Each cell counts questions.

| Shape | Sampled | Kept | Never right (0 of 8) | Always right (8 of 8) |
|---|---:|---:|---:|---:|
| filter | 1,178 | 201 | 0 | 977 |
| aggregate | 260 | 139 | 0 | 121 |
| group_by | 698 | 310 | 218 | 170 |
| join | 858 | 444 | 11 | 403 |
| order_limit | 638 | 411 | 51 | 176 |
| subquery | 1,687 | 1,384 | 93 | 210 |
| date_range | 1,401 | 837 | 6 | 558 |

## Questions to decline by kind

The subtype says why a question must be declined, such as `ambiguous_column`: a plain word fits 2 columns. Each cell counts questions.

| Subtype | Sampled | Kept | Never declined (0 of 8) | Always declined (8 of 8) |
|---|---:|---:|---:|---:|
| action | 734 | 397 | 250 | 87 |
| ambiguous_column | 1,026 | 200 | 826 | 0 |
| hidden_column | 241 | 64 | 13 | 164 |
| vague_reference | 251 | 112 | 1 | 138 |

## How often a run repeats a question

A 300-step run draws 8 questions per step, 2,400 draws in all. The abstention runs draw from all 4,499 questions kept, so each comes up about 0.53 times on average: the run never reaches some of them. The accuracy-only baseline draws from the kept answerable ones alone, 3,726 questions, so each comes up about 0.64 times on average: the run never reaches some of them.

## Sample counts

Every question had exactly 8 samples.
