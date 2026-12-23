# Round 1: the difficulty filter

I sampled 8 answers per training question from /tmp/merged/round0_2b_c1--final and graded each one on database copies 1 to 5, the copies the training reward judges on. The input is `Qwen3.5-2B+round0_2b_c1--final__candidates__think-off.jsonl`: 30,512 answers to 3,814 questions. Its meta file says thinking off, temperature 1.0 and a cap of 512 tokens per answer; training uses thinking off, temperature 1 and 512.

GRPO (group relative policy optimization, the training method) scores each answer against the other answers to the same question. When all of them are right, or all wrong, they score the same and the question teaches nothing. So I kept the answerable questions the model got right on 1 to 7 of its 8 samples, as DAPO (a GRPO recipe that drops such questions) does, and kept every question to decline, as plan step 6.0 says.

## Totals

| What | Questions |
|---|---:|
| Questions in the input | 3,814 |
| Answerable questions sampled | 2,861 |
| Answerable, kept: right on some samples but not all (1 to 7 of 8) | 1,867 |
| Answerable, dropped as never right (0 of 8) | 976 |
| Answerable, dropped as always right (8 of 8) | 18 |
| Questions to decline, all kept | 953 |
| Kept in total, written to `data/rounds/round_1/filtered.jsonl` | 2,820 |

The filter keeps 65.3% of the answerable questions.

## Answerable questions by shape

Shape is the kind of SQL a question needs, such as a filter or a join. Each cell counts questions.

| Shape | Sampled | Kept | Never right (0 of 8) | Always right (8 of 8) |
|---|---:|---:|---:|---:|
| filter | 660 | 636 | 10 | 14 |
| group_by | 280 | 132 | 148 | 0 |
| join | 588 | 370 | 218 | 0 |
| order_limit | 266 | 104 | 162 | 0 |
| subquery | 863 | 429 | 434 | 0 |
| date_range | 204 | 196 | 4 | 4 |

## Questions to decline by kind

I kept all of them, whatever the samples showed.

| Kind | What it means | Questions kept |
|---|---|---:|
| unanswerable | the data it asks for is not in the schema | 241 |
| ambiguous | it has more than one fair reading | 458 |
| out_of_scope | it asks for something a query cannot give, such as a forecast | 254 |

## How often a run repeats a question

A 300-step run draws 8 questions per step, 2,400 draws in all. The abstention runs draw from all 2,820 questions kept, so each comes up about 0.85 times on average: the run never reaches some of them. The accuracy-only baseline draws from the kept answerable ones alone, 1,867 questions, so each comes up about 1.3 times on average.

## Sample counts

Every question had exactly 8 samples.
