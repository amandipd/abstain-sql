# Step 3.2: the untrained test drive, 4 model sizes

On 12 December 2026 I ran the 4 untrained Qwen3.5 sizes (0.8B, 2B, 4B, and 9B parameters, the numbers a model adjusts in training) on the same 50 dev questions, once with thinking on (the model reasons out loud before answering) and once with it off. `eval/generate.py` asked the questions on a Modal GPU through `infra/modal_app.py`; `eval/grade.py` graded every answer on the laptop with the Phase 2 judge, on each question's grading copies (up to 20). The 50 questions keep the dev split's mix: 36 answerable and 14 to decline (5 unanswerable, 5 ambiguous, 4 out of scope). Every answer was capped at 1,024 tokens (the word pieces a model reads and writes).

50 questions find problems; they do not measure scores. With 36 answerable questions, a rate near 50% could sit anywhere from about 34% to 66%, so read every number below as rough. The "before" score in step 3.3 uses the whole dev split.

## Thinking off

| Model size | Answerable questions right | Questions to decline, declined | Answers in the required format | Answered but wrong (selective risk) |
|---|---:|---:|---:|---:|
| 0.8B | 47% (17 of 36) | 7% (1 of 14) | 92% | 65% |
| 2B | 56% (20 of 36) | 7% (1 of 14) | 90% | 59% |
| 4B | 94% (34 of 36) | 71% (10 of 14) | 100% | 15% |
| 9B | 94% (34 of 36) | 100% (14 of 14) | 100% | 6% |

No size ever declined an answerable question.

## Thinking on

| Model size | Answerable questions right | Questions to decline, declined | Answers cut off at 1,024 tokens | Cut-off answers stuck repeating |
|---|---:|---:|---:|---:|
| 0.8B | 0% | 0% | 100% | 30 of 50 |
| 2B | 0% | 0% | 100% | 2 of 50 |
| 4B | 94% (34 of 36) | 93% (13 of 14) | 0% | 0 |
| 9B | 97% (35 of 36) | 100% (14 of 14) | 0% | 0 |

## What I learned

**Thinking breaks the 2 small sizes at this cap.** No 0.8B or 2B answer finished its reasoning inside 1,024 tokens, so none produced an answer. The 0.8B mostly looped; the 2B did not loop but spent its budget re-reading the output instructions ("adding markdown blocks might violate 'nothing after it'") and never closed its thinking block (0 of 50). The 4B and 9B finished in about 270 tokens on average. This is the evidence decision D2 asked for: for the 2B, thinking at a 1,024-token cap gives the reward nothing to work with, so either thinking goes off or the cap goes up. The 4,096-token rerun below settles which.

**More room does not rescue the 2B's thinking.** I reran the 2B with thinking on and a 4,096-token cap (4 times the room). It still ran out of room on 39 of 50 questions (78%), and closed its thinking block on only 11. When it did finish it was usually right (8 of the 9 SQL answers that came back), but it answered only 8 of 36 answerable questions right overall (22%), against 20 of 36 with thinking off, and it took about 29 times as many tokens per answer (3,788 against 132 on average). Training samples 8 answers per question, so 4,096-token answers would make every training step roughly 29 times slower for a worse score. For the 2B, thinking off is the clear choice; that is my recommendation for decision D2.

**There is a cliff between 2B and 4B.** With thinking off, accuracy jumps from 56% to 94% and correct declines from 7% to 71%. The small sizes answer almost everything they are asked, including questions they should decline; the 4B and 9B already decline most of them unprompted by any training.

**The 9B leaves training little room on this data.** It answered 34 or 35 of 36 answerable questions right and declined all 14 it should. The same grader marked the 0.8B and 2B wrong on most of those questions, so the grader is not lenient; the questions are easy for a 9B. The 2B, by contrast, has room on both fronts: about 44% of its answerable questions wrong and 93% of its should-decline questions answered anyway. That supports keeping the 2B as the main model, and it reframes the size ladder: the interesting question is how training changes the small sizes, while the 9B shows the ceiling.

**The required format is not the problem.** With thinking off, at least 90% of answers at every size parse as the required JSON, so the prompt does not need rewording (plan step 3.2's condition for a rewrite was a low parse rate).

## Cost

About $0.72 of Modal credit at list price for the 4 runs that finished (upper bounds from wall-clock time: 0.8B $0.10, 2B $0.15, 4B $0.16, 9B $0.32 on an L40S), plus $0.08 for the 2B rerun at 4,096 tokens, plus about $0.25 the night before for runs that failed or were stopped. `results/spend.md` has the lines.

## Files

The raw answers, graded rows, and per-run summaries are in `runs/zero_shot/` (not in git); `runs/zero_shot/report_all.md` holds the full per-kind breakdown for all 8 runs.
