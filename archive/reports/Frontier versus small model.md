# Frontier models or small models: should the project switch?

Checked 13 December 2026. The question: instead of reward-training small Qwen3.5 models, should I take frontier models (the largest commercial models: GPT, Claude, Gemini), find SQL tasks they fail on, fine-tune them, and climb with reinforcement learning (learning from rewards)? 5 searches ran in parallel; their notes, with every source link, are in `research_notes/Frontier versus small model/`.

**The short answer: do not switch; keep the small open models and borrow the good part of the idea.** Use frontier models to find hard questions and as comparison points, add a harder tier of questions so the 4B and 9B have room to improve, and keep training on open models I can inspect.

## Why not switch

**Closed frontier models can barely be trained any more.** OpenAI's self-serve fine-tuning closes on 15 December 2026, and its only reinforcement fine-tuning model (o4-mini) shut down on 23 October 2026. No current Claude model can be fine-tuned. Google is the only closed option: Gemini 3.5 Flash and 3.1 Flash-Lite accept a custom grader in preview, at about $76 to $610 for one pass over 4,000 questions on 3.5 Flash, depending on whether sampled answers are billed (the docs do not say).

**The switch would break the certified guarantee.** My error cap comes from Learn-then-Test on the model's log-probability (how likely it found each word it wrote). Claude never returns log-probabilities ("Always empty" in Anthropic's docs); Gemini 3.x and 4 do not; OpenAI returns them only with reasoning off, and some models cannot turn reasoning off. The fallback is to ask several times and score how often the answers agree, which is exactly what "Know When to Abstain" (arXiv 2611.31190) already published for SQL.

**The frontier race belongs to labs.** ReViSQL fine-tunes a 235-billion-parameter model to 92.96% on an expert-checked BIRD set; Arctic-Text2SQL-R1 topped BIRD's test set with a 32B model. Their compute is roughly 100 to 1,000 times a $300 budget (an estimate). Many "tasks frontier models fail" are broken tasks: ReViSQL found labelling errors in 61% of the BIRD training items it checked.

**Frontier-written reference answers are often wrong.** Expert audits find 34% to 66% of gold SQL in BIRD and Spider 2.0 is wrong. My template-built gold SQL is correct by construction, which is a strength worth keeping. All 3 big providers also forbid using their outputs to train competing models; DeepSeek allows it.

## What the test drive says about difficulty

| Model size | Answerable right | Should-decline declined | Training signal |
|---|---:|---:|---|
| 0.8B | 47% | 7% | Plenty, but fails on basics |
| 2B | 56% | 7% | In the sweet spot |
| 4B | 94% | 71% | Little left on answerable |
| 9B | 94% | 100% | Almost none |

Reward training (GRPO) learns only from questions a model sometimes gets right and sometimes wrong; a question every sample gets right, or every sample gets wrong, gives zero signal. The usual rule of thumb keeps questions solved 20% to 80% of the time. The 2B sits in that zone; the 4B and 9B mostly do not. These are rates from 50 questions, so the 9B's true miss rate could sit anywhere from under 1% to about 19%.

The failure analysis found why the data is easy: only 2.5% of answerable questions chain 2 joins and none go deeper; there are no window functions (ranks, running totals), no LEFT JOIN, no NULL handling, no CASE, no UNION; and the "hard" label does not predict difficulty (the 4B got all 11 "hard" questions right). It also found one accidental trap: a question with 2 join routes to the same table, which 3 of 4 big-model runs got wrong. The reference query was right. No failure came from a wrong reference query.

## What I recommend

1. **Keep Qwen3.5-2B as the main model and the small-model plan.** It is the only route that keeps the certified guarantee, fits the budget, and stays reproducible.
2. **Add a harder tier of questions, built so the reference stays correct by construction:** 2 routes to the same table (the trap, made on purpose), 3-step join chains, averages of counts, top 1 per group, running totals, days between dates, grouping by month, fractions, "both" or "neither" questions. Add 2 new decline types that stay correct by construction: asking for a time of day when only dates are stored, and asking to connect tables with no link. NULL-aware questions need the filler to write empty values first.
3. **Use frontier models 2 ways, never as judges or answer writers.** As difficulty filters: run 1 or 2 models once and mark each question solved or failed by executing their SQL, which keeps the no-LLM-judge rule; about $10 to $20 for an evaluation slice. As baselines: score them with answer agreement and stated confidence under the same Learn-then-Test procedure; about $34 per model per pass with reasoning off, halved with batch pricing.
4. **Filter training questions by difficulty:** sample 8 answers per question from the 2B and keep questions it solves some of the time, as DAPO and SQL-Trail do.
5. **Make "abstains better than frontier models" a headline comparison.** PremiseSQL finds frontier models accept false premises by default, and AbstentionBench finds reasoning training cuts abstention by 24%.
6. **Optional top rung later:** an open 35B model with only 3B active per word (Qwen4-35B-A3B) costs about $53 per GRPO pass on Tinker, a hosted trainer that lets me download the weights. That could replace or join the 9B if a bigger rung is wanted.
7. **Apply for Modal's academic credit** (up to $10,000), which would cover all of the above.

**Before building the hard tier,** rerun the 4 sizes on at least 200 dev questions balanced across SQL types, for about $1 to $3 of credit. 50 questions cannot rank the 4B against the 9B or prove the data is used up.
