# Frontier models as zero-shot baselines: cost and confidence signals

Checked 13 Dec 2026 against official pricing and API docs. Anything I could not confirm on an official page is marked UNVERIFIED.

"Zero-shot baseline" here means: send each question to a big hosted model with no fine-tuning and no worked examples, and score what comes back.

## Bottom line

- Cost is not the obstacle. One pass over all 9,000 questions on a top model costs about $35 to $250. Five samples on dev plus calibration costs about $85 to $620. The Batch API (send requests as one file, get results back within 24 hours) halves every number.
- Token log-probabilities are the obstacle. A log-probability is the model's own score for how likely each word it wrote was; summing them gives a sequence log-probability, the confidence score our Learn-then-Test guarantee (a statistical test that picks an abstain threshold with a proven error bound) is built on.
  - Anthropic (all Claude models): never returned.
  - Google Gemini 3.x and 4: not returned. Google says this is intended.
  - OpenAI: returned only on some GPT-5.x/GPT-6 models, and only with reasoning switched off (`reasoning_effort: "none"`). Models that cannot switch reasoning off (GPT-6 Astra, GPT-6.2 Sol, GPT-6.2 Astra) give none.
  - DeepSeek: the API documents `logprobs` on both current models. Behaviour in thinking mode is UNVERIFIED.
- So the frontier baseline has to use a different confidence signal from our own model: agreement across 5 samples, or a confidence the model states in words. Both work with Learn-then-Test, because the test only needs some score per answer and a held-out set to calibrate on; it does not need log-probabilities specifically.
- Terms of service: OpenAI, Anthropic and Google all forbid using their outputs or services to build competing models. DeepSeek explicitly allows it. Do not train on frontier outputs from the first three.

## Workload assumptions

- Questions: 2,240 each in dev, calibration, test and held-out, about 9,000 in total.
- Input per call: about 900 tokens (midpoint of 600 to 1,200; a token is about three-quarters of a word).
- Output per call without reasoning: about 200 tokens.
- Output per call with reasoning: about 1,200 tokens (200 of answer plus about 1,000 of hidden "thinking"). The 1,000 figure is my estimate, UNVERIFIED; SQL questions at low effort may think less. Reasoning tokens are billed as output on every provider below.
- Job A: 1 sample on all 9,000 questions.
- Job B: 5 samples on the 4,480 dev and calibration questions, which is 22,400 calls.
- Claude 4.7 and later models use a tokenizer that produces about 30% more tokens for the same text, so Claude costs may run about 30% above the table.

## Prices (USD per million tokens, standard tier)

| Model | Input | Output | Batch price |
|---|---|---|---|
| Claude Fable 5.2 (Anthropic top) | $8 | $40 | half |
| Claude Opus 5.5 | $4 | $20 | half |
| Claude Sonnet 5.5 | $2 | $10 | half |
| Claude Haiku 5.5 | $0.10 | $0.50 | half |
| GPT-6.3 Astra (OpenAI top) | $8 | $40 | half |
| GPT-6.2 Sol / GPT-6 Sol | $2 | $10 | half |
| GPT-5.5 | $5 | $30 | half |
| GPT-6 Luna (small) | $0.10 | $0.50 | half |
| Gemini 3.1 Pro Preview | $2 | $12 | half |
| Gemini 3.8 Flash | $0.75 (to $1.50 on 1 Jan 2027) | $3.75 (to $7.50) | half |
| DeepSeek V4 Pro | $1.32 peak, $0.66 off-peak | $3.96 peak, $1.98 off-peak | no batch tier listed |
| DeepSeek Flash | $0.30 peak | $1.20 peak | no batch tier listed |

Gemini output prices include thinking tokens. DeepSeek peak hours are 01:00–04:00 and 06:00–10:00 UTC on weekdays; off-peak is half price. Repeated prompts are much cheaper on DeepSeek (cache hits cost about 1/30 of the input price), which helps Job B because the 5 samples share one prompt.

## Estimated cost, standard tier

Job A is one pass over 9,000 questions. Job B is 5 samples on 4,480 questions. Batch tier is half of each figure (not DeepSeek).

| Model | Job A, no reasoning | Job A, reasoning | Job B, no reasoning | Job B, reasoning |
|---|---|---|---|---|
| Claude Fable 5.2 | not possible (always reasons) | $497 | not possible | $1,236 |
| Claude Opus 5.5 | not possible (always reasons) | $248 | not possible | $618 |
| Claude Sonnet 5.5 | $34 | $124 | $85 | $309 |
| GPT-6.3 Astra | UNVERIFIED if reasoning can be off | $497 | UNVERIFIED | $1,236 |
| GPT-6 Sol (effort none) | $34 | $124 | $85 | $309 |
| GPT-5.5 (effort none) | $95 | $365 | $235 | $907 |
| Gemini 3.1 Pro Preview | UNVERIFIED if thinking can be off | $146 | UNVERIFIED | $363 |
| Gemini 3.8 Flash (2026 price) | $13 | $47 | $32 | $116 |
| DeepSeek V4 Pro (peak) | $18 | $53 | $44 | $133 |
| Claude Haiku 5.5 / GPT-6 Luna | $2 | $6 | $4 | $15 |

Reading the table: running Claude Opus 5.5 once on all 9,000 questions costs about $248, or about $124 through the Batch API. That is about 3 cents per question at full price.

Notes on reasoning switches:
- Claude Opus 5.5 and Fable 5.2: thinking cannot be disabled; the lowest setting is `effort: "low"`. Claude Sonnet 5.5 can turn thinking off with `thinking: {type: "between_tools"}`.
- GPT-6.2 Sol, GPT-6.2 Astra and GPT-6 Astra reject `reasoning_effort: "none"`. GPT-6 Sol and GPT-5.5 accept it; their default is `medium`.
- DeepSeek V4 thinks by default (effort `high`); `{"thinking": {"type": "disabled"}}` turns it off.

## Question 2: do the APIs return token log-probabilities?

| Provider | Log-probs returned? | Reasoning models? | Source |
|---|---|---|---|
| Anthropic | No, on every model | Not applicable | Claude OpenAI-compat docs: `logprobs` "Ignored", response `logprobs` "Always empty" |
| OpenAI | Yes, on Chat Completions with `logprobs: true` | Only with reasoning off (`reasoning_effort: "none"`); see below | API reference; reasoning guide |
| Google Gemini | No on Gemini 3.x and 4 | Gemini 2.5 Flash/Pro still return them | Vertex reference: deprecated for 3.x; Google forum staff: "working as intended" |
| DeepSeek | Yes, `logprobs` and `top_logprobs` (up to 20) | Thinking mode: UNVERIFIED | API reference |

OpenAI detail:
- The official API reference documents `logprobs` and `top_logprobs` and uses `gpt-6-sol` with `reasoning_effort: "none"` in its example. It says parameter support "can differ by model, especially for newer reasoning models".
- With reasoning on (the default), OpenAI rejects log-prob requests. This comes from third-party docs (Vercel AI SDK, UK AISI Inspect) and the OpenAI community forum, not an OpenAI page: UNVERIFIED on an official page, but consistent across sources.
- The Vercel AI SDK docs say GPT-6 and later do not support log-probs at all; this conflicts with OpenAI's own example. Test one call before relying on it. UNVERIFIED.
- Models that cannot switch reasoning off (GPT-6 Astra, GPT-6.2 Sol, GPT-6.2 Astra) therefore cannot return log-probs.

Practical upshot: a sequence log-probability baseline is possible only with GPT-6 Sol or GPT-5.x at reasoning off, Gemini 2.5, or DeepSeek. With reasoning off, these are weaker than their reasoning modes, so this is not a true "best frontier model" baseline. The strongest models (Claude Fable/Opus, GPT-6.x Astra, Gemini 3.1 Pro) give no log-probs at all.

A second caveat: even where log-probs exist, they cover only the visible answer tokens, not any hidden reasoning, so the score means something slightly different from our own model's score.

## Question 3: confidence signals that remain

1. **Self-consistency, or agreement across samples.** Draw 5 answers per question. Run each SQL query and group answers that return the same result. Confidence is the share of the 5 that agree with the most common result (so 1.0, 0.8, 0.6, 0.4 or 0.2). Cost is 5 times a single pass: Job B in the table. It works on every provider. One weakness: only 5 possible values, so the abstain threshold is coarse; 10 samples gives finer steps at double the cost.
   - Sampling settings: Claude 4.7 and later reject `temperature` below 1, so the samples vary at the default setting. OpenAI reasoning models also reject `temperature`. This is fine for agreement, since we want natural variation.
   - Claude's OpenAI-compatible endpoint requires `n = 1`, so 5 samples means 5 separate requests. Prompt caching (reusing the shared prompt) cuts the repeated input cost on Claude to 5% of the normal input price on Opus 5.5 and Sonnet 5.5.
2. **Verbalized confidence.** Ask the model to output a number from 0 to 100 with its answer. This adds about 5 to 10 output tokens per call, so it is nearly free: under 5% on top of Job A. It is known to be poorly calibrated (models cluster on round numbers like 90 or 95), but Learn-then-Test only needs the score to rank answers, and the calibration set fixes the threshold.
3. **Combine them.** Agreement share plus verbalized confidence, or agreement used as a tie-breaker. The cost is the same as Job B.
4. **Run a judge model.** Ask a second model whether the SQL answers the question. This costs about one more pass (Job A again). Optional.

For the paper, the cleanest comparison is: our model with log-probs versus frontier models with agreement plus verbalized confidence, all calibrated with the same Learn-then-Test procedure on the same calibration split.

## Question 4: terms on training other models with outputs

| Provider | Training on outputs allowed? | Exact clause |
|---|---|---|
| OpenAI | No, if the model competes with OpenAI | Services Agreement 3.3(e): may not "use Output to develop artificial intelligence models that compete with OpenAI's products and services". Exception: classifiers or embedding models kept in-house, and fine-tuning OpenAI's own models. |
| Anthropic | No | Commercial Terms D.4: may not "access the Services to build a competing product or service, including to train competing AI models" without approval |
| Google Gemini API | No | Gemini API terms: "You may not use the Services to develop models that compete with the Services" |
| DeepSeek | Yes | Open Platform Terms 4.2(3), effective 29 Apr 2026: Inputs and Outputs may be used for "training other models (such as model distillation)" |

What counts as "competing" is not defined, and a text-to-SQL model is arguably a narrow use. That is a legal judgement, not mine to make. The safe rule: use OpenAI, Anthropic and Google models only as evaluation baselines; if frontier outputs are ever needed as training data, take them from DeepSeek.

One caution on DeepSeek: a US government advisory (AA26-251A, 8 Sep 2026) accuses DeepSeek of distilling other companies' models. This does not change DeepSeek's own terms, but reviewers may ask about it. Source seen only via a search summary: UNVERIFIED.

## Recommended baseline set

- Claude Opus 5.5 at `effort: "low"`, Batch API: about $124 for Job A and about $309 for Job B. Agreement plus verbalized confidence only.
- GPT-6 Sol at `reasoning_effort: "none"`: about $34 for Job A. Test log-probs on 10 calls first; if they come back, this is the one frontier baseline that can use the same score as our model.
- Gemini 3.1 Pro Preview: about $146 for Job A with thinking. Agreement plus verbalized confidence.
- DeepSeek V4 Pro, off-peak, thinking off: about $9 for Job A, with log-probs. This is the cheap open-weight point of comparison.
- Total for all four, Job A plus Job B, Batch where offered: about $500 to $700.

## Sources

- Anthropic pricing: https://platform.claude.com/docs/en/about-claude/pricing
- Anthropic OpenAI-compat (logprobs "Ignored"/"Always empty", `n` must be 1, temperature rules): https://platform.claude.com/docs/en/api/openai-sdk
- Anthropic Commercial Terms: https://www.anthropic.com/legal/commercial-terms
- OpenAI pricing: https://developers.openai.com/api/docs/pricing
- OpenAI Chat Completions reference (logprobs): https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
- OpenAI reasoning guide (`none` rejected on GPT-6 Astra, 6.2 Sol, 6.2 Astra): https://developers.openai.com/api/docs/guides/reasoning
- OpenAI model pages: https://developers.openai.com/api/docs/models/gpt-6-sol , https://developers.openai.com/api/docs/models/gpt-6.2-sol , https://developers.openai.com/api/docs/models/gpt-5.5
- OpenAI Services Agreement: https://openai.com/policies/services-agreement/
- Third-party, logprobs need reasoning off (UNVERIFIED on an official page): https://ai-sdk.dev/providers/ai-sdk-providers/openai , https://inspect.aisi.org.uk/reasoning.html , https://community.openai.com/t/logprobs-deprecated-for-gpt-5-models/1355427
- Gemini pricing: https://aistudio.google.com/docs/pricing
- Gemini logprobs deprecated for 3.x: https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/inference
- Google forum, logprobs off on Gemini 3.x and 4: https://discuss.ai.google.dev/t/missing-logprobs-support-in-the-newest-gemini-models-3-1-pro-3-6-flash-on-vertex-ai-and-ai-studio/176557
- Gemini API terms: https://aistudio.google.com/docs/terms
- DeepSeek pricing: https://api-docs.deepseek.com/quick_start/pricing
- DeepSeek API reference (logprobs): https://api-docs.deepseek.com/api/create-chat-completion
- DeepSeek thinking mode: https://api-docs.deepseek.com/guides/thinking_mode
- DeepSeek Open Platform Terms: https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html
