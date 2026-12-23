# One API for the frontier models: options, cost, and what to run

4 research agents read each service's public model list and docs on 2026-12-16. No account was opened, so nothing here is tested against a live response; "unverified" marks what no official page confirmed. Prices are US dollars per million tokens (a token is about three-quarters of a word), written as input / output.

## The short answer

- **OpenRouter is the router to use.** One key and one prepaid balance reach the top model of all 3 labs, at each lab's own price, with the half-price batch route (requests queued and answered within 24 hours) and a 5.5% fee on card top-ups.
- **Going direct stays the cheapest by that 5.5%.** The code for it exists in `eval/frontier/`; it needs 3 accounts and 3 keys instead of 1.
- **The best model of each lab costs more than decision D11's picks.** A full test-split pass on all 3 is about $104, against about $74 for D11's models; my recommended package of 3 experiments is about $47 direct, about $49 through OpenRouter.
- **The first step costs $0.23:** 5 questions per model, to measure how many thinking tokens each model really bills. That number is the largest unknown in every estimate below.

## The best model of each lab today

| Lab | Top model | List price | Batch price | Lowest thinking setting |
|---|---|---|---|---|
| Anthropic | Claude Fable 5.2 | $8 / $40 | $4 / $20 | low; cannot be turned off |
| OpenAI | GPT-6.3 Astra | $8 / $40 | $4 / $20 | low; cannot be turned off |
| Google | Gemini 4 Carbon | $4 / $20 | $2 / $10 | low; cannot be turned off |

Google has 2 candidates at the same price. OpenRouter's text calls Gemini 4 Argon "Google's flagship reasoning model" and Gemini 4 Carbon "a frontier Gemini 4 model"; Carbon was listed 4 weeks after Argon, and OpenRouter's own comparison links pair Carbon with Fable 5.2 and GPT-6.3 Astra. I pick Carbon. Google's own model page settles it before the first batch.

Decision D11 names Claude Opus 5.5, one GPT-6 model and Gemini 3.1 Pro. 2 of those 3 are no longer the top of their lab:

| Lab | One tier down | List price | Cheap tier | List price |
|---|---|---|---|---|
| Anthropic | Claude Opus 5.5 | $4 / $20 | Claude Sonnet 5.5 | $2 / $10 |
| OpenAI | GPT-6.2 Sol | $2 / $10 | GPT-6.1 Terra | $1 / $5 |
| Google | Gemini 4 Neon | $3 / $15 | Gemini 4 Hydrogen | $1.50 / $7.50 |

Gemini 3.1 Pro Preview is $2 / $12 and is a generation old.

None of the 3 top models can turn thinking off. My models run with thinking off (decision D2), so the comparison gives the frontier models an advantage mine do not have. That is the conservative direction: a win for my models holds despite it.

## Routers that sell all 3 labs on one bill

| Service | Fee | Half-price batch | Top 3 models | Catch |
|---|---|---|---|---|
| OpenRouter | 5.5% on card top-ups, $0.80 minimum | yes | yes | new accounts get a temporary rate cap |
| Vercel AI Gateway | no markup; card fee passed on, amount unpublished | yes | yes | exact version served is unverified |
| Requesty | 5% on tokens | none found | yes | it translates the thinking setting rather than passing it through |
| Eden AI | 5.5% on top-ups | unverified | yes | French company; terms allow benchmarking |
| Abacus RouteLLM, Martian, Glama | unverified | unverified | yes | billing and company details unverified |

All of them charge each lab's list price for tokens; the fee is the only difference. A router without the batch route costs double, which is why Requesty and Eden AI lose despite similar fees.

Services that do not fit:

- **Cloudflare AI Gateway:** sells credits at a 5% fee; its model list is unverified.
- **Portkey and LiteLLM:** bring-your-own-key only, which means I still open 3 accounts; they add no access.
- **Helicone:** the company is being absorbed by another and its docs are over a year old.
- **Poe:** has no Fable 5.2, no Opus 5.5 and no GPT-6 model.
- **DeepInfra:** has no OpenAI models.
- **AI/ML API:** lists everything, but has a 2.5 out of 5 Trustpilot score, charge complaints, and one claim of an older model served under a newer name.
- **APIMODELS and CCSub:** 76% to 86% below list price. That is the mark of stolen or farmed accounts, and such sellers have been caught swapping in cheaper models. A result from them is worthless.

## The big clouds

| Cloud | Anthropic | OpenAI | Google | Catch |
|---|---|---|---|---|
| Microsoft Foundry | yes | yes | no | Claude needs a paid subscription; no Claude batch |
| Amazon Bedrock | yes | yes | no | top Claude models are gated; no batch for the target models |
| Google Vertex AI | yes | no | yes | Claude needs a Marketplace sign-up per project |
| Databricks | yes | yes | yes | prices and batch unverified; Fable 5.2 needs 30-day prompt storage |
| Snowflake Cortex | yes | yes | no | model names unverified |

No free or student credit pays for Claude on any of them: Azure for Students' $100 excludes it, and Google's $300 trial excludes partner models and, for sign-ups from 2026-11-16, the Gemini API too. The clouds add sign-up friction and remove the batch discount. I rule them out.

## OpenRouter details that matter for a paper

- **Model ids:** `anthropic/claude-fable-5.2`, `openai/gpt-6.3-astra`, `google/gemini-4-carbon`. Dated ids exist (`anthropic/claude-fable-5.2-20261109`, `openai/gpt-6.3-astra-20261211`) and pin the version.
- **Batch:** `POST /api/v1/batches` with `:batch` ids at half price. Results arrive within 24 hours; the docs say most finish in minutes.
- **Thinking:** `reasoning: {effort: "low"}` is passed through to the lab. `effort: "none"` returns an error on all 3 top models.
- **Temperature** (the randomness setting): only Gemini accepts it. I omit it everywhere, as the direct code does.
- **Which company serves the request:** `provider: {only: [...], allow_fallbacks: false}` pins each model to its own lab, so a Claude request cannot be served by a cloud reseller. The response's `model` field reports the version served. Both are documented, not tested.
- **Data:** OpenRouter stores no prompts unless I opt in. Fable 5.2 requires consent to Anthropic's own safety retention. My questions are synthetic, so this costs nothing.
- **2 traps for a new account:** a temporary per-model rate cap for a few days after the first top-up, and an "in-flight budget" that holds each running request's maximum cost against the balance. Setting `max_tokens` on every request and using the batch route avoids both.

## Cost per model

Measured from the real question files: a question is about 631 input tokens with the frozen prompt and about 678 with the "check the question for flaws" wording. The output is an estimate: 800 tokens per answer for a model that thinks, 300 for one that does not.

| Model | 200 dev questions | 600 test questions | Full test split (2,240) |
|---|---|---|---|
| Claude Fable 5.2 | $3.70 | $11.11 | $41.49 |
| GPT-6.3 Astra | $3.70 | $11.11 | $41.49 |
| Gemini 4 Carbon | $1.85 | $5.56 | $20.75 |
| **Top 3 together** | **$9.26** | **$27.78** | **$103.73** |
| D11 as written (Opus 5.5, Astra, Gemini 3.1 Pro) | $6.64 | $19.93 | $74.40 |
| Cheap tier (Sonnet 5.5, Terra, Hydrogen) | $1.33 | $4.00 | $14.94 |

All figures are at batch prices and use the frozen prompt's 631 input tokens; the flaw-check wording adds about $0.10 to experiment 2 below, which I leave out. Output tokens are 86% of the top models' cost, so the estimate moves with the thinking length: at 400 tokens per answer every top-3 figure falls by about 43%; at 2,000 it rises to about 2.3 times.

## Cost by route

The core package below is $46.53 of tokens at batch prices.

| Route | Core package | Why |
|---|---|---|
| Direct, 3 keys | $46.53 | no fee; each lab needs its own prepaid balance |
| OpenRouter, batch | $49.09 | 5.5% fee, $2.56 |
| Vercel AI Gateway, batch | $46.53 plus card fee | fee amount unpublished |
| Requesty | about $97.70 | no batch, so double, plus 5% |
| Eden AI | about $98.20 | batch unverified, so double, plus 5.5% |

One key costs $2.56 more than three. That is the whole price of the convenience.

## The experiments I recommend, in order

| # | Experiment | Size | Cost | What it answers |
|---|---|---|---|---|
| 1 | Settings test | 5 questions, 3 models | $0.23 | Do the settings work, which version answers, and how many thinking tokens bill? |
| 2 | Gate G6 run (plan steps 7.6 and 10.5) | 200 dev questions, 2 prompt wordings, 3 models | $18.52 | Does the round-1 2B beat a frontier model? Which wording is fair to them? |
| 3 | Final test (plan step 10.4) | 600 test questions, the winning wording, 3 models | $27.78 | The flat frontier lines on the headline chart |
| 4 | Thinking check | 100 dev questions at high effort, 3 models | $10.63 | Did the lowest thinking setting handicap the frontier models? |
| 5 | Cheap tier | the same 600 test questions, 3 cheap models | $4.00 | Reliability against cost per question, with my 2B on the same chart |
| 6 | Repeat run | 200 dev questions again, Fable 5.2 only | $3.70 | How much does a score move between 2 identical runs? |

- **Core, experiments 1 to 3: $46.53.** These are the ones the plan already requires.
- **All 6: $64.86,** or $68.43 through OpenRouter.
- Experiment 4 assumes 2,000 output tokens per answer at high effort; experiment 1 does not measure that, so its cost is the least certain.

Why a 600-question sample for the final test: the full split is $103.73 on the top 3, more than the rest of the project. 600 questions put the margin of error on RS at c = 1 at about 0.06 either way, against about 0.03 for all 2,240 (an estimate that assumes about 15% wrong answers). My models are scored on the same 600, so the comparison is paired, which tightens the margin on the gap between them. If experiment 1 shows thinking near 400 tokens, the full split falls to about $59 and becomes affordable.

What I would not run: 5 answers per question from each frontier model (5 times every cost above), and the outside benchmarks on the top 3 before the synthetic test result exists.

## What I built (2026-12-16)

- `eval/frontier/openrouter_batch.py`: the OpenRouter route, with the same functions as the 3 direct routes. It talks plain HTTP, because OpenRouter's batch API is not OpenAI's: the requests go inline in one call with no file upload, one batch holds one model, and the company pin sits at the top of the batch rather than in each request.
- 3 presets that use it: `or-claude-fable-5.2`, `or-gpt-6.3-astra`, `or-gemini-4-carbon`. Each pins its lab with no fallback. Gemini is pinned to `google-vertex`, Google's own cloud, the only Google id the docs name; Vertex batches can take up to 96 hours.
- 2 direct presets for the new top models: `claude-fable-5-2` and `gemini-4-carbon`. The Gemini 4 id is unverified until a first batch returns.
- Every output row records the model that answered and, on the OpenRouter route, the company that served it.
- Decision D11 still names Opus 5.5 and Gemini 3.1 Pro; moving it to Fable 5.2 and Gemini 4 Carbon is the user's call.
- Nothing is sent until `.env.frontier` holds `OPENROUTER_API_KEY` and a batch gets a go-ahead.

## Sources

- OpenRouter: the public models API; docs for reasoning tokens, the batch API, provider selection, limits, the FAQ and pricing.
- Vercel AI Gateway: pricing, models, provider options and batch processing pages. Requesty: pricing, models and reasoning pages. Cloudflare: unified billing. Portkey: model catalog. LiteLLM: managed batches.
- Microsoft Foundry, Amazon Bedrock, Google Vertex AI, Databricks and Snowflake: each vendor's model and batch pages, plus Anthropic's own pages for Claude on each cloud.
- Eden AI, Abacus RouteLLM, Martian, Glama, AI/ML API and Poe: each service's public model-list endpoint.
