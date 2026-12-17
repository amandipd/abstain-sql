# Frontier models through their batch APIs (plan step 10.4, gate G6)

My models are compared against 3 frontier models: one Claude, one GPT, and Gemini. They are never trained; they answer the same frozen prompt my models answer, and `eval/grade.py` grades their answers with the same judge. I send them through each company's batch API, which queues the requests and returns them within 24 hours at half price. There are 2 routes to the same models. Direct to each company costs nothing extra but needs 3 accounts and 3 keys. OpenRouter, a router that resells all 3 companies' models, needs 1 key and 1 prepaid balance and adds a 5.5% fee on card top-ups; it pins each request to the company itself, so no reseller answers in its place (`results/router_options.md`).

## Adding the API keys

Make a file named `.env.frontier` at the repo root. It is gitignored, so the keys never reach GitHub:

    ANTHROPIC_API_KEY=sk-ant-...
    OPENAI_API_KEY=sk-...
    GEMINI_API_KEY=...
    OPENROUTER_API_KEY=sk-or-...   # only this one is needed for the or- presets

A key exported in the environment wins over the file. Each key comes from its company's developer console: console.anthropic.com, platform.openai.com, aistudio.google.com, and openrouter.ai/keys. A key pays per token from that account's balance, separately from any chat subscription. Then install the SDKs once:

    uv sync --extra frontier

## Running a batch

    python -m eval.frontier presets
    python -m eval.frontier submit --model claude-opus-5-5 --split dev --n 5          # dry run: cost and a preview
    python -m eval.frontier submit --model claude-opus-5-5 --split dev --n 5 --yes    # sends 5 requests
    python -m eval.frontier status --name claude-opus-5-5__dev-n5__normal
    python -m eval.frontier collect --name claude-opus-5-5__dev-n5__normal
    python -m eval.grade runs/frontier/claude-opus-5-5__dev-n5__normal.jsonl --c 1

`submit` without `--yes` sends nothing: it prints the request count and an estimated cost, and writes the first request to `runs/frontier/<name>.preview.json` so I can read exactly what would go out. `--yes` is the go-ahead; every batch also gets a line in `results/spend.md` the day it runs. A sent batch leaves `runs/frontier/<name>.batch.json`, which records the batch id, the settings, and which request is which question, so a second `submit` of the same run refuses unless given `--force`.

Question sets: `--split test` (the default, 2,240 questions), `--subset dev200` (the fixed 200 dev questions gate G6 uses), or `--questions file.jsonl`; `--n` takes a seeded sample. `--variant check-flaws` adds one sentence asking the model to check the question for flaws first (decision D11); its wording is a draft until step 10.5 freezes it.

The first batch for each model should be 5 questions. It costs well under a cent and checks the key, the preset, and the parts of each API this code could not test without one.

## The presets, and what each model cannot do

| Preset | Thinking | Batch price per million tokens (in / out) | Answer cap |
|---|---|---|---|
| claude-opus-5-5 | on: cannot be turned off; effort low | $2 / $10 | 8,192 |
| claude-sonnet-5-5 | off (`between_tools`) | $1 / $5 | 1,024 |
| gpt-6.3-astra | on: lowest effort is low | $4 / $20 | 8,192 |
| gpt-6.2-sol | on: lowest effort is low | $1 / $5 | 8,192 |
| gpt-6.1-terra | off (effort none) | $0.50 / $2.50 | 1,024 |
| gemini-3.1-pro-preview | on: lowest thinking level is low | $1 / $6 | 8,192 |
| claude-fable-5-2 | on: cannot be turned off; effort low | $4 / $20 | 8,192 |
| gemini-4-carbon | on: lowest thinking level is low | $2 / $10 | 8,192 |
| or-claude-fable-5.2 | on, via OpenRouter, pinned to Anthropic | $4 / $20, plus 5.5% fee | 8,192 |
| or-gpt-6.3-astra | on, via OpenRouter, pinned to OpenAI | $4 / $20, plus 5.5% fee | 8,192 |
| or-gemini-4-carbon | on, via OpenRouter, pinned to Google | $2 / $10, plus 5.5% fee | 8,192 |

All 3 companies' strongest models now reason before answering and offer no off switch, so "reasoning off" (decision D2) cannot hold for the top tier. I run each at its lowest setting, give it a larger answer cap because its reasoning counts against the cap, and report the setting beside every score. My models answer with thinking off. If the comparison must be thinking-off on both sides, the presets that allow it are Claude Sonnet 5.5 and GPT-6.1 Terra; Gemini has none. No preset sends a temperature: Claude's current API rejects it, and OpenAI accepts it only with reasoning off.

The Claude facts come from Anthropic's API reference; the OpenAI and Gemini facts come from their documentation as read on 2026-12-14, and the shape of their result files is not confirmed until a first 5-question batch comes back. Each output row records `model_version`, the exact version the provider reports, so a result stays tied to the model that produced it after newer ones appear.

## The files

- `common.py`: presets, the requests (built from `data/generator/prompt.py`, the same text my models see), the cost estimate, the keys, the batch record, and the output rows in `eval/generate.py`'s format.
- `anthropic_batch.py`, `openai_batch.py`, `gemini_batch.py`: one per company, each with the same functions (`build_request`, `submit`, `poll`, `fetch`). Each imports its SDK only when called.
- `openrouter_batch.py`: the same functions for OpenRouter's batch API, which serves all 3 companies' models on one key.
- `__main__.py`: the commands above.

A request that fails keeps its row, with an empty answer and the error, so the grader counts it as unreadable instead of dropping the question: a skipped hard question would flatter the model.
