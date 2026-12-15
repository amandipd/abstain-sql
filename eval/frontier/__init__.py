"""Score frontier models (Claude, GPT, Gemini) on the same questions as my models, through each company's batch API.

Plan step 10.4 and gate G6 (step 7.6). The frontier models are never trained; they answer the same frozen prompt as
my models (data/generator/prompt.py), and their answers are written in eval/generate.py's row format, so
eval/grade.py grades them with the same judge and the same reward table. Nothing here calls an LLM as a judge.

The batch APIs queue requests and return within 24 hours at half the normal price. A run has 3 steps, each a
command (`python -m eval.frontier --help`):

1. `submit`: builds one request per question, prints the request count and an estimated cost, and sends the batch
   only with --yes. Without --yes it is a dry run that writes a preview of the first request and sends nothing.
2. `status`: shows how far the batch has got.
3. `collect`: downloads the answers and writes runs/frontier/<name>.jsonl, ready for `python -m eval.grade`.

API keys are read from the environment or from .env.frontier at the repo root (gitignored); see
eval/frontier/README.md. Each provider's code lives in its own module and imports its SDK only when used, so the
rest of the repo and the tests never need the `frontier` extra.
"""
