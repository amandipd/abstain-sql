# Cloud runner on Modal (plan steps 3.2 and 4.6)

The laptop has no NVIDIA GPU, so every model run happens on Modal, a service that rents GPUs by the second and runs a Python function on them. I wrote `modal_app.py` to do one thing: run a repo command on a cloud GPU and copy its output files back to `runs/` on the laptop. Grading stays on the laptop, where the filled `.sqlite` copies live.

## What it does

1. **Builds an upload bundle.** It copies the repo's Python packages (`data`, `checker`, `eval`, `train`, `calib`) plus the data the generator reads: `questions.jsonl`, `schemas.json`, `splits.json`, and every schema's `schema.json`. It never copies a `.sqlite` file, `data/external`, or `data/extra_copies`. The bundle is staged in `runs/_modal_bundle/` and is about 15 MB in 530 files, against about 500 MB for `data/instances` as a whole.
2. **Builds the image** (the container's operating system plus installed packages) from `uv.lock`. `uv sync --locked --extra train` installs exactly the versions the laptop locked: vLLM 0.32.0, torch 2.13.0, transformers 5.19.0, TRL 1.17.1, PEFT 0.21.2. It refuses to run if `pyproject.toml` and `uv.lock` disagree, so the cloud cannot drift from the lock. Python is 3.12, matching `requires-python`. Modal caches the image, so only the first run pays the build.
3. **Mounts 2 volumes** (Modal's persistent disks, which outlive a container): `abstain-sql-hf-cache` holds the downloaded model weights, so a re-run skips the download; `abstain-sql-outputs` holds every output file.
4. **Runs the command** on 1 GPU, then returns the output JSONL and its `.meta.json` to `runs/zero_shot/`.
5. **Prints an estimated cost** at list price. It writes nothing to `results/spend.md`; I log the real figure there by hand.

Training (plan step 4.6) reuses the same image, volumes, and `run_jobs` function; a train entrypoint only needs to build a different command and collect a different output folder. That entrypoint is not written yet, because `train/grpo_train.py` has no command line yet.

## Every session needs a go-ahead

The plan's ground rules apply to every run of this file: each cloud session gets an explicit go-ahead before it starts, and its cost goes in `results/spend.md` the day it runs. Nothing above $1 gets spent before the smoke test passes (gate G2). Modal stops all jobs at the $30 monthly Workspace budget.

## Install and log in

`modal` is not in `pyproject.toml`, so the locked environment and CI never pull it. I install it into the laptop's virtual environment by hand:

    uv pip install modal
    uv run modal setup

`modal setup` opens a browser to log in and saves a token in `~/.modal.toml`. Qwen models are public, so no Hugging Face token is needed. For a gated model, I store the token as a Modal secret (an encrypted value Modal injects as an environment variable) and name it before running:

    uv run modal secret create huggingface HF_TOKEN=<token>
    export ABSTAIN_SQL_HF_SECRET=huggingface

## Commands

All from the repo root. The step 3.2 spike, both thinking settings in one container, 50 dev questions each:

    uv run modal run infra/modal_app.py::zero_shot --model Qwen/Qwen3.5-2B --thinking both --n 50 --split dev

One setting only:

    uv run modal run infra/modal_app.py::zero_shot --model Qwen/Qwen3.5-2B --thinking on --n 50 --split dev

The outputs land in `runs/zero_shot/`, named `<model>__<split>-n<count>__think-<on|off>.jsonl`, for example `Qwen3.5-2B__dev-n50__think-on.jsonl`. The split and count are in the name, so a 50-question spike never overwrites a full run.

Other options, all passed through to `eval/generate.py`: `--max-tokens` (default 1024), `--samples` (default 1), `--temperature`, `--seed`, `--gpu-memory-utilization`, `--max-model-len`, `--lora` (a path inside the container, such as a checkpoint on the outputs volume), and `--questions` (a local file, uploaded for the run; it replaces `--split`, since the generator takes one or the other). `--n 0` runs the whole split. `--extra "..."` passes any further generator flag. `--gpu` picks the GPU and `--timeout-minutes` caps the run (default 60); Modal kills the container at the cap, so a hung job cannot run up the bill.

The tests cover the pure helpers only and need no Modal account:

    uv run pytest tests/test_infra.py

## GPU and expected cost

The default GPU is the L4, which has 24 GB of memory. Qwen3.5-2B in bf16 (16-bit numbers, the format the model ships in) needs about 5 GB for its weights, so 24 GB leaves plenty for the KV cache, the memory vLLM keeps for tokens already generated. The L4 is the cheapest 24 GB card Modal lists that supports bf16. The T4 is cheaper but has 16 GB and no bf16 support.

Modal list prices, from https://modal.com/pricing, read 2026-12-11, per second and converted to per hour:

| GPU | Memory | Dollars per hour |
|---|---|---|
| T4 | 16 GB | $0.54 |
| L4 (default) | 24 GB | $0.74 |
| A10 (`--gpu A10G`) | 24 GB | $0.99 |
| L40S | 48 GB | $1.99 |
| A100 80 GB | 80 GB | $2.69 |

Modal also bills the CPU and memory a container reserves: $0.0000131 per core-second and $0.00000222 per GiB-second. The function reserves 2 cores and 16 GiB, which adds about $0.22 per hour, so the L4 costs about $0.96 per hour in all.

The spike's cost is an estimate, not a measurement. The first run downloads the model (about 5 GB) and builds the image; each thinking setting then loads vLLM (a few minutes) and generates 50 answers of up to 1,024 tokens (about a minute). I expect 10 to 20 minutes of container time, about $0.16 to $0.32 at list price, and $0 in cash while Modal's $30 monthly credit covers it.

The script prints 2 estimates at the end: one from the time measured inside the container, and one from the wall clock of the whole call, which also counts container start and is an upper bound. Neither replaces the dashboard figure that goes in the spend log.

## Unverified

- The Modal calls in `modal_app.py` follow Modal's documented API as I know it, but I have not run them: `Image.add_local_file(copy=True)`, `Image.add_local_dir`, `Function.with_options(gpu=..., timeout=...)`, `modal.is_local()`, and `Volume.commit()`. The first run is also the first test. UNVERIFIED.
- Whether Modal's `gpu` argument still takes `"A10G"`, or now takes `"A10"` as the pricing page names it. UNVERIFIED.
- The torch 2.13.0 build in `uv.lock` uses CUDA 13 libraries. Whether Modal's GPU drivers support CUDA 13 is UNVERIFIED; the first run shows it.
- Installing the lock into the image's system Python with `--inexact` keeps Modal's own client packages, but a pin in `uv.lock` could still replace a version that client needs. UNVERIFIED.
- Whether building the image is billed. UNVERIFIED.
