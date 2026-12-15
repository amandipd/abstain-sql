# Cloud runners: Modal, and rented GPU machines over SSH (plan steps 3.2 and 4.6)

The laptop has no NVIDIA GPU, so every model run happens on Modal, a service that rents GPUs by the second and runs a Python function on them. I wrote `modal_app.py` to do one thing: run a repo command on a cloud GPU and copy its output files back to `runs/` on the laptop. Grading stays on the laptop, where the filled `.sqlite` copies live.

It works. On 2026-12-12 it ran the step 3.2 test drive: 4 Qwen3.5 sizes (0.8B, 2B, 4B, 9B), 50 dev questions each, thinking on and off, and every run finished. Getting there took 3 fixes on 2026-12-11, each described below where it lives.

## What it does

1. **Builds an upload bundle.** It copies the repo's Python packages (`data`, `checker`, `eval`, `train`, `calib`) plus the data the generator reads: `questions.jsonl`, `schemas.json`, `splits.json`, and every schema's `schema.json`. It never copies a `.sqlite` file, `data/external`, or `data/extra_copies`. The one exception is a training launch, which adds copies 1 to 5 of the schemas its config uses (see "Training"). The bundle is about 15 MB in 530 files, against about 500 MB for `data/instances` as a whole. Each launch stages its own copy in `runs/_modal_bundle_<process id>/` and deletes it when the launch exits. On 2026-12-11, 2 launches running side by side shared one folder, and each one's clean-up deleted files the other was still reading; a folder per launch ends that.
2. **Builds the image** (the container's operating system plus installed packages) from `uv.lock` with `uv sync --frozen --inexact --extra train`. `--frozen` installs exactly the versions the laptop locked, without re-resolving: vLLM 0.32.0, torch 2.13.0, transformers 5.19.0, TRL 1.19.0, PEFT 0.22.0. I first used `--locked`, which refuses to run if `pyproject.toml` and `uv.lock` disagree. It failed on 2026-12-11 with "lockfile needs to be updated", although `uv lock --check` passes on the laptop: Modal's base image points package installers at its own mirror (a copy of the Python package index), so the check compared the lock against a different index. The command now also unsets the mirror's settings. `--frozen` skips the agreement check, so `tests/test_infra.py` makes it instead: the lock must match `pyproject.toml` before a run can use it. `--inexact` keeps the packages Modal's own client needs. The image also installs gcc and g++, because Triton (the compiler behind many GPU kernels) builds small C helpers the first time a kernel runs. Python is 3.12, matching `requires-python`. Modal caches the image, so only the first run pays the build.
3. **Turns off FlashInfer's sampler** with `VLLM_USE_FLASHINFER_SAMPLER=0`. FlashInfer is a library of fast GPU kernels; its sampler, the code that picks each next token, compiles a CUDA kernel on first use, and the slim image has no nvcc, NVIDIA's CUDA compiler. vLLM 0.32.0 logged that FlashInfer was disabled yet still called its sampler during warm-up, which crashed the first 0.8B run on 2026-12-11. The setting keeps vLLM on its own PyTorch sampler.
4. **Mounts 2 volumes** (Modal's persistent disks, which outlive a container): `abstain-sql-hf-cache` holds the downloaded model weights, so a re-run skips the download; `abstain-sql-outputs` holds every output file.
5. **Runs the command** on 1 GPU, then returns the output JSONL and its `.meta.json` to `runs/zero_shot/`.
6. **Prints an estimated cost** at list price. It writes nothing to `results/spend.md`; I log the real figure there by hand.

Training (plan step 4.6) reuses the same image, volumes, and `run_jobs` function; the `train` entrypoint builds a different command and collects a different output folder. It is described under "Training" below.

## Every session needs a go-ahead

The plan's ground rules apply to every run of this file: each cloud session gets an explicit go-ahead before it starts, and its cost goes in `results/spend.md` the day it runs. Nothing above $1 gets spent before the smoke test passes (gate G2). Modal stops all jobs at the $30 monthly Workspace budget.

## Install and log in

`modal` is not in `pyproject.toml`, so the locked environment and CI never pull it. I install it into the laptop's virtual environment by hand, then log in through that environment's Python:

    uv pip install modal
    .venv\Scripts\python.exe -m modal setup

I run Modal as a Python module (`python -m modal`) rather than through the `modal.exe` launcher, for the same reason the tests run as `python -m pytest`: Windows can block the small launcher programs in `.venv\Scripts`. `modal setup` opens a browser to log in and saves a token in `~/.modal.toml`. Qwen models are public, so no Hugging Face token is needed. For a gated model, I store the token as a Modal secret (an encrypted value Modal injects as an environment variable) and name it before running:

    .venv\Scripts\python.exe -m modal secret create huggingface HF_TOKEN=<token>
    export ABSTAIN_SQL_HF_SECRET=huggingface

## Commands

All from the repo root, where `python` is the virtual environment's Python (`.venv\Scripts\python.exe` on the laptop). The step 3.2 test drive, both thinking settings in one container, 50 dev questions each:

    python -m modal run infra/modal_app.py::zero_shot --model Qwen/Qwen3.5-2B --thinking both --n 50 --split dev

Thinking off only, the setting every trained model uses:

    python -m modal run infra/modal_app.py::zero_shot --model Qwen/Qwen3.5-2B --thinking off --n 50 --split dev

The 9B needs a 48 GB card (see below):

    python -m modal run infra/modal_app.py::zero_shot --model Qwen/Qwen3.5-9B --thinking off --n 50 --split dev --gpu L40S

The outputs land in `runs/zero_shot/`, named `<model>__<split>-n<count>__think-<on|off>.jsonl`, for example `Qwen3.5-2B__dev-n50__think-off.jsonl`. The split and count are in the name, so a 50-question run never overwrites a full one. The token cap is not in the name, so a rerun at another cap does overwrite; for the 2B's 4,096-token rerun I renamed the files by hand (`think-on-cap1024`, `think-on-cap4096`). Grading then runs on the laptop:

    uv run python -m eval.grade runs/zero_shot/Qwen3.5-2B__dev-n50__think-off.jsonl

Other options, all passed through to `eval/generate.py`: `--max-tokens` (default 1024), `--samples` (default 1), `--temperature`, `--seed`, `--gpu-memory-utilization`, `--max-model-len`, and `--questions` (a local file, uploaded for the run; it replaces `--split`, since the generator takes one or the other). `--n 0` runs the whole split. `--extra "..."` passes any further generator flag. `--gpu` picks the GPU and `--timeout-minutes` caps the run (default 60); Modal kills the container at the cap, so a hung job cannot run up the bill.

## Evaluating a trained adapter

vLLM 0.32.0 silently ignores a LoRA adapter (the small trainable add-on weights training produces) on dense Qwen3.5 models (vLLM issue #49354, fixed after 0.32.1rc0): the answers would come from the untrained model under the trained one's name, with no error. So `--lora` never reaches vLLM. The container first merges the adapter into the base model with `train/merge.py`, which adds the adapter's update into a full copy of the base weights, then generates from that merged copy:

    python -m modal run infra/modal_app.py::zero_shot --model Qwen/Qwen3.5-2B --lora /outputs/train/smoke_2b_c1/final --thinking off --questions runs/dev20.jsonl --n 0

`--lora` takes a folder inside the container, normally a run's `final/` or a `checkpoint-N/` on the outputs volume. The merge writes to `/tmp/merged/<tag>` on the container's own disk, which is gone when the container stops; it takes about a minute for the 2B (an estimate). If it fails, no generation runs.

The merge refuses 3 kinds of silent failure: an adapter whose `adapter_config.json` names another base model; adapter weights that PEFT (Hugging Face's adapter library) cannot place in the model; and an adapter whose every `lora_B` matrix is still zero, which is how PEFT starts one, so it would merge to the base model unchanged. Qwen3.5 checkpoints are multimodal (text and vision), and a trainer can load the text-only half instead; `train/merge.py` reads which half the adapter was trained on and always saves the merged model in the base model's own multimodal layout, so vLLM loads it exactly as it loads the base. I checked both layouts on a tiny random Qwen3.5 on the laptop: only the 25 adapted matrices changed, and every weight name matched the base.

The output name gains a tag for the adapter, its folder's last 2 parts: `Qwen3.5-2B+smoke_2b_c1--final__dev20__think-off.jsonl`. Names without `--lora` do not change. The tag keeps a trained model's answers from overwriting the base model's on the same questions, which matters because step 7.4 compares exactly those 2 files. The run's `.meta.json` gains a `merged_adapter` record: the adapter path, the base model, and the merge's own `merge_info.json` with its library versions.

Step 7.4's check then runs on the laptop: on the same 20 dev questions, at least 20% of the merged model's answers must differ from the base model's.

    python -m train.merge --compare runs/zero_shot/Qwen3.5-2B__dev20__think-off.jsonl runs/zero_shot/Qwen3.5-2B+smoke_2b_c1--final__dev20__think-off.jsonl

The 20% floor exists because vLLM's greedy decoding is not bit-exact between runs: batching changes the order of floating-point sums, so 1 or 2 answers in 20 can differ between 2 runs of the same model. The floor is a starting value, not a measured one. The merge also runs anywhere with the train extra: `python -m train.merge --base Qwen/Qwen3.5-2B --adapter DIR --out DIR`.

## Training

One GRPO run (the reward-training method the plan uses) from one YAML config in `train/configs/`:

    python -m modal run infra/modal_app.py::train --config train/configs/smoke_2b_c1.yaml --gpu A100-80GB --max-steps 20 --timeout-minutes 45

It runs `python -m train.grpo_train --config <config> --output-dir /outputs/train/<run_name> --resume auto`, where `run_name` comes from the YAML. Options: `--gpu` is one of L4, L40S, A100-80GB (the default, because the plan's cost estimates assume an A100), or H100; `--timeout-minutes` caps the run (default 60); `--resume` is `auto` (the default), `none`, or a checkpoint folder such as `/outputs/train/smoke_2b_c1/checkpoint-25`; `--max-steps N` overrides the config's step count, and 0 keeps it.

`--config` must come right after `infra/modal_app.py::train`, as above. Modal builds the upload bundle when it imports the file, before it reads the entrypoint's options, so the file reads `--config` from the command line itself; the entrypoint refuses to start if the two disagree.

**The bundle carries database copies.** The reward judges each answer by running it on copies 1 to 5 of its database, so a training bundle adds those 5 `.sqlite` files and `copies.json` for every schema the config's questions use, and the config itself. For `split:train` that is 160 schemas, 960 files, about 44 MB; the whole bundle is about 59 MB in about 1,500 files, against 15 MB without them. Nothing else from `data/instances` goes up (copies 6 to 20 are for grading, which stays on the laptop), and `data/external` never does. A config whose `train_questions` names a `.jsonl` file sends that file too, and the launch fails before any GPU time if the file is missing; round 0's `data/rounds/round_0/train.jsonl` does not exist yet. The config's `data_root` must stay `data/instances`.

**Checkpoints stay on the volume.** The run writes to `/outputs/train/<run_name>/` on `abstain-sql-outputs`: `checkpoint-N/` every `save_steps` steps (the newest 4 kept), `final/` at the end. The container commits the volume every 5 minutes while training runs, so a run killed at its timeout keeps every checkpoint saved before the last commit. Back on the laptop, `runs/train/<run_name>/` receives only the small files: `metrics.jsonl`, `completions.jsonl` (every graded training answer, about 12 MB for 300 steps, for the step 6.2 audit), `run_config.json`, `ALARM.txt` if the collapse alarm fired, the newest checkpoint's `trainer_state.json`, and `final/adapter_model.safetensors` with `final/adapter_config.json` (a few tens of MB). The optimizer state stays on the volume.

**Resuming.** A second launch with the same config and `--resume auto` continues from the newest complete checkpoint, one with a `trainer_state.json`, which the trainer writes last. The resume test in plan step 4.5 is 2 launches:

    python -m modal run infra/modal_app.py::train --config train/configs/dryrun_0p8b.yaml --max-steps 1
    python -m modal run infra/modal_app.py::train --config train/configs/dryrun_0p8b.yaml --resume auto

`--resume none` starts fresh in the same folder; the trainer then drops the old `metrics.jsonl`, but old `checkpoint-N/` folders stay until newer ones push them out. 2 launches of the same `run_name` at once would write into one folder; I never do that.

**Environment.** Training runs in the same image and function as generation, so it gets the same settings: the Hugging Face cache on its volume, `VLLM_USE_FLASHINFER_SAMPLER=0`, and `PYTHONIOENCODING=utf-8`, which keeps logs and JSON in UTF-8. The training command also gets `RANK=0`, `LOCAL_RANK=0`, `WORLD_SIZE=1`, `MASTER_ADDR` and `MASTER_PORT`: TRL's colocate mode runs vLLM inside the training process through torch.distributed (PyTorch's multi-process layer), which needs them even for 1 GPU when the script starts with plain `python`. I have not tested whether the run needs them: the 2026-12-14 dry run ran with them set, and they are harmless for 1 process.

**The dry run (2026-12-14).** Both launches above ran on an L4 (`--gpu L4`): Qwen3.5-0.8B, 2 questions x 4 answers a step, about 8 GB of GPU memory, about 8 seconds a step after about 4 minutes of model loading and compiling, about $0.09 and $0.06. The second launch resumed from `checkpoint-1` and ran step 2.

**Git Bash rewrites container paths.** On Windows, Git Bash turns an argument such as `/outputs/train/x/final` into `C:/Program Files/Git/outputs/train/x/final` before Modal sees it; the first merge check failed this way. `container_path()` now undoes it for `--lora` and `--resume`, and `MSYS_NO_PATHCONV=1` before the command turns the rewriting off altogether.

The script prints the cost estimate at the end, as for generation. If the call ends without a result, a timeout for example, it prints the wall-clock estimate and the resume command instead.

## Tests

The tests cover the pure helpers only and need no Modal account:

    uv run python -m pytest tests/test_infra.py tests/test_merge.py

## GPU and measured cost

The default GPU is the L4, which has 24 GB of memory. Qwen3.5-2B in bf16 (16-bit numbers, the format the model ships in) needs about 5 GB for its weights, so 24 GB leaves plenty for the KV cache, the memory vLLM keeps for tokens already generated. The L4 is the cheapest 24 GB card Modal lists that supports bf16. The T4 is cheaper but has 16 GB and no bf16 support. The 0.8B, 2B, and 4B all ran on the L4.

The 9B needs `--gpu L40S`. Its weights alone take about 20 GB in bf16, which would leave a 24 GB L4 almost nothing for the KV cache. The L40S has 48 GB and costs about 2.7 times as much per hour.

Modal list prices, from https://modal.com/pricing, read 2026-12-11, per second and converted to per hour:

| GPU | Memory | Dollars per hour |
|---|---|---|
| T4 | 16 GB | $0.54 |
| L4 (default) | 24 GB | $0.74 |
| A10 (`--gpu A10G`) | 24 GB | $0.99 |
| L40S (for the 9B) | 48 GB | $1.99 |
| A100 80 GB | 80 GB | $2.69 |

Modal also bills the CPU and memory a container reserves: $0.0000131 per core-second and $0.00000222 per GiB-second. The function reserves 2 cores and 16 GiB, which adds about $0.22 per hour, so the L4 costs about $0.96 per hour in all.

What the step 3.2 runs cost on 2026-12-12, at list price. Each run produced 100 answers: 50 questions with thinking on and 50 with it off, capped at 1,024 tokens (the word pieces a model writes). Each figure is an upper bound, taken from the wall clock of the whole call, which also counts container start:

| Model | GPU | Cost of 100 answers |
|---|---|---|
| Qwen3.5-0.8B | L4 | about $0.10 |
| Qwen3.5-2B | L4 | about $0.15 |
| Qwen3.5-4B | L4 | about $0.16 |
| Qwen3.5-9B | L40S | about $0.32 |

That is about $0.72 for the 4 runs. The 2B's rerun with thinking on at 4,096 tokens added about $0.08 for 50 answers, and the failed and stopped runs of 2026-12-11 about $0.25. All of it came out of Modal's monthly credit: about $1.05 so far, $0 in cash. Most of each run's time is starting the container and loading the model; generating the answers themselves took 12 seconds for the 9B with thinking off and about 2 minutes for the 2B's 4,096-token rerun.

The script prints 2 estimates at the end: one from the time measured inside the container, and one from the wall clock of the whole call, which is an upper bound. Neither replaces the dashboard figure that goes in the spend log.

## What the first runs confirmed, and what is still open

The 2026-12-12 runs settled 3 things I could not check before:

- The Modal calls in `modal_app.py` work as written: `Image.add_local_file(copy=True)`, `Image.add_local_dir`, `Function.with_options(gpu=..., timeout=...)`, `modal.is_local()`, and `Volume.commit()`.
- The torch 2.13.0 build in `uv.lock`, which uses CUDA 13 libraries, runs on Modal's L4 and L40S drivers.
- Installing the lock into the image's system Python with `--inexact` leaves Modal's own client working.

Still open:

- Whether Modal's `gpu` argument still takes `"A10G"`, or now takes `"A10"` as the pricing page names it. No run has used an A10. UNVERIFIED.
- Whether building the image is billed. UNVERIFIED.
- The `train` entrypoint and the merge step before `--lora` evaluation have run only in tests and, for the merge, on a tiny random model on the laptop; no cloud run has used them yet. The dry run in plan step 4.7 and the smoke test in Phase 5 are their first real runs.
- Whether TRL's colocate mode needs the `RANK` and `WORLD_SIZE` settings above when started with plain `python`. UNVERIFIED; setting them for 1 process is harmless either way.

## Rented GPU machines over SSH (`ssh_runner.py`)

Modal charges about $2.91 an hour for an A100 80 GB; Thunder Compute rents the same card for $1.09 and a verified Vast.ai host for about $0.87 (`results/compute_options.md`). Training is about 55 A100-hours in all, so the difference is about $160 against about $50–60. I wrote `ssh_runner.py` to run the same jobs on any Linux GPU machine I can reach with SSH, the standard remote-login tool. It imports `modal_app.py`'s bundle builder and job planners, so the commands, the paths inside a job (`/outputs`, `/cache`, `/tmp/merged`), and the files that come back to `runs/` are the same as on Modal.

3 files do the work. `ssh_runner.py` runs on the laptop: it packs the bundle as one tar.gz, sends it, starts the jobs, waits, and streams the results back as one tar archive. `remote_setup.sh` runs on the machine after every upload: it checks for an NVIDIA GPU, creates `/outputs` and `/cache`, installs gcc, uv 0.12.23 and Python 3.12, and installs exactly the packages in `uv.lock` into `~/abstain-sql/.venv` (about 10 GB the first time, a no-op after). `remote_jobs.py` runs the jobs on the machine, detached from the SSH session, so a dropped connection or a closed laptop does not stop a run; it writes `result.json` and then `DONE` into `~/jobs/<job id>/`, and stops the whole process group, vLLM's workers included, if a run passes `--timeout-minutes`.

### Starting on Thunder Compute

Thunder's documentation (read 2026-12-14) says each machine has its own address and SSH port, logs in as `ubuntu`, includes 100 GB of disk, and bills by the minute while it exists. It has no stop button: to pause without paying for the GPU, take a snapshot ($0.05 per GB per month) and delete the machine, then create a new one from the snapshot. Its docs do not say whether vLLM, Triton or CUDA graphs work on its GPUs, which is why `gpu-check` comes first.

1. Make an account at thundercompute.com, add credit, and save an SSH public key in the console (`ssh-keygen -t ed25519 -f ~/.ssh/thunder` makes one; paste `~/.ssh/thunder.pub`).
2. Create one A100 80 GB machine from the base template, in the console or with the `tnr` CLI. Note its address and SSH port.
3. Check the machine before any training, about 15 minutes and $0.30:

       python -m infra.ssh_runner gpu-check --host ubuntu@<address> --port <port> --identity ~/.ssh/thunder

   It installs the environment and starts vLLM on the 0.8B once. If it fails, delete the machine and try a verified Vast.ai host instead; the same commands work there.
4. Time 5 steps of the 2B and compare with Modal's 25 seconds a step (`results/smoke_test.md`):

       python -m infra.ssh_runner train --host ubuntu@<address> --port <port> --identity ~/.ssh/thunder --config train/configs/smoke_2b_c1.yaml --max-steps 5 --resume none

5. When the work is done, snapshot and delete the machine.

`train` and `zero-shot` take the same options as on Modal, plus `--usd-per-hour` for the cost line (default 1.09) and `--detach`, which starts a run and returns; `attach --job <job id>` waits for it later and brings its files back. Checkpoints stay on the machine's disk under `/outputs/train/<run_name>/`, so `--resume auto` continues a run on the same machine, or on one created from its snapshot. Paths such as `--lora /outputs/train/x/final` go through the same Git Bash fix as on Modal.

Every machine session needs a go-ahead and a spend-log line, as on Modal. The cost line counts only the time the jobs ran; the provider bills for every minute the machine exists, setup and idle time included.
