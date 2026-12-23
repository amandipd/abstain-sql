# Routes to RL-train the largest open-weight models on a student budget

Checked 13 December 2026. Budget: about $50 to $500. Goal: GRPO (group relative policy optimization, a reinforcement-learning method that samples several answers per question and pushes the model toward the ones that score above the group average) with LoRA (low-rank adaptation, which trains a small add-on of a few million numbers instead of the whole model), using a reward that runs the generated SQL.

Anything I could not confirm on an official page is marked UNVERIFIED.

## The workload I priced

- 300 steps, 8 questions per step, 8 answers per question: 19,200 answers in total.
- Each answer is about 300 tokens (a token is roughly three-quarters of a word). That is 5.76M generated tokens.
- Each prompt is about 1,500 tokens (schema plus question), the figure from `research_notes/Frontier versus small model/frontier_training_cost.md`.
- The training pass reads prompt plus answer for all 64 answers per step: 34.56M tokens in total.
- Whether hosted services bill the prompt part of each training sequence is UNVERIFIED. If they bill only answer tokens, the hosted costs below drop by about two-thirds. I give both numbers where it matters.

## Summary table

"Log-probs" means the service or setup returns the probability the model gave each token. The abstention work needs these to score confidence.

| Size class | Cheapest route | $ per 300-step run (estimate) | Can download the trained weights? | Log-probs at inference? |
|---|---|---|---|---|
| About 30B (Qwen3.6-35B-A3B, 3B active) | Tinker per-token, or 1 rented H100 | Tinker about $50 (about $16 if prompts unbilled); DIY about $10 to $30 | Yes | Yes |
| About 120B (gpt-oss-120b, 5B active) | Tinker per-token | About $31 (about $10 if prompts unbilled) | Yes (Tinker checkpoint download) | Yes |
| About 400 to 600B (Qwen3.5-397B, DeepSeek-V4.1-Flash 552B, Inkling 2 Small 594B) | Fireworks serverless for Inkling 2 Small (training listed as free); otherwise Tinker | Inkling 2 Small on Fireworks about $7 to $10 if the free training holds (UNVERIFIED conditions); DeepSeek-V4.1-Flash on Tinker about $195; Qwen3.5-397B on Tinker about $277 | Yes (Fireworks needs a support email first; Tinker yes) | Yes on Tinker; Fireworks sampler UNVERIFIED |
| About 1T (Kimi-K2.6, 32B active) | Tinker per-token | About $207 (about $67 if prompts unbilled) | Yes, but serving a 1T model yourself needs a full 8-GPU node | Yes |
| Above 1T (Kimi-K3.1-Pro, 2.8T) | Tinker per-token | About $619 (about $187 if prompts unbilled) | Yes, same caveat | Yes |

The pattern: hosted per-token services price mixture-of-experts models by active parameters (the slice of the model that runs per token), not total size. Tinker's pricing page says this outright. So a 1T model with 32B active costs about the same per run as a 397B model with 17B active. Doing it yourself prices by total size, because every weight must sit in GPU memory. Above about 120B, hosted wins by a wide margin.

## 1. Hosted training services

### Tinker (Thinking Machines): best fit

- What it is: a Python API where my code runs the loop and Tinker runs the GPUs. I call `sample`, compute rewards locally (so the reward can execute SQL against SQLite on my laptop), then call `forward_backward` and `optim_step`. Custom Python rewards: yes, the official page says your code "evaluates the responses and computes rewards."
- Training method: LoRA only.
- Largest models listed (official page): Kimi-K3.1-Pro (2,800B total, 104B active), Kimi-K2.6 (1,000B, 32B active), Inkling (975B, retiring 14 Dec 2026), GLM-5.3 (753B, 40B active), Inkling 2 Small (594B, 17B active), DeepSeek-V4.1-Flash (552B, 16B active), Qwen3.5-397B-A17B, Nemotron-3-Super-120B, GPT-OSS-120B. No dense model above 27B (Qwen3.8-27B).
- Prices per 1M tokens, official pricing page, as of 19 Oct 2026, shown as prefill / sample / train:
  - Qwen3.6-35B-A3B (64K context): $0.45 / $1.335 / $1.177
  - GPT-OSS-120B (32K): $0.33 / $0.84 / $0.737
  - Nemotron-3-Super-120B (64K, 50% off already applied): $0.57 / $1.44 / $1.276
  - Qwen3.5-397B-A17B (64K): $1.65 / $7.50 / $6.60
  - DeepSeek-V4.1-Flash (256K only): $0.60 / $3.60 / $4.98
  - GLM-5.3 (256K): $3.78 / $12.15 / $11.30
  - Kimi-K2.6 (32K): $2.205 / $5.49 / $4.84
  - Kimi-K3.1-Pro (256K): $4.00 / $15.00 / $15.00
  - Checkpoint storage: $0.10 per GB per month.
  - Free tier: Inkling 2 Mini (26.4B, 5.4B active) at 64K context, rate-limited.
  - Inkling 2 Small training price on Tinker is not in what I fetched; a third-party review gives $0.30 / $1.00 / $1.50 (UNVERIFIED on the official page).
- Download weights: yes. The Tinker product page FAQ says there is "an API endpoint that lets you download any checkpoint you've saved." Caveat: a third-party Hugging Face model card for a Tinker-trained gpt-oss-120b LoRA warns that plain transformers + peft cannot load it, because gpt-oss stores experts as fused tensors (UNVERIFIED in official docs).
- Log-probs: yes. The official SDK cheatsheet documents `compute_logprobs` and prompt log-probs; the RL cookbook passes the sampler's per-token log-probs into the loss.
- Serving after training: Tinker Serving is beta and lists only the Inkling 2 models. For other models I sample from the checkpoint through the Tinker sampling client and pay the sample price.
- Grants: teaching grants of $250 per student and research grants from $5,000 (announced Oct 2025; current status UNVERIFIED). Safety research grants up to $50,000 in credits (Aug 2026). The safety grant terms reportedly give Thinking Machines a broad license to reuse the work (third-party report).
- URLs: https://thinkingmachines.ai/tinker/ , https://thinkingmachines.ai/tinker/pricing/ , https://tinker-docs.thinkingmachines.ai/tinker/sdk-cheatsheet/

### Fireworks Training API (serverless)

- Managed RFT (reinforcement fine-tuning, where Fireworks runs the loop) is reported paused in favour of the Training API (one third-party source; UNVERIFIED). The Training API works like Tinker: my Python loop, their GPUs. Custom rewards: yes, "you control the loss, rewards, rollouts and environments."
- Serverless models (official docs): Kimi K3, Kimi K3.1 Pro, GLM-5.3, GLM 5.3 Flash, DeepSeek V4.1 Flash 1017, Muse Spark Open, Inkling 2 Small, Nemotron 3.5 Super VL 120B, Qwen 3.6-35B-A3B, Qwen 3.8 27B, Muse Glimmer 30B.
- Prices per 1M tokens, sample / train (official docs): Inkling 2 Small $1.00 / $1.50; Qwen 3.6-35B-A3B $1.335 / $2.14; Nemotron 120B $1.44 / $2.32; DeepSeek V4.1 Flash $3.60 / $4.98; GLM 5.3 $12.15 / $14.58; Kimi K3.1 Pro $12.00 / $25.00; Kimi K3 $27.11 / $32.55.
- Free training: the docs say Inkling 2 Small and GLM 5.3 Flash "can train for free, one run per model at a time." Sampling is still billed. For Inkling 2 Small that makes my run about $6 of sampling plus about $1 of prefill. The exact conditions are UNVERIFIED; check before relying on it.
- Inkling 2 Small is truly open-weight: 594B total, 17B active, Apache 2.0 on Hugging Face since 12 Nov 2026 (the lab's own post on X).
- Download weights: yes, `firectl model download`, but only after emailing support@fireworks.ai to request access (official docs).
- Log-probs: not stated on the training pages (UNVERIFIED for the sampler).
- URLs: https://docs.fireworks.ai/fine-tuning/training-api/serverless , https://docs.fireworks.ai/fine-tuning/deploying-loras

### Together Post-Training

- Launched 19 Oct 2026. My code computes the reward; supports GRPO, custom losses, LoRA, and full-weight training for Qwen3.8-27B only.
- Models (official docs): Muse Spark Open 816B (42B active), Kimi K3, Kimi K3.1 Pro, GLM 5.3, GLM 5.3 Flash, DeepSeek V4.1 Flash, MiniMax M3.1 Flash, Nemotron 120B, Qwen3.6-35B, Qwen3.8-27B. No Qwen3.5-397B or gpt-oss-120b.
- Price: per B200 GPU-hour while the reserved resource is up, $11 list, $9 promo ending 14 Dec 2026 (third-party snapshots of the pricing page; UNVERIFIED on the live page). DeepSeek V4.1 Flash needs 12 to 20 B200s (official docs), so about $132 to $220 per hour. Wrong pricing shape for a short student run.
- Download weights: yes ("download the trained weights to your machine," official docs). Log-probs: available to custom losses; inference log-probs not documented.
- Research credits: invite-only, a few hundred dollars (third-party listings). https://www.together.ai/research-credits-program-request
- URLs: https://docs.together.ai/docs/post-training/overview , https://docs.together.ai/docs/post-training/supported-models

### W&B Training (OpenPipe ART serverless)

- ART is open source; serverless RL on W&B runs the loop for you. Training is free during public preview; you pay for inference and storage.
- Models: official ART docs list only OpenPipe Qwen3-14B-Instruct (a blog adds Qwen3-30B-A3B). Too small for this question.
- URL: https://wandb.ai/site/pricing/training/

### Amazon Bedrock reinforcement fine-tuning

- Custom reward: yes, as an AWS Lambda function that Bedrock calls.
- Open-weight models (official docs): only gpt-oss-20b and Qwen3 32B, us-west-2.
- Download weights: not documented; the model is served inside Bedrock. Price: a third-party source says $80 per training hour (UNVERIFIED).
- URL: https://docs.aws.amazon.com/bedrock/latest/userguide/fine-tuning-openai-apis.html

### Google Vertex AI (now Gemini Enterprise Agent Platform)

- Open models get supervised and distillation tuning only, up to Llama 3.3 70B. RL tuning is Gemini-only and in preview. No route here.
- URL: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/open-model-tuning

### Unsloth and Predibase

- Unsloth sells no hosted cloud; it is a free library I would run on rented GPUs (third-party reviews; the official pricing page shows contact-sales tiers only).
- Predibase (bought by Rubrik in 2025) no longer runs a self-serve site; predibase.com redirects to Rubrik (third-party reports). Not available.

## 2. Doing it myself on rented GPUs

### GPU prices (official pages, per GPU per hour)

- Modal: B200 about $7.49, H200 about $4.99, H100 about $4.29, A100 80GB about $2.69 (per-second rates times 3,600). https://modal.com/pricing
- RunPod: B200 $8.99 secure / $5.98 community; H200 $5.29 / $3.59; H100 SXM $4.39 / $2.69. https://www.runpod.io/pricing
- Lambda: B200 $7.69 (8x node) / $7.99 (1x); H100 SXM $4.59 (8x) / $4.89 (1x). https://lambda.com/pricing

### Memory and cost by size

These are my estimates, not measured. The rule: LoRA still needs the full base model in memory in BF16 (2 bytes per parameter) for the training pass, and vLLM (the fast generation engine) needs its own copy unless it shares the GPUs ("colocate" mode, which puts the generator to sleep during training). Add room for the KV cache (memory that holds each answer's context while it is being generated) and activations.

| Size class | Memory for weights in BF16 | Smallest sensible setup | Hours for 300 steps | $ per run |
|---|---|---|---|---|
| 30B MoE or dense | About 60 GB; about 17 GB in 4-bit | 1 H100 or H200 | About 2 to 4 | About $10 to $30 |
| 120B MoE (gpt-oss-120b) | About 234 GB | 4 B200 or 8 H100, colocated | About 3 to 6 | About $100 to $250 |
| 400B MoE (Qwen3.5-397B) | About 800 GB | 8 B200 (1,440 GB) in one node | About 5 to 10 incl. weight loading | About $350 to $700 |
| 1T MoE (Kimi-K2.6) | About 2,000 GB | 2 to 3 nodes of 8 B200 | About 6 to 12 | About $1,000 to $2,500 |

- Why compute barely matters: one step is 64 answers of 300 tokens. Even at 17B active, the training pass is a few seconds on 8 B200s. Time goes to generation latency, MoE kernel inefficiency, weight sync between trainer and generator, and loading hundreds of GB of weights.
- Dense models cost far more per step than MoE at the same total size, because every weight runs on every token. A dense 120B would land near the 400B MoE cost.
- gpt-oss caveat: vLLM converts gpt-oss's 4-bit MXFP4 weights back to BF16 when LoRA is on, which ran out of memory on H100s (vLLM issue #23610).
- A first DIY run on a big model rarely works first time. Budget at least 2x for debugging.

### Published recipes and the largest model each has shown

- verl (ByteDance): GRPO with LoRA; README claims scaling to 671B (DeepSeek) and Qwen3-235B with the Megatron backend. I found no published LoRA RL run at 671B. https://github.com/verl-project/verl , https://verl.readthedocs.io/en/latest/advance/ppo_lora.html
- slime (Tsinghua/Zhipu): the RL framework behind GLM-4.5 (355B) through GLM-5.3; supports DeepSeek V3 (671B). LoRA lives in the Miles fork, not core slime. https://github.com/THUDM/slime
- SkyRL (Berkeley NovaSky / Anyscale): runs Tinker-API scripts on my own GPUs unchanged; docs claim 0.5B to 200B+; DeepSeek V3 implementation added. https://docs.skyrl.ai/docs/tinker/overview
- OpenRLHF: 70B+ documented. https://arxiv.org/abs/2405.11143
- TRL (Hugging Face): GRPOTrainer with vLLM; a 2026 comparison puts its tested ceiling around 30B on FSDP. LoRA plus vLLM colocate has open questions (TRL issue #6688). https://huggingface.co/docs/trl/vllm_integration
- Unsloth: GRPO on one GPU; no published upper limit for RL. Good for the 30B class.

SkyRL matters most for me: if I write the loop against the Tinker API, I can move it to my own GPUs later without a rewrite.

## 3. Academic compute programs

- Modal academic credits: up to $10,000 for graduate students, labs and researchers (official pricing page). https://modal.com/academics . Plus $30 per month free on the Starter plan.
- Tinker grants: $250 per student teaching grants, research grants from $5,000, safety grants up to $50,000 (current intake UNVERIFIED).
- Google TPU Research Cloud: free TPU quota for a limited time after an expression of interest; requires publishing the work. TPUs do not fit a vLLM-plus-PyTorch GRPO stack without porting. https://sites.research.google/trc/about/
- NVIDIA Academic Grant Program: up to 30,000 H100 hours, but faculty only, and a third-party check in Aug 2026 found it closed to new applications (UNVERIFIED now).
- Together research credits: invite-only, a few hundred dollars (third-party).
- NAIRR Pilot: open, rolling; graduate students apply with a faculty advisor's support letter. Start-Up projects get up to 2,000 GPU-hours for 3 months on Bridges-2, Anvil AI, Expanse or Vista. https://nairrpilot.org/opportunities/startup-project

## What I would do

1. Write the GRPO loop against the Tinker API, with the SQL-executing reward running locally.
2. Debug on Qwen3.6-35B-A3B or the free Inkling 2 Mini, for under $50.
3. Run the big model on Tinker: gpt-oss-120b for about $31, Kimi-K2.6 (1T) for about $207. Or try Inkling 2 Small (594B, Apache 2.0) on Fireworks if the free training holds.
4. Apply for Modal academic credits and a Tinker research grant in parallel; either would cover several 1T runs.

The cheapest path to the largest model is per-token hosting, because it bills the 32B that runs rather than the 1T that sits in memory.
