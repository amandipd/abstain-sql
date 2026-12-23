# Can my existing stack RL-train the largest open-weight models on Modal?

Checked 13 December 2026. Stack: TRL 1.17.1 `GRPOTrainer`, vLLM 0.32.0 in colocate mode (vLLM runs inside the training process and shares its GPUs), PEFT 0.21.2 LoRA r=16 (small trainable add-on matrices; the base weights stay frozen), torch 2.13.0, on Modal. Settings: 8 prompts x 8 answers per step, answers about 150 to 300 tokens with thinking off, 300 steps.

Anything I could not confirm on an official page is marked **UNVERIFIED**. Every time and dollar figure in section 3 is my own estimate, not a measurement.

## Bottom line

- **35B-A3B MoE fits the stack today.** MoE (mixture of experts) means a router sends each token through a few small "expert" blocks, so only 3B of the 35B weights do work per token. A run costs about $15 to $35 on 1x B200 or 2x H200. This is the realistic ceiling for a $50 to $500 budget, with room for several runs and debugging.
- **The 120B class is possible but fragile.** It needs one 8x H200 node and a sharding path in TRL 1.17.1 that I could not confirm works. A run costs about $115 to $275, so one debugging cycle uses up most of a $500 budget.
- **397B needs 8x B300 at about $400 to $900 a run.** It also runs into two open Blackwell problems: Blackwell is NVIDIA's newest GPU generation (B200, B300), and on it the code that copies trained weights into vLLM has a known MoE bug, plus the B300 needs a newer CUDA. It is not realistic on this budget or this stack.
- **1T models do not fit TRL colocate at all.** Two full-precision copies need about 4 TB of GPU memory, and one 8x B300 node has 2.3 TB. They need a multi-node framework such as verl, slime or Megatron, or a hosted service. Tinker lists Kimi-K2.6 (1T) and Qwen3.5-397B, and a 300-step run with my settings comes to about $105 to $135 there.
- **Fix this even at 2B.** TRL 1.17.1 merges LoRA into the base weights and then un-merges it again ("in-place") at every weight copy. That round trip slowly shifts the frozen base weights (TRL #7423). TRL 1.19.0 fixed it by merging into a separate copy instead (PR #8269). I would upgrade to TRL 1.19.x and peft 0.22 before step 5.2 whatever the model size.

## 1. Modal GPUs and prices

Sources: https://modal.com/pricing and https://modal.com/docs/guide/gpu. Hourly figures are the listed per-second price x 3,600.

| GPU | Memory per GPU | Price per GPU-hour | Price for 8 GPUs per hour |
|---|---|---|---|
| L4 (current) | 24 GB | $0.74 | not needed |
| A100 80 GB | 80 GB | $2.69 | $21.51 |
| H100 | 80 GB | $4.29 | $34.33 |
| H200 | 141 GB | $4.99 | $39.92 |
| B200 | 180 GB | $7.49 | $59.93 |
| B300 | 288 GB | $8.99 | $71.91 |

- **Largest single container:** 8 GPUs of the same type, all attached to one physical machine (the "8x" sizes above). 8x B300 is the most memory: 2,304 GB. Modal's docs say asking for more than 2 GPUs "will usually result in larger wait times."
- **Hidden extras:** Modal bills CPU at $0.047 per physical core-hour and RAM at $0.008 per GiB-hour. A large-model container that reserves 32 to 64 cores and 512 to 1,024 GiB of RAM (needed to load the checkpoint) adds about $5 to $11 per hour.
- **Free upgrade:** `gpu="H100"` may be upgraded to an H200 at H100 price. `H100!` turns that off.
- **B300 catch:** Modal's docs say "B300 requires CUDA version 13.1+." Whether torch 2.13.0 and vLLM 0.32.0 have CUDA 13.1 builds that work together: **UNVERIFIED**. `gpu="B200+"` can land on a B300 and is billed as a B200, so it carries the same CUDA risk.
- **Multi-node:** Multi-node training is available. `@modal.clustered(size=N, rdma=True)` gang-schedules several 8-GPU containers that start together. They are linked by RDMA, fast direct GPU-to-GPU networking at 3,200 Gbps (6,400 Gbps on B300). The limit is 32 nodes and 256 GPUs, and each node must use all 8 GPUs. Docs: https://modal.com/docs/guide/multi-node-clusters, https://modal.com/docs/guide/multi-node-training, https://modal.com/docs/sdk/py/latest/clustered. The "generally available since 1 October 2026" date comes from a modal.com search snippet; I did not fetch that page.
- **Plan limits:** The Starter plan ($0 a month, $30 of free credit a month) allows 10 GPUs running at once. That covers one 8-GPU node but not a 16-GPU cluster. The Team plan ($250 a month, $100 of credit) allows 50.
- **Academic credits:** https://modal.com/academics says "up to $20k". The pricing page still says up to $10k, so the two pages disagree. It is open to graduate students, postdocs and professors working on submissions to "select conferences"; undergraduates are excluded. The amount depends on university affiliation, publication history and project quality. Credits last until the conference results are final. You apply through the "Apply for Credits" form on that page, and a payment method is required. Modal also runs a Builders program (https://modal.com/builders); a search snippet says most grants there are $1,000 to $5,000, which is **UNVERIFIED**.

## 2. What TRL 1.17.1 GRPO supports

| Feature | Status in my stack | Evidence |
|---|---|---|
| LoRA on MoE models | Works, with caveats (below) | TRL v1.17.0/v1.19.0 release notes; PEFT LoRA guide |
| vLLM colocate across several GPUs (tensor parallel) | Supported | `vllm_tensor_parallel_size`; the code checks it divides the GPU count |
| DeepSpeed ZeRO-3 with LoRA | Runs, but copies the whole model onto every GPU at each weight copy | v1.17.1 source, `vllm_generation.py` |
| FSDP2 with LoRA | In the code; never confirmed to fit large models | v1.17.1 source; PR #8269 |
| 4-bit QLoRA or FP8 base weights | 4-bit is broken for the vLLM copy in 1.17.1; FP8 does not work with GRPO + vLLM | PR #8269; issues #8877, #8929 |

The terms in that table:

- **Tensor parallel (TP):** one model's layers are split across several GPUs, each holding a slice.
- **ZeRO-3 and FSDP2:** two ways to split the trainer's copy of the weights across GPUs, so no GPU has to hold all of it.
- **QLoRA:** LoRA trained on top of base weights stored in 4 bits.
- **FP8:** 8-bit floating-point weights.

Details:

- **LoRA on MoE.** Transformers v5 stores each layer's experts as one fused 3-D tensor rather than as separate linear layers. PEFT can only reach that tensor through `target_parameters`. PEFT 0.19 and later converts ordinary `target_modules` into `target_parameters` automatically.
  - TRL v1.17.0 notes say that with peft 0.19 to 0.21.2 (my version), LoRA "warns when dense and shared expert layers are skipped." That conversion silently strips LoRA from shared-expert and dense layers that share names with the experts (PEFT #3711, TRL #7637). TRL v1.19.0 ties that warning to peft 0.22.0.
  - PEFT's guide warns that LoRA on expert tensors "can add a substantial runtime overhead," because it builds the LoRA term for every expert, even the unused ones (PEFT #4230).
  - TRL's own 1T example puts LoRA on "attention and the dense and shared-expert MLPs" only, not on the routed experts. I would copy that choice.
  - Sources: https://huggingface.co/docs/peft/en/developer_guides/lora, https://github.com/huggingface/trl/releases/tag/v1.17.0, https://github.com/huggingface/peft/issues/4230
- **Colocate with tensor parallel.** Set `vllm_tensor_parallel_size=N` and launch with torchrun. Every block of N training processes becomes one vLLM engine; the code's own example is "world_size=8 and tensor_parallel_size=2 → groups: [0,1], [2,3], [4,5], [6,7]". An old bug where colocate + PEFT + TP hung was closed (TRL #3671). Docs: https://huggingface.co/docs/trl/main/en/grpo_trainer, https://huggingface.co/docs/trl/main/en/vllm_integration
- **How LoRA weights reach vLLM in 1.17.1.** This is the main blocker for anything bigger than one GPU. The v1.17.1 source (`trl/generation/vllm_generation.py`) gathers all parameters at once before merging the adapter: `gather_params(list(model.parameters()))`. Its own comment reads "we must gather the full model at once before merging." Under ZeRO-3, that puts the whole model in 16-bit on every GPU at each weight copy. ZeRO-3 + LoRA therefore cannot train any model whose 16-bit weights exceed one GPU's memory.
  - Under FSDP2 the code calls `full_tensor()` one parameter at a time. Whether the outer gather does nothing under FSDP2, which would make that path memory-safe: **UNVERIFIED**.
  - PR #8269 (merged 24 November 2026, shipped in TRL 1.19.0) reports that the merged weights were correct under FSDP2. The same maintainer reports that colocate + FSDP1 "crashes at the first weight sync with or without PEFT."
  - Source: https://raw.githubusercontent.com/huggingface/trl/v1.17.1/trl/generation/vllm_generation.py, https://github.com/huggingface/trl/pull/8269
- **Sleep mode.** `vllm_enable_sleep_mode=True` drops vLLM's weights during the training step (sleep level 2) and copies them back in afterwards. It lowers peak memory during training, not during generation, when both copies of the weights are on the GPU. Generation sets the peak for every size below.
- **Quantized base weights.**
  - TRL's PEFT guide says checkpoints released already compressed (gpt-oss in MXFP4, a 4-bit format; others in FP8) "can't be trained in place." The trainer loads them decompressed to 16-bit, so gpt-oss-120b costs about 234 GB, not its 63 GB checkpoint size.
  - QLoRA with vLLM sent packed 4-bit storage to vLLM in 1.17.1 (TRL #4973). TRL 1.19.0 says "QLoRA in server mode now works"; whether it also works in colocate mode: **UNVERIFIED**.
  - Keeping FP8 weights in the trainer works for SFT: TRL's 1T SFT example does it. GRPO also has to push the merged 16-bit weights into vLLM, and TRL #8877 (opened 9 December 2026) shows that failing when vLLM holds compressed expert layers. TRL #8929 (11 December 2026) plans the fix for vLLM 0.36.
  - TRL v1.17.0 also measured that pairing an FP8 sampler with a bf16 trainer made the plain clipped objective collapse: reward 0.34 against 0.71 at step 300, until score centering was turned on. Score centering is a newer objective setting that TRL turned on by default for its async GRPO trainer.
- **Blackwell bug for MoE.** On B200 and B300, vLLM's default bf16 MoE kernel (FlashInfer TRT-LLM) reorders the expert weights after loading them. TRL's colocate weight copy skips that step and "may write checkpoint-layout tensors into packed buffers," which means scrambled expert weights. The fix (TRL PR #8473) is a draft and unconfirmed because the team "no longer" has B200 access.
  - My test for this: TRL logs `sampling/sampling_logp_difference/mean`, the gap between vLLM's and the trainer's log-probabilities for the same tokens. If it jumps after the first weight copy, the copy is broken.
  - Sources: https://github.com/huggingface/trl/pull/8473, https://github.com/huggingface/trl/issues/8929, https://github.com/huggingface/trl/issues/8877
- **Large-model guidance in the docs.** The GRPO docs' 70B example uses ZeRO-3 on full weights (no LoRA), plus a separate vLLM server node with TP=8 across 5 nodes. That is server mode, not colocate.

## 3. Memory and cost per size

### Assumptions (all mine)

- **Tokens per step:** 64 answers x (464 prompt tokens + 225 answer tokens) = about 44,100 tokens. 464 is the prompt length I measured on Qwen3.5-2B (plan.md 3.1); 225 is the midpoint of 150 to 300.
- **Memory per GPU in colocate mode:** trainer weights ÷ number of GPUs sharing them, plus vLLM weights ÷ TP size, plus about 20 to 25 GB for activations, logits and KV cache. Logits are the scores for every vocabulary word at every position; the KV cache is vLLM's memory of tokens already generated. Both weight copies are in 16-bit, 2 bytes per parameter, because the compressed-weight paths are broken (section 2). Plain multi-GPU training without sharding would put a full trainer copy on every GPU.
- **Generation:** decoding is limited by memory bandwidth (how fast the GPU reads its memory). Time per token step = weights read ÷ (GPUs x memory bandwidth x 50% efficiency), and the longest answer sets the count: 300 steps. Memory bandwidth per GPU: H100 3.35 TB/s, H200 4.8 TB/s, B200 and B300 8 TB/s. With 64 answers decoding at once, most experts get used on every step: 1 − (1 − 8/256)^64 = 87% for 35B and 122B, and 1 − (1 − 10/512)^64 = 72% for 397B. Expert counts are from qwen_large_sizes.md in this folder.
- **Training:** compute = 6 x active parameters x 44,100 tokens (forward pass, backward pass and checkpoint recompute). Effective speed: 100 TFLOP/s per H100/H200 and 200 per B200/B300, about 10% of peak, because Hugging Face MoE code with LoRA is slow. I then widen the result 1x to 3x.
- **Weight copy into vLLM:** merging LoRA and loading all 16-bit weights. My guesses are 3 to 10 s for 70 GB, 10 to 40 s for 244 GB and 30 to 90 s for 794 GB. **UNVERIFIED**: TRL's only published timing is 0.23 s, for a small model.
- **Startup:** downloading the weights, loading them and warming up vLLM. I add 0.3 to 1 hour per run, depending on size. Caching the weights on a Modal Volume cuts this on later runs.
- **Cost:** GPU price + CPU and RAM, times hours.

### 35B total / 3B active (Qwen3.5-35B-A3B, Qwen3.6-35B-A3B)

- **Memory:** 16-bit weights are 35B x 2 = 70 GB per copy; two copies plus overhead come to about 160 GB.
- **Option A, 1x B200 (180 GB), no sharding:** 70 + 70 + 20 = 160 GB, which fits. It avoids all of section 2's sharding problems but carries the Blackwell bug risk, so I would check the log-probability gap after the first step.
- **Option B, 2x H200 with FSDP2 and TP=2:** 35 + 35 + 20 = 90 GB of 141 per GPU. The FSDP2 path is UNVERIFIED in 1.17.1. ZeRO-3 would add the full 70 GB gather and run out of memory.
- **Time per step on 1x B200:**
  - Generation: 0.87 x 70 GB = 61 GB read per token step; ÷ (8 TB/s x 0.5) = 15 ms; x 300 = 4.6 s; plus about 2 s for prompts and overhead = about 7 s.
  - Training: 6 x 3e9 x 44,100 = 7.9e14 FLOP; ÷ 200e12 = 4 s, widened to 4 to 12 s.
  - Weight copy: 3 to 10 s.
  - **Total: about 15 to 30 s per step.**
- **Cost:** 300 steps = 1.25 to 2.5 hours, at $7.49 + about $2 for CPU and RAM = $9.50 an hour, which is $12 to $24. Startup adds $3 to $5. **About $15 to $30 a run.** 2x H200 lands at about $17 to $35.

### About 120B MoE (Qwen3.5-122B-A10B; gpt-oss-120b at 117B total / 5.1B active)

- **Memory:** 16-bit weights are about 244 GB (Qwen) or about 234 GB (gpt-oss, once decompressed). Two copies come to about 490 GB.
- **8x H200, FSDP2, TP=8:** 30.5 + 30.5 + 20 = 81 GB of 141 per GPU, which fits. This is the config I would pick.
- **8x H100:** the same 81 GB against 80 GB, so it does not fit.
- **4x B200:** 61 + 61 + 20 = 142 GB of 180, which fits but carries the Blackwell bug risk.
- **ZeRO-3 is ruled out.** It would gather 244 GB onto every GPU at each weight copy.
- **Time per step on 8x H200:**
  - Generation: 0.87 x 244 GB = 212 GB per token step; ÷ (8 x 4.8 TB/s x 0.5) = 11 ms. Splitting across 8 GPUs adds communication between them, so I use about 15 ms; x 300 = 4.5 s, about 7 s with overhead.
  - Training: 6 x 10e9 x 44,100 = 2.65e15 FLOP; ÷ (8 x 100e12) = 3.3 s. FSDP2 also gathers each GPU's missing share of the weights 3 times per step: 3 x 244 GB x 7/8 = 640 GB; ÷ about 300 GB/s = 2.1 s. That is about 5.4 s, widened to 5 to 16 s.
  - Weight copy: 10 to 40 s.
  - **Total: about 25 to 65 s per step.**
- **Cost:** 300 steps = 2.1 to 5.4 hours, at $39.92 + about $5.60 for CPU and RAM = $45.50 an hour, which is $95 to $246. Startup adds $18 to $27. **About $115 to $275 a run.**
- **gpt-oss-120b:** it needs about half the training compute (5.1B active), but vLLM must load a 16-bit copy rather than the official MXFP4 one. The #8877 failure (16-bit weights pushed into compressed expert layers) would otherwise hit it. I estimate about $100 to $250 a run once a 16-bit checkpoint exists.

### About 400B MoE (Qwen3.5-397B-A17B)

- **Memory:** 16-bit weights are 397B x 2 = 794 GB per copy; two copies are about 1.6 TB.
- **8x B300 (2,304 GB):** 99 + 99 + 25 = 223 GB of 288 per GPU, which fits. 8x B200 would need 223 of 180 GB, and 8x H200 223 of 141 GB, so neither fits.
- **Time per step on 8x B300:**
  - Generation: 0.72 x 794 GB = 572 GB per token step; ÷ (8 x 8 TB/s x 0.5) = 18 ms, so about 25 ms with communication overhead; x 300 = 7.5 s, about 10 s in total.
  - Training: 6 x 17e9 x 44,100 = 4.5e15 FLOP; ÷ (8 x 200e12) = 2.8 s. FSDP2 gathers 3 x 794 GB x 7/8 = 2.1 TB; ÷ about 600 GB/s = 3.5 s. That is about 6.3 s, widened to 6 to 19 s.
  - Weight copy: 30 to 90 s.
  - **Total: about 50 to 120 s per step.**
- **Cost:** 300 steps = 4.2 to 10 hours, at $71.91 + about $11 for CPU and RAM = $83 an hour, which is $350 to $830. Startup adds $60 to $85. **About $400 to $900 a run**, before the CUDA 13.1 and Blackwell risks.
- **Alternative, server mode on 2 nodes of 8x H200 through `@modal.clustered`.** Node 1 runs vLLM with TP=8 (794 GB of 1,128 GB). Node 2 runs the trainer with FSDP2, at 99 + 25 = 124 GB of 141 per GPU, which is tight. That is 16 GPUs at about $92 an hour, so about $450 to $1,100 a run. It also needs the Team plan, because Starter caps you at 10 GPUs running at once.

### About 1T MoE (Kimi-K2.6 at 1T total / 32B active; DeepSeek-V3-class at 671B total / 37B active)

- **Memory:** Kimi in 16-bit is about 2 TB per copy, so two copies come to about 4 TB. That is more than the largest Modal container (8x B300, 2.3 TB). The trainer copy alone would use 250 GB of 288 per B300, leaving no room for vLLM.
- **Compressed weights would shrink it but break the weight copy.** The only way to fit one node is to keep compressed weights (FP8, or Kimi's native INT4) in both the trainer and vLLM. GRPO + vLLM cannot push merged LoRA weights into compressed layers today (TRL #8877, #8929). TRL's 1T example (Mistral-Large-4-1T-A52B on 8x B300 at 142 GiB per GPU) is SFT, not GRPO.
- **Multi-node server mode:** about 3 nodes of 8x B300 (1 for vLLM, 2 for the trainer), at about $240 an hour. At 2 to 5 minutes per step, that is 10 to 25 hours, so **about $2,400 to $6,000 a run.** That is out of budget, and it is also beyond what TRL colocate was built for.

## 4. Verdict for $50 to $500

| Size | Fits my TRL + vLLM colocate stack? | Cost per 300-step run on Modal | What I would use |
|---|---|---|---|
| 35B-A3B | Yes, on one GPU node | about $15 to $35 | Modal, 1x B200 or 2x H200 |
| 120B MoE | Only if FSDP2 + LoRA weight copy works | about $115 to $275 | Modal 8x H200 after upgrading TRL, or Tinker |
| 397B MoE | Only on 8x B300, with open bugs | about $400 to $900 | Tinker, or verl or slime on a cluster |
| 1T MoE | No | about $2,400 to $6,000 | Tinker |

- **Largest realistic size on Modal: 35B-A3B.** At about $25 a run, $500 buys several seeds and settings plus debugging. A single 120B run fits in the budget, but a failed attempt or two would use most of it.
- **Upgrade before going bigger.** Before any multi-GPU run I would move to TRL 1.19.x and peft 0.22. That brings the separate-copy LoRA merge, working QLoRA in server mode and the corrected MoE LoRA targeting. TRL 1.18.0 also added copying only the LoRA adapter to vLLM ("adapter sync for LoRA"); whether that works in colocate mode is **UNVERIFIED**. If it does, the weight-copy cost above shrinks sharply. TRL main supports vLLM 0.23 to 0.35.x, so my vLLM 0.32.0 pin still works.
- **Different stacks for 400B and up.** verl, slime and Megatron spread the experts across GPUs and run generation on separate GPUs at multi-node scale. I did not check their docs in this pass (**UNVERIFIED**). Modal publishes one RL example on a related framework: Miles, a GRPO trainer using SGLang for generation and FSDP for training. It ran Qwen3-4B on 2 nodes of 8x H200 for 100 updates in 173 minutes (https://modal.com/docs/examples/miles_grpo). That shows the multi-node path works on Modal, not that it handles 400B.
- **Tinker** (Thinking Machines' hosted LoRA training service) prices per million tokens. These come from its official price file, https://tinker-docs.thinkingmachines.ai/tinker/models.json. Per run: train tokens 13.23M (300 x 44,100), sampled tokens 4.32M (300 x 64 x 225), prompt tokens 8.91M at most (300 x 64 x 464; cached prompt tokens get an 80% discount, which I did not apply). I assume Tinker bills training on every prompt and answer token: **UNVERIFIED**.
  - Qwen3.6-35B-A3B: 13.23 x $1.177 + 4.32 x $1.335 + 8.91 x $0.45 = **about $25**
  - gpt-oss-120b: 13.23 x $0.737 + 4.32 x $0.84 + 8.91 x $0.33 = **about $16**
  - Qwen3.5-397B-A17B: 13.23 x $6.60 + 4.32 x $7.50 + 8.91 x $1.65 = **about $134**
  - Kimi-K2.6 (1T): 13.23 x $4.84 + 4.32 x $5.49 + 8.91 x $2.205 = **about $107**
  - Qwen3.5-122B is not on Tinker's list. Qwen3.5-35B-A3B-Base retires 14 December 2026.
  - The catch: Tinker is its own API, not TRL. My reward function carries over, but the training loop has to be rewritten, and the run happens off Modal.

## Sources

- Modal pricing: https://modal.com/pricing
- Modal GPU guide: https://modal.com/docs/guide/gpu
- Modal multi-node: https://modal.com/docs/guide/multi-node-clusters, https://modal.com/docs/guide/multi-node-training, https://modal.com/docs/sdk/py/latest/clustered
- Modal academics: https://modal.com/academics
- Modal B200 memory (180 GB): https://modal.com/blog/introducing-b200-h200
- Modal Miles GRPO example: https://modal.com/docs/examples/miles_grpo
- TRL GRPO docs: https://huggingface.co/docs/trl/main/en/grpo_trainer
- TRL vLLM integration: https://huggingface.co/docs/trl/main/en/vllm_integration
- TRL PEFT integration: https://huggingface.co/docs/trl/main/en/peft_integration
- TRL distributed training: https://huggingface.co/docs/trl/main/en/distributing_training
- TRL v1.17.1 weight-copy code: https://raw.githubusercontent.com/huggingface/trl/v1.17.1/trl/generation/vllm_generation.py
- TRL releases: https://github.com/huggingface/trl/releases, https://github.com/huggingface/trl/releases/tag/v1.17.0
- TRL issues and PRs: https://github.com/huggingface/trl/pull/8269, https://github.com/huggingface/trl/pull/8473, https://github.com/huggingface/trl/issues/8877, https://github.com/huggingface/trl/issues/8929, https://github.com/huggingface/trl/issues/3671, https://github.com/huggingface/trl/issues/7765
- PEFT LoRA guide (MoE `target_parameters`): https://huggingface.co/docs/peft/en/developer_guides/lora
- PEFT expert-LoRA overhead: https://github.com/huggingface/peft/issues/4230
- Tinker prices: https://tinker-docs.thinkingmachines.ai/tinker/models.json
