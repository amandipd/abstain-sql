# Large Qwen3.5 sizes (and newer Qwen) as rungs above 9B

Checked 13 December 2026. The ladder today is Qwen3.5-0.8B, 2B, 4B, 9B. This note covers the four larger Qwen3.5 checkpoints and the newer open Qwen releases (3.6, 3.8, 4). "Verified" means I read it on the Hugging Face model card, the QwenLM GitHub README or the vLLM docs/issue itself. Anything only seen in a search snippet or a third-party blog is marked UNVERIFIED.

## Bottom line

- Qwen3.5 has 4 open checkpoints above 9B: 27B (dense, which means every weight runs on every token), 35B-A3B, 122B-A10B and 397B-A17B (all mixture-of-experts, or MoE: a router picks a few small "expert" blocks per token, so only the "A" number of parameters runs per token).
- All 8 Qwen3.5 sizes share the same building block: 3 Gated DeltaNet layers (a linear-attention layer, which keeps a fixed-size memory instead of attending to every past token) for every 1 Gated Attention layer (ordinary full attention with an output gate). They share the tokenizer (248,320-token vocabulary), the 262,144-token native context, the Apache-2.0 license and the same `enable_thinking` switch.
- Size is not the only variable. 4 things change along the ladder: dense turns into MoE above 27B, the thinking default flips between 2B and 4B/9B, base checkpoints exist only for some sizes, and the small models' training recipe is undisclosed. Details are in the ladder section below.
- The cleanest "size only" extension is the dense one: 0.8B, 2B, 4B, 9B, 27B. That is 5 rungs and a 34x span. The MoE sizes are a second axis: total versus active parameters.
- No official BIRD or Spider score exists for any large Qwen3.5 model. BIRD and Spider are the two standard text-to-SQL benchmarks.
- vLLM serves all four. LoRA (low-rank adapters, the small trainable add-on matrices used in cheap fine-tuning) on these models had a silent bug in vLLM until October 2026. Merge adapters before serving, or use a vLLM release built after v0.32.1rc0.

## The four large Qwen3.5 checkpoints

All verified on the Hugging Face model cards unless marked.

| Model (HF id) | Released | Size (total / runs per token) | Layers and block layout |
|---|---|---|---|
| `Qwen/Qwen3.5-27B` | 24 Feb 2026 | 27B / 27B (dense) | 64 layers = 16 x (3 DeltaNet + 1 attention), each followed by a normal feed-forward block (hidden 5120, FFN 17408) |
| `Qwen/Qwen3.5-35B-A3B` | 24 Feb 2026 | 35B / 3B | 40 layers = 10 x (3 DeltaNet + 1 attention), each followed by an MoE block: 256 experts, 8 routed + 1 shared per token |
| `Qwen/Qwen3.5-122B-A10B` | 24 Feb 2026 | 122B / 10B | 48 layers = 12 x (3 DeltaNet + 1 attention) with MoE: 256 experts, 8 routed + 1 shared |
| `Qwen/Qwen3.5-397B-A17B` | 16 Feb 2026 | 397B / 17B | 60 layers = 15 x (3 DeltaNet + 1 attention) with MoE: 512 experts, 10 routed + 1 shared; hidden 4096 |

For comparison, the small dense sizes I checked: 0.8B and 2B have 24 layers (6 x the same block) with tied embeddings, meaning the input and output word tables are one shared matrix; 9B has 32 layers (8 x the block).

Shared facts for all four (verified on each card):
- Context: 262,144 tokens natively, stretchable to 1,010,000 with YaRN (a rescaling of the position encoding that lets a model read past its training length).
- License: Apache-2.0.
- They are vision-language models: the HF class is `Qwen3_5ForConditionalGeneration` (dense) or `Qwen3_5MoeForConditionalGeneration` (MoE), with a vision encoder attached. vLLM's `--language-model-only` flag drops the vision part.
- Each has a multi-token-prediction (MTP) head, an extra head that guesses several next tokens at once and can be used for speculative decoding (a speed trick that drafts tokens and checks them).
- Official variants also exist as `-FP8` and `-GPTQ-Int4` (8-bit and 4-bit compressed weights) for all four.

Base checkpoints (the pretrained model before instruction tuning and RL), from the Qwen3.5 HF collection:
- Exist: `Qwen/Qwen3.5-0.8B-Base`, `-2B-Base`, `-4B-Base`, `-9B-Base`, `Qwen/Qwen3.5-35B-A3B-Base` (all posted 23 Apr 2026).
- Do not exist: no base for 27B, 122B-A10B or 397B-A17B.
- Consequence: a base-model ladder stops at 9B on the dense side, and has exactly one MoE rung.

Sources:
- https://huggingface.co/Qwen/Qwen3.5-27B
- https://huggingface.co/Qwen/Qwen3.5-35B-A3B
- https://huggingface.co/Qwen/Qwen3.5-122B-A10B
- https://huggingface.co/Qwen/Qwen3.5-397B-A17B
- https://huggingface.co/collections/Qwen/qwen35
- https://github.com/QwenLM/Qwen3.8 (news list with the release dates; this repo now hosts Qwen3.5, 3.6 and 3.8)

## Thinking on/off

- The switch is the same as the small models: pass `"chat_template_kwargs": {"enable_thinking": False}` in the request (vLLM, SGLang), or `--default-chat-template-kwargs '{"enable_thinking": false}'` at `vllm serve` time. Verified on all four large cards and the vLLM Qwen3.5 recipe.
- The Qwen3 soft switch does not work: the cards say Qwen3.5 "does not officially support" `/think` and `/nothink`.
- Defaults differ along the ladder. 27B, 35B-A3B, 122B-A10B, 397B-A17B and 9B think by default. 0.8B and 2B do not ("operates in non-thinking mode by default", verified on both cards). 4B: UNVERIFIED, I did not open its card.
- Consequence: an experiment that relies on the default would compare thinking and non-thinking models without noticing. Set `enable_thinking` explicitly on every request.

## vLLM support

- Qwen3.5 was not in vLLM v0.16.0; a maintainer said the release was cut before the model PR merged (issue #35391, 26 Feb 2026). Nightly builds after 0.16.0 worked. The first stable release with support is UNVERIFIED (probably 0.16.1 or 0.17.0).
- Qwen3.5 needs `transformers` v5 (Unsloth docs; also reported in the vLLM issue thread).
- The vLLM Qwen3.5 recipe verified 397B-A17B on 8x H200 and 8x MI300X/MI355X, and recommends the official FP8 checkpoint. The model cards show `--tensor-parallel-size 8` for all four sizes; that is the card default, not a minimum.
- Known serving issues in the recipe: prefix caching with the DeltaNet ("mamba") cache in "align" mode is experimental; a `causal_conv1d_update` assertion fires when the CUDA-graph capture size exceeds the DeltaNet cache size (fix: lower `--max-cudagraph-capture-size`).

LoRA in vLLM, the part that matters for fine-tuned rungs:
- Dense hybrid (27B, and 3.6-27B): issue #49354, opened 21 Jul 2026. With `--enable-lora`, vLLM output was identical to the base model while HF PEFT output changed. Cause: PEFT under transformers 5 saves keys as `model.layers.N.*`, vLLM expects `language_model.*`, so the adapter matched 0 of 19 modules and vLLM silently ran base weights. Fixed by PR #62224, merged 19 Oct 2026; per the thread it ships in the first release after v0.32.1rc0, and v0.32.x and earlier still have the bug. Workarounds: merge the adapter into the weights before serving, or rename the adapter keys to include `language_model.`. Verified on the issue page.
- MoE (35B-A3B, 122B, 397B), from search snippets, so UNVERIFIED in detail:
  - #35286: `--enable_lora` crashed at TP=2 (TP, tensor parallel: one model split across several GPUs).
  - #40005: expert-layer LoRA from megatron-swift failed to load; workaround was setting `is_3d_moe_weight` to False.
  - #60845: CUDA-graph deadlock with fully sharded fused-MoE LoRA across TP ranks on vLLM 0.28.0.
  - #42583: `--enable-lora` with TP=4 fails at startup.
  - The vLLM LoRA docs now cover MoE adapters, with a `--max-expert-lora-rank` flag.
- My read: for any LoRA-trained Qwen3.5 rung, merging the adapter and serving the dense checkpoint is the safe path. It removes the whole class of key-name and expert-layer bugs.

Sources:
- https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html
- https://github.com/vllm-project/vllm/issues/49354
- https://github.com/vllm-project/vllm/issues/35391
- https://github.com/vllm-project/vllm/issues/35286
- https://github.com/vllm-project/vllm/issues/40005
- https://github.com/vllm-project/vllm/issues/60845
- https://docs.vllm.ai/en/latest/features/lora/

## Fine-tuning and RL recipes, with GPU needs

Unsloth (verified on its Qwen3.5 fine-tune page):
- Supports 0.8B through 122B-A10B for SFT and RL.
- Memory for bf16 LoRA (16-bit weights plus adapters): 0.8B 3 GB, 2B 5 GB, 4B 10 GB, 9B 22 GB, 27B 56 GB, 35B-A3B 74 GB, 122B-A10B 256 GB. No figure for 397B.
- Says QLoRA (4-bit base weights with adapters) is "not recommended" for any Qwen3.5 model, dense or MoE.
- GRPO (Group Relative Policy Optimization, the RL method that scores several answers per prompt against each other) works only with `fast_inference=False`, which means Unsloth's own generation instead of vLLM. The page's statement that vLLM does not support Qwen3.5 looks stale; vLLM supports it now.
- Advises keeping at least 75% reasoning examples in SFT data to keep thinking ability.

NVIDIA NeMo-RL GRPO recipes (from search snippet; config names given, page not opened, UNVERIFIED):
- 35B-A3B: 2 nodes x 8 GPUs with Megatron (e.g. `grpo-qwen3.5-35ba3b-2n8g-megatron-ep16tp2cp2.yaml`).
- 397B-A17B: 32 nodes x 8 GPUs = 256 GPUs (`grpo-qwen3.5-397ba17b-32n8g-megatron.v2.yaml`).
- Megatron-Bridge also lists a 397B PEFT recipe on 32 H100s and an SFT recipe on 128 H100s.

verl (from search snippet, UNVERIFIED):
- PR #8382 adds a Qwen3.5 GRPO recipe defaulting to 35B-A3B, but on TPU v7x, not GPUs.
- I found no GPU verl recipe for the large sizes.

Rough implication for this project: 27B is the largest rung that LoRA-trains on a single 80 GB GPU (56 GB per Unsloth). 35B-A3B needs about 74 GB, which is tight on one 80 GB card. 122B needs a multi-GPU node. 397B RL is a 256-GPU job in NVIDIA's recipe, out of scope for a single-node budget.

Sources:
- https://unsloth.ai/docs/models/qwen3.5/fine-tune
- https://docs.nvidia.com/nemo/rl/latest/guides/models/qwen/qwen3-5.html
- https://docs.nvidia.com/nemo/megatron-bridge/latest/models/qwen/qwen35-vl.html
- https://github.com/verl-project/verl/pull/8382

## Text-to-SQL scores

- No official Qwen card or blog reports BIRD or Spider for any Qwen3.5 size (checked all four large cards plus 0.8B, 2B, 9B).
- Third-party numbers, all from search snippets, so UNVERIFIED:
  - AIMultiple: Qwen3.5-27B got 49.49% on its own 759-question set built from BIRD, where the model must also pick the database. Not comparable with BIRD dev EX (execution accuracy: the share of questions whose generated SQL returns the right rows).
  - Fine-tune cards by EuricoGVP report base-model BIRD dev EX of 51.11 for 9B and 46.22 for 4B (plain prompt).
  - BIRD leaderboard systems built on small Qwen3.5 generators: a 4B system at 71.41 dev / 75.68 test, and a 2B system at 67.49 dev / 73.73 test. These are full pipelines with repair and self-judging, not raw model scores.
- I found no 35B-A3B, 122B or 397B BIRD or Spider number. The ladder will need its own baseline run at every rung.

Sources:
- https://aimultiple.com/text-to-sql
- https://huggingface.co/EuricoGVP/Qwen3.5-9b_text2sql
- https://bird-bench.github.io/

## Newer open Qwen generations

Verified on the QwenLM GitHub READMEs and HF cards unless marked.

| Generation and HF id | Released | Size (total / per token) | What differs from Qwen3.5 |
|---|---|---|---|
| `Qwen/Qwen3.6-35B-A3B` | 16 Apr 2026 | 35B / 3B | Same architecture. Adds `preserve_thinking` (keeps earlier turns' reasoning; off by default). Card recommends vllm>=0.19.0. |
| `Qwen/Qwen3.6-27B` | 22 Apr 2026 | 27B dense | Same 64-layer 3:1 layout as 3.5-27B. Same `enable_thinking`, plus `preserve_thinking`. |
| `Qwen/Qwen3.8-27B` | 14 Aug 2026 | 27B dense | Same 64-layer layout. Thinking control becomes `reasoning_effort` (xhigh default, medium, low); `preserve_thinking` on by default. |
| `Qwen3.8-2.4T-A95B` | 12 Aug 2026 | 2.4T / 95B | Listed as open on Hugging Face in the README. Card not opened; HF id UNVERIFIED. Far beyond a single-node budget. |
| `Qwen/Qwen4-35B-A3B` | 4 Dec 2026 | 35B / 3B, plus 20B n-gram embedding and 2B MTP | New architecture: Qwen Sparse Attention replaces Gated Attention; n-gram embeddings; 1,048,576-token native context. `reasoning_effort` xhigh/high/low/off, default high; `enable_thinking=False` equals `off`. |

- None of these newer generations has open small sizes (0.8B to 9B) or base checkpoints; I found no `-Base` repos for 3.6. So no newer generation can host the whole ladder.
- Qwen4 changes the attention design, so mixing Qwen4 rungs into a Qwen3.5 ladder would add an architecture variable. The open Qwen4-27B was announced at Apsara on 22 Sep 2026 but is not released (UNVERIFIED, third-party trackers only).
- Qwen3.8-Flash-Next (26 Aug 2026; 125B main + 51B n-gram, 6B active) is described in the Qwen4 README as a preview architecture. I found no HF id; UNVERIFIED as open weights.

Sources:
- https://github.com/QwenLM/Qwen3.8
- https://github.com/QwenLM/Qwen4
- https://huggingface.co/Qwen/Qwen3.6-27B
- https://huggingface.co/collections/Qwen/qwen36
- https://huggingface.co/Qwen/Qwen3.8-27B
- https://huggingface.co/Qwen/Qwen4-35B-A3B

## Does a same-family, same-recipe ladder from 0.8B to 397B exist?

Partly. Qwen3.5 is the only open family with 8 sizes from 0.8B to 397B under one architecture, one tokenizer, one context length, one license and one thinking switch. That is better than any newer Qwen generation. But "same recipe" is not established, and 4 confounds remain:

1. Dense versus MoE. The dense rungs are 0.8B, 2B, 4B, 9B, 27B. Above that, every rung is MoE, and the per-token compute drops: 35B-A3B runs only 3B per token, fewer than the 9B dense model. Along the MoE rungs, "size" can mean total parameters (35B, 122B, 397B) or active ones (3B, 10B, 17B). Treat MoE as its own axis.
2. Thinking default. 0.8B and 2B default to non-thinking; 9B and up default to thinking. Fix this by setting `enable_thinking` on every request.
3. Base checkpoints. Base exists for 0.8B to 9B and 35B-A3B only. Any experiment that starts from base weights cannot use 27B, 122B or 397B.
4. Training recipe and release order. The flagship came out on 16 Feb 2026, the medium sizes on 24 Feb, the small sizes on 2 Mar. Qwen has not published a Qwen3.5 technical report that I could find, and no card mentions distillation. One Medium post says the small models were distilled from the larger ones with off-policy and on-policy distillation; another says the method is undisclosed. That claim is UNVERIFIED. It matches what the Qwen3 report did ("Strong-to-Weak Distillation" for its small models, arXiv 2505.09388), so a similar recipe is plausible but not confirmed. If true, the small rungs learned partly from the big rungs' outputs, and the gap between sizes understates what pretraining scale alone would produce.

Smaller structural differences: 0.8B and 2B tie the input and output embeddings, while the large cards list a separate output layer. Layer count and width grow together rather than one at a time.

Recommendation:
- Extend the dense ladder to 27B: 0.8B, 2B, 4B, 9B, 27B (5 rungs, a 34x span).
- Optionally add 35B-A3B and 122B-A10B as a labeled MoE arm, reported separately.
- Skip 397B for training; it is plausible only as an inference-only reference (8 GPUs with FP8).
- Set `enable_thinking` explicitly on every request.
- Merge LoRA adapters before serving in vLLM.
