# Open-weight frontier models: catalog as of 13 December 2026

I spent about 10 minutes on this sweep. Facts marked **verified** come from the model's own Hugging Face card, its license file, or the Artificial Analysis model page, all fetched on 13 Dec 2026. Anything marked **UNVERIFIED** comes only from secondary blogs or news write-ups.

## Terms used below

- **Open weights**: the trained model file can be downloaded and run on your own machines. It does not mean the training data or code is public.
- **Mixture-of-experts (MoE)**: a model split into many small sub-networks ("experts"); only a few run for each word. So a model can be huge in total but cheap per word.
- **Total parameters**: the size of the whole model. This decides how much GPU memory you need to load it.
- **Active parameters**: the slice that runs for each word (token). This decides how fast and cheap each answer is.
- **Artificial Analysis Intelligence Index (AA index)**: one score from 0 to 100 that averages about 10 hard tests (reasoning, coding, knowledge, agent tasks). Higher is smarter. The current version is v5.0.2. It was re-scaled this year, so old scores from v4 are not comparable.
- **"#N / 37"**: the model's rank among the 37 open-weight models in the comparison group AA shows on each model page.
- **LMArena (now called "Arena")**: a public site where people vote on which of two anonymous answers is better. The result is a rating (an Elo-style score, where a higher number means it wins more head-to-head votes).
- **vLLM**: open-source serving software for fast batched generation. It can also return log-probabilities, which means the model's own confidence in each token it writes. Every model below has `vllm serve` instructions on its card unless noted.
- **MaaS clause** ("model as a service"): a license rule that says companies selling API access to the model above some revenue need a separate deal. It does not limit research, fine-tuning, or internal use.

## Where the closed frontier sits (AA index, verified)

- Claude Fable 5.2 (Max): 65
- GPT-6.3 Astra (Max): 64
- Gemini 4 Neon (xhigh): 62
- Claude Opus 5.5 (Max): 59

The best open model, Kimi K3.1 Pro, scores 47. That is 18 points below the top closed model and 12 below Opus 5.5. AA's separate "Progress Index" puts the best open model about 93 days (about 3 months) behind the best closed one as of 3 Dec 2026 (UNVERIFIED: secondary summary of an AA chart).

## Ranked list by capability (AA index v5.0.2)

Size flag: **XL** = 1.5T total parameters or more; **L** = about 1T to 1.5T.

1. **Kimi K3.1 Pro** (Moonshot) — AA 47, #1/37. **XL**: 2.8T total / 104B active.
2. **Amazon Ergo** (Amazon) — AA 38, #2/37. **L**: 1.1T / 55B.
3. **Tencent Hy4** (Tencent) — AA 35, #3/37. 774B / 50B.
4. **Ling 3.2 Flash** (inclusionAI, Ant Group) — AA 33. 560B / 25B.
5. **DeepSeek V4.1 Flash 1017** (DeepSeek) — AA 32. 763B on the card (about 552B backbone plus about 196B of "Engram" lookup memory) / 16B active.
6. **GLM-5.3** (Z.ai) — AA 32, #6/37. 753B / 40B.
7. **Inkling 2 Small** (Thinking Machines) — AA 31. 594B / 17B.
8. **MiMo-V2.6-Pro** (Xiaomi) — AA 30, #9/37. **L**: 1.02T / 42B. Top open model on Arena.
9. **MiniMax-M3.1-Flash** (MiniMax) — AA 29, #11/37. 428B / 23B.
10. **Mistral Large 4** (Mistral) — AA 26. **L**: about 1T / 52B (49B without embeddings).
11. **Muse Spark Open** (Meta) — AA 25, #18/37. 816B / 42B.
12. **DeepSeek V4 Pro 0813** (DeepSeek) — AA 23, #22/37. **XL**: 1.6T / 49B.
13. **Beam 1.0** (Reflection AI) — AA 18. 501B / 23B.
14. **Kimi K3** (Moonshot) — AA 17 (only the low-effort setting is scored), #28/37. **XL**: 2.8T / 104B. Deprecated in favour of K3.1 Pro.
15. **Nemotron 3 Ultra** (NVIDIA) — AA 12, #32/37. 550B / 55B.

Unscored but important: **Qwen3.8-2.4T-A95B** (Alibaba), **XL**: 2.4T / 95B. AA lists it as open weights with no index score. The hosted Qwen3.8 Max (0902) scores 34, but AA marks that hosted model as proprietary, so do not assume the download matches it.

AA ranks #8 and #10 in the open group were not identified in this sweep.

## Announced as open, weights not out yet (checked by secondary sources up to 12 Dec 2026)

- **MiniMax M4**: 2.74T / 66B, announced 3 Dec 2026. AA scores it 47 (tied with Kimi K3.1 Pro) but lists it as proprietary. MiniMax says weights come after safety evaluations, "within the next few weeks". No license published. (UNVERIFIED status; weights could land any day.)
- **GLM-5.4** (Z.ai): AA 42. API since 2 Dec 2026. No `zai-org/GLM-5.4` repo as of 12 Dec 2026 (UNVERIFIED).

If either ships, it would rank #1 or #2 among open models.

## Per-model details

### 1. Kimi K3.1 Pro
- Id: `moonshotai/Kimi-K3.1-Pro` (verified). Released 23 Oct 2026 per AA; weights on Hugging Face by 6 Nov 2026 (UNVERIFIED).
- MoE, 896 experts, 16 picked per token plus 2 shared. 1M-token context. Text and image input. Ships in MXFP4 (a 4-bit number format) (verified).
- License: custom "Kimi K3.1 Pro License" (verified from the LICENSE file). MIT-style grant: commercial use, fine-tuning, and redistribution allowed. A MaaS business with more than $20M revenue in 12 months needs a separate deal. Products with more than 100M monthly users or $20M monthly revenue must show the model name. Internal use is exempt. Research use is fine.
- vLLM: yes, `vllm serve "moonshotai/Kimi-K3.1-Pro"`; SGLang also listed (verified).
- Self-reported: roughly level with Claude Opus 5.5 on agent and tool benchmarks; well behind closed models on the hardest reasoning test (HLE-Diamond 39.4 versus 60.9 for Opus 5.5).
- Sources: https://huggingface.co/moonshotai/Kimi-K3.1-Pro , https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE , https://artificialanalysis.ai/models/kimi-k3-1-pro

### 2. Amazon Ergo
- Id: `Amazon-FMR/Ergo` (MXFP4), plus `Amazon-FMR/Ergo-mxfp8` and `Amazon-FMR/Ergo-bf16` (verified). Released 1 Dec 2026 (verified).
- MoE, 256 experts, 8 active plus 1 shared. 1M context, 128K max output. Text only (verified).
- License: "Amazon Ergo Open-Weights License": free, allows running, fine-tuning, modifying, redistributing, and commercial products under an acceptable-use policy (verified from the card). A clause requiring hosting providers with more than $20M revenue to sign a separate deal is UNVERIFIED (secondary sources only).
- vLLM: day-one support, `vllm serve "Amazon-FMR/Ergo"` (verified). Use the BF16 repo for Transformers.
- The card says Ergo "trails the strongest closed models"; it compares only against open models.
- Sources: https://huggingface.co/Amazon-FMR/Ergo , https://artificialanalysis.ai/models/open-source

### 3. Tencent Hy4
- Id: `tencent/Hy4`, plus `tencent/Hy4-FP8` and `tencent/Hy4-base` (verified). AA gives 3 Nov 2026; weights on Hugging Face 20 Nov 2026 (UNVERIFIED).
- MoE: 770B language backbone (Hub shows 774B), 49B active (AA says 50.2B including vision). 256 experts, top 8 plus 1 shared. 1M context. Text, image, and video-frame input (verified).
- License: "Tencent Hy License", derived from Apache 2.0 but not Apache 2.0 (name verified; terms UNVERIFIED). Earlier Tencent Hunyuan licenses excluded the EU, UK, and South Korea (from memory, not re-checked); check whether this one does before use.
- vLLM: yes, image `vllm/vllm-openai:hy4`, recipe at recipes.vllm.ai/tencent/Hy4 (verified).
- The card concedes "a notable gap remains" versus top proprietary models.
- Sources: https://huggingface.co/tencent/Hy4 , https://artificialanalysis.ai/models/tencent-hy4

### 4. Ling 3.2 Flash
- Id: `inclusionAI/Ling-3.2-flash` (UNVERIFIED; from secondary sources and the org listing). Weights 7 Dec 2026 (UNVERIFIED).
- MoE, 560B / 25B (AA, verified). 1M context; text, image, video input (UNVERIFIED).
- License: MIT (UNVERIFIED).
- vLLM: day-0 support claimed (UNVERIFIED).
- Sources: https://artificialanalysis.ai/models/ling-3-2-flash , https://huggingface.co/inclusionAI

### 5. DeepSeek V4.1 Flash 1017
- Id: `deepseek-ai/DeepSeek-V4.1-Flash-1017` (verified). V4.1 Flash came out 10 Sep 2026; the 1017 revision on 17 Oct 2026 (UNVERIFIED).
- Card lists 763B total; AA lists 552B / 16B active. The gap is about 196B of "Engram" memory tables, a lookup store rather than ordinary layers (breakdown UNVERIFIED, from NVIDIA's quantized card). 1M context. Text and image input.
- License: MIT (verified). No limits on fine-tuning, redistribution, or commercial use.
- vLLM: instructions on the card (verified).
- No V4.1 Pro is on Hugging Face.
- Self-reported: beats GPT-5.6 Sol on most coding rows, trails Opus 5.
- Sources: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 , https://artificialanalysis.ai/models/open-source

### 6. GLM-5.3
- Id: `zai-org/GLM-5.3` (verified). Released 18 Aug 2026 per AA; weights 28 Aug 2026 after a 2-week safety hold (UNVERIFIED).
- MoE, 753B / 40B (AA, verified). Same base as GLM-5.2. Evaluated at up to 1M context.
- License: custom "GLM-5.3 License" (name verified). MIT-like, but companies with more than $10B annual revenue must pass a Z.ai security review before commercial MaaS use (UNVERIFIED). GLM-5.3-Flash (320B / 18B, AA 28) is plain MIT (UNVERIFIED).
- vLLM: yes, `vllm serve "zai-org/GLM-5.3"` (verified).
- AA marks it deprecated in favour of GLM-5.4, whose weights are not out.
- Sources: https://huggingface.co/zai-org/GLM-5.3 , https://artificialanalysis.ai/models/glm-5-3

### 7. Inkling 2 Small
- Id: `thinkingmachines/Inkling-2-Small` (verified). Weights 12 Nov 2026 (UNVERIFIED).
- MoE, 594B / 17B, 384 experts, 8 active. 1M context. Text and image (verified).
- License: Apache 2.0 per the card metadata (verified). One source says the repo has no LICENSE file (UNVERIFIED).
- vLLM: yes (verified).
- Self-reported AA v5.0 score of 30.6, close to Gemini 3.8 Flash and below Claude Haiku 5.5.
- Source: https://huggingface.co/thinkingmachines/Inkling-2-Small

### 8. MiMo-V2.6-Pro
- Id: `XiaomiMiMo/MiMo-V2.6-Pro-RL` (verified). Released 21 Sep 2026 per AA.
- MoE, 1.02T / 42B. 1M context (verified).
- License: MIT (verified). Xiaomi also released RL code and task environments (UNVERIFIED).
- vLLM: yes, image `vllm/vllm-openai:mimov25-cu129` (verified).
- Arena: the highest-rated open model on the text board, 1493, rank 11 of 302, snapshot of 22 Nov 2026 (UNVERIFIED: third-party tracker, not lmarena.ai). Gemini 4 Carbon leads overall at about 1527 to 1539 depending on the tracker.
- Sources: https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL , https://artificialanalysis.ai/models/mimo-v2-6-pro , https://noometry.com/benchmarks/arena-text

### 9. MiniMax-M3.1-Flash
- Id: `MiniMaxAI/MiniMax-M3.1-Flash` (UNVERIFIED). Released 19 Oct 2026 per AA; weights 23 Oct 2026 (UNVERIFIED).
- MoE, 428B / 23B (AA, verified). 1M context; text, image, video (UNVERIFIED).
- License: "MiniMax Community License" (name verified via AA; terms UNVERIFIED).
- vLLM: UNVERIFIED.
- Sources: https://artificialanalysis.ai/models/minimax-m3-1-flash

### 10. Mistral Large 4
- Id: `mistralai/Mistral-Large-4-1T-A52B` (verified). Weights 29 Oct 2026 (UNVERIFIED; Mistral post at https://mistral.ai/news/mistral-large-4-oss/ not fetched).
- MoE, about 1T / 52B (49B without embeddings), 128 experts, 4 active plus 1 shared. 1M context. Text and image (verified).
- License: "Mistral Ecosystem Open-Weight License", a modified MIT. Commercial and non-commercial use allowed; a MaaS business needs a separate license (verified). Not Apache 2.0, unlike Mistral Large 3.
- vLLM: recommended, image `vllm/vllm-openai:mistral-large-4` (verified).
- Highest-scoring Western open model on the AA index per Mistral's own card.
- Source: https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B

### 11. Muse Spark Open (Meta; replaces Llama as Meta's open flagship)
- Id: `meta-models/Muse-Spark-Open-816B-A42B`, gated (you accept the license to download) (UNVERIFIED). Released 15 Oct 2026 per AA.
- MoE, 816B / 42B (AA, verified). 1M context; text, image, audio, video input (UNVERIFIED).
- License: "Muse Model License" (name verified). Commercial use, fine-tuning, and redistribution allowed; must display "Built with Muse Spark Open"; MaaS above $20M revenue needs a deal; Meta acceptable-use policy applies (UNVERIFIED).
- vLLM: UNVERIFIED.
- No new Llama was found. Llama 4 Maverick (400B / 17B, April 2025) is the last Llama; Behemoth never shipped (UNVERIFIED).
- Sources: https://artificialanalysis.ai/models/muse-spark-open , https://pytorch.org/blog/muse-spark-open/

### 12. DeepSeek V4 Pro (0813)
- Ids: `deepseek-ai/DeepSeek-V4-Pro` (April 2026 preview, verified); `deepseek-ai/DeepSeek-V4-Pro-0813` (13 Aug 2026 release; id UNVERIFIED, date verified via AA).
- MoE, 1.6T / 49B. 1M context. FP4 experts, FP8 elsewhere (verified).
- License: MIT (verified).
- vLLM: yes (verified).
- Scores below the newer, smaller V4.1 Flash on the AA index.
- Sources: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro , https://artificialanalysis.ai/models/deepseek-v4-pro

### 13. Beam 1.0
- Id: `reflection/Beam-1.0-501B-A23B` (UNVERIFIED). Weights 16 Oct 2026 (UNVERIFIED).
- MoE, 501B / 23B (AA, verified). 1M context, text only (UNVERIFIED).
- License: Apache 2.0 (UNVERIFIED).
- vLLM: example with tensor parallel 16 on two 8-GPU nodes (UNVERIFIED).
- Tech report: arXiv 2611.26358 (not fetched).

### 14. Kimi K3
- Id: `moonshotai/Kimi-K3` (UNVERIFIED). Released 16 Jul 2026 per AA.
- 2.8T / 104B (AA, verified). "Kimi K3 License".
- Use K3.1 Pro instead; same size, far stronger.
- Source: https://artificialanalysis.ai/models/kimi-k3

### 15. Nemotron 3 Ultra
- Ids: `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` and `-NVFP4` (from search listing; not fetched). Released 4 Jun 2026 per AA.
- Hybrid Mamba-2 and Transformer MoE, 550B / 55B (AA, verified).
- License: OpenMDW (verified via AA). Royalty-free commercial use (UNVERIFIED). NVIDIA also released base checkpoint, recipes, and some training data (UNVERIFIED).
- vLLM: officially recommended, container v0.22.0 (UNVERIFIED).
- Built for throughput, not peak quality; AA 12.
- Source: https://artificialanalysis.ai/models/nvidia-nemotron-3-ultra-550b-a55b

### Unscored: Qwen3.8-2.4T-A95B
- Id: `Qwen/Qwen3.8-2.4T-A95B`, plus an FP8 variant (verified). Released 12 Aug 2026 per AA.
- MoE, 2.4T / 95B, 512 experts, 10 routed plus 1 shared. 262K context natively, extendable to about 1M. Text only. Thinking cannot be turned off (verified).
- License: custom "Qwen3.8-Max License" (verified from the LICENSE file). Commercial use, fine-tuning, and redistribution allowed. A MaaS or "AI work assistant" business with more than $50M revenue in 12 months needs a separate license. Products with more than 100M monthly users or $20M monthly revenue must show the model name. Internal use exempt.
- vLLM: yes, recipe at recipes.vllm.ai/Qwen/Qwen3.8-2.4T-A95B (verified).
- Card benchmarks are for the hosted Qwen3.8-Max, which "has more features" than the download.
- Sources: https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B , https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE , https://artificialanalysis.ai/models/qwen3-8-2-4t-a95b

## Families checked that have no frontier-size open model

- **Qwen 4**: the flagship Qwen4-Max (16 Nov 2026) is API-only. The only open Qwen4 is Qwen4-35B-A3B (4 Dec 2026, Apache 2.0, AA 25) (UNVERIFIED except the AA score). Qwen3.5-397B-A17B (Feb 2026) is the older large open Qwen.
- **Kimi K2.x**: all about 1T / 32B, modified MIT. K2.6 (Apr 2026) and K2.7 Code (Jun 2026) are open; K2.8 has no weights (UNVERIFIED). Superseded by K3.1 Pro.
- **gpt-oss**: no successor to gpt-oss-120b (Aug 2025, Apache 2.0) was found (UNVERIFIED as of Dec 2026; the newest clear source is June 2026).
- **Gemma 4**: the largest is `google/gemma-4-31B-it`, dense 30.7B, plus a 26B-total / 3.8B-active MoE. Small-model tier only.
- **MiniMax M3** (Jun 2026): 428B / 23B; superseded by M3.1-Flash.
- **Nemotron 3.5 Super VL**: 120B / 12B, AA 14.
- **K2 Horizon** (Institute of Foundation Models): 375B / 23B, AA 18.

## Very largest open-weight models (by total parameters)

1. Kimi K3.1 Pro and Kimi K3: 2.8T
2. Qwen3.8-2.4T-A95B: 2.4T
3. DeepSeek V4 Pro: 1.6T
4. Amazon Ergo: 1.1T
5. MiMo-V2.6-Pro: 1.02T
6. Mistral Large 4: about 1T

MiniMax M4 (2.74T) would join the top of this list once its weights ship.

## Practical notes for this project

- Every model above needs a multi-GPU server. The smallest of the top group still needs a full 8-GPU node. Kimi K3.1 Pro in 4-bit is over 1.4TB of weights by rough arithmetic (2.8T parameters at half a byte each), so plan for multiple nodes.
- For log-probabilities (the model's per-token confidence), vLLM returns them for any model it serves. Several of these models ship in FP4 or MXFP4 (4-bit) formats that may need recent NVIDIA Blackwell GPUs (B200 or B300) to run at full speed (UNVERIFIED per model; check each vLLM recipe).
- The cleanest licenses for a research paper: DeepSeek V4.1 Flash and V4 Pro (MIT), MiMo-V2.6-Pro (MIT), Inkling 2 Small (Apache 2.0). The custom licenses (Kimi, Qwen, Amazon, Meta, Mistral, Z.ai) all allow research and fine-tuning; their limits bite only on large commercial API businesses.
