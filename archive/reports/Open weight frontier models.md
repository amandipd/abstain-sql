# The largest open-weight models I can fine-tune (13 December 2026)

5 searches ran in parallel; their notes, with every source link and UNVERIFIED flag, are in `research_notes/Open weight frontier models/`. Dollar figures per run assume my settings (300 steps, 8 questions × 8 answers per step, about 1,500 prompt tokens and 300 answer tokens) and are estimates, not measurements.

**The short answer: the very largest open models (1 to 2.8 trillion parameters) can be fine-tuned only through a hosted service, at about $100 to $620 a run; on my own Modal setup the realistic ceiling is about 35 billion.** For the paper, the best move is to extend the Qwen3.5 ladder to the dense 27B, add the 35B mixture-of-experts model as a side arm, and use the untrained 397B as the big open comparison point.

## The open frontier

Open models trail the best closed ones by a wide margin on the Artificial Analysis Intelligence Index (one 0 to 100 score averaging about 10 hard tests): the best open model scores 47, against 65 for the best closed one.

| Model | Total size | Active per word | Score (0 to 100) | License |
|---|---:|---:|---:|---|
| Kimi K3.1 Pro | 2.8 trillion | 104 billion | 47 | Custom, MIT-based |
| Amazon Ergo | 1.1 trillion | 55 billion | 38 | Custom, free |
| Tencent Hy4 | 774 billion | 50 billion | 35 | Tencent's own |
| DeepSeek V4.1 Flash | 763 billion | 16 billion | 32 | MIT |
| GLM-5.3 | 753 billion | 40 billion | 32 | Custom |
| Inkling 2 Small | 594 billion | 17 billion | 31 | Apache 2.0 |
| MiMo-V2.6-Pro | 1.02 trillion | 42 billion | 30 | MIT |
| Mistral Large 4 | about 1 trillion | 52 billion | 26 | Modified MIT |
| DeepSeek V4 Pro | 1.6 trillion | 49 billion | 23 | MIT |
| Qwen3.8-2.4T | 2.4 trillion | 95 billion | not scored | Custom |

Total size sets how much GPU memory a model needs; "active" is the slice of a mixture-of-experts model (one where a router runs only a few expert blocks per word) that runs for each word, which sets speed and, on hosted services, price. Every model above needs at least one full 8-GPU server. All the licenses I checked allow research, fine-tuning, and release.

## Where each size can be trained

| Size class | Cheapest route | About $ per run | Download the result | Word-level confidence |
|---|---|---:|---|---|
| 27B dense, 35B mixture | My Modal setup, 1 to 2 GPUs | 10 to 35 | Yes | Yes |
| About 120B mixture | Tinker (gpt-oss-120b) | 31 | Yes | Yes |
| About 120B mixture | My Modal setup, 8 GPUs, fragile | 115 to 275 | Yes | Yes |
| About 400B mixture | Tinker (Qwen3.5-397B) | 134 to 277 | Yes | Yes |
| About 600B mixture | Fireworks (Inkling 2 Small), maybe free | 7 to 10 | By request | Unclear |
| 1 trillion | Tinker (Kimi K2.6) | 107 to 207 | Yes, but needs 8 GPUs to run | Yes |
| 2.8 trillion | Tinker (Kimi K3.1 Pro) | about 619 | Yes, but needs several servers | Yes |

**Tinker** (Thinking Machines) runs my own Python training loop, including the reward that executes SQL, on its GPUs, charges by tokens priced on active size, and lets me download the trained add-on. The catch: it has its own API, so the training loop needs rewriting. The Tinker ranges reflect an open question: whether it bills prompt tokens during training.

**My Modal setup** (TRL 1.17.1 with vLLM 0.32.0) tops out in practice at about 35 billion. Modal's biggest container is 8 GPUs; at 120B the run depends on an unconfirmed memory-splitting path; at 400B and up it needs a different training stack (verl, slime, Megatron) across several machines.

## How the big open models do on SQL and on declining

On BIRD (the main public text-to-SQL leaderboard), the best general open model, Qwen3-Coder-480B, gets 68.1% of hidden test questions right, against 72.6% for the best closed model; open models fine-tuned for SQL do better than both (SiriusAI-SQL-27B, 78.7%). On declining, the evidence points the other way from size: PremiseSQL (October 2026) tested 16 models on flawed SQL questions, every one answered them anyway by default, and Qwen3.5-397B was the worst of the 16 at declining; the 35B spotted flaws better than the 122B or 397B. That makes "a trained 2B declines better than an untrained 397B" a plausible headline.

## The Qwen3.5 family, top to bottom

The same architecture, tokenizer, license, and thinking switch run from 0.8B to 397B: 0.8B, 2B, 4B, 9B, 27B (dense), then 35B-A3B, 122B-A10B, 397B-A17B (mixture-of-experts, running 3, 10, and 17 billion per word). Size is not quite the only variable: everything above 27B is a mixture-of-experts model, the thinking default flips from off (0.8B, 2B) to on (9B and up), and base models are missing for 27B, 122B, and 397B. My code already sets the thinking switch on every request, so the default does not leak in.

## What I recommend

1. **Extend the ladder to the dense Qwen3.5-27B:** 0.8B, 2B, 4B, 9B, 27B, a 34x range in one family. It fits on 1 GPU and costs about $10 to $30 a run on my Modal setup.
2. **Add Qwen3.5-35B-A3B as a side arm.** It runs only 3 billion parameters per word yet holds 35 billion, so it tests whether declining tracks total or active size; about $15 to $35 a run.
3. **Use the untrained Qwen3.5-397B as the big open comparison point.** I can serve it myself on 8 GPUs and read its word-level confidence, so it gets certified the same way as my models; that is impossible with Claude or Gemini. It already has a published poor result on declining.
4. **Skip training the 1 to 2.8 trillion models for now.** They are possible on Tinker for about $100 to $620 a run, but each needs a rewritten training loop and several servers just to run the result. Revisit if a grant arrives.
5. **Fix 2 library bugs before any training, whatever the size:**
   - vLLM 0.32.0 silently ignores LoRA add-ons on dense Qwen3.5 models (issue #49354, fixed after 0.32.1rc0), so a trained model would answer exactly like the untrained one. Until I upgrade, merge the add-on into the model before evaluating.
   - TRL 1.17.1 slowly shifts the frozen weights each time it copies the model into vLLM (issue #7423, fixed in TRL 1.19.0). Upgrade to TRL 1.19.x and PEFT 0.22, checking that the vLLM pin still fits.
6. **Apply for compute.** Modal's academic program offers $10,000 to $20,000 (its 2 pages disagree), but only to graduate students, postdocs, and professors. Tinker offers $250 per student and $5,000 or more for research.
