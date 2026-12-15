# Cheaper compute and API options, 2026-12-14

The full plan priced at about $188–243 on Modal (`results/cost_breakdown.md`), against $30 a month of Modal credit. I sent 3 research agents out in parallel: one on model routers (one API key for many models), one on GPU rental prices, one on free credits for a student researcher. Their findings change the total more than any cut to the plan would. Prices were read from official pages on 2026-12-14 unless marked otherwise; anything marked unverified came from third-party trackers or search snippets.

## The answer: about $65–85 for the full plan

| Piece | Before | After | What changed |
|---|---|---|---|
| Training, 22 runs (about 55 GPU-hours) | about $161 on Modal | about $48–60 | Rent an A100 from Thunder Compute or Vast.ai instead of Modal |
| Scoring the models | about $5–15 | about $5 | Stays on Modal's free credit; passes cost cents |
| Frontier comparison, 3 models | about $27–72 | about $9–21 | The real batch prices are lower than my estimate |
| **Total** | **about $188–243** | **about $65–85** | |

The lean plan in `results/cost_breakdown.md` on the same prices comes to about $48: about 32 GPU-hours at $1.09, plus about $14 for scoring and the frontier models.

## GPU rental for training

The 22 runs need about 55 hours of an A100 80 GB: 14 runs of the 2B at about 2.2 hours, 4 of the 0.8B at about 1.8, and 4 of the 4B at about 4.1.

| Provider | A100 80 GB per hour | 55 hours | Notes |
|---|---|---|---|
| Vast.ai, verified host | about $0.87 (unverified) | about $48 | A marketplace of individual hosts; reliability varies, so filter for verified ones |
| Thunder Compute | $1.09 | about $60 | Billed by the minute, never stops a run early; has attached GPUs over the network before, which can break vLLM, so test first |
| Jarvislabs | $1.49 | about $82 | Its A100 40 GB at $0.89 (about $49) should fit the 25–36 GB peak, tightly |
| RunPod | $2.09 | about $115 | Up from the $1.79 my plan assumed |
| Modal | $2.91 with CPU and memory | about $160 | Paid by the $30 monthly credit |

An H100 is faster but does not pay off at these prices: at 1.5 to 2 times an A100's speed, RunPod's $2.89 H100 costs about $3.60–4.80 a run, against about $2.70 for Thunder's A100 (estimate). Kaggle's free GPUs (2 T4 cards of 16 GB, about 30 hours a week) are too small for the 2B and 4B runs.

Moving off Modal costs engineering time. `infra/modal_app.py` builds Modal's image and volumes; a rented machine needs the same environment from `uv.lock`, the 44 MB of database copies uploaded, and the model weights kept on a persistent disk (about $1 a month) so each run skips the 10 GB download. Before committing, one short training run on the chosen provider should confirm that vLLM works there and that seconds per step match the A100's 25.

## Frontier models

Going direct to each company's batch API (requests queued and returned within 24 hours at half price) is cheapest. No router sells Claude, GPT or Gemini below list price: OpenRouter adds a 5.5% card fee, about $9.63 instead of $9.13 for the job, and routers make it harder to prove which model version answered.

One test-split pass is about 1.25 million input tokens and 0.34 million output tokens per model.

| Set | Models | Batch cost for 2,240 questions each |
|---|---|---|
| Mid-tier | Claude Sonnet 5.5, a mid-tier GPT-6 model, Gemini 3.1 Pro | about $9 |
| Top-tier | Claude Opus 5.5, the flagship GPT-6 model, Gemini 3.1 Pro | about $21, a floor (see below) |

My earlier estimate of $8–20 per model was about 3 times too high for the mid-tier set.

2 findings affect the method, not just the price, and need 5 test requests per model before any batch: Claude Opus 5.5 cannot turn thinking off, so its hidden reasoning bills as output and breaks the "reasoning off" rule in decision D11; and the current Claude API refuses a `temperature` setting, so the run must pin the model ID and record that temperature was not set. Both come from Anthropic's API reference as the agent read it; I have not checked them myself. Gemini 3.1 Pro has no free tier; only Flash models are free, and free-tier prompts are used to improve Google's products.

Avoid gray-market resellers selling Claude or GPT at 70–95% off: they run on stolen or farmed accounts and have been caught swapping in cheaper models, which would make the results worthless.

## Free credits

| Program | What it gives | Who can get it | Timing |
|---|---|---|---|
| OpenAI Researcher Access Program | Up to $1,000 of API credit for 12 months | Needs an academic or research affiliation; undergraduates not named | Reviewed quarterly; credits about 4–6 weeks after review |
| Anthropic External Researcher Access | $1,000 of API credit for safety and alignment work (unverified: only third-party pages) | Individuals can apply | Reviewed the first Monday of each month; next 4 January 2027 |
| Azure for Students | $100 of credit for 12 months | Students, no card | Instant; GPU machines may be restricted (unverified) |
| NSF ACCESS Explore | Enough GPU time for all of the training | Needs a faculty advisor as co-applicant | 1–2 business days |

An abstention project fits both API programs' focus on safer deployment. Either one would cover every frontier batch several times over. Modal Academics, Google Cloud research credits, and NVIDIA's academic grant exclude undergraduates or need faculty.

## Recommendation

1. Apply to Anthropic's and OpenAI's researcher programs now. They cost nothing and would cover the frontier comparison.
2. Run one short training test on Thunder Compute (about $0.50) to check vLLM and the step time. If it works, train there; if not, try a verified Vast.ai host.
3. Keep scoring on Modal's free credit.
4. If a professor will co-sign, ACCESS Explore would cover the training too.
