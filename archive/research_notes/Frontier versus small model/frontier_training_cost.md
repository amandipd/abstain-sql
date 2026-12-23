# Can I fine-tune or RL a frontier model for abstaining text-to-SQL on $50–300?

Checked 13 Dec 2026, in about 10 minutes. Anything I could not confirm on an official page is marked UNVERIFIED. Cost estimates are my own arithmetic; the assumptions sit right next to them.

## The short answer

Closed frontier RL is almost gone for an individual. OpenAI's self-serve fine-tuning API shuts on 15 Dec 2026, two days from now. Anthropic offers no fine-tuning on any current Claude model. The only closed model I can still train with my own SQL-executing grader is Google's Gemini 3.5 Flash (and the smaller Gemini 3.1 Flash-Lite), and that feature is a preview. A tuned Gemini 3.x model almost certainly returns no log-probabilities (the model's own probability for each word it wrote), so it cannot give me the confidence score my Learn-then-Test guarantee needs.

Large open-weight models are the better route. Tinker, a hosted service that runs LoRA training for me on big open models, can run GRPO on gpt-oss-120b or a Qwen 35B-A3B model for about $55–60 per pass over 4,000 questions. I keep the weights and the log-probabilities. Modal, which I already use, offers up to $10k of free compute to academics.

## Assumptions behind every cost estimate

- One training question is about 1,500 prompt tokens (schema plus question) and about 400 answer tokens (reasoning plus SQL). A token is roughly three-quarters of a word.
- GRPO (group relative policy optimization, the RL method I already use: the model answers each question several times and is pushed toward the answers that scored above the group average) uses 8 answers per question.
- One pass over 4,000 questions therefore produces about 12.8M answer tokens, and about 61M tokens go through the training step.
- Halve every number for 2,000 questions or for 4 answers per question.

## 1. Closed providers with RL as an API

| Provider | Models with RL | Own code as grader? | Training price | Status |
|---|---|---|---|---|
| Google (Vertex, now "Gemini Enterprise Agent Platform") | Gemini 3.5 Flash, Gemini 3.1 Flash-Lite | Yes: Python function in a managed sandbox, or my own Cloud Run web service | $10 per 1M training tokens (3.5 Flash); $3 per 1M (3.1 Flash-Lite) | Preview ("Pre-GA"), us-central1 and europe-west4 only |
| OpenAI (Reinforcement Fine-Tuning) | o4-mini only, and o4-mini itself shut down 23 Oct 2026 | Yes: Python grader | $100 per training hour (UNVERIFIED, third-party only) | Self-serve fine-tuning API shuts 15 Dec 2026; new organizations blocked since 7 May 2026 |
| Amazon Bedrock (RFT) | Amazon Nova 2 Lite, gpt-oss-20B, Qwen3 32B | Yes: AWS Lambda function; GRPO under the hood | About $80 per training hour for the open models (UNVERIFIED, third-party); Nova 2 Lite price not found | Generally available; none of these is frontier-class |
| Anthropic (Claude) | None | Not applicable | Not applicable | No fine-tuning on any current Claude model; the old Claude 3 Haiku route on Bedrock reached end of life 10 Sep 2026 (UNVERIFIED: reported from the AWS blog notice and a third-party article, not fetched) |

Gemini RL details that matter for my grader:

- Rewards are clipped to the range -1 to 1. Up to 16 reward functions can be combined with weights.
- A Cloud Run grader gets at most 300 seconds per scoring call. If more than 80% of grader calls fail, the job stops.
- The docs say training-phase tokens are billed. They do not say whether the sampled answers (rollouts) count. That is the big unknown.

Gemini 3.5 Flash RL cost for 4,000 questions, one pass:

- If only dataset tokens are billed (like supervised tuning): 4,000 × 1,900 tokens = 7.6M tokens, about $76.
- If every one of the 8 sampled answers is billed: about 61M tokens, about $610.
- The truth is one of these two, or in between (UNVERIFIED). Run a 100-question job first and read the bill.
- On Gemini 3.1 Flash-Lite, multiply by 0.3: about $23 to $180.
- Using the tuned model costs 1.5x the base price outside the "global" region. Base Gemini 3.5 Flash is $1.50 per 1M input tokens and $9.00 per 1M output tokens (third-party quote of the official page). Evaluating on 1,000 test questions is about $10.

## 2. Supervised fine-tuning (training on correct answers, no RL)

- Gemini: same per-token prices as RL. Gemini 3.5 Flash $10 per 1M training tokens; Gemini 3.5 Flash-Lite and 3.1 Flash-Lite $3 per 1M; Gemini 2.5 Pro $25 per 1M (third-party quote of the official page). Training tokens = dataset tokens × epochs (passes).
- Example: 4,000 questions × 1,000 tokens × 3 passes = 12M tokens: about $120 on 3.5 Flash, about $36 on Flash-Lite, about $300 on 2.5 Pro.
- OpenAI: gone after 15 Dec 2026.
- Anthropic: none.
- Bedrock: supervised tuning exists for Nova and some open models; not frontier.

## 3. Large open-weight models

### Option A: Tinker (hosted LoRA training, I write the training loop)

Official prices per 1M tokens, page dated 19 Oct 2026, 64K context tier:

| Model | Read the prompt (prefill) | Write answers (sample) | Train | One GRPO pass, 4,000 questions |
|---|---|---|---|---|
| Qwen4-35B-A3B | $0.12 | $0.96 | $0.65 | about $53 |
| GPT-OSS-120B (32K) | $0.33 | $0.84 | $0.737 | about $58 |
| Nemotron-3.5-Super-120B-A12B (50% off) | $0.57 | $1.44 | $1.276 | about $100 |
| Qwen3.8-27B (dense, so pricier) | $0.50 | $3.50 | $4.103 | about $300 |
| DeepSeek-V4.1-Flash (256K) | $0.60 | $3.60 | $4.98 | about $350 |
| Qwen3.5-397B-A17B | $1.65 | $7.50 | $6.60 | about $510 |

- The pass cost is my estimate: answer tokens × sample price, plus all 61M tokens × train price, plus prompts once per group × prefill price. Whether Tinker bills prompt tokens in the training step is UNVERIFIED; if it does not, the costs drop by about two-thirds.
- I can download the trained LoRA weights (the small add-on matrices that hold the fine-tuning) and merge them into a Hugging Face model (verified in Tinker docs).
- Several models retire 14 Dec 2026 (Qwen3-8B, GPT-OSS-20B, Qwen3.5-35B-A3B-Base). Pin to a model not marked retiring.
- No Qwen 122B on Tinker.
- A free tier exists for Inkling 2 Mini only. No research grant listed.

### Option B: my own GPUs on Modal

Modal prices (official, per second; hourly is my multiplication): B200 about $7.49/hour, H200 about $4.99, H100 about $4.29, A100 80GB about $2.69. Academics can apply for up to $10k free credit.

Memory needs, from Unsloth's docs (a library that cuts training memory):

- Qwen3-30B-A3B with 16-bit LoRA: 63GB, so one 80GB H100 fits it. GRPO adds room for generating answers, so an H200 (141GB) is safer.
- gpt-oss-120b with QLoRA (LoRA on a 4-bit compressed model): 65GB. With 16-bit LoRA: 210GB, so 2 B200s or 4 H100s.
- No GRPO-specific memory figures were published for these sizes.

Run cost, my estimate (UNVERIFIED, no published recipe found in the time box):

- 35B-A3B class (only 3B parameters active per token, so it generates fast): about 6–15 hours on one H100 or H200 for a 300-step run, about $25–75.
- 120B class: about 10–20 hours on 2 B200s, about $150–300.
- verl and OpenRLHF (other RL training frameworks) target multi-GPU clusters; at this budget, Unsloth or TRL on 1–2 GPUs is the realistic path.

## 4. Research constraints

Log-probabilities (needed for my confidence score):

- Gemini 3.x and 4: Google staff said on the developer forum about 3 weeks ago that logprobs are not supported; the API docs mark `responseLogprobs` as deprecated for Gemini 3.x. A tuned Gemini 3.5 Flash will almost certainly not return them (UNVERIFIED for tuned endpoints specifically).
- Workaround that needs no logprobs: sample the model several times and use agreement between answers as the confidence score. This costs about 5–10x the inference.
- Open weights (Tinker or Modal): full logprobs, because I run the model.

Reproducibility:

- Closed: no seed control documented for Gemini RL. Tuned models disappear when the base model is retired (OpenAI's o4-mini tunes died 23 Oct 2026). Gemini RL is preview and may change.
- Open: I can pin weights, seeds and code. Tinker's hosted base models also retire, but I can download my adapter and the base weights from Hugging Face.

Releasing the model:

- Closed: no. Gemini and Bedrock-Nova tunes cannot be exported. Whether Bedrock lets me export a tuned gpt-oss-20B or Qwen3 32B is UNVERIFIED.
- Open: yes, subject to the base model's license (Apache 2.0 for gpt-oss and Qwen).

## Verdict

- Do not plan on a closed frontier RL run. OpenAI closes in 2 days; Anthropic offers nothing; Gemini 3.5 Flash is preview, has an unclear bill ($76 to $610 per pass), and gives no logprobs.
- If a "frontier" comparison is needed for the paper, use the closed models only for evaluation: find the hard questions they fail on, and score their abstention by sampling agreement.
- For training, scale my open-weight pipeline up: a 35B-A3B model or gpt-oss-120b on Tinker costs about $55–60 per pass, or about $25–75 per run on Modal for the 35B-A3B. Apply for Modal's academic credit first.

## Sources

- OpenAI deprecations (fine-tuning shutdown 15 Dec 2026; o4-mini shutdown 23 Oct 2026): https://developers.openai.com/api/docs/deprecations
- OpenAI RFT guide (grader types: string check, text similarity, Python, score model, multi): https://developers.openai.com/api/docs/guides/reinforcement-fine-tuning
- OpenAI RFT $100/hour (third-party, UNVERIFIED): https://www.nops.io/blog/openai-api-pricing/
- Gemini RL overview (models, Pre-GA, regions, billing note): https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/reinforcement-tuning
- Gemini RL reward functions (Python sandbox, Cloud Run, limits): https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/reinforcement-tuning/reinforcement-tuning-job/reward-functions
- Gemini tuning prices (official page; would not render for me, figures via search snippets of it): https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing and https://cloud.google.com/vertex-ai/generative-ai/pricing
- Gemini logprobs not supported on 3.x/4 (forum): https://discuss.ai.google.dev/t/logprobs-turned-off-without-notice-for-gemini-4-hydrogen-argon-carbon-and-neon/203009
- Gemini inference API (`responseLogprobs` deprecated for 3.x): https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/inference
- Bedrock RFT (models, Lambda grader, GRPO): https://docs.aws.amazon.com/bedrock/latest/userguide/reinforcement-fine-tuning.html
- Bedrock open-weight RFT launch: https://aws.amazon.com/about-aws/whats-new/2026/02/amazon-bedrock-reinforcement-fine-tuning-openai
- Claude 3 Haiku fine-tuning, end of life notice: https://aws.amazon.com/blogs/aws/fine-tuning-for-anthropics-claude-3-haiku-model-in-amazon-bedrock-is-now-generally-available/ and https://www.ertas.ai/blog/can-you-fine-tune-claude
- Tinker pricing: https://thinkingmachines.ai/tinker/pricing/
- Tinker weight export: https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/ and https://tinker-docs.thinkingmachines.ai/tutorials/deployment/export-hf/
- Modal pricing and academic credits: https://modal.com/pricing
- Unsloth memory figures: https://unsloth.ai/docs/basics/faster-moe and https://unsloth.ai/docs/models/gpt-oss-how-to-run-and-fine-tune
