# Is the hill-climbing direction still novel? (13 December 2026)

The direction being checked: reward-train small open models (Qwen3.5 0.8B, 2B, 4B) to answer text-to-SQL questions or decline, scored on reliability (+1 for a right answer or a right decline, a penalty c for a wrong answer, which is TrustSQL's reliability score RS(c)); climb in rounds by finding the question types the model still fails and generating harder template questions for them; compare each round against GPT and Claude; certify the error rate at the end with Learn-then-Test. 6 searches swept arXiv, GitHub, Hugging Face, OpenReview and the 2026 conference proceedings; their notes, with every link and UNVERIFIED flag, are in `research_notes/Hill climbing reliability novelty/`.

**The verdict: nobody has published or released this plan, and it is publishable as a combination with careful measurement; it is not a new method.** Every piece exists somewhere on its own, so the paper must claim the combination and the results, cite the pieces, and run the comparisons below.

## What is still open

| Claim | Status | Closest prior work |
|---|---|---|
| Reward training on RS(c), with a real penalty for wrong SQL | Open | BAR-SQL gives wrong SQL partial credit; ABSTRAIN-SQL (GitHub) scores it 0.3 |
| A penalty sweep across 0.8B, 2B and 4B | Open | Abstention as an Action sweeps penalties, but on trivia at 1.5B and 7B |
| Beating current GPT, Claude and Gemini on penalised reliability | Open | No published RS(c) numbers exist for any 2026 frontier model |
| Failure-targeted rounds of template questions aimed at decline types | Open as a combination | SwS (math) and COAL-SQL (SQL, no declining) run failure loops |
| Largest training set with decline labels | Open | Next largest has 5,199 rows on 1 hospital database |
| A Learn-then-Test certificate on a reward-trained SQL model | Open | 3 GitHub repos and 2611.31190 certify untrained models |

## What is taken

- **The failure-driven loop as a method.** SwS (2025, math) named "weakness-driven" problem generation; COAL-SQL (2026) runs GRPO on SQL with extra practice on failed questions but uses LLM-written questions and no decline option. A reviewer will likely call the plan "BAR-SQL's templates plus COAL-SQL's failure loop".
- **"A small model beats frontier models at declining SQL", in a narrow form.** BAR-SQL's 1.7B model scored 91.48% against 48.02% for Claude 4.5 Sonnet and 46.01% for GPT-5, but on its own benchmark, built by the same pipeline as its training data, with no penalty for wrong answers. In the 2024 EHRSQL shared task, a fine-tuned Flan-T5-base (about 250 million parameters) scored +70.94 at a penalty of 10 while GPT-4-Turbo scored −301.22.
- **Grading on hidden database copies inside the reward.** Rai et al. (2611.34363) and its GitHub repo already do this, without declining.
- **Program-built SQL templates for reward training.** RingSQL (2601.05451) has them, without unanswerable questions.
- **A public SQL model trained to decline.** A Qwen3-4B entry in the Halo competition (Hugging Face, 6 December 2026) learns to answer or decline on 1 hospital database, by copying labelled answers rather than by reward training.

## The 3 threats to watch

1. **The "Know When to Abstain" group.** Its certificate paper and FINCH 2.0, a 13,024-conversation benchmark of answer, clarify or refuse, are both ICLR 2027 submissions. Training a model is their natural next paper. An early arXiv preprint protects priority; the public GitHub repo already describes the full method.
2. **RLEC** (ICLR 2027 submission) argues a fixed wrong-answer penalty is the wrong knob and trains models to meet a confidence target given in the prompt instead. Reviewers may ask why I sweep c; the answer must be in the paper.
3. **"Failure Disclosure Is Unstable Under RL"** (ICLR 2027 submission) shows repeated reward-training runs can differ a lot in whether the model admits failure. Decline rates must be reported across several training seeds.

## What the paper must include to be publishable

1. **Beat 2 bars, not 1:** the frontier models and the "decline everything" baseline, at several penalties. At a penalty of 10, declining everything already beats almost every model in the 2024 TrustSQL and Sentinel tests, so beating GPT alone proves little.
2. **Test outside my own templates:** TrustSQL, EHRSQL and ABISS (8,901 test questions over 22 databases on Hugging Face). BAR-SQL's weakness is testing only on its own pipeline; mine must not share it.
3. **Several training seeds per setting,** with the spread reported.
4. **Ablations:** rounds against no rounds; template-built questions against LLM-written ones inside the same loop; the penalty sweep.
5. **Baselines:**
   - a confidence cutoff applied after accuracy-only training (TAPS, SQLConsensus);
   - the Halo 4B model on EHRSQL;
   - decline everything;
   - Claude Opus 5.5, a GPT-6 model, and Gemini 3.1 Pro, prompted both normally and told to check for flaws.
   Gemini 3.1 Pro and Claude Sonnet 4.6 are the strongest to beat: told to check, they catch flawed questions and still answer 90% or more of valid ones (PremiseSQL).
6. **2 risks to test early:**
   - The 0.8B almost never declines at the start, and reward training cannot teach a choice the model never makes (a 3D-model study, 2612.00442).
   - Plain right-or-wrong rewards give no learning signal on unanswerable questions (AWA-RL). My reward already gives a right decline its own +1, which is the fix that paper suggests.

## Citations the paper needs

- **Declining in SQL:** BAR-SQL, Know When to Abstain, FINCH 2.0, PremiseSQL, Sentinel, TrustSQL, the EHRSQL 2024 shared task, ABISS, SQLConsensus, the Halo competition entry.
- **Reward design:** Abstention as an Action, TruthRL, AWA-RL, Abstain-R1, RLEC, TAPS, Tail-CRC.
- **Curricula:** SwS, SEC, MagicBeanStalk, Frontier Learning, COAL-SQL, RingSQL, Reasoning Gym, DAPO.
- **Infrastructure:** Rai et al. 2611.34363, and Certified Against Which Oracle.
