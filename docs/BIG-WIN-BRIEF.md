# BIG WIN BRIEF — Algorithm Hunt: best score, or best score for hobby size?

**Date:** December 11, 2026
**Who this is for:** Outside AIs (and humans) whose opinion we want. Read this brief, look at the linked evidence, then answer the six questions at the end. Be specific, use numbers, and tell us where we're wrong.

**Review pack (full evidence):** README.md in this repo
**Champion code (Phase 4, cold arm):** champions/A_best.py in this repo

---

## The goal, in one paragraph

We want a **big win**: either (a) the **best score outright** on some problem — a result nobody has beaten — or (b) the **best score for hobby size/compute** — a result that is undeniably at or near the frontier given a single consumer-scale GPU and hours of wall-clock, with a clean methodology a non-expert can score herself. We do not care which problem, which model, or which technique gets us there. The only hard limit is **one A100 on Google Colab** (open weights, hours not days, ~440 Colab compute units currently available; A100 burns roughly 9.6–13.1 units/hour depending on variant, so think tens of GPU-hours total, not hundreds). Everything else is negotiable — including abandoning bin packing entirely.

## What we have so far

### The setup (Phases 2–4)

An EoH-style (Evolution of Heuristics) loop for **online bin packing**:

- Problem: items arrive one at a time, Weibull k=3, λ=45, clipped to [1, 100], bin capacity 100, n=250 items per instance. Score = excess bins over the L1 lower bound (lower is better), averaged over instances.
- Model: **Qwen2.5-Coder-32B** (Nov 2024, dense), bf16, served with vLLM on a Colab A100. Thought + code proposals, ~1,024 max tokens per candidate.
- Evolution: two zero-migration arms (islands), 30 generations × 20 candidates per arm = 600 candidates per arm. Two-stage evaluation (screen on 50 instances → top 8 get full 200-instance eval). Lexicographic fitness, no runtime term. Pre-registered discovery criteria.
- **Cold arm (A):** seeded only with best-fit, no hints. **Seeded arm (B):** seeded with known good heuristics.
- Throughput: roughly 4,000–8,900 candidates/hour with vLLM bf16 (vs 235/hour with HF 4-bit — the serving stack mattered more than anything else early on).

### Phase 4 result (sealed, Dec 10, 2026)

| Method | Sealed excess (n=250) |
|---|---|
| **Cold arm A champion** | **0.0492** |
| Seeded arm B champion | 0.0494 |
| Best-of-N control (200 samples, no evolution) | 0.0520 |
| Threshold-fit (tuned) | 0.0511 |
| Tabular baseline | 0.0516 |
| Best-fit | 0.0554 |

- Cold arm beat best-fit by +0.0062, 95% CI [+0.0051, +0.0073], W/T/L 116/71/13 across sealed instances. It beat best-fit already at generation 1; champion emerged at generation 28.
- Transfer to cap=120: both arms 0.0510.
- Champion code audited clean: no globals, no state leak, no future peeking. It is essentially log-fit + fill penalty + a duplicate-remaining-count proxy for "items per bin." Caveats: that proxy counts duplicate remaining *values*, not items; behavior is threshold/dead-zone shaped at 15% of capacity; infeasible bins can score highest (the harness masks them); O(bins²).
- Cold vs seeded (0.0492 vs 0.0494) is a **tie**, not a cold win. We initially overstated this and corrected it.

### Reviewer verdict (5 outside AIs, including one that ran the code)

Consensus: **solid hobby-scale replication, NOT yet a breakthrough.** Main holes:

1. **Best-of-N was unmatched** — 200 control samples vs 600 evolved. Evolution's added value is unproven; best-of-N alone captured ~55% of the gain zero-shot.
2. **N=1 run.** No replication across seeds.
3. **Contamination.** Qwen2.5-Coder trained after FunSearch (2023) and EoH (2024). The generation-1 jump is consistent with recalling published heuristics, not discovering.
4. **Scale mismatch.** n=250 vs literature n=5,000–100,000. At n=250, finite-horizon overhead dominates; our numbers are not directly comparable to FunSearch's 0.03% excess at Weibull 100k (best-fit 3.79%) or EoH's ~0.8% excess at training scale.
5. **Bugs found in review:** tabular baseline had a 10.0 cliff initialization trap and effectively never moved its threshold; a simple tight-else-worst-fit heuristic gets 0.0505 sealed, beating our threshold/tabular baselines; dedupe happened *after* top-8 selection (burning full-eval slots on clones); global top-8 starved islands; candidate provenance was destroyed (`origin='candidate'`); transfer suite tested only scale invariance; parent sampling was with replacement; no vLLM stop sequence; the coded DISCOVERY verdict trigger contradicted the pre-registration (it never tested against best-of-N or tabular — best-of-N alone would have passed).

### Phase 6 (running now, Dec 11, 2026)

We skipped the planned Phase 5 replication because replicating a flawed design only proves reproducibility of a biased measurement. Phase 6 is the same cold design with all reviewer fixes:

- Best-of-N = **600**, matched to one arm's budget.
- Fixed tabular optimizer (cliff-free init, multi-pass coordinate descent); tight-else-worst-fit baseline; threshold + tight-worst sweeps; a **tuned baseline** = best of {threshold sweep, tight-worst sweep, tabular} by selection score.
- Dedupe by trace hash **before** full-eval selection; stratified top-2 per island.
- Verdict: DISCOVERY requires the cold arm to beat best-fit **and** best-of-600 **and** the tuned baseline on sealed instances, all paired-bootstrap CIs excluding 0.
- Candidate origin IDs and parent logging; parent sampling without replacement; vLLM max_tokens=1024 + closing-fence stop.
- Transfer suite: cap=120 plus dimensionless shifts (scale 35, scale 55, k=2, uniform).
- **n=5,000 zero-shot champion eval** vs best-fit/threshold/tight-worst/tuned — our first number directly comparable to the literature.
- Fresh seeds, Drive checkpointing/resume (Colab disconnects often; everything checkpoints).

### Model situation

We picked Qwen2.5-Coder-32B because it fit the A100 in bf16 with room for vLLM batching, is code-specialized, open weights, well-supported. Honest miss: we did **not** evaluate newer models. FunSearch's model (Codey, PaLM 2 family) is proprietary and unavailable; EoH used GPT-class API models. Neither paper is reproducible as-is — which is part of our motivation.

**Deep-research verdict (Dec 11, 2026, same day as this brief) — please challenge this too:**

- **Recommended: `RedHatAI/Qwen3.8-27B-INT4`**, `reasoning_effort=low`, 1,024 max tokens. Measured 1,086–1,382 tok/s at batch 32 on A100-80GB → roughly **8,000–13,000 candidates/hour** at our candidate size. IFEval 91.93 (best format reliability in its class — matters for strict code-fence output).
- **Runner-up: Qwen3.6-35B-A3B.**
- **Qwen4-35B-A3B rejected**, despite the strongest headline algorithmic benchmarks (LiveCodeBench v6 ~76.6 vs ~29.5–53.2 for Qwen2.5-Coder-32B depending on harness): it needs a nightly vLLM build, carries a large host-RAM table, IFEval is only ~81–83, and its benchmark scores were earned at long reasoning budgets that collapse under our 1,024-token cap. A Dec-2026-trained model also makes the bin-packing contamination critique worse, not better.
- **Caveat:** no published data exists on any candidate's parse/format success rate at exactly 1,024 tokens with low reasoning effort. A **200-candidate preflight** (parse rate, valid-code rate, score distribution vs best-of-N) is required before committing a full run to any model.

Question 2 below asks you to independently re-derive the model choice. If you disagree with the Qwen3.8-27B-INT4 verdict, say why, with numbers — especially any evidence about behavior under a hard 1,024-token cap.

### Standing preferences / constraints from the human

- **Exact verifier or it doesn't count.** A previous project (enzyme hunt) was cancelled because, as a non-professional, she could not rank proxy-verified output. The algorithm hunt continues precisely because the score is exact and she can score it herself. Any proposed problem must have an exact, cheap, unambiguous verifier.
- **Dream big within a bounded, exact scoreboard.** Modest increments are not interesting. Correctness, behavioral novelty, and runtime all measured before any champion claim stands — a correct candidate that merely clones best-fit is not progress.
- **Break things and move fast.** New evidence = re-decide immediately, kill stale work. No finishing flawed runs for completeness, unless finishing has stated value.
- Free/open tools preferred; no spending beyond the Colab Pro compute units already paid for. Google key use stays in free tiers, never spend.
- Publishable target if we get there: Show HN / r/LocalLLaMA / LessWrong style, claim "reproducible at hobby scale" — or better, if the result earns it.

---

## The six questions

Answer all six. Numbers over adjectives. If you think our framing is wrong, say so and reframe.

### 1. Best problem choice
Which problem gives a single A100 the best shot at a big win? Requirements: exact verifier, scoreable by a non-expert, cheap evaluation (thousands of candidates), and **uncontaminated or contamination-proof** (post-cutoff problem, novel variant, or a setup where recalling published solutions doesn't help). Candidates we've considered: vector/multi-dimensional bin packing, count-capped bin packing, extremal combinatorics (cap sets and kin), online scheduling variants, TSP/flow-shop heuristic design, matrix-multiplication-style exact search, error-correcting codes, graph problems with exact scores. Rank your top 3 and say what the current best-known score is on each, with sources.

### 2. Best model for one A100 today
As of December 11, 2026: which open-weights model, at which precision, served how (vLLM config notes welcome), maximizes expected result for evolutionary heuristic discovery — weighting algorithmic reasoning quality, candidates/hour at batch 20–100, strict code-format reliability, and contamination? Consider both A100-40GB and A100-80GB. Don't assume Qwen4-35B-A3B is the answer; test it against everything else that fits (Qwen3-Coder-30B-A3B, DeepSeek/GLM/Kimi/Llama/Gemma/Mistral variants, anything released in the last few weeks). Flag vendor-reported vs independently verified benchmarks.

### 3. Best technique
EoH thought+code, FunSearch program search, ReEvo, AlphaEvolve-style whole-file evolution, bilevel (LLM proposes structure, CPU optimizer tunes constants), pure CPU search (CMA-ES / genetic programming over a parameterized family) with the LLM only seeding, or something else entirely? What does the evidence say about where the gains actually come from at our budget — model quality, candidate count, selection pressure, constant tuning, or problem choice?

### 4. Concrete run design + expected score
Design the actual run: problem, model, population/generations or sample count, evaluation protocol (train/selection/sealed splits, instance sizes), controls (matched best-of-N, tuned classical baselines), compute estimate in A100-hours and Colab units, checkpointing. Then the key number: **what score do you expect, vs the current state of the art on that problem, and with what probability do we beat it?** If the honest answer is "you won't beat SOTA, but here's the best hobby-scale claim available," say that and quantify the claim.

### 5. What makes it publishable / undeniable?
What evidence package would make skeptics (including the reviewers who correctly tore into Phase 4) concede the win? Replication count, matched controls, contamination controls, transfer tests, runtime measurement, code release, pre-registration — what's necessary, what's sufficient, what's theater?

### 6. Weakest point of our current approach
What is the single weakest point in what we've done so far — design, methodology, model choice, problem choice, or framing? What would you have done differently from day one?

---

## Links

- Review pack: README.md in this repo
- Champion: champions/A_best.py in this repo
- FunSearch (Nature): https://www.nature.com/articles/s41586-023-06924-6
- EoH: https://arxiv.org/abs/2401.02051
- ReEvo: https://arxiv.org/abs/2402.01145
