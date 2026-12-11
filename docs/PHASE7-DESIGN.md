# Algorithm Hunt — Phase 7 Design (Dec 11, 2026)

## Why Phase 7 exists
Phase 6 verdict: **PIPELINE WORKS, NO DISCOVERY** — cold evolution sealed 0.0481,
matched best-of-600 sealed 0.0471, under the capped open-bins-only interface.
Calibration (zero LLM, CPU) proved the interface was the ceiling: at n=5,000 the
literature interface (score function sees empty bins → voluntary bin opening)
reproduces FunSearch 0.751% / EoH 0.764% excess; our capped interface collapses
those same heuristics to 4.15% / 3.70% and caps our champion at ~3.27%.
Phase 7 fixes the interface, adds bilevel CPU optimization, and splits into a
record shot (packing) and a hobby-frontier claim (bin packing).

Consensus inputs: Sonnet (bin packing at literature scale, bilevel, matched
controls), ChatGPT (open-bound problem, contamination-proof verification),
Neon (geometric packing portfolio, evolve solvers not solutions, FP8 not INT4
on A100-80, 2048-token cap test, reserve budget). All three: bilevel
LLM-structure + CPU tuning, 200-candidate preflight, matched BoN + matched
pure-CPU controls, problem choice > model > raw count.

## Budget (421 units remain, A100-80GB High-RAM ≈ 13.1 units/hr)
| Stage | Units | ≈ GPU-hrs | Notes |
|---|---:|---:|---|
| Reserve (replication / failure / verdict reruns) | 100 | — | Untouched unless a record/verdict needs confirming |
| Model preflight | 20 | 1.5 | 3 models × 2 token caps × 200 cands; includes model load time |
| Track A packing | 170 | 13 | Evolution + BoN + CPU control across 4 primary N |
| Track B bin packing | 100 | 7.6 | Evolution + BoN + CMA-ES control, 2 seeds if budget holds |
| Verdict / sealed eval / slack | 31 | 2.4 | Sealed suites, record re-verification, overruns |
| **Total** | **421** | | Spend ceiling before reserve: 321 |

Hard rule: no stage may borrow from reserve without explicit approval.
Notebook logs wall-clock per stage and prints estimated units consumed
(13.1/hr) after every stage; stage budgets are also enforced in seconds.

## Preflight (decides the proposer; ~20 units)
Models (configurable HF ids, failure of one does not kill the run):
1. `Qwen/Qwen3.8-27B` FP8 (fallback id list in notebook CONFIG)
2. `Qwen/Qwen3-Coder-30B-A3B-Instruct` (non-thinking, BF16 on 80GB)
3. `Qwen/Qwen2.5-Coder-32B-Instruct` (proven Phase 4/6 fallback, BF16)
- 200 candidates per model per token cap (1024 AND 2048), batch 32, temp 0.8.
- Half bin-packing prompts (fast exact fitness), half packing-solver prompts
  (validity + structure only).
- Score = valid-AST rate × unique-behavior rate × best-of-200 fitness,
  normalized per GPU-minute. Unique behavior = hash of decisions on a fixed
  probe suite (bin packing) / normalized AST hash (packing).
- Winner runs both tracks. If winner ≠ Qwen2.5 and margin < 10%, prefer the
  proven fallback (known vLLM behavior beats speculative gain).
- Kill: if all three fail to load/serve, stop — do not burn units debugging
  nightly vLLM. Qwen4 excluded unless 100% VRAM-resident on stable vLLM.

## Track A — Circle packing record shot (~170 units)
Problem: maximize sum of radii, N variable circles in unit square
(Packomania csqv table, fetched 2026-12-11). Exact verifier: pairwise
non-overlap + bounds, strict tolerance 1e-9, <50-line standalone check.

Softness sweep (CPU baseline, ~60 s/N, penalty L-BFGS-B + SLSQP polish):
| N | Record | Baseline gap | Late gain | Ref |
|---:|---:|---:|---:|---|
| 50 | 3.691712401 | 0.651% | 0.312% | [11] |
| 44 | 3.466043568 | 0.618% | 0.446% | [2] |
| 42 | 3.380421748 | 0.583% | 0.190% | [10] |
| 41 | 3.336245022 | 0.550% | 0.140% | [1] |
| 39 | 3.248110798 | 0.475% | 0.316% | [8] |
| 33 | 2.987285009 | 0.478% | 0.121% | [8] |
| 30 | 2.842668747 | 0.333% | 0.345% | [1] |
| 45 | 3.503095055 | 0.177% | 0.350% | [1] |

Honest read: gaps of 0.4–0.65% after 60 s of strong CPU search are **not**
soft in absolute terms — more starts alone will not close them. The bet is
that LLM-evolved solver structure (initialization, perturbation, basin
hopping, symmetry exploitation) + bilevel polish beats the baseline solver's
basin, as in the Aug 2026 N=27 record-beat. Primary targets (configurable):
**N ∈ {44, 50, 42, 39}**; secondary {41, 33, 30, 45} if a primary falls or
stalls. N=26/27/32 excluded: actively contested to 5th decimal.

Method: LLM evolves `pack(n, seed, budget_sec)` solver code (init +
perturbation + local search), harness applies bilevel SLSQP polish to every
returned configuration, MAP-Elites-lite archive (code-complexity bucket ×
strategy hash), 4 islands, atomic JSONL checkpoints to Drive per candidate.
Controls, matched: (1) Best-of-N zero-shot solvers, same LLM call count;
(2) pure-CPU multistart baseline, same total CPU wall-clock, zero LLM.
A record counts only if strict-feasible (violation ≤1e-9) and > tabulated
record; re-verify from saved coordinates in the verdict cell and re-fetch
the Packomania table before claiming (table churns).

Kill criteria (Track A): after 1/3 of Track A budget, if best evolved solver
does not beat pure-CPU control on at least one N at equal CPU time, stop
evolution, spend remaining Track A units on pure-CPU multistart at the
softest N (record shot survives, LLM claim dies honestly).

## Track B — Fixed-interface bin packing (~100 units)
Interface fix: candidate `score(item, bins)` receives remaining capacities of
feasible open bins **plus one empty-bin representative (remaining=100) as the
last element**; choosing it opens a new bin voluntarily. Integer items
(int(round(Weibull k=3, scale=45)), resample outside [1,100], cap=100) —
continuous items broke calibration (FunSearch-full 44.8%).
- Screening: n=1,000, 10 instances. Full: n=5,000, 20 instances.
  Sealed: n=5,000, 20 fresh instances, touched once in verdict.
- Bilevel: candidate exposes `PARAMS` dict (≤8 floats); harness tunes them
  with Nelder-Mead/CMA-ES-lite on screening instances (≤3 s/candidate).
- Baselines: best-fit (4.069% @n=5000), threshold-fit 3.501%, Phase 4
  champion 3.267% (capped interface), FunSearch 0.751% / EoH 0.764%
  (literature interface — the bar, contamination-flagged, not a control).
- Controls, matched: BoN zero-shot (same LLM calls), CMA-ES on a
  feature-linear score function (same CPU time, zero LLM).
- 2 seeds if budget holds; 1 seed = method claim downgraded to anecdote.

Kill criteria (Track B): if after 1/3 budget evolution ≤ BoN on screening
AND ≤ CMA-ES control, stop Track B, move remaining units to Track A/reserve.

## Pre-registered verdict criteria
- **RECORD (Goal a):** ≥1 strict-feasible packing beating the current
  Packomania record for its N, re-verified from coordinates, table re-fetched
  same day. Pure-CPU control result reported either way.
- **DISCOVERY (Goal b):** evolved bin-packing champion beats BOTH matched
  BoN and CMA-ES control on sealed n=5,000 (paired CI excludes 0), and
  sealed excess ≤1.0% (EoH/FunSearch neighborhood). Beating best-fit alone
  is explicitly NOT discovery (Phase 4 lesson).
- **PIPELINE WORKS, NO DISCOVERY:** beats baselines, fails BoN/CMA-ES gate.
- **NULL:** fails baselines or kill criteria trigger on both tracks.
No criterion may be edited after preflight starts; edits require a new
dated design doc and explicit approval.

## Notebook
`algorithm_hunt_phase7.ipynb` — runnable end-to-end, resumable from Drive
state (`MyDrive/algorithm-hunt-phase7/`), refuses T4/L4, checkpoint-persistence
proof before any generation, atomic JSONL per candidate, per-stage unit
estimates, stage toggles in CONFIG so tracks can run in any order/session.
Configurable pending final softness sweep: `PACKING_TARGETS`,
`PACKING_SECONDARY`, model id list, per-stage second budgets.
