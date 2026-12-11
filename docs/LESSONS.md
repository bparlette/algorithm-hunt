# Final Lessons — Algorithm Hunt wrap (Dec 11, 2026)

**Verdict: pipeline works, no discovery, no record. Wrapped deliberately.**
Phase 4–7, one Colab A100, open-weights proposers, exact verifiers.
Remaining units pocketed rather than burned on a ~5–15% record shot.

## What we learned

### 1. Diversity beats validity (preflight, publishable)
200 candidates/model, matched cap/temp:
Qwen3-Coder-30B-A3B @2048: 96% valid, **176/200 unique**.
Qwen2.5-Coder-32B: 100% valid, 65/200 unique (clone collapse).
Qwen3.8-27B thinking: 0% @1024, 1.5% @2048 — token cap ate thinking.
Metric for evolution: distinct behaviors / GPU-hour, not validity alone.

### 2. Matched controls are the whole game (bin packing)
Phase 4 cold sealed 0.0492 beat best-fit 0.0554.
Phase 6 matched BoN-600 0.0471 beat evolution 0.0481; n=5,000 BoN 3.14%,
evolution 3.19%, best-fit 4.09%. Beating a weak baseline ≠ discovery.
Calibration: evaluator reproduces literature (BF 4.069%, FunSearch 0.751%,
EoH 0.764% at n=5,000); original interface capped ~3.3% — winning strategy
(voluntary bin opening) was inexpressible.

### 3. Harness math > LLM evolution (circle packing)
csqv sum-radii, strict 16dp verifier (min_gap ≥ 0 on reloaded text):
N=25 −0.383% after LP radii (+0.000727, dual-certified for those centers),
N=28 −0.77% gen3 (gate missed, redirected),
**N=30 gen0 −0.213% (2.836627 vs record 2.842669)** — zero evolution.
Joint SLP + Apollonian seeding + LP radii did that. Pure-CPU reference
10s, no LLM: N=28 −0.537%, N=57 −0.671%. Gen0 proved harness, not evolution.
Deletion warm-start alone: −0.982% — diversity operator, not standalone.
Unit-squares pronic targets (30/42/56/72) are a trap: lower bounds crowd
the integer wall; proof territory, not search targets.

### 4. Why smaller models beat us: search volume
ThetaEvolve/ShinkaEvolve/OpenEvolve: thousands–millions of candidates,
async, days, cheap evaluation, polish champions only.
Us: ~600/arm, 21–25s/candidate, strict verify every time, A100 idle burn
(~39 units leaked), budget spent building harness instead of running it.
Four reviewing AIs ≠ four searches: advice converged, candidates didn't multiply.
Large models also recall known heuristics (gen1 jump, then plateau);
smaller forced search explores topology.

### 5. Failure modes (all hit, all fixed mechanically)
Clone collapse → behavioral dedupe before selection.
Distribution mismatch → select on held-out distribution.
Interface ceiling → fixed interface, empty-bin representative.
Token-cap collapse → preflight at exact cap.
SIGALRM hang 88 min (~19 units) → subprocess hard timeout + salvage.
Silent Drive unmount → verify persistence in destination.
Stale record table → provenance-version every result.
Idle A100 burn → budget watchdog, auto-unassign, CPU for CPU work.

## How to beat search volume next time
1. **Move search off GPU.** A100 ~13 u/hr; High-RAM CPU ~0.15 u/hr (80×).
   LLM invents ~20 operators once; CPU runs 30–50 seeds × 250s.
2. **Screen cheap, polish rare.** 2s loose screen, top 5% SLP/SLSQP,
   strict 16dp only champions. 10× candidates/hour.
3. **Evolve operators, not solutions.** One radical-void / deletion /
   dual-kick operator × 1,000 runs > 1,000 LLM packings × 1 run.
4. **Parallelize CPU.** 8–12 cores, BLAS=1, subprocess/seed, anytime salvage.
5. **Pick softer tables.** Saturated csqv absorbed Nov 2026 AI sweeps.
   N=94–100, ccir, or unhammered exact-verifier tables.
6. **Kill idle burn mechanically.** Watchdog caps/gates/unassign in loop.

## Useful for next work
- **Reusable code:** `src/harness_v3_core.py` (LP+duals, joint SLP,
  Apollonian seed, dual kicks, certify_16dp), `src/harness_v3_upgrades.py`
  (radical/power-diagram voids, analytic-Jacobian SLSQP, deletion),
  `src/squares_v1_core.py` (SAT verifier), `src/harness.py` (timeout/sandbox).
  Jacobian verified rel_err 3.75e-10; all outputs strict-feasible.
- **Reusable method:** preflight diversity, pre-registered gates/verdicts,
  matched BoN + equal-CPU-core-second controls, attribution waterfall
  (raw → +LP → +SLP → +LLM delta), exact verifier or don't start.
- **Decision rule:** exact-verifier problems only — scoreable by a
  non-expert, no proxy ranking. New evidence → re-decide immediately,
  kill stale work. Prepared next step → go, except money/name/fork.
- **Publishable framing:** anti-hype matched-control reality check
  (preflight law + waterfall + cost), Show HN / r/LocalLLaMA.
  Not breakthrough, not record — say so plainly.

## Numbers to remember
314.79 units at wrap decision; reserve 100 intact, Track B protected.
Odds at wrap: record 5–15%, hobby breakthrough ~0%, credible post ~70%.
