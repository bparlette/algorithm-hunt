# Algorithm Hunt 🔍

**Can FunSearch-style discovery work at hobby scale — one GPU, a few hundred
dollars of compute, and an exact verifier?**

DeepMind's FunSearch paired an LLM proposer with an automatic evaluator and
discovered new mathematics using roughly a million program samples. We asked
whether a much stronger modern open-weights coding model, on a single Colab
A100, can compensate for a search budget ~1000× smaller — and still
*discover*, not merely refine.

Final answer (wrapped Dec 11, 2026): **pipeline works, no discovery, no
record.** Most interesting results came from measuring our own setup
honestly. Full wrap: [`docs/LESSONS.md`](docs/LESSONS.md).

## Headline results

### 1. Model preflight: reasoning models collapse under a token cap (Phase 7)

200 candidates per model per token cap, matched settings, same harness:

| Model | Valid | Unique behaviors |
|---|---:|---:|
| **Qwen3-Coder-30B-A3B @2048** | **96%** | **176 / 200** |
| Qwen2.5-Coder-32B @2048 | 100% | 65 / 200 |
| Qwen3.8-27B @1024 / @2048 | 0% / 1.5% | ~0 |

The reasoning-oriented model spent its token budget thinking before emitting
code — a configuration failure under a tight evolutionary cap, not a
capability measurement. The coder MoE produced ~2.7× the behavioral
diversity of the previous champion model at nearly the same validity.
For evolutionary search, diversity per GPU-hour is the metric that matters.

### 2. Circle packing: within 0.41% of a Packomania record by generation 8

Unequal circles in a unit square, maximizing sum of radii. Records from
[Packomania](https://www.packomania.com/csqv/csqv.html) (Nov 17, 2026):

| N | Record Σr | Our best | Gap |
|---:|---:|---:|---:|
| 25 | 2.587275055266 | 2.577365 (LP radii) | −0.383% |
| 28 | 2.737739985536 | 2.716649 (gen 3) | −0.77% |
| 30 | 2.842668747462 | **2.836627 (gen 0)** | **−0.213%** |
| 57 | 3.954683754499 | 3.928135 (CPU ref 10s) | −0.671% |

Gen-0 best proves harness math (LP + joint SLP + Apollonian), not evolution.

### 3. Bin packing: pipeline works, no discovery yet (Phases 4–6)

Cold-start evolution beat best-fit on sealed instances, but a matched
best-of-N sampling control beat evolution. Beating a weak baseline is not
discovery — matched controls are the whole game. Calibration showed our
evaluator reproduces the literature (best-fit 4.07%, FunSearch heuristic
0.75% at n=5,000) and that our original interface made the winning
strategy inexpressible. See [`docs/CALIBRATION.md`](docs/CALIBRATION.md).

## Video

[Explainer video](video/algorithm-hunt-explainer.mp4) — Phase 4 → 7 arc,
101.5 seconds, 1920×1080 (ffprobe-measured).

## How to reproduce

1. Read [`docs/PHASE7-DESIGN.md`](docs/PHASE7-DESIGN.md) — pre-registered
   design, budgets, kill criteria, and verdict definitions.
2. Harness skeleton in [`src/`](src/): exact verifiers, hard subprocess
   timeouts, LP-radii packing solver, matched controls.
3. Champion bin-packing heuristic: [`champions/A_best.py`](champions/A_best.py).
4. Raw result tables: [`results/`](results/).

You need: one A100-class GPU (Colab Pro works), vLLM, an open-weights coder
model, and patience for Colab disconnects. Everything is checkpointed and
resumable by design.

---

## Details

### Method

- **Proposer:** open-weights coder LLM served with vLLM, thought+code
  proposals, 2048-token cap, batch sampling.
- **Evaluator:** exact, cheap, no learned judge anywhere in the loop.
  Candidates run sandboxed with hard subprocess timeouts; timeouts count in
  the denominator, never silently become zeros.
- **Search:** island evolution with behavioral deduplication before
  selection, origin/parent logging, stratified islands.
- **Controls (non-negotiable):** matched best-of-N sampling and pure-CPU
  multi-start optimization at the same restart/wall-clock budget. Evolution
  only counts if it beats both.
- **Pre-registration:** verdict definitions, budgets, and kill criteria are
  written before launch. Deviations are logged with timestamps.

### Packing solver stack (Phase 7, updated mid-run)

Consensus from three independent AI reviewers, adopted Dec 11, 2026:

- **Center-only search + exact LP radii** (HiGHS): for fixed centers,
  optimal radii are a linear program — don't make the LLM rediscover them.
- **Analytic Jacobian SLSQP** polish on top basins only.
- **Topology jumps:** smallest-circle void teleport, defected-lattice seeds,
  cross-N warm starts.
- **Independent verifier:** rank only on post-deflation feasible scores,
  full float64 precision.
- **Anytime salvage:** incumbents written to disk so a timeout never
  discards a winning packing.

### Budgets

~421 Colab compute units total for Phase 7: 100 reserve untouched,
preflight 20, packing track ~155, bin-packing track ~85, controls and
verification protected. CPU controls run on CPU runtimes, not the A100.

### Failure modes we hit (so you don't have to)

- **Clone collapse:** population converged to behavioral copies of one
  program (Phase 2). Fix: dedupe by behavior before selection.
- **Distribution mismatch:** selection instances differed from held-out
  instances, actively rejecting winning strategies (Phase 3).
- **Interface ceiling:** scoring only open bins made voluntary bin-opening
  — the literature's winning strategy — inexpressible (Phase 6 calibration).
- **Token-cap collapse:** reasoning model burned its budget before emitting
  code (Phase 7 preflight).
- **Timeout hang:** SIGALRM inside scipy loops hung a generation for
  88 minutes. Fix: subprocess hard timeout with incumbent salvage.
- **Silent state loss:** a failed Drive mount made checkpoints ephemeral.
  Fix: verify persistence in the destination, not the mount call.
- **Stale record table:** running kernel held an old records table;
  prompts said `record=None`. Fix: provenance-version every result.

### Provenance

Every result carries: record-table version, geometry/objective definition,
solver version, verifier version, model + token cap, seed, and budget spent.
Claims are labeled **record** (strict-feasible, beats re-fetched published
record), **discovery** (sealed score beats matched BoN *and* CPU controls,
paired CI excluding 0), or **pipeline works** — never blurred.

### Docs

- [`docs/LESSONS.md`](docs/LESSONS.md) — final wrap, search-volume lesson
- [`docs/CALIBRATION.md`](docs/CALIBRATION.md) — evaluator vs literature
- [`docs/PHASE7-DESIGN.md`](docs/PHASE7-DESIGN.md) — pre-registered design
- [`docs/PACKING-SOFTNESS.md`](docs/PACKING-SOFTNESS.md) — target selection
- [`docs/BIG-WIN-BRIEF.md`](docs/BIG-WIN-BRIEF.md) — original brief

### License

MIT. Packing records belong to their discoverers via Packomania; model
weights belong to their respective labs.
