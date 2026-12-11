# Soft tables scout — unit squares + ccir (2026-12-11)

## Verdict
Squares table is genuinely softer than csqv N=25-36, but NOT free: recent
Schadt/Ellsworth SA (Dec 2025-Feb 2026) plus Sep 2026 AI-assisted improvements
(N=68,69,83,87) show it is now actively hunted. Naive SA baseline did not reach
feasibility at -0.5% shrink in 6s/target. Record odds with a proper Schadt-style
SA + evolution + CPU multi-seed polish: ~20-30% on trivial-N targets below.
With naive SA only: <5%. ccir: definition verified, density dips exist, but
naive penalty baseline was far from record; odds unproven, rank below squares.

## Unit squares in a square
Definition: pack n unit squares (arbitrary rotation) in smallest square side s(n).
Verifier: SAT separation for all pairs (axes u_i,v_i,u_j,v_j), boundary extent
0.5(|cos t|+|sin t|) <= x <= s-..., strict gap >=0 on reloaded 16dp coords.
Source: https://kingbird.myphotos.cc/packing/squares_in_squares.html
"N not pictured => trivial (axis-aligned grid) is best known" (n<=324).

Recent breaks: N=28 5.82444461667405 (Ellsworth Dec 2025, Schadt SA),
N=29 5.93383346267692 (Schadt Dec 2025), N=39 6.81072208306864 (Jan 2026),
N=41 6.92669309446880 (Dec 2025), N=50 7.57142857142857 (Dec 2025),
N=51 7.70079923541701 (Jan 2026), N=55 7.94577100750391 (Jan/Feb 2026),
N=68 8.7987961402601 (improved Sep 2026 with AI), N=71 8.94407155757031.

### Softest targets: trivial-N (no nontrivial packing known)
| N | best s | density n/s^2 | neighbours |
|---|---|---|---|
| 30,31,32 | 6 (trivial) | .833/.861/.889 | s29=5.9338, s33-35=6 proved |
| 42,43,44,45 | 7 (trivial) | .857-.918 | s41=6.9267, s46-48=7 proved |
| 49 | 7 (trivial) | 1.0 grid | — |
| 56-61 | 8 (trivial) | .875-.953 | s55=7.9458, s62,63=8 proved |
| 64 | 8 (trivial) | 1.0 grid | — |
| 72-78 | 9 (trivial) | .889-.963 | s71=8.9441, s79,80=9 proved |

Priority: N=42 (density .857, just above s41 .855 — a tilted packing plausibly
beats 7), N=56 (.875 vs s55 .871), N=30 (.833 vs s29 .824), N=72 (.889).
Any s < trivial integer is a first nontrivial record for that N.

### Baseline measured (naive SA, SAT penalty, 6s each, seed 42)
N=30 s=5.97 energy 8.18e-3 infeasible; s=5.94 1.30e-2; s=5.88 4.44e-2.
N=42 s=6.965 energy 1.81e-2; s=6.93 4.67e-2.
N=56 s=7.96 energy 2.00e-2; s=7.92 5.12e-2.
Gap signal: energy roughly halves per 0.5% relax — proper SA schedule,
overlap-area (not depth^2) energy, and 180-300s x 30-50 seeds are required.
This baseline does NOT support 25-40% odds by itself.

## Packomania ccir — unequal circles in a circle
Source: https://www.packomania.com/ccir/ccir.html
Definition verified numerically: container radius 1, circle radii
r_i = R*sqrt(i/N), i=1..N (largest = R, table "radius"), maximize R.
Density check: sum(r_i^2) = table density exactly (N=5,51 verified).
Verifier: |c_i|+r_i<=1, |c_i-c_j|>=r_i+r_j, strict >=0 reloaded 16dp.

Density dips (soft): N=41 .869583 (below N=40 .869908), N=49 .873806,
N=51 .872480 / N=52 .872422 (dip vs N=50 .873913), N=57 .873782,
N=61 .875618, N=63 .876531, N=66 .877807, N=69 .878097, N=71 .878670.
Records: N=41 R=.203491329952, N=51 R=.183185538506, N=52 R=.181443019103,
N=57 R=.173581132219, N=69 R=.158393427977.
Refs [23]/[32] dominate N>=25; loose counts high (15-27) at large N suggests
rattlers / possible slack, but naive L-BFGS penalty baseline (15s, ~15 starts)
landed >40% below record R — solver inadequate, no odds claim from it.
Proper approach: fixed-ratio SLP analogue (linearize distances, variables
dx,dy,R) — same HiGHS machinery as csqv harness v3. That is the real test.

## Recommendation
1. Squares N=42,56,30 with Schadt-style SA (overlap-area energy) evolved
   schedule + CPU seeds. First nontrivial s<integer = record.
2. ccir N=51/52/41 only after fixed-ratio SLP port; pilot 10s vs record.
3. Keep csqv gen4/gen8 gates; pivot budget to squares if gate fails.
