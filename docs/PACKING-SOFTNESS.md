# Packing softness sweep (2026-12-11)

CPU-only. Problem: maximize sum of radii, N variable circles in unit square.
Records: Packomania csqv, fetched 2026-12-11, table last update 17-Nov-2026
(records.json, N=2..100 with reference IDs).

Solver (solver.py): penalty L-BFGS-B basin hopping (hex/grid/random inits,
perturbation + relocation restarts, penalty schedule 30..300000, analytic
gradient), uniform-shrink feasibility repair, SLSQP polish with analytic
constraint Jacobian. Strict verify: pairwise non-overlap + bounds, tol 1e-9.
Validation: N=26, 30s -> 2.629760, gap 0.236% to contested record.

Sweep: N=20..60, 60s each, 4 cores (sweep.py, sweep_results.json).
Pass 2: N in {21,22,24,25,28,31,43,45}, 240s, different seed (pass2_results.json).

## Headline
Solver TIES the record (diff < 2e-12) at N=20,21,22,23,24,31. Those
structures are almost certainly (near-)optimal — not soft targets despite
old references. No record beaten; N=20 nominal +1.5e-12 is tolerance noise,
not a claim.

Softness = gap remains after pass 2 + old (2011/12 Cantrell [1]) record +
improving trajectory. Ranked targets in PACKING-SOFTNESS.md (Hawk3).
Squares-in-squares: many n proven/trivial; open n=17,18,19,26-29 etc. with
Dec 2025 improvements and Oct 2026 soft-to-rigid methods reaching best
known — harder, deprioritized vs circles.
| N | best found | record | gap % | ref | budget |
|---|---|---|---|---|---|
| 20 | 2.301122834 | 2.301122834 | -0.0000 | [1] | 60s |
| 21 | 2.362117319 | 2.362117319 | -0.0000 | [1] | 240s |
| 22 | 2.420202650 | 2.420202650 | -0.0000 | [1] | 240s |
| 23 | 2.478013612 | 2.478013612 | 0.0000 | [1] | 60s |
| 24 | 2.530311587 | 2.530311587 | 0.0000 | [2] | 240s |
| 25 | 2.584877309 | 2.587275055 | 0.0927 | [1] | 240s |
| 26 | 2.625219346 | 2.635983085 | 0.4083 | [8] | 60s |
| 27 | 2.680806425 | 2.685978684 | 0.1926 | [11] | 60s |
| 28 | 2.731657872 | 2.737739986 | 0.2222 | [1] | 240s |
| 29 | 2.783227851 | 2.790344155 | 0.2550 | [1] | 60s |
| 30 | 2.833213923 | 2.842668747 | 0.3326 | [1] | 60s |
| 31 | 2.889969852 | 2.889969852 | 0.0000 | [1] | 240s |
| 32 | 2.926608825 | 2.939572771 | 0.4410 | [7] | 60s |
| 33 | 2.972996567 | 2.987285009 | 0.4783 | [8] | 60s |
| 34 | 3.021500294 | 3.029799271 | 0.2739 | [8] | 60s |
| 35 | 3.067280526 | 3.074036364 | 0.2198 | [8] | 60s |
| 36 | 3.112717734 | 3.121754486 | 0.2895 | [1] | 60s |
| 37 | 3.148154424 | 3.161498916 | 0.4221 | [1] | 60s |
| 38 | 3.192275530 | 3.205945628 | 0.4264 | [1] | 60s |
| 39 | 3.232683547 | 3.248110798 | 0.4750 | [8] | 60s |
| 40 | 3.280164290 | 3.292391573 | 0.3714 | [8] | 60s |
| 41 | 3.317896330 | 3.336245022 | 0.5500 | [1] | 60s |
| 42 | 3.360730061 | 3.380421748 | 0.5825 | [10] | 60s |
| 43 | 3.414792270 | 3.422605518 | 0.2283 | [1] | 60s |
| 44 | 3.444617225 | 3.466043568 | 0.6182 | [2] | 60s |
| 45 | 3.496895916 | 3.503095055 | 0.1770 | [1] | 60s |
| 46 | 3.531832250 | 3.539571079 | 0.2186 | [17] | 60s |
| 47 | 3.563768290 | 3.578955042 | 0.4243 | [10] | 60s |
| 48 | 3.604309001 | 3.616465059 | 0.3361 | [18] | 60s |
| 49 | 3.640506471 | 3.655413577 | 0.4078 | [1] | 60s |
| 50 | 3.667682150 | 3.691712401 | 0.6509 | [11] | 60s |
| 51 | 3.712571338 | 3.729658094 | 0.4581 | [11] | 60s |
| 52 | 3.752731250 | 3.766233111 | 0.3585 | [11] | 60s |
| 53 | 3.796357688 | 3.805568433 | 0.2420 | [18] | 60s |
| 54 | 3.820576776 | 3.842678287 | 0.5752 | [22] | 60s |
| 55 | 3.854166982 | 3.882016353 | 0.7174 | [11] | 60s |
| 56 | 3.900876257 | 3.918995278 | 0.4623 | [10] | 60s |
| 57 | 3.930054393 | 3.954683754 | 0.6228 | [10] | 60s |
| 58 | 3.951540040 | 3.990566332 | 0.9780 | [10] | 60s |
| 59 | 3.994109968 | 4.023613975 | 0.7333 | [10] | 60s |
| 60 | 4.020359983 | 4.057789067 | 0.9224 | [17] | 60s |
## Ranked soft targets (top 10)
Criteria: gap remains at 240s, old record, improving trajectory, not tied.
1. N=25 — gap 0.093% @240s, Cantrell 2011/12. Closest non-tied old record.
2. N=28 — gap 0.222% @240s, Cantrell.
3. N=30 — gap 0.333% @60s, Cantrell, late gain 0.34%.
4. N=36 — gap 0.290% @60s, Cantrell.
5. N=45 — gap 0.177% @60s, Cantrell (pass2 seed worse: variance warning).
6. N=43 — gap 0.228% @60s, Cantrell (same variance warning).
7. N=41 — gap 0.550% @60s, Cantrell.
8. N=49 — gap 0.408% @60s, Cantrell.
9. N=37 — gap 0.422% @60s, Cantrell.
10. N=38 — gap 0.426% @60s, Cantrell.
Avoid: N=20,21,22,23,24,31 (tied = likely optimal); N=26,32,33,34,35,39,40
(2026-contested); N>=42 recent-ref records (Dutton/Liang/Heap/Garg/Denoual
2026) — gaps there mostly reflect solver start scarcity at larger N, not
record softness. Caveat: gap alone does not prove softness; a record can be
optimal yet hard to reach. Bilevel LLM solver evolution should concentrate
on N=25,28,30,36 first, with matched pure-CPU control = this solver at
equal wall-clock.
