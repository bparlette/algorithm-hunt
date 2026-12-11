# Calibration at n=5,000 — Dec 11, 2026 (zero LLM, CPU)
Hunt-exact instances: int(round(Weibull scale=45,k=3)), resampled outside [1,100], cap=100, 20 instances (seeds 20261211–20261230), excess over L1=ceil(sum/100). 95% CIs across instances.

| Method | Excess % | 95% CI | s/20 inst |
|---|---:|---|---:|
| Best-fit | 4.069 | [3.993,4.144] | 0.8 |
| First-fit | 4.392 | [4.320,4.464] | 0.8 |
| Worst-fit (open bins) | 13.086 | [12.987,13.185] | 0.8 |
| Perfect-fit-else-worst (open) | 10.993 | [10.895,11.091] | 1.2 |
| Threshold-fit thr=0.05 (best sweep) | 3.501 | [3.428,3.575] | 1.2 |
| Tight-else-worst thr=0.05 | 10.873 | [10.777,10.970] | 1.2 |
| Tabular slack-bucket tuned* | 3.826 | [3.751,3.900] | — |
| Phase 4 champion (equiv. vectorized) | 3.267 | [3.192,3.343] | 4.1 |
| **FunSearch Weibull heuristic (full interface)** | **0.751** | [0.687,0.816] | 26.8 |
| **EoH original heuristic (full interface)** | **0.764** | [0.705,0.823] | 8.1 |
| FunSearch heuristic (open-bin only) | 4.153 | [4.051,4.255] | 1.7 |
| EoH heuristic (open-bin only) | 3.700 | [3.618,3.783] | 1.7 |

*Tabular tuned/evaluated on continuous-clip variant; indicative only.

## Verdict: evaluator reproduces literature — interface is the gap
Best-fit ≈4.1% ✓ (lit 4.08–4.18). FunSearch ≈0.75% ✓ (lit 0.68–0.80), EoH ≈0.76% ✓ (lit 0.67–0.80) — **only under the literature interface**, where the score function sees ALL bins including thousands of empty ones and can voluntarily open a new bin. Our hunt interface scores open bins only and forces placement whenever a feasible bin exists; under it, the same FunSearch/EoH heuristics collapse to 4.15%/3.70%, and our champion's 3.27% is near that interface's ceiling. Voluntary opening / preserving bins is the winning strategy we made inexpressible. Phase 7 must adopt the full-bin (or open-bin + explicit new-bin score) interface. Integer items also matter: continuous items gave BF 4.51% and FunSearch-full 44.8%.

## GigaEvo claim check
arXiv:2511.17592: 0.55% Weibull vs FunSearch 0.68%, ~200 LLM calls, Llama 3 7B explore + 70B refine. Paper omits n, instance count, Weibull parameters, capacity; metric described vs optimal offline, not L1. **Not verifiably comparable** as published.

## CPU eval throughput (Phase 7 bottleneck)
Simple score fns: ~0.04–0.065 s/instance at n=5,000 (20 inst = 0.8–1.3 s/candidate, 1 core) → screen on 5 instances ≈ 6,000–12,000 candidates/hr/core; full-array interface ~5–15× slower (EoH 8.1 s, FunSearch 26.8 s per 20). Use open-bins + one empty-bin representative to keep speed with voluntary opening. Champion original Python is O(bins²)/item — far slower than its 4.1 s vectorized equivalent.

Sources: github.com/google-deepmind/funsearch (bin_packing.ipynb), github.com/FeiLiu36/EoH (examples/bp_online), arXiv:2511.17592. Code+raw: calibration/ in hunt studio folder.
