# Phase 7 model preflight — Dec 11, 2026

200 candidates per model per token cap, matched temperature/settings,
same harness and behavioral-uniqueness signature. Cost: 10.1 / 20 budgeted
Colab units.

| Model | Cap | Valid rate | Unique behaviors | Best excess |
|---|---:|---:|---:|---:|
| Qwen3.8-27B (FP8) | 1024 | 0.000 | 0 | — |
| Qwen3.8-27B (FP8) | 2048 | 0.015 | 1 | — |
| **Qwen3-Coder-30B-A3B** | 1024 | 0.510 | 91 | 0.03947 |
| **Qwen3-Coder-30B-A3B** | **2048** | **0.960** | **176** | 0.03947 |
| Qwen2.5-Coder-32B | 1024 | 1.000 | 64 | 0.03947 |
| Qwen2.5-Coder-32B | 2048 | 1.000 | 65 | 0.03947 |

Winner: **Qwen3-Coder-30B-A3B @2048** — 96% valid, 176 unique behaviors
(~2.7× the diversity of Qwen2.5-Coder-32B at nearly the same validity).

Caveat: Qwen3.8-27B failed in thinking mode under a token cap. That is a
configuration failure for this pipeline, not a capability measurement.
A thinking-off rerun is queued as a limitation check.
