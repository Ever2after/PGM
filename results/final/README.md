# Final study results

![Accuracy vs output tokens](figures/accuracy_vs_tokens.svg)

The table gives equal weight to each model and benchmark. Accuracy and tokens refer to the accuracy-targeted operating point. HumanEval uses MBPP dev for threshold selection. Other cells use two-fold test cross-fitting.

| Method | Frontier | Accuracy (%) | Output tokens (% of SC@16) |
|---|---:|---:|---:|
| M2 + transition (final) | 64.13 | 62.71 | 19.22 |
| M1 PGM (VOI) | 62.93 | 62.31 | 25.40 |
| Cluster PGM (posterior stop) | 62.30 | 63.91 | 52.71 |
| M2 (ridge gain) | 63.86 | 62.75 | 20.24 |
| M2 + trajectory | 63.80 | 62.69 | 19.62 |
| M2 + transition (with diversity) | 64.04 | 62.76 | 20.15 |
| M3 (trajectory + transition) | 64.01 | 62.71 | 19.08 |
| SC@k | 62.63 | 62.34 | 39.86 |
| ASC | 62.15 | 62.60 | 37.59 |
| ESC | 61.86 | 62.85 | 49.69 |
| ReASC-off | 62.43 | 62.32 | 25.89 |
| ReASC-on | 62.54 | 62.76 | 33.36 |

[Operating points and frontier scores](summary.csv) · [Per-cell results](cells/)

## Step frontier

Each step shows the best test accuracy reachable within the given output-token budget.

![Best test accuracy within each output-token budget](figures/frontier_accuracy_vs_tokens.svg)

## Ablations

![Frontier changes](figures/ablation.svg)

| Variant | Mean frontier change (pp) |
|---|---:|
| Remove self-certainty | -1.07 |
| Remove candidate vote count | -1.39 |
| Select by plurality | -0.95 |
| Remove explicit OTHER input | -0.15 |
| Condition confidence on seen answers | -0.07 |
| Fit selector without OTHER | -0.12 |
| Regress net gain | -0.16 |
| Ignore predicted damage | -0.13 |
| Use horizon 1 only | -0.06 |
| Normalize by responses | -0.12 |
| Stop by posterior threshold | -1.73 |
| Remove total valid response count | -0.21 |

[Per-cell ablations and operating-point intervals](ablation.csv)
