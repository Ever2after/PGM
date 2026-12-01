# PGM Adaptive Self-Consistency

The final model combines an **answer-cluster PGM** with **transition-based stopping**. It uses votes and self-certainty to choose an answer. It then estimates how likely additional responses are to turn a wrong answer into a correct one or a correct answer into a wrong one. It stops when the best expected accuracy gain per output token falls below a threshold.

The final setting uses an `OTHER` state for an unseen correct answer, forecasts 1, 2, 4 and 8 additional responses, and omits the candidate diversity feature. Each benchmark replays the same 16 frozen responses per question for every method.

[Method](docs/METHOD.md) · [Evaluation protocol](docs/PROTOCOL.md) · [Final results](results/final/README.md) · [Data](docs/DATA.md) · [Historical M1 study](results/v2/README.md) · [Historical v1 study](docs/v1/README.md)

![Test accuracy against output tokens for final M2 and SC, ASC, ESC and ReASC](results/final/figures/accuracy_vs_tokens.svg)

## Results

The main comparison covers Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct on MATH500, Omni-MATH, OpenBookQA, sanitized MBPP, HumanEval and closed-book TriviaQA. HumanEval reuses the MBPP train, calibration and dev splits.

| Method | Mean frontier | Operating-point accuracy | Output tokens (% of SC@16) |
|---|---:|---:|---:|
| **Final M2 + transition** | **64.13** | 62.71% | 19.22% |
| Earlier M2 + transition with diversity | 64.04 | 62.76% | 20.15% |
| M3 with trajectory and transition | 64.01 | 62.71% | 19.08% |
| Earlier M2 with ridge gain | 63.86 | 62.75% | 20.24% |
| M1 with simulated value of information | 62.93 | 62.31% | 25.40% |

The frontier averages the best test accuracy at each of 60 output-token budgets from SC@2 to SC@16. Diamonds mark the accuracy-targeted operating point selected by two-fold test cross-fitting, or on MBPP dev for HumanEval. The averages weight the 12 model–benchmark combinations equally.

### Step frontier

Each step shows the best test accuracy reachable within the given output-token budget.

![Step frontier for final M2 and SC, ASC, ESC and ReASC](results/final/figures/frontier_accuracy_vs_tokens.svg)

In the final model, replacing gain-based stopping with a posterior threshold lowers the frontier by 1.73 percentage points. Removing candidate votes or self-certainty lowers it by 1.39 or 1.07 points, respectively. With the same candidate selector, the transition classifier uses about 1.8% fewer output tokens than ridge gain regression at the accuracy-targeted operating point. The accuracy difference remains uncertain. [Ablation figure](results/final/figures/ablation.svg) · [Ablation data](results/final/ablation.csv)

## Reproduce the study

```bash
pip install -e '.[test]'
pgm download --only v2 --models llama8b qwen7b --datasets math omnimath
pgm study run --workers 8
pgm study report
```

The compact OpenBookQA, MBPP, HumanEval and TriviaQA inputs are included under `replay/`. The published math release supplies the math inputs. See [Data](docs/DATA.md#final-study-inputs) for the expected files, the artifact directory override and preparation commands.

| Task | Command |
|---|---|
| Replay one cell on CPU | `pgm study run --models llama8b --datasets math --workers 1` |
| Export the final tables and plots | `pgm study report` |
| Export a step frontier | `pgm study plot --frontier --out /tmp/pgm-frontier` |
| Reproduce the historical M1 arms | `pgm v2 run`, then `pgm v2 report` |
| Score an external baseline for the M1 study | `pgm v2 method --plugin examples/plurality_margin.py` |
| Recreate an extended benchmark cohort | `pgm collect cohort --dataset openbookqa` |

## Project layout

| Path | Contents |
|---|---|
| `pgm_asc/v2/study.py` | Final study runner and historical M1 replay |
| `pgm_asc/v2/cluster_policy.py` | Final, M2, M3 and ablation recipes using shared fitting and replay |
| `pgm_asc/v2/cluster_pgm.py`, `cluster_transitions.py` | Candidate posterior and transition models |
| `pgm_asc/v2/run.py` | Shared threshold sweep, operating-point selection and statistics |
| `pgm_asc/collect/` | Cohort preparation, GPU response collection and compact bank creation |
| `results/final/`, `results/v2/`, `results/v1/` | Final and historical result bundles |
| `replay/` | Frozen compact inputs for the four non-math benchmarks in the final study |
| `artifacts/` | Local response banks, replay inputs and traces |

The original v1 partition-mixture implementation is available through `pgm fit`, `pgm evaluate` and `pgm report`. The M1 likelihood, wrong-answer CRP and simulation code are documented separately. [v1 reproduction](docs/v1/REPRODUCING.md) · [M1 method](docs/v2/METHOD.md) · [Earlier M2 report](results/v2/archive/m2_report.pdf) · [MMLU-Pro parsing comparison](results/v2/archive/mmlupro_parsing.csv)
