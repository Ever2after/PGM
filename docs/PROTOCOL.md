# Final study evaluation protocol

## Frozen responses

The final study covers the following pairs of backbone and evaluation data.

| Backbones | Evaluation datasets |
|---|---|
| Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct | MATH500, Omni-MATH, OpenBookQA, sanitized MBPP, HumanEval, closed-book TriviaQA |

Every policy receives the same 16 frozen responses per question in the same order. An empty extraction contributes no vote and still consumes its output-token cost. Candidate clusters are numbered in first-observed order. The replay cost includes output from the response generation and both answer-extraction passes. See [Data](DATA.md) for the scoring and input layout.

## Thresholds and operating points

The shared evaluator sweeps each policy's threshold family on dev and test. For the gain-based PGM it sweeps the 19 values of $\lambda$ in [configs/v2.json](../configs/v2.json). The baselines are SC@k for $k=1,\ldots,16$, ASC, ESC and ReASC with offline and online calibration.

| Rule | Choice on the selection questions |
|---|---|
| `accuracy` | Fewest tokens at SC@16 accuracy minus 1 percentage point or higher. If none qualifies, select the most accurate point. |
| `budget_0.2`, `budget_0.3`, `budget_0.5` | Highest accuracy at or below the specified fraction of SC@16 mean tokens. If none qualifies, select the cheapest point. |
| `default` | The baseline's published operating point. |

`cf_` marks two-fold test cross-fitting. Each half's threshold is selected on the other half. The primary rule for HumanEval uses MBPP dev, with MBPP train and calibration supplying the policy inputs. Other cells use the cross-fitted rule for their primary comparison. The accuracy rule targets the constraint on the selection questions, so held-out accuracies can differ.

## Frontier and uncertainty

The frontier averages the best test accuracy under each of 60 token budgets, linearly spaced from the test mean cost of SC@2 to that of SC@16. Each method's candidate points include the common SC@1 anchor. This is a descriptive oracle summary of the threshold sweep. The single operational comparison instead uses the rules above. Macro averages give each model and benchmark equal weight.

At each operating point the per-cell JSON reports question-paired 95% bootstrap intervals and exact McNemar p-values. Contrasts are final minus comparison for accuracy, and final divided by comparison for tokens.

## Figures and commands

```bash
pgm study run --workers 8
pgm study report
pgm study plot --frontier --out /tmp/pgm-frontier
```

The standard x-axis is output tokens as a share of SC@16 on a log scale. The y-axis is test accuracy. The lines connect test points from the threshold sweep, and diamonds show accuracy-targeted operating points. The optional step export shows the best accuracy at or below each token budget. Both export as PNG and SVG. The final model is blue and SC is grey.

The historical M1 study and its plugin and decisions-CSV interface use [the v2 protocol](v2/PROTOCOL.md).
