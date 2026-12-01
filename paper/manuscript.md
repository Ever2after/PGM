# Expected-Gain Self-Consistency for Token-Efficient Sampling

## Abstract

Adaptive self-consistency aims to preserve the accuracy of repeated language-model sampling while reducing its cost. We introduce **Expected-Gain Self-Consistency (EGSC)**, which fits a conditional answer-cluster probabilistic graphical model (PGM) with vote counts, self-certainty, and an explicit state for an unseen correct answer. A continuation model predicts whether further responses will repair an incorrect selection, damage a correct selection, or preserve correctness. EGSC stops when the best predicted net gain per expected output-token cost falls below a threshold. In 12 frozen model–benchmark combinations, EGSC reaches a mean frontier of **64.13**, compared with **62.63** for the strongest single external baseline, SC@k. The largest ablation losses come from replacing gain-based stopping with a posterior threshold or removing votes or self-certainty.

## 1. Introduction

Self-consistency samples several solutions and aggregates their answers. The same fixed count can be excessive for some questions and insufficient for others. Even two prefixes with similar confidence in their selected answers can have different prospects for improvement. Additional responses may uncover a correct answer, shift a correct selection to an incorrect one, or consume many tokens without changing the decision. The policy therefore needs a forecast of how its own selection will change. [Wang et al., 2023][sc] · [Aggarwal et al., 2023][asc] · [Li et al., 2024][esc]

EGSC fits a conditional PGM to select an observed answer, estimates the probability of repair and damage from out-of-fold training prefixes, and prices their difference using expected output tokens. The evaluation isolates the effect of the stopping rule and answer-selection evidence on shared response banks.

## 2. Related Work

**Adaptive self-consistency.** SC aggregates independently sampled answers. ASC stops when a Bayesian comparison of the two leading answers favors the leader, while ESC checks low-entropy windows. ReASC uses response reliability to weight evidence and gate single-response decisions. Distributional self-certainty was introduced for best-of-$N$ answer selection. Our PGM uses that signal together with votes and includes probability mass for an unseen correct answer. [SC][sc] · [ASC][asc] · [ESC][esc] · [ReASC][reasc] · [Kang et al., 2025][certainty]

**Compute allocation.** DSC allocates samples using difficulty estimates. CASE uses confidence at two scales to filter and weight responses and adapt the stop threshold. SeerSC estimates the potential of additional samples in advance and uses parallel generation. The present stopping score follows rational metareasoning by valuing further computation through expected changes in decision quality and its cost. [DSC][dsc] · [CASE][case] · [SeerSC][seersc] · [Russell and Wefald, 1991][metareasoning]

## 3. Method

![Conditional answer PGM and transition-based stopping](figures/pgm_architecture.svg)

**Figure 1.** Panel (a) shows how the support and score factors define the answer posterior. Panel (b) shows how the posterior readout feeds the transition heads and how the consumed-token estimate prices each horizon. The policy reevaluates after every consumed response.

### 3.1 Conditional Answer-Cluster Model

Let $D_t$ be a prefix of $t$ responses and $\mathcal C_t$ the set of valid answer clusters observed in it. For an observed cluster $k$, let $n_{tk}$ be its vote count, $N_t$ the number of valid responses, $\bar s_{tk}$ its mean standardized self-certainty and $\bar s_t$ the valid prefix's mean. The feature vector and score are

$$
\phi_t(k) = (1,\log n_{tk},\bar s_{tk},\log N_t,\bar s_t),\qquad
a_t(k)=\theta^\top\phi_t(k).
$$

The score of OTHER is zero. The support factor restricts the state space to seen clusters and OTHER. For $k$ in this state space,

$$
q_t(k)=\Pr(Y_t=k\mid D_t)=
\frac{\exp(a_t(k))}{1+\sum_{j\in\mathcal C_t}\exp(a_t(j))}.
$$

The selected answer $\hat y_t$ is the highest-posterior observed cluster, with confidence $p_t=q_t(\hat y_t)$ and unseen-answer mass $u_t=q_t(\mathrm{OTHER})$. With no valid parsed candidate, the model uses $p_t=0$ and $u_t=1$.

For a training prefix the objective takes the negative log of the total posterior mass assigned to all correct observed clusters. If there are none, it uses the OTHER mass. It averages over prefixes and adds $\ell_2$ regularization with strength $10^{-3}$ on non-intercepts.

### 3.2 Correctness Transitions

For each training question, the selector used to construct its labels is fitted on the other half of training questions. Let $z_t$ be the correctness of the selected answer after $t$ responses. For each horizon $h\in\{1,2,4,8\}$ with $t+h\le16$, the targets are repair ($0\to1$), damage ($1\to0$) and stay (unchanged correctness).

Each horizon fits a multinomial logistic model on $x_t=(1,p_t,u_t,p_t^2,u_t^2,p_tu_t,\log t)$. The stay logit is fixed at zero, with 14 fitted coefficients per horizon. Training uses non-intercept ridge regularization and one intercept-only example per class. The selector is refitted on all training questions for evaluation. The expected accuracy gain is

$$
G_{t,h}=\widehat{\Pr}_h(\mathrm{repair}\mid x_t)-
        \widehat{\Pr}_h(\mathrm{damage}\mid x_t).
$$

### 3.3 Token-Aware Stopping

With consumed output tokens $C_t$ and mean training response cost $\mu$, the next-response cost estimate is $\hat c_t=(C_t+2\mu)/(t+2)$. The score is

$$
V_t=\max_{h\in\{1,2,4,8\}:\ t+h\le16} \frac{\mu G_{t,h}}{h\hat c_t}.
$$

Starting from two responses, stop with $\hat y_t$ if a valid candidate exists and $V_t<\lambda$. Otherwise consume one response and reevaluate, up to the 16-response cap. An empty final prefix is incorrect.

## 4. Experiments

### 4.1 Setup and Baselines

We evaluate Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct on mathematics, knowledge and code. Each model uses the following frozen cohorts. MBPP supplies the offline calibration cohort, policy training and dev threshold selection for HumanEval. [Llama 3][llama] · [Qwen2.5][qwen]

| Benchmark | Calibration | Train | Dev | Test |
|---|---:|---:|---:|---:|
| [MATH500][math] | 128 | 800 | 200 | 500 |
| [Omni-MATH][omni] | 128 | 800 | 200 | 999 |
| [OpenBookQA][openbook] | 80 | 320 | 160 | 500 |
| [MBPP sanitized][mbpp] | 30 | 90 | 43 | 257 |
| [HumanEval][human] | 30 | 90 | 43 | 164 |
| [TriviaQA, closed book][trivia] | 80 | 320 | 160 | 500 |

All methods replay the same 16 responses per question. Empty extractions consume output tokens and cast no vote. Cost includes the generated body and any output from both answer-extraction passes. Math answers use xVerify-3B-Ia, OpenBookQA uses normalized choice letters, TriviaQA uses normalized aliases, and the code benchmarks use unit tests. Accuracy measures the correctness of the single selected answer. [xVerify][xverify]

| Baseline | Stopping or budget control |
|---|---|
| SC@k | Fixed count $k=1,\ldots,16$ and plurality |
| ASC | Beta comparison of the top two answers across 20 confidence thresholds |
| ESC | First unanimous valid window, with sizes $2,3,4,5,6,8$ |
| ReASC-off | Reliability-weighted votes with a supervised calibration-cohort gate |
| ReASC-on | Reliability-weighted votes with a label-free evaluation-cohort gate |

ASC and ReASC share their threshold grid. The PGM sweeps 19 $\lambda$ values. For the accuracy-targeted operating point, select the lowest-cost policy whose accuracy on selection questions is within one percentage point of SC@16 or higher. If there is no such policy, select the highest accuracy and break ties by cost. HumanEval uses MBPP dev for selection. The remaining tasks use two-fold test cross-fitting so each evaluated question is excluded from its own threshold selection. Per-cell operating-point intervals use 10,000 paired question bootstrap replicates.

### 4.2 Frontier and Operating Points

A cell's frontier is the best test accuracy at or below each output-token budget, with a common SC@1 anchor. The frontier score averages its values at 60 evenly spaced budgets between the test costs of SC@2 and SC@16. Macro values weight each of the 12 model–benchmark combinations equally. The frontier describes the test-set tradeoff, and the selected operating points report separately tuned decisions.

| Method | Mean frontier | Operating-point accuracy | Output tokens (% of SC@16) |
|---|---:|---:|---:|
| SC@k | 62.63 | 62.34% | 39.86% |
| ASC | 62.15 | 62.60% | 37.59% |
| ESC | 61.86 | 62.85% | 49.69% |
| ReASC-off | 62.43 | 62.32% | 25.89% |
| ReASC-on | 62.54 | 62.76% | 33.36% |
| **EGSC** | **64.13** | 62.71% | **19.22%** |

EGSC leads the strongest single external method by **1.50 percentage points** and the strongest external method within each cell by **1.03 points** on average. It leads in 11 of 12 cells. ReASC-on leads by 0.62 points on Llama–OpenBookQA. At the accuracy-targeted operating point, EGSC's mean token share is about 26% lower than ReASC-off, with 0.39 points higher accuracy in the point estimates. Realized test accuracies vary even though the operating-point selection constraint is shared.

![Llama test frontiers](figures/frontier_llama.svg)

![Qwen test frontiers](figures/frontier_qwen.svg)

## 5. Ablation Study

When the candidate selector or features change, the relevant heads are refit on the corresponding out-of-fold prefixes. All variants share the frozen train and test banks and threshold-selection protocol. Frontier differences use EGSC as the reference. [Additional ablations](#appendix-b-additional-ablations)

| Variant | Frontier change (pp) | Output tokens (% of SC@16) |
|---|---:|---:|
| EGSC | 0.00 | 19.22% |
| Posterior threshold | −1.73 | 51.27% |
| Remove candidate vote count | −1.39 | 16.14% |
| Remove self-certainty | −1.07 | 25.24% |
| Plurality selector | −0.95 | 26.15% |

**Main effects.** The posterior-threshold replacement and removal of self-certainty reduce the frontier in all 12 cells. Removing candidate votes is particularly costly on Llama–MATH500 at −7.69 points. Removing self-certainty has its largest effect on Llama–HumanEval at −6.13 points. Ablation effects reflect both the altered feature or decision rule and its interaction with downstream fitting.

## 6. Limitations and Conclusion

The study measures output-token tradeoffs on frozen response banks for two backbones. Latency, parallel request scheduling and feature computation have separate costs. Cross-fitted points use labels from a different fold of the same dataset. The tested frontier is descriptive and the iterative architecture selection motivates an independent evaluation suite.

The strongest evidence supports gain-based stopping and the combination of candidate votes with self-certainty.

## Appendix A. Per-Cell Results and Threshold Curves

| Backbone | Dataset | EGSC frontier | Best external frontier | EGSC accuracy | EGSC token share |
|---|---|---:|---:|---:|---:|
| Llama | MATH500 | 59.87 | 57.62 | 59.40% | 24.40% |
| Llama | Omni-MATH | 16.72 | 16.11 | 15.32% | 17.38% |
| Llama | OpenBookQA | 85.30 | 85.92 | 83.80% | 19.55% |
| Llama | MBPP | 65.51 | 64.98 | 64.20% | 13.75% |
| Llama | HumanEval | 70.11 | 67.47 | 66.46% | 16.20% |
| Llama | TriviaQA | 61.77 | 60.37 | 60.80% | 12.51% |
| Qwen | MATH500 | 80.33 | 79.19 | 78.80% | 24.69% |
| Qwen | Omni-MATH | 32.91 | 32.53 | 32.83% | 37.25% |
| Qwen | OpenBookQA | 89.78 | 89.09 | 88.80% | 12.63% |
| Qwen | MBPP | 78.38 | 77.53 | 77.43% | 12.41% |
| Qwen | HumanEval | 82.56 | 80.34 | 79.88% | 26.48% |
| Qwen | TriviaQA | 46.31 | 46.06 | 44.80% | 13.34% |

[Threshold curves for Llama](figures/thresholds_llama.svg) · [Threshold curves for Qwen](figures/thresholds_qwen.svg)

## Appendix B. Additional Ablations

| Variant | Frontier change (pp) | Output tokens (% of SC@16) |
|---|---:|---:|
| EGSC | 0.00 | 19.22% |
| Drop valid response count | −0.21 | 19.93% |
| Ridge gain, same selector | −0.16 | 19.57% |
| Drop explicit OTHER input | −0.15 | 19.30% |
| Use repair probability only | −0.13 | 19.24% |
| Fit without OTHER state | −0.12 | 23.61% |
| Normalize by response count | −0.12 | 22.44% |
| Condition on seen answers | −0.07 | 19.99% |
| One-response horizon | −0.06 | 19.45% |

![All twelve frontier ablations](figures/ablation.svg)

**Same-selector transition control.** With the same inputs and horizons, directly regressing the change in correctness gives a comparison for separately estimating repair and damage. EGSC raises the frontier point estimate by 0.16 points and reduces output-token share by 0.35 points of SC@16, about 1.8% relative. The 95% paired bootstrap intervals with fixed policies and thresholds are [−0.05, +0.40] points for frontier, [−0.14, +0.36] for accuracy, and [−0.66, −0.06] for token share. The 4,000 replicates share question indices across both backbones and methods within each benchmark. The repair-only variant keeps the trained event head and uses only the repair probability in the stopping score.

**Cost, unseen mass and horizons.** Token share increases when we normalize by response count or fit without the OTHER state. Dropping the explicit OTHER input retains marginal confidence $p_t$. Conditioning on seen answers also divides it by $1-u_t$. Fitting without OTHER trains the conditional selector on prefixes containing an observed correct candidate and refits the continuation model. A single horizon gives 64.07 frontier at 19.45% of SC@16. The earlier diversity-bearing selector gives 64.04 frontier and informed feature selection on this suite.

## Appendix C. Implementation Details

| Setting | Llama-3.1-8B-Instruct | Qwen2.5-7B-Instruct |
|---|---:|---:|
| Temperature | 0.6 | 0.7 |
| Top-$p$ | 0.9 | 0.8 |
| Top-$k$ | Disabled | 20 |
| Repetition penalty | 1.0 | 1.05 |

Generation caps are 1,024 tokens for MATH500, 2,048 for Omni-MATH, 256 for OpenBookQA, 384 for MBPP and HumanEval, and 128 for TriviaQA. The code and knowledge tasks use deterministic parsing. For responses that use the two generated extraction passes, each pass has a 128-token cap.

For a token with $K$ retained candidate log-probabilities $\ell_j$, the statistic is $-\log K-K^{-1}\sum_j\ell_j$. The response's self-certainty input averages the lowest decile of stride-one window means over windows of up to 128 tokens. The PGM standardizes the response statistic over valid training responses. Selector and threshold cross-fitting use seed 20261117.

## References and Run Artifacts

[Full BibTeX](references.bib) · [Final result cells](../results/final/cells/) · [Frontier and operating points](../results/final/summary.csv) · [Ablation data](../results/final/ablation.csv)

[sc]: https://arxiv.org/abs/2203.11171
[asc]: https://aclanthology.org/2023.emnlp-main.761/
[esc]: https://openreview.net/forum?id=ndR8Ytrzhh
[reasc]: https://aclanthology.org/2026.findings-acl.1085/
[certainty]: https://arxiv.org/abs/2502.18581
[dsc]: https://aclanthology.org/2025.findings-naacl.383/
[case]: https://aclanthology.org/2026.findings-emnlp.1983/
[seersc]: https://aclanthology.org/2026.findings-acl.2120/
[metareasoning]: https://doi.org/10.1016/0004-3702(91)90015-C
[llama]: https://arxiv.org/abs/2407.21783
[qwen]: https://arxiv.org/abs/2412.15115
[math]: https://github.com/openai/prm800k#math-splits
[omni]: https://arxiv.org/abs/2410.07985
[openbook]: https://aclanthology.org/D18-1260/
[mbpp]: https://arxiv.org/abs/2108.07732
[human]: https://arxiv.org/abs/2107.03374
[trivia]: https://aclanthology.org/P17-1147/
[xverify]: https://arxiv.org/abs/2504.10481
