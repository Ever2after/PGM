# Final answer-cluster PGM

The final model has a conditional posterior over all valid answer clusters observed in a response prefix and an `OTHER` state for an unseen correct answer. It selects the observed cluster with the highest posterior and uses the probabilities of that cluster and `OTHER` to predict the value of another response.

## Candidate posterior

For each observed cluster, a log-linear score uses an intercept, the log of the cluster's votes, the cluster's mean self-certainty, the log of the total valid responses and the valid prefix's mean self-certainty. The self-certainty input is the saved bottom-10% statistic standardized over valid responses in train. The `OTHER` score is fixed at zero. A softmax normalizes across the observed clusters and `OTHER`. Unseen clusters are masked. A prefix with no valid answer can only assign mass to `OTHER`.

On train, the likelihood sums the posterior of all observed correct clusters. When no correct cluster has appeared, it uses the `OTHER` probability. The regularizer is ridge with coefficient 0.001, excluding the intercept. Candidate diversity is omitted in the final recipe.

## Expected gain from additional responses

For each training question and prefix of length $t$, the candidate is selected by a PGM fitted on the other fold. The same selector is applied at $t+h$ for each feasible $h\in\{1,2,4,8\}$. The pair of correctness labels gives a transition event.

| Event | At $t$ | At $t+h$ |
|---|---|---|
| Repair | Wrong | Correct |
| Damage | Correct | Wrong |
| Stay | Correct or wrong | Same correctness |

Each horizon has a regularized multinomial logit with features $[1,p,u,p^2,u^2,pu,\log t]$, where $p$ is the selected answer's posterior and $u$ is the `OTHER` probability. The stay logit is zero. The other two logits learn the damage and repair probabilities. The loss includes one intercept-only observation for each event class. The expected accuracy gain is $G_h=P(\text{repair})-P(\text{damage})$.

## Stopping rule

Let $C_t$ be cumulative output tokens at prefix $t$, and let $\mu$ be the mean output tokens per training response. The estimated cost of the next response is $\hat c_t=(C_t+2\mu)/(t+2)$. The policy uses

$$
V_t=\max_{h\in\{1,2,4,8\}:\,t+h\leq16}
\frac{\mu G_h}{h\hat c_t}.
$$

It stops when $V_t<\lambda$ and an answer is available, starting at two responses. Otherwise it consumes one more response and reevaluates. The policy ends at 16 responses. Output tokens include the generated body and both answer-extraction outputs.

## Earlier methods

| Method | Answer selection | Stopping |
|---|---|---|
| v1 | Learned partition-mixture model | Confidence |
| M1 | Plurality of parsed answers | Simulated value of more samples using an explicit wrong-answer process |
| M2 | Conditional cluster PGM with diversity | Ridge regression on correctness change |
| Earlier M2 + transition | Conditional cluster PGM with diversity | Repair and damage probabilities |
| M3 | Conditional cluster PGM with diversity | Transition probabilities with candidate vote trajectories |
| Final M2 + transition | Conditional cluster PGM with diversity omitted | Repair and damage probabilities with output-token cost |

The earlier M1 graph and its CRP, difficulty prior and simulation details are in the [historical M1 method](v2/METHOD.md). The v1 implementation is in the [partition-mixture report](v1/README.md).
