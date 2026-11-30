"""Conditional PGM over observed answer clusters and an unobserved answer.

Each observed cluster gets a linear log-factor given the response prefix.
An exactly-one constraint couples all clusters and the unobserved state, whose
log-factor is fixed at zero. Fit the conditional likelihood of the set of
accepted candidates (or the unobserved state when that set is empty).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from pgm_asc.v2 import OTHER, SLOTS
from pgm_asc.v2.data import X_NAMES

FEATURES = (
    "intercept", "log_cluster_count", "cluster_mean_certainty", "log_valid_count",
    "log_cluster_diversity", "prefix_mean_certainty",
)
CERTAINTY = X_NAMES.index("bottom10_confidence")
RIDGE = 0.001
HORIZONS = (1, 2, 4, 8)
COST_PRIOR_WEIGHT = 2


@dataclass(frozen=True)
class ClusterPGM:
    weights: np.ndarray
    certainty_mean: float
    certainty_scale: float
    conditional_on_seen: bool = False


def prefix_factors(arrays, mean, scale):
    """Design matrix and allowed states at each prefix using consumed responses only."""
    valid = arrays["valid"]
    certainty = np.where(valid, (arrays["x"][..., CERTAINTY] - mean) / scale, 0.)
    membership = valid[..., None] & (arrays["ids"][..., None] == np.arange(SLOTS))
    counts = membership.cumsum(axis=1)
    seen = counts > 0
    total = valid.cumsum(axis=1)
    cluster_mean = (membership * certainty[..., None]).cumsum(axis=1) / np.maximum(counts, 1)
    prefix_mean = certainty.cumsum(axis=1) / np.maximum(total, 1)

    features = np.zeros((*counts.shape[:2], SLOTS + 1, len(FEATURES)))
    features[..., :SLOTS, 0] = 1.
    features[..., :SLOTS, 1] = np.log(np.maximum(counts, 1))
    features[..., :SLOTS, 2] = cluster_mean
    features[..., :SLOTS, 3] = np.log(np.maximum(total, 1))[..., None]
    features[..., :SLOTS, 4] = np.log(np.maximum(seen.sum(axis=2), 1))[..., None]
    features[..., :SLOTS, 5] = prefix_mean[..., None]
    allowed = np.concatenate([seen, np.ones((*seen.shape[:2], 1), dtype=bool)], axis=2)
    return features, allowed


def fit(train, *, omit=(), conditional_on_seen=False):
    """Fit on train prefixes, summing the likelihood of equivalent accepted answers."""
    certainty = train["x"][..., CERTAINTY][train["valid"]].astype(float)
    mean, scale = (float(certainty.mean()), max(float(certainty.std()), 1e-6)) if certainty.size else (0., 1.)
    features, allowed = prefix_factors(train, mean, scale)
    if set(omit) - set(FEATURES[1:]):
        raise ValueError("Only non-intercept candidate features can be omitted")
    active = np.array([name not in omit for name in FEATURES])
    if omit:
        features = features[..., active]
    accepted = allowed.copy()
    accepted[..., :SLOTS] &= train["correct"][:, None, :]
    accepted[..., OTHER] = ~accepted[..., :SLOTS].any(axis=2)
    if conditional_on_seen:
        # The conditional likelihood is defined only when a correct candidate was seen.
        eligible = ~accepted[..., OTHER]
        if not eligible.any():
            raise ValueError("Conditional fitting requires prefixes with an observed correct answer")
        allowed[..., OTHER] = False
        features, allowed, accepted = (a[eligible][:, None] for a in (features, allowed, accepted))
    n_prefixes = accepted.shape[0] * accepted.shape[1]

    def objective(weights):
        scores = np.where(allowed, np.einsum("...f,f->...", features, weights), -np.inf)
        target = np.where(accepted, scores, -np.inf)
        log_z = logsumexp(scores, axis=2, keepdims=True)
        log_target = logsumexp(target, axis=2, keepdims=True)
        residual = np.exp(scores - log_z) - np.exp(target - log_target)
        gradient = np.einsum("ijk,ijkf->f", residual, features) / n_prefixes
        penalty = weights.copy()
        penalty[0] = 0.
        return (float((log_z - log_target).mean() + RIDGE * (penalty @ penalty) / 2),
                gradient + RIDGE * penalty)

    initial = np.zeros(active.sum())
    fitted = minimize(objective, initial, jac=True, method="L-BFGS-B")
    if not fitted.success:
        raise RuntimeError(f"Cluster PGM fit failed: {fitted.message}")
    weights = np.zeros(len(FEATURES))
    weights[active] = fitted.x
    model = ClusterPGM(weights, mean, scale, conditional_on_seen)
    return model, {"weights": dict(zip(FEATURES, weights.tolist())), "certainty_mean": mean,
                   "certainty_scale": scale, "train_penalized_nll_per_prefix": float(fitted.fun),
                   "train_nll_at_zero_weights": objective(initial)[0], "ridge": RIDGE}


def posterior(model, arrays):
    features, allowed = prefix_factors(arrays, model.certainty_mean, model.certainty_scale)
    if model.conditional_on_seen:
        # On an empty prefix the fallback state preserves normalization and emits no answer.
        allowed[..., OTHER] = ~allowed[..., :SLOTS].any(axis=2)
    scores = np.where(allowed, np.einsum("...f,f->...", features, model.weights), -np.inf)
    return np.exp(scores - logsumexp(scores, axis=2, keepdims=True))


def trace(model, arrays):
    post = posterior(model, arrays)
    seen = post[..., :SLOTS]
    confidence = seen.max(axis=2)
    chosen = np.where(confidence > 0., seen.argmax(axis=2), -1)
    return {"chosen": chosen, "confidence": confidence, "other": post[..., OTHER]}


def gain_features(prefix):
    confidence, other = prefix["confidence"], prefix["other"]
    length = np.broadcast_to(np.log(np.arange(1, confidence.shape[1] + 1)), confidence.shape)
    return np.stack([np.ones_like(confidence), confidence, other, confidence ** 2,
                     other ** 2, confidence * other, length], axis=2)


def out_of_fold(train, trace_fn=trace, *, fit_fn=fit):
    """Build training traces with each question excluded from its selector fit."""
    folds = np.random.default_rng(20261117).permutation(len(train["valid"])) % 2
    keys = ("ids", "valid", "x", "correct")
    prefix = None
    for fold in range(2):
        held = folds == fold
        model, _ = fit_fn({key: train[key][~held] for key in keys})
        values = trace_fn(model, {key: train[key][held] for key in keys})
        if prefix is None:
            prefix = {key: np.empty((len(folds), *value.shape[1:]), dtype=value.dtype)
                      for key, value in values.items()}
        for key in prefix:
            prefix[key][held] = values[key]
    return prefix


def correct_choices(prefix, arrays):
    chosen = prefix["chosen"]
    return (chosen >= 0) & np.take_along_axis(arrays["correct"], np.maximum(chosen, 0), axis=1)


def fit_ridge_gain(features, hit):
    hit = hit.astype(float)
    weights = []
    for horizon in HORIZONS:
        x = features[:, :-horizon].reshape(-1, features.shape[2])
        improvement = (hit[:, horizon:] - hit[:, :-horizon]).ravel()
        ridge = np.eye(x.shape[1]) * RIDGE
        ridge[0, 0] = 0.
        weights.append(np.linalg.solve(x.T @ x / len(x) + ridge, x.T @ improvement / len(x)))
    return np.stack(weights)


def cost_adjusted_value(gains, tokens, mean_tokens, *, token_cost=True):
    """Normalize each horizon's gain by estimated extra output tokens."""
    if token_cost:
        steps = np.arange(1, tokens.shape[1] + 1)
        cost = (tokens.cumsum(axis=1) + COST_PRIOR_WEIGHT * mean_tokens) / (steps + COST_PRIOR_WEIGHT)
    best = np.full(tokens.shape, -np.inf)
    for horizon, raw_gain in gains.items():
        gain = raw_gain * (mean_tokens / (horizon * cost[:, :-horizon])) if token_cost else raw_gain / horizon
        np.maximum(best[:, :-horizon], gain, out=best[:, :-horizon])
    return best[:, :-1]
