"""Candidate-trajectory features and repair/damage heads for M2 stopping."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from pgm_asc.v2 import SLOTS, cluster_pgm


M2 = "M2_cluster_gain"
M3 = "M3_cluster_transition"


def trajectory_features(arrays, chosen):
    """Changes in vote share over the last two responses, aligned by candidate slot."""
    slots = np.arange(SLOTS)
    memberships = (arrays["ids"][..., None] == slots) & arrays["valid"][..., None]
    counts = memberships.cumsum(axis=1)
    positions = np.arange(counts.shape[1])
    lag = np.maximum(positions - 2, 0)
    shares = counts / (positions[None, :, None] + 1)
    past_seen = counts[:, lag] > 0
    leader = chosen[:, lag]
    delta = shares - shares[:, lag]
    leader_delta = np.take_along_axis(delta, np.maximum(leader, 0)[..., None], axis=2)[..., 0]
    leader_delta = np.where(leader >= 0, leader_delta, 0.)
    entrant_share = (shares * ~past_seen).sum(axis=2)
    rival = past_seen & (slots != leader[..., None]) & (leader[..., None] >= 0)
    rival_gain = np.maximum(np.where(rival, delta, 0.).max(axis=2), 0.)
    return np.stack([leader_delta, entrant_share, rival_gain], axis=2)


def transition_scores(x, weights):
    """Class scores in damage, stay, repair order, with stay as the reference."""
    fitted_scores = x @ weights.T
    return np.stack((fitted_scores[..., 0], np.zeros(x.shape[:-1]), fitted_scores[..., 1]), axis=-1)


def fit_transition(x, target):
    """Fit a regularized multinomial head with intercept-only smoothing for rare events."""
    # Include one intercept-only observation per class, including when a class is absent.
    prior = np.zeros((3, x.shape[1]))
    prior[:, 0] = 1.
    x = np.concatenate((x, prior))
    target = np.concatenate((target, np.arange(3)))
    rows = np.arange(len(x))

    def objective(flat):
        weights = flat.reshape(2, x.shape[1])
        scores = transition_scores(x, weights)
        log_probs = scores - logsumexp(scores, axis=1, keepdims=True)
        residual = np.exp(log_probs)
        residual[rows, target] -= 1.
        penalty = weights.copy()
        penalty[:, 0] = 0.
        ridge = cluster_pgm.RIDGE
        loss = -log_probs[rows, target].mean() + .5 * ridge * np.sum(penalty ** 2)
        gradient = residual[:, (0, 2)].T @ x / len(x) + ridge * penalty
        return loss, gradient.ravel()

    fit = minimize(objective, np.zeros(2 * x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Transition head fit failed: {fit.message}")
    return fit.x.reshape(2, x.shape[1])


def fit_transition_gain(features, hit):
    """Fit one damage/stay/repair head per feasible forecast horizon."""
    hit = hit.astype(int)
    return np.stack([
        fit_transition(features[:, :-h].reshape(-1, features.shape[-1]), (hit[:, h:] - hit[:, :-h] + 1).ravel())
        for h in cluster_pgm.HORIZONS
    ])


def forecast_transitions(features, weights):
    return {h: softmax(transition_scores(features[:, :-h], weight), axis=-1)
            for h, weight in zip(cluster_pgm.HORIZONS, weights)}
