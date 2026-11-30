"""Value of sampling more, from the model's own posterior predictive (Monte Carlo).

At prefix t the expected accuracy of answering now is A_t = P(c = answer_t | D_t), where answer_t is the plurality
answer (ties broken by the posterior) or, for decision = "map", the posterior argmax. Draw (c, q) from the joint
posterior, simulate h further answers from the generative model (no copies, confidences unobserved), update the
posterior exactly with the count likelihood, and average the new maximum: E[A_{t+h} | D_t]. The stopping statistic is
the best expected accuracy gain per extra sample, VOI_t = max_h (E[A_{t+h}] - A_t) / h over a few horizons h.
A generative model is what makes this computable: count-based rules (ASC, ESC, ReASC) have no predictive distribution.

Future label layout per state: slots 0..15 (observed candidates), 16 = the correct answer if it is still unseen,
17..31 = new wrong answers, 32 = OTHER (correct answer still unseen at t + h).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit, gammaln, logit, logsumexp

from pgm_asc.v2 import CONFIG, OTHER, SLOTS
from pgm_asc.v2.model import Spec, candidate_mask, grid_for, log_theta, relative_evidence

N_LABELS = 33
NEWC, OTHER_F = 16, 32


def calibrate_accuracy(p, calibration):
    if calibration is None:
        return p
    intercept, slope = calibration
    calibrated = expit(intercept + slope * logit(np.clip(p, 1e-7, 1 - 1e-7)))
    return np.where(p > 0, calibrated, 0.)


def _count_ll(n, total, lq, l1q, lt, lgt, log_eps, crp, *, blanks=0, log_alpha_rising=None):
    """log P(counts | c = label, q) for every label (count model), shape [..., labels, G]; ``n`` [..., labels]."""
    nc = n[..., None]
    rest = total[..., None, None] - nc
    base = nc * lq + (rest + np.asarray(blanks)[..., None, None]) * l1q
    if not crp:
        return base + rest * log_eps
    # log Gamma(theta + m) - log Gamma(theta) from a table over m = 0..32
    rising = np.take(lgt, np.rint(rest[..., 0]).astype(int), axis=0)          # [..., labels, G]
    if log_alpha_rising is not None:
        terms = log_alpha_rising[n.astype(int)]
        return base + terms.sum(axis=-2, keepdims=True) - terms - rising
    k = (n > 0).sum(-1)[..., None, None] - (nc > 0)
    sl = np.where(n > 0, gammaln(np.maximum(n, 1)), 0.).sum(-1)[..., None, None] - np.where(nc > 0, gammaln(np.maximum(nc, 1)), 0.)
    return base + k * lt + sl - rising


def state_values(post, joint, allowed, chosen, counts0, total0, t, cap, lq, l1q, q, lt, theta, lgt, log_eps, spec, rng, sims, horizons,
                 *, blank_rate=0., blank_rng=None, n_choices=None, log_alpha_rising=None, marks=None, calibration=None):
    """VOI at one prefix: max_h (E[A_{t+h}] - A_t) / h, A = posterior probability that the answer we would give is correct."""
    crp = spec.wrong in ("crp", "finite")
    a_t = calibrate_accuracy(post[chosen], calibration) if chosen >= 0 else 0.
    hyp_ok = np.flatnonzero(allowed)
    if not len(hyp_ok):
        return 1.
    flat = (joint[hyp_ok] - joint[hyp_ok].max()).ravel()
    p = np.exp(flat)
    p /= p.sum()
    draw = rng.choice(len(p), size=sims, p=p)
    g_s = draw % joint.shape[1]
    h_s = hyp_ok[draw // joint.shape[1]]
    c_s = np.where(h_s == OTHER, NEWC, h_s)
    q_s, th_s = q[g_s], theta[g_s]
    counts = np.zeros((sims, N_LABELS))
    counts[:, :SLOTS] = counts0
    nxt = np.full(sims, 17)
    rows = np.arange(sims)
    base = np.empty((N_LABELS, joint.shape[1]))
    base[:SLOTS] = joint[:SLOTS]
    base[SLOTS:] = joint[OTHER]
    if n_choices is not None:
        unseen0 = n_choices - np.count_nonzero(counts0)
        if unseen0:
            base[SLOTS:] -= np.log(unseen0)
        alpha = th_s / (n_choices - 1)
    ll0 = _count_ll(counts[:1], np.array([total0]), lq, l1q, lt, lgt, log_eps, crp,
                    log_alpha_rising=log_alpha_rising)[0]  # [labels, G]
    if marks is not None:
        sums0, effect, mark_rng = marks
        sums = np.zeros_like(counts)
        sums[:, :SLOTS] = sums0
        ev0 = relative_evidence(counts[0], sums[0], effect)
        if total0 == 0:
            return 1.  # no observed candidate can stop here
        question_mean = (sums0.sum() - effect * counts[rows, c_s]) / total0
        question_mean += mark_rng.normal(size=sims) / np.sqrt(total0)
    hmax = cap - t
    checkpoints = sorted({h for h in horizons if h < hmax} | {hmax})
    best = 0.
    blanks = np.zeros(sims, dtype=int)
    for step in range(1, hmax + 1):
        correct = rng.random(sims) < q_s
        blank = (~correct & (blank_rng.random(sims) < blank_rate)) if blank_rate else np.zeros(sims, dtype=bool)
        blanks += blank
        wrong = counts.copy()
        wrong[rows, c_s] = 0
        wrong[:, OTHER_F] = 0
        m = wrong.sum(1)
        if n_choices is not None:
            observed_wrong = (wrong > 0).sum(1)
            p_new = (n_choices - 1 - observed_wrong) * alpha / (m + th_s)
            wrong += (wrong > 0) * alpha[:, None]
        elif crp:
            p_new = th_s / (m + th_s)
        else:
            p_new = np.clip(1 - (wrong > 0).sum(1) * np.exp(log_eps), 0, 1)
        new = rng.random(sims) < p_new
        old_mass = wrong.sum(1) if n_choices is not None else m
        cum = np.cumsum(wrong, 1) / np.where(old_mass > 0, old_mass, 1.)[:, None]
        old = (rng.random(sims)[:, None] < cum).argmax(1)
        label = np.where(correct, c_s, np.where(new | (m == 0), nxt, old))
        nxt = nxt + (~correct & ~blank & (new | (m == 0)))
        counts[rows, np.minimum(label, OTHER_F - 1)] += ~blank
        if marks is not None:
            response_mark = question_mean + effect * correct + mark_rng.normal(size=sims)
            sums[rows, np.minimum(label, OTHER_F - 1)] += response_mark * ~blank
        if step in checkpoints:
            ll = _count_ll(counts, total0 + step - blanks, lq, l1q, lt, lgt, log_eps, crp,
                           blanks=blanks, log_alpha_rising=log_alpha_rising)  # [S, labels, G]
            logp = logsumexp(base + ll - ll0, axis=-1)                                           # [S, labels]
            if marks is not None:
                logp += relative_evidence(counts, sums, effect) - ev0
            ok = counts > 0                      # observed candidates (all valid: counts only count valid answers)
            ok[:, OTHER_F] = spec.other
            if n_choices is not None:
                unseen = n_choices - ok[:, :OTHER_F].sum(1)
                ok[:, OTHER_F] &= unseen > 0
                logp[:, OTHER_F] += np.log(np.maximum(unseen, 1))
            logp = np.where(ok, logp, -np.inf)
            logp -= logsumexp(logp, axis=1, keepdims=True)
            pick = candidate_mask(counts[:, :OTHER_F], ok[:, :OTHER_F], spec.decision)
            cand = np.where(pick, logp[:, :OTHER_F], -np.inf)
            a_h = calibrate_accuracy(np.exp(cand.max(1)), calibration).mean()
            best = max(best, (a_h - a_t) / step)
    return best


def voi(params: dict, spec: Spec, arrays: dict, posterior, key: str = "", *, blank_rate=0., evidence=None,
        calibration=None) -> np.ndarray:
    """VOI for every question and prefix t = 1..15: [Q,15] (prefix 16 is the cap)."""
    cfg, cap = CONFIG["voi"], CONFIG["stopping"]["cap"]
    grid = grid_for(params, spec)
    lq, l1q, q = grid.lq.numpy(), grid.l1q.numpy(), grid.q.numpy()
    if spec.wrong in ("crp", "finite"):
        lt = log_theta(params, spec, grid).detach().numpy()
        theta = np.exp(lt)
        lgt = gammaln(theta[None, :] + np.arange(N_LABELS)[:, None]) - gammaln(theta)[None, :]
        log_eps = 0.
    else:
        lt = theta = np.zeros_like(q)
        lgt = None
        log_eps = float(torch.nn.functional.logsigmoid(params["eps_logit"]))
    ids, valid = arrays["ids"].astype(int), arrays["valid"]
    choice_counts = arrays["n_choices"] if spec.wrong == "finite" else None
    alpha_rising = {}
    if choice_counts is not None:
        for k in np.unique(choice_counts):
            alpha = theta / (k - 1)
            alpha_rising[k] = gammaln(alpha[None, :] + np.arange(N_LABELS)[:, None]) - gammaln(alpha)[None, :]
    out = np.zeros((len(ids), cap - 1))
    for i in range(len(ids)):
        rng = np.random.default_rng([cfg["seed"], i, sum(map(ord, key))])
        blank_rng = np.random.default_rng([cfg["seed"], i, sum(map(ord, key)), 1]) if blank_rate else None
        mark_rng = np.random.default_rng([cfg["seed"], i, sum(map(ord, key)), 2]) if evidence is not None else None
        k = choice_counts[i] if choice_counts is not None else None
        counts = np.zeros(SLOTS)
        sums = np.zeros(SLOTS)
        for t in range(1, cap):
            if valid[i, t - 1]:
                label = ids[i, t - 1]
                counts[label] += 1
                if evidence is not None:
                    sums[label] += evidence[0][i, t - 1]
            out[i, t - 1] = state_values(posterior.post[i, t - 1], posterior.joint[i, t - 1], posterior.allowed[i, t - 1],
                                         int(posterior.chosen[i, t - 1]),
                                         counts, counts.sum(), t, cap, lq, l1q, q, lt, theta, lgt, log_eps, spec, rng,
                                         cfg["simulations"], cfg["horizons"], blank_rate=blank_rate, blank_rng=blank_rng,
                                         n_choices=k, log_alpha_rising=alpha_rising.get(k),
                                         marks=(sums, evidence[1], mark_rng) if evidence is not None else None,
                                         calibration=calibration)
    return out
