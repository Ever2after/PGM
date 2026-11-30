"""Answer selection and stopping recipes for the answer-cluster PGM."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache, partial

import numpy as np

from pgm_asc.v2 import OTHER, SLOTS, cluster_pgm as P, cluster_transitions as T
from pgm_asc.v2.model import Spec
from pgm_asc.v2.run import SPLITS, arm_family


FINAL = "M2_transition_no_diversity"
RIDGE_CONTROL = "ridge_gain"
CONFIDENCE = "M2_cluster"
DIVERSITY = ("log_cluster_diversity",)


@dataclass(frozen=True)
class Policy:
    omit: tuple[str, ...] = ()
    selector: str = "posterior"
    stop: str = "transition"
    inputs: str = "all"
    trajectory: bool = False
    horizons: tuple[int, ...] = P.HORIZONS
    token_cost: bool = True
    subtract_damage: bool = True


FINAL_POLICY = Policy(omit=DIVERSITY)
HISTORY = {
    CONFIDENCE: Policy(stop="confidence"),
    T.M2: Policy(stop="ridge"),
    "M2_trajectory": Policy(stop="ridge", trajectory=True),
    "M2_transition": Policy(),
    T.M3: Policy(trajectory=True),
}
ABLATIONS = {
    "no_certainty": replace(FINAL_POLICY, omit=DIVERSITY + ("cluster_mean_certainty", "prefix_mean_certainty")),
    "no_vote_count": replace(FINAL_POLICY, omit=DIVERSITY + ("log_cluster_count",)),
    "plurality": replace(FINAL_POLICY, selector="plurality"),
    "no_other_input": replace(FINAL_POLICY, inputs="no_other"),
    "seen_only": replace(FINAL_POLICY, inputs="seen_only"),
    "no_other_state": replace(FINAL_POLICY, selector="conditional", inputs="no_other"),
    RIDGE_CONTROL: replace(FINAL_POLICY, stop="ridge"),
    "repair_only": replace(FINAL_POLICY, subtract_damage=False),
    "one_step": replace(FINAL_POLICY, horizons=(1,)),
    "per_response": replace(FINAL_POLICY, token_cost=False),
    "confidence_only": replace(FINAL_POLICY, stop="confidence"),
    "no_valid_count": replace(FINAL_POLICY, omit=DIVERSITY + ("log_valid_count",)),
}


def plurality_trace(model, arrays):
    post = P.posterior(model, arrays)
    membership = (arrays["ids"][..., None] == np.arange(SLOTS)) & arrays["valid"][..., None]
    votes = membership.cumsum(axis=1)
    winner = votes.argmax(axis=2)
    valid = votes.max(axis=2) > 0
    confidence = np.take_along_axis(post[..., :SLOTS], winner[..., None], axis=2)[..., 0]
    return {"chosen": np.where(valid, winner, -1), "confidence": np.where(valid, confidence, 0.),
            "other": post[..., OTHER]}


def gain_features(prefix, arrays, inputs, trajectory):
    if inputs == "seen_only":
        confidence = prefix["confidence"]
        mass = np.maximum(1. - prefix["other"], confidence)
        confidence = np.divide(confidence, mass, out=np.zeros_like(confidence), where=mass > 0.)
        prefix = {**prefix, "confidence": confidence}
    design = P.gain_features(prefix)
    if inputs != "all":
        design = design[..., [0, 1, 3, 6]]
    if trajectory:
        design = np.concatenate([design, T.trajectory_features(arrays, prefix["chosen"])], axis=2)
    return design


def evaluate(data, policies):
    """Fit shared selectors on train, fit heads on out-of-fold choices, and replay dev/test."""
    train = data["train"]
    mean_tokens = float(train["tokens"].mean())

    @cache
    def traces(omit, selector):
        fitter = partial(P.fit, omit=omit, conditional_on_seen=selector == "conditional")
        tracer = plurality_trace if selector == "plurality" else P.trace
        model, summary = fitter(train)
        oof = P.out_of_fold(train, trace_fn=tracer, fit_fn=fitter)
        return oof, {split: tracer(model, data[split]) for split in SPLITS}, summary

    @cache
    def head(omit, selector, inputs, trajectory, stop):
        oof, _, _ = traces(omit, selector)
        design = gain_features(oof, train, inputs, trajectory)
        hit = P.correct_choices(oof, train)
        return T.fit_transition_gain(design, hit) if stop == "transition" else P.fit_ridge_gain(design, hit)

    families = {split: {} for split in SPLITS}
    fitted = {}
    for method, policy in policies.items():
        _, prefixes, selector_fit = traces(policy.omit, policy.selector)
        fitted[method] = {"selector": selector_fit, "stop": policy.stop}
        if policy.stop == "confidence":
            for split, prefix in prefixes.items():
                families[split][method] = arm_family(prefix, Spec(stop="confidence", other=False))
            continue

        weights = head(policy.omit, policy.selector, policy.inputs, policy.trajectory, policy.stop)
        fitted[method].update(horizons=policy.horizons, train_mean_tokens=mean_tokens,
                              weights=[weights[P.HORIZONS.index(h)].tolist() for h in policy.horizons])
        for split, prefix in prefixes.items():
            arrays = data[split]
            design = gain_features(prefix, arrays, policy.inputs, policy.trajectory)
            if policy.stop == "transition":
                events = T.forecast_transitions(design, weights)
                gains = {h: events[h][..., 2] - events[h][..., 0] if policy.subtract_damage else events[h][..., 2]
                         for h in policy.horizons}
            else:
                gains = {h: design[:, :-h] @ weights[P.HORIZONS.index(h)] for h in policy.horizons}
            value = P.cost_adjusted_value(gains, arrays["tokens"], mean_tokens, token_cost=policy.token_cost)
            families[split][method] = arm_family({**prefix, "voi": value}, Spec(stop="voi"))
    return families, fitted
