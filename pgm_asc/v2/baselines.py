"""Baseline threshold families on the compact arrays (same semantics as ``pgm_asc.baselines``, the v1 replication).

Each family maps a threshold to one stopping index and chosen candidate per question:
SC@k (fixed k), ASC (Beta top-two confidence >= beta), ESC (first unanimous window of w), ReASC offline/online
(self-certainty-weighted ASC with the single-response gate). Defaults: SC16, ASC .95, ESC w=4, ReASC .95.
"""
from __future__ import annotations

import numpy as np

from pgm_asc.baselines import offline_calibrate, online_calibrate, trace
from pgm_asc.v2 import CONFIG

BOTTOM10, LOWEST = 0, 1
DEFAULTS = {"sc": 16, "asc": .95, "esc": 4, "reasc_offline": .95, "reasc_online": .95}


def majority(ids, end, valid=None):
    votes = ids[:end] if valid is None else ids[:end][valid[:end]]
    return int(np.bincount(votes).argmax()) if len(votes) else int(ids[0])


def sc_family(arrays, valid_only=False):
    ids = arrays["ids"].astype(int)
    masks = arrays["valid"] if valid_only else [None] * len(ids)
    return {k: (np.full(len(ids), k - 1), np.array([majority(r, k, mask) for r, mask in zip(ids, masks)]))
            for k in range(1, 17)}


def esc_family(arrays, valid_only=False):
    ids = arrays["ids"].astype(int)
    masks = arrays["valid"] if valid_only else [None] * len(ids)
    out = {}
    for w in CONFIG["esc_windows"]:
        stop, chosen = [], []
        for r, mask in zip(ids, masks):
            end = len(r)
            for start in range(0, len(r), w):
                if (mask is None or mask[start:start + w].all()) and len(set(r[start:start + w])) == 1:
                    end = min(len(r), start + w)
                    break
            stop.append(end - 1)
            chosen.append(majority(r, end, mask))
        out[w] = (np.array(stop), np.array(chosen))
    return out


def calibrations(data: dict, split: str) -> dict:
    cal = data["calibration"]
    offline = offline_calibrate(cal["x"][:, 0, LOWEST], cal["raw_correct"][:, 0])
    online = online_calibrate(data[split]["x"][:, 0, BOTTOM10])
    return {"reasc_offline": offline, "reasc_online": online}


def beta_family(arrays, method, calibration=None, valid_only=False):
    ids = arrays["ids"].astype(int)
    scores = arrays["x"][..., BOTTOM10].astype(np.float64)
    kind = "asc" if method == "asc" else "reasc"
    masks = arrays["valid"] if valid_only else [None] * len(ids)
    traces = [trace(list(r), list(s), kind, calibration, mask) for r, s, mask in zip(ids, scores, masks)]
    conf = np.stack([h["confidence"] for h in traces])
    chosen = np.stack([h["chosen"] for h in traces])
    can_stop = np.stack([h["can_stop"] for h in traces])
    out = {}
    for beta in CONFIG["gammas"]:
        hit = (conf >= beta) & can_stop
        stop = np.where(hit.any(1), hit.argmax(1), ids.shape[1] - 1)
        out[beta] = (stop, chosen[np.arange(len(ids)), stop])
    return out


def families(data: dict, split: str, valid_only=False) -> dict:
    """{method: {threshold: (stop index [Q], chosen slot [Q])}} for one split."""
    arrays = data[split]
    cal = calibrations(data, split)
    return {"sc": sc_family(arrays, valid_only), "asc": beta_family(arrays, "asc", valid_only=valid_only),
            "esc": esc_family(arrays, valid_only),
            "reasc_offline": beta_family(arrays, "reasc", cal["reasc_offline"], valid_only),
            "reasc_online": beta_family(arrays, "reasc", cal["reasc_online"], valid_only)}
