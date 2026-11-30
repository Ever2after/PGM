import numpy as np
from scipy.special import softmax

from pgm_asc.v2 import cluster_transitions as transitions
from pgm_asc.v2.cluster_policy import ABLATIONS, FINAL, FINAL_POLICY, HISTORY, RIDGE_CONTROL, evaluate


def test_trajectory_aligns_candidates_and_uses_only_the_prefix():
    arrays = {"ids": np.array([[0, 0, 1, 1, 2, 1]]), "valid": np.ones((1, 6), dtype=bool)}
    chosen = np.array([[0, 0, 0, 0, 0, 1]])
    stats = transitions.trajectory_features(arrays, chosen)
    np.testing.assert_allclose(stats[0, 4], [2 / 5 - 2 / 3, 1 / 5, 2 / 5 - 1 / 3])

    arrays["valid"][0, -1] = False
    arrays["ids"][0, -1] = 3
    chosen[0, -1] = 2
    revised = transitions.trajectory_features(arrays, chosen)
    np.testing.assert_array_equal(revised[:, :-1], stats[:, :-1])


def test_transition_head_is_normalized_with_an_unseen_event_class():
    x = np.tile([[1., -1.], [1., 1.]], (32, 1))
    y = np.tile([0, 2], 32)  # damage and repair, with no observed stay event
    weights = transitions.fit_transition(x, y)
    probs = softmax(transitions.transition_scores(x[:2], weights), axis=-1)
    np.testing.assert_allclose(probs.sum(axis=1), 1.)
    assert (probs > 0.).all()
    gains = probs[:, 2] - probs[:, 0]
    assert gains[0] < 0. < gains[1]


def test_final_policy_keeps_four_horizons_and_shares_selector_with_controls():
    rng = np.random.default_rng(12)
    ids = rng.integers(0, 3, size=(12, 16))
    labels = np.zeros((len(ids), 16), dtype=bool)
    labels[np.arange(len(ids)), np.arange(len(ids)) % 3] = True
    arrays = {"ids": ids, "valid": np.ones_like(ids, dtype=bool), "correct": labels,
              "tokens": np.full_like(ids, 100), "x": rng.normal(size=(*ids.shape, 3))}
    methods = {FINAL: FINAL_POLICY, transitions.M2: HISTORY[transitions.M2],
               RIDGE_CONTROL: ABLATIONS[RIDGE_CONTROL], "one_step": ABLATIONS["one_step"]}
    families, fitted = evaluate({split: arrays for split in ("train", "dev", "test")}, methods)

    assert fitted[FINAL]["horizons"] == (1, 2, 4, 8)
    assert fitted[FINAL]["selector"]["weights"]["log_cluster_diversity"] == 0.
    assert fitted[FINAL]["selector"] == fitted[RIDGE_CONTROL]["selector"] == fitted["one_step"]["selector"]
    assert fitted[FINAL]["weights"][:1] == fitted["one_step"]["weights"]
    assert families["test"].keys() == methods.keys()
