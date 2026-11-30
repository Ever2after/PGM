"""Regression tests for the conditional PGM's prefix and label semantics."""

import numpy as np

from pgm_asc.v2 import OTHER, SLOTS
from pgm_asc.v2.cluster_pgm import FEATURES, HORIZONS, ClusterPGM, cost_adjusted_value, fit, posterior, trace


def test_posterior_uses_only_consumed_valid_responses():
    model = ClusterPGM(np.arange(len(FEATURES)) / 4, 0., 1.)
    ids = np.array([[0, 1, 1, 2]])
    valid = np.array([[False, True, True, True]])
    features = np.zeros((1, 4, 3))
    bank = {"ids": ids, "valid": valid, "x": features}
    prefix = {key: value[:, :3] for key, value in bank.items()}
    post = posterior(model, bank)

    np.testing.assert_allclose(post.sum(axis=2), 1.)
    np.testing.assert_allclose(post[:, :3], posterior(model, prefix))
    np.testing.assert_array_equal(trace(model, bank)["chosen"][:, :3], [[-1, 1, 1]])
    assert post[0, 0, OTHER] == 1.
    assert not post[0, :, 0].any()
    assert not post[0, :3, 2].any()


def test_fit_accepts_equivalent_labels_and_unobserved_answer():
    ids = np.array([[0, 1, 2, 2], [0, 1, 1, 2]])
    correct = np.zeros((len(ids), SLOTS), dtype=bool)
    correct[0, [1, 2]] = True
    features = np.zeros((*ids.shape, 3))
    features[0, 1:, 0] = 2.
    bank = {"ids": ids, "valid": np.ones_like(ids, dtype=bool), "x": features, "correct": correct}

    fitted, summary = fit(bank)
    post = posterior(fitted, bank)

    assert summary["train_penalized_nll_per_prefix"] < summary["train_nll_at_zero_weights"]
    assert post[0, -1, [1, 2]].sum() > post[0, -1, OTHER]
    assert post[1, -1, OTHER] > post[1, -1, :SLOTS].max()


def test_conditional_selector_keeps_empty_prefix_fallback_and_omits_certainty():
    ids = np.array([[0, 1, 2], [0, 1, 1]])
    correct = np.zeros((2, SLOTS), dtype=bool)
    correct[0, 2] = True
    correct[1, 0] = True
    features = np.zeros((*ids.shape, 3))
    bank = {"ids": ids, "valid": np.array([[False, True, True], [True, True, True]]),
            "x": features, "correct": correct}
    model, summary = fit(bank, omit=("cluster_mean_certainty", "prefix_mean_certainty"), conditional_on_seen=True)

    post = posterior(model, bank)
    np.testing.assert_allclose(post.sum(axis=2), 1.)
    np.testing.assert_array_equal(post[..., OTHER], [[1., 0., 0.], [0., 0., 0.]])
    assert trace(model, bank)["chosen"][0, 0] == -1
    assert summary["weights"]["cluster_mean_certainty"] == summary["weights"]["prefix_mean_certainty"] == 0.
    features[:] = 1.
    np.testing.assert_array_equal(posterior(model, bank), post)


def test_continuation_cost_does_not_read_future_tokens():
    tokens = np.full((1, 16), 100)
    gains = {h: np.full((1, 16 - h), .1) for h in HORIZONS}
    original = cost_adjusted_value(gains, tokens, mean_tokens=100)

    tokens[:, 3:] *= 3
    changed = cost_adjusted_value(gains, tokens, mean_tokens=100)

    np.testing.assert_allclose(changed[:, :3], original[:, :3])
    assert (changed[:, 3:] < original[:, 3:]).all()


def test_response_normalization_uses_only_feasible_horizons():
    gains = {1: np.full((1, 3), .1), 2: np.full((1, 2), .4)}
    tokens = np.array([[100, 200, 300, 400]])
    values = cost_adjusted_value(gains, tokens, 100., token_cost=False)
    np.testing.assert_allclose(values, [[.2, .2, .1]])
