"""Automated pytest tests for Day 6 optimizer comparison utilities."""

import numpy as np
import pytest

from neural_network import OneHiddenLayerNN
from nn_optimizers import (
    AdamOptimizer,
    MomentumOptimizer,
    SGDOptimizer,
    generate_epoch_permutations,
    get_model_params,
    select_best_learning_rate,
    set_model_params,
)


def _sample_params_and_grads():
    params = {
        "W1": np.array([[1.0, -2.0], [0.5, 1.5]]),
        "b1": np.array([0.1, -0.2]),
        "W2": np.array([[0.3], [-0.4]]),
        "b2": np.array([0.05]),
    }
    grads = {
        "W1": np.array([[0.2, -0.4], [0.1, 0.3]]),
        "b1": np.array([0.05, -0.1]),
        "W2": np.array([[-0.2], [0.4]]),
        "b2": np.array([0.1]),
    }
    return params, grads


def test_sgd_parameter_updates():
    params, grads = _sample_params_and_grads()
    expected = {k: params[k] - 0.1 * grads[k] for k in params}

    opt = SGDOptimizer(lr=0.1)
    updated = opt.step(params, grads)
    for k in params:
        np.testing.assert_allclose(updated[k], expected[k])
    assert opt.num_steps == 1


def test_momentum_parameter_updates():
    params, grads = _sample_params_and_grads()
    lr, beta = 0.05, 0.9
    opt = MomentumOptimizer(lr=lr, beta=beta)

    # Step 1: v = g, p = p - lr * g
    p1 = opt.step({k: v.copy() for k, v in params.items()}, grads)
    for k in params:
        np.testing.assert_allclose(p1[k], params[k] - lr * grads[k])

    # Step 2: v = beta * g + g, p = p1 - lr * v
    p2 = opt.step({k: v.copy() for k, v in p1.items()}, grads)
    expected_v2 = {k: (beta + 1.0) * grads[k] for k in grads}
    for k in params:
        np.testing.assert_allclose(p2[k], p1[k] - lr * expected_v2[k])
    assert opt.num_steps == 2


def test_adam_parameter_updates_and_bias_correction():
    params, grads = _sample_params_and_grads()
    lr, beta1, beta2, eps = 0.01, 0.9, 0.999, 1e-8
    opt = AdamOptimizer(lr=lr, beta1=beta1, beta2=beta2, eps=eps)

    # Manual calculation for steps t = 1 and t = 2
    p_ref = {k: v.copy() for k, v in params.items()}
    m_ref = {k: np.zeros_like(v) for k, v in params.items()}
    v_ref = {k: np.zeros_like(v) for k, v in params.items()}

    p_cur = {k: v.copy() for k, v in params.items()}
    for t in (1, 2):
        p_cur = opt.step(p_cur, grads)
        assert opt.t == t
        for k in params:
            m_ref[k] = beta1 * m_ref[k] + (1.0 - beta1) * grads[k]
            v_ref[k] = beta2 * v_ref[k] + (1.0 - beta2) * (grads[k] ** 2)
            m_hat = m_ref[k] / (1.0 - beta1**t)
            v_hat = v_ref[k] / (1.0 - beta2**t)
            p_ref[k] = p_ref[k] - lr * m_hat / (np.sqrt(v_hat) + eps)
            np.testing.assert_allclose(p_cur[k], p_ref[k], rtol=1e-12, atol=1e-12)


def test_optimizer_states_are_independent():
    p_a, g_a = _sample_params_and_grads()
    p_b, _ = _sample_params_and_grads()
    g_b = {k: v * 3.0 for k, v in g_a.items()}

    m_a = MomentumOptimizer(lr=0.01, beta=0.9)
    m_b = MomentumOptimizer(lr=0.01, beta=0.9)
    m_a.step(p_a, g_a)
    m_b.step(p_b, g_b)
    assert not np.allclose(m_a.v["W1"], m_b.v["W1"])

    a_1 = AdamOptimizer(lr=0.001)
    a_2 = AdamOptimizer(lr=0.001)
    a_1.step(p_a, g_a)
    assert a_1.t == 1
    assert a_2.t == 0
    assert a_2.m == {}
    assert a_2.v == {}


def test_identical_initial_params_and_reproducible_batch_order():
    m1 = OneHiddenLayerNN(784, 64, 10, seed=42)
    init = get_model_params(m1)

    copies = []
    for _ in range(3):
        m = OneHiddenLayerNN(784, 64, 10, seed=0)
        set_model_params(m, init)
        copies.append(get_model_params(m))

    for c in copies:
        for k in ("W1", "b1", "W2", "b2"):
            assert c[k].shape == init[k].shape
            np.testing.assert_array_equal(c[k], init[k])

    perms_a = generate_epoch_permutations(100, epochs=5, seed=123)
    perms_b = generate_epoch_permutations(100, epochs=5, seed=123)
    for pa, pb in zip(perms_a, perms_b):
        np.testing.assert_array_equal(pa, pb)


def test_reproducibility_and_finiteness_on_small_batch():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(16, 10))
    y = rng.integers(0, 4, size=16)

    for opt_cls, kw in [
        (SGDOptimizer, {"lr": 0.05}),
        (MomentumOptimizer, {"lr": 0.01, "beta": 0.9}),
        (AdamOptimizer, {"lr": 0.003}),
    ]:
        base = OneHiddenLayerNN(10, 6, 4, seed=42)
        init = get_model_params(base)

        losses = []
        for _ in range(2):
            m = OneHiddenLayerNN(10, 6, 4, seed=0)
            set_model_params(m, init)
            opt = opt_cls(**kw)
            dW1, db1, dW2, db2 = m.compute_gradients(X, y)
            updated = opt.step(get_model_params(m), {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2})
            set_model_params(m, updated)
            loss = m.compute_loss(X, y)
            assert np.isfinite(loss)
            for g in (dW1, db1, dW2, db2):
                assert np.all(np.isfinite(g))
            losses.append(loss)

        assert losses[0] == losses[1]


def test_select_best_lr_uses_validation_loss_only():
    entries = [
        {"lr": 0.001, "mean_val_loss": 0.45, "has_non_finite": False, "test_acc": 0.99},
        {"lr": 0.01, "mean_val_loss": 0.22, "has_non_finite": False, "test_acc": 0.80},
        {"lr": 0.1, "mean_val_loss": float("inf"), "has_non_finite": True, "test_acc": 1.00},
    ]
    best = select_best_learning_rate(entries)
    assert best["lr"] == 0.01
