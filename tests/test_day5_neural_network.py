"""Automated pytest tests for Day 5 one-hidden-layer neural network."""

import numpy as np
import pytest

from neural_network import (
    OneHiddenLayerNN,
    numerical_gradient_check_nn,
    relu,
    relu_derivative,
)
from softmax_regression import cross_entropy_loss


def test_relu_behavior():
    z = np.array([-3.5, -0.01, 0.0, 0.5, 4.2])
    expected = np.array([0.0, 0.0, 0.0, 0.5, 4.2])
    np.testing.assert_allclose(relu(z), expected)


def test_relu_derivative():
    z = np.array([-3.5, -0.01, 0.0, 0.5, 4.2])
    expected = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    np.testing.assert_allclose(relu_derivative(z), expected)


def test_softmax_probabilities_and_forward_dimensions():
    model = OneHiddenLayerNN(input_dim=784, hidden_dim=64, num_classes=10, seed=42)
    X = np.random.default_rng(0).random((16, 784))

    probs, cache = model.forward(X)
    assert cache["Z1"].shape == (16, 64)
    assert cache["A1"].shape == (16, 64)
    assert cache["Z2"].shape == (16, 10)
    assert probs.shape == (16, 10)
    np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(16), atol=1e-12)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.all(cache["A1"] >= 0.0)


def test_parameter_count():
    model = OneHiddenLayerNN(input_dim=784, hidden_dim=64, num_classes=10, seed=42)
    assert model.parameter_count() == 784 * 64 + 64 + 64 * 10 + 10


def test_loss_calculation_matches_cross_entropy():
    model = OneHiddenLayerNN(input_dim=8, hidden_dim=4, num_classes=3, seed=7)
    X = np.random.default_rng(7).normal(size=(10, 8))
    y = np.random.default_rng(8).integers(0, 3, size=10)

    probs = model.predict_proba(X)
    assert model.compute_loss(X, y) == pytest.approx(cross_entropy_loss(probs, y))
    assert np.isfinite(model.compute_loss(X, y))


def test_gradient_dimensions_and_finiteness():
    model = OneHiddenLayerNN(input_dim=784, hidden_dim=64, num_classes=10, seed=42)
    X = np.random.default_rng(1).random((12, 784))
    y = np.random.default_rng(2).integers(0, 10, size=12)

    dW1, db1, dW2, db2 = model.compute_gradients(X, y)
    assert dW1.shape == (784, 64)
    assert db1.shape == (64,)
    assert dW2.shape == (64, 10)
    assert db2.shape == (10,)
    for g in (dW1, db1, dW2, db2):
        assert np.all(np.isfinite(g))


def test_numerical_gradient_check_all_four_groups():
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(8, 5))
    y = rng.integers(0, 3, size=8)
    model = OneHiddenLayerNN(input_dim=5, hidden_dim=4, num_classes=3, seed=42)

    checks, min_abs_z1 = numerical_gradient_check_nn(model, X, y, h=1e-5)
    assert min_abs_z1 > 1e-4

    checked_groups = {row["group"] for row in checks}
    assert checked_groups == {"W1", "b1", "W2", "b2"}
    for row in checks:
        assert row["rel_error"] < 1e-6, f"Gradient check failed on {row}"


def test_reproducible_and_nonzero_initialization():
    m1 = OneHiddenLayerNN(784, 64, 10, seed=42)
    m2 = OneHiddenLayerNN(784, 64, 10, seed=42)
    m3 = OneHiddenLayerNN(784, 64, 10, seed=99)

    np.testing.assert_array_equal(m1.W1, m2.W1)
    np.testing.assert_array_equal(m1.W2, m2.W2)
    np.testing.assert_array_equal(m1.b1, np.zeros(64))
    np.testing.assert_array_equal(m1.b2, np.zeros(10))
    assert not np.array_equal(m1.W1, m3.W1)
    assert not np.allclose(m1.W1, 0.0)
    assert not np.allclose(m1.W2, 0.0)


def test_prediction_output_matches_argmax():
    model = OneHiddenLayerNN(input_dim=10, hidden_dim=6, num_classes=4, seed=5)
    X = np.random.default_rng(5).normal(size=(7, 10))
    probs = model.predict_proba(X)
    preds = model.predict(X)

    assert preds.shape == (7,)
    assert np.all((preds >= 0) & (preds < 4))
    np.testing.assert_array_equal(preds, np.argmax(probs, axis=1))
