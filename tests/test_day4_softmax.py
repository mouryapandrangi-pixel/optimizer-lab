"""Automated pytest tests for Day 4 Softmax Regression."""

import numpy as np
import pytest

from softmax_regression import (
    SoftmaxRegression,
    cross_entropy_loss,
    numerical_gradient_check,
    softmax,
)


def test_softmax_output_shape_and_sum_to_one():
    logits = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 5.0]])
    probs = softmax(logits)

    assert probs.shape == logits.shape
    np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(2), atol=1e-12)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)


def test_softmax_numerical_stability_and_shift_invariance():
    base = np.array([[1.0, 2.0, 3.0], [0.0, -2.0, 4.0]])
    huge_pos = base + 1000.0
    huge_neg = base - 1000.0

    p_base = softmax(base)
    p_pos = softmax(huge_pos)
    p_neg = softmax(huge_neg)

    assert np.all(np.isfinite(p_pos))
    assert np.all(np.isfinite(p_neg))
    np.testing.assert_allclose(p_pos, p_base, atol=1e-12)
    np.testing.assert_allclose(p_neg, p_base, atol=1e-12)


def test_softmax_rejects_non_2d_input():
    with pytest.raises(ValueError):
        softmax(np.array([1.0, 2.0, 3.0]))


def test_cross_entropy_correctness_integer_and_one_hot():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    y_int = np.array([0, 1])
    y_onehot = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    expected = -(np.log(0.7) + np.log(0.8)) / 2.0
    assert cross_entropy_loss(probs, y_int) == pytest.approx(expected)
    assert cross_entropy_loss(probs, y_onehot) == pytest.approx(expected)


def test_cross_entropy_avoids_log_zero():
    probs = np.array([[0.0, 1.0], [1.0, 0.0]])
    y_wrong = np.array([0, 1])
    loss = cross_entropy_loss(probs, y_wrong)
    assert np.isfinite(loss)
    assert loss > 0.0


def test_forward_and_gradient_dimensions():
    model = SoftmaxRegression(num_features=784, num_classes=10, seed=42)
    X = np.random.default_rng(0).random((16, 784))
    y = np.random.default_rng(1).integers(0, 10, size=16)

    Z = model.forward(X)
    dW, db = model.compute_gradients(X, y)

    assert Z.shape == (16, 10)
    assert dW.shape == (784, 10)
    assert db.shape == (10,)


def test_numerical_gradient_check_passes():
    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 1.0, size=(10, 8))
    y = rng.integers(0, 4, size=10)
    model = SoftmaxRegression(num_features=8, num_classes=4, seed=123, weight_scale=0.1)

    checks = numerical_gradient_check(
        model,
        X,
        y,
        weight_indices=[(0, 0), (2, 3), (4, 1), (7, 2)],
        bias_indices=[0, 1, 2, 3],
        h=1e-5,
    )
    for row in checks:
        assert row["rel_error"] < 1e-6, f"Failed on {row['param']}: {row}"


def test_prediction_output_matches_argmax():
    model = SoftmaxRegression(num_features=12, num_classes=5, seed=7)
    X = np.random.default_rng(7).normal(size=(9, 12))
    probs = model.predict_proba(X)
    preds = model.predict(X)

    assert preds.shape == (9,)
    assert np.all((preds >= 0) & (preds < 5))
    np.testing.assert_array_equal(preds, np.argmax(probs, axis=1))


def test_reproducible_initialization():
    m1 = SoftmaxRegression(num_features=784, num_classes=10, seed=42)
    m2 = SoftmaxRegression(num_features=784, num_classes=10, seed=42)
    m3 = SoftmaxRegression(num_features=784, num_classes=10, seed=99)

    np.testing.assert_array_equal(m1.W, m2.W)
    np.testing.assert_array_equal(m1.b, m2.b)
    assert not np.array_equal(m1.W, m3.W)
    np.testing.assert_array_equal(m1.b, np.zeros(10))
