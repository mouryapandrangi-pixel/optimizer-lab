"""Automated pytest tests for Day 1 Gradient Descent."""

import numpy as np
import pytest

from optimizers import adam, f, grad, gradient_descent, momentum


def test_function_at_origin():
    assert f((0, 0)) == pytest.approx(0.0)


def test_gradient_at_start_point():
    result = grad((8, 3))
    np.testing.assert_allclose(result, np.array([16.0, 60.0]))


def test_returns_matching_path_and_loss_lengths():
    start = (8, 3)
    steps = 50
    path, losses = gradient_descent(start, lr=0.05, steps=steps)

    assert path.shape == (steps + 1, 2)
    assert losses.shape == (steps + 1,)
    assert losses[0] == pytest.approx(f(start))
    assert losses[-1] == pytest.approx(f(path[-1]))


def test_converges_for_lr_0_05():
    path, losses = gradient_descent((8, 3), lr=0.05, steps=50)

    # y hits 0 on the very first step because 1 - 20 * 0.05 == 0
    assert path[1, 1] == pytest.approx(0.0)
    np.testing.assert_allclose(path[-1], np.array([0.0, 0.0]), atol=0.05)
    assert losses[-1] < 0.01


def test_diverges_for_lr_0_11():
    path, losses = gradient_descent((8, 3), lr=0.11, steps=50)

    # y grows by a factor of |-1.2| = 1.2 every step, so |y| and loss explode
    assert abs(path[-1, 1]) > abs(path[0, 1]) * 1000
    assert losses[-1] > losses[0] * 1_000_000


def test_loss_decreases_for_stable_lr():
    _, losses = gradient_descent((8, 3), lr=0.05, steps=50)

    # Strictly decreasing at every step since x != 0 and y = 0 after step 1
    assert np.all(np.diff(losses) < 0)


def test_rejects_invalid_hyperparameters():
    with pytest.raises(ValueError):
        gradient_descent((8, 3), lr=0.0, steps=10)
    with pytest.raises(ValueError):
        gradient_descent((8, 3), lr=-0.01, steps=10)
    with pytest.raises(ValueError):
        gradient_descent((8, 3), lr=0.05, steps=-1)


def test_momentum_shape_and_loss_tracking():
    start = (8, 3)
    steps = 50
    path, losses = momentum(start, lr=0.01, steps=steps, beta=0.9)

    assert path.shape == (steps + 1, 2)
    assert losses.shape == (steps + 1,)
    assert losses[0] == pytest.approx(f(start))
    assert losses[-1] == pytest.approx(f(path[-1]))
    assert np.all(np.isfinite(path))
    assert np.all(np.isfinite(losses))


def test_adam_shape_and_loss_tracking():
    start = (8, 3)
    steps = 50
    path, losses = adam(start, lr=0.01, steps=steps, beta1=0.9, beta2=0.999, eps=1e-8)

    assert path.shape == (steps + 1, 2)
    assert losses.shape == (steps + 1,)
    assert losses[0] == pytest.approx(f(start))
    assert losses[-1] == pytest.approx(f(path[-1]))
    assert np.all(np.isfinite(path))
    assert np.all(np.isfinite(losses))


def test_momentum_is_deterministic():
    path1, losses1 = momentum((8, 3), lr=0.01, steps=20, beta=0.9)
    path2, losses2 = momentum((8, 3), lr=0.01, steps=20, beta=0.9)

    np.testing.assert_array_equal(path1, path2)
    np.testing.assert_array_equal(losses1, losses2)


def test_adam_is_deterministic():
    path1, losses1 = adam((8, 3), lr=0.01, steps=20, beta1=0.9, beta2=0.999, eps=1e-8)
    path2, losses2 = adam((8, 3), lr=0.01, steps=20, beta1=0.9, beta2=0.999, eps=1e-8)

    np.testing.assert_array_equal(path1, path2)
    np.testing.assert_array_equal(losses1, losses2)


def test_momentum_parameter_updates():
    path, losses = momentum((8, 3), lr=0.01, steps=2, beta=0.9)

    # Step 1: g=(16, 60), v=(16, 60), p=(8-0.16, 3-0.60)=(7.84, 2.40)
    expected_p1 = np.array([7.84, 2.40])
    # Step 2: g=(15.68, 48), v=0.9*(16,60)+(15.68,48)=(30.08,102),
    #         p=(7.84-0.3008, 2.40-1.02)=(7.5392, 1.38)
    expected_p2 = np.array([7.5392, 1.38])

    np.testing.assert_allclose(path[1], expected_p1)
    np.testing.assert_allclose(path[2], expected_p2)
    assert losses[1] == pytest.approx(f(expected_p1))
    assert losses[2] == pytest.approx(f(expected_p2))


def test_adam_parameter_updates():
    lr, beta1, beta2, eps = 0.01, 0.9, 0.999, 1e-8
    path, losses = adam((8, 3), lr=lr, steps=2, beta1=beta1, beta2=beta2, eps=eps)

    # Manual calculation of steps 1 and 2
    p = np.array([8.0, 3.0])
    m = np.zeros(2)
    v = np.zeros(2)
    expected_points = []
    for t in (1, 2):
        g = grad(p)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g**2)
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        expected_points.append(p.copy())

    np.testing.assert_allclose(path[1], expected_points[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(path[2], expected_points[1], rtol=1e-12, atol=1e-12)
    assert losses[1] == pytest.approx(f(expected_points[0]))
    assert losses[2] == pytest.approx(f(expected_points[1]))


def test_momentum_and_adam_reject_invalid_hyperparameters():
    with pytest.raises(ValueError):
        momentum((8, 3), lr=0.0, steps=10)
    with pytest.raises(ValueError):
        momentum((8, 3), lr=0.01, steps=-1)
    with pytest.raises(ValueError):
        momentum((8, 3), lr=0.01, steps=10, beta=1.0)
    with pytest.raises(ValueError):
        momentum((8, 3), lr=0.01, steps=10, beta=-0.1)

    with pytest.raises(ValueError):
        adam((8, 3), lr=0.0, steps=10)
    with pytest.raises(ValueError):
        adam((8, 3), lr=0.01, steps=-1)
    with pytest.raises(ValueError):
        adam((8, 3), lr=0.01, steps=10, beta1=1.0)
    with pytest.raises(ValueError):
        adam((8, 3), lr=0.01, steps=10, beta2=1.0)
    with pytest.raises(ValueError):
        adam((8, 3), lr=0.01, steps=10, eps=0.0)
