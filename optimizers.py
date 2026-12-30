"""Core objective function, gradient, and optimizer implementations."""

import numpy as np


def f(p):
    """Evaluate the quadratic test function f(x, y) = x^2 + 10y^2."""
    x, y = p
    return float(x**2 + 10 * y**2)


def grad(p):
    """Return the gradient of f(x, y) = x^2 + 10y^2, which is (2x, 20y)."""
    x, y = p
    return np.array([2 * x, 20 * y], dtype=float)


def gradient_descent(start, lr, steps, loss_fn=f, grad_fn=grad):
    """Run vanilla gradient descent and return (path, losses).

    Parameters
    ----------
    start : array-like
        Initial point, e.g. (8, 3).
    lr : float
        Positive learning rate (step size).
    steps : int
        Non-negative number of update steps to perform.
    loss_fn : callable, optional
        Objective function mapping a point to a scalar loss.
    grad_fn : callable, optional
        Gradient function mapping a point to an array matching ``start``.

    Returns
    -------
    path : np.ndarray of shape (steps + 1, dim)
        Point visited at each step, including the starting point.
    losses : np.ndarray of shape (steps + 1,)
        Objective value recorded at each point in ``path``.
    """
    if lr <= 0:
        raise ValueError("Learning rate 'lr' must be positive.")
    if steps < 0:
        raise ValueError("Number of 'steps' must be non-negative.")

    p = np.array(start, dtype=float)
    path = [p.copy()]
    losses = [float(loss_fn(p))]

    for _ in range(steps):
        p = p - lr * grad_fn(p)
        path.append(p.copy())
        losses.append(float(loss_fn(p)))

    return np.array(path), np.array(losses, dtype=float)


def momentum(start, lr, steps, beta=0.9, loss_fn=f, grad_fn=grad):
    """Run Gradient Descent with Momentum and return (path, losses).

    Update rule:
        v = beta * v + grad
        p = p - lr * v
    """
    if lr <= 0:
        raise ValueError("Learning rate 'lr' must be positive.")
    if steps < 0:
        raise ValueError("Number of 'steps' must be non-negative.")
    if not (0.0 <= beta < 1.0):
        raise ValueError("Momentum coefficient 'beta' must be in [0, 1).")

    p = np.array(start, dtype=float)
    v = np.zeros_like(p, dtype=float)
    path = [p.copy()]
    losses = [float(loss_fn(p))]

    for _ in range(steps):
        g = np.asarray(grad_fn(p), dtype=float)
        v = beta * v + g
        p = p - lr * v
        path.append(p.copy())
        losses.append(float(loss_fn(p)))

    return np.array(path), np.array(losses, dtype=float)


def adam(
    start,
    lr,
    steps,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    loss_fn=f,
    grad_fn=grad,
):
    """Run Adam optimization from scratch using NumPy and return (path, losses).

    Update rule at iteration t (1-indexed):
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad**2
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        p = p - lr * m_hat / (sqrt(v_hat) + eps)
    """
    if lr <= 0:
        raise ValueError("Learning rate 'lr' must be positive.")
    if steps < 0:
        raise ValueError("Number of 'steps' must be non-negative.")
    if not (0.0 <= beta1 < 1.0):
        raise ValueError("Adam parameter 'beta1' must be in [0, 1).")
    if not (0.0 <= beta2 < 1.0):
        raise ValueError("Adam parameter 'beta2' must be in [0, 1).")
    if eps <= 0:
        raise ValueError("Adam parameter 'eps' must be positive.")

    p = np.array(start, dtype=float)
    m = np.zeros_like(p, dtype=float)
    v = np.zeros_like(p, dtype=float)
    path = [p.copy()]
    losses = [float(loss_fn(p))]

    for t in range(1, steps + 1):
        g = np.asarray(grad_fn(p), dtype=float)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g**2)
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        path.append(p.copy())
        losses.append(float(loss_fn(p)))

    return np.array(path), np.array(losses, dtype=float)
