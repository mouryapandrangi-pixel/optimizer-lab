"""Optimizer update classes for NumPy neural-network parameter dicts.

Designed for Day 6 controlled comparison on OneHiddenLayerNN parameter groups:
W1, b1, W2, b2. Each optimizer instance owns independent state so experiments
never share velocity or moment buffers.
"""

import numpy as np


def _validate_positive(name, value):
    if value <= 0:
        raise ValueError(f"{name} must be positive.")


def _validate_finite(mapping, label):
    for key, arr in mapping.items():
        if not np.all(np.isfinite(arr)):
            raise FloatingPointError(f"Non-finite {label} encountered for parameter '{key}'.")


class SGDOptimizer:
    """Standard mini-batch SGD: p = p - lr * g."""

    def __init__(self, lr):
        _validate_positive("lr", lr)
        self.lr = float(lr)
        self.num_steps = 0

    def step(self, params, grads):
        _validate_finite(grads, "gradient")
        for key in params:
            params[key] = params[key] - self.lr * grads[key]
        _validate_finite(params, "parameter")
        self.num_steps += 1
        return params


class MomentumOptimizer:
    """SGD with Momentum: v = beta * v + g; p = p - lr * v."""

    def __init__(self, lr, beta=0.9):
        _validate_positive("lr", lr)
        if not (0.0 <= beta < 1.0):
            raise ValueError("beta must be in [0, 1).")
        self.lr = float(lr)
        self.beta = float(beta)
        self.v = {}
        self.num_steps = 0

    def step(self, params, grads):
        _validate_finite(grads, "gradient")
        for key in params:
            if key not in self.v:
                self.v[key] = np.zeros_like(params[key], dtype=np.float64)
            self.v[key] = self.beta * self.v[key] + grads[key]
            params[key] = params[key] - self.lr * self.v[key]
        _validate_finite(params, "parameter")
        self.num_steps += 1
        return params


class AdamOptimizer:
    """Adam optimizer from scratch with bias correction and independent state.

    At 1-indexed update step t:
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        p = p - lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        _validate_positive("lr", lr)
        if not (0.0 <= beta1 < 1.0):
            raise ValueError("beta1 must be in [0, 1).")
        if not (0.0 <= beta2 < 1.0):
            raise ValueError("beta2 must be in [0, 1).")
        _validate_positive("eps", eps)

        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.m = {}
        self.v = {}
        self.t = 0
        self.num_steps = 0

    def step(self, params, grads):
        _validate_finite(grads, "gradient")
        self.t += 1  # 1-indexed timestep for bias correction
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t

        for key in params:
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key], dtype=np.float64)
                self.v[key] = np.zeros_like(params[key], dtype=np.float64)

            g = grads[key]
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (g**2)
            m_hat = self.m[key] / bc1
            v_hat = self.v[key] / bc2
            params[key] = params[key] - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        _validate_finite(params, "parameter")
        self.num_steps += 1
        return params


def get_model_params(model):
    """Return a deep copy of OneHiddenLayerNN parameters as a dictionary."""
    return {
        "W1": model.W1.copy(),
        "b1": model.b1.copy(),
        "W2": model.W2.copy(),
        "b2": model.b2.copy(),
    }


def set_model_params(model, params):
    """Assign a copy of parameter dictionary values onto OneHiddenLayerNN."""
    model.W1 = params["W1"].copy()
    model.b1 = params["b1"].copy()
    model.W2 = params["W2"].copy()
    model.b2 = params["b2"].copy()


def generate_epoch_permutations(n_samples, epochs, seed):
    """Precompute deterministic epoch index permutations for fair comparisons."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(n_samples) for _ in range(epochs)]


def build_optimizer(name, lr, beta=0.9, beta1=0.9, beta2=0.999, eps=1e-8):
    """Create a fresh optimizer instance with zero shared state."""
    if name == "SGD":
        return SGDOptimizer(lr=lr)
    if name == "Momentum":
        return MomentumOptimizer(lr=lr, beta=beta)
    if name == "Adam":
        return AdamOptimizer(lr=lr, beta1=beta1, beta2=beta2, eps=eps)
    raise ValueError(f"Unknown optimizer name: {name}")


def select_best_learning_rate(lr_summary_list):
    """Select the learning rate with lowest finite mean validation loss.

    Never uses test-set metrics.
    """
    candidates = [
        entry
        for entry in lr_summary_list
        if not entry["has_non_finite"] and np.isfinite(entry["mean_val_loss"])
    ]
    if not candidates:
        raise ValueError("All learning-rate candidates produced non-finite validation loss.")
    return min(candidates, key=lambda entry: entry["mean_val_loss"])
