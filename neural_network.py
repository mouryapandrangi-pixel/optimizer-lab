"""From-scratch NumPy one-hidden-layer neural network (784 -> 64 -> 10)."""

import time

import numpy as np

from softmax_regression import cross_entropy_loss, softmax


def relu(z):
    """Apply element-wise Rectified Linear Unit: max(0, z)."""
    return np.maximum(0.0, np.asarray(z, dtype=np.float64))


def relu_derivative(z):
    """Compute derivative of ReLU: 1 where z > 0, else 0."""
    return (np.asarray(z, dtype=np.float64) > 0.0).astype(np.float64)


class OneHiddenLayerNN:
    """Fully connected neural network with one ReLU hidden layer and Softmax output."""

    def __init__(self, input_dim=784, hidden_dim=64, num_classes=10, seed=42):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        rng = np.random.default_rng(seed)
        # He initialization for ReLU hidden layer: std = sqrt(2 / fan_in)
        self.W1 = rng.normal(
            0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim)
        ).astype(np.float64)
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)

        # Scaled small random initialization for the linear output layer: std = sqrt(1 / fan_in)
        self.W2 = rng.normal(
            0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, num_classes)
        ).astype(np.float64)
        self.b2 = np.zeros(num_classes, dtype=np.float64)

    def parameter_count(self):
        """Return total number of trainable scalar parameters."""
        return int(self.W1.size + self.b1.size + self.W2.size + self.b2.size)

    def forward(self, X):
        """Run forward propagation and return (probs, cache)."""
        X_arr = np.asarray(X, dtype=np.float64)
        Z1 = X_arr @ self.W1 + self.b1
        A1 = relu(Z1)
        Z2 = A1 @ self.W2 + self.b2
        P = softmax(Z2)

        cache = {"X": X_arr, "Z1": Z1, "A1": A1, "Z2": Z2, "P": P}
        return P, cache

    def predict_proba(self, X):
        """Return predicted class probabilities of shape (N, num_classes)."""
        probs, _ = self.forward(X)
        return probs

    def compute_loss(self, X, y):
        """Compute average cross-entropy loss on batch (X, y)."""
        probs = self.predict_proba(X)
        return cross_entropy_loss(probs, y)

    def backward(self, cache, y):
        """Compute analytical gradients (dW1, db1, dW2, db2) via backpropagation.

        Uses the pre-update weights from the forward pass.
        """
        X = cache["X"]
        Z1 = cache["Z1"]
        A1 = cache["A1"]
        P = cache["P"]
        n_samples = X.shape[0]
        y_arr = np.asarray(y)

        if y_arr.ndim == 1:
            diff = P.copy()
            diff[np.arange(n_samples), y_arr.astype(np.int64)] -= 1.0
        elif y_arr.ndim == 2:
            diff = P - y_arr
        else:
            raise ValueError(f"Expected 1D integer or 2D one-hot labels, got shape {y_arr.shape}.")

        dZ2 = diff / n_samples
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_derivative(Z1)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        return dW1, db1, dW2, db2

    def compute_gradients(self, X, y):
        """Run forward and backward passes and return (dW1, db1, dW2, db2)."""
        _, cache = self.forward(X)
        return self.backward(cache, y)

    def update(self, grads, lr):
        """Apply one SGD update step after checking gradient finiteness."""
        dW1, db1, dW2, db2 = grads
        if not all(np.all(np.isfinite(g)) for g in (dW1, db1, dW2, db2)):
            raise FloatingPointError("Encountered non-finite gradient during update.")

        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

        if not all(np.all(np.isfinite(p)) for p in (self.W1, self.b1, self.W2, self.b2)):
            raise FloatingPointError("Encountered non-finite parameter after update.")

    def predict(self, X):
        """Return predicted integer class labels via argmax over probabilities."""
        return np.argmax(self.predict_proba(X), axis=1)

    def accuracy(self, X, y):
        """Return classification accuracy as a float in [0, 1]."""
        y_arr = np.asarray(y)
        y_int = np.argmax(y_arr, axis=1) if y_arr.ndim == 2 else y_arr.astype(np.int64)
        return float(np.mean(self.predict(X) == y_int))

    def fit_minibatch_sgd(
        self,
        X_train,
        y_train,
        X_val=None,
        y_val=None,
        batch_size=128,
        lr=0.1,
        epochs=5,
        seed=42,
    ):
        """Train using mini-batch SGD and record per-epoch metrics."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if lr <= 0:
            raise ValueError("lr must be positive.")
        if epochs <= 0:
            raise ValueError("epochs must be positive.")

        n_train = X_train.shape[0]
        rng = np.random.default_rng(seed)
        history = {
            "train_losses": [],
            "val_losses": [],
            "val_accuracies": [],
            "epoch_seconds": [],
            "duration_seconds": 0.0,
        }

        total_start = time.perf_counter()
        for _ in range(epochs):
            epoch_start = time.perf_counter()
            perm = rng.permutation(n_train)

            for i in range(0, n_train, batch_size):
                idx = perm[i : i + batch_size]
                grads = self.compute_gradients(X_train[idx], y_train[idx])
                self.update(grads, lr)

            train_loss = self.compute_loss(X_train, y_train)
            if not np.isfinite(train_loss):
                raise FloatingPointError("Training loss became non-finite.")
            history["train_losses"].append(train_loss)

            if X_val is not None and y_val is not None:
                val_loss = self.compute_loss(X_val, y_val)
                val_acc = self.accuracy(X_val, y_val)
                if not np.isfinite(val_loss):
                    raise FloatingPointError("Validation loss became non-finite.")
                history["val_losses"].append(val_loss)
                history["val_accuracies"].append(val_acc)

            history["epoch_seconds"].append(time.perf_counter() - epoch_start)

        history["duration_seconds"] = time.perf_counter() - total_start
        return history


def numerical_gradient_check_nn(model, X, y, h=1e-5, indices_map=None):
    """Check analytical gradients of W1, b1, W2, b2 via central finite differences."""
    _, cache = model.forward(X)
    min_abs_z1 = float(np.min(np.abs(cache["Z1"])))
    if min_abs_z1 <= 5.0 * h:
        raise ValueError(
            f"Pre-activation Z1 is too close to the ReLU kink at 0 (min|Z1|={min_abs_z1:.3e}). "
            "Choose inputs/initialization that keep Z1 safely away from zero."
        )

    dW1_ana, db1_ana, dW2_ana, db2_ana = model.backward(cache, y)
    ana_map = {"W1": dW1_ana, "b1": db1_ana, "W2": dW2_ana, "b2": db2_ana}
    param_map = {"W1": model.W1, "b1": model.b1, "W2": model.W2, "b2": model.b2}

    if indices_map is None:
        indices_map = {
            "W1": [(0, 0), (1, 2), (model.input_dim - 1, model.hidden_dim - 1)],
            "b1": [0, 1, model.hidden_dim - 1],
            "W2": [(0, 0), (1, 1), (model.hidden_dim - 1, model.num_classes - 1)],
            "b2": [0, 1, model.num_classes - 1],
        }

    results = []
    for name in ("W1", "b1", "W2", "b2"):
        param = param_map[name]
        ana = ana_map[name]
        for idx in indices_map[name]:
            orig = param[idx]
            param[idx] = orig + h
            loss_plus = model.compute_loss(X, y)
            param[idx] = orig - h
            loss_minus = model.compute_loss(X, y)
            param[idx] = orig

            grad_num = (loss_plus - loss_minus) / (2.0 * h)
            grad_ana = float(ana[idx])
            abs_err = abs(grad_ana - grad_num)
            rel_err = abs_err / max(abs(grad_ana), abs(grad_num), 1e-12)
            idx_label = f"{idx[0]}, {idx[1]}" if isinstance(idx, tuple) else f"{idx}"
            results.append(
                {
                    "group": name,
                    "param": f"{name}[{idx_label}]",
                    "analytical": grad_ana,
                    "numerical": grad_num,
                    "abs_error": abs_err,
                    "rel_error": rel_err,
                }
            )

    return results, min_abs_z1
