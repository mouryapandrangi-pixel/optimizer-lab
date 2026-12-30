"""From-scratch NumPy Softmax Regression for multi-class classification."""

import time

import numpy as np


def softmax(logits):
    """Compute numerically stable row-wise softmax for a 2D logit matrix.

    Subtracting each row's maximum before exponentiating prevents overflow
    without changing the mathematical output.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits matrix, got shape {logits.shape}.")

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    probs = exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)
    return probs


def cross_entropy_loss(probs, y, eps=1e-12):
    """Compute average cross-entropy loss for integer or one-hot labels.

    Parameters
    ----------
    probs : np.ndarray of shape (N, C)
        Predicted class probabilities.
    y : np.ndarray of shape (N,) or (N, C)
        Integer class labels in ``[0, C - 1]`` or one-hot encoded matrix.
    eps : float, optional
        Lower clipping bound to prevent ``log(0)``.
    """
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y)
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D probabilities matrix, got shape {probs.shape}.")

    n_samples = probs.shape[0]
    clipped = np.clip(probs, eps, 1.0)

    if y.ndim == 1:
        y_int = y.astype(np.int64)
        if y_int.shape[0] != n_samples:
            raise ValueError("Number of labels must match number of rows in probs.")
        correct_probs = clipped[np.arange(n_samples), y_int]
        return float(-np.mean(np.log(correct_probs)))

    if y.ndim == 2:
        if y.shape != probs.shape:
            raise ValueError(f"One-hot labels shape {y.shape} must match probs shape {probs.shape}.")
        return float(-np.sum(y * np.log(clipped)) / n_samples)

    raise ValueError(f"Expected 1D integer or 2D one-hot labels, got shape {y.shape}.")


class SoftmaxRegression:
    """Linear multi-class classifier trained with Softmax + Cross-Entropy."""

    def __init__(self, num_features=784, num_classes=10, seed=42, weight_scale=0.01):
        self.num_features = num_features
        self.num_classes = num_classes
        rng = np.random.default_rng(seed)
        # Small random weights break symmetry cleanly; float64 ensures accurate gradient checks.
        self.W = rng.normal(0.0, weight_scale, size=(num_features, num_classes)).astype(np.float64)
        self.b = np.zeros(num_classes, dtype=np.float64)

    def forward(self, X):
        """Compute raw class scores (logits): Z = XW + b."""
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr @ self.W + self.b

    def predict_proba(self, X):
        """Compute class probabilities: P = softmax(XW + b)."""
        return softmax(self.forward(X))

    def compute_loss(self, X, y):
        """Compute average cross-entropy loss on batch (X, y)."""
        probs = self.predict_proba(X)
        return cross_entropy_loss(probs, y)

    def compute_gradients(self, X, y):
        """Compute analytical gradients dW and db for cross-entropy + softmax.

        Using Z = XW + b and P = softmax(Z):
            dW = X.T @ (P - Y) / N
            db = mean(P - Y, axis=0)
        For integer labels y, subtracting 1 at the true class index per row
        is algebraically identical to subtracting a one-hot matrix Y.
        """
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        n_samples = X_arr.shape[0]
        probs = self.predict_proba(X_arr)

        if y_arr.ndim == 1:
            diff = probs.copy()
            diff[np.arange(n_samples), y_arr.astype(np.int64)] -= 1.0
        elif y_arr.ndim == 2:
            diff = probs - y_arr
        else:
            raise ValueError(f"Expected 1D integer or 2D one-hot labels, got shape {y_arr.shape}.")

        dW = (X_arr.T @ diff) / n_samples
        db = np.mean(diff, axis=0)
        return dW, db

    def update(self, dW, db, lr):
        """Apply one gradient descent parameter update."""
        if not (np.all(np.isfinite(dW)) and np.all(np.isfinite(db))):
            raise FloatingPointError("Encountered non-finite gradient during update.")
        self.W -= lr * dW
        self.b -= lr * db
        if not (np.all(np.isfinite(self.W)) and np.all(np.isfinite(self.b))):
            raise FloatingPointError("Encountered non-finite parameter after update.")

    def predict(self, X):
        """Return predicted integer class labels via argmax over probabilities."""
        return np.argmax(self.predict_proba(X), axis=1)

    def accuracy(self, X, y):
        """Return fraction of correctly classified examples."""
        y_arr = np.asarray(y)
        if y_arr.ndim == 2:
            y_int = np.argmax(y_arr, axis=1)
        else:
            y_int = y_arr.astype(np.int64)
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

        start_time = time.perf_counter()
        for _ in range(epochs):
            epoch_start = time.perf_counter()
            perm = rng.permutation(n_train)

            for i in range(0, n_train, batch_size):
                idx = perm[i : i + batch_size]
                X_batch = X_train[idx]
                y_batch = y_train[idx]
                dW, db = self.compute_gradients(X_batch, y_batch)
                self.update(dW, db, lr)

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

        history["duration_seconds"] = time.perf_counter() - start_time
        return history


def numerical_gradient_check(
    model,
    X,
    y,
    weight_indices=None,
    bias_indices=None,
    h=1e-5,
):
    """Compare analytical gradients to central finite differences.

    Uses:
        grad_num ≈ (L(theta + h) - L(theta - h)) / (2 * h)
    """
    dW_ana, db_ana = model.compute_gradients(X, y)

    if weight_indices is None:
        weight_indices = [
            (0, 0),
            (0, model.num_classes - 1),
            (model.num_features // 2, model.num_classes // 2),
            (model.num_features - 1, 0),
            (model.num_features - 1, model.num_classes - 1),
        ]
    if bias_indices is None:
        bias_indices = [0, model.num_classes // 2, model.num_classes - 1]

    results = []

    for r, c in weight_indices:
        orig = model.W[r, c]
        model.W[r, c] = orig + h
        loss_plus = model.compute_loss(X, y)
        model.W[r, c] = orig - h
        loss_minus = model.compute_loss(X, y)
        model.W[r, c] = orig

        grad_num = (loss_plus - loss_minus) / (2.0 * h)
        grad_ana = float(dW_ana[r, c])
        abs_diff = abs(grad_ana - grad_num)
        rel_err = abs_diff / max(abs(grad_ana), abs(grad_num), 1e-12)
        results.append(
            {
                "param": f"W[{r}, {c}]",
                "analytical": grad_ana,
                "numerical": grad_num,
                "abs_diff": abs_diff,
                "rel_error": rel_err,
            }
        )

    for j in bias_indices:
        orig = model.b[j]
        model.b[j] = orig + h
        loss_plus = model.compute_loss(X, y)
        model.b[j] = orig - h
        loss_minus = model.compute_loss(X, y)
        model.b[j] = orig

        grad_num = (loss_plus - loss_minus) / (2.0 * h)
        grad_ana = float(db_ana[j])
        abs_diff = abs(grad_ana - grad_num)
        rel_err = abs_diff / max(abs(grad_ana), abs(grad_num), 1e-12)
        results.append(
            {
                "param": f"b[{j}]",
                "analytical": grad_ana,
                "numerical": grad_num,
                "abs_diff": abs_diff,
                "rel_error": rel_err,
            }
        )

    return results
