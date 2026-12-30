"""Day 4: Train and evaluate NumPy Softmax Regression on MNIST."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from softmax_regression import SoftmaxRegression, numerical_gradient_check

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
CACHE_FILE = DATA_DIR / "mnist_splits.npz"
PLOTS_DIR = ROOT_DIR / "plots" / "day4"


def load_mnist_data(seed=42):
    """Load MNIST via fetch_openml, apply canonical + reproducible splits, and cache locally.

    Returns
    -------
    X_train : (55000, 784) float32 in [0, 1]
    y_train : (55000,) int64 in 0..9
    X_val   : (5000, 784) float32 in [0, 1]
    y_val   : (5000,) int64 in 0..9
    X_test  : (10000, 784) float32 in [0, 1]
    y_test  : (10000,) int64 in 0..9
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists():
        data = np.load(CACHE_FILE)
        return (
            data["X_train"],
            data["y_train"],
            data["X_val"],
            data["y_val"],
            data["X_test"],
            data["y_test"],
        )

    print("Downloading MNIST (mnist_784, version=1) via sklearn.datasets.fetch_openml...")
    mnist = fetch_openml(
        "mnist_784",
        version=1,
        as_frame=False,
        parser="auto",
        data_home=str(DATA_DIR),
    )

    X_all = mnist.data.astype(np.float32) / 255.0
    y_all = mnist.target.astype(np.int64)

    # Canonical MNIST split: first 60,000 train pool, last 10,000 untouched test set
    X_pool, X_test = X_all[:60000], X_all[60000:]
    y_pool, y_test = y_all[:60000], y_all[60000:]

    # Reproducible 55,000 / 5,000 train / validation split from training pool
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool,
        y_pool,
        test_size=5000,
        random_state=seed,
        shuffle=True,
        stratify=y_pool,
    )

    np.savez_compressed(
        CACHE_FILE,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def run_gradient_check_demo(seed=42, h=1e-5, max_rel_tol=1e-6):
    """Run central finite-difference gradient check on synthetic data before training."""
    rng = np.random.default_rng(seed)
    X_syn = rng.normal(0.0, 1.0, size=(12, 8))
    y_syn = rng.integers(0, 4, size=12)

    syn_model = SoftmaxRegression(num_features=8, num_classes=4, seed=seed, weight_scale=0.1)
    checks = numerical_gradient_check(
        syn_model,
        X_syn,
        y_syn,
        weight_indices=[(0, 0), (1, 2), (3, 3), (5, 1), (7, 0), (7, 3)],
        bias_indices=[0, 1, 2, 3],
        h=h,
    )

    print("\nNumerical Gradient Check (synthetic data: N=12, D=8, C=4, h=1e-5)")
    print("-" * 82)
    print(f"{'Param':<10} | {'Analytical':>16} | {'Numerical':>16} | {'Abs Diff':>12} | {'Rel Error':>12}")
    print("-" * 82)
    max_rel_err = 0.0
    for row in checks:
        max_rel_err = max(max_rel_err, row["rel_error"])
        print(
            f"{row['param']:<10} | {row['analytical']:>16.9e} | {row['numerical']:>16.9e} | "
            f"{row['abs_diff']:>12.3e} | {row['rel_error']:>12.3e}"
        )
    print(f"Max relative error: {max_rel_err:.3e} (tolerance: {max_rel_tol:.1e})")

    if max_rel_err >= max_rel_tol:
        raise AssertionError(
            f"Gradient check failed! max_rel_err={max_rel_err:.3e} >= {max_rel_tol:.1e}"
        )
    print("Gradient check PASSED.\n")
    return checks


def plot_loss_curves(history, save_path):
    """Plot training and validation cross-entropy loss per epoch."""
    epochs = np.arange(1, len(history["train_losses"]) + 1)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(epochs, history["train_losses"], "o-", linewidth=2.0, markersize=6, label="Training loss")
    ax.plot(epochs, history["val_losses"], "s-", linewidth=2.0, markersize=6, label="Validation loss")
    ax.set_title("MNIST Softmax Regression: Training vs. Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_val_accuracy(history, save_path):
    """Plot validation accuracy per epoch."""
    epochs = np.arange(1, len(history["val_accuracies"]) + 1)
    val_pct = [acc * 100.0 for acc in history["val_accuracies"]]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(epochs, val_pct, "o-", color="#2ca02c", linewidth=2.0, markersize=6, label="Validation accuracy")
    for ep, pct in zip(epochs, val_pct):
        ax.annotate(f"{pct:.2f}%", (ep, pct), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax.set_title("MNIST Softmax Regression: Validation Accuracy vs. Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(epochs)
    ax.set_ylim(min(val_pct) - 1.5, min(100.0, max(val_pct) + 1.5))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_digit_grid(X, y_true, y_pred, probs, indices, title, save_path, rows=3, cols=4):
    """Plot a grid of digit images with true label, predicted label, and confidence."""
    count = min(rows * cols, len(indices))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.5))
    for ax in axes.flat:
        ax.axis("off")

    for ax, idx in zip(axes.flat, indices[:count]):
        img = X[idx].reshape(28, 28)
        t = int(y_true[idx])
        p = int(y_pred[idx])
        conf = probs[idx, p] * 100.0
        color = "#1b7837" if t == p else "#b2182b"
        ax.imshow(img, cmap="gray")
        ax.set_title(f"True: {t} | Pred: {p}\n({conf:.1f}%)", fontsize=9.5, color=color)

    fig.suptitle(title, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_selected_probabilities(X, y_true, y_pred, probs, indices, save_path):
    """Plot digit images side-by-side with their predicted 10-class probability bars."""
    n = len(indices)
    fig, axes = plt.subplots(n, 2, figsize=(8.2, n * 2.1), gridspec_kw={"width_ratios": [1, 3]})
    if n == 1:
        axes = np.array([axes])

    classes = np.arange(10)
    for row_axes, idx in zip(axes, indices):
        ax_img, ax_bar = row_axes
        t = int(y_true[idx])
        p = int(y_pred[idx])

        ax_img.imshow(X[idx].reshape(28, 28), cmap="gray")
        ax_img.set_title(f"Idx {idx}\nTrue: {t} | Pred: {p}", fontsize=9)
        ax_img.axis("off")

        colors = ["#1b7837" if c == t else ("#b2182b" if c == p and p != t else "#9ecae1") for c in classes]
        ax_bar.bar(classes, probs[idx], color=colors, edgecolor="black", linewidth=0.4)
        ax_bar.set_xticks(classes)
        ax_bar.set_ylim(0, 1.05)
        ax_bar.set_ylabel("Probability")
        ax_bar.set_xlabel("Digit class")
        ax_bar.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Predicted Probability Distributions (green = true, red = wrong prediction)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    seed = 42

    # Part 5: Mandatory numerical gradient check before training on MNIST
    run_gradient_check_demo(seed=seed, h=1e-5, max_rel_tol=1e-6)

    # Part 1: Load and preprocess MNIST
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_data(seed=seed)
    print("Dataset dimensions:")
    print(f"  X_train: {X_train.shape} ({X_train.dtype}, [{X_train.min():.1f}, {X_train.max():.1f}]) | y_train: {y_train.shape}")
    print(f"  X_val:   {X_val.shape} ({X_val.dtype}, [{X_val.min():.1f}, {X_val.max():.1f}]) | y_val:   {y_val.shape}")
    print(f"  X_test:  {X_test.shape} ({X_test.dtype}, [{X_test.min():.1f}, {X_test.max():.1f}]) | y_test:  {y_test.shape}")

    # Part 6: Train Softmax Regression with mini-batch SGD
    batch_size = 128
    lr = 0.1
    epochs = 5
    model = SoftmaxRegression(num_features=784, num_classes=10, seed=seed, weight_scale=0.01)

    print(f"\nTraining Softmax Regression (batch_size={batch_size}, lr={lr}, epochs={epochs}, seed={seed})...")
    history = model.fit_minibatch_sgd(
        X_train,
        y_train,
        X_val=X_val,
        y_val=y_val,
        batch_size=batch_size,
        lr=lr,
        epochs=epochs,
        seed=seed,
    )

    print("-" * 68)
    print(f"{'Epoch':>5} | {'Train Loss':>11} | {'Val Loss':>11} | {'Val Acc':>10} | {'Time (s)':>10}")
    print("-" * 68)
    for ep in range(epochs):
        print(
            f"{ep + 1:>5} | {history['train_losses'][ep]:>11.4f} | "
            f"{history['val_losses'][ep]:>11.4f} | "
            f"{history['val_accuracies'][ep] * 100:>9.2f}% | "
            f"{history['epoch_seconds'][ep]:>10.2f}"
        )
    print(f"Total training time: {history['duration_seconds']:.2f} s")

    # Part 7: Final evaluation on untouched 10,000-example test set
    test_probs = model.predict_proba(X_test)
    test_preds = np.argmax(test_probs, axis=1)
    test_acc = float(np.mean(test_preds == y_test))
    test_loss = model.compute_loss(X_test, y_test)
    print(f"\nUntouched Test Set (N={len(y_test)}): Loss = {test_loss:.4f} | Accuracy = {test_acc * 100:.2f}%")

    correct_idx = np.where(test_preds == y_test)[0]
    incorrect_idx = np.where(test_preds != y_test)[0]
    print(f"Correct: {len(correct_idx)} / {len(y_test)} | Incorrect: {len(incorrect_idx)} / {len(y_test)}")

    selected = [int(correct_idx[0]), int(correct_idx[1]), int(incorrect_idx[0]), int(incorrect_idx[1])]
    print("\nPredicted probability distributions for selected test examples:")
    for idx in selected:
        p_str = " ".join(f"{c}:{test_probs[idx, c]:.3f}" for c in range(10))
        print(f"  Idx {idx:>4} (true={y_test[idx]}, pred={test_preds[idx]}): [{p_str}]")

    # Part 8: Save plots
    plot_loss_curves(history, PLOTS_DIR / "loss_vs_epoch.png")
    plot_val_accuracy(history, PLOTS_DIR / "val_accuracy_vs_epoch.png")
    plot_digit_grid(
        X_test,
        y_test,
        test_preds,
        test_probs,
        correct_idx[:12],
        f"Correctly Classified Test Digits (Test Acc: {test_acc * 100:.2f}%)",
        PLOTS_DIR / "correct_predictions.png",
    )
    plot_digit_grid(
        X_test,
        y_test,
        test_preds,
        test_probs,
        incorrect_idx[:12],
        "Incorrectly Classified Test Digits (Softmax Regression)",
        PLOTS_DIR / "incorrect_predictions.png",
    )
    plot_selected_probabilities(
        X_test,
        y_test,
        test_preds,
        test_probs,
        selected,
        PLOTS_DIR / "selected_probabilities.png",
    )
    print(f"\nSaved Day 4 plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
