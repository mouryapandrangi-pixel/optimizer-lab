"""Day 5: Train and evaluate a 784->64->10 NumPy neural network on MNIST."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from neural_network import OneHiddenLayerNN, numerical_gradient_check_nn
from train_mnist import (
    CACHE_FILE,
    load_mnist_data,
    plot_digit_grid,
    plot_selected_probabilities,
)

PLOTS_DIR = Path(__file__).resolve().parent / "plots" / "day5"
DAY4_BASELINE_VAL_ACC = 90.88
DAY4_BASELINE_TEST_ACC = 91.63


def run_gradient_check_demo(seed=42, h=1e-5, max_rel_tol=1e-6):
    """Verify backpropagation against central finite differences on synthetic data."""
    rng = np.random.default_rng(seed)
    X_syn = rng.normal(0.0, 1.0, size=(8, 5))
    y_syn = rng.integers(0, 3, size=8)

    syn_model = OneHiddenLayerNN(input_dim=5, hidden_dim=4, num_classes=3, seed=seed)
    checks, min_abs_z1 = numerical_gradient_check_nn(syn_model, X_syn, y_syn, h=h)

    print(
        f"\nNumerical Gradient Check (synthetic: N=8, D=5, H=4, C=3, h={h}, "
        f"min|Z1|={min_abs_z1:.3e})"
    )
    print("-" * 82)
    print(f"{'Param':<10} | {'Analytical':>16} | {'Numerical':>16} | {'Abs Error':>12} | {'Rel Error':>12}")
    print("-" * 82)
    max_rel_err = 0.0
    for row in checks:
        max_rel_err = max(max_rel_err, row["rel_error"])
        print(
            f"{row['param']:<10} | {row['analytical']:>16.9e} | {row['numerical']:>16.9e} | "
            f"{row['abs_error']:>12.3e} | {row['rel_error']:>12.3e}"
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
    ax.set_title("MNIST 1-Hidden-Layer NN (784→64→10): Training vs. Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_val_accuracy(history, save_path):
    """Plot validation accuracy per epoch with Day 4 validation baseline reference."""
    epochs = np.arange(1, len(history["val_accuracies"]) + 1)
    val_pct = [acc * 100.0 for acc in history["val_accuracies"]]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(epochs, val_pct, "o-", color="#2ca02c", linewidth=2.0, markersize=6, label="NN validation accuracy")
    ax.axhline(
        DAY4_BASELINE_VAL_ACC,
        color="#1f77b4",
        linestyle="--",
        linewidth=1.5,
        label=f"Day 4 Softmax validation baseline ({DAY4_BASELINE_VAL_ACC:.2f}%)",
    )
    for ep, pct in zip(epochs, val_pct):
        ax.annotate(f"{pct:.2f}%", (ep, pct), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    low = min(min(val_pct), DAY4_BASELINE_VAL_ACC) - 1.5
    high = min(100.0, max(max(val_pct), DAY4_BASELINE_VAL_ACC) + 1.5)
    ax.set_title("MNIST 1-Hidden-Layer NN (784→64→10): Validation Accuracy vs. Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(epochs)
    ax.set_ylim(low, high)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    seed = 42

    # Ensure we strictly reuse the cached Day 4 MNIST split
    if not CACHE_FILE.exists():
        raise FileNotFoundError(
            f"Expected cached Day 4 MNIST splits at {CACHE_FILE}. Run train_mnist.py first."
        )

    # Part 6: Mandatory gradient check before training on MNIST
    run_gradient_check_demo(seed=seed, h=1e-5, max_rel_tol=1e-6)

    # Reuse exact cached Day 4 splits
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_data(seed=seed)
    print("Reusing cached Day 4 MNIST splits:")
    print(f"  X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")

    # Part 7: Build & train 784 -> 64 -> 10 neural network
    hidden_dim = 64
    batch_size = 128
    lr = 0.1
    epochs = 5
    model = OneHiddenLayerNN(input_dim=784, hidden_dim=hidden_dim, num_classes=10, seed=seed)
    print(
        f"\nModel architecture: 784 -> {hidden_dim} (ReLU) -> 10 (Softmax)\n"
        f"  W1: {model.W1.shape}, b1: {model.b1.shape}, W2: {model.W2.shape}, b2: {model.b2.shape}\n"
        f"  Trainable parameters: {model.parameter_count():,}"
    )

    print(f"\nTraining (batch_size={batch_size}, lr={lr}, epochs={epochs}, seed={seed})...")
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

    # Part 8: Evaluate once on the untouched 10,000-example test set
    test_probs = model.predict_proba(X_test)
    test_preds = np.argmax(test_probs, axis=1)
    test_acc = float(np.mean(test_preds == y_test)) * 100.0
    test_loss = model.compute_loss(X_test, y_test)
    correct_idx = np.where(test_preds == y_test)[0]
    incorrect_idx = np.where(test_preds != y_test)[0]

    delta_acc = test_acc - DAY4_BASELINE_TEST_ACC
    print(f"\nUntouched Test Set (N={len(y_test)}): Loss = {test_loss:.4f} | Accuracy = {test_acc:.2f}%")
    print(f"Correct: {len(correct_idx)} / {len(y_test)} | Incorrect: {len(incorrect_idx)} / {len(y_test)}")
    print(
        f"Comparison vs Day 4 Softmax Regression ({DAY4_BASELINE_TEST_ACC:.2f}%): "
        f"{delta_acc:+.2f} percentage points"
    )

    selected = [int(correct_idx[0]), int(correct_idx[1]), int(incorrect_idx[0]), int(incorrect_idx[1])]
    print("\nPredicted probability distributions for selected test examples:")
    for idx in selected:
        p_str = " ".join(f"{c}:{test_probs[idx, c]:.3f}" for c in range(10))
        print(f"  Idx {idx:>4} (true={y_test[idx]}, pred={test_preds[idx]}): [{p_str}]")

    # Part 9: Save all 5 visualizations in plots/day5/
    plot_loss_curves(history, PLOTS_DIR / "loss_vs_epoch.png")
    plot_val_accuracy(history, PLOTS_DIR / "val_accuracy_vs_epoch.png")
    plot_digit_grid(
        X_test,
        y_test,
        test_preds,
        test_probs,
        correct_idx[:12],
        f"Correctly Classified Test Digits — 1-Hidden-Layer NN (Test Acc: {test_acc:.2f}%)",
        PLOTS_DIR / "correct_predictions.png",
    )
    plot_digit_grid(
        X_test,
        y_test,
        test_preds,
        test_probs,
        incorrect_idx[:12],
        "Incorrectly Classified Test Digits — 1-Hidden-Layer NN",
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
    print(f"\nSaved Day 5 plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
