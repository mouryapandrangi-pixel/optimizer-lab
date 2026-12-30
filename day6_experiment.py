"""Day 6: Controlled experimental comparison of SGD, Momentum, and Adam on MNIST."""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from neural_network import OneHiddenLayerNN
from nn_optimizers import (
    build_optimizer,
    generate_epoch_permutations,
    get_model_params,
    select_best_learning_rate,
    set_model_params,
)

ROOT_DIR = Path(__file__).resolve().parent
DATA_CACHE = ROOT_DIR / "data" / "mnist_splits.npz"
PLOTS_DIR = ROOT_DIR / "plots" / "day6"

SEEDS = [42, 123, 2026]
BATCH_SIZE = 128
LR_SEARCH_EPOCHS = 5
FINAL_EPOCHS = 10
DAY5_SINGLE_RUN_TEST_ACC = 94.87

LR_GRIDS = {
    "SGD": [0.01, 0.05, 0.1, 0.2],
    "Momentum": [0.001, 0.01, 0.05, 0.1],
    "Adam": [0.0001, 0.0003, 0.001, 0.003, 0.01],
}

OPT_COLORS = {
    "SGD": "#1f77b4",
    "Momentum": "#ff7f0e",
    "Adam": "#2ca02c",
}


def load_cached_mnist():
    """Load the exact cached Day 4 MNIST split without re-downloading or re-splitting."""
    if not DATA_CACHE.exists():
        raise FileNotFoundError(f"Expected cached MNIST split at {DATA_CACHE}.")
    data = np.load(DATA_CACHE)
    return (
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        data["X_test"],
        data["y_test"],
    )


def train_one_run(
    init_params,
    optimizer,
    X_train,
    y_train,
    X_val,
    y_val,
    epoch_perms,
    batch_size=BATCH_SIZE,
):
    """Train a fresh 784->64->10 network from init_params with fixed batch permutations."""
    model = OneHiddenLayerNN(input_dim=784, hidden_dim=64, num_classes=10, seed=0)
    set_model_params(model, init_params)

    n_train = X_train.shape[0]
    history = {
        "train_losses": [],
        "val_losses": [],
        "train_accuracies": [],
        "val_accuracies": [],
        "epoch_seconds": [],
        "duration_seconds": 0.0,
        "num_updates": 0,
        "has_non_finite": False,
        "converged": False,
        "error": None,
    }

    start_total = time.perf_counter()
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            for perm in epoch_perms:
                ep_start = time.perf_counter()
                for i in range(0, n_train, batch_size):
                    idx = perm[i : i + batch_size]
                    dW1, db1, dW2, db2 = model.compute_gradients(X_train[idx], y_train[idx])
                    params = get_model_params(model)
                    grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
                    updated = optimizer.step(params, grads)
                    set_model_params(model, updated)

                train_loss = model.compute_loss(X_train, y_train)
                val_loss = model.compute_loss(X_val, y_val)
                if not (np.isfinite(train_loss) and np.isfinite(val_loss)):
                    raise FloatingPointError("Encountered non-finite epoch loss.")

                train_acc = model.accuracy(X_train, y_train)
                val_acc = model.accuracy(X_val, y_val)

                history["train_losses"].append(float(train_loss))
                history["val_losses"].append(float(val_loss))
                history["train_accuracies"].append(float(train_acc))
                history["val_accuracies"].append(float(val_acc))
                history["epoch_seconds"].append(float(time.perf_counter() - ep_start))
    except FloatingPointError as exc:
        history["has_non_finite"] = True
        history["error"] = str(exc)

    history["duration_seconds"] = float(time.perf_counter() - start_total)
    history["num_updates"] = int(optimizer.num_steps)
    if not history["has_non_finite"] and len(history["val_losses"]) == len(epoch_perms):
        history["converged"] = bool(history["val_losses"][-1] < 0.5)

    return model, history


def run_lr_search(X_train, y_train, X_val, y_val, init_params_by_seed, perms_by_seed):
    """Evaluate every optimizer's learning-rate grid on validation data only."""
    search_results = {}
    selected_lrs = {}

    print("=== PART 5: Learning-Rate Search (Validation Data Only) ===")
    print(f"Seeds: {SEEDS} | Batch size: {BATCH_SIZE} | Epochs: {LR_SEARCH_EPOCHS}")

    for opt_name, grid in LR_GRIDS.items():
        print(f"\n[{opt_name}]")
        print("-" * 82)
        print(f"{'lr':>8} | {'Mean Val Loss':>14} | {'Std Val Loss':>13} | {'Mean Val Acc':>13} | {'Status'}")
        print("-" * 82)

        entries = []
        for lr in grid:
            val_losses = []
            val_accs = []
            has_non_finite = False
            per_seed = {}

            for seed in SEEDS:
                opt = build_optimizer(opt_name, lr=lr)
                _, hist = train_one_run(
                    init_params_by_seed[seed],
                    opt,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    perms_by_seed[seed],
                )
                if hist["has_non_finite"]:
                    has_non_finite = True
                    per_seed[str(seed)] = {"final_val_loss": None, "final_val_acc": None, "non_finite": True}
                else:
                    fl = hist["val_losses"][-1]
                    fa = hist["val_accuracies"][-1]
                    val_losses.append(fl)
                    val_accs.append(fa)
                    per_seed[str(seed)] = {"final_val_loss": fl, "final_val_acc": fa, "non_finite": False}

            if has_non_finite or len(val_losses) != len(SEEDS):
                entry = {
                    "lr": lr,
                    "mean_val_loss": float("inf"),
                    "std_val_loss": float("nan"),
                    "mean_val_acc": float("nan"),
                    "std_val_acc": float("nan"),
                    "has_non_finite": True,
                    "per_seed": per_seed,
                }
                print(f"{lr:>8g} | {'inf/non-fin':>14} | {'—':>13} | {'—':>13} | non-finite / diverged")
            else:
                mean_vl = float(np.mean(val_losses))
                std_vl = float(np.std(val_losses, ddof=0))
                mean_va = float(np.mean(val_accs))
                std_va = float(np.std(val_accs, ddof=0))
                status = "diverged" if mean_vl > 2.3 else "finite"
                entry = {
                    "lr": lr,
                    "mean_val_loss": mean_vl,
                    "std_val_loss": std_vl,
                    "mean_val_acc": mean_va,
                    "std_val_acc": std_va,
                    "has_non_finite": False,
                    "per_seed": per_seed,
                }
                print(
                    f"{lr:>8g} | {mean_vl:>14.4f} | {std_vl:>13.4f} | "
                    f"{mean_va * 100:>12.2f}% | {status}"
                )

            entries.append(entry)

        best = select_best_learning_rate(entries)
        selected_lrs[opt_name] = best["lr"]
        search_results[opt_name] = entries
        print(f"-> Selected {opt_name} lr = {best['lr']} (mean val loss = {best['mean_val_loss']:.4f})")

    return search_results, selected_lrs


def run_final_comparison(
    X_train, y_train, X_val, y_val, X_test, y_test, selected_lrs, init_params_by_seed, perms_by_seed
):
    """Run 10-epoch controlled comparison across 3 seeds, then evaluate untouched test set."""
    final_results = {}

    print("\n=== PART 6 & 7: Final Controlled Comparison (10 Epochs, 3 Seeds) ===")
    for opt_name in ("SGD", "Momentum", "Adam"):
        lr = selected_lrs[opt_name]
        per_seed = {}
        print(f"\n[{opt_name} | lr={lr}]")
        print("-" * 86)
        print(
            f"{'Seed':>5} | {'Final Tr Loss':>13} | {'Final Va Loss':>13} | "
            f"{'Final Va Acc':>12} | {'Test Loss':>10} | {'Test Acc':>9} | {'Time (s)':>8}"
        )
        print("-" * 86)

        for seed in SEEDS:
            opt = build_optimizer(opt_name, lr=lr)
            model, hist = train_one_run(
                init_params_by_seed[seed],
                opt,
                X_train,
                y_train,
                X_val,
                y_val,
                perms_by_seed[seed],
            )
            # Untouched test-set evaluation happens ONLY after lr selection is locked
            test_loss = float(model.compute_loss(X_test, y_test))
            test_acc = float(model.accuracy(X_test, y_test))
            hist["test_loss"] = test_loss
            hist["test_accuracy"] = test_acc
            per_seed[str(seed)] = hist

            print(
                f"{seed:>5} | {hist['train_losses'][-1]:>13.4f} | "
                f"{hist['val_losses'][-1]:>13.4f} | {hist['val_accuracies'][-1] * 100:>11.2f}% | "
                f"{test_loss:>10.4f} | {test_acc * 100:>8.2f}% | {hist['duration_seconds']:>8.2f}"
            )

        # Aggregate per-epoch mean/std and final summary statistics
        tr_losses = np.array([per_seed[str(s)]["train_losses"] for s in SEEDS])
        va_losses = np.array([per_seed[str(s)]["val_losses"] for s in SEEDS])
        tr_accs = np.array([per_seed[str(s)]["train_accuracies"] for s in SEEDS])
        va_accs = np.array([per_seed[str(s)]["val_accuracies"] for s in SEEDS])
        ep_secs = np.array([per_seed[str(s)]["epoch_seconds"] for s in SEEDS])
        test_losses = np.array([per_seed[str(s)]["test_loss"] for s in SEEDS])
        test_accs = np.array([per_seed[str(s)]["test_accuracy"] for s in SEEDS])
        durations = np.array([per_seed[str(s)]["duration_seconds"] for s in SEEDS])

        summary = {
            "lr": lr,
            "mean_train_loss": tr_losses.mean(axis=0).tolist(),
            "std_train_loss": tr_losses.std(axis=0).tolist(),
            "mean_val_loss": va_losses.mean(axis=0).tolist(),
            "std_val_loss": va_losses.std(axis=0).tolist(),
            "mean_train_acc": tr_accs.mean(axis=0).tolist(),
            "std_train_acc": tr_accs.std(axis=0).tolist(),
            "mean_val_acc": va_accs.mean(axis=0).tolist(),
            "std_val_acc": va_accs.std(axis=0).tolist(),
            "mean_epoch_seconds": ep_secs.mean(axis=0).tolist(),
            "mean_test_loss": float(test_losses.mean()),
            "std_test_loss": float(test_losses.std()),
            "mean_test_acc": float(test_accs.mean()),
            "std_test_acc": float(test_accs.std()),
            "mean_duration_seconds": float(durations.mean()),
            "std_duration_seconds": float(durations.std()),
            "num_updates_per_run": int(per_seed[str(SEEDS[0])]["num_updates"]),
            "all_converged": bool(all(per_seed[str(s)]["converged"] for s in SEEDS)),
            "any_non_finite": bool(any(per_seed[str(s)]["has_non_finite"] for s in SEEDS)),
        }
        final_results[opt_name] = {"per_seed": per_seed, "summary": summary}

    print("\n=== AGGREGATE SUMMARY (Mean ± Std across 3 seeds) ===")
    print("-" * 100)
    print(
        f"{'Optimizer':<10} | {'lr':>6} | {'Val Loss (ep10)':>18} | {'Val Acc (ep10)':>16} | "
        f"{'Test Acc':>16} | {'Test Loss':>16} | {'Time (s)':>12}"
    )
    print("-" * 100)
    for opt_name in ("SGD", "Momentum", "Adam"):
        s = final_results[opt_name]["summary"]
        print(
            f"{opt_name:<10} | {s['lr']:>6g} | "
            f"{s['mean_val_loss'][-1]:.4f} ± {s['std_val_loss'][-1]:.4f} | "
            f"{s['mean_val_acc'][-1]*100:.2f}% ± {s['std_val_acc'][-1]*100:.2f}% | "
            f"{s['mean_test_acc']*100:.2f}% ± {s['std_test_acc']*100:.2f}% | "
            f"{s['mean_test_loss']:.4f} ± {s['std_test_loss']:.4f} | "
            f"{s['mean_duration_seconds']:.2f} ± {s['std_duration_seconds']:.2f}"
        )

    return final_results


def plot_mean_curve(final_results, mean_key, std_key, title, ylabel, save_path, scale=1.0, ref_line=None):
    epochs = np.arange(1, FINAL_EPOCHS + 1)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))

    for opt_name in ("SGD", "Momentum", "Adam"):
        s = final_results[opt_name]["summary"]
        mean = np.array(s[mean_key]) * scale
        std = np.array(s[std_key]) * scale
        color = OPT_COLORS[opt_name]
        ax.plot(epochs, mean, "o-", color=color, linewidth=2.0, markersize=5, label=f"{opt_name} (lr={s['lr']:g})")
        ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.16)

    if ref_line is not None:
        val, label = ref_line
        ax.axhline(val, color="black", linestyle="--", linewidth=1.3, alpha=0.75, label=label)

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_lr_comparison(search_results, selected_lrs, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))
    for ax, opt_name in zip(axes, ("SGD", "Momentum", "Adam")):
        entries = search_results[opt_name]
        color = OPT_COLORS[opt_name]
        fin_lrs = [e["lr"] for e in entries if not e["has_non_finite"]]
        fin_means = [e["mean_val_loss"] for e in entries if not e["has_non_finite"]]
        fin_stds = [e["std_val_loss"] for e in entries if not e["has_non_finite"]]
        bad_lrs = [e["lr"] for e in entries if e["has_non_finite"]]

        if fin_lrs:
            ax.errorbar(
                fin_lrs,
                fin_means,
                yerr=fin_stds,
                color=color,
                marker="o",
                linewidth=1.8,
                markersize=6,
                capsize=4,
                label="Mean val loss ± 1 std",
            )
            ax.set_yscale("log")
        ax.set_xscale("log")

        best_lr = selected_lrs[opt_name]
        best_entry = next(e for e in entries if e["lr"] == best_lr)
        ax.plot(
            best_lr,
            best_entry["mean_val_loss"],
            "*",
            color="gold",
            markeredgecolor="black",
            markersize=14,
            zorder=5,
            label=f"Selected lr={best_lr:g}",
        )

        if bad_lrs:
            top = max(fin_means) * 2.0 if fin_means else 10.0
            ax.plot(bad_lrs, [top] * len(bad_lrs), "X", color="red", markersize=10, label="Non-finite / overflow")

        ax.set_title(f"{opt_name} ({LR_SEARCH_EPOCHS} epochs, 3 seeds)")
        ax.set_xlabel("Learning rate [log scale]")
        ax.set_ylabel("Mean final validation loss [log scale]")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Day 6 Learning-Rate Search on Validation Set (Mean ± Std)", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_test_accuracy_by_seed(final_results, save_path):
    opt_names = ["SGD", "Momentum", "Adam"]
    x = np.arange(len(opt_names))
    width = 0.22

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for i, seed in enumerate(SEEDS):
        vals = [final_results[name]["per_seed"][str(seed)]["test_accuracy"] * 100.0 for name in opt_names]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, vals, width, label=f"Seed {seed}", alpha=0.88)
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}%", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)

    ax.axhline(
        DAY5_SINGLE_RUN_TEST_ACC,
        color="black",
        linestyle="--",
        linewidth=1.4,
        label=f"Day 5 SGD single run, 5 ep ({DAY5_SINGLE_RUN_TEST_ACC:.2f}%)",
    )
    all_vals = [
        final_results[name]["per_seed"][str(s)]["test_accuracy"] * 100.0
        for name in opt_names
        for s in SEEDS
    ]
    ax.set_ylim(min(min(all_vals), DAY5_SINGLE_RUN_TEST_ACC) - 1.5, min(100.0, max(all_vals) + 1.2))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(lr={final_results[n]['summary']['lr']:g})" for n in opt_names])
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Untouched Test-Set Accuracy Across Three Seeds (10 epochs)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_time(final_results, save_path):
    opt_names = ["SGD", "Momentum", "Adam"]
    means = [final_results[n]["summary"]["mean_duration_seconds"] for n in opt_names]
    stds = [final_results[n]["summary"]["std_duration_seconds"] for n in opt_names]
    colors = [OPT_COLORS[n] for n in opt_names]

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    bars = ax.bar(opt_names, means, yerr=stds, color=colors, capsize=6, alpha=0.9, edgecolor="black", linewidth=0.5)
    for bar, m, sd in zip(bars, means, stds):
        ax.annotate(f"{m:.2f} ± {sd:.2f}s", (bar.get_x() + bar.get_width() / 2, m + sd), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)

    ax.set_ylabel("Total training time (seconds)")
    ax.set_ylim(0, max(m + sd for m, sd in zip(means, stds)) * 1.25)
    ax.set_title("Training Time Comparison (10 epochs, batch size 128, mean ± std over 3 seeds)")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_summary_dashboard(final_results, save_path):
    opt_names = ["SGD", "Momentum", "Adam"]
    colors = [OPT_COLORS[n] for n in opt_names]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))

    metrics = [
        (
            axes[0, 0],
            "Mean Test Accuracy (%)",
            [final_results[n]["summary"]["mean_test_acc"] * 100.0 for n in opt_names],
            [final_results[n]["summary"]["std_test_acc"] * 100.0 for n in opt_names],
            "{:.2f}%",
            True,
        ),
        (
            axes[0, 1],
            "Mean Test Loss",
            [final_results[n]["summary"]["mean_test_loss"] for n in opt_names],
            [final_results[n]["summary"]["std_test_loss"] for n in opt_names],
            "{:.4f}",
            False,
        ),
        (
            axes[1, 0],
            "Mean Final Validation Loss (Epoch 10)",
            [final_results[n]["summary"]["mean_val_loss"][-1] for n in opt_names],
            [final_results[n]["summary"]["std_val_loss"][-1] for n in opt_names],
            "{:.4f}",
            False,
        ),
        (
            axes[1, 1],
            "Mean Training Time (s)",
            [final_results[n]["summary"]["mean_duration_seconds"] for n in opt_names],
            [final_results[n]["summary"]["std_duration_seconds"] for n in opt_names],
            "{:.2f}s",
            False,
        ),
    ]

    for ax, title, means, stds, fmt, is_acc in metrics:
        bars = ax.bar(opt_names, means, yerr=stds, color=colors, capsize=5, alpha=0.9, edgecolor="black", linewidth=0.5)
        for bar, m, sd in zip(bars, means, stds):
            ax.annotate(
                fmt.format(m),
                (bar.get_x() + bar.get_width() / 2, m + sd),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        if is_acc:
            ax.set_ylim(min(means) - 2.0, min(100.0, max(means) + 1.5))
        else:
            ax.set_ylim(0, max(m + sd for m, sd in zip(means, stds)) * 1.28)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Day 6 Optimizer Comparison Summary — 784→64→10 on MNIST (3 Seeds, 10 Epochs)", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train, X_val, y_val, X_test, y_test = load_cached_mnist()
    print(f"Loaded cached MNIST split: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    # Precompute identical initial parameters and epoch batch permutations per seed
    init_params_by_seed = {}
    search_perms_by_seed = {}
    final_perms_by_seed = {}
    for seed in SEEDS:
        base_model = OneHiddenLayerNN(input_dim=784, hidden_dim=64, num_classes=10, seed=seed)
        init_params_by_seed[seed] = get_model_params(base_model)
        search_perms_by_seed[seed] = generate_epoch_permutations(X_train.shape[0], LR_SEARCH_EPOCHS, seed)
        final_perms_by_seed[seed] = generate_epoch_permutations(X_train.shape[0], FINAL_EPOCHS, seed)

    # Part 5: Validation-only learning-rate search
    search_results, selected_lrs = run_lr_search(
        X_train, y_train, X_val, y_val, init_params_by_seed, search_perms_by_seed
    )

    # Parts 6 & 7: Controlled 10-epoch final comparison + untouched test evaluation
    final_results = run_final_comparison(
        X_train, y_train, X_val, y_val, X_test, y_test, selected_lrs, init_params_by_seed, final_perms_by_seed
    )

    # Save exact machine-readable results
    output_json = PLOTS_DIR / "day6_results.json"
    with output_json.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "seeds": SEEDS,
                "batch_size": BATCH_SIZE,
                "lr_search_epochs": LR_SEARCH_EPOCHS,
                "final_epochs": FINAL_EPOCHS,
                "lr_grids": LR_GRIDS,
                "selected_lrs": selected_lrs,
                "lr_search": search_results,
                "final_comparison": final_results,
            },
            fh,
            indent=2,
        )

    # Part 8: Generate all 7 required plots
    plot_mean_curve(
        final_results,
        "mean_train_loss",
        "std_train_loss",
        "Mean Training Loss vs. Epoch (784→64→10, ±1 std across 3 seeds)",
        "Training Cross-Entropy Loss",
        PLOTS_DIR / "mean_train_loss_vs_epoch.png",
    )
    plot_mean_curve(
        final_results,
        "mean_val_loss",
        "std_val_loss",
        "Mean Validation Loss vs. Epoch (784→64→10, ±1 std across 3 seeds)",
        "Validation Cross-Entropy Loss",
        PLOTS_DIR / "mean_val_loss_vs_epoch.png",
    )
    plot_mean_curve(
        final_results,
        "mean_val_acc",
        "std_val_acc",
        "Mean Validation Accuracy vs. Epoch (784→64→10, ±1 std across 3 seeds)",
        "Validation Accuracy (%)",
        PLOTS_DIR / "mean_val_accuracy_vs_epoch.png",
        scale=100.0,
        ref_line=(DAY5_SINGLE_RUN_TEST_ACC, f"Day 5 SGD single run test ({DAY5_SINGLE_RUN_TEST_ACC:.2f}%)"),
    )
    plot_lr_comparison(search_results, selected_lrs, PLOTS_DIR / "learning_rate_comparison.png")
    plot_test_accuracy_by_seed(final_results, PLOTS_DIR / "test_accuracy_by_seed.png")
    plot_training_time(final_results, PLOTS_DIR / "training_time_comparison.png")
    plot_summary_dashboard(final_results, PLOTS_DIR / "summary_comparison.png")

    print(f"\nSaved Day 6 plots and results JSON to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
