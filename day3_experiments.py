"""Day 3 experiments: learning-rate sensitivity, momentum beta, and steepness."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from optimizers import adam, f, grad, gradient_descent, momentum
from plot_gd import compute_contour_grid, format_coord

PLOTS_DIR = Path(__file__).resolve().parent / "plots" / "day3"


def f_steep(p):
    """Evaluate the steeper quadratic objective f(x, y) = x^2 + 100y^2."""
    x, y = p
    return float(x**2 + 100 * y**2)


def grad_steep(p):
    """Return the gradient of f(x, y) = x^2 + 100y^2, which is (2x, 200y)."""
    x, y = p
    return np.array([2 * x, 200 * y], dtype=float)


def first_non_finite_index(path, losses):
    """Return the first step index containing inf/nan, or None if all finite."""
    bad_path = ~np.all(np.isfinite(path), axis=1)
    bad_loss = ~np.isfinite(losses)
    bad = bad_path | bad_loss
    if np.any(bad):
        return int(np.argmax(bad))
    return None


def count_sign_flips(values):
    """Count sign changes between consecutive nonzero finite values."""
    finite_vals = values[np.isfinite(values)]
    nonzero = finite_vals[finite_vals != 0.0]
    if len(nonzero) < 2:
        return 0
    signs = np.sign(nonzero)
    return int(np.sum(signs[1:] != signs[:-1]))


def classify_run(path, losses, converge_tol=1e-2):
    """Classify an optimization run as converged, oscillated, or diverged.

    Returns
    -------
    status : str
        Human-readable label describing the observed behavior.
    has_non_finite : bool
        True if any parameter or loss value became inf or nan.
    """
    bad_idx = first_non_finite_index(path, losses)
    has_non_finite = bad_idx is not None
    if has_non_finite:
        return "diverged (overflow)", True

    initial_loss = float(losses[0])
    final_loss = float(losses[-1])
    y_flips = count_sign_flips(path[:, 1])
    x_flips = count_sign_flips(path[:, 0])
    total_flips = x_flips + y_flips
    loss_diffs = np.diff(losses)
    had_loss_increase = bool(np.any(loss_diffs > 1e-12))

    if final_loss > initial_loss * 1.05:
        return "diverged", False

    if final_loss <= converge_tol:
        if total_flips >= 2:
            return "converged (oscillatory)", False
        return "converged", False

    # Not yet at convergence threshold: distinguish oscillation from slow monotone decay
    if total_flips >= 4 or (had_loss_increase and y_flips >= 2):
        # Check if y is effectively stuck at constant amplitude (e.g. boundary lr=0.10)
        tail_abs_y = np.abs(path[len(path) // 2 :, 1])
        if np.max(tail_abs_y) > 0 and (np.max(tail_abs_y) - np.min(tail_abs_y)) < 1e-6 * np.max(tail_abs_y):
            return "oscillated (persistent)", False
        return "oscillated", False

    if not had_loss_increase and final_loss < initial_loss:
        return "decreasing (not yet converged)", False

    return "oscillated", False


def run_single(optimizer_fn, start, lr, steps, loss_fn, grad_fn, **kwargs):
    """Run one optimizer experiment safely and collect structured metrics."""
    with np.errstate(over="ignore", invalid="ignore"):
        path, losses = optimizer_fn(
            start, lr=lr, steps=steps, loss_fn=loss_fn, grad_fn=grad_fn, **kwargs
        )

    status, has_non_finite = classify_run(path, losses)
    finite_losses = losses[np.isfinite(losses)]
    min_loss = float(np.min(finite_losses)) if len(finite_losses) > 0 else float("nan")
    final_loss = float(losses[-1])
    bad_idx = first_non_finite_index(path, losses)

    return {
        "lr": lr,
        "path": path,
        "losses": losses,
        "initial_loss": float(losses[0]),
        "final_loss": final_loss,
        "min_loss": min_loss,
        "final_x": float(path[-1, 0]),
        "final_y": float(path[-1, 1]),
        "status": status,
        "non_finite": has_non_finite,
        "first_non_finite_step": bad_idx,
        "y_flips": count_sign_flips(path[:, 1]),
        "kwargs": kwargs,
    }


def format_loss(value):
    """Format finite losses cleanly and label inf/nan explicitly."""
    if np.isnan(value):
        return "nan"
    if np.isposinf(value):
        return "inf"
    if np.isneginf(value):
        return "-inf"
    return format_coord(value)


def print_result_table(title, rows, label_key="lr", label_header="lr"):
    """Print a clean markdown-friendly summary table to stdout."""
    print(f"\n{title}")
    print("-" * 116)
    print(
        f"{'Optimizer':<12} | {label_header:>7} | {'Initial':>9} | {'Final':>10} | "
        f"{'Min loss':>10} | {'Final (x, y)':>23} | {'Non-fin':>7} | {'Status'}"
    )
    print("-" * 116)
    for opt_name, r in rows:
        coords = f"({format_loss(r['final_x'])}, {format_loss(r['final_y'])})"
        print(
            f"{opt_name:<12} | {r[label_key]:>7g} | {format_loss(r['initial_loss']):>9} | "
            f"{format_loss(r['final_loss']):>10} | {format_loss(r['min_loss']):>10} | "
            f"{coords:>23} | {str(r['non_finite']):>7} | {r['status']}"
        )


def plot_lr_vs_final_loss(exp_a_results, save_path):
    """Plot learning rate vs. final loss for all three optimizers (Experiment A)."""
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    styles = {
        "GD": ("#1f77b4", "o", "-"),
        "Momentum": ("#ff7f0e", "s", "-"),
        "Adam": ("#2ca02c", "^", "-"),
    }

    # Collect finite positive final losses to set clean log-scale limits
    all_finite_pos = []
    for opt_results in exp_a_results.values():
        for r in opt_results:
            if np.isfinite(r["final_loss"]) and r["final_loss"] > 0:
                all_finite_pos.append(r["final_loss"])

    y_min = min(all_finite_pos) * 0.3
    y_max = max(all_finite_pos) * 10.0
    overflow_y = y_max * 0.55

    for opt_name, opt_results in exp_a_results.items():
        color, marker, ls = styles[opt_name]
        lrs_fin, losses_fin = [], []
        lrs_bad = []

        for r in opt_results:
            if r["non_finite"] or not np.isfinite(r["final_loss"]):
                lrs_bad.append(r["lr"])
            else:
                lrs_fin.append(r["lr"])
                losses_fin.append(r["final_loss"])

        if lrs_fin:
            ax.semilogy(
                lrs_fin,
                losses_fin,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=1.8,
                markersize=6.5,
                label=opt_name,
            )
        if lrs_bad:
            ax.semilogy(
                lrs_bad,
                [overflow_y] * len(lrs_bad),
                color=color,
                marker="X",
                linestyle="None",
                markersize=10,
                label=f"{opt_name} (overflow / non-finite)",
            )
            for lr_bad in lrs_bad:
                ax.annotate(
                    "inf/nan",
                    xy=(lr_bad, overflow_y),
                    xytext=(0, -14),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=color,
                )

    ax.axvline(0.10, color="#1f77b4", linestyle="--", alpha=0.6, label="GD stability limit (lr = 0.10)")
    ax.set_title("Experiment A: Learning Rate vs. Final Loss on f(x, y) = x² + 10y² (100 steps)")
    ax.set_xlabel("Learning rate (lr)")
    ax.set_ylabel("Final loss f(x, y) [log scale]")
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([0.001, 0.01, 0.05, 0.09, 0.10, 0.11])
    ax.set_xticklabels(["0.001", "0.01", "0.05", "0.09", "0.10", "0.11"], rotation=30)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_loss_vs_iter_by_lr(exp_a_results, steps, save_path):
    """Plot log-scale loss vs. iteration for each optimizer across learning rates."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=False)
    lr_colors = {
        0.001: "#4e79a7",
        0.01: "#59a14f",
        0.05: "#f28e2b",
        0.09: "#9c755f",
        0.10: "#b07aa1",
        0.11: "#e15759",
    }
    step_idx = np.arange(steps + 1)

    for ax, (opt_name, opt_results) in zip(axes, exp_a_results.items()):
        for r in opt_results:
            lr = r["lr"]
            losses = r["losses"]
            color = lr_colors[lr]
            bad_idx = r["first_non_finite_step"]

            if bad_idx is not None:
                valid_x = step_idx[:bad_idx]
                valid_y = losses[:bad_idx]
                ax.semilogy(
                    valid_x,
                    valid_y,
                    color=color,
                    linewidth=1.5,
                    linestyle="--",
                    label=f"lr={lr} (overflow @ step {bad_idx})",
                )
                if len(valid_x) > 0:
                    ax.plot(valid_x[-1], valid_y[-1], "X", color=color, markersize=7)
            else:
                ls = "--" if r["status"].startswith("diverged") else "-"
                suffix = " (div)" if r["status"].startswith("diverged") else ""
                if r["status"] == "oscillated (persistent)":
                    suffix = " (osc)"
                ax.semilogy(
                    step_idx,
                    losses,
                    color=color,
                    linewidth=1.6,
                    linestyle=ls,
                    label=f"lr={lr}{suffix}",
                )

        ax.set_title(opt_name)
        ax.set_xlabel("Iteration (step)")
        ax.set_ylabel("Loss f(x, y) [log scale]")
        ax.set_xlim(0, steps)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7.5, loc="best")

    fig.suptitle(
        "Experiment A: Loss vs. Iteration Across Learning Rates on f(x, y) = x² + 10y²",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_momentum_beta_comparison(exp_b_results, steps, save_path):
    """Plot loss curves and contour trajectories for Momentum beta sensitivity."""
    fig, (ax_loss, ax_traj) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    beta_colors = {
        0.0: "#4e79a7",
        0.5: "#59a14f",
        0.9: "#f28e2b",
        0.99: "#e15759",
    }
    step_idx = np.arange(steps + 1)

    for r in exp_b_results:
        beta = r["beta"]
        color = beta_colors[beta]
        ax_loss.semilogy(
            step_idx,
            r["losses"],
            color=color,
            linewidth=1.8,
            label=f"beta={beta} (final={format_loss(r['final_loss'])})",
        )

    ax_loss.set_title("Loss vs. Iteration by Momentum beta (lr=0.01)")
    ax_loss.set_xlabel("Iteration (step)")
    ax_loss.set_ylabel("Loss f(x, y) [log scale]")
    ax_loss.set_xlim(0, steps)
    ax_loss.grid(True, which="both", alpha=0.25)
    ax_loss.legend(fontsize=8.5, loc="best")

    # Contour plot of all beta trajectories
    all_pts = np.vstack([r["path"] for r in exp_b_results])
    x_min = min(-10.0, all_pts[:, 0].min() - 1.0)
    x_max = max(10.0, all_pts[:, 0].max() + 1.0)
    y_min = min(-4.5, all_pts[:, 1].min() - 0.6)
    y_max = max(4.5, all_pts[:, 1].max() + 0.6)

    xs = np.linspace(x_min, x_max, 300)
    ys = np.linspace(y_min, y_max, 300)
    X, Y = np.meshgrid(xs, ys)
    Z = X**2 + 10.0 * Y**2
    ax_traj.contour(X, Y, Z, levels=np.geomspace(0.5, Z.max(), 20), cmap="viridis", alpha=0.4)

    for r in exp_b_results:
        beta = r["beta"]
        color = beta_colors[beta]
        p = r["path"]
        ax_traj.plot(p[:, 0], p[:, 1], "-", color=color, linewidth=1.4, alpha=0.9, label=f"beta={beta}")

    ax_traj.plot(8, 3, "s", color="black", markersize=7, zorder=5, label="Start (8, 3)")
    ax_traj.plot(0, 0, "*", color="gold", markeredgecolor="black", markersize=13, zorder=6, label="Minimum (0, 0)")
    ax_traj.set_title("Trajectories on f(x, y) = x² + 10y² (100 steps)")
    ax_traj.set_xlabel("x")
    ax_traj.set_ylabel("y")
    ax_traj.set_xlim(x_min, x_max)
    ax_traj.set_ylim(y_min, y_max)
    ax_traj.set_aspect("equal")
    ax_traj.grid(True, alpha=0.25)
    ax_traj.legend(fontsize=8, loc="lower left")

    fig.suptitle("Experiment B: Momentum Beta Sensitivity (start=(8, 3), lr=0.01, 100 steps)", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_steepness_comparison(exp_a_results, exp_c_results, save_path):
    """Compare optimizer final loss across lr on x²+10y² vs x²+100y²."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=False)
    styles = {
        "GD": ("#1f77b4", "o"),
        "Momentum": ("#ff7f0e", "s"),
        "Adam": ("#2ca02c", "^"),
    }

    panels = [
        (
            axes[0],
            exp_a_results,
            "f(x, y) = x² + 10y²",
            0.10,
            [0.001, 0.01, 0.05, 0.09, 0.10, 0.11],
        ),
        (
            axes[1],
            exp_c_results,
            "f(x, y) = x² + 100y²",
            0.01,
            [0.001, 0.005, 0.009, 0.01, 0.011],
        ),
    ]

    for ax, dataset, obj_label, gd_limit, lrs in panels:
        finite_pos = [
            r["final_loss"]
            for opt_res in dataset.values()
            for r in opt_res
            if np.isfinite(r["final_loss"]) and r["final_loss"] > 0
        ]
        y_min = min(finite_pos) * 0.3
        y_max = max(finite_pos) * 12.0
        overflow_y = y_max * 0.5

        for opt_name, opt_res in dataset.items():
            color, marker = styles[opt_name]
            lrs_fin = [r["lr"] for r in opt_res if np.isfinite(r["final_loss"])]
            losses_fin = [r["final_loss"] for r in opt_res if np.isfinite(r["final_loss"])]
            lrs_bad = [r["lr"] for r in opt_res if not np.isfinite(r["final_loss"])]

            if lrs_fin:
                ax.semilogy(
                    lrs_fin,
                    losses_fin,
                    color=color,
                    marker=marker,
                    linewidth=1.8,
                    markersize=6.5,
                    label=opt_name,
                )
            if lrs_bad:
                ax.semilogy(
                    lrs_bad,
                    [overflow_y] * len(lrs_bad),
                    color=color,
                    marker="X",
                    linestyle="None",
                    markersize=10,
                    label=f"{opt_name} (overflow)",
                )

        ax.axvline(gd_limit, color="#1f77b4", linestyle="--", alpha=0.65, label=f"GD limit (lr={gd_limit})")
        ax.set_title(f"{obj_label} (100 steps)")
        ax.set_xlabel("Learning rate (lr)")
        ax.set_ylabel("Final loss [log scale]")
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(lrs)
        ax.set_xticklabels([f"{x:g}" for x in lrs], rotation=30)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle(
        "Experiment C: Objective Steepness Comparison — x² + 10y² vs. x² + 100y²",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    start = (8, 3)
    steps = 100
    momentum_beta = 0.9
    adam_cfg = {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}

    optimizers_map = {
        "GD": (gradient_descent, {}),
        "Momentum": (momentum, {"beta": momentum_beta}),
        "Adam": (adam, adam_cfg),
    }

    # --- Experiment A: Learning-rate sensitivity on f(x, y) = x^2 + 10y^2 ---
    lrs_a = [0.001, 0.01, 0.05, 0.09, 0.10, 0.11]
    exp_a_results = {name: [] for name in optimizers_map}
    exp_a_rows = []
    for name, (opt_fn, kw) in optimizers_map.items():
        for lr in lrs_a:
            res = run_single(opt_fn, start, lr, steps, f, grad, **kw)
            exp_a_results[name].append(res)
            exp_a_rows.append((name, res))

    print_result_table(
        "Experiment A — Learning-Rate Sensitivity on f(x, y) = x² + 10y² (start=(8, 3), steps=100)",
        exp_a_rows,
    )

    # --- Experiment B: Momentum beta sensitivity on f(x, y) = x^2 + 10y^2 ---
    betas = [0.0, 0.5, 0.9, 0.99]
    exp_b_results = []
    exp_b_rows = []
    for beta in betas:
        res = run_single(momentum, start, 0.01, steps, f, grad, beta=beta)
        res["beta"] = beta
        exp_b_results.append(res)
        exp_b_rows.append(("Momentum", res))

    print_result_table(
        "Experiment B — Momentum Beta Sensitivity on f(x, y) = x² + 10y² (start=(8, 3), lr=0.01, steps=100)",
        exp_b_rows,
        label_key="beta",
        label_header="beta",
    )

    # --- Experiment C: Increased steepness f(x, y) = x^2 + 100y^2 ---
    lrs_c = [0.001, 0.005, 0.009, 0.01, 0.011]
    exp_c_results = {name: [] for name in optimizers_map}
    exp_c_rows = []
    for name, (opt_fn, kw) in optimizers_map.items():
        for lr in lrs_c:
            res = run_single(opt_fn, start, lr, steps, f_steep, grad_steep, **kw)
            exp_c_results[name].append(res)
            exp_c_rows.append((name, res))

    print_result_table(
        "Experiment C — Steep Objective f(x, y) = x² + 100y² (start=(8, 3), steps=100)",
        exp_c_rows,
    )

    # Generate all 4 Day 3 plots
    plot_lr_vs_final_loss(exp_a_results, PLOTS_DIR / "lr_vs_final_loss.png")
    plot_loss_vs_iter_by_lr(exp_a_results, steps, PLOTS_DIR / "loss_vs_iteration_by_lr.png")
    plot_momentum_beta_comparison(exp_b_results, steps, PLOTS_DIR / "momentum_beta_comparison.png")
    plot_steepness_comparison(exp_a_results, exp_c_results, PLOTS_DIR / "objective_steepness_comparison.png")
    print(f"\nSaved Day 3 plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
