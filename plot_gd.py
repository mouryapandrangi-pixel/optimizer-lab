"""Run Day 1 Gradient Descent experiments and generate visualizations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from optimizers import f, gradient_descent

PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def compute_contour_grid(xlim, ylim, resolution=300):
    """Build (X, Y, Z) arrays for plotting contours of f(x, y)."""
    xs = np.linspace(xlim[0], xlim[1], resolution)
    ys = np.linspace(ylim[0], ylim[1], resolution)
    X, Y = np.meshgrid(xs, ys)
    # Reuse f() from optimizers.py on each grid point via array math
    Z = np.vectorize(lambda x, y: f((x, y)))(X, Y)
    return X, Y, Z


def plot_trajectory(ax, path, title, xlim=(-10, 10), ylim=(-5, 5), equal_aspect=False):
    """Plot contour lines of f(x, y) and a gradient descent path."""
    X, Y, Z = compute_contour_grid(xlim, ylim)

    levels = np.geomspace(0.5, Z.max(), 18)
    ax.contour(X, Y, Z, levels=levels, cmap="viridis", alpha=0.55)
    ax.plot(
        path[:, 0],
        path[:, 1],
        "o-",
        color="#d62728",
        markersize=3.5,
        linewidth=1.3,
        label="GD path",
    )

    start_x, start_y = path[0]
    ax.plot(
        start_x,
        start_y,
        "s",
        color="#1f77b4",
        markersize=7,
        label=f"Start ({start_x:g}, {start_y:g})",
    )
    ax.plot(
        0,
        0,
        "*",
        color="gold",
        markeredgecolor="black",
        markersize=12,
        label="Minimum (0, 0)",
    )

    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    if equal_aspect:
        ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")


def format_coord(value):
    """Format small nonzero values in scientific notation for readability."""
    if value == 0.0:
        return "0.0000"
    if abs(value) < 1e-3 or abs(value) >= 1e4:
        return f"{value:.2e}"
    return f"{value:.4f}"


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    start = (8, 3)
    steps = 50
    lrs = [0.01, 0.05, 0.09, 0.11]

    # Run all experiments once and store results for plotting and reporting
    results = {}
    for lr in lrs:
        path, losses = gradient_descent(start, lr=lr, steps=steps)
        results[lr] = (path, losses)

    # Print formatted experiment summary
    print(f"Gradient Descent Summary (start={start}, steps={steps})")
    print("-" * 92)
    print(
        f"{'lr':>5} | {'x mult':>7} | {'y mult':>7} | "
        f"{'initial loss':>12} | {'final loss':>12} | {'final (x, y)':>28}"
    )
    print("-" * 92)
    for lr in lrs:
        path, losses = results[lr]
        final_x, final_y = path[-1]
        print(
            f"{lr:>5.2f} | {1 - 2 * lr:>7.2f} | {1 - 20 * lr:>7.2f} | "
            f"{losses[0]:>12.4f} | {format_coord(losses[-1]):>12} | "
            f"({format_coord(final_x):>11}, {format_coord(final_y):>11})"
        )

    # 1. Single contour plot for lr = 0.05 (equal aspect shows perpendicular first step)
    path_005, losses_005 = results[0.05]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    plot_trajectory(
        ax,
        path_005,
        f"Gradient Descent Trajectory on f(x, y) = x² + 10y² (lr=0.05, {steps} steps)\n"
        f"Final point: ({format_coord(path_005[-1, 0])}, {format_coord(path_005[-1, 1])}) | "
        f"Final loss: {format_coord(losses_005[-1])}",
        equal_aspect=True,
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gd_lr_0.05_contour.png", dpi=150)
    plt.close(fig)

    # 2. Loss vs. iteration plot (log scale so both decay and explosion are clear)
    step_idx = np.arange(steps + 1)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    styles = {
        0.01: ("#1f77b4", "-", "o"),
        0.05: ("#ff7f0e", "-", "s"),
        0.09: ("#2ca02c", "--", "^"),
        0.11: ("#d62728", "-", "x"),
    }
    for lr in lrs:
        _, losses = results[lr]
        color, linestyle, marker = styles[lr]
        ax.semilogy(
            step_idx,
            losses,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markevery=5,
            markersize=4.5,
            linewidth=1.8,
            label=f"lr = {lr} (final loss = {format_coord(losses[-1])})",
        )

    ax.set_title("Loss f(x, y) vs. Iteration (log scale)")
    ax.set_xlabel("Iteration (step)")
    ax.set_ylabel("Loss f(x, y) = x² + 10y²")
    ax.set_xlim(0, steps)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gd_loss_vs_iteration.png", dpi=150)
    plt.close(fig)

    # 3. 2x2 comparison of trajectories across all four learning rates
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, lr in zip(axes.flat, lrs):
        path, losses = results[lr]
        y_mult = 1 - 20 * lr
        final_x, final_y = path[-1]

        if lr == 0.11:
            sub_path = path[:16]
            title = (
                f"lr = {lr} (y mult = {y_mult:.2f}, diverges)\n"
                f"First 15 steps shown | Step 50: ({format_coord(final_x)}, {format_coord(final_y)})"
            )
            plot_trajectory(ax, sub_path, title, xlim=(-10, 10), ylim=(-50, 50))
        else:
            title = (
                f"lr = {lr} (y mult = {y_mult:.2f})\n"
                f"Final: ({format_coord(final_x)}, {format_coord(final_y)}) | "
                f"Loss: {format_coord(losses[-1])}"
            )
            plot_trajectory(ax, path, title, equal_aspect=True)

    fig.suptitle(
        f"Effect of Learning Rate on f(x, y) = x² + 10y² ({steps} steps from {start})",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gd_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Log plot of |y| over iterations
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for lr in lrs:
        path, _ = results[lr]
        abs_y = np.abs(path[:, 1])
        color, linestyle, marker = styles[lr]
        y_mult = 1 - 20 * lr

        if lr == 0.05:
            # Plot only positive points; annotate exact hit at y = 0 on step 1
            ax.semilogy(
                [0],
                [abs_y[0]],
                color=color,
                marker=marker,
                markersize=7,
                linewidth=1.8,
                label=f"lr = {lr} (1 - 20·lr = {y_mult:.2f}; y = 0 from step 1 onward)",
            )
            ax.annotate(
                "Hits y = 0 exactly\non step 1 (log(0) = -∞)",
                xy=(0, abs_y[0]),
                xytext=(1.5, 0.03),
                fontsize=8.5,
                color=color,
                arrowprops=dict(arrowstyle="->", color=color, lw=1.0),
            )
        else:
            ax.semilogy(
                step_idx,
                abs_y,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markevery=5,
                markersize=4.5,
                linewidth=1.8,
                label=f"lr = {lr} (1 - 20·lr = {y_mult:.2f})",
            )

    ax.set_title("Magnitude |y| Over Iterations (log scale)")
    ax.set_xlabel("Iteration (step)")
    ax.set_ylabel("|y|")
    ax.set_xlim(-0.5, steps)
    ax.set_ylim(1e-5, 1e5)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "y_over_steps_log.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
