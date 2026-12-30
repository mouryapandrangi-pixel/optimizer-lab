"""Day 2 experiment: compare Gradient Descent, Momentum, and Adam."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from optimizers import adam, gradient_descent, momentum
from plot_gd import compute_contour_grid, format_coord

PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    start = (8, 3)
    lr = 0.01
    steps = 50
    beta = 0.9
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    results = {
        "Gradient Descent": gradient_descent(start, lr=lr, steps=steps),
        "Momentum (beta=0.9)": momentum(start, lr=lr, steps=steps, beta=beta),
        "Adam": adam(start, lr=lr, steps=steps, beta1=beta1, beta2=beta2, eps=eps),
    }

    styles = {
        "Gradient Descent": ("#1f77b4", "-", "o"),
        "Momentum (beta=0.9)": ("#ff7f0e", "-", "s"),
        "Adam": ("#2ca02c", "-", "^"),
    }

    # Print terminal summary
    print(
        f"Optimizer Comparison (start={start}, lr={lr}, steps={steps}, "
        f"beta={beta}, beta1={beta1}, beta2={beta2}, eps={eps})"
    )
    print("-" * 86)
    print(f"{'Optimizer':<22} | {'Initial loss':>12} | {'Final loss':>12} | {'Final (x, y)':>28}")
    print("-" * 86)
    for name, (path, losses) in results.items():
        fx, fy = path[-1]
        print(
            f"{name:<22} | {losses[0]:>12.4f} | {format_coord(losses[-1]):>12} | "
            f"({format_coord(fx):>11}, {format_coord(fy):>11})"
        )

    # Determine contour bounds to fit all trajectories cleanly with padding
    all_points = np.vstack([path for path, _ in results.values()])
    x_min = min(-10.0, all_points[:, 0].min() - 1.0)
    x_max = max(10.0, all_points[:, 0].max() + 1.0)
    y_min = min(-4.5, all_points[:, 1].min() - 0.6)
    y_max = max(4.5, all_points[:, 1].max() + 0.6)

    # 1. Contour plot with all three trajectories
    X, Y, Z = compute_contour_grid((x_min, x_max), (y_min, y_max), resolution=350)
    levels = np.geomspace(0.5, Z.max(), 20)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.contour(X, Y, Z, levels=levels, cmap="viridis", alpha=0.45)

    for name, (path, _) in results.items():
        color, linestyle, marker = styles[name]
        ax.plot(
            path[:, 0],
            path[:, 1],
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=3.5,
            linewidth=1.5,
            label=name,
        )

    ax.plot(start[0], start[1], "s", color="black", markersize=8, zorder=5, label=f"Start {start}")
    ax.plot(0, 0, "*", color="gold", markeredgecolor="black", markersize=14, zorder=6, label="Minimum (0, 0)")

    ax.set_title(
        f"Gradient Descent vs. Momentum vs. Adam on f(x, y) = x² + 10y²\n"
        f"(start={start}, lr={lr}, {steps} iterations)"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "compare_gd_momentum_adam_contour.png", dpi=150)
    plt.close(fig)

    # 2. Loss vs. iteration plot (log scale)
    step_idx = np.arange(steps + 1)
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for name, (_, losses) in results.items():
        color, linestyle, marker = styles[name]
        ax.semilogy(
            step_idx,
            losses,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markevery=5,
            markersize=5,
            linewidth=1.8,
            label=f"{name} (final loss = {format_coord(losses[-1])})",
        )

    ax.set_title(
        f"Loss f(x, y) vs. Iteration — All Three Optimizers (log scale)\n"
        f"(start={start}, lr={lr}, {steps} iterations)"
    )
    ax.set_xlabel("Iteration (step)")
    ax.set_ylabel("Loss f(x, y) = x² + 10y²")
    ax.set_xlim(0, steps)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "compare_gd_momentum_adam_loss.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
