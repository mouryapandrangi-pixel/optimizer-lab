"""Automated pytest tests for Day 3 experiment utilities."""

import numpy as np
import pytest

from day3_experiments import (
    classify_run,
    count_sign_flips,
    f_steep,
    first_non_finite_index,
    grad_steep,
    run_single,
)
from optimizers import adam, f, grad, gradient_descent, momentum


def test_steep_objective_and_gradient():
    assert f_steep((0, 0)) == pytest.approx(0.0)
    assert f_steep((8, 3)) == pytest.approx(64.0 + 900.0)
    np.testing.assert_allclose(grad_steep((8, 3)), np.array([16.0, 600.0]))


def test_original_objective_unchanged():
    assert f((8, 3)) == pytest.approx(154.0)
    np.testing.assert_allclose(grad((8, 3)), np.array([16.0, 60.0]))


def test_first_non_finite_index():
    path = np.array([[1.0, 2.0], [3.0, np.inf], [np.nan, 0.0]])
    losses = np.array([5.0, np.inf, np.nan])
    assert first_non_finite_index(path, losses) == 1

    clean_path = np.array([[1.0, 2.0], [0.5, 1.0]])
    clean_losses = np.array([5.0, 1.25])
    assert first_non_finite_index(clean_path, clean_losses) is None


def test_count_sign_flips():
    assert count_sign_flips(np.array([3.0, -3.0, 3.0, -3.0])) == 3
    assert count_sign_flips(np.array([3.0, 2.0, 1.0, 0.0])) == 0


def test_classify_run_detects_convergence_oscillation_and_divergence():
    # Stable GD convergence at lr=0.05
    res_conv = run_single(gradient_descent, (8, 3), 0.05, 100, f, grad)
    assert res_conv["non_finite"] is False
    assert res_conv["status"] == "converged"

    # Persistent boundary oscillation for GD at lr=0.10 on x^2 + 10y^2
    res_osc = run_single(gradient_descent, (8, 3), 0.10, 100, f, grad)
    assert res_osc["non_finite"] is False
    assert res_osc["status"].startswith("oscillated")
    assert res_osc["y_flips"] == 100

    # Divergence for GD at lr=0.11 on x^2 + 10y^2
    res_div = run_single(gradient_descent, (8, 3), 0.11, 100, f, grad)
    assert res_div["status"].startswith("diverged")


def test_classify_run_detects_non_finite_values():
    path = np.array([[8.0, 3.0], [1.0, np.inf], [np.nan, np.nan]])
    losses = np.array([154.0, np.inf, np.nan])
    status, has_non_finite = classify_run(path, losses)
    assert has_non_finite is True
    assert status == "diverged (overflow)"


def test_steep_objective_gd_boundary():
    # Theoretical boundary is lr < 0.01 for f(x, y) = x^2 + 100y^2
    res_below = run_single(gradient_descent, (8, 3), 0.009, 100, f_steep, grad_steep)
    res_at = run_single(gradient_descent, (8, 3), 0.01, 100, f_steep, grad_steep)
    res_above = run_single(gradient_descent, (8, 3), 0.011, 100, f_steep, grad_steep)

    assert res_below["final_loss"] < res_below["initial_loss"]
    assert res_at["y_flips"] == 100
    assert abs(res_at["final_y"]) == pytest.approx(3.0)
    assert res_above["status"].startswith("diverged")


def test_momentum_beta_zero_matches_gradient_descent():
    res_gd = run_single(gradient_descent, (8, 3), 0.01, 100, f, grad)
    res_m0 = run_single(momentum, (8, 3), 0.01, 100, f, grad, beta=0.0)
    np.testing.assert_allclose(res_m0["path"], res_gd["path"], rtol=0, atol=0)
    np.testing.assert_allclose(res_m0["losses"], res_gd["losses"], rtol=0, atol=0)


def test_run_single_works_with_adam_and_custom_objective():
    res = run_single(
        adam, (8, 3), 0.01, 20, f_steep, grad_steep, beta1=0.9, beta2=0.999, eps=1e-8
    )
    assert res["path"].shape == (21, 2)
    assert res["losses"].shape == (21,)
    assert res["initial_loss"] == pytest.approx(f_steep((8, 3)))
    assert res["non_finite"] is False
