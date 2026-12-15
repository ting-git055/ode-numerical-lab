"""Tests for the fixed-step ODE solvers."""

from __future__ import annotations

import numpy as np
import pytest

from ode_lab import (
    METHOD_KEYS,
    Solution,
    SolverError,
    n_steps_for_target_h,
    solve_all,
    solve_fixed_steps,
    solve_with_target_h,
)


def test_euler_matches_geometric_recurrence() -> None:
    solution = solve_fixed_steps(
        lambda x, y: y, x0=0.0, y0=1.0, x_end=1.0, n_steps=10, method="euler"
    )
    expected = (1.0 + 0.1) ** 10
    assert np.isclose(solution.y[-1], expected, rtol=1e-14)
    assert solution.n_steps == 10
    assert solution.h == pytest.approx(0.1)


def test_improved_euler_uses_predictor_corrector() -> None:
    solution = solve_fixed_steps(
        lambda x, y: y,
        x0=0.0,
        y0=1.0,
        x_end=0.5,
        n_steps=1,
        method="improved_euler",
    )
    # Predictor: 1 + 0.5 = 1.5; k2 = 1.5; corrector: 1 + 0.25 * (1 + 1.5).
    assert solution.y[-1] == pytest.approx(1.625, abs=1e-15)


def test_rk4_one_step_has_fourth_order_taylor_terms() -> None:
    solution = solve_fixed_steps(
        lambda x, y: y, x0=0.0, y0=1.0, x_end=0.5, n_steps=1, method="rk4"
    )
    expected = 1.0 + 0.5 + 0.5**2 / 2 + 0.5**3 / 6 + 0.5**4 / 24
    assert solution.y[-1] == pytest.approx(expected, abs=1e-15)
    # e^0.5 minus this degree-4 Taylor polynomial is about 2.84e-4.
    assert 0.0 < np.exp(0.5) - solution.y[-1] < 4e-4


def test_solution_grid_and_metadata() -> None:
    solution = solve_fixed_steps(
        lambda x, y: -2.0 * y + x,
        x0=0.0,
        y0=1.0,
        x_end=3.0,
        n_steps=30,
        method="rk4",
    )
    assert isinstance(solution, Solution)
    assert solution.x.shape == (31,)
    assert solution.y.shape == (31,)
    assert solution.x[0] == 0.0
    assert solution.x[-1] == 3.0
    assert solution.x_end == 3.0
    assert solution.method == "rk4"
    assert solution.label == "RK4"
    assert solution.h == pytest.approx(0.1)


@pytest.mark.parametrize("method", METHOD_KEYS)
def test_all_methods_preserve_initial_condition_and_grid_length(method: str) -> None:
    solution = solve_fixed_steps(
        lambda x, y: -2.0 * y + x,
        x0=0.0,
        y0=1.0,
        x_end=3.0,
        n_steps=30,
        method=method,
    )
    assert solution.x.shape == solution.y.shape == (31,)
    assert solution.x[0] == 0.0
    assert solution.x[-1] == 3.0
    assert solution.y[0] == 1.0


def test_methods_have_expected_accuracy_on_exponential_problem() -> None:
    exact_at_end = np.exp(1.0)
    errors = {}
    for method in METHOD_KEYS:
        solution = solve_fixed_steps(
            lambda x, y: y, x0=0.0, y0=1.0, x_end=1.0, n_steps=20, method=method
        )
        errors[method] = abs(solution.y[-1] - exact_at_end)

    # Reference values on y' = y, y(0) = 1, x in [0, 1] with N = 20:
    # Euler 6.5e-2, improved Euler 1.1e-3, RK4 1.4e-7.  The loose ceilings keep
    # the test meaningful without hard-coding platform-specific last digits.
    assert 0.0 < errors["euler"] < 0.07
    assert 0.0 < errors["improved_euler"] < 2e-3
    assert 0.0 < errors["rk4"] < 1e-5
    assert errors["euler"] > errors["improved_euler"] > errors["rk4"]


@pytest.mark.parametrize(
    ("method", "theoretical_order"),
    [("euler", 1.0), ("improved_euler", 2.0), ("rk4", 4.0)],
)
def test_observed_orders_on_exponential_problem_match_theory(
    method: str, theoretical_order: float
) -> None:
    errors = []
    for n_steps in (20, 40, 80, 160):
        solution = solve_fixed_steps(
            lambda x, y: y, x0=0.0, y0=1.0, x_end=1.0, n_steps=n_steps, method=method
        )
        errors.append(float(np.max(np.abs(solution.y - np.exp(solution.x)))))

    observed_order = np.log2(errors[-2] / errors[-1])
    assert observed_order == pytest.approx(theoretical_order, abs=0.05)


def test_solver_contract_does_not_require_an_exact_solution() -> None:
    # The solver API only needs the right-hand side, initial value, interval and
    # N.  No exact solution or symbolic representation enters this layer.
    solution = solve_fixed_steps(
        lambda x, y: -2.0 * y + x * x, x0=0.0, y0=1.0, x_end=2.0, n_steps=25, method="rk4"
    )
    assert solution.y.shape == (26,)
    assert np.isfinite(solution.y).all()


def test_grid_lands_on_endpoint_when_target_step_does_not_divide_interval() -> None:
    step_count = n_steps_for_target_h(0.0, 3.0, 0.4)
    assert step_count == 8
    solution = solve_with_target_h(
        lambda x, y: y, x0=0.0, y0=1.0, x_end=3.0, target_h=0.4, method="euler"
    )
    assert solution.x_end == 3.0
    assert solution.h == pytest.approx(0.375)
    assert solution.h <= 0.4
    assert solution.target_h == 0.4


def test_target_step_larger_than_interval_gives_one_step() -> None:
    assert n_steps_for_target_h(0.0, 0.3, 5.0) == 1
    solution = solve_with_target_h(
        lambda x, y: y, x0=0.0, y0=1.0, x_end=0.3, target_h=5.0
    )
    assert solution.n_steps == 1


def test_exact_nominal_step_is_preserved() -> None:
    assert n_steps_for_target_h(0.0, 3.0, 0.1) == 30
    assert n_steps_for_target_h(0.0, 1.0, 0.05) == 20


def test_solve_all_returns_every_method_on_a_common_grid() -> None:
    solutions = solve_all(
        lambda x, y: -2.0 * y + x, x0=0.0, y0=1.0, x_end=3.0, n_steps=30
    )
    assert tuple(solutions) == METHOD_KEYS
    reference_x = solutions["euler"].x
    for solution in solutions.values():
        assert np.array_equal(solution.x, reference_x)
        assert solution.n_steps == 30
        assert np.isfinite(solution.y).all()


@pytest.mark.parametrize("method", METHOD_KEYS)
def test_known_linear_problem_converges(method: str) -> None:
    exact = np.exp(1.0)
    coarse = solve_fixed_steps(
        lambda x, y: y, 0.0, 1.0, 1.0, 20, method=method
    )
    fine = solve_fixed_steps(
        lambda x, y: y, 0.0, 1.0, 1.0, 40, method=method
    )
    coarse_error = abs(coarse.y[-1] - exact)
    fine_error = abs(fine.y[-1] - exact)
    assert fine_error < coarse_error


def test_invalid_problem_inputs() -> None:
    rhs = lambda x, y: y  # noqa: E731
    with pytest.raises(ValueError):
        solve_fixed_steps(rhs, 1.0, 1.0, 1.0, 10)
    with pytest.raises(ValueError):
        solve_fixed_steps(rhs, 1.0, 1.0, 0.0, 10)
    with pytest.raises(ValueError):
        solve_fixed_steps(rhs, 0.0, 1.0, 1.0, 0)
    with pytest.raises(ValueError):
        solve_fixed_steps(rhs, 0.0, 1.0, 1.0, 10.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        solve_fixed_steps(rhs, 0.0, 1.0, 1.0, 10, method="not-a-method")
    with pytest.raises(ValueError):
        solve_fixed_steps(rhs, 0.0, float("nan"), 1.0, 10)
    with pytest.raises(ValueError):
        n_steps_for_target_h(0.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        n_steps_for_target_h(0.0, 1.0, -0.1)
    with pytest.raises(ValueError):
        solve_fixed_steps(rhs, 0.0, 1.0, 1.0, True)  # type: ignore[arg-type]


def test_invalid_rhs_output_is_reported_as_solver_error() -> None:
    with pytest.raises(SolverError, match="非有限"):
        solve_fixed_steps(lambda x, y: np.nan, 0.0, 1.0, 1.0, 10)
    with pytest.raises(SolverError, match="出错"):
        solve_fixed_steps(lambda x, y: 1.0 / (y - y), 0.0, 0.0, 1.0, 2)
    with pytest.raises(SolverError, match="单个实数"):
        solve_fixed_steps(lambda x, y: [1.0, 2.0], 0.0, 1.0, 1.0, 2)


def test_nonfinite_iterates_raise_solver_error() -> None:
    with pytest.raises(SolverError, match="不再有限|溢出|非有限"):
        solve_fixed_steps(
            lambda x, y: y * y, x0=0.0, y0=1e200, x_end=10.0, n_steps=20
        )
