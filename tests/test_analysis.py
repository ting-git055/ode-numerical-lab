"""Tests for error measurement and convergence-order estimation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ode_lab import (
    BENCHMARK,
    ErrorMetrics,
    build_expression,
    convergence_study,
    error_metrics,
    evaluate_exact,
    solve_all,
    solve_fixed_steps,
    summarize_solutions,
)


def _benchmark() -> tuple:
    rhs = build_expression(BENCHMARK.f_expr, ("x", "y"))
    exact = build_expression(BENCHMARK.exact_expr, ("x",))
    return rhs, exact


def test_error_metrics_are_consistent_with_arrays() -> None:
    rhs, exact_fn = _benchmark()
    solution = solve_fixed_steps(rhs, 0.0, 1.0, 3.0, 30, method="euler")
    exact_values = exact_fn(solution.x)
    metrics = error_metrics(solution, exact_values)
    errors = np.abs(solution.y - exact_values)
    assert isinstance(metrics, ErrorMetrics)
    assert metrics.method == "euler"
    assert metrics.label == "欧拉法"
    assert metrics.theoretical_order == 1
    assert metrics.endpoint_abs_error == pytest.approx(errors[-1])
    assert metrics.max_abs_error == pytest.approx(errors.max())
    assert metrics.x_at_max_error == pytest.approx(solution.x[int(np.argmax(errors))])
    assert metrics.max_abs_error > metrics.endpoint_abs_error
    assert metrics.x_at_max_error == pytest.approx(0.5)


def test_summarize_solutions_reuses_common_exact_values() -> None:
    rhs, exact_fn = _benchmark()
    solutions = solve_all(rhs, 0.0, 1.0, 3.0, 30)
    metrics = summarize_solutions(solutions, exact_fn)
    assert [m.method for m in metrics] == ["euler", "improved_euler", "rk4"]
    assert metrics[0].max_abs_error > metrics[1].max_abs_error > metrics[2].max_abs_error


def test_summarize_solutions_rejects_different_grids() -> None:
    solutions = {
        "euler": solve_fixed_steps(lambda x, y: y, 0.0, 1.0, 1.0, 10, "euler"),
        "rk4": solve_fixed_steps(lambda x, y: y, 0.0, 1.0, 1.0, 20, "rk4"),
    }
    with pytest.raises(ValueError, match="相同的网格"):
        summarize_solutions(solutions, lambda x: np.exp(x))


def test_evaluate_exact_shapes_and_finiteness() -> None:
    x = np.linspace(0.0, 1.0, 5)
    values = evaluate_exact(lambda z: 2.0, x)
    np.testing.assert_allclose(values, np.full(5, 2.0))

    with pytest.raises(ValueError, match="形状"):
        evaluate_exact(lambda z: np.ones(2), x)
    with pytest.raises(ValueError, match="非有限"):
        evaluate_exact(lambda z: np.sqrt(z - 2.0), x)


def test_benchmark_convergence_orders_match_theory() -> None:
    rhs, exact = _benchmark()
    study = convergence_study(rhs, 0.0, 1.0, 3.0, exact, (20, 40, 80, 160, 320))
    expected = {"euler": 1.0, "improved_euler": 2.0, "rk4": 4.0}
    for method, theory in expected.items():
        subset = study[study["method"] == method].dropna(subset=["observed_order"])
        final_order = float(subset.iloc[-1]["observed_order"])
        assert final_order == pytest.approx(theory, abs=0.05), method
    assert len(study) == 15
    assert list(study.columns) == [
        "method",
        "method_label",
        "theoretical_order",
        "n_steps",
        "h",
        "endpoint_abs_error",
        "max_abs_error",
        "observed_order",
    ]


def test_second_validation_case_orders_match_theory() -> None:
    study = convergence_study(
        lambda x, y: y,
        0.0,
        1.0,
        1.0,
        lambda x: np.exp(x),
        (20, 40, 80, 160, 320),
    )
    expected = {"euler": 1.0, "improved_euler": 2.0, "rk4": 4.0}
    for method, theory in expected.items():
        subset = study[study["method"] == method].dropna(subset=["observed_order"])
        final_order = float(subset.iloc[-1]["observed_order"])
        assert final_order == pytest.approx(theory, abs=0.05), method


def test_observed_order_matches_manual_error_ratio() -> None:
    study = convergence_study(
        lambda x, y: y, 0.0, 1.0, 1.0, np.exp, (20, 40, 80)
    )
    for method in ("euler", "improved_euler", "rk4"):
        subset = study[study["method"] == method].reset_index(drop=True)
        for index in (1, 2):
            previous_error = float(subset.loc[index - 1, "max_abs_error"])
            current_error = float(subset.loc[index, "max_abs_error"])
            previous_h = float(subset.loc[index - 1, "h"])
            current_h = float(subset.loc[index, "h"])
            expected = math.log(previous_error / current_error) / math.log(
                previous_h / current_h
            )
            assert float(subset.loc[index, "observed_order"]) == pytest.approx(
                expected, rel=1e-12, abs=1e-12
            )


def test_convergence_halves_step_size_each_row() -> None:
    study = convergence_study(
        lambda x, y: y, 0.0, 1.0, 1.0, np.exp, (10, 20, 40)
    )
    h_values = study[study["method"] == "euler"]["h"].tolist()
    np.testing.assert_allclose(h_values, [0.1, 0.05, 0.025])
    for _, subset in study.groupby("method", sort=False):
        assert np.isnan(subset["observed_order"].iloc[0])
        assert np.isfinite(subset["observed_order"].iloc[1:]).all()


def test_zero_errors_produce_missing_orders_instead_of_crashing() -> None:
    study = convergence_study(
        lambda x, y: 0.0,
        0.0,
        0.0,
        1.0,
        lambda x: 0.0,
        (4, 8, 16),
    )
    assert (study["max_abs_error"] == 0.0).all()
    assert study["observed_order"].isna().all()


def test_invalid_step_count_sequences_are_rejected() -> None:
    rhs = lambda x, y: y  # noqa: E731
    exact = lambda x: np.exp(x)  # noqa: E731
    for counts in ((10,), (10, 10), (20, 10), (0, 10)):
        with pytest.raises(ValueError):
            convergence_study(rhs, 0.0, 1.0, 1.0, exact, counts)


def test_convergence_can_run_a_method_subset() -> None:
    study = convergence_study(
        lambda x, y: y, 0.0, 1.0, 1.0, np.exp, (10, 20), methods=("rk4",)
    )
    assert set(study["method"]) == {"rk4"}
    assert study["method_label"].iloc[0] == "RK4"
    assert math.isfinite(float(study["observed_order"].iloc[-1]))
    assert isinstance(study, pd.DataFrame)
