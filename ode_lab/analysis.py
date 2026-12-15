"""Error measurement and convergence-order experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .solvers import METHOD_KEYS, METHODS, Solution, solve_fixed_steps

FloatArray = NDArray[np.float64]
ExactFunction = Callable[[FloatArray], FloatArray | float]


@dataclass(frozen=True)
class ErrorMetrics:
    """Error summary for one numerical solution on its grid."""

    method: str
    label: str
    theoretical_order: int
    endpoint_abs_error: float
    max_abs_error: float
    x_at_max_error: float


def evaluate_exact(exact_fn: ExactFunction, x: Sequence[float] | FloatArray) -> FloatArray:
    """Evaluate an exact solution and validate shape and finiteness."""

    x_array = np.asarray(x, dtype=float)
    try:
        with np.errstate(all="ignore"):
            values = exact_fn(x_array)
    except Exception as exc:  # noqa: BLE001 - add context for the UI
        raise ValueError(f"精确解无法在求解区间上求值：{exc}") from exc

    try:
        result = np.asarray(values, dtype=float)
        result = np.broadcast_to(result, x_array.shape).astype(float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("精确解返回的形状与 x 不一致。") from exc

    if not np.isfinite(result).all():
        raise ValueError("精确解在求解区间内出现非有限值，请检查表达式或区间。")
    return result


def error_metrics(solution: Solution, exact_values: Sequence[float] | FloatArray) -> ErrorMetrics:
    """Compute endpoint error and global max error for a solution."""

    exact_array = np.asarray(exact_values, dtype=float)
    if exact_array.shape != solution.y.shape:
        raise ValueError("精确解与数值解的长度不一致。")
    if not np.isfinite(exact_array).all():
        raise ValueError("精确解包含非有限值，无法计算误差。")

    errors = np.abs(solution.y - exact_array)
    index = int(np.argmax(errors))
    spec = METHODS[solution.method]
    return ErrorMetrics(
        method=spec.key,
        label=spec.label,
        theoretical_order=spec.order,
        endpoint_abs_error=float(errors[-1]),
        max_abs_error=float(errors[index]),
        x_at_max_error=float(solution.x[index]),
    )


def summarize_solutions(
    solutions: Mapping[str, Solution],
    exact_fn: ExactFunction,
) -> list[ErrorMetrics]:
    """Summarize several methods that were run on a common grid."""

    if not solutions:
        raise ValueError("至少需要一个数值解。")

    grid = next(iter(solutions.values())).x
    for solution in solutions.values():
        if solution.x.shape != grid.shape or not np.allclose(solution.x, grid):
            raise ValueError("参与对比的数值解必须使用相同的网格。")

    exact_values = evaluate_exact(exact_fn, grid)
    return [
        error_metrics(solution, exact_values) for solution in solutions.values()
    ]


def convergence_study(
    rhs: Callable[[float, float], float],
    x0: float,
    y0: float,
    x_end: float,
    exact_fn: ExactFunction,
    n_values: Sequence[int],
    methods: Sequence[str] = METHOD_KEYS,
) -> pd.DataFrame:
    """Measure global errors and observed orders as the step is refined.

    The observed order for step sizes ``h_prev > h`` is estimated as

    ``p = log(E_prev / E) / log(h_prev / h)``

    where ``E`` is the global error ``max_n |y_n - y*(x_n)|``.  Nested grids
    are used, so for a doubling sequence ``h = (x_end - x0) / N`` this is the
    usual base-2 estimate ``log2(E_prev / E)``.
    """

    counts = tuple(int(n) for n in n_values)
    if len(counts) < 2:
        raise ValueError("收敛阶实验至少需要两个不同的步数。")
    if any(n < 1 for n in counts) or any(b <= a for a, b in zip(counts, counts[1:])):
        raise ValueError("步数序列必须严格递增。")
    if len(set(counts)) != len(counts):
        raise ValueError("步数序列不能包含重复值。")

    rows: list[dict[str, float | int | str]] = []
    for method in methods:
        spec = METHODS[method]
        previous: tuple[float, float] | None = None
        for count in counts:
            solution = solve_fixed_steps(rhs, x0, y0, x_end, count, method=method)
            exact_values = evaluate_exact(exact_fn, solution.x)
            metrics = error_metrics(solution, exact_values)

            observed_order = math.nan
            if previous is not None:
                previous_h, previous_error = previous
                if (
                    previous_error > 0
                    and metrics.max_abs_error > 0
                    and previous_h > solution.h
                ):
                    observed_order = math.log(
                        previous_error / metrics.max_abs_error
                    ) / math.log(previous_h / solution.h)

            rows.append(
                {
                    "method": method,
                    "method_label": spec.label,
                    "theoretical_order": spec.order,
                    "n_steps": count,
                    "h": solution.h,
                    "endpoint_abs_error": metrics.endpoint_abs_error,
                    "max_abs_error": metrics.max_abs_error,
                    "observed_order": observed_order,
                }
            )
            previous = (solution.h, metrics.max_abs_error)

    columns = [
        "method",
        "method_label",
        "theoretical_order",
        "n_steps",
        "h",
        "endpoint_abs_error",
        "max_abs_error",
        "observed_order",
    ]
    return pd.DataFrame(rows, columns=columns)
