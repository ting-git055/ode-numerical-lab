"""Fixed-step one-step methods for scalar initial-value problems.

Every solver advances ``y' = f(x, y)`` on a uniform grid.  All arithmetic is
done with ``float64`` arrays; the right-hand side is evaluated through a
Python callable so the same routines work with user-written expressions.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
RHS = Callable[[float, float], float]

MAX_STEPS = 100_000


class SolverError(RuntimeError):
    """Raised when the iteration cannot produce a finite numerical solution."""


@dataclass(frozen=True)
class MethodSpec:
    """Static description of a numerical method."""

    key: str
    label: str
    order: int
    local_order: int
    color: str


METHODS: dict[str, MethodSpec] = {
    "euler": MethodSpec(
        key="euler",
        label="欧拉法",
        order=1,
        local_order=2,
        color="#C8553D",
    ),
    "improved_euler": MethodSpec(
        key="improved_euler",
        label="改进欧拉法",
        order=2,
        local_order=3,
        color="#D98C2B",
    ),
    "rk4": MethodSpec(
        key="rk4",
        label="RK4",
        order=4,
        local_order=5,
        color="#2F6690",
    ),
}
METHOD_KEYS: tuple[str, ...] = tuple(METHODS)


@dataclass(frozen=True)
class Solution:
    """Numerical solution on a uniform grid."""

    method: str
    x: FloatArray
    y: FloatArray
    target_h: float | None = None

    @property
    def label(self) -> str:
        return METHODS[self.method].label

    @property
    def n_steps(self) -> int:
        return int(self.y.size - 1)

    @property
    def h(self) -> float:
        return float(self.x[1] - self.x[0])

    @property
    def x_end(self) -> float:
        return float(self.x[-1])


def _as_finite_scalar(value: object, name: str) -> float:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是实数。") from exc
    if array.size != 1:
        raise ValueError(f"{name} 必须是单个实数。")
    number = float(array.reshape(-1)[0])
    if not np.isfinite(number):
        raise ValueError(f"{name} 必须是有限实数。")
    return number


def _as_method(method: str) -> MethodSpec:
    try:
        return METHODS[method]
    except KeyError as exc:
        supported = "、".join(METHODS)
        raise ValueError(f"未知方法 {method!r}；可选值：{supported}。") from exc


def _validate_interval(x0: float, x_end: float) -> tuple[float, float]:
    start = _as_finite_scalar(x0, "x0")
    end = _as_finite_scalar(x_end, "x_end")
    if end <= start:
        raise ValueError("区间终点 x_end 必须大于起点 x0。")
    return start, end


def _validate_step_count(n_steps: int) -> int:
    if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)):
        raise ValueError("步数 n_steps 必须是正整数。")
    count = int(n_steps)
    if count < 1:
        raise ValueError("步数 n_steps 必须至少为 1。")
    if count > MAX_STEPS:
        raise ValueError(
            f"步数 {count} 超过上限 {MAX_STEPS}；请增大步长或缩短求解区间。"
        )
    return count


def n_steps_for_target_h(x0: float, x_end: float, target_h: float) -> int:
    """Return ``N = ceil((x_end - x0) / target_h)`` with endpoint alignment.

    The actual step used by the solvers is ``(x_end - x0) / N``, which is at
    most the requested target step and lands exactly on ``x_end``.
    """

    start, end = _validate_interval(x0, x_end)
    h_target = _as_finite_scalar(target_h, "target_h")
    if h_target <= 0:
        raise ValueError("目标步长 h 必须大于 0。")
    count = max(1, ceil((end - start) / h_target - 1e-12))
    return _validate_step_count(count)


def _call_rhs(rhs: RHS, x: float, y: float) -> float:
    if not np.isfinite(y):
        raise SolverError(
            f"数值解在 x={x:.6g} 处不再有限，可能由步长过大导致的数值不稳定引起。"
        )
    try:
        raw = rhs(x, y)
        array = np.asarray(raw, dtype=float)
        if array.size != 1:
            raise ValueError("f(x, y) 必须返回单个实数。")
        value = float(array.reshape(-1)[0])
    except SolverError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface a friendly message to the UI
        raise SolverError(
            f"计算 f(x, y) 时出错（x={x:.6g}, y={y:.6g}）：{exc}"
        ) from exc
    if not np.isfinite(value):
        raise SolverError(
            f"f(x, y) 在 x={x:.6g} 处出现非有限值，请检查方程或减小步长。"
        )
    return value


def solve_fixed_steps(
    rhs: RHS,
    x0: float,
    y0: float,
    x_end: float,
    n_steps: int,
    method: str = "euler",
) -> Solution:
    """Solve an IVP with a fixed number of equal steps.

    Parameters
    ----------
    rhs:
        Callable ``f(x, y)`` for the equation ``y' = f(x, y)``.
    x0, y0, x_end:
        Initial condition and end of the integration interval.
    n_steps:
        Number of equal steps; the actual step is ``(x_end - x0) / n_steps``.
    method:
        One of ``"euler"``, ``"improved_euler"`` or ``"rk4"``.
    """

    spec = _as_method(method)
    start, end = _validate_interval(x0, x_end)
    initial = _as_finite_scalar(y0, "y0")
    count = _validate_step_count(n_steps)
    if not callable(rhs):
        raise ValueError("右端函数 f(x, y) 必须可调用。")

    x = np.linspace(start, end, count + 1, dtype=float)
    h = (end - start) / count
    y = np.empty(count + 1, dtype=float)
    y[0] = initial

    for i in range(count):
        xi = float(x[i])
        yi = float(y[i])
        if spec.key == "euler":
            next_y = yi + h * _call_rhs(rhs, xi, yi)
        elif spec.key == "improved_euler":
            k1 = _call_rhs(rhs, xi, yi)
            predictor = yi + h * k1
            k2 = _call_rhs(rhs, xi + h, predictor)
            next_y = yi + 0.5 * h * (k1 + k2)
        else:  # rk4
            k1 = _call_rhs(rhs, xi, yi)
            k2 = _call_rhs(rhs, xi + 0.5 * h, yi + 0.5 * h * k1)
            k3 = _call_rhs(rhs, xi + 0.5 * h, yi + 0.5 * h * k2)
            k4 = _call_rhs(rhs, xi + h, yi + h * k3)
            next_y = yi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        if not np.isfinite(next_y):
            raise SolverError(
                f"数值解在 x={xi + h:.6g} 处溢出，可能由步长过大导致的数值不稳定引起。"
            )
        y[i + 1] = next_y

    return Solution(method=spec.key, x=x, y=y)


def solve_with_target_h(
    rhs: RHS,
    x0: float,
    y0: float,
    x_end: float,
    target_h: float,
    method: str = "euler",
) -> Solution:
    """Solve using the largest step not exceeding ``target_h``.

    The grid is adjusted so that ``x_end`` is always a grid point.  The
    returned ``h`` is therefore the effective step actually used.
    """

    count = n_steps_for_target_h(x0, x_end, target_h)
    solution = solve_fixed_steps(rhs, x0, y0, x_end, count, method=method)
    return Solution(
        method=solution.method,
        x=solution.x,
        y=solution.y,
        target_h=float(target_h),
    )


def solve_all(
    rhs: RHS,
    x0: float,
    y0: float,
    x_end: float,
    n_steps: int,
    methods: Sequence[str] = METHOD_KEYS,
) -> dict[str, Solution]:
    """Solve the same grid with several methods for a like-for-like comparison."""

    return {
        method: solve_fixed_steps(rhs, x0, y0, x_end, n_steps, method=method)
        for method in methods
    }
