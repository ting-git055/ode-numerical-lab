"""Reference problems used by the interface and the reproducible experiments."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    """A self-contained IVP with an analytic reference solution."""

    key: str
    title: str
    f_expr: str
    x0: float
    y0: float
    x_end: float
    exact_expr: str
    target_h: float
    blurb: str


BENCHMARK = Preset(
    key="benchmark",
    title="基准 · 衰减强迫方程",
    f_expr="-2*y + x",
    x0=0.0,
    y0=1.0,
    x_end=3.0,
    exact_expr="5/4*exp(-2*x) + x/2 - 1/4",
    target_h=0.1,
    blurb="解在暂态衰减后跟随强迫项 x/2 - 1/4，适合观察误差从初期到后期的变化。",
)

EXPONENTIAL = Preset(
    key="exponential",
    title="指数增长 · y′ = y",
    f_expr="y",
    x0=0.0,
    y0=1.0,
    x_end=1.0,
    exact_expr="exp(x)",
    target_h=0.05,
    blurb="最基础的检验问题，精确解为 e^x。",
)

LOGISTIC = Preset(
    key="logistic",
    title="Logistic 增长 · y′ = y(1 - y)",
    f_expr="y*(1 - y)",
    x0=0.0,
    y0=0.2,
    x_end=10.0,
    exact_expr="1/(1 + 4*exp(-x))",
    target_h=0.125,
    blurb="非线性右端项，解从 0.2 单调过渡到 1。",
)

PRESETS: dict[str, Preset] = {
    preset.key: preset for preset in (BENCHMARK, EXPONENTIAL, LOGISTIC)
}

# Candidate target step sizes in the sidebar.  All presets' default steps are
# members of this tuple, and every option divides the benchmark interval [0, 3]
# exactly (N = 12, 24, 30, 60, 120, 240, 480).
STEP_OPTIONS: tuple[float, ...] = (
    0.00625,
    0.0125,
    0.025,
    0.05,
    0.1,
    0.125,
    0.25,
)

# Step counts used in the convergence-order experiment (N doubles each time).
BENCHMARK_STEP_COUNTS: tuple[int, ...] = (20, 40, 80, 160, 320, 640)
VALIDATION_STEP_COUNTS: tuple[int, ...] = (20, 40, 80, 160, 320, 640)
