"""Plotly figures shared by the Streamlit interface."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.typing import NDArray

from .solvers import METHOD_KEYS, METHODS, Solution

INK = "#172033"
MUTED = "#64748B"
GRID = "#E6ECF3"
AXIS_LINE = "#CBD5E1"
EXACT_COLOR = "#111827"
FONT_FAMILY = '"Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", Arial, sans-serif'
TRANSPARENT = "rgba(0,0,0,0)"


def _layout(
    figure: go.Figure,
    *,
    title: str,
    x_title: str,
    y_title: str,
    height: int = 460,
) -> go.Figure:
    figure.update_layout(
        title=dict(
            text=title,
            x=0.0,
            xanchor="left",
            y=0.98,
            yanchor="top",
            font=dict(size=16, color=INK),
        ),
        font=dict(family=FONT_FAMILY, size=12, color=INK),
        height=height,
        margin=dict(l=62, r=30, t=58, b=92),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=TRANSPARENT,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#D8E0EA",
            font=dict(family=FONT_FAMILY, size=12, color=INK),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.19,
            xanchor="left",
            x=0.0,
            font=dict(size=12),
            bgcolor=TRANSPARENT,
        ),
        xaxis=dict(
            title=dict(text=x_title, font=dict(size=12, color=MUTED)),
            showgrid=True,
            gridcolor=GRID,
            zeroline=False,
            showline=True,
            linecolor=AXIS_LINE,
            ticks="outside",
            tickcolor=AXIS_LINE,
            tickfont=dict(size=11, color=MUTED),
            title_standoff=10,
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(size=12, color=MUTED)),
            showgrid=True,
            gridcolor=GRID,
            zeroline=False,
            showline=True,
            linecolor=AXIS_LINE,
            ticks="outside",
            tickcolor=AXIS_LINE,
            tickfont=dict(size=11, color=MUTED),
            title_standoff=10,
        ),
    )
    return figure


def solution_figure(
    solutions: Mapping[str, Solution],
    exact_values: Sequence[float] | NDArray[np.float64] | None,
) -> go.Figure:
    """Overlay numerical solutions and, when available, the exact solution."""

    figure = go.Figure()
    first = next(iter(solutions.values()))
    x = first.x

    if exact_values is not None:
        figure.add_trace(
            go.Scatter(
                x=x,
                y=np.asarray(exact_values, dtype=float),
                mode="lines",
                name="精确解",
                line=dict(color=EXACT_COLOR, width=3.4),
                hovertemplate="y*(x) = %{y:.6f}<extra></extra>",
            )
        )

    for key in METHOD_KEYS:
        solution = solutions.get(key)
        if solution is None:
            continue
        spec = METHODS[key]
        figure.add_trace(
            go.Scatter(
                x=solution.x,
                y=solution.y,
                mode="lines",
                name=spec.label,
                line=dict(color=spec.color, width=2.2),
                hovertemplate=f"{spec.label}: %{{y:.6f}}<extra></extra>",
            )
        )

    _layout(
        figure,
        title="数值解 vs 精确解",
        x_title="x",
        y_title="y(x)",
        height=460,
    )
    return figure


def error_figure(
    solutions: Mapping[str, Solution],
    exact_values: Sequence[float] | NDArray[np.float64],
    *,
    log_scale: bool = True,
) -> go.Figure:
    """Plot pointwise absolute errors for each method."""

    exacting = np.asarray(exact_values, dtype=float)
    figure = go.Figure()

    for key in METHOD_KEYS:
        solution = solutions.get(key)
        if solution is None:
            continue
        spec = METHODS[key]
        errors = np.abs(solution.y - exacting)
        mask = errors > 0 if log_scale else np.ones(errors.shape, dtype=bool)
        figure.add_trace(
            go.Scatter(
                x=solution.x[mask],
                y=errors[mask],
                mode="lines",
                name=spec.label,
                line=dict(color=spec.color, width=2.1),
                hovertemplate=f"{spec.label} 误差: %{{y:.3e}}<extra></extra>",
            )
        )

    _layout(
        figure,
        title="逐点绝对误差",
        x_title="x",
        y_title="|yₙ - y*(xₙ)|" + ("（对数刻度）" if log_scale else ""),
        height=460,
    )
    if log_scale:
        figure.update_yaxes(type="log", tickformat=".0e")
    return figure


def _step_count_ticks(study: pd.DataFrame) -> tuple[list[int], list[str], list[float]]:
    """Return clean log-axis ticks for the doubling step-count sequence."""

    counts = sorted(int(value) for value in study["n_steps"].unique())
    tick_values = list(counts)
    tick_text = [str(value) for value in counts]
    log_range = [
        math.log10(min(counts)) - 0.06,
        math.log10(max(counts)) + 0.22,
    ]
    return tick_values, tick_text, log_range


def convergence_figure(study: pd.DataFrame) -> go.Figure:
    """Log-log plot of global error versus step count."""

    figure = go.Figure()
    for key in METHOD_KEYS:
        subset = study[study["method"] == key].sort_values("n_steps")
        if subset.empty:
            continue
        spec = METHODS[key]
        figure.add_trace(
            go.Scatter(
                x=subset["n_steps"],
                y=subset["max_abs_error"],
                customdata=subset[["h"]],
                mode="lines+markers",
                name=spec.label,
                line=dict(color=spec.color, width=2.2),
                marker=dict(size=7, color="#FFFFFF", line=dict(color=spec.color, width=2)),
                hovertemplate=(
                    f"{spec.label}<br>N = %{{x}}<br>h = %{{customdata[0]:.6g}}"
                    "<br>E(h) = %{y:.3e}<extra></extra>"
                ),
            )
        )

    _layout(
        figure,
        title="全局误差随步数 N 的变化（双对数）",
        x_title="步数 N（对数刻度）",
        y_title="最大绝对误差 E(h)（对数刻度）",
        height=440,
    )
    tick_values, tick_text, log_range = _step_count_ticks(study)
    figure.update_xaxes(
        type="log",
        tickmode="array",
        tickvals=tick_values,
        ticktext=tick_text,
        range=log_range,
    )
    figure.update_yaxes(type="log", tickformat=".0e")
    return figure


def order_figure(study: pd.DataFrame) -> go.Figure:
    """Observed convergence orders against the theoretical references."""

    figure = go.Figure()
    for key in METHOD_KEYS:
        subset = (
            study[study["method"] == key]
            .dropna(subset=["observed_order"])
            .sort_values("n_steps")
        )
        if subset.empty:
            continue
        spec = METHODS[key]
        figure.add_trace(
            go.Scatter(
                x=subset["n_steps"],
                y=subset["observed_order"],
                customdata=subset[["h"]],
                mode="lines+markers",
                name=spec.label,
                line=dict(color=spec.color, width=2.2),
                marker=dict(size=6, color=spec.color),
                hovertemplate=(
                    f"{spec.label}<br>N = %{{x}}<br>h = %{{customdata[0]:.6g}}"
                    "<br>观测阶 = %{y:.3f}<extra></extra>"
                ),
            )
        )

    _layout(
        figure,
        title="观测收敛阶趋于理论值",
        x_title="步数 N（对数刻度）",
        y_title="观测阶 p",
        height=440,
    )
    tick_values, tick_text, log_range = _step_count_ticks(study)
    figure.update_xaxes(
        type="log",
        tickmode="array",
        tickvals=tick_values,
        ticktext=tick_text,
        range=log_range,
    )
    for order in (1, 2, 4):
        figure.add_hline(
            y=order,
            line_dash="dot",
            line_width=1.2,
            line_color="#94A3B8",
            opacity=0.8,
        )
        figure.add_annotation(
            x=1.0,
            xref="paper",
            xanchor="right",
            y=order,
            yref="y",
            yshift=10,
            text=f"理论 p = {order}",
            showarrow=False,
            font=dict(size=10, color="#64748B"),
        )

    finite_orders = study["observed_order"].dropna()
    if not finite_orders.empty:
        lower = min(0.6, float(finite_orders.min()) - 0.3)
        upper = max(4.6, float(finite_orders.max()) + 0.4)
        figure.update_yaxes(range=[lower, upper])
    return figure
