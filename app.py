"""Streamlit interface for the ODE Numerical Lab.

Run locally with:

    streamlit run app.py
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ode_lab import (
    BENCHMARK,
    BENCHMARK_STEP_COUNTS,
    METHODS,
    METHOD_KEYS,
    PRESETS,
    STEP_OPTIONS,
    ExpressionError,
    SolverError,
    build_expression,
    convergence_study,
    error_metrics,
    evaluate_exact,
    n_steps_for_target_h,
    solve_all,
)
from ode_lab.plotting import (
    convergence_figure,
    error_figure,
    order_figure,
    solution_figure,
)

ROOT = Path(__file__).resolve().parent
PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}
DETAIL_CONFIG = {
    "x": st.column_config.NumberColumn("x", format="%.4f"),
    "精确解": st.column_config.NumberColumn("精确解", format="%.8f"),
    "欧拉法": st.column_config.NumberColumn("欧拉法", format="%.8f"),
    "欧拉法误差": st.column_config.NumberColumn("欧拉法误差", format="%.3e"),
    "改进欧拉法": st.column_config.NumberColumn("改进欧拉法", format="%.8f"),
    "改进欧拉法误差": st.column_config.NumberColumn("改进欧拉法误差", format="%.3e"),
    "RK4": st.column_config.NumberColumn("RK4", format="%.8f"),
    "RK4误差": st.column_config.NumberColumn("RK4误差", format="%.3e"),
}


# ---------------------------------------------------------------------------
# Small HTML / formatting helpers
# ---------------------------------------------------------------------------
def _fmt_number(value: float, digits: int = 5) -> str:
    return f"{float(value):.{digits}g}"


def _fmt_error(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    if value == 0:
        return "0"
    return f"{value:.3e}"


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, float_format="%.16g").encode("utf-8-sig")


def _stat_card(
    label: str,
    value: str,
    sub: str,
    dot_color: str | None = None,
) -> str:
    dot = (
        f'<span class="dot" style="background:{dot_color}"></span>'
        if dot_color
        else ""
    )
    return (
        '<div class="stat-card">'
        f'<div class="stat-label">{dot}{html.escape(label)}</div>'
        f'<div class="stat-value">{html.escape(value)}</div>'
        f'<div class="stat-sub">{html.escape(sub)}</div>'
        "</div>"
    )


def _section_header(number: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="section-head">
          <div class="section-num">{html.escape(number)}</div>
          <div>
            <h2>{html.escape(title)}</h2>
            <p>{html.escape(subtitle)}</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _note_box(text: str) -> None:
    st.markdown(f'<div class="note-box">{text}</div>', unsafe_allow_html=True)


def _ratio_sentence(euler_error: float, rk4_error: float) -> str:
    if not np.isfinite(euler_error) or not np.isfinite(rk4_error):
        return "RK4 与欧拉法的误差对比暂不可用。"
    if rk4_error == 0:
        return "RK4 的误差已达到当前浮点精度内的 0。"
    ratio = euler_error / rk4_error
    if ratio >= 1.05:
        return f"RK4 的最大误差约为欧拉法的 1/{ratio:,.1f}"
    if ratio <= 0.95:
        return f"RK4 的最大误差是欧拉法的 {1 / ratio:,.2f} 倍"
    return "RK4 与欧拉法的最大误差处于同一量级"


# ---------------------------------------------------------------------------
# Sidebar and cached convergence experiment
# ---------------------------------------------------------------------------
def _apply_preset() -> None:
    preset = PRESETS[st.session_state["preset_key"]]
    st.session_state["f_expr"] = preset.f_expr
    st.session_state["x0"] = float(preset.x0)
    st.session_state["y0"] = float(preset.y0)
    st.session_state["x_end"] = float(preset.x_end)
    st.session_state["target_h"] = float(preset.target_h)
    st.session_state["exact_expr"] = preset.exact_expr
    st.session_state["use_exact"] = True


def _init_state() -> None:
    defaults = {
        "preset_key": BENCHMARK.key,
        "f_expr": BENCHMARK.f_expr,
        "x0": float(BENCHMARK.x0),
        "y0": float(BENCHMARK.y0),
        "x_end": float(BENCHMARK.x_end),
        "target_h": float(BENCHMARK.target_h),
        "exact_expr": BENCHMARK.exact_expr,
        "use_exact": True,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_data(show_spinner=False)
def _cached_convergence(
    f_source: str,
    exact_source: str,
    x0: float,
    y0: float,
    x_end: float,
    n_values: tuple[int, ...],
) -> pd.DataFrame:
    rhs = build_expression(f_source, ("x", "y"))
    exact_fn = build_expression(exact_source, ("x",))
    return convergence_study(rhs, x0, y0, x_end, exact_fn, n_values)


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="side-brand">
              <div class="side-logo">ODE</div>
              <div>
                <div class="side-title">ODE LAB</div>
                <div class="side-sub">数值分析 · 交互实验台</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        preset_key = st.selectbox(
            "方程预设",
            options=list(PRESETS),
            format_func=lambda key: PRESETS[key].title,
            key="preset_key",
            on_change=_apply_preset,
            help="切换预设会覆盖右侧的方程、初值、区间、步长与精确解。",
        )
        st.markdown(
            f'<div class="hint-small">{html.escape(PRESETS[preset_key].blurb)}</div>',
            unsafe_allow_html=True,
        )
        st.button(
            "恢复预设参数",
            key="reset_preset",
            on_click=_apply_preset,
            width="stretch",
        )

        st.markdown('<div class="side-label">Problem</div>', unsafe_allow_html=True)
        st.text_input(
            "右端函数 f(x, y)",
            key="f_expr",
            help=(
                "变量为 x 和 y。支持 + - * /、** 或 ^，以及 sin、cos、exp、"
                "log、sqrt 等常用函数。例如 y' = -2y + x 写成 -2*y + x。"
            ),
            placeholder="-2*y + x",
        )

        col_x0, col_y0, col_xend = st.columns(3)
        with col_x0:
            st.number_input("x₀", key="x0", step=0.1, format="%.6g")
        with col_y0:
            st.number_input("y₀", key="y0", step=0.1, format="%.6g")
        with col_xend:
            st.number_input("x_end", key="x_end", step=0.1, format="%.6g")

        st.markdown(
            '<div class="side-label">Step size &amp; reference</div>',
            unsafe_allow_html=True,
        )
        st.select_slider(
            "目标步长 h",
            options=STEP_OPTIONS,
            format_func=lambda value: _fmt_number(value),
            key="target_h",
            help="实际步数 N = ceil((x_end - x0) / h)，实际步长为 (x_end - x0) / N。",
        )
        st.markdown(
            """
            <div class="side-note">
              实际步长会自动对齐到区间端点，使三种方法始终在同一网格上比较。
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.checkbox(
            "使用精确解计算误差",
            key="use_exact",
            help="精确解由你提供解析表达式；本应用不会自动做符号求解。",
        )
        if st.session_state.get("use_exact", True):
            st.text_input(
                "精确解 y*(x)",
                key="exact_expr",
                help="只能是 x 的函数，例如 exp(-x) + x。取消勾选后仅展示数值解。",
                placeholder="5/4*exp(-2*x) + x/2 - 1/4",
            )

        st.markdown(
            """
            <div class="side-foot">
              固定步长单步法 · float64<br>
              NumPy 计算 · Plotly 绘图 · 本地运行
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
def _render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-top">
            <div class="eyebrow">NUMERICAL ANALYSIS · INTERACTIVE LAB</div>
            <div class="hero-tech">NumPy · Streamlit · Plotly</div>
          </div>
          <h1>常微分方程数值解法实验台</h1>
          <p>
            同一个初值问题，分别交给欧拉法、改进欧拉法与四阶龙格–库塔法。
            改变步长，观察数值解如何逼近精确解，以及误差究竟以多快的速度下降。
          </p>
          <div class="hero-pills">
            <span>固定步长单步法</span>
            <span>逐步误差与全局误差</span>
            <span>双对数收敛阶验证</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_problem_strip(
    f_source: str,
    x0: float,
    y0: float,
    x_end: float,
    exact_source: str | None,
) -> None:
    initial_label = f"y({_fmt_number(x0)}) = {_fmt_number(y0)}"
    interval = f"x ∈ [{_fmt_number(x0)}, {_fmt_number(x_end)}]"
    exact_display = exact_source if exact_source else "未使用（仅展示数值解）"
    st.markdown(
        f"""
        <div class="problem-strip">
          <div class="problem-item">
            <span class="label">微分方程</span>
            <code>y′ = {html.escape(f_source)}</code>
          </div>
          <div class="problem-item">
            <span class="label">初始条件</span>
            <code>{html.escape(initial_label)}</code>
          </div>
          <div class="problem-item">
            <span class="label">求解区间</span>
            <code>{html.escape(interval)}</code>
          </div>
          <div class="problem-item">
            <span class="label">精确解</span>
            <code>{html.escape(exact_display)}</code>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_stats(
    solutions: dict,
    target_h: float,
    n_steps: int,
    summaries: list | None,
) -> None:
    first = solutions[METHOD_KEYS[0]]
    x0 = float(first.x[0])
    cards = [
        _stat_card(
            "有效步长 h",
            _fmt_number(first.h),
            f"目标 {_fmt_number(target_h)} · 端点对齐",
            dot_color="#2F6690",
        ),
        _stat_card(
            "步数 N",
            str(n_steps),
            f"区间长度 {_fmt_number(first.x_end - x0)}",
            dot_color="#94A3B8",
        ),
    ]

    if summaries is not None:
        for metric in summaries:
            spec = METHODS[metric.method]
            cards.append(
                _stat_card(
                    f"{spec.label} · 最大误差",
                    _fmt_error(metric.max_abs_error),
                    f"终点误差 {_fmt_error(metric.endpoint_abs_error)}",
                    dot_color=spec.color,
                )
            )
    else:
        for key in METHOD_KEYS:
            solution = solutions[key]
            spec = METHODS[key]
            cards.append(
                _stat_card(
                    f"{spec.label} · 终点值",
                    f"{solution.y[-1]:.6f}",
                    f"y({_fmt_number(solution.x_end)})",
                    dot_color=spec.color,
                )
            )

    st.markdown('<div class="stats-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def _summary_table(summaries: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    export = pd.DataFrame(
        [
            {
                "method": metric.method,
                "method_label": metric.label,
                "theoretical_order": metric.theoretical_order,
                "endpoint_abs_error": metric.endpoint_abs_error,
                "max_abs_error": metric.max_abs_error,
                "x_at_max_error": metric.x_at_max_error,
            }
            for metric in summaries
        ]
    )
    display = pd.DataFrame(
        {
            "方法": [metric.label for metric in summaries],
            "理论阶 p": [metric.theoretical_order for metric in summaries],
            "终点绝对误差": [_fmt_error(metric.endpoint_abs_error) for metric in summaries],
            "最大绝对误差": [_fmt_error(metric.max_abs_error) for metric in summaries],
            "最大误差位置 x": [_fmt_number(metric.x_at_max_error, 4) for metric in summaries],
        }
    )
    return export, display


def _detail_table(
    solutions: dict,
    exact_values: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    export = pd.DataFrame({"x": solutions[METHOD_KEYS[0]].x, "exact": exact_values})
    for key in METHOD_KEYS:
        export[f"y_{key}"] = solutions[key].y
        export[f"abs_error_{key}"] = np.abs(solutions[key].y - exact_values)

    display = pd.DataFrame(
        {
            "x": export["x"],
            "精确解": export["exact"],
            "欧拉法": export["y_euler"],
            "欧拉法误差": export["abs_error_euler"],
            "改进欧拉法": export["y_improved_euler"],
            "改进欧拉法误差": export["abs_error_improved_euler"],
            "RK4": export["y_rk4"],
            "RK4误差": export["abs_error_rk4"],
        }
    )
    return export, display


def _wide_convergence_table(study: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for n_steps in sorted(study["n_steps"].unique()):
        subset = study[study["n_steps"] == n_steps]
        row: dict[str, str] = {
            "N": str(int(n_steps)),
            "h": _fmt_number(float(subset["h"].iloc[0]), 5),
        }
        for key in METHOD_KEYS:
            item = subset[subset["method"] == key]
            if item.empty:
                continue
            label = METHODS[key].label
            row[f"{label} E(h)"] = _fmt_error(float(item["max_abs_error"].iloc[0]))
            order = float(item["observed_order"].iloc[0])
            row[f"{label} p"] = "—" if not np.isfinite(order) else f"{order:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def _final_order_rows(study: pd.DataFrame) -> list[tuple[str, str, str, float, int]]:
    """Return (label, color, previous N -> final N, final order, theory)."""

    items: list[tuple[str, str, str, float, int]] = []
    for key in METHOD_KEYS:
        subset = (
            study[study["method"] == key]
            .dropna(subset=["observed_order"])
            .sort_values("n_steps")
        )
        if subset.empty:
            continue
        last = subset.iloc[-1]
        previous = subset.iloc[-2] if len(subset) >= 2 else None
        transition = (
            f"N = {int(previous['n_steps'])} → {int(last['n_steps'])}"
            if previous is not None
            else f"N = {int(last['n_steps'])}"
        )
        items.append(
            (
                METHODS[key].label,
                METHODS[key].color,
                transition,
                float(last["observed_order"]),
                int(last["theoretical_order"]),
            )
        )
    return items


def _render_error_section(
    solutions: dict,
    exact_values: np.ndarray | None,
    summaries: list | None,
    n_steps: int,
) -> None:
    _section_header(
        "01",
        "数值解与误差",
        "三种方法在同一网格上推进。RK4 的曲线通常几乎贴住精确解，误差图会把差异放大到对数刻度上。",
    )

    if exact_values is None:
        st.plotly_chart(
            solution_figure(solutions, None),
            theme=None,
            width="stretch",
            config=PLOT_CONFIG,
        )
        _note_box(
            "当前未提供精确解，因此只展示三种方法的数值解。勾选侧边栏的"
            "“使用精确解计算误差”并填写解析表达式后，可解锁误差曲线、误差表和收敛阶验证。"
        )
        return

    col_solution, col_error = st.columns(2, gap="medium")
    with col_solution:
        st.plotly_chart(
            solution_figure(solutions, exact_values),
            theme=None,
            width="stretch",
            config=PLOT_CONFIG,
        )
    with col_error:
        st.plotly_chart(
            error_figure(solutions, exact_values, log_scale=True),
            theme=None,
            width="stretch",
            config=PLOT_CONFIG,
        )
    st.caption("误差图采用对数纵轴；x₀ 处恒为 0 的误差点不会显示在对数坐标上。")

    if summaries is None:
        return

    _section_header(
        "01.1",
        "误差表与逐步明细",
        "最大绝对误差取整条网格上的 max |yₙ - y*(xₙ)|，终点误差只取 x_end 处的最后一个点。",
    )

    summary_export, summary_display = _summary_table(summaries)
    detail_export, detail_display = _detail_table(solutions, exact_values)
    metrics_by_method = {metric.method: metric for metric in summaries}
    euler_metric = metrics_by_method["euler"]
    rk4_metric = metrics_by_method["rk4"]

    col_table, col_insight = st.columns([2.15, 1], gap="medium")
    with col_table:
        st.dataframe(summary_display, hide_index=True, width="stretch")
        st.caption("理论阶来自方法的全局截断误差 O(h^p)；当前格点上的误差由本次计算实时得到。")
    with col_insight:
        ratio_text = _ratio_sentence(euler_metric.max_abs_error, rk4_metric.max_abs_error)
        st.markdown(
            f"""
            <div class="insight-card">
              <div class="insight-kicker">本次步长 · N = {n_steps}</div>
              <div class="insight-title">{html.escape(ratio_text)}</div>
              <p>
                在同一网格上，RK4 的最大误差为 {_fmt_error(rk4_metric.max_abs_error)}，
                改进欧拉法为 {_fmt_error(metrics_by_method["improved_euler"].max_abs_error)}。
              </p>
              <p>减小 h 会同时降低三种方法的误差，但阶数越高，误差下降得越快。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            "下载误差汇总 CSV",
            data=_csv_bytes(summary_export),
            file_name="ode_error_summary.csv",
            mime="text/csv",
            key="download_summary",
            width="stretch",
        )
        st.download_button(
            "下载逐步误差 CSV",
            data=_csv_bytes(detail_export),
            file_name="ode_stepwise_errors.csv",
            mime="text/csv",
            key="download_detail",
            width="stretch",
        )

    with st.expander("展开逐步数值表（x、精确解、三种方法及绝对误差）", expanded=False):
        st.dataframe(
            detail_display,
            hide_index=True,
            width="stretch",
            height=320,
            column_config=DETAIL_CONFIG,
        )
        st.caption("下载的逐步误差 CSV 可供 Python / MATLAB / Excel 继续复现和作图。")


def _render_convergence_section(
    f_source: str,
    exact_source: str,
    x0: float,
    y0: float,
    x_end: float,
    has_exact: bool,
) -> None:
    _section_header(
        "02",
        "收敛阶验证",
        "固定区间并让步长减半，用双对数误差图和观测阶曲线检验三种方法的理论阶。",
    )

    if not has_exact:
        _note_box(
            "收敛阶需要知道精确解。请提供精确解表达式后，再运行这一组步骤加倍实验。"
        )
        return

    _note_box(
        "步数序列 <code>N = 20, 40, 80, 160, 320, 640</code>，对应步长逐次减半。"
        "观测阶定义为 <code>p = log(E_prev / E) / log(h_prev / h)</code>，"
        "其中 <code>E</code> 为整条网格上的最大绝对误差。灰虚线是理论阶 1 / 2 / 4。"
    )

    try:
        study = _cached_convergence(
            f_source,
            exact_source,
            float(x0),
            float(y0),
            float(x_end),
            BENCHMARK_STEP_COUNTS,
        )
    except (ExpressionError, SolverError, ValueError) as exc:
        st.error(f"收敛阶实验无法完成：{exc}")
        return

    col_error, col_order = st.columns(2, gap="medium")
    with col_error:
        st.plotly_chart(
            convergence_figure(study), theme=None, width="stretch", config=PLOT_CONFIG
        )
    with col_order:
        st.plotly_chart(
            order_figure(study), theme=None, width="stretch", config=PLOT_CONFIG
        )

    finals = _final_order_rows(study)
    if finals:
        pills = "".join(
            f'<div class="finding-pill"><span style="color:{color}">●</span>'
            f"{html.escape(label)} <b>{order:.3f}</b></div>"
            for label, color, _, order, _ in finals
        )
        transitions = sorted({transition for _, _, transition, _, _ in finals})
        theory = " / ".join(str(item[4]) for item in finals)
        st.markdown(
            f"""
            <div class="finding-card">
              <div class="finding-copy">
                <div class="finding-kicker">最后两级步长</div>
                <div class="finding-sub">{html.escape(" · ".join(transitions))}</div>
              </div>
              <div class="finding-values">
                {pills}
                <span class="finding-theory">理论阶 {html.escape(theory)}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("当前误差及其相邻比值无法给出有限观测阶，可能已落入浮点舍入范围。")

    st.dataframe(
        _wide_convergence_table(study),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "当最大误差降到约 1e-15 量级时，观测阶会明显受到 double 舍入误差影响；"
        "这是数值实验本身的精度边界，而不是收敛阶定义的变化。"
    )
    st.download_button(
        "下载收敛阶明细 CSV",
        data=_csv_bytes(study),
        file_name="ode_convergence.csv",
        mime="text/csv",
        key="download_convergence",
        width="content",
    )


def _render_math_section() -> None:
    _section_header(
        "03",
        "方法与误差阶：为什么步长减半，误差下降得不一样快？",
        "单步局部截断误差决定每一小步注入多少误差，全局误差则是在整个区间上累积后的结果。",
    )

    st.markdown(
        """
        <div class="note-box">
          <strong>局部截断误差（LTE）</strong>：先假设前一步是精确的，再比较一步数值解与精确解在
          这一步上的差。若它随 <code>h</code> 以 <code>O(h^(p+1))</code> 衰减，则方法阶为
          <code>p</code>。在右端函数足够光滑、方法稳定的前提下，走约 <code>L/h</code> 步后，
          全局误差通常下降到 <code>O(h^p)</code>。
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <table class="theory-table">
          <thead>
            <tr>
              <th>方法</th>
              <th>单步局部截断误差</th>
              <th>全局误差</th>
              <th>理论收敛阶 p</th>
              <th>直观理解</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><span class="theory-dot" style="background:#C8553D"></span>欧拉法</td>
              <td>O(h²)</td>
              <td>O(h)</td>
              <td>1</td>
              <td>只取当前点的斜率</td>
            </tr>
            <tr>
              <td><span class="theory-dot" style="background:#D98C2B"></span>改进欧拉法</td>
              <td>O(h³)</td>
              <td>O(h²)</td>
              <td>2</td>
              <td>用两端斜率的平均修正预测值</td>
            </tr>
            <tr>
              <td><span class="theory-dot" style="background:#2F6690"></span>RK4</td>
              <td>O(h⁵)</td>
              <td>O(h⁴)</td>
              <td>4</td>
              <td>四次斜率加权，抵消低阶误差项</td>
            </tr>
          </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )

    st.caption("注：这里的“阶”指经典单步法在光滑右端函数上的理论全局阶；实际观测阶会随 h 和问题而变化。")

    with st.expander("三种方法的递推格式", expanded=False):
        st.markdown("**欧拉法（显式）**")
        st.latex(r"y_{n+1}=y_n+h\,f(x_n,y_n)")
        st.markdown("**改进欧拉法（Heun / 显式梯形法）**")
        st.latex(r"\tilde{y}_{n+1}=y_n+h\,f(x_n,y_n)")
        st.latex(r"y_{n+1}=y_n+\frac{h}{2}\left[f(x_n,y_n)+f(x_{n+1},\tilde{y}_{n+1})\right]")
        st.markdown("**经典四阶龙格–库塔法（RK4）**")
        st.latex(r"k_1=f(x_n,y_n)")
        st.latex(r"k_2=f\left(x_n+\frac{h}{2},\,y_n+\frac{h}{2}k_1\right)")
        st.latex(r"k_3=f\left(x_n+\frac{h}{2},\,y_n+\frac{h}{2}k_2\right)")
        st.latex(r"k_4=f\left(x_n+h,\,y_n+h\,k_3\right)")
        st.latex(r"y_{n+1}=y_n+\frac{h}{6}\left(k_1+2k_2+2k_3+k_4\right)")

    with st.expander("为什么局部误差 O(h^(p+1)) 会变成全局误差 O(h^p)？", expanded=False):
        st.markdown(
            """
            设区间长度为 `L`，走 `N = L/h` 步。每一步新注入的局部误差是 `O(h^(p+1))`；
            如果这些误差没有相互抵消或被放大，全部累加后得到

            `N × O(h^(p+1)) = O(L·h^p)`。

            因此 **欧拉法局部 O(h²) → 全局 O(h)**，**改进欧拉法局部 O(h³) → 全局 O(h²)**，
            **RK4 局部 O(h⁵) → 全局 O(h⁴)**。这也解释了实验里三种方法的斜率分别是
            `1 / 2 / 4`：步长减半时，欧拉法误差约减半，改进欧拉法约变为原来的 1/4，
            RK4 约变为原来的 1/16。
            """
        )

    st.markdown(
        """
        <div class="footer-note">
          误差口径：E(h) = maxₙ |yₙ − y*(xₙ)|；收敛阶：p = log(E_prev / E) / log(h_prev / h)。
          本应用使用固定步长与 float64 运算，不提供自适应步长、刚性方程专用方法或符号求解。
          精确解由使用者提供，适合用来检查自定义方程与对照教科书算例。
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="ODE 数值解法实验台",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    css = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    _init_state()
    _render_sidebar()
    _render_hero()

    f_source = st.session_state.get("f_expr", "")
    x0 = st.session_state.get("x0")
    y0 = st.session_state.get("y0")
    x_end = st.session_state.get("x_end")
    target_h = st.session_state.get("target_h")
    use_exact = bool(st.session_state.get("use_exact", False))
    exact_source = st.session_state.get("exact_expr", "") if use_exact else None

    if any(value is None for value in (x0, y0, x_end, target_h)):
        st.error("请填写完整的 x₀、y₀、x_end 和目标步长。")
        st.stop()

    try:
        rhs = build_expression(f_source, ("x", "y"))
    except ExpressionError as exc:
        st.error(f"右端函数表达式有误：{exc}")
        st.info("示例：`-2*y + x`、`sin(x) - y`、`y*(1 - y)`。变量只能使用 x 和 y。")
        st.stop()

    try:
        n_steps = n_steps_for_target_h(float(x0), float(x_end), float(target_h))
        solutions = solve_all(rhs, float(x0), float(y0), float(x_end), n_steps)
    except (ValueError, SolverError) as exc:
        st.error(f"无法完成计算：{exc}")
        st.stop()

    exact_fn = None
    exact_values: np.ndarray | None = None
    summaries = None
    initial_mismatch: str | None = None

    if use_exact:
        try:
            exact_fn = build_expression(exact_source or "", ("x",))
        except ExpressionError as exc:
            st.error(f"精确解表达式有误：{exc}")
            st.info("精确解只能使用变量 x，例如 `5/4*exp(-2*x) + x/2 - 1/4`。")
            st.stop()

        try:
            exact_at_start = float(
                evaluate_exact(exact_fn, np.array([float(x0)]))[0]
            )
            if not np.isclose(exact_at_start, float(y0), rtol=1e-8, atol=1e-10):
                initial_mismatch = (
                    f"精确解给出 y*({_fmt_number(float(x0))}) = {_fmt_number(exact_at_start)}，"
                    f"与初始条件 y₀ = {_fmt_number(float(y0))} 不一致。"
                    "误差曲线和收敛阶都将以该精确解为参考，请检查表达式后再解读结果。"
                )
            exact_values = evaluate_exact(exact_fn, solutions[METHOD_KEYS[0]].x)
            summaries = [
                error_metrics(solution, exact_values) for solution in solutions.values()
            ]
        except ValueError as exc:
            st.error(f"无法计算精确解误差：{exc}")
            st.stop()

    _render_problem_strip(f_source, float(x0), float(y0), float(x_end), exact_source)
    if initial_mismatch:
        st.warning(initial_mismatch)
    _render_stats(solutions, float(target_h), n_steps, summaries)
    _render_error_section(solutions, exact_values, summaries, n_steps)
    _render_convergence_section(
        f_source,
        exact_source or "",
        float(x0),
        float(y0),
        float(x_end),
        use_exact and exact_fn is not None,
    )
    _render_math_section()


if __name__ == "__main__":
    main()
