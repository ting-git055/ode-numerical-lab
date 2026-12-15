"""Smoke and interaction tests for the Streamlit interface via AppTest."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _fresh_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=90).run()
    assert not app.exception, [item.value for item in app.exception]
    return app


def test_default_benchmark_renders_without_errors() -> None:
    app = _fresh_app()
    assert not app.error
    assert not app.warning
    assert len(app.dataframe) == 3
    assert len(app.select_slider) == 1
    assert app.select_slider[0].value == pytest.approx(0.1)
    assert app.selectbox[0].value == "benchmark"

    summary = app.dataframe[0].value
    assert list(summary.columns) == ["方法", "理论阶 p", "终点绝对误差", "最大绝对误差", "最大误差位置 x"]
    assert list(summary["方法"]) == ["欧拉法", "改进欧拉法", "RK4"]
    assert summary.loc[summary["方法"] == "RK4", "最大绝对误差"].iloc[0] == "7.246e-06"

    convergence = app.dataframe[2].value
    assert list(convergence["N"]) == ["20", "40", "80", "160", "320", "640"]
    assert convergence.loc[convergence["N"] == "640", "RK4 p"].iloc[0] == "4.011"


def test_changing_step_size_updates_results() -> None:
    app = _fresh_app()
    before = app.dataframe[0].value.loc[0, "最大绝对误差"]
    app.select_slider[0].set_value(0.05).run()
    assert not app.exception
    assert not app.error
    after = app.dataframe[0].value.loc[0, "最大绝对误差"]
    assert after != before
    assert app.select_slider[0].value == pytest.approx(0.05)


def test_preset_switch_updates_problem_fields() -> None:
    app = _fresh_app()
    app.selectbox[0].set_value("exponential").run()
    assert not app.exception
    assert not app.error
    assert app.text_input[0].value == "y"
    assert app.number_input[2].value == pytest.approx(1.0)
    assert app.select_slider[0].value == pytest.approx(0.05)
    summary = app.dataframe[0].value
    assert list(summary["方法"]) == ["欧拉法", "改进欧拉法", "RK4"]


def test_hiding_exact_solution_removes_error_views() -> None:
    app = _fresh_app()
    app.checkbox[0].set_value(False).run()
    assert not app.exception
    assert not app.error
    assert len(app.dataframe) == 0
    assert len(app.text_input) == 1  # only the ODE right-hand side remains


def test_invalid_expression_is_reported_as_error_not_exception() -> None:
    app = _fresh_app()
    app.text_input[0].set_value("__import__('os')").run()
    assert not app.exception
    assert app.error
    assert "右端函数表达式有误" in app.error[0].value


@pytest.mark.parametrize("invalid_end", [0.0, -1.0])
def test_invalid_interval_is_reported_as_error_not_exception(invalid_end: float) -> None:
    app = _fresh_app()
    app.number_input[2].set_value(invalid_end).run()
    assert not app.exception
    assert app.error
    assert "x_end 必须大于起点 x0" in app.error[0].value


def test_too_many_steps_is_reported_as_error_not_exception() -> None:
    app = _fresh_app()
    app.number_input[2].set_value(1000.0)
    app.select_slider[0].set_value(0.00625)
    app.run()
    assert not app.exception
    assert app.error
    assert "步数" in app.error[0].value
    assert "超过上限" in app.error[0].value
    assert len(app.dataframe) == 0


def test_nonfinite_rhs_is_reported_as_error_not_exception() -> None:
    app = _fresh_app()
    app.text_input[0].set_value("sqrt(-1)").run()
    assert not app.exception
    assert app.error
    assert "非有限" in app.error[0].value


def test_nonfinite_exact_solution_is_reported_as_error_not_exception() -> None:
    app = _fresh_app()
    app.text_input[1].set_value("sqrt(-x)").run()
    assert not app.exception
    assert app.error
    assert "非有限" in app.error[0].value


def test_reference_solution_initial_mismatch_warns() -> None:
    app = _fresh_app()
    app.text_input[1].set_value("x + 2").run()
    assert not app.exception
    assert not app.error
    assert app.warning
    assert "不一致" in app.warning[0].value


def test_invalid_exact_expression_is_reported() -> None:
    app = _fresh_app()
    app.text_input[1].set_value("y + 1").run()
    assert not app.exception
    assert app.error
    assert "精确解表达式有误" in app.error[0].value


def test_custom_equation_updates_results() -> None:
    app = _fresh_app()
    app.text_input[0].set_value("-y")
    app.text_input[1].set_value("exp(-x)")
    app.number_input[2].set_value(1.0)
    app.select_slider[0].set_value(0.05)
    app.run()

    assert not app.exception
    assert not app.error
    assert app.text_input[0].value == "-y"
    assert app.text_input[1].value == "exp(-x)"
    assert app.number_input[2].value == pytest.approx(1.0)

    summary = app.dataframe[0].value
    assert list(summary["方法"]) == ["欧拉法", "改进欧拉法", "RK4"]
    max_errors = [float(value) for value in summary["最大绝对误差"]]
    assert max_errors[0] > max_errors[1] > max_errors[2] > 0.0
    assert max_errors[2] < 1e-6


def test_csv_download_payloads_have_expected_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, tuple[bytes, str | None]] = {}
    original_download_button = st.download_button

    def capture_download_button(
        label: str, *args: object, **kwargs: object
    ) -> object:
        captured[label] = (
            kwargs.get("data"),  # type: ignore[assignment]
            kwargs.get("file_name"),  # type: ignore[assignment]
        )
        return original_download_button(label, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture_download_button)
    app = _fresh_app()
    assert not app.exception
    assert not app.error
    assert [button.label for button in app.download_button] == [
        "下载误差汇总 CSV",
        "下载逐步误差 CSV",
        "下载收敛阶明细 CSV",
    ]

    summary_label = "下载误差汇总 CSV"
    detail_label = "下载逐步误差 CSV"
    convergence_label = "下载收敛阶明细 CSV"
    assert set(captured) == {summary_label, detail_label, convergence_label}

    summary = pd.read_csv(io.BytesIO(captured[summary_label][0]), encoding="utf-8-sig")
    detail = pd.read_csv(io.BytesIO(captured[detail_label][0]), encoding="utf-8-sig")
    convergence = pd.read_csv(
        io.BytesIO(captured[convergence_label][0]), encoding="utf-8-sig"
    )

    assert list(summary.columns) == [
        "method",
        "method_label",
        "theoretical_order",
        "endpoint_abs_error",
        "max_abs_error",
        "x_at_max_error",
    ]
    assert list(detail.columns) == [
        "x",
        "exact",
        "y_euler",
        "abs_error_euler",
        "y_improved_euler",
        "abs_error_improved_euler",
        "y_rk4",
        "abs_error_rk4",
    ]
    assert list(convergence.columns) == [
        "method",
        "method_label",
        "theoretical_order",
        "n_steps",
        "h",
        "endpoint_abs_error",
        "max_abs_error",
        "observed_order",
    ]
    assert len(summary) == 3
    assert len(detail) == 31
    assert len(convergence) == 18
    assert captured[summary_label][1] == "ode_error_summary.csv"
    assert captured[detail_label][1] == "ode_stepwise_errors.csv"
    assert captured[convergence_label][1] == "ode_convergence.csv"


def test_reset_button_restores_selected_preset() -> None:
    app = _fresh_app()
    app.select_slider[0].set_value(0.05).run()
    app.text_input[0].set_value("-3*y + 1").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.error == []
    assert app.text_input[0].value == "-2*y + x"
    assert app.select_slider[0].value == pytest.approx(0.1)
