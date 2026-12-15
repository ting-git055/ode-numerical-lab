"""Smoke and interaction tests for the Streamlit interface via AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest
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


def test_invalid_interval_is_reported_as_error_not_exception() -> None:
    app = _fresh_app()
    app.number_input[2].set_value(0.0).run()
    assert not app.exception
    assert app.error
    assert "x_end 必须大于起点 x0" in app.error[0].value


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


def test_reset_button_restores_selected_preset() -> None:
    app = _fresh_app()
    app.select_slider[0].set_value(0.05).run()
    app.text_input[0].set_value("-3*y + 1").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.error == []
    assert app.text_input[0].value == "-2*y + x"
    assert app.select_slider[0].value == pytest.approx(0.1)
