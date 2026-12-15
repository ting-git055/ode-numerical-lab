"""Tests for the safe expression compiler."""

from __future__ import annotations

import numpy as np
import pytest

from ode_lab import ExpressionError, build_expression


def test_scalar_evaluation() -> None:
    rhs = build_expression("-2*y + x", ("x", "y"))
    assert rhs(0.0, 1.0) == pytest.approx(-2.0)
    assert rhs(2.0, 3.0) == pytest.approx(-4.0)
    assert isinstance(rhs(0.0, 1.0), float)


def test_vector_evaluation() -> None:
    rhs = build_expression("-2*y + x", ("x", "y"))
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(rhs(x, y), -2.0 * y + x)


def test_exact_solution_accepts_x_only_and_broadcasts_constants() -> None:
    exact = build_expression("sin(x) + exp(x)", ("x",))
    x = np.linspace(0.0, 1.0, 6)
    np.testing.assert_allclose(exact(x), np.sin(x) + np.exp(x))
    constant = build_expression("7", ("x",))
    assert isinstance(constant(0.5), float)
    np.testing.assert_allclose(constant(x), np.full_like(x, 7.0))


def test_supported_functions_constants_and_power_operator() -> None:
    rhs = build_expression("sqrt(x) + abs(y) + log(x) + log10(x)", ("x", "y"))
    assert rhs(1.0, 2.0) == pytest.approx(3.0)
    assert build_expression("x^2 + pi", ("x",))(2.0) == pytest.approx(4.0 + np.pi)
    assert build_expression("cos(pi) + tanh(0) + e", ("x",))(0.0) == pytest.approx(
        -1.0 + 0.0 + np.e
    )


def test_precedence_is_preserved() -> None:
    assert build_expression("2 + 3*x^2", ("x",))(2.0) == pytest.approx(14.0)
    assert build_expression("-x^2", ("x",))(2.0) == pytest.approx(-4.0)
    assert build_expression("(x + 1)^2", ("x",))(2.0) == pytest.approx(9.0)


def test_unicode_minus_and_pi_are_normalised() -> None:
    rhs = build_expression("2×y − π", ("x", "y"))
    assert rhs(0.0, 2.0) == pytest.approx(4.0 - np.pi)
    assert build_expression("（x＋1）÷2", ("x",))(3.0) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "source",
    [
        "z + 1",
        "sin()",
        "sin(x, y)",
        "sin(x, y=1)",
        "x and y",
        "x < y",
        "x if y else 1",
        "lambda x: x",
        "x.real",
        "[x for x in y]",
        "__import__('os')",
        "open('file')",
        "",
        "x +",
        "'abc'",
        "x[0]",
    ],
)
def test_invalid_expressions_are_rejected(source: str) -> None:
    with pytest.raises(ExpressionError):
        build_expression(source, ("x", "y"))


@pytest.mark.parametrize(
    "source",
    [
        "__import__('os')",
        "x.__class__.__mro__",
        "lambda x: x",
        "[x for x in y]",
        "open('secret.txt')",
        "eval('1+1')",
        "exec('x=1')",
        "x and y",
        "x if y else 0",
        "x.real",
        "x[0]",
        "'abc'",
        "x < 1",
    ],
)
def test_security_sensitive_syntax_is_rejected(source: str) -> None:
    with pytest.raises(ExpressionError):
        build_expression(source, ("x", "y"))


def test_invalid_expression_messages_are_helpful() -> None:
    with pytest.raises(ExpressionError, match="只允许变量 x"):
        build_expression("y + 1", ("x",))
    with pytest.raises(ExpressionError, match="未知变量或常量"):
        build_expression("z + 1", ("x", "y"))
    with pytest.raises(ExpressionError, match="只支持"):
        build_expression("x < 1", ("x", "y"))


def test_empty_and_overlong_expressions() -> None:
    with pytest.raises(ExpressionError, match="不能为空"):
        build_expression("   ", ("x", "y"))
    with pytest.raises(ExpressionError, match="过长"):
        build_expression("x+" * 200 + "x", ("x", "y"))


def test_invalid_variable_configuration() -> None:
    with pytest.raises(ValueError):
        build_expression("x", ("x", "x"))
    with pytest.raises(ValueError):
        build_expression("x", ("z",))
    with pytest.raises(ValueError):
        build_expression("x", ())


def test_wrong_argument_count() -> None:
    rhs = build_expression("-2*y + x", ("x", "y"))
    with pytest.raises(TypeError):
        rhs(1.0)


def test_non_numeric_input_is_rejected() -> None:
    rhs = build_expression("x + y", ("x", "y"))
    with pytest.raises(ExpressionError):
        rhs("abc", 1.0)
