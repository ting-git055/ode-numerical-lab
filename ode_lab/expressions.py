"""A small, safe expression compiler for right-hand sides and exact solutions.

The parser accepts a deliberately narrow subset of Python syntax and
interprets the validated AST directly.  No ``eval``/``exec`` is used, which
keeps user-entered formulas predictable and avoids arbitrary attribute or
import access.
"""

from __future__ import annotations

import ast
import operator
from typing import Callable, Sequence

import numpy as np

MAX_EXPRESSION_LENGTH = 240
MAX_AST_NODES = 250
DEFAULT_VARIABLES: tuple[str, ...] = ("x", "y")

_CONSTANTS: dict[str, float] = {"pi": float(np.pi), "e": float(np.e)}

_FUNCTIONS: dict[str, Callable[[object], object]] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "exp": np.exp,
    "log": np.log,
    "ln": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "sign": np.sign,
    "floor": np.floor,
    "ceil": np.ceil,
}

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[object, object], object]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[object], object]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class ExpressionError(ValueError):
    """Raised when a user expression is empty, unsupported or malformed."""


def _normalise(source: str) -> str:
    normalized = source.strip()
    replacements = {
        "，": ",",
        "（": "(",
        "）": ")",
        "＋": "+",
        "－": "-",
        "−": "-",
        "×": "*",
        "·": "*",
        "÷": "/",
        "π": "pi",
        "^": "**",
    }
    for old, new in replacements.items():
        normalized = normalized.replace(old, new)
    return normalized


def _validate(node: ast.AST, variables: Sequence[str]) -> None:
    """Reject any node outside the documented expression subset."""

    if isinstance(node, ast.Expression):
        _validate(node.body, variables)
        return
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BINARY_OPERATORS:
            raise ExpressionError("只支持 +、-、*、/ 和 **（或 ^）运算。")
        _validate(node.left, variables)
        _validate(node.right, variables)
        return
    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _UNARY_OPERATORS:
            raise ExpressionError("只支持一元正号和负号。")
        _validate(node.operand, variables)
        return
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            supported = ", ".join(sorted(_FUNCTIONS))
            raise ExpressionError(f"只支持这些函数：{supported}。")
        if node.keywords:
            raise ExpressionError("函数调用不支持关键字参数。")
        if len(node.args) != 1:
            raise ExpressionError("每个函数只接受一个参数。")
        _validate(node.args[0], variables)
        return
    if isinstance(node, ast.Name):
        if node.id not in variables and node.id not in _CONSTANTS:
            available = ", ".join(variables)
            if node.id in {"x", "y"}:
                raise ExpressionError(
                    f"当前表达式只允许变量 {available}，不能使用 {node.id!r}。"
                )
            raise ExpressionError(
                f"未知变量或常量 {node.id!r}；可用变量：{available}；"
                f"可用常量：{', '.join(sorted(_CONSTANTS))}。"
            )
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError("表达式中只支持实数常量。")
        return

    raise ExpressionError(
        "表达式包含不支持的语法；只支持四则运算、乘方、括号、变量和函数调用。"
    )


def _evaluate(node: ast.AST, environment: dict[str, object]) -> object:
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left, environment)
        right = _evaluate(node.right, environment)
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate(node.operand, environment)
        return _UNARY_OPERATORS[type(node.op)](operand)
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)
        argument = _evaluate(node.args[0], environment)
        return _FUNCTIONS[node.func.id](argument)
    if isinstance(node, ast.Name):
        return environment[node.id]
    if isinstance(node, ast.Constant):
        return float(node.value)
    raise ExpressionError("表达式包含不支持的语法。")


def build_expression(
    source: str,
    variables: Sequence[str] = DEFAULT_VARIABLES,
) -> Callable[..., float | np.ndarray]:
    """Compile a safe scalar/vector expression into a callable.

    The callable accepts positional values in the order of ``variables`` and
    returns a Python ``float`` for scalar input or a ``float64`` NumPy array
    for array input.  ``variables`` must be a subset of ``("x", "y")``.
    """

    if not isinstance(source, str) or not source.strip():
        raise ExpressionError("表达式不能为空。")
    if len(source) > MAX_EXPRESSION_LENGTH:
        raise ExpressionError(f"表达式过长，最多 {MAX_EXPRESSION_LENGTH} 个字符。")

    variable_tuple = tuple(variables)
    allowed_variables = {"x", "y"}
    if not variable_tuple or any(name not in allowed_variables for name in variable_tuple):
        raise ValueError("variables 只能包含 'x' 和/或 'y'。")
    if len(set(variable_tuple)) != len(variable_tuple):
        raise ValueError("variables 不能重复。")

    normalized = _normalise(source)
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"表达式语法错误：{exc.msg}。") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise ExpressionError("表达式过于复杂，请拆分或简化。")
    _validate(tree, variable_tuple)

    def evaluate(*values: object) -> float | np.ndarray:
        if len(values) != len(variable_tuple):
            raise TypeError(
                f"表达式需要 {len(variable_tuple)} 个参数（{', '.join(variable_tuple)}），"
                f"但收到 {len(values)} 个。"
            )

        environment: dict[str, object] = dict(_CONSTANTS)
        arrays: list[np.ndarray] = []
        has_array = False
        for name, value in zip(variable_tuple, values):
            try:
                array = np.asarray(value, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ExpressionError(f"变量 {name} 必须是实数或实数数组。") from exc
            environment[name] = array
            arrays.append(array)
            has_array = has_array or array.ndim > 0

        try:
            with np.errstate(all="ignore"):
                result = _evaluate(tree.body, environment)
        except ExpressionError:
            raise
        except Exception as exc:  # noqa: BLE001 - explain failures to the user
            raise ExpressionError(f"计算表达式时出错：{exc}") from exc

        try:
            result_array = np.asarray(result, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ExpressionError("表达式的结果必须是实数。") from exc

        if not has_array:
            if result_array.size != 1:
                raise ExpressionError("标量表达式必须返回单个实数。")
            return float(result_array.reshape(-1)[0])

        try:
            target_shape = np.broadcast_shapes(*(array.shape for array in arrays))
            return np.broadcast_to(result_array, target_shape).astype(float, copy=True)
        except ValueError as exc:
            raise ExpressionError("表达式返回的数组形状与输入不一致。") from exc

    evaluate.__name__ = "compiled_expression"
    evaluate.__doc__ = (
        f"Compiled expression {normalized!r} with variables {variable_tuple}."
    )
    return evaluate
