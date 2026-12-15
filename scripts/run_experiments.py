"""Reproduce the experiment tables that accompany the Streamlit app.

Usage
-----
    python scripts/run_experiments.py
    python scripts/run_experiments.py --check

The first form writes CSV/JSON files under ``results/``.  The second form
recomputes everything and verifies that the committed files still agree (used
by CI and convenient after changing the code).
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ode_lab import (  # noqa: E402
    BENCHMARK,
    BENCHMARK_STEP_COUNTS,
    PRESETS,
    VALIDATION_STEP_COUNTS,
    build_expression,
    convergence_study,
    evaluate_exact,
    n_steps_for_target_h,
    solve_all,
    summarize_solutions,
)

RESULT_FILES = {
    "summary": "benchmark_summary.csv",
    "curves": "benchmark_error_curves.csv",
    "convergence": "benchmark_convergence.csv",
    "validation": "validation_exponential_convergence.csv",
    "metadata": "benchmark_metadata.json",
}


def _current_solution_table(target_h: float) -> tuple[list[dict], pd.DataFrame, int, float]:
    rhs = build_expression(BENCHMARK.f_expr, ("x", "y"))
    exact_fn = build_expression(BENCHMARK.exact_expr, ("x",))
    n_steps = n_steps_for_target_h(BENCHMARK.x0, BENCHMARK.x_end, target_h)
    solutions = solve_all(rhs, BENCHMARK.x0, BENCHMARK.y0, BENCHMARK.x_end, n_steps)
    exact_values = evaluate_exact(exact_fn, solutions["euler"].x)

    curves = pd.DataFrame({"x": solutions["euler"].x, "exact": exact_values})
    for key, solution in solutions.items():
        curves[f"y_{key}"] = solution.y
        curves[f"abs_error_{key}"] = np.abs(solution.y - exact_values)

    metrics = summarize_solutions(solutions, exact_fn)
    h = solutions["euler"].h
    summary = [
        {
            "method": metric.method,
            "method_label": metric.label,
            "theoretical_order": metric.theoretical_order,
            "n_steps": n_steps,
            "h": h,
            "target_h": target_h,
            "endpoint_abs_error": metric.endpoint_abs_error,
            "max_abs_error": metric.max_abs_error,
            "x_at_max_error": metric.x_at_max_error,
        }
        for metric in metrics
    ]
    return summary, curves, n_steps, h


def compute_results() -> tuple[dict[str, pd.DataFrame], dict]:
    benchmark_rhs = build_expression(BENCHMARK.f_expr, ("x", "y"))
    benchmark_exact = build_expression(BENCHMARK.exact_expr, ("x",))

    # Guard against a typo in the reference data: the analytic solution must
    # satisfy the prescribed initial condition.
    exact_at_start = float(evaluate_exact(benchmark_exact, np.array([BENCHMARK.x0]))[0])
    if not np.isclose(exact_at_start, BENCHMARK.y0, rtol=1e-12, atol=1e-12):
        raise RuntimeError(
            f"基准精确解不满足初始条件：y*({BENCHMARK.x0}) = {exact_at_start}, "
            f"而 y0 = {BENCHMARK.y0}。"
        )

    summary, curves, n_steps, h = _current_solution_table(BENCHMARK.target_h)
    benchmark_convergence = convergence_study(
        benchmark_rhs,
        BENCHMARK.x0,
        BENCHMARK.y0,
        BENCHMARK.x_end,
        benchmark_exact,
        BENCHMARK_STEP_COUNTS,
    )

    validation_case = PRESETS["exponential"]
    validation_rhs = build_expression(validation_case.f_expr, ("x", "y"))
    validation_exact = build_expression(validation_case.exact_expr, ("x",))
    validation = convergence_study(
        validation_rhs,
        validation_case.x0,
        validation_case.y0,
        validation_case.x_end,
        validation_exact,
        VALIDATION_STEP_COUNTS,
    )

    metadata = {
        "project": "ODE Numerical Lab",
        "generated_by": "scripts/run_experiments.py",
        "error_norm": "E(h) = max_n |y_n - y*(x_n)| over all grid points",
        "observed_order": "p = log(E_prev / E) / log(h_prev / h) using max_abs_error",
        "step_size_rule": "N = ceil((x_end - x0) / target_h); h = (x_end - x0) / N",
        "runtime": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
        },
        "benchmark": {
            "key": BENCHMARK.key,
            "title": BENCHMARK.title,
            "equation": "y' = " + BENCHMARK.f_expr,
            "x0": BENCHMARK.x0,
            "y0": BENCHMARK.y0,
            "x_end": BENCHMARK.x_end,
            "exact_solution": BENCHMARK.exact_expr,
            "target_h": BENCHMARK.target_h,
            "effective_h": h,
            "n_steps": n_steps,
            "convergence_step_counts": list(BENCHMARK_STEP_COUNTS),
        },
        "validation_case": {
            "key": validation_case.key,
            "title": validation_case.title,
            "equation": "y' = " + validation_case.f_expr,
            "x0": validation_case.x0,
            "y0": validation_case.y0,
            "x_end": validation_case.x_end,
            "exact_solution": validation_case.exact_expr,
            "convergence_step_counts": list(VALIDATION_STEP_COUNTS),
        },
    }

    frames = {
        RESULT_FILES["summary"]: pd.DataFrame(summary),
        RESULT_FILES["curves"]: curves,
        RESULT_FILES["convergence"]: benchmark_convergence,
        RESULT_FILES["validation"]: validation,
    }
    return frames, metadata


def _write_results(output_dir: Path, frames: dict[str, pd.DataFrame], metadata: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in frames.items():
        frame.to_csv(output_dir / filename, index=False, float_format="%.16g")
    (output_dir / RESULT_FILES["metadata"]).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _compare_frames(expected: pd.DataFrame, actual: pd.DataFrame, filename: str) -> None:
    if list(actual.columns) != list(expected.columns):
        raise AssertionError(
            f"{filename}: 列不一致。\n期望: {list(expected.columns)}\n实际: {list(actual.columns)}"
        )
    if len(actual) != len(expected):
        raise AssertionError(f"{filename}: 行数不一致（{len(actual)} != {len(expected)}）。")

    for column in expected.columns:
        expected_series = expected[column]
        actual_series = actual[column]
        if pd.api.types.is_numeric_dtype(expected_series):
            np.testing.assert_allclose(
                actual_series.to_numpy(dtype=float),
                expected_series.to_numpy(dtype=float),
                rtol=1e-7,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"{filename}: 数值列 {column} 不一致",
            )
        else:
            expected_text = expected_series.fillna("").astype(str).tolist()
            actual_text = actual_series.fillna("").astype(str).tolist()
            if actual_text != expected_text:
                raise AssertionError(f"{filename}: 文本列 {column} 不一致。")


def _check_results(output_dir: Path, frames: dict[str, pd.DataFrame], metadata: dict) -> None:
    problems: list[str] = []
    for filename, expected in frames.items():
        path = output_dir / filename
        if not path.exists():
            problems.append(f"缺少结果文件：{path}")
            continue
        _compare_frames(expected, pd.read_csv(path), filename)

    metadata_path = output_dir / RESULT_FILES["metadata"]
    if not metadata_path.exists():
        problems.append(f"缺少结果文件：{metadata_path}")
    else:
        committed = json.loads(metadata_path.read_text(encoding="utf-8"))
        current = json.loads(json.dumps(metadata, ensure_ascii=False))
        for key in ("benchmark", "validation_case", "error_norm", "observed_order",
                    "step_size_rule"):
            if committed.get(key) != current.get(key):
                problems.append(f"metadata 字段 {key!r} 与重新计算结果不一致。")

    if problems:
        raise AssertionError("\n".join(problems))


def _print_digest(frames: dict[str, pd.DataFrame]) -> None:
    summary = frames[RESULT_FILES["summary"]]
    print("当前步长下的误差（基准方程，h = %.6g, N = %d）" % (
        float(summary["h"].iloc[0]), int(summary["n_steps"].iloc[0])
    ))
    for row in summary.itertuples(index=False):
        print(
            f"  {row.method_label:<6}  max error = {row.max_abs_error:.6e}"
            f"  endpoint error = {row.endpoint_abs_error:.6e}"
        )

    print("\n收敛阶（基准方程，步数逐次加倍）")
    convergence = frames[RESULT_FILES["convergence"]]
    for method, group in convergence.groupby("method", sort=False):
        last = group.dropna(subset=["observed_order"]).iloc[-1]
        print(
            f"  {last['method_label']:<6}  final h = {last['h']:.6g}"
            f"  observed order = {last['observed_order']:.6f}"
            f"  (theory {int(last['theoretical_order'])})"
        )

    print("\n第二算例 y' = y 的末级观测阶")
    validation = frames[RESULT_FILES["validation"]]
    for method, group in validation.groupby("method", sort=False):
        last = group.dropna(subset=["observed_order"]).iloc[-1]
        print(f"  {last['method_label']:<6}  observed order = {last['observed_order']:.6f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results",
        help="结果目录（默认：仓库根目录下的 results/）",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="只重新计算并与已有结果比较，不写入文件",
    )
    args = parser.parse_args(argv)

    frames, metadata = compute_results()
    if args.check:
        _check_results(args.output_dir, frames, metadata)
        print(f"OK：已有结果与重新计算结果一致（{args.output_dir}）。")
    else:
        _write_results(args.output_dir, frames, metadata)
        _print_digest(frames)
        print(f"\n结果已写入：{args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
