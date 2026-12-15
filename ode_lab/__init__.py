"""Core numerical routines for the ODE Numerical Lab."""

from .analysis import (
    ErrorMetrics,
    convergence_study,
    error_metrics,
    evaluate_exact,
    summarize_solutions,
)
from .benchmarks import (
    BENCHMARK,
    BENCHMARK_STEP_COUNTS,
    PRESETS,
    STEP_OPTIONS,
    VALIDATION_STEP_COUNTS,
)
from .expressions import ExpressionError, build_expression
from .solvers import (
    MAX_STEPS,
    METHOD_KEYS,
    METHODS,
    MethodSpec,
    Solution,
    SolverError,
    n_steps_for_target_h,
    solve_all,
    solve_fixed_steps,
    solve_with_target_h,
)

__version__ = "1.0.0"

__all__ = [
    "BENCHMARK",
    "BENCHMARK_STEP_COUNTS",
    "ErrorMetrics",
    "ExpressionError",
    "MAX_STEPS",
    "METHOD_KEYS",
    "METHODS",
    "MethodSpec",
    "PRESETS",
    "STEP_OPTIONS",
    "Solution",
    "SolverError",
    "VALIDATION_STEP_COUNTS",
    "__version__",
    "build_expression",
    "convergence_study",
    "error_metrics",
    "evaluate_exact",
    "n_steps_for_target_h",
    "solve_all",
    "solve_fixed_steps",
    "solve_with_target_h",
    "summarize_solutions",
]
