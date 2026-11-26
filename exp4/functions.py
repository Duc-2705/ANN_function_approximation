"""Target functions for Experiment 4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class TargetFunction:
    """Definition of a 1D benchmark function and its error-analysis focus region."""

    key: str
    name: str
    latex: str
    domain: tuple[float, float]
    fn: Callable[[np.ndarray], np.ndarray]
    focus_region: tuple[float, float]


def f2_sinc_safe(x: np.ndarray | float) -> np.ndarray:
    """Evaluate sin(5x) / x safely with removable singularity f2(0) = 5."""
    x_arr = np.asarray(x, dtype=np.float64)
    is_zero = np.isclose(x_arr, 0.0, atol=1e-12)
    safe_denom = np.where(is_zero, 1.0, x_arr)
    return np.where(is_zero, 5.0, np.sin(5.0 * x_arr) / safe_denom)


def get_target_functions() -> dict[str, TargetFunction]:
    """Return the three benchmark functions for Experiment 4."""
    return {
        "f1_sin": TargetFunction(
            key="f1_sin",
            name="Trigonometric sin(x)",
            latex=r"$f_1(x) = \sin(x)$",
            domain=(-float(np.pi), float(np.pi)),
            fn=np.sin,
            focus_region=(-float(np.pi / 2.0), float(np.pi / 2.0)),
        ),
        "f2_sinc": TargetFunction(
            key="f2_sinc",
            name="Oscillatory sin(5x)/x",
            latex=r"$f_2(x) = \frac{\sin(5x)}{x}$",
            domain=(-2.0 * float(np.pi), 2.0 * float(np.pi)),
            fn=f2_sinc_safe,
            focus_region=(-1.0, 1.0),
        ),
        "f3_abs": TargetFunction(
            key="f3_abs",
            name="Non-differentiable |x|",
            latex=r"$f_3(x) = |x|$",
            domain=(-2.0, 2.0),
            fn=np.abs,
            focus_region=(-0.2, 0.2),
        ),
    }
