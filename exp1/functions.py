"""Hàm mục tiêu của thực nghiệm 1: f(x) = sin(x) trên [-pi, pi]."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def f1_sin(x: np.ndarray) -> np.ndarray:
    return np.sin(np.asarray(x, dtype=np.float64))


@dataclass(frozen=True)
class FunctionSpec:
    key: str
    name: str
    formula: str
    a: float
    b: float
    func: Callable[[np.ndarray], np.ndarray]


FUNCTION = FunctionSpec(
    key="f1",
    name="Hàm lượng giác",
    formula="sin(x)",
    a=-np.pi,
    b=np.pi,
    func=f1_sin,
)


def dense_grid(n: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Lưới dày để vẽ hàm gốc và hàm xấp xỉ."""
    x = np.linspace(FUNCTION.a, FUNCTION.b, n)
    return x, FUNCTION.func(x)
