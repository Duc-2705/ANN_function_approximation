"""Định nghĩa các hàm thử nghiệm f1, f2, f3 (theo Mục 6.1) + xử lý điểm kỳ dị x=0 của f2."""

from dataclasses import dataclass
import math
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class FunctionSpec:
    key: str
    name: str
    formula_str: str
    domain: tuple[float, float]
    fn: Callable[[np.ndarray], np.ndarray]
    description: str


def f1_sin(x: np.ndarray | float) -> np.ndarray:
    """Hàm 1 - Hàm lượng giác cơ sở: f1(x) = sin(x), x in [-pi, pi]."""
    arr = np.asarray(x, dtype=np.float64)
    return np.sin(arr)


def f2_sinc5(x: np.ndarray | float) -> np.ndarray:
    """Hàm 2 - Hàm dao động: f2(x) = sin(5x)/x, x in [-2*pi, 2*pi], quy ước f2(0) = 5."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.full_like(arr, 5.0, dtype=np.float64)
    mask = np.abs(arr) > 1e-12
    out[mask] = np.sin(5.0 * arr[mask]) / arr[mask]
    return out


def f3_abs(x: np.ndarray | float) -> np.ndarray:
    """Hàm 3 - Hàm không khả vi tại x = 0: f3(x) = |x|, x in [-2, 2]."""
    arr = np.asarray(x, dtype=np.float64)
    return np.abs(arr)


FUNCTIONS_REGISTRY: dict[str, FunctionSpec] = {
    "f1": FunctionSpec(
        key="f1",
        name="Hàm lượng giác f1(x) = sin(x)",
        formula_str="f₁(x) = sin(x)",
        domain=(-math.pi, math.pi),
        fn=f1_sin,
        description="Hàm trơn, liên tục, tuần hoàn trên [-π, π], dùng làm trường hợp cơ sở.",
    ),
    "f2": FunctionSpec(
        key="f2",
        name="Hàm dao động f2(x) = sin(5x)/x",
        formula_str="f₂(x) = sin(5x)/x (f₂(0)=5)",
        domain=(-2.0 * math.pi, 2.0 * math.pi),
        fn=f2_sinc5,
        description="Hàm có nhiều dao động, biên độ thay đổi và có điểm kỳ dị bỏ được tại x=0.",
    ),
    "f3": FunctionSpec(
        key="f3",
        name="Hàm trị tuyệt đối f3(x) = |x|",
        formula_str="f₃(x) = |x|",
        domain=(-2.0, 2.0),
        fn=f3_abs,
        description="Hàm liên tục nhưng không khả vi tại x=0 (điểm gấp khúc).",
    ),
}


def get_function_spec(key: str = "f1") -> FunctionSpec:
    if key not in FUNCTIONS_REGISTRY:
        raise KeyError(f"Unknown function key '{key}'. Available: {list(FUNCTIONS_REGISTRY.keys())}")
    return FUNCTIONS_REGISTRY[key]
