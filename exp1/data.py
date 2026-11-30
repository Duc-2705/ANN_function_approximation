"""Sinh dữ liệu train/validation/test cho thực nghiệm 1.

Train lấy mẫu ngẫu nhiên đều và phụ thuộc cố định vào data_seed, nên mọi seed
mô hình dùng chung một tập dữ liệu. Validation dùng cho early stopping; test là
lưới đều độc lập và chỉ dùng để báo cáo.
"""

from __future__ import annotations

import numpy as np

from .config import DataConfig
from .functions import FUNCTION


class InputScaler:
    """Chuẩn hóa tuyến tính miền [a, b] về [-1, 1]."""

    def __init__(self, a: float, b: float) -> None:
        if b <= a:
            raise ValueError(f"Miền không hợp lệ: a={a}, b={b}")
        self.a = float(a)
        self.b = float(b)

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return 2.0 * (x - self.a) / (self.b - self.a) - 1.0


def _sample_train(cfg: DataConfig) -> np.ndarray:
    rng = np.random.default_rng(cfg.data_seed)
    if cfg.sampling == "random":
        x = rng.uniform(FUNCTION.a, FUNCTION.b, size=cfg.n_train)
    elif cfg.sampling == "grid":
        x = np.linspace(FUNCTION.a, FUNCTION.b, cfg.n_train)
    else:
        raise ValueError(f"Kiểu lấy mẫu không hợp lệ: {cfg.sampling!r}")
    return np.sort(x)


def build_datasets(cfg: DataConfig) -> dict[str, np.ndarray]:
    x_train = _sample_train(cfg)
    x_val = np.linspace(FUNCTION.a, FUNCTION.b, cfg.n_val)
    x_test = np.linspace(FUNCTION.a, FUNCTION.b, cfg.n_test)
    return {
        "x_train": x_train,
        "y_train": FUNCTION.func(x_train),
        "x_val": x_val,
        "y_val": FUNCTION.func(x_val),
        "x_test": x_test,
        "y_test": FUNCTION.func(x_test),
    }


def make_scaler(cfg: DataConfig) -> InputScaler | None:
    if not cfg.normalize_input:
        return None
    return InputScaler(FUNCTION.a, FUNCTION.b)
