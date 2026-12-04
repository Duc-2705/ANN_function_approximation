"""Sinh dữ liệu train/validation/test, không dùng lẫn tập test."""
from dataclasses import dataclass
import numpy as np
import torch
from .functions import f1_sin

@dataclass
class DatasetBundle:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor

def _to_tensor(x: np.ndarray):
    return torch.tensor(x, dtype=torch.float32).reshape(-1, 1)

def make_evaluation_grids(x_min: float, x_max: float,
                          n_validation: int, n_test: int):
    """Tạo lưới validation/test cố định; không thay đổi theo N hoặc seed."""
    x_val = np.linspace(x_min, x_max, n_validation, dtype=np.float32)
    x_test = np.linspace(x_min, x_max, n_test, dtype=np.float32)
    return x_val, f1_sin(x_val).astype(np.float32), \
        x_test, f1_sin(x_test).astype(np.float32)

def make_dataset(n_train: int, seed: int, x_min: float, x_max: float,
                 x_val: np.ndarray, y_val: np.ndarray,
                 x_test: np.ndarray, y_test: np.ndarray) -> DatasetBundle:
    """
    Dùng các điểm cách đều trên miền, bao gồm hai đầu mút.
    Seed được giữ trong giao diện để dễ mở rộng; điểm train hiện cố định
    theo N nhằm cô lập ảnh hưởng của số lượng điểm.
    """
    if n_train < 2:
        raise ValueError("n_train phải >= 2.")
    x_train = np.linspace(x_min, x_max, n_train, dtype=np.float32)
    y_train = f1_sin(x_train).astype(np.float32)

    return DatasetBundle(
        _to_tensor(x_train), _to_tensor(y_train),
        _to_tensor(x_val), _to_tensor(y_val),
        _to_tensor(x_test), _to_tensor(y_test),
    )
