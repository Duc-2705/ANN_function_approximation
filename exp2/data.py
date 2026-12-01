"""Sinh dữ liệu train/val/test cố định, chuẩn hóa không rò rỉ dữ liệu (no data leakage)."""

from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from .config import Exp2Config, DEFAULT_CONFIG
from .functions import get_function_spec


@dataclass
class StandardScaler1D:
    """Bộ chuẩn hóa z-score 1 chiều khớp (fit) duy nhất trên tập huấn luyện."""
    mean: float = 0.0
    std: float = 1.0
    enabled: bool = True

    def fit(self, x: np.ndarray) -> "StandardScaler1D":
        if self.enabled:
            self.mean = float(np.mean(x))
            std_val = float(np.std(x))
            self.std = std_val if std_val > 1e-12 else 1.0
        else:
            self.mean = 0.0
            self.std = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return x.astype(np.float64).copy()
        return (x.astype(np.float64) - self.mean) / self.std

    def inverse_transform(self, x_norm: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return x_norm.astype(np.float64).copy()
        return x_norm.astype(np.float64) * self.std + self.mean


@dataclass
class DatasetBundle:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    x_train_norm: np.ndarray
    x_val_norm: np.ndarray
    x_test_norm: np.ndarray
    x_scaler: StandardScaler1D


def generate_dataset(config: Exp2Config = DEFAULT_CONFIG) -> DatasetBundle:
    """Sinh dữ liệu train, val, test tách biệt rõ ràng trên miền xác định [-pi, pi].
    - Tập train: N_train = 100 điểm chia đều kèm nhiễu vị trí nhỏ hoặc lấy mẫu ngẫu nhiên phân tầng trên [-pi, pi]
      để phủ đều toàn miền xác định, sau đó sắp xếp tăng dần.
    - Tập val: N_val = 50 điểm lấy mẫu độc lập trên miền [-pi, pi] (không trùng tập train).
    - Tập test: N_test = 1000 điểm lưới mịn cách đều (linspace) trên toàn miền [-pi, pi] để đánh giá chuẩn xác
      MAE, RMSE, Maximum Error và vẽ đồ thị.
    - Chuẩn hóa đầu vào x chỉ fit trên x_train (đảm bảo không data leakage).
    """
    spec = get_function_spec(config.function_name)
    a, b = config.domain_min, config.domain_max
    rng = np.random.default_rng(config.data_seed)

    # Tập train: 100 điểm phân bố đều kết hợp ngẫu nhiên phân tầng (stratified) giúp phủ toàn miền và bao gồm 2 biên
    # Cụ thể: giữ 2 điểm biên a, b và lấy N_train - 2 điểm ngẫu nhiên phân tầng ở giữa để tránh khoảng trống ngẫu nhiên quá lớn
    if config.n_train >= 2:
        edges = np.linspace(a, b, config.n_train - 1)
        interior = rng.uniform(edges[:-1], edges[1:])
        x_train = np.sort(np.concatenate([[a], interior, [b]]))
    else:
        x_train = np.sort(rng.uniform(a, b, size=config.n_train))

    # Tập validation: 50 điểm phân tầng độc lập dùng cho Early Stopping
    val_edges = np.linspace(a, b, config.n_val + 1)
    x_val = np.sort(rng.uniform(val_edges[:-1], val_edges[1:]))

    # Tập test độc lập: 1000 điểm lưới dày đánh giá khả năng tổng quát hóa toàn miền
    x_test = np.linspace(a, b, config.n_test, dtype=np.float64)

    y_train = spec.fn(x_train)
    y_val = spec.fn(x_val)
    y_test = spec.fn(x_test)

    x_scaler = StandardScaler1D(enabled=config.normalize_input).fit(x_train)
    x_train_norm = x_scaler.transform(x_train)
    x_val_norm = x_scaler.transform(x_val)
    x_test_norm = x_scaler.transform(x_test)

    return DatasetBundle(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        x_train_norm=x_train_norm,
        x_val_norm=x_val_norm,
        x_test_norm=x_test_norm,
        x_scaler=x_scaler,
    )


def create_dataloaders(
    bundle: DatasetBundle,
    batch_size: int,
    seed: int,
) -> tuple[DataLoader, TensorDataset, TensorDataset]:
    """Tạo DataLoader có cố định generator seed để hoàn toàn tái lập."""
    x_tr = torch.tensor(bundle.x_train_norm, dtype=torch.float32).unsqueeze(1)
    y_tr = torch.tensor(bundle.y_train, dtype=torch.float32).unsqueeze(1)
    x_va = torch.tensor(bundle.x_val_norm, dtype=torch.float32).unsqueeze(1)
    y_va = torch.tensor(bundle.y_val, dtype=torch.float32).unsqueeze(1)

    train_ds = TensorDataset(x_tr, y_tr)
    val_ds = TensorDataset(x_va, y_va)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        generator=g,
    )
    return train_loader, train_ds, val_ds
