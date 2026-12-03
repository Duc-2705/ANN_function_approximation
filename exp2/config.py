"""Toàn bộ cấu hình bất biến (dataclass) cho Thực nghiệm 2 (Ảnh hưởng của hàm kích hoạt)."""

from dataclasses import dataclass, asdict
from pathlib import Path
import math
from typing import Tuple


@dataclass(frozen=True)
class Exp2Config:
    """Cấu hình chuẩn cho Thực nghiệm 2 (Ảnh hưởng của hàm kích hoạt):
    - Cố định: Kiến trúc 1 lớp ẩn x 32 neuron, hàm f1(x) = sin(x) trên [-pi, pi], N_train = 100
    - Thay đổi: Hàm kích hoạt lần lượt là Sigmoid, Tanh, ReLU
    - Lặp lại: 5 lần khởi tạo ngẫu nhiên (seeds) cho mỗi cấu hình
    """
    experiment_id: str = "exp2_activation_functions"
    function_name: str = "f1"
    function_formula: str = "sin(x)"
    domain_min: float = -math.pi
    domain_max: float = math.pi

    # Quy mô dữ liệu (tách rõ train / val / test, test độc lập)
    n_train: int = 100
    n_val: int = 50
    n_test: int = 1000
    data_seed: int = 2026
    normalize_input: bool = True
    normalize_target: bool = False

    # Kiến trúc cố định: 1 lớp ẩn x 32 neuron
    input_dim: int = 1
    hidden_layers: Tuple[int, ...] = (32,)
    output_dim: int = 1
    activations: Tuple[str, ...] = ("sigmoid", "tanh", "relu")

    # Cấu hình huấn luyện cố định
    optimizer_name: str = "Adam"
    loss_name: str = "MSELoss"
    learning_rate: float = 0.005
    batch_size: int = 32
    max_epochs: int = 3000
    early_stopping_patience: int = 400
    early_stopping_min_delta: float = 1e-8

    # 5 random seeds cho 5 lần khởi tạo khác nhau (Mục 6.3)
    seeds: Tuple[int, ...] = (42, 100, 2026, 777, 999)

    # Đường dẫn lưu kết quả
    results_dir: str = "results/exp2"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden_layers"] = list(self.hidden_layers)
        d["activations"] = list(self.activations)
        d["seeds"] = list(self.seeds)
        return d

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent

    @property
    def output_dir(self) -> Path:
        return self.project_root / self.results_dir

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"


DEFAULT_CONFIG = Exp2Config()
