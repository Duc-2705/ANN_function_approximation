"""Cấu hình bất biến cho thực nghiệm 1.

Thực nghiệm 1 giữ cố định hàm số, dữ liệu, hàm kích hoạt và thiết lập huấn luyện,
chỉ thay đổi kiến trúc mạng theo đúng đề xuất đề tài.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "exp1"
FIGURES_DIR = RESULTS_DIR / "figures"

# Năm kiến trúc của thực nghiệm 1: độ rộng tăng dần, sau đó tăng độ sâu.
ARCHITECTURES: tuple[tuple[int, ...], ...] = (
    (8,),
    (32,),
    (64,),
    (32, 32),
    (32, 32, 32),
)


def arch_label(hidden_sizes: tuple[int, ...]) -> str:
    """Nhãn ngắn: (8,) -> 1x8; (32, 32) -> 2x32; (32, 32, 32) -> 3x32."""
    if len(hidden_sizes) == 1:
        return f"1x{hidden_sizes[0]}"
    if len(set(hidden_sizes)) == 1:
        return f"{len(hidden_sizes)}x{hidden_sizes[0]}"
    return "x".join(str(h) for h in hidden_sizes)


@dataclass(frozen=True)
class DataConfig:
    n_train: int = 100
    n_val: int = 500
    n_test: int = 2000
    data_seed: int = 12345
    sampling: str = "random"  # "random" hoặc "grid"
    normalize_input: bool = True


@dataclass(frozen=True)
class ModelConfig:
    hidden_sizes: tuple[int, ...] = (32,)
    activation: str = "tanh"
    weight_init: str = "xavier_uniform"


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 5e-3
    batch_size: int = 32
    max_epochs: int = 2000
    patience: int = 200
    min_delta: float = 1e-7


@dataclass(frozen=True)
class ExperimentConfig:
    architectures: tuple[tuple[int, ...], ...] = ARCHITECTURES
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["architectures"] = [list(arch) for arch in self.architectures]
        payload["seeds"] = list(self.seeds)
        payload["model"]["hidden_sizes"] = list(self.model.hidden_sizes)
        return payload
