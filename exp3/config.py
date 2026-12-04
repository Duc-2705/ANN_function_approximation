"""Cấu hình tập trung cho thực nghiệm 3."""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math

@dataclass(frozen=True)
class ExperimentConfig:
    # Bài toán
    x_min: float = -math.pi
    x_max: float = math.pi
    train_sizes: tuple = (20, 50, 100, 500)
    seeds: tuple = (11, 22, 33, 44, 55)

    # MLP: 1 đầu vào -> 32 neuron Tanh -> 1 đầu ra
    hidden_units: int = 32
    learning_rate: float = 0.01
    max_epochs: int = 3000
    patience: int = 300
    min_delta: float = 1e-9

    # Dữ liệu đánh giá cố định và dùng chung cho mọi cấu hình
    n_validation: int = 400
    n_test: int = 1000

    # Thiết bị: tự chọn CUDA nếu có, nếu không dùng CPU
    device: str = "auto"

    # Đường dẫn
    output_dir: Path = Path("results") / "exp3"

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def to_json_dict(self) -> dict:
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        data["train_sizes"] = list(self.train_sizes)
        data["seeds"] = list(self.seeds)
        data["resolved_device"] = self.resolved_device()
        return data

def save_config(config: ExperimentConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(config.to_json_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
