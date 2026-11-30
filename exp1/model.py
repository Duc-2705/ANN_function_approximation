"""Mạng MLP dùng chung cho các kiến trúc của thực nghiệm 1."""

from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
}
WEIGHT_INITS = {"xavier_uniform", "xavier_normal", "pytorch_default"}


class MLP(nn.Module):
    """MLP 1 đầu vào - các lớp ẩn - 1 đầu ra tuyến tính."""

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (32,),
        activation: str = "tanh",
        weight_init: str = "xavier_uniform",
    ) -> None:
        super().__init__()
        if not hidden_sizes:
            raise ValueError("Cần ít nhất một lớp ẩn.")
        if activation not in ACTIVATIONS:
            raise ValueError(
                f"Hàm kích hoạt {activation!r} không hỗ trợ. Chọn {list(ACTIVATIONS)}"
            )
        if weight_init not in WEIGHT_INITS:
            raise ValueError(
                f"Khởi tạo {weight_init!r} không hỗ trợ. Chọn {sorted(WEIGHT_INITS)}"
            )

        act_cls = ACTIVATIONS[activation]
        layers: list[nn.Module] = []
        in_dim = 1
        for hidden in hidden_sizes:
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(act_cls())
            in_dim = hidden
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

        self.hidden_sizes = tuple(hidden_sizes)
        self.activation = activation
        self.weight_init = weight_init
        if weight_init != "pytorch_default":
            self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            if self.weight_init == "xavier_uniform":
                nn.init.xavier_uniform_(module.weight)
            elif self.weight_init == "xavier_normal":
                nn.init.xavier_normal_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(cfg: ModelConfig) -> MLP:
    return MLP(cfg.hidden_sizes, cfg.activation, cfg.weight_init)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
