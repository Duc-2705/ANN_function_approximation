"""MLP architecture with Xavier initialization for 1D function approximation."""

from __future__ import annotations

import torch
import torch.nn as nn


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "tanh":
        return nn.Tanh()
    if key == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation: {name}")


class MLPApproximator(nn.Module):
    """Fully-connected MLP: Input(1) -> hidden_dims (Tanh) -> Output(1)."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (32, 32),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one hidden layer")
        self.hidden_dims = hidden_dims
        self.activation = activation

        layers: list[nn.Module] = []
        in_dim = 1
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(_make_activation(activation))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        hidden_gain = nn.init.calculate_gain(self.activation.lower())
        last_idx = len(self.net) - 1
        for idx, module in enumerate(self.net):
            if isinstance(module, nn.Linear):
                gain = 1.0 if idx == last_idx else hidden_gain
                nn.init.xavier_uniform_(module.weight, gain=gain)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
