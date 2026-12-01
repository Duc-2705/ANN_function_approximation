"""Kiến trúc mạng MLP (1x32) với các hàm kích hoạt Sigmoid, Tanh, ReLU và khởi tạo trọng số chuẩn."""

from typing import Sequence
import torch
import torch.nn as nn


ACTIVATION_DISPLAY_NAMES: dict[str, str] = {
    "sigmoid": "Sigmoid",
    "tanh": "Tanh",
    "relu": "ReLU",
}


def get_activation_layer(name: str) -> nn.Module:
    key = name.strip().lower()
    if key == "sigmoid":
        return nn.Sigmoid()
    if key == "tanh":
        return nn.Tanh()
    if key == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation function: '{name}'. Choose from ['sigmoid', 'tanh', 'relu'].")


class MLPRegressor(nn.Module):
    """Mạng neuron truyền thẳng nhiều lớp (MLP) cho bài toán xấp xỉ hàm 1 biến:
    f_hat(x) = sum_{j=1}^m v_j * sigma(w_j * x + b_j) + c (với 1 lớp ẩn gồm m=32 neuron).
    Hỗ trợ khởi tạo trọng số đồng nhất (Xavier uniform) hoặc phù hợp để đảm bảo tính công bằng
    và khả năng tái lập khi so sánh Sigmoid, Tanh và ReLU.
    """

    def __init__(
        self,
        input_dim: int = 1,
        hidden_layers: Sequence[int] = (32,),
        output_dim: int = 1,
        activation: str = "tanh",
        init_mode: str = "xavier_uniform",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_layers = tuple(hidden_layers)
        self.output_dim = output_dim
        self.activation_name = activation.strip().lower()
        self.init_mode = init_mode

        layers: list[nn.Module] = []
        in_features = input_dim
        for hidden_units in self.hidden_layers:
            layers.append(nn.Linear(in_features, hidden_units))
            layers.append(get_activation_layer(self.activation_name))
            in_features = hidden_units
        layers.append(nn.Linear(in_features, output_dim))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        """Khởi tạo trọng số chuẩn xác với cùng quy tắc để so sánh công bằng giữa các hàm kích hoạt."""
        for module in self.net:
            if isinstance(module, nn.Linear):
                if self.init_mode == "xavier_uniform":
                    nn.init.xavier_uniform_(module.weight)
                elif self.init_mode == "kaiming_uniform":
                    nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
