"""Mạng MLP một lớp ẩn, 32 neuron, hàm kích hoạt Tanh."""
import torch
from torch import nn

class FunctionApproximator(nn.Module):
    def __init__(self, hidden_units: int = 32):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(1, hidden_units),
            nn.Tanh(),
            nn.Linear(hidden_units, 1),
        )
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.network(x)
