"""Immutable configuration and reproducibility utilities for Experiment 4."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Exp4Config:
    """Single source of truth for Experiment 4 hyperparameters and settings."""

    hidden_dims: tuple[int, ...] = (32, 32)
    activation: str = "tanh"
    n_train: int = 200
    n_val: int = 50
    n_test: int = 1000
    data_seed: int = 2026
    model_seeds: tuple[int, ...] = (42, 43, 44, 45, 46)
    learning_rate: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 2000
    early_stopping_patience: int = 150
    early_stopping_min_delta: float = 1e-6
    scaler_type: str = "minmax_-1_1"
    output_dir: str = "results/exp4"


def set_global_seed(seed: int) -> None:
    """Synchronize random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
