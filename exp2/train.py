"""Vòng lặp huấn luyện mạng MLP với thuật toán Adam, hàm mất mát MSE, Early Stopping và đo thời gian."""

import copy
from dataclasses import dataclass
import random
import time
import numpy as np
import torch
import torch.nn as nn

from .config import Exp2Config, DEFAULT_CONFIG
from .data import DatasetBundle, create_dataloaders
from .model import MLPRegressor


def set_all_seeds(seed: int) -> None:
    """Cố định toàn bộ random seed cho Python, NumPy và PyTorch để đảm bảo tái lập 100%."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainResult:
    activation: str
    seed: int
    model: MLPRegressor
    train_loss_history: list[float]
    val_loss_history: list[float]
    grad_norm_history: list[float]
    best_epoch: int
    stopped_epoch: int
    best_val_mse: float
    training_time_sec: float


def train_single_run(
    activation: str,
    seed: int,
    bundle: DatasetBundle,
    config: Exp2Config = DEFAULT_CONFIG,
    device: torch.device | None = None,
) -> TrainResult:
    """Huấn luyện 1 mô hình MLP với hàm kích hoạt `activation` và random `seed` cố định."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_all_seeds(seed)
    train_loader, train_ds, val_ds = create_dataloaders(
        bundle=bundle,
        batch_size=config.batch_size,
        seed=seed,
    )

    model = MLPRegressor(
        input_dim=config.input_dim,
        hidden_layers=config.hidden_layers,
        output_dim=config.output_dim,
        activation=activation,
        init_mode="xavier_uniform",
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    x_tr_full, y_tr_full = train_ds.tensors[0].to(device), train_ds.tensors[1].to(device)
    x_va_full, y_va_full = val_ds.tensors[0].to(device), val_ds.tensors[1].to(device)

    train_loss_history: list[float] = []
    val_loss_history: list[float] = []
    grad_norm_history: list[float] = []

    best_val_mse = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
    stopped_epoch = config.max_epochs

    start_time = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        epoch_grad_norms: list[float] = []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()

            # Ghi nhận chuẩn L2 của gradient để phân tích quá trình huấn luyện (vanishing/active gradients)
            total_norm_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2).item()
                    total_norm_sq += param_norm * param_norm
            epoch_grad_norms.append(total_norm_sq ** 0.5)

            optimizer.step()

        grad_norm_history.append(float(np.mean(epoch_grad_norms)))

        # Đánh giá full-batch MSE trên tập train và tập val sau mỗi epoch
        model.eval()
        with torch.no_grad():
            train_mse = float(criterion(model(x_tr_full), y_tr_full).item())
            val_mse = float(criterion(model(x_va_full), y_va_full).item())

        train_loss_history.append(train_mse)
        val_loss_history.append(val_mse)

        if val_mse < best_val_mse - config.early_stopping_min_delta:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                stopped_epoch = epoch
                break

    elapsed_sec = time.perf_counter() - start_time
    model.load_state_dict(best_state)
    model.eval()

    return TrainResult(
        activation=activation,
        seed=seed,
        model=model,
        train_loss_history=train_loss_history,
        val_loss_history=val_loss_history,
        grad_norm_history=grad_norm_history,
        best_epoch=best_epoch,
        stopped_epoch=stopped_epoch,
        best_val_mse=best_val_mse,
        training_time_sec=elapsed_sec,
    )
