"""Vòng lặp huấn luyện: MSE, lan truyền ngược, Adam, early stopping."""

from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import TrainConfig


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _as_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device).reshape(-1, 1)


def evaluate_mse(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device
) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(x.to(device)).reshape(-1)
        target = y.to(device).reshape(-1)
        return float(nn.functional.mse_loss(pred, target).item())


def train_model(
    model: nn.Module,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    cfg: TrainConfig,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, list[dict[str, float]], int, float]:
    """Huấn luyện và trả về (model tốt nhất, history, best_epoch, thời gian)."""
    device = torch.device(device)
    model.to(device)

    x_train = _as_tensor(train_x, device)
    y_train = _as_tensor(train_y, device).reshape(-1)
    x_val = _as_tensor(val_x, device)
    y_val = _as_tensor(val_y, device).reshape(-1)

    batch_size = min(cfg.batch_size, len(x_train))
    loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []

    start = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        total_loss = 0.0
        n_samples = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb).reshape(-1)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            n_samples += len(xb)

        train_mse = total_loss / n_samples
        val_mse = evaluate_mse(model, x_val, y_val, device)
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})

        if val_mse < best_val - cfg.min_delta:
            best_val = val_mse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg.patience:
            break

    elapsed = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch, elapsed


@torch.no_grad()
def predict(
    model: nn.Module,
    x_raw: np.ndarray,
    scaler,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    device = torch.device(device)
    model.eval()
    x = scaler.transform(x_raw) if scaler is not None else np.asarray(x_raw)
    pred = model(_as_tensor(x, device)).reshape(-1).cpu().numpy()
    return pred.astype(np.float64)
