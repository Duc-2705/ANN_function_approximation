"""Training loop with Adam, MSE loss, and early stopping."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from exp4.config import Exp4Config, set_global_seed
from exp4.data import DatasetBundle
from exp4.model import MLPApproximator


@dataclass
class TrainResult:
    """Outputs and training history of a single model run."""

    model: MLPApproximator
    train_losses: list[float]
    val_losses: list[float]
    best_epoch: int
    stopped_epoch: int
    best_val_loss: float
    train_time_sec: float


def train_single_run(
    dataset: DatasetBundle,
    cfg: Exp4Config,
    seed: int,
    device: torch.device,
) -> TrainResult:
    """Train one MLPApproximator with early stopping on validation MSE."""
    set_global_seed(seed)

    model = MLPApproximator(
        hidden_dims=cfg.hidden_dims,
        activation=cfg.activation,
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    x_train_t = torch.from_numpy(dataset.x_train_scaled).to(device)
    y_train_t = torch.from_numpy(dataset.y_train).to(device)
    x_val_t = torch.from_numpy(dataset.x_val_scaled).to(device)
    y_val_t = torch.from_numpy(dataset.y_val).to(device)

    train_dataset = TensorDataset(
        torch.from_numpy(dataset.x_train_scaled),
        torch.from_numpy(dataset.y_train),
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=generator,
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    best_epoch = 0
    stopped_epoch = cfg.max_epochs
    best_state_dict = copy.deepcopy(model.state_dict())
    patience_counter = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start_time = time.perf_counter()

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_loss = float(criterion(model(x_train_t), y_train_t).item())
            val_loss = float(criterion(model(x_val_t), y_val_t).item())

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss - cfg.early_stopping_min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= cfg.early_stopping_patience:
            stopped_epoch = epoch
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_time_sec = time.perf_counter() - start_time

    model.load_state_dict(best_state_dict)
    model.eval()

    return TrainResult(
        model=model,
        train_losses=train_losses,
        val_losses=val_losses,
        best_epoch=best_epoch,
        stopped_epoch=stopped_epoch,
        best_val_loss=best_val_loss,
        train_time_sec=train_time_sec,
    )
