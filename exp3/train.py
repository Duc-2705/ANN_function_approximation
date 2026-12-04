"""Huấn luyện MLP bằng Adam và early stopping theo validation MSE."""
from dataclasses import dataclass
import copy
import random
import time
import numpy as np
import torch
from torch import nn
from .model import FunctionApproximator

@dataclass
class TrainingResult:
    model: FunctionApproximator
    history: list
    best_epoch: int
    training_seconds: float

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_model(dataset, hidden_units: int, learning_rate: float,
                max_epochs: int, patience: int, min_delta: float,
                seed: int, device: str) -> TrainingResult:
    set_seed(seed)
    model = FunctionApproximator(hidden_units).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    x_train, y_train = dataset.x_train.to(device), dataset.y_train.to(device)
    x_val, y_val = dataset.x_val.to(device), dataset.y_val.to(device)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    wait = 0
    history = []
    start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        train_pred = model(x_train)
        train_loss = loss_fn(train_pred, y_train)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
            train_loss_value = loss_fn(model(x_train), y_train).item()

        history.append({
            "epoch": epoch,
            "train_mse": float(train_loss_value),
            "val_mse": float(val_loss),
        })

        if val_loss < best_val - min_delta:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            break

    elapsed = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    return TrainingResult(model, history, best_epoch, elapsed)
