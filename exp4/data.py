"""Dataset generation and leak-free input scaling for Experiment 4."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from exp4.config import Exp4Config
from exp4.functions import TargetFunction


@dataclass
class DatasetBundle:
    """Container for raw and scaled train/val/test splits."""

    x_train_raw: np.ndarray
    y_train: np.ndarray
    x_val_raw: np.ndarray
    y_val: np.ndarray
    x_test_raw: np.ndarray
    y_test: np.ndarray
    x_train_scaled: np.ndarray
    x_val_scaled: np.ndarray
    x_test_scaled: np.ndarray
    scaler: MinMaxScaler


def generate_dataset(target_fn: TargetFunction, cfg: Exp4Config) -> DatasetBundle:
    """Generate train, val, and test splits and fit MinMaxScaler(-1, 1) on train only."""
    a, b = target_fn.domain
    rng = np.random.default_rng(cfg.data_seed)

    x_train_f64 = rng.uniform(a, b, size=(cfg.n_train, 1))
    x_val_f64 = rng.uniform(a, b, size=(cfg.n_val, 1))
    x_test_f64 = np.linspace(a, b, cfg.n_test).reshape(-1, 1)

    y_train_f64 = np.asarray(target_fn.fn(x_train_f64), dtype=np.float64).reshape(-1, 1)
    y_val_f64 = np.asarray(target_fn.fn(x_val_f64), dtype=np.float64).reshape(-1, 1)
    y_test_f64 = np.asarray(target_fn.fn(x_test_f64), dtype=np.float64).reshape(-1, 1)

    for split_name, arr in (("y_train", y_train_f64), ("y_val", y_val_f64), ("y_test", y_test_f64)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in {split_name} for {target_fn.key}")

    x_train_raw = x_train_f64.astype(np.float32)
    x_val_raw = x_val_f64.astype(np.float32)
    x_test_raw = x_test_f64.astype(np.float32)

    y_train = y_train_f64.astype(np.float32)
    y_val = y_val_f64.astype(np.float32)
    y_test = y_test_f64.astype(np.float32)

    scaler = MinMaxScaler(feature_range=(-1, 1))
    x_train_scaled = scaler.fit_transform(x_train_raw).astype(np.float32)
    x_val_scaled = scaler.transform(x_val_raw).astype(np.float32)
    x_test_scaled = scaler.transform(x_test_raw).astype(np.float32)

    return DatasetBundle(
        x_train_raw=x_train_raw,
        y_train=y_train,
        x_val_raw=x_val_raw,
        y_val=y_val,
        x_test_raw=x_test_raw,
        y_test=y_test,
        x_train_scaled=x_train_scaled,
        x_val_scaled=x_val_scaled,
        x_test_scaled=x_test_scaled,
        scaler=scaler,
    )
