"""Evaluation metrics, error-region analysis, and multi-seed aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from exp4.data import DatasetBundle
from exp4.functions import TargetFunction
from exp4.train import TrainResult


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and Max Error between ground truth and predictions."""
    y_t = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    diff = np.abs(y_t - y_p)
    return {
        "mae": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "max_error": float(np.max(diff)),
    }


def analyze_error_regions(
    x_test: np.ndarray,
    abs_error: np.ndarray,
    target_fn: TargetFunction,
) -> dict[str, float]:
    """Quantify where approximation errors concentrate on the test grid."""
    x_flat = np.asarray(x_test, dtype=np.float64).reshape(-1)
    err_flat = np.asarray(abs_error, dtype=np.float64).reshape(-1)

    max_idx = int(np.argmax(err_flat))
    x_at_max_error = float(x_flat[max_idx])

    low, high = target_fn.focus_region
    focus_mask = (x_flat >= low) & (x_flat <= high)
    outside_mask = ~focus_mask

    focus_region_mae = float(np.mean(err_flat[focus_mask])) if np.any(focus_mask) else 0.0
    outside_focus_mae = float(np.mean(err_flat[outside_mask])) if np.any(outside_mask) else 0.0
    focus_to_outside_ratio = float(focus_region_mae / (outside_focus_mae + 1e-12))

    domain_low, domain_high = target_fn.domain
    span = domain_high - domain_low
    boundary_thresh = 0.35 * span
    center = 0.5 * (domain_low + domain_high)
    boundary_mask = np.abs(x_flat - center) >= boundary_thresh
    boundary_region_mae = (
        float(np.mean(err_flat[boundary_mask])) if np.any(boundary_mask) else 0.0
    )

    return {
        "x_at_max_error": x_at_max_error,
        "focus_region_mae": focus_region_mae,
        "outside_focus_mae": outside_focus_mae,
        "focus_to_outside_ratio": focus_to_outside_ratio,
        "boundary_region_mae": boundary_region_mae,
    }


def evaluate_run(
    train_result: TrainResult,
    dataset: DatasetBundle,
    target_fn: TargetFunction,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, float | str | int], dict[str, float | str | int], np.ndarray]:
    """Evaluate a trained model on train and test sets and return metric records."""
    model = train_result.model
    model.eval()
    with torch.no_grad():
        x_train_t = torch.from_numpy(dataset.x_train_scaled).to(device)
        x_test_t = torch.from_numpy(dataset.x_test_scaled).to(device)
        y_pred_train = model(x_train_t).cpu().numpy()
        y_pred_test = model(x_test_t).cpu().numpy()

    train_metrics = compute_metrics(dataset.y_train, y_pred_train)
    test_metrics = compute_metrics(dataset.y_test, y_pred_test)
    abs_error_test = np.abs(dataset.y_test - y_pred_test)
    region_metrics = analyze_error_regions(dataset.x_test_raw, abs_error_test, target_fn)

    per_seed_row: dict[str, float | str | int] = {
        "function_key": target_fn.key,
        "function_name": target_fn.name,
        "seed": int(seed),
        "train_mae": train_metrics["mae"],
        "train_rmse": train_metrics["rmse"],
        "test_mae": test_metrics["mae"],
        "test_rmse": test_metrics["rmse"],
        "test_max_error": test_metrics["max_error"],
        "generalization_gap_rmse": test_metrics["rmse"] - train_metrics["rmse"],
        "train_time_sec": train_result.train_time_sec,
        "best_epoch": train_result.best_epoch,
        "stopped_epoch": train_result.stopped_epoch,
        "best_val_loss": train_result.best_val_loss,
        "x_at_max_error": region_metrics["x_at_max_error"],
        "focus_region_mae": region_metrics["focus_region_mae"],
        "outside_focus_mae": region_metrics["outside_focus_mae"],
        "focus_to_outside_ratio": region_metrics["focus_to_outside_ratio"],
    }

    region_row: dict[str, float | str | int] = {
        "function_key": target_fn.key,
        "seed": int(seed),
        "focus_low": float(target_fn.focus_region[0]),
        "focus_high": float(target_fn.focus_region[1]),
        "x_at_max_error": region_metrics["x_at_max_error"],
        "test_max_error": test_metrics["max_error"],
        "focus_region_mae": region_metrics["focus_region_mae"],
        "outside_focus_mae": region_metrics["outside_focus_mae"],
        "focus_to_outside_ratio": region_metrics["focus_to_outside_ratio"],
        "boundary_region_mae": region_metrics["boundary_region_mae"],
    }

    return per_seed_row, region_row, y_pred_test.reshape(-1)


def aggregate_results(per_seed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed metrics into mean and std per function."""
    metric_cols = [
        "train_mae",
        "train_rmse",
        "test_mae",
        "test_rmse",
        "test_max_error",
        "generalization_gap_rmse",
        "train_time_sec",
        "best_epoch",
        "focus_region_mae",
        "outside_focus_mae",
        "focus_to_outside_ratio",
    ]
    rows: list[dict[str, float | str | int]] = []
    for fn_key, group in per_seed_df.groupby("function_key", sort=False):
        row: dict[str, float | str | int] = {
            "function_key": str(fn_key),
            "function_name": str(group["function_name"].iloc[0]),
            "n_seeds": int(len(group)),
        }
        for col in metric_cols:
            vals = group[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)
