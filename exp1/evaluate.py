"""Chỉ số đánh giá và tổng hợp kết quả thực nghiệm 1."""

from __future__ import annotations

import numpy as np
import pandas as pd

SUMMARY_METRICS = [
    "train_mae",
    "train_rmse",
    "test_mae",
    "test_rmse",
    "test_max_error",
    "gap_rmse",
    "train_time_sec",
    "best_epoch",
    "epochs_run",
    "n_params",
]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, Maximum Error và MSE."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true và y_pred phải cùng kích thước.")

    err = y_pred - y_true
    abs_err = np.abs(err)
    return {
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "max_error": float(np.max(abs_err)),
        "mse": float(np.mean(err**2)),
    }


def summarize_runs(df: pd.DataFrame, group_col: str = "architecture") -> pd.DataFrame:
    """Tổng hợp mean và độ lệch chuẩn của các chỉ số theo kiến trúc."""
    if df.empty:
        raise ValueError("DataFrame rỗng, không có gì để tổng hợp.")
    grouped = df.groupby(group_col, sort=False)
    summary = grouped[SUMMARY_METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary["n_runs"] = grouped.size().values
    return summary
