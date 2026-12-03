"""Tính MAE, RMSE, Maximum Error, chênh lệch train/test, độ ổn định giữa các seed và phân tích vùng sai số."""

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
import torch

from .data import DatasetBundle
from .model import ACTIVATION_DISPLAY_NAMES
from .train import TrainResult


@dataclass
class RunEvaluation:
    activation: str
    activation_display: str
    seed: int
    n_params: int
    best_epoch: int
    stopped_epoch: int
    training_time_sec: float
    train_mae: float
    train_rmse: float
    train_max_error: float
    val_mae: float
    val_rmse: float
    val_max_error: float
    test_mae: float
    test_rmse: float
    test_max_error: float
    generalization_gap_mae: float
    generalization_gap_rmse: float
    max_error_x: float
    y_test_pred: np.ndarray
    abs_error_test: np.ndarray
    signed_error_test: np.ndarray
    # Phân tích theo vùng trên [-pi, pi]: vùng biên, vùng cực trị (đỉnh/đáy), vùng gần gốc 0 (uốn)
    region_zero_mae: float
    region_extrema_mae: float
    region_boundary_mae: float


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Tính 3 chỉ số sai số chuẩn theo Mục 5.4:
    - MAE = (1/M) * sum |f(x_i) - f_hat(x_i)|
    - RMSE = sqrt((1/M) * sum (f(x_i) - f_hat(x_i))^2)
    - Maximum Error = max_i |f(x_i) - f_hat(x_i)|
    """
    abs_err = np.abs(y_true - y_pred)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    max_err = float(np.max(abs_err))
    return mae, rmse, max_err


def predict_numpy(model: torch.nn.Module, x_norm: np.ndarray, device: torch.device | None = None) -> np.ndarray:
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        inp = torch.tensor(x_norm, dtype=torch.float32, device=device).unsqueeze(1)
        out = model(inp).squeeze(1).cpu().numpy().astype(np.float64)
    return out


def evaluate_run(train_result: TrainResult, bundle: DatasetBundle) -> RunEvaluation:
    """Đánh giá đầy đủ một lượt chạy trên cả 3 tập train, val, test và phân tích vùng sai số."""
    model = train_result.model
    y_train_pred = predict_numpy(model, bundle.x_train_norm)
    y_val_pred = predict_numpy(model, bundle.x_val_norm)
    y_test_pred = predict_numpy(model, bundle.x_test_norm)

    train_mae, train_rmse, train_max = compute_regression_metrics(bundle.y_train, y_train_pred)
    val_mae, val_rmse, val_max = compute_regression_metrics(bundle.y_val, y_val_pred)
    test_mae, test_rmse, test_max = compute_regression_metrics(bundle.y_test, y_test_pred)

    abs_err_test = np.abs(bundle.y_test - y_test_pred)
    signed_err_test = y_test_pred - bundle.y_test
    max_idx = int(np.argmax(abs_err_test))
    max_error_x = float(bundle.x_test[max_idx])

    # Phân tích vùng sai số trên miền [-pi, pi] của hàm f1(x) = sin(x):
    # 1. Vùng lân cận điểm uốn x ≈ 0: |x| <= 0.5
    # 2. Vùng lân cận điểm cực trị x ≈ ±pi/2 (độ cong lớn nhất): ||x| - pi/2| <= 0.5
    # 3. Vùng biên x ≈ ±pi: |x| >= pi - 0.5
    x_t = bundle.x_test
    mask_zero = np.abs(x_t) <= 0.5
    mask_extrema = np.abs(np.abs(x_t) - (math.pi / 2.0)) <= 0.5
    mask_boundary = np.abs(x_t) >= (math.pi - 0.5)

    region_zero_mae = float(np.mean(abs_err_test[mask_zero]))
    region_extrema_mae = float(np.mean(abs_err_test[mask_extrema]))
    region_boundary_mae = float(np.mean(abs_err_test[mask_boundary]))

    act_key = train_result.activation.lower()
    return RunEvaluation(
        activation=act_key,
        activation_display=ACTIVATION_DISPLAY_NAMES.get(act_key, act_key),
        seed=train_result.seed,
        n_params=model.count_parameters(),
        best_epoch=train_result.best_epoch,
        stopped_epoch=train_result.stopped_epoch,
        training_time_sec=train_result.training_time_sec,
        train_mae=train_mae,
        train_rmse=train_rmse,
        train_max_error=train_max,
        val_mae=val_mae,
        val_rmse=val_rmse,
        val_max_error=val_max,
        test_mae=test_mae,
        test_rmse=test_rmse,
        test_max_error=test_max,
        generalization_gap_mae=test_mae - train_mae,
        generalization_gap_rmse=test_rmse - train_rmse,
        max_error_x=max_error_x,
        y_test_pred=y_test_pred,
        abs_error_test=abs_err_test,
        signed_error_test=signed_err_test,
        region_zero_mae=region_zero_mae,
        region_extrema_mae=region_extrema_mae,
        region_boundary_mae=region_boundary_mae,
    )


def build_metrics_tables(
    evaluations: list[RunEvaluation],
    activations_order: tuple[str, ...] = ("sigmoid", "tanh", "relu"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Xây dựng 3 bảng DataFrame chuẩn:
    1. per_seed_df: Kết quả chi tiết 15 lượt chạy (3 hàm kích hoạt x 5 seeds).
    2. summary_df: Bảng tổng hợp mean ± std của MAE, RMSE, Max Error, thời gian huấn luyện, độ ổn định (CV).
    3. region_df: Phân tích sai số theo từng vùng đặc trưng của hàm sin(x) (vùng gần gốc 0, vùng đỉnh/đáy ±pi/2, vùng biên ±pi).
    """
    rows = []
    for ev in evaluations:
        rows.append(
            {
                "activation": ev.activation,
                "activation_display": ev.activation_display,
                "seed": ev.seed,
                "n_params": ev.n_params,
                "best_epoch": ev.best_epoch,
                "stopped_epoch": ev.stopped_epoch,
                "training_time_sec": ev.training_time_sec,
                "train_mae": ev.train_mae,
                "train_rmse": ev.train_rmse,
                "train_max_error": ev.train_max_error,
                "val_mae": ev.val_mae,
                "val_rmse": ev.val_rmse,
                "val_max_error": ev.val_max_error,
                "test_mae": ev.test_mae,
                "test_rmse": ev.test_rmse,
                "test_max_error": ev.test_max_error,
                "generalization_gap_mae": ev.generalization_gap_mae,
                "generalization_gap_rmse": ev.generalization_gap_rmse,
                "max_error_x": ev.max_error_x,
                "region_zero_mae": ev.region_zero_mae,
                "region_extrema_mae": ev.region_extrema_mae,
                "region_boundary_mae": ev.region_boundary_mae,
            }
        )
    per_seed_df = pd.DataFrame(rows)

    summary_rows = []
    region_rows = []

    for act in activations_order:
        sub = per_seed_df[per_seed_df["activation"] == act]
        if sub.empty:
            continue
        disp = sub["activation_display"].iloc[0]

        def m_s(col: str) -> tuple[float, float]:
            return float(sub[col].mean()), float(sub[col].std(ddof=1))

        test_mae_m, test_mae_s = m_s("test_mae")
        test_rmse_m, test_rmse_s = m_s("test_rmse")
        test_max_m, test_max_s = m_s("test_max_error")
        train_mae_m, train_mae_s = m_s("train_mae")
        train_rmse_m, train_rmse_s = m_s("train_rmse")
        gap_rmse_m, gap_rmse_s = m_s("generalization_gap_rmse")
        time_m, time_s = m_s("training_time_sec")
        best_ep_m, best_ep_s = m_s("best_epoch")
        stop_ep_m, stop_ep_s = m_s("stopped_epoch")

        # Hệ số biến thiên CV = std / mean đánh giá độ ổn định giữa 5 lần chạy (càng thấp càng ổn định)
        cv_test_rmse = test_rmse_s / max(test_rmse_m, 1e-12)

        summary_rows.append(
            {
                "activation": act,
                "activation_display": disp,
                "n_runs": len(sub),
                "test_mae_mean": test_mae_m,
                "test_mae_std": test_mae_s,
                "test_rmse_mean": test_rmse_m,
                "test_rmse_std": test_rmse_s,
                "test_max_error_mean": test_max_m,
                "test_max_error_std": test_max_s,
                "train_mae_mean": train_mae_m,
                "train_mae_std": train_mae_s,
                "train_rmse_mean": train_rmse_m,
                "train_rmse_std": train_rmse_s,
                "generalization_gap_rmse_mean": gap_rmse_m,
                "generalization_gap_rmse_std": gap_rmse_s,
                "best_epoch_mean": best_ep_m,
                "best_epoch_std": best_ep_s,
                "stopped_epoch_mean": stop_ep_m,
                "stopped_epoch_std": stop_ep_s,
                "training_time_sec_mean": time_m,
                "training_time_sec_std": time_s,
                "stability_cv_rmse": cv_test_rmse,
            }
        )

        rz_m, rz_s = m_s("region_zero_mae")
        re_m, re_s = m_s("region_extrema_mae")
        rb_m, rb_s = m_s("region_boundary_mae")
        max_x_m, max_x_s = m_s("max_error_x")
        abs_max_x_m = float(sub["max_error_x"].abs().mean())

        region_rows.append(
            {
                "activation": act,
                "activation_display": disp,
                "region_zero_mae_mean": rz_m,
                "region_zero_mae_std": rz_s,
                "region_extrema_mae_mean": re_m,
                "region_extrema_mae_std": re_s,
                "region_boundary_mae_mean": rb_m,
                "region_boundary_mae_std": rb_s,
                "max_error_mean": test_max_m,
                "max_error_std": test_max_s,
                "mean_abs_max_error_location_x": abs_max_x_m,
                "max_error_location_x_mean": max_x_m,
                "max_error_location_x_std": max_x_s,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    region_df = pd.DataFrame(region_rows)
    return per_seed_df, summary_df, region_df
