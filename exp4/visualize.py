"""Publication-quality figures for Experiment 4."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from exp4.data import DatasetBundle
from exp4.functions import TargetFunction
from exp4.train import TrainResult


def plot_function_fit_and_error(
    target_fn: TargetFunction,
    dataset: DatasetBundle,
    y_preds_by_seed: list[np.ndarray],
    output_path: Path,
) -> None:
    """Plot ground truth vs mean+/-std ANN fit and pointwise absolute error."""
    x_test = dataset.x_test_raw.reshape(-1)
    y_true = dataset.y_test.reshape(-1)
    preds = np.vstack([p.reshape(-1) for p in y_preds_by_seed])

    pred_mean = np.mean(preds, axis=0)
    pred_std = np.std(preds, axis=0, ddof=1) if preds.shape[0] > 1 else np.zeros_like(pred_mean)

    abs_errors = np.abs(preds - y_true[None, :])
    err_mean = np.mean(abs_errors, axis=0)
    err_min = np.min(abs_errors, axis=0)
    err_max = np.max(abs_errors, axis=0)

    max_err_idx = int(np.argmax(err_mean))
    max_err_x = float(x_test[max_err_idx])
    max_err_y = float(err_mean[max_err_idx])

    fig, (ax_fit, ax_err) = plt.subplots(
        2, 1, figsize=(9, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]}
    )

    ax_fit.plot(x_test, y_true, color="black", linewidth=2.0, label="Ground Truth $f(x)$")
    ax_fit.plot(
        x_test,
        pred_mean,
        color="tab:red",
        linestyle="--",
        linewidth=1.8,
        label=r"ANN Mean $\bar{\hat{f}}(x)$",
    )
    ax_fit.fill_between(
        x_test,
        pred_mean - pred_std,
        pred_mean + pred_std,
        color="tab:red",
        alpha=0.2,
        label=r"ANN $\pm 1$ std",
    )
    ax_fit.scatter(
        dataset.x_train_raw.reshape(-1),
        dataset.y_train.reshape(-1),
        s=14,
        color="tab:blue",
        alpha=0.45,
        label=f"Train samples (N={len(dataset.y_train)})",
        zorder=3,
    )
    ax_fit.set_ylabel(r"$f(x)$")
    ax_fit.set_title(f"{target_fn.name} ({target_fn.latex}) — Approximation across {len(y_preds_by_seed)} seeds")
    ax_fit.grid(True, linestyle=":", alpha=0.6)
    ax_fit.legend(loc="best", fontsize=9)

    low, high = target_fn.focus_region
    ax_err.axvspan(
        low,
        high,
        color="gold",
        alpha=0.22,
        label=f"Focus region [{low:.2f}, {high:.2f}]",
    )
    ax_err.plot(x_test, err_mean, color="tab:purple", linewidth=1.8, label="Mean $|f(x) - \\hat{f}(x)|$")
    ax_err.fill_between(
        x_test,
        err_min,
        err_max,
        color="tab:purple",
        alpha=0.18,
        label="Min–Max error band",
    )
    ax_err.scatter(
        [max_err_x],
        [max_err_y],
        color="crimson",
        s=45,
        zorder=5,
        label=f"Peak mean error = {max_err_y:.4f} at x={max_err_x:.2f}",
    )
    ax_err.set_xlabel("$x$")
    ax_err.set_ylabel("Absolute Error")
    ax_err.grid(True, linestyle=":", alpha=0.6)
    ax_err.legend(loc="best", fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_all_functions(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot grouped bar chart comparing Test MAE, RMSE, and Max Error across functions."""
    metrics = [
        ("test_mae", "Test MAE", "tab:blue"),
        ("test_rmse", "Test RMSE", "tab:orange"),
        ("test_max_error", "Test Max Error", "tab:red"),
    ]
    fn_keys = summary_df["function_key"].tolist()
    x = np.arange(len(fn_keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5.2))
    all_means: list[float] = []

    for idx, (prefix, label, color) in enumerate(metrics):
        means = summary_df[f"{prefix}_mean"].to_numpy(dtype=np.float64)
        stds = summary_df[f"{prefix}_std"].to_numpy(dtype=np.float64)
        all_means.extend(means.tolist())
        offset = (idx - 1) * width
        ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=label,
            color=color,
            alpha=0.88,
        )

    positive_means = [m for m in all_means if m > 0]
    if positive_means and (max(positive_means) / min(positive_means) > 10.0):
        ax.set_yscale("log")
        ax.set_ylabel("Error (log scale)")
    else:
        ax.set_ylabel("Error")

    ax.set_xticks(x)
    ax.set_xticklabels(fn_keys)
    ax.set_title("Comparison of Test Approximation Errors Across Target Functions (Mean ± Std)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curves(
    histories_by_fn: dict[str, list[TrainResult]],
    target_functions: dict[str, TargetFunction],
    output_path: Path,
) -> None:
    """Plot Train vs Validation MSE learning curves (log scale) for all three functions."""
    fn_keys = list(target_functions.keys())
    fig, axes = plt.subplots(1, len(fn_keys), figsize=(15, 4.5), sharey=True)
    if len(fn_keys) == 1:
        axes = [axes]

    for ax, fn_key in zip(axes, fn_keys):
        runs = histories_by_fn[fn_key]
        for idx, run in enumerate(runs):
            epochs = np.arange(1, len(run.train_losses) + 1)
            train_lbl = "Train MSE" if idx == 0 else None
            val_lbl = "Val MSE" if idx == 0 else None
            ax.plot(epochs, run.train_losses, color="tab:blue", alpha=0.5, linewidth=1.2, label=train_lbl)
            ax.plot(epochs, run.val_losses, color="tab:orange", alpha=0.65, linewidth=1.2, linestyle="--", label=val_lbl)

        ax.set_yscale("log")
        ax.set_title(target_functions[fn_key].name)
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize=9)

    axes[0].set_ylabel("MSE Loss (log scale)")
    fig.suptitle("Training & Validation Learning Curves Across Seeds", y=1.02)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
