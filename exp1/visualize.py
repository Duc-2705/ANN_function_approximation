"""Vẽ đồ thị cho thực nghiệm 1."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = ["#2f6f9f", "#d1495b", "#edae49", "#00798c", "#6a4c93"]

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def plot_fit_and_error(
    x_dense: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    title: str,
    path: str | Path,
) -> None:
    """Hai panel: hàm gốc – dự đoán và sai số theo x."""
    error = y_pred - y_true

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    ax = axes[0]
    ax.plot(x_dense, y_true, color="black", lw=1.8, label="Hàm gốc f(x)")
    ax.plot(x_dense, y_pred, color=COLORS[1], lw=1.8, ls="--", label="ANN dự đoán")
    ax.scatter(
        x_train, y_train, s=16, color=COLORS[0], alpha=0.7, label="Điểm huấn luyện"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Hàm gốc và hàm xấp xỉ")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    ax.plot(x_dense, error, color=COLORS[2], lw=1.5)
    ax.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$\hat{f}(x)-f(x)$")
    ax.set_title(f"Sai số theo x (max = {np.max(np.abs(error)):.3e})")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_comparison(summary: pd.DataFrame, path: str | Path) -> None:
    """So sánh MAE, RMSE, Maximum Error giữa các kiến trúc (mean ± std)."""
    metrics = [
        ("test_mae", "MAE (test)"),
        ("test_rmse", "RMSE (test)"),
        ("test_max_error", "Maximum Error (test)"),
    ]
    labels = summary["architecture"].astype(str).tolist()
    positions = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    for ax, (metric, title) in zip(axes, metrics):
        mean = summary[f"{metric}_mean"].to_numpy(dtype=float)
        std = np.nan_to_num(summary[f"{metric}_std"].to_numpy(dtype=float), nan=0.0)
        lower = np.minimum(std, mean)
        yerr = np.vstack([lower, std])
        colors = [COLORS[i % len(COLORS)] for i in range(len(labels))]
        ax.bar(positions, mean, yerr=yerr, capsize=3, color=colors, alpha=0.9)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
        ax.set_title(title, fontsize=12)
        ax.tick_params(axis="y", labelsize=9)
        ax.margins(x=0.12)

    fig.suptitle("Thực nghiệm 1: ảnh hưởng của kiến trúc mạng", fontsize=13)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_learning_curves(
    histories: dict[str, list[list[dict]]], path: str | Path
) -> None:
    """Loss train/validation theo epoch, trung bình ±1 std qua 5 seed."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    keys = [("train_mse", "MSE trên tập huấn luyện"), ("val_mse", "MSE trên validation")]

    for ax, (key, title) in zip(axes, keys):
        for idx, (label, runs) in enumerate(histories.items()):
            if not runs:
                continue
            color = COLORS[idx % len(COLORS)]
            max_len = max(len(run) for run in runs)
            padded = np.full((len(runs), max_len), np.nan)
            for i, run in enumerate(runs):
                padded[i, : len(run)] = [entry[key] for entry in run]
            mean = np.nanmean(padded, axis=0)
            std = np.nanstd(padded, axis=0)
            epochs = np.arange(1, max_len + 1)
            ax.plot(epochs, mean, color=color, lw=1.8, label=label)
            # Trên thang log, cận dưới mean - std có thể âm ở các epoch đầu;
            # giữ cận dưới theo một tỉ lệ của mean để tránh dải thẳng đứng.
            lower = np.maximum(mean - std, np.maximum(mean * 0.2, 1e-12))
            ax.fill_between(epochs, lower, mean + std, color=color, alpha=0.15)
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE (thang log)")
        ax.set_title(title)
        ax.legend(fontsize=8, frameon=False)

    fig.suptitle("Đường học của năm kiến trúc (trung bình 5 seed)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
