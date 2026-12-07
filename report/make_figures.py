"""Tạo bộ hình so sánh chỉ số thống nhất cho báo cáo từ các file CSV kết quả."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = ["#2f6f9f", "#d1495b", "#edae49", "#00798c", "#6a4c93"]

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

METRIC_TITLES = {
    "test_mae": "MAE (test)",
    "test_rmse": "RMSE (test)",
    "test_max_error": "Maximum Error (test)",
    "test_MAE": "MAE (test)",
    "test_RMSE": "RMSE (test)",
    "test_Max_Error": "Maximum Error (test)",
}


def _yerr(mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    std = np.nan_to_num(std, nan=0.0)
    return np.vstack([np.minimum(std, mean), std])


def bar_panel(
    df: pd.DataFrame,
    x_col: str,
    x_labels: list[str],
    metric_keys: list[str],
    suptitle: str,
    path: Path,
    logy: bool = False,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    positions = np.arange(len(df))

    for ax, key in zip(axes, metric_keys):
        mean = df[f"{key}_mean"].to_numpy(dtype=float)
        std = df[f"{key}_std"].to_numpy(dtype=float)
        colors = [COLORS[i % len(COLORS)] for i in range(len(df))]
        ax.bar(positions, mean, yerr=_yerr(mean, std), capsize=3, color=colors, alpha=0.9)
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(bottom=max(np.min(mean) / 10, 1e-6))
        ax.set_xticks(positions)
        ax.set_xticklabels(x_labels, rotation=15, ha="right", fontsize=10)
        ax.set_title(METRIC_TITLES[key], fontsize=12)
        ax.tick_params(axis="y", labelsize=9)
        ax.margins(x=0.12)

    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def line_panel(
    df: pd.DataFrame,
    x_col: str,
    metric_keys: list[str],
    suptitle: str,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    x = df[x_col].to_numpy(dtype=float)

    for ax, key in zip(axes, metric_keys):
        mean = df[f"{key}_mean"].to_numpy(dtype=float)
        std = df[f"{key}_std"].to_numpy(dtype=float)
        ax.errorbar(x, mean, yerr=_yerr(mean, std), marker="o", ms=5, lw=1.6,
                    capsize=3, color=COLORS[0])
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in x], fontsize=10)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Số điểm huấn luyện", fontsize=10)
        ax.set_title(METRIC_TITLES[key], fontsize=12)
        ax.tick_params(axis="y", labelsize=9)
        ax.margins(x=0.1)

    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    # Thực nghiệm 1: kiến trúc
    df1 = pd.read_csv(ROOT / "results" / "exp1" / "metrics_summary.csv")
    bar_panel(
        df1,
        "architecture",
        df1["architecture"].astype(str).tolist(),
        ["test_mae", "test_rmse", "test_max_error"],
        "Thực nghiệm 1: ảnh hưởng của kiến trúc mạng",
        OUT / "exp1_metrics.png",
    )

    # Thực nghiệm 2: hàm kích hoạt
    df2 = pd.read_csv(ROOT / "results" / "exp2" / "metrics_summary.csv")
    bar_panel(
        df2,
        "activation",
        df2["activation_display"].astype(str).tolist(),
        ["test_mae", "test_rmse", "test_max_error"],
        "Thực nghiệm 2: ảnh hưởng của hàm kích hoạt",
        OUT / "exp2_metrics.png",
    )

    # Thực nghiệm 3: số điểm huấn luyện
    df3 = pd.read_csv(ROOT / "results" / "exp3" / "metrics_summary.csv")
    line_panel(
        df3,
        "n_train",
        ["test_MAE", "test_RMSE", "test_Max_Error"],
        "Thực nghiệm 3: ảnh hưởng của số điểm huấn luyện",
        OUT / "exp3_metrics.png",
    )

    # Thực nghiệm 4: dạng hàm
    df4 = pd.read_csv(ROOT / "results" / "exp4" / "metrics_summary.csv")
    bar_panel(
        df4,
        "function_key",
        [r"$f_1=\sin(x)$", r"$f_2=\sin(5x)/x$", r"$f_3=|x|$"],
        ["test_mae", "test_rmse", "test_max_error"],
        "Thực nghiệm 4: ảnh hưởng của đặc điểm hàm",
        OUT / "exp4_metrics.png",
        logy=True,
    )

    print("Created 4 figures in", OUT)


if __name__ == "__main__":
    main()
