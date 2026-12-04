"""Vẽ đồ thị xấp xỉ, sai số và learning curves."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_fit_and_error(x_test, y_true, y_pred, x_train, y_train,
                       n_train: int, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    error = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax1.plot(x_test, y_true, label="Hàm gốc sin(x)", linewidth=2)
    ax1.plot(x_test, y_pred, "--", label="ANN dự đoán", linewidth=2)
    ax1.scatter(x_train, y_train, s=24, label="Điểm huấn luyện", zorder=3)
    ax1.set_title(f"Xấp xỉ sin(x) với N_train = {n_train}")
    ax1.set_ylabel("y")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax2.plot(x_test, error, label="Sai số tuyệt đối")
    ax2.set_xlabel("x")
    ax2.set_ylabel("|sin(x) - ANN(x)|")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

def plot_comparison(x_test, y_true, predictions_by_n, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(x_test, y_true, label="Hàm gốc sin(x)", linewidth=2.5)
    for n_train, pred in predictions_by_n.items():
        ax.plot(x_test, pred, "--", label=f"ANN, N={n_train}")
    ax.set_title("So sánh kết quả xấp xỉ theo số điểm huấn luyện")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

def plot_learning_curves(histories_by_n, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for n_train, histories in histories_by_n.items():
        max_len = max(len(h) for h in histories)
        vals = np.full((len(histories), max_len), np.nan)
        for i, history in enumerate(histories):
            vals[i, :len(history)] = [row["val_mse"] for row in history]
        mean_vals = np.nanmean(vals, axis=0)
        ax.plot(np.arange(1, max_len + 1), mean_vals, label=f"N={n_train}")
    ax.set_yscale("log")
    ax.set_title("Learning curves – validation MSE trung bình")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE (log scale)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
