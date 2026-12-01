"""Vẽ bộ đồ thị chuẩn báo cáo cho Thực nghiệm 2 (hàm gốc vs ANN, sai số theo x, dải độ ổn định 5 seeds, learning curves)."""

from pathlib import Path
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import DatasetBundle
from .evaluate import RunEvaluation
from .model import ACTIVATION_DISPLAY_NAMES
from .train import TrainResult


# Bảng màu khoa học, tương phản rõ cho 3 hàm kích hoạt
ACTIVATION_COLORS: dict[str, str] = {
    "sigmoid": "#D95F02",  # Cam đậm
    "tanh": "#1B9E77",     # Xanh ngọc đậm
    "relu": "#7570B3",     # Tím xanh
}


def _setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )


def _set_pi_ticks(ax: plt.Axes) -> None:
    ticks = [-math.pi, -math.pi / 2, 0.0, math.pi / 2, math.pi]
    labels = [r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)


def plot_single_activation_fit_and_error(
    activation: str,
    evals_for_act: list[RunEvaluation],
    bundle: DatasetBundle,
    save_path: Path,
) -> Path:
    """Vẽ đồ thị 2 panel (trên: hàm gốc f1(x)=sin(x), đường trung bình ANN + dải ±1 std qua 5 seeds + điểm train;
    dưới: sai số tuyệt đối |f(x) - f_hat(x)| theo x của cả 5 seeds và đường trung bình)."""
    _setup_plot_style()
    disp = ACTIVATION_DISPLAY_NAMES.get(activation, activation)
    color = ACTIVATION_COLORS.get(activation, "#1f77b4")

    preds = np.stack([ev.y_test_pred for ev in evals_for_act], axis=0)  # (5, N_test)
    abs_errs = np.stack([ev.abs_error_test for ev in evals_for_act], axis=0)

    pred_mean = np.mean(preds, axis=0)
    pred_std = np.std(preds, axis=0, ddof=1)
    err_mean = np.mean(abs_errs, axis=0)
    err_std = np.std(abs_errs, axis=0, ddof=1)

    mae_mean = float(np.mean([ev.test_mae for ev in evals_for_act]))
    rmse_mean = float(np.mean([ev.test_rmse for ev in evals_for_act]))
    max_mean = float(np.mean([ev.test_max_error for ev in evals_for_act]))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})

    # Panel 1: Hàm gốc vs Dự đoán ANN + điểm huấn luyện
    ax1.plot(bundle.x_test, bundle.y_test, color="black", lw=2.0, label=r"Hàm gốc $f_1(x) = \sin(x)$")
    ax1.plot(
        bundle.x_test,
        pred_mean,
        color=color,
        lw=2.0,
        ls="--",
        label=f"Dự đoán ANN ({disp} - TB 5 seeds)",
    )
    ax1.fill_between(
        bundle.x_test,
        pred_mean - pred_std,
        pred_mean + pred_std,
        color=color,
        alpha=0.22,
        label=r"Dải dao động $\pm 1\sigma$ (5 seeds)",
    )
    ax1.scatter(
        bundle.x_train,
        bundle.y_train,
        color="#2b2b2b",
        s=14,
        alpha=0.55,
        zorder=4,
        label=f"Điểm huấn luyện ($N_{{train}}={len(bundle.x_train)}$)",
    )
    ax1.set_ylabel(r"$y = f_1(x)$")
    ax1.set_title(
        f"Thực nghiệm 2: Xấp xỉ hàm $f_1(x)=\\sin(x)$ với hàm kích hoạt {disp} (MLP 1×32)\n"
        f"Test MAE = {mae_mean:.5f} | RMSE = {rmse_mean:.5f} | Max Error = {max_mean:.5f}"
    )
    ax1.legend(loc="upper left", frameon=True)

    # Panel 2: Sai số tuyệt đối theo x
    for idx, ev in enumerate(evals_for_act):
        ax2.plot(
            bundle.x_test,
            ev.abs_error_test,
            color=color,
            alpha=0.28,
            lw=0.9,
            label="Các lần chạy (5 seeds)" if idx == 0 else None,
        )
    ax2.plot(
        bundle.x_test,
        err_mean,
        color=color,
        lw=2.0,
        label=f"Sai số tuyệt đối TB $|f(x) - \\hat{{f}}(x)|$ ({disp})",
    )
    ax2.fill_between(
        bundle.x_test,
        np.maximum(0.0, err_mean - err_std),
        err_mean + err_std,
        color=color,
        alpha=0.18,
    )
    _set_pi_ticks(ax2)
    ax2.set_xlabel(r"$x \in [-\pi, \pi]$")
    ax2.set_ylabel(r"Sai số $|f_1(x) - \hat{f}_1(x)|$")
    ax2.legend(loc="upper center", frameon=True)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_comparison_all_activations(
    all_evals: dict[str, list[RunEvaluation]],
    bundle: DatasetBundle,
    save_path: Path,
) -> Path:
    """Đồ thị tổng hợp so sánh trực tiếp Sigmoid, Tanh và ReLU trên cùng hệ trục:
    - Panel 1: Hàm gốc vs đường dự đoán trung bình của 3 hàm kích hoạt
    - Panel 2: Sai số tuyệt đối |f(x) - f_hat(x)| theo x (thang tuyến tính)
    - Panel 3: Sai số tuyệt đối theo x (thang log10) để thấy rõ chênh lệch bậc độ lớn giữa Tanh/Sigmoid và ReLU.
    """
    _setup_plot_style()
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(9.2, 9.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0, 1.0]}
    )

    ax1.plot(bundle.x_test, bundle.y_test, color="black", lw=2.2, label=r"Hàm gốc $f_1(x) = \sin(x)$")
    ax1.scatter(
        bundle.x_train,
        bundle.y_train,
        color="#555555",
        s=12,
        alpha=0.45,
        label=f"Điểm huấn luyện ($N_{{train}}={len(bundle.x_train)}$)",
    )

    for act in ("sigmoid", "tanh", "relu"):
        if act not in all_evals:
            continue
        evs = all_evals[act]
        disp = ACTIVATION_DISPLAY_NAMES.get(act, act)
        color = ACTIVATION_COLORS.get(act, "#1f77b4")

        preds = np.stack([e.y_test_pred for e in evs], axis=0)
        errs = np.stack([e.abs_error_test for e in evs], axis=0)
        pred_mean = np.mean(preds, axis=0)
        err_mean = np.mean(errs, axis=0)
        err_std = np.std(errs, axis=0, ddof=1)
        rmse_m = float(np.mean([e.test_rmse for e in evs]))

        ax1.plot(
            bundle.x_test,
            pred_mean,
            color=color,
            lw=1.8,
            ls="--",
            label=f"{disp} (Test RMSE = {rmse_m:.5f})",
        )

        ax2.plot(bundle.x_test, err_mean, color=color, lw=1.9, label=f"{disp} (TB 5 seeds)")
        ax2.fill_between(
            bundle.x_test,
            np.maximum(0.0, err_mean - err_std),
            err_mean + err_std,
            color=color,
            alpha=0.18,
        )

        ax3.plot(
            bundle.x_test,
            np.maximum(err_mean, 1e-7),
            color=color,
            lw=1.9,
            label=f"{disp} (log-scale)",
        )

    ax1.set_title("So sánh khả năng xấp xỉ hàm $f_1(x) = \\sin(x)$ giữa 3 hàm kích hoạt: Sigmoid, Tanh và ReLU")
    ax1.set_ylabel(r"$y = f_1(x)$")
    ax1.legend(loc="upper left", ncol=2, frameon=True)

    ax2.set_ylabel(r"Sai số $|f_1(x) - \hat{f}_1(x)|$")
    ax2.set_title("Phân bố sai số tuyệt đối theo $x$ (Thang tuyến tính, dải $\\pm 1\\sigma$)")
    ax2.legend(loc="upper center", ncol=3, frameon=True)

    ax3.set_yscale("log")
    ax3.set_ylabel(r"$\log_{10}|f_1(x) - \hat{f}_1(x)|$")
    ax3.set_title("Phân bố sai số tuyệt đối theo $x$ (Thang Logarit cơ số 10)")
    _set_pi_ticks(ax3)
    ax3.set_xlabel(r"$x \in [-\pi, \pi]$")
    ax3.legend(loc="lower center", ncol=3, frameon=True)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_learning_curves_and_stability(
    all_train_results: dict[str, list[TrainResult]],
    all_evals: dict[str, list[RunEvaluation]],
    save_path: Path,
) -> Path:
    """Vẽ đồ thị quá trình hội tụ (Learning Curves - Validation MSE theo epoch) và biểu đồ cột/boxplot
    so sánh độ chính xác & độ ổn định giữa 5 lần chạy của Sigmoid, Tanh, ReLU."""
    _setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ax_lc, ax_bar = axes

    # Panel trái: Quá trình giảm hàm mất mát Validation MSE theo epoch (log scale)
    for act in ("sigmoid", "tanh", "relu"):
        if act not in all_train_results:
            continue
        trs = all_train_results[act]
        disp = ACTIVATION_DISPLAY_NAMES.get(act, act)
        color = ACTIVATION_COLORS.get(act, "#1f77b4")

        max_len = max(len(t.val_loss_history) for t in trs)
        padded = np.full((len(trs), max_len), np.nan, dtype=np.float64)
        for i, t in enumerate(trs):
            h = np.asarray(t.val_loss_history, dtype=np.float64)
            padded[i, : len(h)] = h
            # Giữ giá trị cuối nếu dừng sớm để tính đường trung bình ổn định
            if len(h) < max_len:
                padded[i, len(h) :] = h[-1]

        epochs = np.arange(1, max_len + 1)
        mean_curve = np.nanmean(padded, axis=0)
        p25 = np.nanpercentile(padded, 25, axis=0)
        p75 = np.nanpercentile(padded, 75, axis=0)

        ax_lc.plot(epochs, mean_curve, color=color, lw=2.0, label=f"{disp} (Val MSE TB)")
        ax_lc.fill_between(epochs, p25, p75, color=color, alpha=0.2)

    ax_lc.set_yscale("log")
    ax_lc.set_xlabel("Epoch")
    ax_lc.set_ylabel("Validation MSE (Log scale)")
    ax_lc.set_title("Quá trình hội tụ hàm mất mát Validation MSE theo Epoch")
    ax_lc.legend(loc="upper right", frameon=True)

    # Panel phải: So sánh MAE, RMSE, Max Error (Mean ± Std trên 5 seeds)
    acts = [a for a in ("sigmoid", "tanh", "relu") if a in all_evals]
    x_pos = np.arange(len(acts))
    width = 0.25

    mae_means = [float(np.mean([e.test_mae for e in all_evals[a]])) for a in acts]
    mae_stds = [float(np.std([e.test_mae for e in all_evals[a]], ddof=1)) for a in acts]
    rmse_means = [float(np.mean([e.test_rmse for e in all_evals[a]])) for a in acts]
    rmse_stds = [float(np.std([e.test_rmse for e in all_evals[a]], ddof=1)) for a in acts]
    max_means = [float(np.mean([e.test_max_error for e in all_evals[a]])) for a in acts]
    max_stds = [float(np.std([e.test_max_error for e in all_evals[a]], ddof=1)) for a in acts]

    ax_bar.bar(x_pos - width, mae_means, width, yerr=mae_stds, capsize=4, label="Test MAE", color="#4C72B0")
    ax_bar.bar(x_pos, rmse_means, width, yerr=rmse_stds, capsize=4, label="Test RMSE", color="#55A868")
    ax_bar.bar(x_pos + width, max_means, width, yerr=max_stds, capsize=4, label="Test Max Error", color="#C44E52")

    ax_bar.set_yscale("log")
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels([ACTIVATION_DISPLAY_NAMES.get(a, a) for a in acts])
    ax_bar.set_ylabel("Giá trị sai số trên tập Test (Log scale)")
    ax_bar.set_title("So sánh sai số & độ ổn định (Mean ± Std qua 5 seeds)")
    ax_bar.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path
