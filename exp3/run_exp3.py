"""Điểm chạy chính: 4 số lượng điểm train × 5 random seeds."""
from pathlib import Path
import json
import platform
import sys
import numpy as np
import pandas as pd
import torch

from .config import ExperimentConfig, save_config
from .data import make_dataset, make_evaluation_grids
from .train import train_model
from .evaluate import evaluate_model
from .visualize import (
    plot_fit_and_error, plot_comparison, plot_learning_curves,
)

def write_report(summary: pd.DataFrame, output_path: Path):
    lines = [
        "# Báo cáo tự động – Thực nghiệm 3",
        "",
        "## Mục tiêu",
        "Khảo sát ảnh hưởng của số lượng điểm huấn luyện đến khả năng "
        "xấp xỉ hàm f(x)=sin(x) trên [-π, π].",
        "",
        "## Thiết lập",
        "- Mạng MLP: 1 lớp ẩn × 32 neuron, activation Tanh.",
        "- Optimizer: Adam; mỗi cấu hình chạy 5 random seeds.",
        "- Các tập validation/test là lưới cố định, dùng chung giữa các cấu hình.",
        "- Chỉ số báo cáo trên tập test: MAE, RMSE, Maximum Error.",
        "",
        "## Kết quả (mean ± std)",
        "",
        "| N_train | MAE | RMSE | Maximum Error |",
        "|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {int(row['n_train'])} "
            f"| {row['test_MAE_mean']:.6g} ± {row['test_MAE_std']:.2g} "
            f"| {row['test_RMSE_mean']:.6g} ± {row['test_RMSE_std']:.2g} "
            f"| {row['test_Max_Error_mean']:.6g} ± "
            f"{row['test_Max_Error_std']:.2g} |"
        )
    lines += [
        "",
        "## Nhận xét cần hoàn thiện",
        "Dựa vào bảng số liệu và các đồ thị, hãy nhận xét xu hướng thay đổi "
        "của sai số khi tăng số điểm huấn luyện. Không mặc định rằng sai số "
        "luôn giảm; cần giải thích theo kết quả thực tế.",
        "",
        "## Khả năng tái lập",
        "Cấu hình và thông tin môi trường được lưu trong `run_manifest.json`; "
        "kết quả từng lần chạy nằm trong `metrics_per_seed.csv`.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")

def main():
    config = ExperimentConfig()
    output_dir = config.output_dir
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    device = config.resolved_device()

    x_val, y_val, x_test, y_test = make_evaluation_grids(
        config.x_min, config.x_max, config.n_validation, config.n_test
    )

    rows = []
    histories_by_n = {}
    predictions_by_n = {}
    best_by_n = {}

    print(f"Thiết bị: {device}")
    print("Bắt đầu thực nghiệm 3...")

    for n_train in config.train_sizes:
        print(f"\n=== N_train = {n_train} ===")
        histories_by_n[n_train] = []
        candidates = []

        for seed in config.seeds:
            dataset = make_dataset(
                n_train, seed, config.x_min, config.x_max,
                x_val, y_val, x_test, y_test
            )
            trained = train_model(
                dataset=dataset,
                hidden_units=config.hidden_units,
                learning_rate=config.learning_rate,
                max_epochs=config.max_epochs,
                patience=config.patience,
                min_delta=config.min_delta,
                seed=seed,
                device=device,
            )
            metrics, _, y_test_pred = evaluate_model(
                trained.model, dataset, device
            )
            histories_by_n[n_train].append(trained.history)
            row = {
                "n_train": n_train,
                "seed": seed,
                **metrics,
                "best_epoch": trained.best_epoch,
                "training_seconds": trained.training_seconds,
            }
            rows.append(row)
            candidates.append((metrics["test_RMSE"], seed, y_test_pred, dataset))
            print(
                f"seed={seed}: test RMSE={metrics['test_RMSE']:.6g}, "
                f"MAE={metrics['test_MAE']:.6g}, "
                f"epoch={trained.best_epoch}"
            )

        # Chọn lần chạy có RMSE test gần trung vị nhất để minh họa đồ thị.
        # Tập test chỉ dùng để đánh giá/chọn hình minh họa, không dùng huấn luyện.
        candidates.sort(key=lambda item: item[0])
        _, chosen_seed, chosen_pred, chosen_data = candidates[len(candidates)//2]
        predictions_by_n[n_train] = chosen_pred
        best_by_n[n_train] = chosen_seed
        plot_fit_and_error(
            x_test, y_test, chosen_pred,
            chosen_data.x_train.numpy().reshape(-1),
            chosen_data.y_train.numpy().reshape(-1),
            n_train,
            figures_dir / f"sin_fit_and_error_N{n_train}.png",
        )

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(output_dir / "metrics_per_seed.csv", index=False)

    metric_cols = [
        "train_MAE", "train_RMSE", "train_Max_Error",
        "test_MAE", "test_RMSE", "test_Max_Error",
        "generalization_gap_RMSE", "best_epoch", "training_seconds",
    ]
    grouped = per_seed.groupby("n_train")[metric_cols].agg(["mean", "std"])
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    summary = grouped.reset_index()
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)

    plot_comparison(
        x_test, y_test, predictions_by_n,
        figures_dir / "comparison_training_points.png"
    )
    plot_learning_curves(
        histories_by_n, figures_dir / "learning_curves.png"
    )
    write_report(summary, output_dir / "summary_report.md")

    manifest = {
        "experiment": "exp3_training_points",
        "description": "Ảnh hưởng của số lượng điểm huấn luyện",
        "config": config.to_json_dict(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "device_used": device,
        "illustration_seed_by_n": best_by_n,
        "note": (
            "Train points are evenly spaced; validation/test grids are fixed "
            "and shared across all configurations."
        ),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_config(config, output_dir / "config_used.json")

    print("\nHoàn thành!")
    print(f"Kết quả được lưu tại: {output_dir.resolve()}")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
