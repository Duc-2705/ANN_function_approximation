"""CLI chạy thực nghiệm 1: 5 kiến trúc x 5 seed, xuất artifacts.

Ví dụ:
    python exp1/run_exp1.py
    python exp1/run_exp1.py --quick
    python exp1/run_exp1.py --seeds 0 1 2 --epochs 1000
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import numpy as np
import pandas as pd
import torch

from exp1.config import (
    ARCHITECTURES,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    RESULTS_DIR,
    TrainConfig,
    arch_label,
)
from exp1.data import build_datasets, make_scaler
from exp1.evaluate import regression_metrics, summarize_runs
from exp1.functions import FUNCTION, dense_grid
from exp1.model import build_model, count_parameters
from exp1.train import predict, seed_everything, train_model
from exp1.visualize import plot_comparison, plot_fit_and_error, plot_learning_curves


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Thực nghiệm 1: ảnh hưởng của kiến trúc mạng tới sai số xấp xỉ."
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--data-seed", type=int, default=12345)
    parser.add_argument("--sampling", default="random", choices=["random", "grid"])
    parser.add_argument("--outdir", default=str(RESULTS_DIR))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Chạy nhanh để kiểm tra pipeline (2 seed, 300 epoch).",
    )
    return parser.parse_args(argv)


def run_single(
    label: str,
    hidden_sizes: tuple[int, ...],
    seed: int,
    base_model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    data_cfg: DataConfig,
    device: str,
) -> tuple[dict, dict]:
    """Chạy một (kiến trúc, seed) và trả về (dòng kết quả, artifacts)."""
    seed_everything(seed)
    data = build_datasets(data_cfg)
    scaler = make_scaler(data_cfg)
    transform = scaler.transform if scaler is not None else (lambda x: x)

    model_cfg = ModelConfig(
        hidden_sizes=hidden_sizes,
        activation=base_model_cfg.activation,
        weight_init=base_model_cfg.weight_init,
    )
    model = build_model(model_cfg)
    model, history, best_epoch, elapsed = train_model(
        model,
        transform(data["x_train"]),
        data["y_train"],
        transform(data["x_val"]),
        data["y_val"],
        train_cfg,
        device=device,
    )

    pred_train = predict(model, data["x_train"], scaler, device)
    pred_val = predict(model, data["x_val"], scaler, device)
    pred_test = predict(model, data["x_test"], scaler, device)

    m_train = regression_metrics(data["y_train"], pred_train)
    m_val = regression_metrics(data["y_val"], pred_val)
    m_test = regression_metrics(data["y_test"], pred_test)

    row = {
        "function": FUNCTION.key,
        "function_name": FUNCTION.name,
        "formula": FUNCTION.formula,
        "domain": f"[{FUNCTION.a:.4f}, {FUNCTION.b:.4f}]",
        "architecture": label,
        "n_hidden_layers": len(hidden_sizes),
        "hidden_sizes": ",".join(str(h) for h in hidden_sizes),
        "activation": model_cfg.activation,
        "weight_init": model_cfg.weight_init,
        "n_params": count_parameters(model),
        "n_train": data_cfg.n_train,
        "n_val": data_cfg.n_val,
        "n_test": data_cfg.n_test,
        "sampling": data_cfg.sampling,
        "normalize_input": data_cfg.normalize_input,
        "data_seed": data_cfg.data_seed,
        "seed": seed,
        "learning_rate": train_cfg.learning_rate,
        "batch_size": min(train_cfg.batch_size, data_cfg.n_train),
        "max_epochs": train_cfg.max_epochs,
        "patience": train_cfg.patience,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_time_sec": elapsed,
        "train_mae": m_train["mae"],
        "train_rmse": m_train["rmse"],
        "val_mae": m_val["mae"],
        "val_rmse": m_val["rmse"],
        "test_mae": m_test["mae"],
        "test_rmse": m_test["rmse"],
        "test_max_error": m_test["max_error"],
        "gap_rmse": m_test["rmse"] - m_train["rmse"],
    }

    x_dense, y_dense = dense_grid()
    artifacts = {
        "history": history,
        "x_dense": x_dense,
        "y_dense_true": y_dense,
        "y_dense_pred": predict(model, x_dense, scaler, device),
        "x_train": data["x_train"],
        "y_train": data["y_train"],
    }
    return row, artifacts


def _fmt(mean: float, std: float) -> str:
    if np.isnan(std):
        return f"{mean:.3e}"
    return f"{mean:.3e} ± {std:.1e}"


def write_summary_report(
    path: Path, summary: pd.DataFrame, manifest: dict
) -> None:
    """Sinh báo cáo Markdown tổng hợp cho thực nghiệm 1."""
    lines = [
        "# Thực nghiệm 1 — Ảnh hưởng của kiến trúc mạng",
        "",
        f"- Thời điểm: {manifest['created_at']}",
        f"- Hàm: {FUNCTION.formula} trên {manifest['config']['data']['n_train']} điểm "
        f"huấn luyện",
        f"- Cấu hình cố định: {manifest['config']['model']['activation']} · "
        f"Xavier · lr={manifest['config']['train']['learning_rate']} · "
        f"{manifest['n_runs']} lượt chạy",
        f"- Thiết bị: {manifest['device']} · PyTorch {manifest['environment']['torch']}",
        "",
        "## Kết quả tổng hợp (mean ± std qua các seed)",
        "",
        "| Kiến trúc | Tham số | MAE | RMSE | Maximum Error | Gap | "
        "Thời gian (s) | Epoch TB |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['architecture']} | {row['n_params_mean']:.0f} "
            f"| {_fmt(row['test_mae_mean'], row['test_mae_std'])} "
            f"| {_fmt(row['test_rmse_mean'], row['test_rmse_std'])} "
            f"| {_fmt(row['test_max_error_mean'], row['test_max_error_std'])} "
            f"| {_fmt(row['gap_rmse_mean'], row['gap_rmse_std'])} "
            f"| {row['train_time_sec_mean']:.1f} "
            f"| {row['epochs_run_mean']:.0f} |"
        )

    rmse = {
        str(row["architecture"]): row["test_rmse_mean"]
        for _, row in summary.iterrows()
    }
    best = min(rmse, key=rmse.get)
    worst = max(rmse, key=rmse.get)
    ratio = rmse[worst] / rmse[best] if rmse[best] > 0 else float("nan")

    lines += [
        "",
        "## Nhận xét tự động",
        "",
        f"- RMSE tốt nhất: **{best}** ({rmse[best]:.3e}).",
        f"- RMSE kém nhất: **{worst}** ({rmse[worst]:.3e}), lớn hơn {ratio:.1f} lần.",
    ]
    width_keys = ["1x8", "1x32", "1x64"]
    if all(key in rmse for key in width_keys):
        lines.append(
            "- Xu hướng theo độ rộng: "
            + " → ".join(f"{key}: {rmse[key]:.3e}" for key in width_keys)
            + "."
        )
    depth_keys = ["1x64", "2x32", "3x32"]
    if all(key in rmse for key in depth_keys):
        lines.append(
            "- So sánh độ sâu: "
            + "; ".join(f"{key}: {rmse[key]:.3e}" for key in depth_keys)
            + "."
        )
    lines += [
        "- Thời gian huấn luyện bị ảnh hưởng bởi early stopping, nên chỉ so sánh "
        "tương đối trong cùng một lần chạy.",
        "",
        "> Báo cáo này được sinh tự động từ metrics_per_seed.csv. Các nhận định định "
        "tính cần được nhóm kiểm tra lại trước khi đưa vào báo cáo cuối.",
        "",
        "## Cách chạy lại",
        "",
        "```bash",
        "python exp1/run_exp1.py --outdir results/exp1",
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = args.seeds
    if seeds is None:
        seeds = [0, 1] if args.quick else [0, 1, 2, 3, 4]
    if args.quick:
        args.epochs = min(args.epochs, 300)
        args.patience = min(args.patience, 50)

    exp_cfg = ExperimentConfig(
        seeds=tuple(seeds),
        data=DataConfig(
            n_train=args.n_train,
            data_seed=args.data_seed,
            sampling=args.sampling,
        ),
        train=TrainConfig(
            learning_rate=args.lr,
            batch_size=args.batch_size,
            max_epochs=args.epochs,
            patience=args.patience,
        ),
    )

    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = PROJECT_ROOT / outdir
    figures_dir = outdir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    (outdir / ".gitkeep").touch(exist_ok=True)

    print("=" * 76)
    print(f"Thực nghiệm 1 | hàm {FUNCTION.formula} | seed: {seeds}")
    print(
        f"Kiến trúc: {', '.join(arch_label(a) for a in ARCHITECTURES)} | "
        f"{exp_cfg.model.activation} · Xavier | lr={exp_cfg.train.learning_rate} "
        f"batch={exp_cfg.train.batch_size} max_epochs={exp_cfg.train.max_epochs} "
        f"patience={exp_cfg.train.patience}"
    )
    print(f"Kết quả: {outdir}")
    print("=" * 76)

    start = time.perf_counter()
    rows: list[dict] = []
    artifacts: dict[tuple[str, int], dict] = {}
    histories: dict[str, list[list[dict]]] = {}

    for hidden_sizes in exp_cfg.architectures:
        label = arch_label(hidden_sizes)
        histories[label] = []
        for seed in seeds:
            row, art = run_single(
                label,
                hidden_sizes,
                seed,
                exp_cfg.model,
                exp_cfg.train,
                exp_cfg.data,
                args.device,
            )
            rows.append(row)
            artifacts[(label, seed)] = art
            histories[label].append(art["history"])
            print(
                f"[{label}] seed={seed} test_RMSE={row['test_rmse']:.3e} "
                f"max_err={row['test_max_error']:.3e} "
                f"epochs={row['epochs_run']:>4} time={row['train_time_sec']:.2f}s"
            )

    elapsed = time.perf_counter() - start
    df = pd.DataFrame(rows)
    summary = summarize_runs(df)

    per_seed_path = outdir / "metrics_per_seed.csv"
    summary_path = outdir / "metrics_summary.csv"
    df.to_csv(per_seed_path, index=False, encoding="utf-8")
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    manifest = {
        "experiment": "exp1_architecture",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": elapsed,
        "device": args.device,
        "n_runs": len(df),
        "architectures": [arch_label(a) for a in exp_cfg.architectures],
        "seeds": list(exp_cfg.seeds),
        "config": exp_cfg.to_dict(),
        "cli": vars(args),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
        },
        "outputs": {
            "metrics_per_seed": per_seed_path.name,
            "metrics_summary": summary_path.name,
            "figures_dir": "figures/",
        },
    }
    manifest_path = outdir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.no_plots:
        for hidden_sizes in exp_cfg.architectures:
            label = arch_label(hidden_sizes)
            art = artifacts[(label, seeds[0])]
            plot_fit_and_error(
                art["x_dense"],
                art["y_dense_true"],
                art["y_dense_pred"],
                art["x_train"],
                art["y_train"],
                f"Kiến trúc {label} — {FUNCTION.formula} · "
                f"{exp_cfg.model.activation} · N_train={exp_cfg.data.n_train} "
                f"(seed {seeds[0]})",
                figures_dir / f"arch_{label}_fit_and_error.png",
            )
        plot_comparison(summary, figures_dir / "comparison_architectures.png")
        plot_learning_curves(histories, figures_dir / "learning_curves.png")

    write_summary_report(outdir / "summary_report.md", summary, manifest)

    print("-" * 76)
    print(
        summary[
            ["architecture", "n_params_mean", "test_mae_mean", "test_rmse_mean",
             "test_max_error_mean", "train_time_sec_mean"]
        ].to_string(index=False)
    )
    print(f"\nHoàn tất trong {elapsed:.1f}s")
    print(f"  {per_seed_path}")
    print(f"  {summary_path}")
    print(f"  {manifest_path}")
    print(f"  {outdir / 'summary_report.md'}")
    if not args.no_plots:
        print(f"  {figures_dir} ({len(exp_cfg.architectures) + 2} hình)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
