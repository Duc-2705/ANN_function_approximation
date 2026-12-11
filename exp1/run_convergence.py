"""Thực nghiệm phụ của TN1: số iteration cần để đạt một mức RMSE dev cố định.

Với mỗi kiến trúc, quét learning rate trên một lưới nhỏ, chọn learning rate
cho kết quả ổn định/nhanh nhất, rồi chạy lại 5 seed với learning rate đó.
Mục tiêu là RMSE trên tập dev (validation), không dùng test để chọn mô hình.

Ví dụ:
    python exp1/run_convergence.py
    python exp1/run_convergence.py --target-rmse 0.02 --max-epochs 5000
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from exp1.config import (
    ARCHITECTURES,
    DataConfig,
    ModelConfig,
    RESULTS_DIR,
    arch_label,
)
from exp1.data import build_datasets, make_scaler
from exp1.evaluate import regression_metrics
from exp1.functions import FUNCTION
from exp1.model import build_model, count_parameters
from exp1.train import evaluate_mse, seed_everything

DEFAULT_TARGET_RMSE = 0.02
DEFAULT_STABLE_EPOCHS = 20
DEFAULT_MAX_EPOCHS = 5000
DEFAULT_LR_GRID = (1e-3, 2e-3, 5e-3, 1e-2, 2e-2)
DEFAULT_TUNE_SEEDS = (0, 1)
DEFAULT_FINAL_SEEDS = (0, 1, 2, 3, 4)
COLORS = ["#2f6f9f", "#d1495b", "#edae49", "#00798c", "#6a4c93"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TN1 phụ: số iteration để đạt RMSE dev mục tiêu."
    )
    parser.add_argument("--target-rmse", type=float, default=DEFAULT_TARGET_RMSE)
    parser.add_argument("--stable-epochs", type=int, default=DEFAULT_STABLE_EPOCHS)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument(
        "--lr-grid", type=float, nargs="+", default=list(DEFAULT_LR_GRID)
    )
    parser.add_argument(
        "--tune-seeds", type=int, nargs="+", default=list(DEFAULT_TUNE_SEEDS)
    )
    parser.add_argument(
        "--final-seeds", type=int, nargs="+", default=list(DEFAULT_FINAL_SEEDS)
    )
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--outdir", default=str(RESULTS_DIR / "convergence"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


def _tensors(data: dict[str, np.ndarray], scaler):
    def tx(key: str) -> torch.Tensor:
        x = scaler.transform(data[key]) if scaler is not None else data[key]
        return torch.as_tensor(x, dtype=torch.float32).reshape(-1, 1)

    return {
        "x_train": tx("x_train"),
        "y_train": torch.as_tensor(data["y_train"], dtype=torch.float32).reshape(-1, 1),
        "x_val": tx("x_val"),
        "y_val": torch.as_tensor(data["y_val"], dtype=torch.float32).reshape(-1, 1),
        "x_test": tx("x_test"),
        "y_test": torch.as_tensor(data["y_test"], dtype=torch.float32).reshape(-1, 1),
    }


def train_to_target(
    hidden_sizes: tuple[int, ...],
    learning_rate: float,
    seed: int,
    tensors: dict[str, torch.Tensor],
    target_rmse: float,
    stable_epochs: int,
    max_epochs: int,
    batch_size: int,
    device: str,
) -> dict:
    """Train một mô hình, dừng khi RMSE dev <= target liên tục stable_epochs."""
    seed_everything(seed)
    model_cfg = ModelConfig(
        hidden_sizes=hidden_sizes,
        activation="tanh",
        weight_init="xavier_uniform",
    )
    model = build_model(model_cfg)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.MSELoss()

    x_train = tensors["x_train"]
    y_train = tensors["y_train"]
    x_val = tensors["x_val"].to(device)
    y_val = tensors["y_val"].to(device).reshape(-1)
    batch = min(batch_size, len(x_train))
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    stable_count = 0
    first_target_epoch: int | None = None
    reached = False
    history: list[float] = []
    start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb).reshape(-1), yb.reshape(-1))
            loss.backward()
            optimizer.step()

        val_mse = evaluate_mse(model, x_val, y_val, device)
        val_rmse = float(math.sqrt(val_mse)) if math.isfinite(val_mse) else float("nan")
        history.append(val_rmse)

        if math.isfinite(val_rmse) and val_rmse < best_val:
            best_val = val_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if math.isfinite(val_rmse) and val_rmse <= target_rmse:
            stable_count += 1
            if first_target_epoch is None:
                first_target_epoch = epoch
            if stable_count >= stable_epochs:
                reached = True
                break
        else:
            stable_count = 0
            first_target_epoch = None

    elapsed = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        def pred(x: torch.Tensor) -> np.ndarray:
            return model(x.to(device)).reshape(-1).cpu().numpy().astype(np.float64)

        train_metrics = regression_metrics(
            y_train.reshape(-1).numpy(), pred(x_train)
        )
        val_metrics = regression_metrics(
            tensors["y_val"].reshape(-1).numpy(), pred(tensors["x_val"])
        )
        test_metrics = regression_metrics(
            tensors["y_test"].reshape(-1).numpy(), pred(tensors["x_test"])
        )

    steps_per_epoch = math.ceil(len(x_train) / batch)
    epochs_to_target = first_target_epoch if reached else None
    row = {
        "architecture": arch_label(hidden_sizes),
        "hidden_sizes": ",".join(str(h) for h in hidden_sizes),
        "n_params": count_parameters(model),
        "learning_rate": learning_rate,
        "seed": seed,
        "target_rmse": target_rmse,
        "stable_epochs_required": stable_epochs,
        "reached": bool(reached),
        "epochs_to_target": epochs_to_target,
        "iterations_to_target": (
            int(epochs_to_target * steps_per_epoch)
            if epochs_to_target is not None
            else None
        ),
        "steps_per_epoch": steps_per_epoch,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_time_sec": elapsed,
        "final_train_rmse": train_metrics["rmse"],
        "final_val_rmse": val_metrics["rmse"],
        "final_test_rmse": test_metrics["rmse"],
        "final_test_mae": test_metrics["mae"],
        "final_test_max_error": test_metrics["max_error"],
        "history_val_rmse": history,
    }
    return row


def select_learning_rates(sweep: pd.DataFrame) -> pd.DataFrame:
    grouped = sweep.groupby(["architecture", "learning_rate"], sort=False)
    stats = grouped.agg(
        n_runs=("seed", "count"),
        success_rate=("reached", "mean"),
        median_epochs=("epochs_to_target", "median"),
        mean_final_val_rmse=("final_val_rmse", "mean"),
        mean_train_time_sec=("train_time_sec", "mean"),
    ).reset_index()

    selection_rows: list[dict] = []
    for arch in sweep["architecture"].drop_duplicates():
        sub = stats[stats["architecture"] == arch].copy()
        sub["_epochs"] = sub["median_epochs"].fillna(np.inf)
        sub = sub.sort_values(
            ["success_rate", "_epochs", "mean_final_val_rmse"],
            ascending=[False, True, True],
        )
        best = sub.iloc[0]
        selection_rows.append(
            {
                "architecture": arch,
                "selected_lr": float(best["learning_rate"]),
                "success_rate": float(best["success_rate"]),
                "median_epochs": (
                    None
                    if pd.isna(best["median_epochs"])
                    else float(best["median_epochs"])
                ),
                "mean_final_val_rmse": float(best["mean_final_val_rmse"]),
                "mean_train_time_sec": float(best["mean_train_time_sec"]),
                "n_tuning_runs": int(best["n_runs"]),
            }
        )
    return pd.DataFrame(selection_rows)


def summarize_final(final: pd.DataFrame, target: float) -> pd.DataFrame:
    rows: list[dict] = []
    for arch, group in final.groupby("architecture", sort=False):
        reached = group[group["reached"]]
        epochs = reached["epochs_to_target"].dropna()
        iterations = reached["iterations_to_target"].dropna()
        rows.append(
            {
                "architecture": arch,
                "n_params": int(group["n_params"].iloc[0]),
                "selected_lr": float(group["learning_rate"].iloc[0]),
                "n_runs": len(group),
                "success_rate": float(group["reached"].mean()),
                "epochs_mean": float(epochs.mean()) if len(epochs) else float("nan"),
                "epochs_std": float(epochs.std(ddof=1)) if len(epochs) > 1 else float("nan"),
                "epochs_median": float(epochs.median()) if len(epochs) else float("nan"),
                "epochs_min": float(epochs.min()) if len(epochs) else float("nan"),
                "epochs_max": float(epochs.max()) if len(epochs) else float("nan"),
                "iterations_mean": float(iterations.mean()) if len(iterations) else float("nan"),
                "final_val_rmse_mean": float(group["final_val_rmse"].mean()),
                "final_test_rmse_mean": float(group["final_test_rmse"].mean()),
                "final_test_max_error_mean": float(group["final_test_max_error"].mean()),
                "train_time_sec_mean": float(group["train_time_sec"].mean()),
                "target_rmse": target,
            }
        )
    return pd.DataFrame(rows)


def plot_epochs(summary: pd.DataFrame, path: Path) -> None:
    labels = summary["architecture"].astype(str).tolist()
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    means = summary["epochs_mean"].to_numpy(dtype=float)
    stds = np.nan_to_num(summary["epochs_std"].to_numpy(dtype=float), nan=0.0)
    bars = ax.bar(
        positions,
        means,
        yerr=stds,
        capsize=4,
        color=[COLORS[i % len(COLORS)] for i in range(len(labels))],
        alpha=0.9,
    )
    for i, (bar, row) in enumerate(zip(bars, summary.itertuples())):
        text = f"{row.success_rate:.0%}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(stds) * 0.05,
            text,
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Epoch cần để đạt RMSE dev mục tiêu")
    ax.set_title("Số epoch hội tụ theo kiến trúc (mean ± std, nhãn: tỉ lệ seed đạt)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_curves(final: pd.DataFrame, target: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for idx, (arch, group) in enumerate(final.groupby("architecture", sort=False)):
        histories = [np.asarray(h, dtype=float) for h in group["history_val_rmse"]]
        max_len = max(len(h) for h in histories)
        padded = np.full((len(histories), max_len), np.nan)
        for i, h in enumerate(histories):
            padded[i, : len(h)] = h
        mean = np.nanmean(padded, axis=0)
        std = np.nanstd(padded, axis=0)
        epochs = np.arange(1, max_len + 1)
        color = COLORS[idx % len(COLORS)]
        ax.plot(epochs, mean, color=color, lw=1.7, label=arch)
        ax.fill_between(
            epochs,
            np.maximum(mean - std, 1e-6),
            mean + std,
            color=color,
            alpha=0.12,
        )
    ax.axhline(target, color="black", ls="--", lw=1.0, label=f"target = {target:g}")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation RMSE (thang log)")
    ax.set_title("Đường validation RMSE với learning rate đã chọn")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_lr_sweep(sweep: pd.DataFrame, path: Path) -> None:
    grouped = sweep.groupby(["architecture", "learning_rate"], sort=False).agg(
        median_epochs=("epochs_to_target", "median"),
        success_rate=("reached", "mean"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for idx, (arch, group) in enumerate(grouped.groupby("architecture", sort=False)):
        group = group.sort_values("learning_rate")
        ax.plot(
            group["learning_rate"],
            group["median_epochs"],
            marker="o",
            ms=4,
            lw=1.4,
            color=COLORS[idx % len(COLORS)],
            label=arch,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Median epoch đạt target")
    ax.set_title("Độ nhạy của số epoch theo learning rate")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_auto_summary(
    path: Path,
    selection: pd.DataFrame,
    summary: pd.DataFrame,
    manifest: dict,
) -> None:
    lines = [
        "# TN1 phụ — Số iteration để đạt RMSE dev mục tiêu",
        "",
        f"- Target RMSE dev: `{manifest['target_rmse']}`",
        f"- Yêu cầu ổn định: RMSE dev ≤ target trong "
        f"{manifest['stable_epochs']} epoch liên tiếp",
        f"- Max epoch: {manifest['max_epochs']}",
        f"- LR grid: {', '.join(str(x) for x in manifest['lr_grid'])}",
        f"- Seed tuning: {manifest['tune_seeds']}",
        f"- Seed final: {manifest['final_seeds']}",
        "",
        "## Learning rate được chọn",
        "",
        "| Kiến trúc | LR chọn | Success (tune) | Median epoch (tune) |",
        "|---|---|---|---|",
    ]
    for row in selection.itertuples():
        med = "—" if pd.isna(row.median_epochs) else f"{row.median_epochs:.0f}"
        lines.append(
            f"| {row.architecture} | {row.selected_lr:g} | "
            f"{row.success_rate:.0%} | {med} |"
        )
    lines += [
        "",
        "## Kết quả 5 seed",
        "",
        "| Kiến trúc | Success | Epoch mean ± std | Median | Iterations mean | "
        "Val RMSE | Test RMSE |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in summary.itertuples():
        epoch_text = (
            "—"
            if pd.isna(row.epochs_mean)
            else f"{row.epochs_mean:.0f} ± {row.epochs_std:.0f}"
        )
        med_text = "—" if pd.isna(row.epochs_median) else f"{row.epochs_median:.0f}"
        it_text = "—" if pd.isna(row.iterations_mean) else f"{row.iterations_mean:.0f}"
        lines.append(
            f"| {row.architecture} | {row.success_rate:.0%} | {epoch_text} | "
            f"{med_text} | {it_text} | {row.final_val_rmse_mean:.3e} | "
            f"{row.final_test_rmse_mean:.3e} |"
        )
    lines += [
        "",
        "> Bảng tự sinh. Phân tích định tính nằm trong `summary_report.md`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = PROJECT_ROOT / outdir
    figures_dir = outdir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = DataConfig(n_train=args.n_train)
    data = build_datasets(data_cfg)
    scaler = make_scaler(data_cfg)
    tensors = _tensors(data, scaler)

    print("=" * 78)
    print(
        f"TN1 phụ | target RMSE dev={args.target_rmse} | "
        f"stable={args.stable_epochs} epoch | max={args.max_epochs}"
    )
    print(f"LR grid: {args.lr_grid}")
    print(f"Tune seeds: {args.tune_seeds} | Final seeds: {args.final_seeds}")
    print(f"Kết quả: {outdir}")
    print("=" * 78)

    start = time.perf_counter()
    sweep_rows: list[dict] = []
    for hidden in ARCHITECTURES:
        label = arch_label(hidden)
        for lr in args.lr_grid:
            for seed in args.tune_seeds:
                row = train_to_target(
                    hidden,
                    lr,
                    seed,
                    tensors,
                    args.target_rmse,
                    args.stable_epochs,
                    args.max_epochs,
                    args.batch_size,
                    args.device,
                )
                sweep_rows.append(row)
                status = (
                    f"target tại epoch {row['epochs_to_target']}"
                    if row["reached"]
                    else "không đạt"
                )
                print(
                    f"[{label}] lr={lr:g} seed={seed} {status} "
                    f"val={row['final_val_rmse']:.3e} time={row['train_time_sec']:.1f}s"
                )

    sweep = pd.DataFrame(sweep_rows)
    selection = select_learning_rates(sweep)
    sweep.drop(columns=["history_val_rmse"]).to_csv(
        outdir / "lr_sweep.csv", index=False, encoding="utf-8"
    )
    selection.to_csv(outdir / "lr_selection.csv", index=False, encoding="utf-8")

    print("\n--- Learning rate được chọn ---")
    print(selection.to_string(index=False))

    final_rows: list[dict] = []
    chosen = {
        row.architecture: row.selected_lr for row in selection.itertuples()
    }
    arch_map = {arch_label(a): a for a in ARCHITECTURES}
    for label, lr in chosen.items():
        hidden = arch_map[label]
        for seed in args.final_seeds:
            row = train_to_target(
                hidden,
                lr,
                seed,
                tensors,
                args.target_rmse,
                args.stable_epochs,
                args.max_epochs,
                args.batch_size,
                args.device,
            )
            final_rows.append(row)
            status = (
                f"target tại epoch {row['epochs_to_target']}"
                if row["reached"]
                else "không đạt"
            )
            print(
                f"[FINAL {label}] lr={lr:g} seed={seed} {status} "
                f"val={row['final_val_rmse']:.3e} time={row['train_time_sec']:.1f}s"
            )

    final = pd.DataFrame(final_rows)
    summary = summarize_final(final, args.target_rmse)
    final.drop(columns=["history_val_rmse"]).to_csv(
        outdir / "convergence_per_seed.csv", index=False, encoding="utf-8"
    )
    summary.to_csv(
        outdir / "convergence_summary.csv", index=False, encoding="utf-8"
    )

    elapsed = time.perf_counter() - start
    manifest = {
        "experiment": "exp1_convergence_to_target",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": elapsed,
        "target_rmse": args.target_rmse,
        "stable_epochs": args.stable_epochs,
        "max_epochs": args.max_epochs,
        "lr_grid": args.lr_grid,
        "tune_seeds": args.tune_seeds,
        "final_seeds": args.final_seeds,
        "architectures": [arch_label(a) for a in ARCHITECTURES],
        "data_config": asdict(data_cfg),
        "batch_size": args.batch_size,
        "activation": "tanh",
        "weight_init": "xavier_uniform",
        "device": args.device,
        "n_runs": len(sweep) + len(final),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
        },
        "outputs": [
            "lr_sweep.csv",
            "lr_selection.csv",
            "convergence_per_seed.csv",
            "convergence_summary.csv",
            "summary_report.md",
            "figures/",
        ],
    }
    (outdir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.no_plots:
        plot_epochs(summary, figures_dir / "convergence_epochs.png")
        plot_curves(final, args.target_rmse, figures_dir / "convergence_curves.png")
        plot_lr_sweep(sweep, figures_dir / "lr_sweep.png")

    write_auto_summary(outdir / "summary_report_auto.md", selection, summary, manifest)

    print("\n--- Tổng hợp ---")
    print(
        summary[
            [
                "architecture",
                "selected_lr",
                "success_rate",
                "epochs_mean",
                "iterations_mean",
                "final_val_rmse_mean",
                "final_test_rmse_mean",
            ]
        ].to_string(index=False)
    )
    print(f"\nHoàn tất trong {elapsed:.1f}s")
    print(f"  {outdir / 'convergence_summary.csv'}")
    print(f"  {outdir / 'summary_report_auto.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
