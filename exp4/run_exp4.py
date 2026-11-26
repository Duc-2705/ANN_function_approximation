"""CLI entrypoint for running Experiment 4 end-to-end."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

from exp4.config import Exp4Config
from exp4.data import generate_dataset
from exp4.evaluate import aggregate_results, evaluate_run
from exp4.functions import get_target_functions
from exp4.train import TrainResult, train_single_run
from exp4.visualize import (
    plot_comparison_all_functions,
    plot_function_fit_and_error,
    plot_learning_curves,
)


def resolve_device(device_arg: str) -> torch.device:
    """Resolve CLI device specification into a torch.device."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested via --device cuda, but no GPU is available.")
    return torch.device(device_arg)


def _get_git_commit_hash() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return None


def _build_summary_markdown(
    summary_df: pd.DataFrame,
    region_df: pd.DataFrame,
) -> str:
    lines = [
        "# Experiment 4: Effect of Target Function Characteristics",
        "",
        "## Test Metrics Summary (Mean ± Std across seeds)",
        "",
        "| Function | Test MAE | Test RMSE | Test Max Error | Gen. Gap (RMSE) | Focus Region MAE | Outside Focus MAE | Focus/Outside Ratio | Best Epoch | Train Time (s) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            "| {fn} | {mae:.6f} ± {mae_s:.6f} | {rmse:.6f} ± {rmse_s:.6f} | "
            "{merr:.6f} ± {merr_s:.6f} | {gap:.6f} ± {gap_s:.6f} | "
            "{fmae:.6f} ± {fmae_s:.6f} | {omae:.6f} ± {omae_s:.6f} | "
            "{ratio:.2f} ± {ratio_s:.2f} | {ep:.1f} ± {ep_s:.1f} | {tm:.2f} ± {tm_s:.2f} |".format(
                fn=row["function_key"],
                mae=row["test_mae_mean"],
                mae_s=row["test_mae_std"],
                rmse=row["test_rmse_mean"],
                rmse_s=row["test_rmse_std"],
                merr=row["test_max_error_mean"],
                merr_s=row["test_max_error_std"],
                gap=row["generalization_gap_rmse_mean"],
                gap_s=row["generalization_gap_rmse_std"],
                fmae=row["focus_region_mae_mean"],
                fmae_s=row["focus_region_mae_std"],
                omae=row["outside_focus_mae_mean"],
                omae_s=row["outside_focus_mae_std"],
                ratio=row["focus_to_outside_ratio_mean"],
                ratio_s=row["focus_to_outside_ratio_std"],
                ep=row["best_epoch_mean"],
                ep_s=row["best_epoch_std"],
                tm=row["train_time_sec_mean"],
                tm_s=row["train_time_sec_std"],
            )
        )

    lines.extend(["", "## Error Region Highlights", ""])
    for fn_key, grp in region_df.groupby("function_key", sort=False):
        mean_x_max = float(grp["x_at_max_error"].mean())
        mean_ratio = float(grp["focus_to_outside_ratio"].mean())
        mean_boundary = float(grp["boundary_region_mae"].mean())
        lines.append(
            f"- **{fn_key}**: mean `x_at_max_error` = `{mean_x_max:.4f}`, "
            f"mean `focus_to_outside_ratio` = `{mean_ratio:.2f}`, "
            f"mean `boundary_region_mae` = `{mean_boundary:.6f}`."
        )
    lines.append("")
    return "\n".join(lines)


def run_experiment(cfg: Exp4Config, device: torch.device) -> dict[str, Path]:
    """Execute Experiment 4 across all target functions and model seeds."""
    output_dir = Path(cfg.output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    target_functions = get_target_functions()
    per_seed_rows: list[dict[str, float | str | int]] = []
    region_rows: list[dict[str, float | str | int]] = []
    histories_by_fn: dict[str, list[TrainResult]] = {}

    figure_filenames = {
        "f1_sin": "f1_sin_fit_and_error.png",
        "f2_sinc": "f2_sinc_fit_and_error.png",
        "f3_abs": "f3_abs_fit_and_error.png",
    }
    artifacts: dict[str, Path] = {}

    for fn_key, target_fn in target_functions.items():
        dataset = generate_dataset(target_fn, cfg)
        preds_by_seed: list[np.ndarray] = []
        fn_histories: list[TrainResult] = []

        for seed in cfg.model_seeds:
            train_res = train_single_run(dataset, cfg, seed=seed, device=device)
            per_seed_row, region_row, y_pred_test = evaluate_run(
                train_res, dataset, target_fn, seed=seed, device=device
            )
            per_seed_rows.append(per_seed_row)
            region_rows.append(region_row)
            preds_by_seed.append(y_pred_test)
            fn_histories.append(train_res)

        histories_by_fn[fn_key] = fn_histories
        fig_path = figures_dir / figure_filenames[fn_key]
        plot_function_fit_and_error(target_fn, dataset, preds_by_seed, fig_path)
        artifacts[f"fig_{fn_key}"] = fig_path

    per_seed_df = pd.DataFrame(per_seed_rows)
    region_df = pd.DataFrame(region_rows)
    summary_df = aggregate_results(per_seed_df)

    comp_path = figures_dir / "comparison_all_functions.png"
    plot_comparison_all_functions(summary_df, comp_path)
    artifacts["fig_comparison"] = comp_path

    lc_path = figures_dir / "learning_curves.png"
    plot_learning_curves(histories_by_fn, target_functions, lc_path)
    artifacts["fig_learning_curves"] = lc_path

    per_seed_path = output_dir / "metrics_per_seed.csv"
    summary_path = output_dir / "metrics_summary.csv"
    region_path = output_dir / "error_region_analysis.csv"
    report_path = output_dir / "summary_report.md"
    manifest_path = output_dir / "run_manifest.json"

    per_seed_df.to_csv(per_seed_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    region_df.to_csv(region_path, index=False)
    report_path.write_text(_build_summary_markdown(summary_df, region_df), encoding="utf-8")

    device_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    )
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit_hash(),
        "device": str(device),
        "device_name": device_name,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
        "config": asdict(cfg),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    artifacts.update(
        {
            "metrics_per_seed": per_seed_path,
            "metrics_summary": summary_path,
            "error_region_analysis": region_path,
            "summary_report": report_path,
            "run_manifest": manifest_path,
        }
    )
    return artifacts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Experiment 4: Effect of target function characteristics."
    )
    parser.add_argument("--output-dir", type=str, default="results/exp4")
    parser.add_argument("--device", type=str, choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    cfg = Exp4Config(
        output_dir=args.output_dir,
        max_epochs=args.max_epochs,
        model_seeds=tuple(args.seeds),
    )
    artifacts = run_experiment(cfg, device)
    print(f"Experiment 4 completed on device={device}. Generated {len(artifacts)} artifacts in {cfg.output_dir}.")


if __name__ == "__main__":
    main()
