"""Unit and smoke tests for Experiment 4."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from exp4.config import Exp4Config
from exp4.data import generate_dataset
from exp4.functions import get_target_functions
from exp4.model import MLPApproximator
from exp4.run_exp4 import run_experiment
from exp4.train import train_single_run


def test_functions() -> None:
    funcs = get_target_functions()
    f1 = funcs["f1_sin"].fn
    f2 = funcs["f2_sinc"].fn
    f3 = funcs["f3_abs"].fn

    assert np.isclose(f2(0.0), 5.0)
    assert np.isclose(f2(1e-15), 5.0)

    grid = np.linspace(-2.0 * np.pi, 2.0 * np.pi, 2001)
    f2_vals = f2(grid)
    assert np.all(np.isfinite(f2_vals))

    assert np.isclose(f1(0.0), 0.0)
    assert np.isclose(f3(-1.5), 1.5)
    assert np.isclose(f3(0.0), 0.0)


def test_data_no_leakage() -> None:
    cfg = Exp4Config()
    funcs = get_target_functions()
    bundle = generate_dataset(funcs["f1_sin"], cfg)

    assert bundle.x_train_raw.shape == (200, 1)
    assert bundle.x_val_raw.shape == (50, 1)
    assert bundle.x_test_raw.shape == (1000, 1)

    assert bundle.x_train_scaled.min() >= -1.0 - 1e-6
    assert bundle.x_train_scaled.max() <= 1.0 + 1e-6

    assert np.isclose(bundle.scaler.data_min_[0], bundle.x_train_raw.min(), atol=1e-6)
    assert np.isclose(bundle.scaler.data_max_[0], bundle.x_train_raw.max(), atol=1e-6)


def test_model_architecture() -> None:
    model = MLPApproximator(hidden_dims=(32, 32), activation="tanh")
    assert model.count_parameters() == 1153

    x = torch.randn(16, 1)
    out = model(x)
    assert out.shape == (16, 1)


def test_reproducibility() -> None:
    cfg = Exp4Config(max_epochs=10)
    funcs = get_target_functions()
    bundle = generate_dataset(funcs["f3_abs"], cfg)
    device = torch.device("cpu")

    res1 = train_single_run(bundle, cfg, seed=42, device=device)
    res2 = train_single_run(bundle, cfg, seed=42, device=device)

    assert np.allclose(res1.val_losses, res2.val_losses, atol=1e-6)


def test_pipeline_smoke(tmp_path: Path) -> None:
    cfg = Exp4Config(
        max_epochs=10,
        model_seeds=(42, 43),
        output_dir=str(tmp_path),
    )
    run_experiment(cfg, device=torch.device("cpu"))

    expected_files = [
        tmp_path / "run_manifest.json",
        tmp_path / "metrics_per_seed.csv",
        tmp_path / "metrics_summary.csv",
        tmp_path / "error_region_analysis.csv",
        tmp_path / "summary_report.md",
        tmp_path / "figures" / "f1_sin_fit_and_error.png",
        tmp_path / "figures" / "f2_sinc_fit_and_error.png",
        tmp_path / "figures" / "f3_abs_fit_and_error.png",
        tmp_path / "figures" / "comparison_all_functions.png",
        tmp_path / "figures" / "learning_curves.png",
    ]
    for path in expected_files:
        assert path.exists(), f"Missing artifact: {path}"
        assert path.stat().st_size > 0, f"Empty artifact: {path}"
