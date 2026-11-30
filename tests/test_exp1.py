"""Kiểm thử cho thực nghiệm 1."""

from __future__ import annotations

import numpy as np
import pandas as pd

from exp1.config import DataConfig, ModelConfig, TrainConfig, arch_label
from exp1.data import InputScaler, build_datasets, make_scaler
from exp1.evaluate import regression_metrics, summarize_runs
from exp1.functions import FUNCTION, dense_grid
from exp1.model import build_model, count_parameters
from exp1.run_exp1 import run_single


def test_function_sin() -> None:
    x = np.array([-1.0, 0.0, 1.0])
    assert np.allclose(FUNCTION.func(x), np.sin(x))
    assert np.isclose(FUNCTION.a, -np.pi)
    assert np.isclose(FUNCTION.b, np.pi)


def test_datasets_fixed_and_shapes() -> None:
    cfg = DataConfig(n_train=20, n_val=50, n_test=100)
    data = build_datasets(cfg)
    assert data["x_train"].shape == (20,)
    assert data["x_val"].shape == (50,)
    assert data["x_test"].shape == (100,)
    assert np.all((data["x_train"] >= FUNCTION.a) & (data["x_train"] <= FUNCTION.b))

    again = build_datasets(cfg)
    assert np.array_equal(data["x_train"], again["x_train"])
    assert np.array_equal(data["y_test"], FUNCTION.func(data["x_test"]))
    assert np.array_equal(dense_grid(100)[0], np.linspace(FUNCTION.a, FUNCTION.b, 100))


def test_input_scaler() -> None:
    scaler = InputScaler(-np.pi, np.pi)
    assert np.isclose(scaler.transform(np.array([-np.pi]))[0], -1.0)
    assert np.isclose(scaler.transform(np.array([np.pi]))[0], 1.0)
    assert np.isclose(scaler.transform(np.array([0.0]))[0], 0.0)
    assert make_scaler(DataConfig(normalize_input=False)) is None


def test_arch_labels_and_parameter_counts() -> None:
    assert arch_label((8,)) == "1x8"
    assert arch_label((32, 32)) == "2x32"
    assert arch_label((32, 32, 32)) == "3x32"

    expected = {
        (8,): 25,
        (32,): 97,
        (64,): 193,
        (32, 32): 1153,
        (32, 32, 32): 2209,
    }
    for hidden, n_params in expected.items():
        model = build_model(ModelConfig(hidden_sizes=hidden))
        assert count_parameters(model) == n_params


def test_xavier_bias_zero_and_forward_shape() -> None:
    import torch

    model = build_model(ModelConfig(hidden_sizes=(32, 32)))
    for module in model.net:
        if hasattr(module, "bias") and module.bias is not None:
            assert np.allclose(module.bias.detach().numpy(), 0.0)
    with torch.no_grad():
        assert model(torch.zeros(7, 1)).shape == (7, 1)


def test_metrics_known_values() -> None:
    m = regression_metrics(np.array([0.0, 0.0]), np.array([3.0, -4.0]))
    assert np.isclose(m["mae"], 3.5)
    assert np.isclose(m["rmse"], np.sqrt(12.5))
    assert np.isclose(m["max_error"], 4.0)


def test_summarize_runs_by_architecture() -> None:
    base = {
        "train_mae": 0.4, "train_rmse": 0.8, "test_mae": 0.5,
        "test_max_error": 2.0, "gap_rmse": 0.2, "train_time_sec": 1.0,
        "best_epoch": 10, "epochs_run": 12, "n_params": 25,
    }
    df = pd.DataFrame(
        [
            {"architecture": "1x8", "test_rmse": 1.0, **base},
            {"architecture": "1x8", "test_rmse": 3.0, **base},
        ]
    )
    summary = summarize_runs(df)
    assert summary.loc[0, "architecture"] == "1x8"
    assert np.isclose(summary.loc[0, "test_rmse_mean"], 2.0)
    assert np.isclose(summary.loc[0, "test_rmse_std"], np.std([1.0, 3.0], ddof=1))
    assert summary.loc[0, "n_runs"] == 2


def test_run_single_smoke() -> None:
    row, artifacts = run_single(
        label="1x8",
        hidden_sizes=(8,),
        seed=0,
        base_model_cfg=ModelConfig(),
        train_cfg=TrainConfig(max_epochs=30, patience=10, batch_size=16),
        data_cfg=DataConfig(n_train=20, n_val=50, n_test=100),
        device="cpu",
    )
    assert np.isfinite(row["test_rmse"])
    assert row["test_mae"] <= row["test_rmse"] + 1e-12
    assert row["best_epoch"] <= row["epochs_run"]
    assert row["n_params"] == 25
    assert len(artifacts["history"]) == row["epochs_run"]
    assert artifacts["y_dense_pred"].shape == (1000,)
