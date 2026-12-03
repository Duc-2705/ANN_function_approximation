"""Unit tests & smoke test xác minh Thực nghiệm 2 (Ảnh hưởng của hàm kích hoạt)."""

import math
from pathlib import Path
import numpy as np
import pytest
import torch

from exp2.config import Exp2Config, DEFAULT_CONFIG
from exp2.functions import f1_sin, f2_sinc5, f3_abs, get_function_spec
from exp2.data import generate_dataset
from exp2.model import MLPRegressor, get_activation_layer
from exp2.train import train_single_run
from exp2.evaluate import evaluate_run, build_metrics_tables
from exp2.run_exp2 import run_experiment


def test_functions_definitions() -> None:
    """Kiểm tra các hàm thử nghiệm f1, f2 (kể cả điểm kỳ dị x=0), f3."""
    x = np.array([-math.pi, 0.0, math.pi / 2, math.pi])
    y1 = f1_sin(x)
    assert np.allclose(y1, [0.0, 0.0, 1.0, 0.0], atol=1e-12)

    # Điểm kỳ dị x = 0 của f2(x) = sin(5x)/x phải trả về đúng quy ước f2(0) = 5
    y2 = f2_sinc5(np.array([0.0, 1e-15, -1e-15]))
    assert np.allclose(y2, [5.0, 5.0, 5.0], atol=1e-9)

    y3 = f3_abs(np.array([-2.0, 0.0, 2.0]))
    assert np.allclose(y3, [2.0, 0.0, 2.0], atol=1e-12)
    assert get_function_spec("f1").domain == (-math.pi, math.pi)


def test_data_generation_and_no_leakage() -> None:
    """Kiểm tra kích thước tập train/val/test và bộ chuẩn hóa chỉ khớp trên tập train."""
    cfg = DEFAULT_CONFIG
    bundle = generate_dataset(cfg)
    assert len(bundle.x_train) == 100
    assert len(bundle.x_val) == 50
    assert len(bundle.x_test) == 1000

    # Chuẩn hóa z-score chỉ fit trên x_train nên x_train_norm có mean ~ 0, std ~ 1
    assert abs(float(np.mean(bundle.x_train_norm))) < 1e-12
    assert abs(float(np.std(bundle.x_train_norm)) - 1.0) < 1e-12


@pytest.mark.parametrize("act", ["sigmoid", "tanh", "relu"])
def test_mlp_architecture_and_activations(act: str) -> None:
    """Kiểm tra kiến trúc cố định 1 lớp ẩn x 32 neuron (tổng 97 tham số) cho cả 3 hàm kích hoạt."""
    layer = get_activation_layer(act)
    assert layer is not None

    model = MLPRegressor(input_dim=1, hidden_layers=(32,), output_dim=1, activation=act)
    # 1*32 (weights lớp ẩn) + 32 (bias lớp ẩn) + 32*1 (weights đầu ra) + 1 (bias đầu ra) = 97 tham số
    assert model.count_parameters() == 97

    x_dummy = torch.linspace(-1.5, 1.5, 10).unsqueeze(1)
    y_out = model(x_dummy)
    assert y_out.shape == (10, 1)


def test_smoke_run_exp2_pipeline(tmp_path: Path) -> None:
    """Smoke test chạy nhanh pipeline 3 hàm kích hoạt x 2 seeds để kiểm tra xuất đủ artifacts."""
    smoke_cfg = Exp2Config(
        max_epochs=25,
        early_stopping_patience=15,
        seeds=(42, 100),
        results_dir=str(tmp_path / "exp2_smoke"),
    )
    bundle = generate_dataset(smoke_cfg)
    tr = train_single_run("tanh", 42, bundle, smoke_cfg)
    ev = evaluate_run(tr, bundle)
    assert ev.test_mae >= 0.0
    assert ev.test_rmse >= ev.test_mae

    out = run_experiment(smoke_cfg, quiet=True)
    per_seed_df = out["per_seed_df"]
    summary_df = out["summary_df"]
    assert len(per_seed_df) == 6  # 3 activations x 2 seeds
    assert len(summary_df) == 3

    out_dir = Path(smoke_cfg.results_dir)
    assert (out_dir / "run_manifest.json").exists()
    assert (out_dir / "metrics_per_seed.csv").exists()
    assert (out_dir / "metrics_summary.csv").exists()
    assert (out_dir / "error_region_analysis.csv").exists()
    assert (out_dir / "summary_report.md").exists()
    assert (out_dir / "figures" / "sigmoid_fit_and_error.png").exists()
    assert (out_dir / "figures" / "tanh_fit_and_error.png").exists()
    assert (out_dir / "figures" / "relu_fit_and_error.png").exists()
    assert (out_dir / "figures" / "comparison_all_activations.png").exists()
    assert (out_dir / "figures" / "learning_curves.png").exists()
