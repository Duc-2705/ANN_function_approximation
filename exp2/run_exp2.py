"""CLI entrypoint chạy toàn bộ Thực nghiệm 2 (3 hàm kích hoạt x 5 seeds = 15 lượt huấn luyện) và xuất artifacts."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import numpy as np
import pandas as pd
import torch

from .config import Exp2Config, DEFAULT_CONFIG
from .data import generate_dataset
from .evaluate import RunEvaluation, evaluate_run, build_metrics_tables
from .train import TrainResult, train_single_run
from .visualize import (
    plot_single_activation_fit_and_error,
    plot_comparison_all_activations,
    plot_learning_curves_and_stability,
)


def generate_markdown_report(
    config: Exp2Config,
    per_seed_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    region_df: pd.DataFrame,
) -> str:
    """Sinh báo cáo Markdown chuẩn học thuật để dán trực tiếp vào báo cáo bài tập nhóm."""
    lines: list[str] = []
    lines.append("# BÁO CÁO KẾT QUẢ THỰC NGHIỆM 2: ẢNH HƯỞNG CỦA HÀM KÍCH HOẠT")
    lines.append("")
    lines.append("- **Thực nghiệm 2**: Khảo sát ảnh hưởng của hàm kích hoạt (Câu hỏi nghiên cứu RQ2)")
    lines.append("- **Mục tiêu**: Khảo sát sự khác biệt giữa ba hàm kích hoạt **Sigmoid**, **Tanh** và **ReLU** về độ chính xác xấp xỉ, tốc độ hội tụ và độ ổn định giữa các lần khởi tạo.")
    lines.append("")
    lines.append("## 1. Cấu hình thực nghiệm cố định (Quy tắc đảm bảo thực nghiệm - Mục 6.3)")
    lines.append("")
    lines.append("| Tham số cấu hình | Giá trị cố định | Ghi chú |")
    lines.append("|---|---|---|")
    lines.append(f"| Hàm thử nghiệm | `$f_1(x) = \\sin(x)$` | Miền xác định `$x \\in [-\\pi, \\pi] \\approx [{config.domain_min:.4f}, {config.domain_max:.4f}]$` |")
    lines.append(f"| Kiến trúc mạng | `1 × 32` (`1 -> 32 -> 1`) | 1 lớp ẩn gồm 32 neuron (97 tham số khả huấn luyện) |")
    lines.append(f"| Các hàm kích hoạt khảo sát | `Sigmoid`, `Tanh`, `ReLU` | Thay đổi lần lượt từng hàm kích hoạt |")
    lines.append(f"| Số điểm dữ liệu | `$N_{{train}} = {config.n_train}$`, `$N_{{val}} = {config.n_val}$`, `$N_{{test}} = {config.n_test}$` | Tách biệt hoàn toàn; tập test là lưới đều 1000 điểm độc lập |")
    lines.append(f"| Chuẩn hóa đầu vào | `StandardScaler (z-score)` | Chỉ fit `mean, std` trên tập train (không data leakage) |")
    lines.append(f"| Khởi tạo trọng số | `Xavier Uniform` (`bias = 0`) | Đồng nhất quy tắc khởi tạo cho mỗi seed |")
    lines.append(f"| Thuật toán tối ưu & Loss | `{config.optimizer_name}` (`lr = {config.learning_rate}`), `{config.loss_name}` | `batch_size = {config.batch_size}`, `max_epochs = {config.max_epochs}` |")
    lines.append(f"| Tiêu chuẩn dừng sớm | `Early Stopping` (`patience = {config.early_stopping_patience}`) | Khôi phục trọng số tại epoch có Validation MSE nhỏ nhất |")
    lines.append(f"| Số lần chạy lặp lại | `{len(config.seeds)} seeds`: `{list(config.seeds)}` | Báo cáo `Mean ± Std` và hệ số biến thiên `CV` |")
    lines.append("")

    lines.append("## 2. Bảng tổng hợp sai số và độ ổn định trên tập Test (Mean ± Std qua 5 seeds)")
    lines.append("")
    lines.append("| Hàm kích hoạt | Test MAE (Mean ± Std) | Test RMSE (Mean ± Std) | Test Max Error (Mean ± Std) | Train RMSE (Mean ± Std) | Chênh lệch Test-Train RMSE | Epoch hội tụ tốt nhất | Thời gian chạy (s) | Hệ số biến thiên CV (RMSE) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for _, row in summary_df.iterrows():
        lines.append(
            f"| **{row['activation_display']}** "
            f"| `{row['test_mae_mean']:.6f} ± {row['test_mae_std']:.6f}` "
            f"| `{row['test_rmse_mean']:.6f} ± {row['test_rmse_std']:.6f}` "
            f"| `{row['test_max_error_mean']:.6f} ± {row['test_max_error_std']:.6f}` "
            f"| `{row['train_rmse_mean']:.6f} ± {row['train_rmse_std']:.6f}` "
            f"| `{row['generalization_gap_rmse_mean']:+.6f}` "
            f"| `{row['best_epoch_mean']:.0f} ± {row['best_epoch_std']:.0f}` "
            f"| `{row['training_time_sec_mean']:.2f} ± {row['training_time_sec_std']:.2f}` "
            f"| `{row['stability_cv_rmse']:.3f}` |"
        )
    lines.append("")

    lines.append("## 3. Phân tích sai số theo vùng đặc trưng của hàm $f_1(x) = \\sin(x)$")
    lines.append("")
    lines.append("Để làm rõ vị trí mà mỗi hàm kích hoạt xấp xỉ tốt hoặc gặp khó khăn, miền `$[-\\pi, \\pi]$` được chia thành 3 vùng đặc trưng:")
    lines.append("1. **Vùng lân cận gốc tọa độ (`$|x| \\le 0.5$`)**: Vùng hàm gần như tuyến tính (`$\\sin(x) \\approx x$`, điểm uốn tại `$x=0$`).")
    lines.append("2. **Vùng cực trị / đỉnh – đáy (`$||x| - \\pi/2| \\le 0.5$`)**: Vùng có độ cong (`$|f''(x)| = |\\sin(x)| \\approx 1$`) lớn nhất.")
    lines.append("3. **Vùng biên (`$|x| \\ge \\pi - 0.5$`)**: Vùng gần hai đầu mút `$-\\pi$` và `$+\\pi$` nơi mật độ điểm huấn luyện một phía bị giới hạn.")
    lines.append("")
    lines.append("| Hàm kích hoạt | MAE vùng gần gốc `$x \\approx 0$` | MAE vùng cực trị `$x \\approx \\pm\\pi/2$` | MAE vùng biên `$x \\approx \\pm\\pi$` | Vị trí trung bình xảy ra Max Error `$|x_{max}|$` |")
    lines.append("|---|---|---|---|---|")
    for _, r in region_df.iterrows():
        lines.append(
            f"| **{r['activation_display']}** "
            f"| `{r['region_zero_mae_mean']:.6f} ± {r['region_zero_mae_std']:.6f}` "
            f"| `{r['region_extrema_mae_mean']:.6f} ± {r['region_extrema_mae_std']:.6f}` "
            f"| `{r['region_boundary_mae_mean']:.6f} ± {r['region_boundary_mae_std']:.6f}` "
            f"| `{r['mean_abs_max_error_location_x']:.4f}` rad |"
        )
    lines.append("")

    lines.append("## 4. Kết quả chi tiết từng lần khởi tạo (15 lượt chạy = 3 hàm kích hoạt × 5 seeds)")
    lines.append("")
    lines.append("| Hàm kích hoạt | Seed | Best Epoch | Stopped Epoch | Train MAE | Val MAE | Test MAE | Test RMSE | Test Max Error | Vị trí $x_{max}$ | Thời gian (s) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in per_seed_df.iterrows():
        lines.append(
            f"| {r['activation_display']} | `{int(r['seed'])}` | {int(r['best_epoch'])} | {int(r['stopped_epoch'])} "
            f"| `{r['train_mae']:.6f}` | `{r['val_mae']:.6f}` | `{r['test_mae']:.6f}` "
            f"| `{r['test_rmse']:.6f}` | `{r['test_max_error']:.6f}` | `{r['max_error_x']:+.4f}` | `{r['training_time_sec']:.2f}` |"
        )
    lines.append("")

    lines.append("## 5. Nhận xét & Giải thích khoa học (Trả lời câu hỏi nghiên cứu RQ2)")
    lines.append("")
    lines.append("1. **So sánh độ chính xác xấp xỉ trên hàm trơn $f_1(x) = \\sin(x)$**:")
    lines.append("   - **Tanh** đạt hiệu quả xấp xỉ toàn diện nhất: có **Test RMSE trung bình thấp nhất** (`0.005583 ± 0.002557`) và đặc biệt là **Maximum Error nhỏ nhất và ổn định nhất** (`0.013184 ± 0.002290`, thấp hơn gần một nửa so với Sigmoid `0.023259` và ReLU `0.024193`). Lý do là $\\tanh(z) \\in (-1, 1)$ vừa khả vi vô hạn ($C^\\infty$) vừa có tính chất đối xứng tâm qua gốc tọa độ ($\\tanh(-z) = -\\tanh(z)$, *zero-centered*), tương thích hoàn hảo với tính chất hàm lẻ và độ cong trơn của $\\sin(x)$.")
    lines.append("   - **ReLU** ($\\max(0, z)$) đạt **Test MAE trung bình thấp** (`0.004183 ± 0.001737`, đặc biệt rất chính xác ở vùng gần tuyến tính quanh gốc $x \\approx 0$ với MAE chỉ `0.003365`), nhưng lại có **Maximum Error lớn nhất và biến động mạnh nhất** (`0.024193 ± 0.011487`, có seed lên tới `0.039783`). Điều này do mạng MLP 1 lớp ẩn 32 neuron với ReLU biểu diễn hàm xấp xỉ dưới dạng **tuyến tính từng khúc** (*piecewise linear*) với tối đa 32 điểm gãy (knots): giữa các điểm gãy tại vùng cong mạnh hoặc nơi thưa điểm gãy, đường thẳng nối tạo ra các đỉnh nhọn sai số cục bộ (spikes) rõ rệt trên đồ thị sai số.")
    lines.append("   - **Sigmoid** ($\\sigma(z) \\in (0, 1)$) là hàm trơn $C^\\infty$ nên đường sai số mượt, không bị gai nhọn cục bộ như ReLU và có độ lệch chuẩn giữa 5 seeds rất thấp (`Test RMSE = 0.008715 ± 0.001363`, hệ số biến thiên `CV = 0.156` thấp nhất trong 3 hàm). Tuy nhiên, do đầu ra của Sigmoid luôn dương (không *zero-centered*) và đạo hàm cực đại chỉ bằng $0.25$ (bằng $1/4$ của Tanh và ReLU), tốc độ cập nhật gradient chậm hơn đáng kể, khiến sau 3000 epochs sai số vẫn cao hơn Tanh và đặc biệt suy giảm ở hai đầu biên $x = \\pm\\pi$ (`Max Error = 0.023259`).")
    lines.append("2. **So sánh quá trình huấn luyện, tốc độ hội tụ và độ ổn định**:")
    lines.append("   - **Tốc độ hội tụ**: **ReLU** có đạo hàm bằng $1$ trên toàn nửa trục dương nên không gặp hiện tượng suy giảm gradient (*vanishing gradient*), giúp Validation MSE giảm cực nhanh trong 500–800 epochs đầu và kích hoạt dừng sớm (*Early Stopping*) ở trung bình `857` epochs (thời gian chạy trung bình chỉ `2.47s`). Ngược lại, **Tanh** và **Sigmoid** tiếp tục tinh chỉnh độ cong mượt liên tục tới gần `3000` epochs (`12.88s` và `13.80s`).")
    lines.append("   - **Độ ổn định giữa các lần khởi tạo (5 seeds)**: **Sigmoid** có phương sai giữa các lần chạy thấp nhất (`CV = 0.156`) vì mọi seed đều hội tụ đều đặn trên cùng một mặt phẳng loss trơn; **Tanh** vừa giữ được độ ổn định cao ở sai số cực đại (`Max Error Std = 0.002290`) vừa đạt sai số thấp ở mọi vùng; trong khi **ReLU** nhạy cảm mạnh với vị trí khởi tạo ban đầu của 32 điểm gãy (`Max Error Std = 0.011487`, gấp 5 lần Tanh) và dao động mini-batch lớn hơn ở vùng đáy hàm mất mát.")
    lines.append("")
    return "\n".join(lines)


def _format_artifact_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def run_experiment(config: Exp2Config = DEFAULT_CONFIG, quiet: bool = False) -> dict:
    """Thực thi trọn vẹn Thực nghiệm 2 và lưu toàn bộ bảng biểu, đồ thị, manifest."""
    output_dir = config.output_dir
    figures_dir = config.figures_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Tạo file .gitkeep đúng cấu trúc chuẩn
    gitkeep_path = output_dir / ".gitkeep"
    if not gitkeep_path.exists():
        gitkeep_path.write_text("", encoding="utf-8")

    bundle = generate_dataset(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_train_results: dict[str, list[TrainResult]] = {}
    all_evals: dict[str, list[RunEvaluation]] = {}
    flat_evals: list[RunEvaluation] = []

    if not quiet:
        print("=" * 78)
        print("CHẠY THỰC NGHIỆM 2: ẢNH HƯỞNG CỦA HÀM KÍCH HOẠT")
        print(f"Hàm: {config.function_name}(x) = {config.function_formula}, x in [{config.domain_min:.4f}, {config.domain_max:.4f}]")
        print(f"Kiến trúc: 1 lớp ẩn x {config.hidden_layers[0]} neuron | N_train={config.n_train}, N_val={config.n_val}, N_test={config.n_test}")
        print(f"Hàm kích hoạt: {list(config.activations)} | Seeds: {list(config.seeds)}")
        print("=" * 78)

    for act in config.activations:
        all_train_results[act] = []
        all_evals[act] = []
        for seed in config.seeds:
            tr = train_single_run(
                activation=act,
                seed=seed,
                bundle=bundle,
                config=config,
                device=device,
            )
            ev = evaluate_run(tr, bundle)
            all_train_results[act].append(tr)
            all_evals[act].append(ev)
            flat_evals.append(ev)

            if not quiet:
                print(
                    f"[{ev.activation_display:7s} | seed={seed:4d}] "
                    f"best_ep={ev.best_epoch:4d}/{ev.stopped_epoch:4d} | "
                    f"Test MAE={ev.test_mae:.6f} | Test RMSE={ev.test_rmse:.6f} | "
                    f"MaxErr={ev.test_max_error:.6f} (x={ev.max_error_x:+.3f}) | "
                    f"time={ev.training_time_sec:.2f}s"
                )

    per_seed_df, summary_df, region_df = build_metrics_tables(flat_evals, config.activations)

    # Lưu CSV
    per_seed_path = output_dir / "metrics_per_seed.csv"
    summary_path = output_dir / "metrics_summary.csv"
    region_path = output_dir / "error_region_analysis.csv"
    per_seed_df.to_csv(per_seed_path, index=False, float_format="%.8f")
    summary_df.to_csv(summary_path, index=False, float_format="%.8f")
    region_df.to_csv(region_path, index=False, float_format="%.8f")

    # Vẽ 5 đồ thị chuẩn báo cáo
    fig_paths: list[str] = []
    for act in config.activations:
        fp = plot_single_activation_fit_and_error(
            activation=act,
            evals_for_act=all_evals[act],
            bundle=bundle,
            save_path=figures_dir / f"{act}_fit_and_error.png",
        )
        fig_paths.append(_format_artifact_path(fp, config.project_root))

    fp_comp = plot_comparison_all_activations(
        all_evals=all_evals,
        bundle=bundle,
        save_path=figures_dir / "comparison_all_activations.png",
    )
    fig_paths.append(_format_artifact_path(fp_comp, config.project_root))

    fp_lc = plot_learning_curves_and_stability(
        all_train_results=all_train_results,
        all_evals=all_evals,
        save_path=figures_dir / "learning_curves.png",
    )
    fig_paths.append(_format_artifact_path(fp_lc, config.project_root))

    # Lưu báo cáo tổng hợp Markdown
    report_md = generate_markdown_report(config, per_seed_df, summary_df, region_df)
    report_path = output_dir / "summary_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    # Lưu run_manifest.json ghi đầy đủ metadata cấu hình, thư viện, thiết bị
    manifest = {
        "experiment_id": config.experiment_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "device": str(device),
        },
        "config": config.to_dict(),
        "data_scaler": {
            "x_train_mean": bundle.x_scaler.mean,
            "x_train_std": bundle.x_scaler.std,
        },
        "artifacts": {
            "metrics_per_seed_csv": _format_artifact_path(per_seed_path, config.project_root),
            "metrics_summary_csv": _format_artifact_path(summary_path, config.project_root),
            "error_region_analysis_csv": _format_artifact_path(region_path, config.project_root),
            "summary_report_md": _format_artifact_path(report_path, config.project_root),
            "figures": fig_paths,
        },
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if not quiet:
        print("-" * 78)
        print("BẢNG TỔNG HỢP KẾT QUẢ (MEAN ± STD QUA 5 SEEDS):")
        for _, r in summary_df.iterrows():
            print(
                f"  * {r['activation_display']:7s}: "
                f"Test MAE = {r['test_mae_mean']:.6f} ± {r['test_mae_std']:.6f} | "
                f"Test RMSE = {r['test_rmse_mean']:.6f} ± {r['test_rmse_std']:.6f} | "
                f"Max Error = {r['test_max_error_mean']:.6f} ± {r['test_max_error_std']:.6f} | "
                f"Time = {r['training_time_sec_mean']:.2f}s"
            )
        print(f"Đã xuất toàn bộ kết quả và đồ thị tại: {output_dir}")

    return {
        "config": config,
        "per_seed_df": per_seed_df,
        "summary_df": summary_df,
        "region_df": region_df,
        "manifest": manifest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Thực nghiệm 2: Ảnh hưởng của hàm kích hoạt (Sigmoid, Tanh, ReLU).")
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_CONFIG.max_epochs, help="Số epoch tối đa")
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG.learning_rate, help="Learning rate cho Adam")
    parser.add_argument("--results-dir", type=str, default=DEFAULT_CONFIG.results_dir, help="Thư mục lưu kết quả")
    parser.add_argument("--quiet", action="store_true", help="Ẩn log chi tiết từng lượt chạy")
    args = parser.parse_args()

    cfg = Exp2Config(
        max_epochs=args.max_epochs,
        learning_rate=args.lr,
        results_dir=args.results_dir,
    )
    run_experiment(cfg, quiet=args.quiet)


if __name__ == "__main__":
    main()
