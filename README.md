# ANN Function Approximation

Nghiên cứu khả năng xấp xỉ hàm số bằng mạng neuron nhân tạo (Artificial Neural
Network -- ANN), bài tập nhóm học phần **Phương pháp tính**.

Dự án xây dựng mạng MLP cho bài toán xấp xỉ hàm một biến từ dữ liệu rời rạc và khảo
sát bốn yếu tố ảnh hưởng đến sai số: kiến trúc mạng, hàm kích hoạt, số điểm huấn luyện
và đặc điểm của hàm mục tiêu. Tổng cộng **75 lượt huấn luyện** (5 seed cho mỗi cấu
hình) trên ba hàm `sin(x)`, `sin(5x)/x` và `|x|`, tất cả chạy trên CPU với mạng quy mô
nhỏ.

## Mục lục

- [Tổng quan](#tổng-quan)
- [Bốn thực nghiệm](#bốn-thực-nghiệm)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Cài đặt](#cài-đặt)
- [Chạy thực nghiệm](#chạy-thực-nghiệm)
- [Kết quả](#kết-quả)
- [Notebook Colab](#notebook-colab)
- [Kiểm thử](#kiểm-thử)
- [Báo cáo](#báo-cáo)
- [Khả năng tái lập](#khả-năng-tái-lập)
- [Nhóm thực hiện](#nhóm-thực-hiện)

## Tổng quan

Cho tập dữ liệu hữu hạn `D = {(xᵢ, yᵢ)}` với `yᵢ = f(xᵢ)`, mục tiêu là xây dựng hàm
xấp xỉ `f̂(x)` sao cho `f̂(x) ≈ f(x)` trên toàn miền xác định, kể cả tại các điểm không
có trong dữ liệu. Mô hình là MLP một đầu vào -- một hoặc nhiều lớp ẩn -- một đầu ra,
huấn luyện bằng MSE, lan truyền ngược, Adam và early stopping theo validation loss.

Dữ liệu được sinh trực tiếp từ các hàm đã biết (không dùng bộ dữ liệu ngoài). Mỗi cấu
hình chạy với 5 seed; tập test là lưới đều độc lập và không được dùng để chọn mô hình.
Kết quả từng lượt chạy, cấu hình, seed và phiên bản thư viện đều được lưu lại.

## Bốn thực nghiệm

| TN | Nội dung | Yếu tố thay đổi | Số lượt |
|---|---|---|---|
| 1 | Ảnh hưởng của kiến trúc | `1x8`, `1x32`, `1x64`, `2x32`, `3x32` | 25 |
| 2 | Ảnh hưởng của hàm kích hoạt | Sigmoid, Tanh, ReLU | 15 |
| 3 | Ảnh hưởng của số điểm huấn luyện | 20, 50, 100, 500 | 20 |
| 4 | Ảnh hưởng của đặc điểm hàm | `sin(x)`, `sin(5x)/x`, `|x|` | 15 |

Trong mỗi thực nghiệm, chỉ một yếu tố thay đổi; các yếu tố còn lại được giữ cố định
theo cấu hình riêng của thực nghiệm đó. Bốn thực nghiệm được triển khai độc lập nên
seed, cách chia dữ liệu, chuẩn hóa, learning rate và số epoch có khác nhau; vì vậy chỉ
nên so sánh các cấu hình **trong cùng một thực nghiệm**. Chi tiết được ghi trong
`run_manifest.json` (hoặc `config_used.json` với TN3) của từng thư mục kết quả.

## Cấu trúc dự án

```
ANN_function_approximation/
├── exp1/                    # Thực nghiệm 1: kiến trúc mạng
│   ├── __init__.py
│   ├── config.py            # Cấu hình dữ liệu, mô hình, huấn luyện
│   ├── data.py              # Sinh train/val/test, chuẩn hóa [-1, 1]
│   ├── model.py             # MLP, Xavier uniform
│   ├── train.py             # Adam, MSE, early stopping
│   ├── evaluate.py          # MAE, RMSE, Maximum Error, gap
│   ├── visualize.py         # Đồ thị hàm gốc, sai số, learning curve
│   └── run_exp1.py          # CLI chạy 5 kiến trúc × 5 seed
├── exp2/                    # Thực nghiệm 2: hàm kích hoạt
├── exp3/                    # Thực nghiệm 3: số điểm huấn luyện
├── exp4/                    # Thực nghiệm 4: đặc điểm hàm
├── notebooks/               # Bốn notebook Google Colab
├── tests/                   # test_exp1.py ... test_exp4.py
├── results/                 # Kết quả đã chạy: CSV, manifest, hình
│   ├── exp1/
│   ├── exp2/
│   ├── exp3/
│   └── exp4/
├── report/                  # Báo cáo LaTeX và PDF
│   ├── main.tex
│   ├── sections/
│   ├── figures/
│   ├── make_figures.py
│   └── main.pdf
├── requirements.txt
└── README.md
```

Mỗi package `exp1`--`exp4` có cùng cấu trúc module: `config`, `data`, `model`, `train`,
`evaluate`, `visualize` và một script `run_expN.py`. Mỗi thư mục kết quả chứa bảng
theo từng seed, bảng tổng hợp, manifest cấu hình và thư mục `figures/`.

## Cài đặt

Yêu cầu Python ≥ 3.10. Nên dùng môi trường ảo:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Nếu chỉ chạy CPU, có thể cài PyTorch bản gọn hơn trước:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`scikit-learn` được dùng cho chuẩn hóa `MinMaxScaler` trong thực nghiệm 4.

## Chạy thực nghiệm

Chạy đầy đủ từng thực nghiệm (kết quả ghi vào `results/expN`):

```bash
python exp1/run_exp1.py --outdir results/exp1
python -m exp2.run_exp2 --results-dir results/exp2
python -m exp3.run_exp3
python -m exp4.run_exp4 --output-dir results/exp4 --device auto
```

Một số tùy chọn hữu ích:

| Thực nghiệm | Tùy chọn |
|---|---|
| TN1 | `--seeds 0 1 2`, `--epochs 1000`, `--quick` (2 seed, 300 epoch) |
| TN2 | `--max-epochs 300`, `--lr 5e-3`, `--quiet` |
| TN3 | Chỉnh `exp3/config.py` (số điểm, seed, epoch, patience) |
| TN4 | `--max-epochs 300`, `--seeds 42 43`, `--device cpu` |

Ví dụ chạy nhanh để kiểm tra pipeline:

```bash
python exp1/run_exp1.py --quick
python -m exp4.run_exp4 --max-epochs 300 --seeds 42 43
```

## Kết quả

Tóm tắt các phát hiện chính (chi tiết trong `results/` và báo cáo):

| TN | Kết quả chính |
|---|---|
| 1 -- Kiến trúc | `1x64` tốt nhất với RMSE `4.97e-3`; `1x8` kém nhất `18.90e-3`; tăng độ sâu (`2x32`, `3x32`) không cải thiện |
| 2 -- Hàm kích hoạt | Tanh có RMSE `5.58e-3` và Maximum Error `13.18e-3` tốt nhất; ReLU hội tụ nhanh nhất (~857 epoch) nhưng Max Error kém ổn định; Sigmoid ổn định nhưng chậm và sai số biên lớn |
| 3 -- Số điểm dữ liệu | RMSE dao động `2.41e-3`--`2.62e-3` khi tăng 20 lên 500 điểm: ảnh hưởng yếu với hàm trơn |
| 4 -- Dạng hàm | `sin(x)`: `2.65e-3`; `|x|`: `7.20e-3` (sai số tập trung tại điểm gấp khúc); `sin(5x)/x`: `156.85e-3`, khó hơn khoảng 59 lần |

Mỗi thư mục `results/expN/` gồm:

- `metrics_per_seed.csv` -- kết quả từng (cấu hình, seed);
- `metrics_summary.csv` -- trung bình ± độ lệch chuẩn;
- `error_region_analysis.csv` -- phân tích vùng sai số (TN2, TN4);
- `run_manifest.json` / `config_used.json` -- cấu hình, seed, phiên bản thư viện;
- `figures/` -- đồ thị hàm gốc/dự đoán, sai số, so sánh cấu hình và learning curve.

## Notebook Colab

Bốn notebook chạy trên Google Colab:

- [`exp1_architecture_colab.ipynb`](notebooks/exp1_architecture_colab.ipynb)
- [`exp2_activation_functions_colab.ipynb`](notebooks/exp2_activation_functions_colab.ipynb)
- [`exp3_training_points_colab.ipynb`](notebooks/exp3_training_points_colab.ipynb)
- [`exp4_function_characteristics_colab.ipynb`](notebooks/exp4_function_characteristics_colab.ipynb)

Đưa mã nguồn vào `/content/ANN_function_approximation` (clone hoặc upload), sau đó mở
notebook và chạy lần lượt các cell. Notebook tự chọn GPU nếu có; với mạng nhỏ, CPU
cũng cho kết quả tương đương.

## Kiểm thử

```bash
python -m pytest tests/ -q
```

Bộ kiểm thử gồm 23 test cho cả bốn package: hàm mục tiêu, sinh dữ liệu, chuẩn hóa,
mô hình, chỉ số và một lượt chạy end-to-end.

## Báo cáo

Báo cáo tổng hợp bốn thực nghiệm nằm trong `report/`:

- `report/main.pdf` -- bản đã biên dịch (9 trang nội dung + 1 trang phụ lục);
- `report/main.tex` và `report/sections/` -- mã nguồn LaTeX;
- `report/make_figures.py` -- tạo bộ hình so sánh thống nhất từ CSV kết quả.

Biên dịch lại (XeLaTeX, ba lần để cập nhật tham chiếu):

```bash
cd report
xelatex main.tex
xelatex main.tex
xelatex main.tex
```

## Khả năng tái lập

- Dữ liệu huấn luyện sinh từ seed cố định theo từng thực nghiệm
  (`data_seed` ghi trong manifest); các seed mô hình dùng chung một tập dữ liệu.
- Tập test độc lập, không dùng để chọn mô hình hay điều chỉnh siêu tham số.
- Mỗi lần chạy ghi `run_manifest.json` với cấu hình, seed, phiên bản Python/PyTorch/
  NumPy/pandas và thiết bị.
- Kết quả trong repo được chạy trên CPU; thời gian huấn luyện chỉ nên so sánh tương
  đối trong cùng một thực nghiệm.

## Nhóm thực hiện

| Thành viên | Phần việc |
|---|---|
| Đức | Cơ sở lý thuyết, thực nghiệm 1 (kiến trúc) |
| Toàn | Lập trình mô hình MLP và hạ tầng huấn luyện |
| Tuấn | Dữ liệu và triển khai các thực nghiệm |
| Doanh | Đánh giá, phân tích kết quả và báo cáo |
