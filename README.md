# ANN Function Approximation

Nghiên cứu khả năng xấp xỉ hàm số bằng mạng neuron nhân tạo (Artificial Neural
Network -- ANN), bài tập nhóm học phần **Phương pháp tính**.

Dự án xây dựng mạng MLP cho bài toán xấp xỉ hàm một biến từ dữ liệu rời rạc và khảo
sát bốn yếu tố ảnh hưởng đến sai số: kiến trúc mạng, activation function, số điểm
huấn luyện và đặc điểm của hàm mục tiêu. Tổng cộng **75 lượt huấn luyện** (5 seed cho
mỗi cấu hình) trên ba hàm `sin(x)`, `sin(5x)/x` và `|x|`, tất cả chạy trên CPU với
mạng quy mô nhỏ.

## Tổng quan

Cho tập dữ liệu hữu hạn `D = {(xᵢ, yᵢ)}` với `yᵢ = f(xᵢ)`, mục tiêu là xây dựng hàm
xấp xỉ `f̂(x)` sao cho `f̂(x) ≈ f(x)` trên toàn miền xác định, kể cả tại các điểm không
có trong dữ liệu. Mô hình là MLP một đầu vào -- một hoặc nhiều lớp ẩn -- một đầu ra,
huấn luyện bằng MSE, backpropagation, Adam và early stopping theo validation loss.

Dữ liệu được sinh trực tiếp từ các hàm đã biết (không dùng bộ dữ liệu ngoài). Mỗi cấu
hình chạy với 5 seed; tập test là lưới đều độc lập và không được dùng để chọn mô hình.
Kết quả từng lượt chạy, cấu hình, seed và phiên bản thư viện đều được lưu lại.

## Bốn thực nghiệm

| TN | Nội dung | Yếu tố thay đổi | Cấu hình chính | Số lượt |
|---|---|---|---|---|
| 1 | Ảnh hưởng của kiến trúc | `1x8`, `1x32`, `1x64`, `2x32`, `3x32` | `f1`, tanh, 100 điểm | 25 |
| 2 | Ảnh hưởng của activation function | Sigmoid, Tanh, ReLU | `f1`, `1x32`, 100 điểm | 15 |
| 3 | Ảnh hưởng của số điểm huấn luyện | 20, 50, 100, 500 | `f1`, `1x32`, tanh | 20 |
| 4 | Ảnh hưởng của đặc điểm hàm | `f1`, `f2`, `f3` | `2x32`, tanh, 200 điểm | 15 |

Trong mỗi thực nghiệm, chỉ một yếu tố thay đổi; các yếu tố còn lại được giữ cố định
theo cấu hình riêng của thực nghiệm đó. Bốn thực nghiệm được triển khai độc lập nên
seed, cách chia dữ liệu, normalization, learning rate và số epoch có khác nhau; vì
vậy chỉ nên so sánh các cấu hình **trong cùng một thực nghiệm**. Chi tiết được ghi
trong `run_manifest.json` (hoặc `config_used.json` với TN3) của từng thư mục kết quả.

## Cấu trúc dự án

```
ANN_function_approximation/
├── exp1/                    # Thực nghiệm 1: kiến trúc mạng
│   ├── __init__.py
│   ├── config.py            # Cấu hình dữ liệu, mô hình, huấn luyện
│   ├── data.py              # Sinh train/val/test, normalization [-1, 1]
│   ├── model.py             # MLP, Xavier uniform
│   ├── train.py             # Adam, MSE, early stopping
│   ├── evaluate.py          # MAE, RMSE, Maximum Error, gap
│   ├── visualize.py         # Đồ thị hàm gốc, sai số, learning curve
│   ├── run_exp1.py          # CLI chạy 5 kiến trúc × 5 seed
│   └── run_convergence.py   # TN1 phụ: số epoch đến RMSE dev mục tiêu
├── exp2/                    # Thực nghiệm 2: activation function
├── exp3/                    # Thực nghiệm 3: số điểm huấn luyện
├── exp4/                    # Thực nghiệm 4: đặc điểm hàm
├── notebooks/               # Bốn notebook Google Colab
├── tests/                   # test_exp1.py ... test_exp4.py
├── results/                 # Kết quả đã chạy: CSV, manifest, hình
│   ├── exp1/
│   ├── exp2/
│   ├── exp3/
│   └── exp4/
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

`scikit-learn` được dùng cho MinMax normalization trong thực nghiệm 4.

## Chạy thực nghiệm

Chạy đầy đủ từng thực nghiệm (kết quả ghi vào `results/expN`):

```bash
python exp1/run_exp1.py --outdir results/exp1 --device cpu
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

## Notebook Colab

Bốn notebook chạy trên Google Colab:

- [`exp1_architecture_colab.ipynb`](notebooks/exp1_architecture_colab.ipynb)
- [`exp2_activation_functions_colab.ipynb`](notebooks/exp2_activation_functions_colab.ipynb)
- [`exp3_training_points_colab.ipynb`](notebooks/exp3_training_points_colab.ipynb)
- [`exp4_function_characteristics_colab.ipynb`](notebooks/exp4_function_characteristics_colab.ipynb)

Đưa mã nguồn vào `/content/ANN_function_approximation` (clone hoặc upload), sau đó mở
notebook và chạy lần lượt các cell. Notebook tự chọn GPU nếu có; với mạng nhỏ, CPU
cũng cho kết quả tương đương.

## Chi tiết từng thực nghiệm

### Thực nghiệm 1: kiến trúc mạng (`exp1/`)

- Hàm `sin(x)` trên `[-π, π]`, 100 điểm train, tanh, Xavier uniform.
- Adam `lr = 5e-3`, batch 32, tối đa 2000 epoch, early stopping patience 200.
- Kiến trúc: `1x8`, `1x32`, `1x64`, `2x32`, `3x32`; seed 0--4; 25 lượt.

### Thực nghiệm 2: activation function (`exp2/`)

- Hàm `sin(x)`, kiến trúc `1x32`, 100 điểm train.
- So sánh Sigmoid, Tanh, ReLU.
- Z-score normalization fit trên train, Adam `lr = 5e-3`, tối đa 3000 epoch,
  early stopping patience 400; seed 42, 100, 2026, 777, 999; 15 lượt.

### Thực nghiệm 3: số điểm huấn luyện (`exp3/`)

- Hàm `sin(x)`, kiến trúc `1x32`, tanh.
- Khảo sát `N_train = 20, 50, 100, 500`; 400 điểm validation và 1000 điểm test.
- Adam `lr = 1e-2`, tối đa 3000 epoch, early stopping patience 300;
  seed 11, 22, 33, 44, 55; 20 lượt.

### Thực nghiệm 4: đặc điểm hàm (`exp4/`)

- Ba hàm: `sin(x)`, `sin(5x)/x` (quy ước `f(0)=5`), `|x|`.
- Kiến trúc `2x32`, tanh, 200 điểm train; MinMax normalization `[-1, 1]` fit trên train.
- Adam `lr = 1e-3`, batch 32, tối đa 2000 epoch, early stopping patience 150;
  seed 42--46; 15 lượt.
- Kèm phân tích sai số theo vùng (focus/outside) và vị trí Maximum Error.

### Thực nghiệm phụ của TN1: hội tụ đến RMSE dev mục tiêu (`exp1/run_convergence.py`)

- Target RMSE dev = `0.02`, phải duy trì liên tục 20 epoch.
- Quét learning rate `{0.001, 0.005, 0.01, 0.02}` cho từng kiến trúc với 2 seed,
  chọn LR ổn định/nhanh nhất, sau đó chạy 5 seed.
- Kết quả lưu trong `results/exp1/convergence/` (CSV, manifest, hình và
  `summary_report.md`).

```bash
python exp1/run_convergence.py --target-rmse 0.02 --max-epochs 3000 \
  --lr-grid 0.001 0.005 0.01 0.02 \
  --tune-seeds 0 1 --final-seeds 0 1 2 3 4
```

## Kiểm thử

```bash
python -m pytest tests/ -q
```

Bộ kiểm thử gồm 23 test cho cả bốn package: hàm mục tiêu, sinh dữ liệu,
normalization, mô hình, chỉ số và một lượt chạy end-to-end.

## Khả năng tái lập

- Dữ liệu huấn luyện sinh từ seed cố định theo từng thực nghiệm
  (`data_seed` ghi trong manifest); các seed mô hình dùng chung một tập dữ liệu.
- Tập test độc lập, không dùng để chọn mô hình hay điều chỉnh hyperparameter.
- Mỗi lần chạy ghi `run_manifest.json` với cấu hình, seed, phiên bản Python/PyTorch/
  NumPy/pandas và thiết bị.
- Kết quả trong repo được chạy trên CPU; thời gian huấn luyện chỉ nên so sánh tương
  đối trong cùng một thực nghiệm.

## Nhóm thực hiện

| Thành viên | Phần việc |
|---|---|
| Trương Đình Đức | Thực nghiệm 1 (exp1) -- kiến trúc mạng |
| Trần Việt Toàn | Thực nghiệm 2 (exp2) -- activation function |
| Nguyễn Đức Tuấn | Thực nghiệm 3 (exp3) -- số điểm huấn luyện |
| Phạm Gia Doanh | Thực nghiệm 4 (exp4) -- đặc điểm hàm |
