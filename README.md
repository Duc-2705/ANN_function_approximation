# ANN_function_approximation

Nghiên cứu khả năng xấp xỉ hàm số bằng mạng neuron nhân tạo (ANN) - Học phần Phương pháp tính.

## Thực nghiệm 1: Ảnh hưởng của kiến trúc mạng (`exp1/`)

Khảo sát ảnh hưởng của kiến trúc MLP tới sai số xấp xỉ hàm `sin(x)` trên `[-π, π]`
với 100 điểm huấn luyện. Giữ cố định hàm kích hoạt `Tanh`, khởi tạo Xavier uniform,
Adam (`lr = 5e-3`) và early stopping; chỉ thay đổi kiến trúc:

- `1x8`, `1x32`, `1x64`, `2x32`, `3x32`
- Mỗi kiến trúc chạy 5 seed (0–4), tổng cộng 25 lượt

### Chạy trên Google Colab

Mở trực tiếp notebook trên Google Colab và chọn **Runtime -> Run all**:

- [Open in Colab](https://colab.research.google.com/github/Duc-2705/ANN_function_approximation/blob/main/notebooks/exp1_architecture_colab.ipynb)

### Chạy cục bộ (Local)

```bash
pip install -r requirements.txt
pytest -v tests/test_exp1.py
python exp1/run_exp1.py --outdir results/exp1 --device cpu
```

Tham số CLI tùy chọn:
- `--outdir`: thư mục xuất kết quả (mặc định `results/exp1`)
- `--device`: `cpu` hoặc `cuda` (mặc định `cpu`)
- `--seeds`: danh sách seed khởi tạo (mặc định `0 1 2 3 4`)
- `--epochs`: số epoch tối đa (mặc định `2000`)
- `--quick`: chạy nhanh để kiểm tra pipeline (2 seed, 300 epoch)

## Thực nghiệm 4: Ảnh hưởng của đặc điểm hàm số (`exp4/`)

So sánh khả năng xấp xỉ của cùng một mô hình MLP (`1 -> 32 -> 32 -> 1`, `Tanh`, `1153` tham số) trên ba hàm mục tiêu:
- `f1_sin`: $f_1(x) = \sin(x)$ trên $[-\pi, \pi]$
- `f2_sinc`: $f_2(x) = \frac{\sin(5x)}{x}$ ($f_2(0)=5$) trên $[-2\pi, 2\pi]$
- `f3_abs`: $f_3(x) = |x|$ trên $[-2, 2]$

### Chạy trên Google Colab

Mở trực tiếp notebook trên Google Colab và chọn **Runtime -> Run all**:

- [Open in Colab](https://colab.research.google.com/github/Duc-2705/ANN_function_approximation/blob/main/notebooks/exp4_function_characteristics_colab.ipynb)

### Chạy cục bộ (Local)

```bash
pip install -r requirements.txt
pytest -v tests/test_exp4.py
python -m exp4.run_exp4 --output-dir results/exp4 --device auto
```

Tham số CLI tùy chọn:
- `--output-dir`: thư mục xuất kết quả (mặc định `results/exp4`)
- `--device`: `auto`, `cpu`, hoặc `cuda` (mặc định `auto`)
- `--max-epochs`: số epoch tối đa (mặc định `2000`, có thể giảm khi smoke test)
- `--seeds`: danh sách seed khởi tạo (mặc định `42 43 44 45 46`)
