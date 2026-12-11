# TN1 phụ — Số iteration để đạt RMSE dev mục tiêu

## 1. Thiết lập

- **Mục tiêu:** RMSE trên tập dev (validation) ≤ **0.02**.
- **Điều kiện ổn định:** RMSE dev phải ≤ 0.02 trong **20 epoch liên tiếp**; epoch bắt đầu
  cửa sổ ổn định được ghi là `epochs_to_target`.
- **Dữ liệu:** giống TN1 — 100 điểm train ngẫu nhiên (`data_seed = 12345`), 500 điểm
  validation, 2000 điểm test; hàm `sin(x)` trên `[-π, π]`.
- **Mô hình:** MLP tanh, Xavier uniform, batch 32, Adam; mỗi kiến trúc được chọn
  learning rate riêng.
- **Tuning:** quét LR `{0.001, 0.005, 0.01, 0.02}` với 2 seed (0, 1).
- **Đánh giá cuối:** 5 seed (0–4) với LR được chọn; tối đa 3000 epoch.
- **Iteration:** số bước cập nhật gradient; với 100 điểm và batch 32 có
  `steps_per_epoch = 4`, nên `iterations = epochs_to_target × 4`.
- Tập test **không** được dùng để chọn LR hay dừng huấn luyện.

## 2. Chọn learning rate

Bảng dưới đây ghi `số seed đạt / 2` và median epoch đạt target trong tuning:

| Kiến trúc | LR 0.001 | LR 0.005 | LR 0.01 | LR 0.02 | LR chọn |
|---|---|---|---|---|---|
| 1×8 | 0/2 | **2/2 · 1922** | 1/2 · 1845 | 0/2 | 0.005 |
| 1×32 | 1/2 · 2908 | 2/2 · 1156 | **2/2 · 735** | 1/2 · 2198 | 0.01 |
| 1×64 | 0/2 | **2/2 · 1059** | 2/2 · 1350 | 1/2 · 2418 | 0.005 |
| 2×32 | **2/2 · 1689** | 2/2 · 2086 | 2/2 · 2381 | 2/2 · 1873 | 0.001 |
| 3×32 | **2/2 · 1215** | 1/2 · 1154 | 2/2 · 1712 | 0/2 | 0.001 |

Quy tắc chọn: ưu tiên success rate, sau đó median epoch, sau đó RMSE val cuối. Với
1×8, LR 0.02 cho final val RMSE trung bình 0.0149 nhưng **0/2 seed giữ được target
20 epoch**, nên không được chọn: đạt target một lúc không đồng nghĩa hội tụ ổn định.

## 3. Kết quả 5 seed với LR đã chọn

Sai số ×10⁻³; `Iterations` là số bước gradient trung bình.

| Kiến trúc | Tham số | LR | Đạt | Epoch mean ± std | Median | Khoảng epoch | Iterations | Val RMSE | Test RMSE | Max Error |
|---|---|---|---|---|---|---|---|---|---|---|
| 1×8 | 25 | 0.005 | 5/5 | 2177 ± 392 | 2159 | 1684–2709 | 8706 | 15.87 | 15.76 | 56.62 |
| 1×32 | 97 | 0.010 | 5/5 | **838 ± 151** | 752 | 717–1069 | **3354** | 11.93 | 11.87 | 36.95 |
| 1×64 | 193 | 0.005 | 5/5 | 1425 ± 350 | 1539 | 1010–1816 | 5699 | 12.24 | 12.21 | 29.50 |
| 2×32 | 1153 | 0.001 | 5/5 | 1672 ± 95 | 1681 | 1572–1806 | 6690 | 15.95 | 15.83 | 59.51 |
| 3×32 | 2209 | 0.001 | 5/5 | 1343 ± 199 | 1230 | 1167–1572 | 5371 | **11.65** | **11.63** | **27.10** |

## 4. Phân tích

### 4.1. Thứ tự tốc độ

Tính theo epoch trung bình để đạt RMSE dev 0.02:

**1×32 (838) < 3×32 (1343) < 1×64 (1425) < 2×32 (1672) < 1×8 (2177).**

Theo iteration: 1×32 cần khoảng **3.354** bước, nhanh hơn 1×8 **2,6 lần**, nhanh hơn
1×64 **1,7 lần**, nhanh hơn 2×32 **2,0 lần** và nhanh hơn 3×32 **1,6 lần**. 1×8 là
cấu hình chậm nhất và có độ phân tán lớn nhất (SD 392 epoch, khoảng 1684–2709).

### 4.2. Vì sao 1×32 nhanh nhất?

Với mục tiêu 0.02, mạng 1×32 đã đủ năng lực xấp xỉ `sin(x)`; việc thêm neuron không
giúp đạt ngưỡng này sớm hơn mà còn làm bài toán tối ưu nhiều tham số hơn. 1×32 dùng
LR 0.01 nên cập nhật nhanh, trong khi 1×64 được chọn LR 0.005 và cần khoảng 1425 epoch.
Kết quả này **không mâu thuẫn** với TN1 gốc: TN1 so sánh sai số cuối cùng tại cùng
ngân sách epoch/LR, còn thực nghiệm phụ đo thời gian đến một ngưỡng sai số trung bình.
Trong thực nghiệm phụ này, 1×32 thậm chí có val RMSE cuối thấp hơn 1×64; 3×32 mới là
cấu hình có val RMSE và Max Error cuối tốt nhất. Lợi thế của 1×64 trong TN1 gốc gắn
với ngân sách 2000 epoch và LR cố định, không phải với mục tiêu 0.02.

### 4.3. Độ sâu: 3×32 và 2×32

Với LR 0.001, 3×32 đạt target sau 1343 epoch, nhanh hơn 1×64 và 2×32; final val RMSE
0.01165 và Max Error 0.0271 — tốt nhất trong bảng. Điều này cho thấy mạng sâu không
nhất thiết chậm nếu LR được chọn đủ nhỏ: LR lớn trên mạng sâu dễ dao động, còn LR nhỏ
giúp tối ưu ổn định.

2×32 cũng đạt 5/5 nhưng chậm hơn (1672 epoch) và final val RMSE 0.01595 cao hơn 3×32;
với mọi LR trong lưới, 2×32 đều đạt target, nhưng LR 0.001 cho median nhanh nhất.
Đây là cấu hình kém hiệu quả nhất trong nhóm nhiều lớp cho mục tiêu này.

### 4.4. 1×8: chậm vì thiếu năng lực, không chỉ vì LR

1×8 cần trung bình 2177 epoch (8706 iteration), gấp 2,6 lần 1×32. Target 0.02 nằm sát
giới hạn của mạng 8 neuron: final val RMSE 0.01587, cao hơn các mạng 1×32/1×64/3×32.
LR 0.001 không đạt trong 3000 epoch; LR 0.02 đạt RMSE thấp tạm thời nhưng dao động
quanh target; chỉ LR 0.005 đạt 2/2 seed trong tuning. Đây là biểu hiện của **underfit**
kết hợp với vùng hội tụ hẹp.

### 4.5. Độ nhạy learning rate và tiêu chí ổn định

- LR 0.02 thường cho RMSE cuối thấp nhưng **không giữ target 20 epoch**:
  1×8 0/2, 1×32 1/2, 1×64 1/2, 3×32 0/2. Nếu chỉ kiểm tra "đạt target một lần",
  kết luận sẽ sai; tiêu chí ổn định loại các nghiệm dao động.
- LR 0.001 quá chậm với 1×8 và 1×64 (0/2 trong 3000 epoch), nhưng lại phù hợp với
  2×32/3×32.
- LR được chọn vì thế là điểm cân bằng giữa tốc độ và độ ổn định, không phải LR cho
  RMSE cuối thấp nhất.

### 4.6. Chất lượng cuối và khả năng tổng quát hóa

Test RMSE gần như trùng val RMSE (chênh < 1%), xác nhận mô hình không bị chọn theo
test. 3×32 có val/test RMSE thấp nhất (0.01165/0.01163) và Max Error thấp nhất
(0.0271); 1×64 đứng thứ hai về Max Error (0.0295); 1×32 nhanh nhất nhưng Max Error
cao hơn (0.0370). 1×8 và 2×32 có Max Error lớn nhất (0.0566/0.0595), cho thấy sai số
cục bộ còn đáng kể dù RMSE trung bình dưới target.

### 4.7. Hạn chế

- Target 0.02 là một lựa chọn; thứ hạng có thể thay đổi với target thấp hơn (0.01)
  hoặc cao hơn.
- Chỉ 2 seed cho tuning và 5 seed cho kết quả cuối; chưa có kiểm định thống kê.
- Giới hạn 3000 epoch; một số cấu hình với LR thấp có thể đạt nếu chạy lâu hơn.
- Một hiện thực dữ liệu (data_seed cố định), một hàm mục tiêu.
- Tiêu chí 20 epoch liên tiếp là lựa chọn thiết kế; thay đổi tiêu chí sẽ thay đổi
  `epochs_to_target`.

## 5. Kết luận

Với RMSE dev cố định 0.02 và learning rate được điều chỉnh riêng:

1. **1×32 là cấu hình hội tụ nhanh nhất:** 838 epoch ≈ 3354 iteration.
2. **3×32 và 1×64** cần lần lượt 1343 và 1425 epoch; 3×32 cho chất lượng cuối tốt hơn.
3. **2×32** cần 1672 epoch; **1×8** cần 2177 epoch và là lựa chọn kém hiệu quả nhất.
4. Learning rate phải được chọn theo kiến trúc: 1×32 dùng 0.01; 1×64 dùng 0.005;
   2×32/3×32 dùng 0.001; 1×8 dùng 0.005.
5. Không nên đánh giá "hội tụ" chỉ bằng việc RMSE giảm dưới ngưỡng một lần; cần kiểm
   tra duy trì ngưỡng qua nhiều epoch để loại các nghiệm dao động.

## 6. Cách chạy lại

```bash
python exp1/run_convergence.py \
  --target-rmse 0.02 --max-epochs 3000 \
  --lr-grid 0.001 0.005 0.01 0.02 \
  --tune-seeds 0 1 --final-seeds 0 1 2 3 4
```

Kết quả: `results/exp1/convergence/` gồm `lr_sweep.csv`, `lr_selection.csv`,
`convergence_per_seed.csv`, `convergence_summary.csv`, `run_manifest.json` và
`figures/`.
