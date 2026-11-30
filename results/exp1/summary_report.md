# Thực nghiệm 1 — Ảnh hưởng của kiến trúc mạng

- Thời điểm: 2026-11-30T21:18:48
- Hàm: sin(x) trên 100 điểm huấn luyện
- Cấu hình cố định: tanh · Xavier · lr=0.005 · 25 lượt chạy
- Thiết bị: cpu · PyTorch 2.15.0+cpu

## Kết quả tổng hợp (mean ± std qua các seed)

| Kiến trúc | Tham số | MAE | RMSE | Maximum Error | Gap | Thời gian (s) | Epoch TB |
|---|---|---|---|---|---|---|---|
| 1x8 | 25 | 1.555e-02 ± 4.4e-03 | 1.890e-02 ± 5.5e-03 | 6.233e-02 ± 1.4e-02 | 3.008e-03 ± 8.7e-04 | 9.2 | 2000 |
| 1x32 | 97 | 4.830e-03 ± 2.1e-03 | 5.704e-03 ± 2.4e-03 | 1.380e-02 ± 6.4e-03 | 7.171e-04 ± 4.7e-04 | 9.5 | 2000 |
| 1x64 | 193 | 4.230e-03 ± 1.3e-03 | 4.971e-03 ± 1.6e-03 | 1.033e-02 ± 3.6e-03 | 5.055e-04 ± 3.8e-04 | 10.6 | 1971 |
| 2x32 | 1153 | 8.988e-03 ± 1.8e-03 | 1.231e-02 ± 2.8e-03 | 5.167e-02 ± 1.6e-02 | 2.267e-03 ± 7.5e-04 | 8.9 | 1407 |
| 3x32 | 2209 | 1.115e-02 ± 2.9e-03 | 1.492e-02 ± 3.6e-03 | 5.750e-02 ± 1.1e-02 | 2.871e-03 ± 8.2e-04 | 6.6 | 892 |

## Nhận xét tự động

- RMSE tốt nhất: **1x64** (4.971e-03).
- RMSE kém nhất: **1x8** (1.890e-02), lớn hơn 3.8 lần.
- Xu hướng theo độ rộng: 1x8: 1.890e-02 → 1x32: 5.704e-03 → 1x64: 4.971e-03.
- So sánh độ sâu: 1x64: 4.971e-03; 2x32: 1.231e-02; 3x32: 1.492e-02.
- Thời gian huấn luyện bị ảnh hưởng bởi early stopping, nên chỉ so sánh tương đối trong cùng một lần chạy.

> Báo cáo này được sinh tự động từ metrics_per_seed.csv. Các nhận định định tính cần được nhóm kiểm tra lại trước khi đưa vào báo cáo cuối.

## Cách chạy lại

```bash
python exp1/run_exp1.py --outdir results/exp1
```
