# TN1 phụ — Số iteration để đạt RMSE dev mục tiêu

- Target RMSE dev: `0.02`
- Yêu cầu ổn định: RMSE dev ≤ target trong 20 epoch liên tiếp
- Max epoch: 3000
- LR grid: 0.001, 0.005, 0.01, 0.02
- Seed tuning: [0, 1]
- Seed final: [0, 1, 2, 3, 4]

## Learning rate được chọn

| Kiến trúc | LR chọn | Success (tune) | Median epoch (tune) |
|---|---|---|---|
| 1x8 | 0.005 | 100% | 1922 |
| 1x32 | 0.01 | 100% | 734 |
| 1x64 | 0.005 | 100% | 1058 |
| 2x32 | 0.001 | 100% | 1689 |
| 3x32 | 0.001 | 100% | 1214 |

## Kết quả 5 seed

| Kiến trúc | Success | Epoch mean ± std | Median | Iterations mean | Val RMSE | Test RMSE |
|---|---|---|---|---|---|---|
| 1x8 | 100% | 2177 ± 392 | 2159 | 8706 | 1.587e-02 | 1.576e-02 |
| 1x32 | 100% | 838 ± 151 | 752 | 3354 | 1.193e-02 | 1.187e-02 |
| 1x64 | 100% | 1425 ± 350 | 1539 | 5699 | 1.224e-02 | 1.221e-02 |
| 2x32 | 100% | 1672 ± 95 | 1681 | 6690 | 1.595e-02 | 1.583e-02 |
| 3x32 | 100% | 1343 ± 199 | 1230 | 5371 | 1.165e-02 | 1.163e-02 |

> Bảng tự sinh. Phân tích định tính nằm trong `summary_report.md`.
