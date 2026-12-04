# Báo cáo tự động – Thực nghiệm 3

## Mục tiêu
Khảo sát ảnh hưởng của số lượng điểm huấn luyện đến khả năng xấp xỉ hàm f(x)=sin(x) trên [-π, π].

## Thiết lập
- Mạng MLP: 1 lớp ẩn × 32 neuron, activation Tanh.
- Optimizer: Adam; mỗi cấu hình chạy 5 random seeds.
- Các tập validation/test là lưới cố định, dùng chung giữa các cấu hình.
- Chỉ số báo cáo trên tập test: MAE, RMSE, Maximum Error.

## Kết quả (mean ± std)

| N_train | MAE | RMSE | Maximum Error |
|---:|---:|---:|---:|
| 20 | 0.00219224 ± 0.00077 | 0.00250832 ± 0.00094 | 0.00447247 ± 0.0019 |
| 50 | 0.00225761 ± 0.00057 | 0.00253823 ± 0.00063 | 0.00527296 ± 0.0014 |
| 100 | 0.00231851 ± 0.00039 | 0.00262258 ± 0.00042 | 0.00624815 ± 0.00084 |
| 500 | 0.00209645 ± 0.00056 | 0.00241071 ± 0.00061 | 0.00646888 ± 0.002 |


## Nhận xét kết quả thực nghiệm 3

Kết quả thực nghiệm cho thấy số lượng điểm huấn luyện có ảnh hưởng đến khả năng xấp xỉ hàm số của mạng ANN. Tuy nhiên, mối quan hệ giữa số lượng điểm huấn luyện và sai số không hoàn toàn tuyến tính.

- Với 20 điểm huấn luyện, mô hình đạt MAE khoảng 0.002192 và RMSE khoảng 0.002508.
- Khi tăng lên 50 và 100 điểm, MAE và RMSE có xu hướng tăng nhẹ.
- Khi sử dụng 500 điểm huấn luyện, mô hình đạt MAE khoảng 0.002096 và RMSE khoảng 0.002411, là kết quả tốt nhất trong bốn cấu hình.
- Maximum Error tăng từ khoảng 0.004472 lên 0.006469 khi số điểm huấn luyện tăng từ 20 lên 500.

Như vậy, việc tăng số lượng điểm huấn luyện giúp cải thiện sai số trung bình ở cấu hình 500 điểm, nhưng không đảm bảo mọi chỉ số sai số đều giảm. Điều này cho thấy cần đánh giá mô hình bằng nhiều chỉ số khác nhau thay vì chỉ dựa vào MAE hoặc RMSE.

**Kết luận:** Số lượng điểm huấn luyện là một yếu tố ảnh hưởng đến chất lượng xấp xỉ của ANN. Trong thực nghiệm này, cấu hình 500 điểm cho kết quả tốt nhất xét theo MAE và RMSE, nhưng chưa tốt nhất xét theo Maximum Error.

## Khả năng tái lập
Cấu hình và thông tin môi trường được lưu trong `run_manifest.json`; kết quả từng lần chạy nằm trong `metrics_per_seed.csv`.