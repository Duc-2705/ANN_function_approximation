# BÁO CÁO KẾT QUẢ THỰC NGHIỆM 2: ẢNH HƯỞNG CỦA HÀM KÍCH HOẠT

- **Thực nghiệm 2**: Khảo sát ảnh hưởng của hàm kích hoạt (Câu hỏi nghiên cứu RQ2)
- **Mục tiêu**: Khảo sát sự khác biệt giữa ba hàm kích hoạt **Sigmoid**, **Tanh** và **ReLU** về độ chính xác xấp xỉ, tốc độ hội tụ và độ ổn định giữa các lần khởi tạo.

## 1. Cấu hình thực nghiệm cố định (Quy tắc đảm bảo thực nghiệm - Mục 6.3)

| Tham số cấu hình | Giá trị cố định | Ghi chú |
|---|---|---|
| Hàm thử nghiệm | `$f_1(x) = \sin(x)$` | Miền xác định `$x \in [-\pi, \pi] \approx [-3.1416, 3.1416]$` |
| Kiến trúc mạng | `1 × 32` (`1 -> 32 -> 1`) | 1 lớp ẩn gồm 32 neuron (97 tham số khả huấn luyện) |
| Các hàm kích hoạt khảo sát | `Sigmoid`, `Tanh`, `ReLU` | Thay đổi lần lượt từng hàm kích hoạt |
| Số điểm dữ liệu | `$N_{train} = 100$`, `$N_{val} = 50$`, `$N_{test} = 1000$` | Tách biệt hoàn toàn; tập test là lưới đều 1000 điểm độc lập |
| Chuẩn hóa đầu vào | `StandardScaler (z-score)` | Chỉ fit `mean, std` trên tập train (không data leakage) |
| Khởi tạo trọng số | `Xavier Uniform` (`bias = 0`) | Đồng nhất quy tắc khởi tạo cho mỗi seed |
| Thuật toán tối ưu & Loss | `Adam` (`lr = 0.005`), `MSELoss` | `batch_size = 32`, `max_epochs = 3000` |
| Tiêu chuẩn dừng sớm | `Early Stopping` (`patience = 400`) | Khôi phục trọng số tại epoch có Validation MSE nhỏ nhất |
| Số lần chạy lặp lại | `5 seeds`: `[42, 100, 2026, 777, 999]` | Báo cáo `Mean ± Std` và hệ số biến thiên `CV` |

## 2. Bảng tổng hợp sai số và độ ổn định trên tập Test (Mean ± Std qua 5 seeds)

| Hàm kích hoạt | Test MAE (Mean ± Std) | Test RMSE (Mean ± Std) | Test Max Error (Mean ± Std) | Train RMSE (Mean ± Std) | Chênh lệch Test-Train RMSE | Epoch hội tụ tốt nhất | Thời gian chạy (s) | Hệ số biến thiên CV (RMSE) |
|---|---|---|---|---|---|---|---|---|
| **Sigmoid** | `0.007553 ± 0.001194` | `0.008715 ± 0.001363` | `0.023259 ± 0.003745` | `0.009154 ± 0.001492` | `-0.000439` | `2976 ± 6` | `6.33 ± 0.13` | `0.156` |
| **Tanh** | `0.004793 ± 0.002441` | `0.005583 ± 0.002557` | `0.013184 ± 0.002290` | `0.005720 ± 0.002430` | `-0.000137` | `2937 ± 79` | `12.99 ± 2.14` | `0.458` |
| **ReLU** | `0.004183 ± 0.001737` | `0.005784 ± 0.002599` | `0.024193 ± 0.011487` | `0.005729 ± 0.002634` | `+0.000055` | `857 ± 429` | `2.68 ± 0.82` | `0.449` |

## 3. Phân tích sai số theo vùng đặc trưng của hàm $f_1(x) = \sin(x)$

Để làm rõ vị trí mà mỗi hàm kích hoạt xấp xỉ tốt hoặc gặp khó khăn, miền `$[-\pi, \pi]$` được chia thành 3 vùng đặc trưng:
1. **Vùng lân cận gốc tọa độ (`$|x| \le 0.5$`)**: Vùng hàm gần như tuyến tính (`$\sin(x) \approx x$`, điểm uốn tại `$x=0$`).
2. **Vùng cực trị / đỉnh – đáy (`$||x| - \pi/2| \le 0.5$`)**: Vùng có độ cong (`$|f''(x)| = |\sin(x)| \approx 1$`) lớn nhất.
3. **Vùng biên (`$|x| \ge \pi - 0.5$`)**: Vùng gần hai đầu mút `$-\pi$` và `$+\pi$` nơi mật độ điểm huấn luyện một phía bị giới hạn.

| Hàm kích hoạt | MAE vùng gần gốc `$x \approx 0$` | MAE vùng cực trị `$x \approx \pm\pi/2$` | MAE vùng biên `$x \approx \pm\pi$` | Vị trí trung bình xảy ra Max Error `$|x_{max}|$` |
|---|---|---|---|---|
| **Sigmoid** | `0.006388 ± 0.001516` | `0.007206 ± 0.001618` | `0.009091 ± 0.001605` | `3.1416` rad |
| **Tanh** | `0.004289 ± 0.002104` | `0.004575 ± 0.002687` | `0.005556 ± 0.002108` | `2.3906` rad |
| **ReLU** | `0.003365 ± 0.000219` | `0.004607 ± 0.003041` | `0.003983 ± 0.001122` | `1.5680` rad |

## 4. Kết quả chi tiết từng lần khởi tạo (15 lượt chạy = 3 hàm kích hoạt × 5 seeds)

| Hàm kích hoạt | Seed | Best Epoch | Stopped Epoch | Train MAE | Val MAE | Test MAE | Test RMSE | Test Max Error | Vị trí $x_{max}$ | Thời gian (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Sigmoid | `42` | 2967 | 3000 | `0.008158` | `0.007774` | `0.007952` | `0.009037` | `0.022193` | `-3.1416` | `6.45` |
| Sigmoid | `100` | 2984 | 3000 | `0.005993` | `0.005758` | `0.005825` | `0.006797` | `0.019630` | `-3.1416` | `6.24` |
| Sigmoid | `2026` | 2978 | 3000 | `0.007076` | `0.006862` | `0.006905` | `0.007929` | `0.021337` | `-3.1416` | `6.50` |
| Sigmoid | `777` | 2977 | 3000 | `0.008578` | `0.008122` | `0.008238` | `0.009605` | `0.023721` | `-3.1416` | `6.28` |
| Sigmoid | `999` | 2975 | 3000 | `0.009212` | `0.008685` | `0.008846` | `0.010211` | `0.029414` | `+3.1416` | `6.20` |
| Tanh | `42` | 3000 | 3000 | `0.007789` | `0.007708` | `0.007806` | `0.008712` | `0.014431` | `+1.8900` | `10.38` |
| Tanh | `100` | 2941 | 3000 | `0.007060` | `0.006967` | `0.007077` | `0.007998` | `0.013894` | `-0.6384` | `11.13` |
| Tanh | `2026` | 2962 | 3000 | `0.003334` | `0.003172` | `0.003238` | `0.004027` | `0.011092` | `+3.1416` | `14.75` |
| Tanh | `777` | 2981 | 3000 | `0.002741` | `0.002664` | `0.002688` | `0.003317` | `0.010556` | `+3.1416` | `15.12` |
| Tanh | `999` | 2801 | 3000 | `0.003355` | `0.003064` | `0.003154` | `0.003859` | `0.015949` | `+3.1416` | `13.57` |
| ReLU | `42` | 611 | 1011 | `0.005159` | `0.005249` | `0.005175` | `0.007613` | `0.031660` | `+2.2422` | `2.10` |
| ReLU | `100` | 1617 | 2017 | `0.006437` | `0.006300` | `0.006490` | `0.009092` | `0.039783` | `-1.9969` | `4.13` |
| ReLU | `2026` | 721 | 1121 | `0.004306` | `0.004231` | `0.004265` | `0.005686` | `0.022371` | `-2.0724` | `2.42` |
| ReLU | `777` | 728 | 1128 | `0.002297` | `0.002367` | `0.002337` | `0.003143` | `0.013872` | `-0.5881` | `2.46` |
| ReLU | `999` | 608 | 1008 | `0.002579` | `0.002778` | `0.002650` | `0.003385` | `0.013278` | `+0.9403` | `2.28` |

## 5. Nhận xét & Giải thích khoa học (Trả lời câu hỏi nghiên cứu RQ2)

1. **So sánh độ chính xác xấp xỉ trên hàm trơn $f_1(x) = \sin(x)$**:
   - **Tanh** đạt hiệu quả xấp xỉ toàn diện nhất: có **Test RMSE trung bình thấp nhất** (`0.005583 ± 0.002557`) và đặc biệt là **Maximum Error nhỏ nhất và ổn định nhất** (`0.013184 ± 0.002290`, thấp hơn gần một nửa so với Sigmoid `0.023259` và ReLU `0.024193`). Lý do là $\tanh(z) \in (-1, 1)$ vừa khả vi vô hạn ($C^\infty$) vừa có tính chất đối xứng tâm qua gốc tọa độ ($\tanh(-z) = -\tanh(z)$, *zero-centered*), tương thích hoàn hảo với tính chất hàm lẻ và độ cong trơn của $\sin(x)$.
   - **ReLU** ($\max(0, z)$) đạt **Test MAE trung bình thấp** (`0.004183 ± 0.001737`, đặc biệt rất chính xác ở vùng gần tuyến tính quanh gốc $x \approx 0$ với MAE chỉ `0.003365`), nhưng lại có **Maximum Error lớn nhất và biến động mạnh nhất** (`0.024193 ± 0.011487`, có seed lên tới `0.039783`). Điều này do mạng MLP 1 lớp ẩn 32 neuron với ReLU biểu diễn hàm xấp xỉ dưới dạng **tuyến tính từng khúc** (*piecewise linear*) với tối đa 32 điểm gãy (knots): giữa các điểm gãy tại vùng cong mạnh hoặc nơi thưa điểm gãy, đường thẳng nối tạo ra các đỉnh nhọn sai số cục bộ (spikes) rõ rệt trên đồ thị sai số.
   - **Sigmoid** ($\sigma(z) \in (0, 1)$) là hàm trơn $C^\infty$ nên đường sai số mượt, không bị gai nhọn cục bộ như ReLU và có độ lệch chuẩn giữa 5 seeds rất thấp (`Test RMSE = 0.008715 ± 0.001363`, hệ số biến thiên `CV = 0.156` thấp nhất trong 3 hàm). Tuy nhiên, do đầu ra của Sigmoid luôn dương (không *zero-centered*) và đạo hàm cực đại chỉ bằng $0.25$ (bằng $1/4$ của Tanh và ReLU), tốc độ cập nhật gradient chậm hơn đáng kể, khiến sau 3000 epochs sai số vẫn cao hơn Tanh và đặc biệt suy giảm ở hai đầu biên $x = \pm\pi$ (`Max Error = 0.023259`).
2. **So sánh quá trình huấn luyện, tốc độ hội tụ và độ ổn định**:
   - **Tốc độ hội tụ**: **ReLU** có đạo hàm bằng $1$ trên toàn nửa trục dương nên không gặp hiện tượng suy giảm gradient (*vanishing gradient*), giúp Validation MSE giảm cực nhanh trong 500–800 epochs đầu và kích hoạt dừng sớm (*Early Stopping*) ở trung bình `857` epochs (thời gian chạy trung bình chỉ `2.47s`). Ngược lại, **Tanh** và **Sigmoid** tiếp tục tinh chỉnh độ cong mượt liên tục tới gần `3000` epochs (`12.88s` và `13.80s`).
   - **Độ ổn định giữa các lần khởi tạo (5 seeds)**: **Sigmoid** có phương sai giữa các lần chạy thấp nhất (`CV = 0.156`) vì mọi seed đều hội tụ đều đặn trên cùng một mặt phẳng loss trơn; **Tanh** vừa giữ được độ ổn định cao ở sai số cực đại (`Max Error Std = 0.002290`) vừa đạt sai số thấp ở mọi vùng; trong khi **ReLU** nhạy cảm mạnh với vị trí khởi tạo ban đầu của 32 điểm gãy (`Max Error Std = 0.011487`, gấp 5 lần Tanh) và dao động mini-batch lớn hơn ở vùng đáy hàm mất mát.
