# Thực nghiệm 1 — Phân tích kết quả

Phân tích dưới đây dựa trực tiếp trên `metrics_per_seed.csv` và `metrics_summary.csv`
của lần chạy đầy đủ (5 kiến trúc × 5 seed). Các giá trị sai số trong bảng được nhân
với $10^{-3}$.

## 1. Thiết lập

- Hàm mục tiêu: `sin(x)` trên `[-π, π]`.
- Dữ liệu: 100 điểm train lấy mẫu ngẫu nhiên đều (`data_seed = 12345`),
  500 điểm validation, 2000 điểm test trên lưới đều.
- Mô hình: MLP một đầu vào, các lớp ẩn dùng `tanh`, khởi tạo Xavier uniform, bias = 0.
- Huấn luyện: Adam, `lr = 5e-3`, batch 32, tối đa 2000 epoch, early stopping với
  `patience = 200`, `min_delta = 1e-7`.
- Mỗi kiến trúc chạy 5 seed (0–4), tổng cộng 25 lượt. Dữ liệu train giống nhau ở mọi
  seed; khác biệt giữa các seed đến từ khởi tạo và thứ tự batch.

## 2. Kết quả tổng hợp

| Kiến trúc | Tham số | RMSE | Khoảng RMSE | CV | Train RMSE | Max Error | Gap | Best epoch | Chạm 2000 epoch | Thời gian (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1×8 | 25 | 18,90 ± 5,50 | 11,82–26,98 | 0,29 | 15,89 | 62,33 | 3,01 | 1972 | 5/5 | 9,2 |
| 1×32 | 97 | 5,70 ± 2,40 | 2,68–8,30 | 0,42 | 4,99 | 13,80 | 0,72 | 1954 | 5/5 | 9,5 |
| 1×64 | 193 | 4,97 ± 1,56 | 3,73–6,92 | 0,31 | 4,47 | 10,33 | 0,51 | 1894 | 4/5 | 10,6 |
| 2×32 | 1153 | 12,31 ± 2,77 | 9,18–15,93 | 0,22 | 10,04 | 51,67 | 2,27 | 1207 | 0/5 | 8,9 |
| 3×32 | 2209 | 14,92 ± 3,62 | 10,87–18,38 | 0,24 | 12,05 | 57,50 | 2,87 | 692 | 0/5 | 6,6 |

## 3. RMSE test theo từng seed ($\times10^{-3}$)

| Kiến trúc | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | Trung bình |
|---|---|---|---|---|---|---|
| 1×8 | 11,82 | 26,98 | 18,99 | 19,92 | 16,79 | 18,90 |
| 1×32 | 7,48 | 6,27 | **2,68** | 3,78 | 8,30 | 5,70 |
| 1×64 | 6,92 | 3,73 | 4,03 | 6,41 | **3,76** | 4,97 |
| 2×32 | 13,29 | 13,24 | 9,89 | 15,93 | 9,18 | 12,31 |
| 3×32 | 10,87 | 18,38 | 16,82 | 17,41 | 11,14 | 14,92 |

## 4. Phân tích

### 4.1. Độ rộng: 8 → 32 → 64 neuron

RMSE trung bình giảm mạnh từ `18,90` (1×8) xuống `5,70` (1×32) và còn `4,97` (1×64).
So với 1×8, 1×32 tốt hơn khoảng **3,3 lần**, và 1×64 tốt hơn khoảng **3,8 lần**.
Đây là hiệu ứng rõ và nhất quán: 1×32 thấp hơn 1×8 ở **5/5 seed**, 1×64 cũng thấp hơn
1×8 ở **5/5 seed**. Mạng 8 neuron không đủ năng lực biểu diễn `sin(x)`: train RMSE
trung bình vẫn tới `15,89·10⁻³`, tức mô hình **dưới khớp** chứ không chỉ kém tổng quát
hóa.

Khác biệt giữa 1×32 và 1×64 nhỏ hơn nhiều. 1×64 chỉ thấp hơn 1×32 ở **3/5 seed**
(seed 0, 1, 4), trong khi 1×32 tốt hơn ở seed 2 và 3. Chênh lệch trung bình
`0,73·10⁻³` nhỏ hơn độ lệch chuẩn của cả hai cấu hình (`2,40` và `1,56·10⁻³`), nên
chưa thể khẳng định 1×64 chắc chắn tốt hơn 1×32. Tuy vậy, 1×64 có **worst-case tốt
hơn** (RMSE xấu nhất `6,92` so với `8,30·10⁻³`), CV thấp hơn (`0,31` so với `0,42`)
và Maximum Error thấp hơn (`10,33` so với `13,80·10⁻³`). Nếu cần một cấu hình an toàn,
1×64 là lựa chọn tốt hơn; nếu ưu tiên mô hình nhỏ, 1×32 vẫn cạnh tranh.

### 4.2. Độ sâu: 2×32 và 3×32

Hai mạng nhiều lớp có số tham số lớn hơn hẳn — `1153` và `2209`, gấp **6,0** và
**11,4 lần** 1×64 — nhưng RMSE lại lớn hơn **2,48** và **3,00 lần**. Chúng cũng có
Gap lớn hơn **4,5** và **5,7 lần**, và Maximum Error lớn hơn khoảng **5,0** và
**5,6 lần**. Xét theo từng seed, cả 2×32 và 3×32 đều kém hơn 1×32 ở **5/5 seed**, nên
đây không phải khác biệt ngẫu nhiên.

Điểm đáng chú ý: train RMSE của 2×32 và 3×32 (`10,04` và `12,05·10⁻³`) cũng cao hơn
1×64 (`4,47·10⁻³`). Vì vậy đây **không phải quá khớp kinh điển** (train tốt, test
kém) mà là vấn đề **tối ưu hóa/hội tụ**: mạng sâu hơn khó huấn luyện hơn trong cùng
ngân sách epoch, early stopping dừng sớm tại một cực tiểu kém. Best epoch trung bình
của chúng chỉ `1207` và `692`, thấp hơn nhiều so với khoảng `1900` của các mạng một
lớp ẩn.

### 4.3. Độ ổn định giữa các seed

CV cao nhất ở 1×32 (`0,42`), tiếp theo là 1×64 (`0,31`) và 1×8 (`0,29`); thấp nhất ở
2×32 (`0,22`) và 3×32 (`0,24`). Tuy nhiên, CV thấp của các mạng sâu **không có nghĩa
là tốt**: chúng ổn định nhưng ổn định ở mức sai số cao. Ngược lại, 1×32 có một lần
chạy rất tốt (seed 2: `2,68·10⁻³`) và một lần kém (seed 4: `8,30·10⁻³`), kéo phương
sai lên. 1×64 có khoảng biến thiên hẹp hơn (`3,73–6,92·10⁻³`), nên thực tế ổn định
hơn về mặt worst-case dù CV không thấp nhất.

Mạng 1×8 có worst-case rất xấu (`26,98·10⁻³` ở seed 1), xác nhận rằng khi năng lực
biểu diễn không đủ, kết quả phụ thuộc mạnh vào khởi tạo.

### 4.4. Hội tụ và early stopping

Số lượt chạm giới hạn 2000 epoch: 1×8 **5/5**, 1×32 **5/5**, 1×64 **4/5**, còn 2×32
và 3×32 **0/5**. Điều này có nghĩa:

- Các mạng một lớp ẩn vẫn đang cải thiện rất chậm khi hết ngân sách epoch. Xếp hạng
  giữa 1×32 và 1×64 có thể thay đổi nếu huấn luyện lâu hơn.
- Các mạng sâu dừng sớm vì validation loss đi ngang, nhưng đi ngang ở mức cao hơn;
  tăng epoch không chắc giúp chúng vượt qua 1×64 mà cần thay đổi cách tối ưu
  (learning rate, khởi tạo, kiến trúc).

### 4.5. Gap, Maximum Error và thời gian

Gap (test RMSE − train RMSE) theo thứ tự: 1×8 `3,01`, 1×32 `0,72`, 1×64 `0,51`,
2×32 `2,27`, 3×32 `2,87·10⁻³`, tương ứng khoảng **15,9%**, **12,6%**, **10,2%**,
**18,4%** và **19,2%** RMSE test. 1×64 có Gap nhỏ nhất, cho thấy sự cân bằng tốt nhất
giữa khớp dữ liệu và tổng quát hóa.

Maximum Error luôn lớn hơn RMSE khoảng 2–4 lần, cho thấy sai số phân bố không đều mà
tập trung ở một số vùng — quan sát trên đồ thị fit cho thấy đó thường là hai đầu mút
`±π`, nơi mạng chỉ có dữ liệu một phía và phải ngoại suy. Mạng 1×64 có Maximum Error
thấp nhất (`10,33·10⁻³`), còn 1×8 và các mạng sâu đều trên `50·10⁻³`.

Thời gian trung bình: 1×8 `9,2s`, 1×32 `9,5s`, 1×64 `10,6s`, 2×32 `8,9s`,
3×32 `6,6s`. Con số này **không dùng để so sánh chi phí tính toán** vì các mạng sâu
dừng sớm hơn nhiều epoch; thời gian trên mỗi epoch mới là đại lượng phù hợp hơn, nhưng
chưa được đo riêng trong thực nghiệm này.

## 5. Trả lời RQ1

- **Độ rộng:** tăng từ 8 lên 32 neuron cải thiện rõ rệt và nhất quán (5/5 seed).
  Từ 32 lên 64 chỉ cải thiện nhẹ, chưa vững về mặt thống kê, nhưng 1×64 có worst-case,
  Max Error và Gap tốt hơn.
- **Độ sâu:** không thay thế được độ rộng. Các mạng 2×32 và 3×32 có nhiều tham số hơn
  nhưng đều kém hơn 1×64 và thậm chí kém hơn 1×32 trên mọi seed.
- **Số tham số không phải thước đo chất lượng:** 2×32 có 1153 tham số nhưng RMSE gấp
  2,48 lần mạng 193 tham số; yếu tố quyết định là khả năng tối ưu hóa và thiên lệch
  quy nạp của kiến trúc.

## 6. Hạn chế

- Chỉ có một hàm mục tiêu (`sin`) và một hiện thực dữ liệu (`data_seed` cố định).
- Chỉ 5 seed, chưa thực hiện kiểm định thống kê (paired test/Wilcoxon).
- Nhiều cấu hình chưa hội tụ tại 2000 epoch, nên so sánh 1×32 và 1×64 chưa thể kết luận
  dứt điểm.
- Chưa đo thời gian trên mỗi epoch; thời gian tổng bị nhiễu bởi early stopping.
- Kết luận chỉ áp dụng cho hàm một biến trơn; không mở rộng trực tiếp cho hàm dao động
  nhanh hoặc điểm không khả vi.

## 7. Kết luận thực hành

Với bài toán xấp xỉ `sin(x)` bằng MLP tanh trên 100 điểm:

1. Dùng **1 lớp ẩn 64 neuron** nếu cần độ chính xác và worst-case tốt.
2. **1 lớp 32 neuron** là lựa chọn nhẹ, gần tương đương về trung bình nhưng kém ổn định
   hơn.
3. **Không nên tăng độ sâu** (2×32, 3×32) cho bài toán này.
4. Nếu cần phân định 32 và 64 neuron, hãy tăng số seed, tăng ngân sách epoch và dùng
   kiểm định thống kê trên các seed ghép cặp.

## 8. Cách chạy lại

```bash
python exp1/run_exp1.py --outdir results/exp1
```

> File này là phân tích thủ công dựa trên kết quả đã lưu; khác với báo cáo tự động
> trong `exp1/run_exp1.py`.
