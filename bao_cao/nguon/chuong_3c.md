### Khung huấn luyện chung của bốn thuật toán tuyến tính {#muc-gd-chung}

#### Vòng lặp Mini-batch Gradient Descent

Bốn thuật toán Ridge Regression, Lasso Regression, Logistic Regression và Softmax Regression đều được cài đặt riêng bằng NumPy trong các lớp `RidgeRegressionGD`, `LassoRegressionGD`, `LogisticRegressionGD`, `SoftmaxRegressionGD`; mỗi lớp nằm cuối `Pipeline` sau tiền xử lý. scikit-learn chỉ dùng cho tiền xử lý (`StandardScaler`, `OneHotEncoder`, `ColumnTransformer`, `TfidfVectorizer`) và `ClipRegressor`. Quy trình chung:

1. Chuẩn bị nhãn: Ridge Regression và Lasso Regression chuẩn hóa $\tilde y=(y-\mu_y)/\sigma_y$ trên train (nếu $\sigma_y=0$ thì thay bằng $1$); Logistic Regression đổi hai lớp thành $0/1$; Softmax Regression đổi nhãn thành ma trận one-hot $Y$ kích thước $m \times 3$.
2. Khởi tạo mọi trọng số, hệ số chặn và vận tốc bằng 0, không khởi tạo ngẫu nhiên.
3. Mỗi epoch xáo trộn $m$ dòng bằng hoán vị từ `random_state = 42`, rồi duyệt từng mini-batch `batch_size = 256`; lô cuối có thể ngắn, gradient chia cho số mẫu thực của lô (hoặc tổng trọng số của lô). 807 dòng có 4 lô (256, 256, 256, 39); 105.000 văn bản có 411 lô (lô cuối 40).
4. Momentum `momentum = 0,9`: $v \leftarrow \mu v - \eta g$, $\theta \leftarrow \theta + v$; vận tốc không đặt lại giữa epoch, không đặt lại khi $\eta$ giảm và không bị co bởi Soft-thresholding.
5. Lịch learning rate: `constant` giữ nguyên $\eta$; `adaptive` bắt đầu từ `learning_rate`, chia $\eta$ cho 5 khi objective không cải thiện sau `n_iter_no_change = 5` epoch nếu $\eta/5 > 10^{-6}$ rồi đặt lại bộ đếm, ngược lại dừng; `invscaling` với $\eta_t=\eta_0/(t+1)^p$ ($p$ là `power_t`) có trong mã nhưng không mô hình chốt nào dùng. Cả sáu mô hình có `early_stopping = False`, không tách holdout.
6. Cuối mỗi epoch tính objective trên toàn tập train (không bật `early_stopping`); epoch cải thiện khi objective nhỏ hơn giá trị tốt nhất trước đó quá `tol`. Nếu 5 epoch liên tiếp không cải thiện thì lịch `adaptive` giảm $\eta$ hoặc điều kiện dừng kích hoạt; objective không hữu hạn hoặc lớn hơn $10^{12}$ gắn cờ phân kỳ.
7. Do `early_stopping = False` và không phân kỳ, mô hình giữ trọng số epoch cuối, không lấy lại trọng số ở `best_epoch_` dù chỉ số này được ghi: Ridge mốc 7/14/30 chạy 93/93/43 epoch (tốt nhất 88/88/38), Logistic 103 (63), Softmax 89 (54), Lasso 37 (32). Ridge và Lasso đổi hệ số về thang gốc: $w_j \leftarrow w_j\sigma_y$, $b \leftarrow b\sigma_y+\mu_y$.
8. Soft-thresholding: Lasso Regression áp $S_{\eta\alpha}(u)=\operatorname{sign}(u)\max(|u|-\eta\alpha,0)$ với $\tau=\eta\alpha$ lên từng hệ số sau Momentum; Logistic Regression và Softmax Regression chỉ chạy bước này khi `l1_ratio` (gọi là $r$) lớn hơn 0 với $\tau=\eta\alpha r$, nhưng cả hai mô hình chốt có `l1_ratio = 0`. Hệ số chặn không bị phạt và không qua Soft-thresholding.

@bang-khac-biet-tuyen-tinh tóm tắt những điểm khác nhau giữa bốn thuật toán.

Bảng: Những điểm khác nhau giữa bốn thuật toán tuyến tính {#bang-khac-biet-tuyen-tinh cot=2.4,2.5,2.6,3.4,2.1,1.0}

| Thuật toán | Đầu ra | Hàm mất mát | Phạt | Lịch learning rate | `tol` |
|---|---|---|---|---|---|
| Ridge Regression | $\hat y=x^\top w+b$ (số phòng, thang gốc) | $\frac{1}{2m}\sum_i e_i^2$ trên nhãn đã chuẩn hóa | L2: $\frac{\alpha}{2}\|w\|_2^2$, $\alpha=0{,}03$ (k7, k14) hoặc $0{,}1$ (k30) | `constant`, $\eta=0{,}01$ | `1e-5` |
| Lasso Regression | $\hat y=x^\top w+b$ rồi cắt về $[1;5]$ (số sao) | $\frac{1}{2m}\sum_i e_i^2$ trên nhãn đã chuẩn hóa | L1: $\alpha\|w\|_1$, $\alpha=10^{-6}$, Soft-thresholding $\tau=\eta\alpha$ | `constant`, $\eta=0{,}1$ | `1e-3` |
| Logistic Regression | $p=\sigma(x^\top w+b)$ (xác suất khẩn) | Cross-entropy nhị phân có trọng số, chia cho $\sum s_i$; $s_i=1$ | L2: $\frac{\alpha}{2}\|w\|_2^2$, $\alpha=10^{-5}$ ($r=0$) | `adaptive`, $\eta$ bắt đầu $0{,}5$ | `1e-4` |
| Softmax Regression | $P=\operatorname{softmax}(xW+b)$ (3 xác suất lớp) | Cross-entropy ba lớp có trọng số, chia cho $\sum s_i$; $s_i$ cân bằng lớp | L2: $\frac{\alpha}{2}\|W\|_2^2$, $\alpha=10^{-5}$ ($r=0$) | `adaptive`, $\eta$ bắt đầu $0{,}5$ | `1e-4` |

Diễn biến hàm mục tiêu trên tập train theo epoch của bốn mô hình được trình bày ở @hinh-duong-cong.

![Hàm mục tiêu theo epoch và các lần giảm learning rate của bốn mô hình tuyến tính](hinh/duong_cong_huan_luyen.png){#hinh-duong-cong rong=16}

Trong @hinh-duong-cong, bốn khung lần lượt là Ridge Regression mốc 7 ngày (learning rate không đổi, 93 epoch), Logistic Regression (8 lần giảm, 103 epoch), Softmax Regression (8 lần giảm, 89 epoch), Lasso Regression (không đổi, 37 epoch). Đường xanh là objective trên train; vạch đứt xám là epoch giảm $\eta$; vạch liền sẫm có chấm tròn là epoch cuối. Ridge mốc 7 giảm 0,2632 → 0,0310; Lasso giảm 0,2075 → 0,1364, hai khung này không có vạch giảm. Logistic giảm 0,2386 → 0,1469 và Softmax giảm 0,6436 → 0,4541; hai khung này có tám vạch giảm $\eta$ trong nửa sau (đúng các epoch ghi ở mục Quá trình học của từng mô hình). Bốn khung khác thang trục, đọc theo xu hướng riêng.

### Dự báo số phòng có khách với Ridge Regression {#muc-ridge}

#### Bài toán và dữ liệu vào

Ba bài toán dự báo phòng (`du_bao_phong_k7`, `du_bao_phong_k14`, `du_bao_phong_k30`) dùng ba mô hình Ridge Regression riêng để dự đoán `occupied_rooms` cho cặp (khách sạn, đêm) từ ảnh chụp tại mốc $k$ ngày trước đêm đó, $k \in \{7; 14; 30\}$. Tập train 807 dòng, validation 362 dòng (hai khách sạn nhân 181 đêm, 01/09/2016–28/02/2017); đêm trước 01/09/2016 thuộc train. Bảng theo đêm dựng từ dữ liệu gốc chưa bỏ trùng; mỗi đơn có `total_nights > 0` tách thành một dòng mỗi đêm, `occupied_rooms` là số dòng đêm có `is_canceled = 0`. 21 đêm bất thường City Hotel 15/07–04/08/2015 bị loại. @bang-bang-dem-ridge có 22 cột.

Bảng: Các cột của bảng theo đêm dùng cho ba mô hình Ridge Regression {#bang-bang-dem-ridge cot=2.2,1,5.5}

| Nhóm cột | Số cột | Nội dung |
|---|---:|---|
| Khóa | 2 | `hotel`, `night` |
| Nhãn | 1 | `occupied_rooms` = số phòng có khách trong đêm |
| Đặt trước tại mốc | 7 | `otb_7`, `otb_14`, `otb_21`, `otb_28`, `otb_30`, `otb_37`, `otb_44` |
| Hủy dự kiến tại mốc | 7 | `exp_cancel_7`, `exp_cancel_14`, `exp_cancel_21`, `exp_cancel_28`, `exp_cancel_30`, `exp_cancel_37`, `exp_cancel_44` |
| Lịch | 4 | `day_of_week`, `is_weekend`, `month`, `year` |
| Chia tập | 1 | `split` |
| Tổng | 22 | |

`otb_k` và `exp_cancel_k` tính cho đêm $d$, mốc $t=d-k$. Đơn sau khi tách đêm vào `otb_k` nếu `booking_date <= t` và không thỏa `reservation_status == "Canceled"` cùng `reservation_status_date < t`; dấu nhỏ hơn nghiêm ngặt nên đơn hủy đúng ngày $t$ vẫn được tính, còn `No-Show` không bị loại vì chỉ kiểm tra `"Canceled"`. `exp_cancel_k` cộng $p_{\text{hủy}}$ của các đơn trong `otb_k` có `arrival_date > t`, với $p_{\text{hủy}}$ là xác suất đã hiệu chỉnh của mô hình xác suất hủy gắn với dòng đơn gốc. Đơn `total_nights = 0` bị loại trước khi tách đêm.

Trục thời gian và hai quy tắc đếm được minh họa ở @hinh-moc-thoi-gian.

![Trục thời gian và cách đếm otb_k, exp_cancel_k cho đêm d, mốc t = d − k](hinh/moc_thoi_gian.png){#hinh-moc-thoi-gian rong=16}

@hinh-moc-thoi-gian lấy ví dụ đêm $d$ = 10/07/2016, $k=7$, mốc $t$ = 03/07/2016; trục ghi ngày đặt, mốc $t$, đêm $d$. Năm thanh minh họa đủ năm trường hợp: đặt trước mốc, chưa hủy, đến sau mốc (vào cả `otb_7` và `exp_cancel_7`); hủy trước mốc (không đếm); hủy đúng ngày mốc (đếm cả hai); đã đến trước mốc (chỉ `otb_7`); đặt sau mốc (không đếm). Tổng ví dụ 3 đơn giữ, 0,85 hủy kỳ vọng (giả định, không phải số liệu train/validation). Hai ô quy tắc nhắc điều kiện loại `"Canceled"` có ngày trạng thái nhỏ hơn $t$ và điều kiện đến sau $t$.

#### Tiền xử lý đặc trưng

`night_preprocessor(k)` là `ColumnTransformer` fit trên train: `StandardScaler` cho 6 cột số [`otb_k`, `otb_{k+7}`, `otb_{k+14}`, `exp_cancel_k`, `is_weekend`, `year`] và `OneHotEncoder(handle_unknown="ignore")` cho [`hotel`, `day_of_week`, `month`]. Không có thêm phép cắt ngoại lệ nào. Đầu ra gồm 27 đặc trưng: 6 cột số chuẩn hóa và 21 cột One-hot Encoding (2 khách sạn, 7 thứ, 12 tháng), tóm tắt ở @bang-dac-trung-ridge.

Bảng: Các nhóm đặc trưng sau `night_preprocessor(k)` của mô hình Ridge Regression {#bang-dac-trung-ridge cot=2.0,2.1,3.3,1.0}

| Nhóm | Cột vào | Phép biến đổi | Đặc trưng ra |
|---|---|---|---:|
| Số theo thời gian và lịch (`num`) | 6 cột: `otb_k`, `otb_{k+7}`, `otb_{k+14}`, `exp_cancel_k`, `is_weekend`, `year` | `StandardScaler`, fit trên train | 6 |
| Khách sạn (`hotel`) | 1 cột phân loại: `City Hotel`, `Resort Hotel` | `OneHotEncoder`, `handle_unknown = "ignore"` | 2 |
| Thứ trong tuần (`day_of_week`) | 1 cột phân loại: `Friday`, `Monday`, `Saturday`, `Sunday`, `Thursday`, `Tuesday`, `Wednesday` | `OneHotEncoder`, `handle_unknown = "ignore"` | 7 |
| Tháng (`month`) | 1 cột phân loại: 12 tháng từ `April` đến `September` theo thứ tự chữ cái trong bộ mã hóa | `OneHotEncoder`, `handle_unknown = "ignore"` | 12 |
| Tổng cộng | 9 cột | | 27 |

Do `StandardScaler` fit trên train, một đơn vị cột số sau chuẩn hóa ứng với một độ lệch chuẩn trên train: `otb_7` 58,1950 phòng (k7), `otb_14` 60,3628 (k14), `otb_30` 63,0349 (k30); trung bình tương ứng 143,2416; 135,6394; 124,1933.

#### Cấu trúc mô hình

Mỗi mô hình là Ridge Regression [5] với một vectơ hệ số $w$ dài 27 và một hệ số chặn $b$. Với nhãn đã chuẩn hóa $\tilde y$, hàm mục tiêu là:

$$J(w,b)=\frac{1}{2m}\sum_{i=1}^{m}\left(\hat y_i-\tilde y_i\right)^2+\frac{\alpha}{2}\|w\|_2^2, \qquad \hat y_i=x_i^\top w+b,$$

trong đó $e_i=\hat y_i-\tilde y_i$. Gradient theo hệ số và hệ số chặn là:

$$\nabla_w J=\frac{1}{m}X^\top e+\alpha w, \qquad \frac{\partial J}{\partial b}=\frac{1}{m}\sum_{i=1}^{m} e_i.$$

Hệ số chặn không bị phạt. Sau khi huấn luyện, mô hình quy đổi $w_j \leftarrow w_j\sigma_y$ và $b \leftarrow b\sigma_y+\mu_y$ để dự báo trong đơn vị phòng. `alpha = 0,03` cho mốc 7 và 14 ngày, `alpha = 0,1` cho mốc 30 ngày. Đầu ra là số thực, không bị cắt theo sức chứa.

#### Quá trình học

Cả ba mô hình có nhãn `occupied_rooms` trên train trung bình 153,5143, độ lệch chuẩn 52,6666, học trên nhãn chuẩn hóa với 27 đặc trưng; mỗi epoch có 4 mini-batch (lô cuối 39). Cấu hình: `learning_rate = 0,01`, lịch `constant`, `momentum = 0,9`, `tol = 1e-5`, `n_iter_no_change = 5`, `epochs = 1000`, `early_stopping = False`. Mốc 7 chạy 93 epoch (tốt nhất 88), objective 0,2632 → 0,0310; mốc 14: 93 (88), 0,2703 → 0,0449; mốc 30: 43 (38), 0,2976 → 0,0913. Trọng số giữ là epoch cuối; khung Ridge mốc 7 của @hinh-duong-cong cho thấy objective giảm rồi phẳng.

#### Lựa chọn siêu tham số

Mỗi mốc thử 6 cấu hình (mốc 7, 14) hoặc 5 cấu hình (mốc 30) bằng cách thay một tham số so với cấu hình chốt; `dummy` dự đoán trung vị có MAE validation 40,4178 phòng cho cả ba mốc. @bang-cau-hinh-ridge ghi MAE train/validation từ `models/runs/`; `batch_size`, `momentum`, `shuffle`, `early_stopping`, `epochs`, `n_iter_no_change`, `power_t` và lịch `constant` giữ cố định.

Bảng: Các cấu hình Ridge Regression đã thử cho ba mốc (chỉ số chính: MAE) {#bang-cau-hinh-ridge cot=0.8,4.4,1.4,1.5}

| Mốc | Cấu hình (khác cấu hình chốt) | MAE train (phòng) | MAE validation (phòng) |
|---|---|---:|---:|
| k = 7 | Cấu hình chốt: `alpha = 0,03` | 8,1548 | **7,5915** |
| k = 7 | Đổi `learning_rate = 0,001` | 8,4961 | 7,7520 |
| k = 7 | Đổi `alpha = 0,0001` | 7,4712 | 8,1302 |
| k = 7 | Đổi `alpha = 0,001` | 7,4782 | 8,0862 |
| k = 7 | Đổi `alpha = 0,01` | 7,8860 | 8,2871 |
| k = 7 | Đổi `alpha = 0,1` | 9,0126 | 7,8941 |
| k = 14 | Cấu hình chốt: `alpha = 0,03` | 10,1756 | **9,9171** |
| k = 14 | Đổi `learning_rate = 0,001` | 10,4628 | 9,9758 |
| k = 14 | Đổi `alpha = 0,0001` | 9,6998 | 11,0918 |
| k = 14 | Đổi `alpha = 0,001` | 9,7071 | 11,0312 |
| k = 14 | Đổi `alpha = 0,01` | 9,9399 | 10,8071 |
| k = 14 | Đổi `alpha = 0,1` | 10,9326 | 10,1948 |
| k = 30 | Cấu hình chốt: `alpha = 0,1` | 14,3954 | **14,3926** |
| k = 30 | Đổi `learning_rate = 0,001` | 14,6615 | 14,6762 |
| k = 30 | Đổi `alpha = 0,0001` | 13,2229 | 16,2651 |
| k = 30 | Đổi `alpha = 0,001` | 13,2317 | 16,2079 |
| k = 30 | Đổi `alpha = 0,01` | 13,3349 | 15,7276 |

Trong các cấu hình đã thử, cấu hình chốt có MAE validation thấp nhất cả ba mốc; ở cả ba mốc, `alpha = 0,0001` giảm MAE train nhưng tăng MAE validation (k7 7,5915 → 8,1302; k14 9,9171 → 11,0918; k30 14,3926 → 16,2651), còn `learning_rate = 0,001` tăng MAE cả hai tập.

#### Mô hình thu được

Ba mô hình có đủ 27 hệ số khác 0; hệ số chặn 153,1427 (k7), 153,1218 (k14), 153,5084 (k30); trị tuyệt đối lớn nhất 31,7003 / 32,6364 / 21,3881; chuẩn L2 38,5290 / 41,1391 / 32,9589. @bang-he-so-ridge liệt kê đủ 27 hệ số, đọc từ `.pkl`.

Bốn cột thời gian đổi theo mốc: k7 dùng `otb_7`, `otb_14`, `otb_21`, `exp_cancel_7`; k14 dùng `otb_14`, `otb_21`, `otb_28`, `exp_cancel_14`; k30 dùng `otb_30`, `otb_37`, `otb_44`, `exp_cancel_30`. Bốn hàng đầu bảng ghi ký hiệu chung theo $k$.

Bảng: Hệ số của ba mô hình Ridge Regression (đơn vị phòng; biến số tính cho một độ lệch chuẩn) {#bang-he-so-ridge cot=4.6,1.3,1.3,1.3}

| Đặc trưng | k = 7 | k = 14 | k = 30 |
|---|---:|---:|---:|
| `otb_k` | 31,7003 | 32,6364 | 21,3881 |
| `otb_{k+7}` | 14,5276 | 11,9191 | 14,8437 |
| `otb_{k+14}` | 2,9467 | 2,3003 | 7,5341 |
| `exp_cancel_k` | −1,8465 | −1,1795 | −0,0997 |
| `is_weekend` | −1,2426 | −1,6460 | −1,6111 |
| `year` | 0,8510 | 0,7648 | 1,3802 |
| `hotel_City Hotel` | 0,7214 | 2,6411 | 4,6058 |
| `hotel_Resort Hotel` | −0,9465 | −2,9227 | −4,5383 |
| `day_of_week_Friday` | −2,2804 | −1,8530 | −0,9492 |
| `day_of_week_Monday` | −0,8759 | −1,3559 | −1,3940 |
| `day_of_week_Saturday` | 1,6758 | 2,1157 | 2,2950 |
| `day_of_week_Sunday` | −2,3009 | −2,9390 | −3,0031 |
| `day_of_week_Thursday` | −0,4230 | −0,1894 | −0,0583 |
| `day_of_week_Tuesday` | 1,8265 | 1,4466 | 1,7533 |
| `day_of_week_Wednesday` | 2,1527 | 2,4935 | 1,4237 |
| `month_April` | 1,2791 | 1,1873 | 0,8656 |
| `month_August` | 4,9075 | 4,8453 | 1,3789 |
| `month_December` | −8,4492 | −10,9854 | −9,0967 |
| `month_February` | 1,8159 | 3,1062 | 1,8929 |
| `month_January` | −6,5380 | −9,1542 | −7,8799 |
| `month_July` | 0,2081 | 0,1328 | −0,1160 |
| `month_June` | −0,1949 | 0,1798 | −0,2391 |
| `month_March` | 3,4810 | 5,3834 | 6,1200 |
| `month_May` | 0,7702 | 1,4071 | 1,1137 |
| `month_November` | −6,0567 | −9,0420 | −5,3442 |
| `month_October` | 3,4598 | 5,5868 | 5,9332 |
| `month_September` | 5,0921 | 7,0712 | 5,4389 |
| Hệ số chặn (`intercept_`) | 153,1427 | 153,1218 | 153,5084 |

Đọc @bang-he-so-ridge: sáu cột số đã qua `StandardScaler`, nên hệ số là thay đổi dự báo (phòng) khi cột đó tăng một độ lệch chuẩn trên train, các cột khác giữ nguyên. Ví dụ ở k7, `otb_7` có độ lệch chuẩn 58,1950, hệ số 31,7003, tức mỗi phòng giữ thêm ứng với $31{,}7003/58{,}1950=0{,}5447$ phòng dự báo. One-hot Encoding không bỏ mức nào: hệ số là đóng góp của mức khi bật, còn chênh dự báo giữa hai mức là hiệu hai hệ số. Ví dụ `hotel_Resort Hotel` sang `hotel_City Hotel`: k7 chênh $0{,}7214-(-0{,}9465)=1{,}6679$ phòng; k14 là $2{,}6411-(-2{,}9227)=5{,}5638$; k30 là $9{,}1442$. Không đọc riêng hệ số One-hot như chênh với mức chuẩn vì không mức nào bị bỏ.

![Hệ số của ba mô hình Ridge Regression theo nhóm đặc trưng](hinh/he_so_ridge.png){#hinh-he-so-ridge rong=16}

@hinh-he-so-ridge vẽ ba thanh cho mỗi đặc trưng (xanh dương k7, cam k14, xanh lá k30) theo trục hệ số phòng cho một độ lệch chuẩn; đường đứt ngang chia bốn nhóm: phòng giữ tại ba mốc, hủy dự kiến, lịch, khách sạn. Nhóm phòng giữ nổi bật: `otb_k` 31,70 / 32,64 / 21,39 phòng; `otb_{k+7}` 14,53 / 11,92 / 14,84; `otb_{k+14}` 2,95 / 2,30 / 7,53. Trong nhóm lịch, tháng 12, 1, 11 âm mạnh, tháng 3, 8, 9, 10 dương; khách sạn đối xứng, lớn dần theo mốc (City 0,72 / 2,64 / 4,61; Resort $-0{,}95$ / $-2{,}92$ / $-4{,}54$). Do các cột thời gian tương quan, không đọc một hệ số riêng như hiệu ứng nhân quả.

#### Hậu xử lý và cách dùng kết quả

Sức chứa $C$ là phân vị 99% của `occupied_rooms` trên train theo khách sạn: City Hotel 225,0, Resort Hotel 184,0. Biên an toàn $B$ là phân vị 90% phần dự báo thiếu dương trên validation, $s_i=\max(y_i-\hat y_i,0)$ chỉ trên đêm $y_i>\hat y_i$: 18,7796 phòng cho k7 (206/362 đêm đoán thiếu), 23,6652 cho k14 (205/362), 35,9356 cho k30 (192/362). Đây không phải MAE; MAE chỉ dùng chấm và chọn cấu hình. Số đơn nhận thêm tính bằng `free_rooms` $= C-\text{forecast}$ và `can_accept` $=\max(0,\lfloor C-\text{forecast}-B\rfloor)$, không cắt `forecast` theo $C$ trước khi trừ. @bang-tom-tat-ridge tóm tắt ba mô hình.

Bảng: Tóm tắt ba mô hình Ridge Regression đã chốt {#bang-tom-tat-ridge cot=0.9,1.4,1.7,1.2,1.2,1.4}

| Mốc k | `alpha` | Epoch (tốt nhất) | MAE train (phòng) | MAE validation (phòng) | Biên B (phòng) |
|---|---:|---:|---:|---:|---:|
| k = 7 | 0,03 | 93 (88) | 8,1548 | 7,5915 | 18,7796 |
| k = 14 | 0,03 | 93 (88) | 10,1756 | 9,9171 | 23,6652 |
| k = 30 | 0,1 | 43 (38) | 14,3954 | 14,3926 | 35,9356 |

Chọn mô hình theo khoảng cách: với đêm cách ngày đánh giá $h$ ngày, `horizon_model(h)` lấy $k$ lớn nhất trong $\{7; 14; 30\}$ mà $k \le h$, nếu không có ($h<7$) dùng $k=7$: trong 30 đêm tới, $h=1..13$ dùng k7, $h=14..29$ dùng k14, $h=30$ dùng k30. Lúc huấn luyện, đêm $d$ dùng mốc $t=d-k$: loại đơn `Canceled` có ngày trạng thái nhỏ hơn $t$, còn `exp_cancel_k` loại thêm đơn đã đến tại $t$. Trong ứng dụng, `upcoming_night_features` chỉ nhận lô đơn còn hiệu lực hôm nay `today` và dựng 30 đêm tới: `hold_0`, `hold_7`, `hold_14` đếm đơn có `booking_date <= today - lag` cho độ trễ 0, 7, 14; `exp_cancel` cộng $p_{\text{hủy}}$ của đơn có `booking_date <= today` và `arrival_date > today`. Khi chạy mô hình, `hold_0`→`otb_k`, `hold_7`→`otb_{k+7}`, `hold_14`→`otb_{k+14}`, `exp_cancel`→`exp_cancel_k`. Phép xấp xỉ: ứng dụng không dựng lại được đơn đã hủy giữa `today - lag` và `today` (CSV chỉ có đơn còn hiệu lực hôm nay), và các cột `hold` lùi so với `today` chứ không lùi so với đêm $d$.

Toàn bộ luồng ba mô hình Ridge Regression tới số đơn nhận thêm được tóm tắt ở @hinh-ridge.

![Luồng xử lý của ba mô hình Ridge Regression tới số đơn nhận thêm](hinh/ridge_du_bao.png){#hinh-ridge rong=16}

@hinh-ridge đi từ bảng theo đêm 807 train / 362 validation, chuẩn hóa 6 cột số và 21 cột One-hot thành 27 đặc trưng, tách ba nhánh k7 ($h=1..13$), k14 ($h=14..29$), k30 ($h=30$). Mỗi nhánh ghi `alpha`, số epoch, MAE validation, biên $B$: k7 (0,03; 93; 7,5915; 18,78), k14 (0,03; 93; 9,9171; 23,67), k30 (0,1; 43; 14,3926; 35,94). Ba nhánh gộp qua sức chứa $C$ (225,0 và 184,0) và biên $B$, ra số phòng nhận thêm $\max(0,\lfloor C-\text{dự báo}-B\rfloor)$ cho 30 đêm tới; chú thích nhắc dùng k7 khi $h<7$. Chi tiết đánh giá ở @muc-ket-qua.

### Nhận diện đánh giá khẩn với Logistic Regression {#muc-logistic}

#### Bài toán và dữ liệu vào

Bài toán nhận diện đánh giá khẩn (`review_khan`) phân loại nhị phân từng đánh giá: `urgent = 1` nếu `Rating <= 2`, ngược lại là `0`. Tập train 105.000 đánh giá (khẩn 13,41%), validation 22.500 đánh giá (khẩn 3.016, 13,40%). Thứ tự lớp là `classes_ = [0, 1]`, lớp 1 là lớp khẩn; chỉ số chính là PR-AUC trên validation. Đầu vào chỉ là văn bản `Review` sau `normalize_text`, không dùng đặc trưng từ điển.

#### Tiền xử lý đặc trưng

`normalize_text` hạ chữ thường, đưa nháy cong về thẳng, sửa các dạng phủ định bị lỗi mã hóa hoặc viết dính (`didn__ç_é_`, `didnt`, `didn't` → `did not`/`not`), bỏ ký tự rác, gom khoảng trắng. `TfidfVectorizer` dùng `max_features = 10.000`, `min_df = 2`, `ngram_range = (1, 2)`, `sublinear_tf = True`, không truyền `stop_words` nên `not`, `no` không bị loại. Tần suất co log $1+\ln(c_{it})$ khi $c_{it}>0$, IDF làm trơn $\ln((1+N)/(1+\text{df}_t))+1$, chuẩn hóa L2 từng hàng; kết quả là ma trận thưa 105.000 × 10.000 (10.000 từ đơn và cặp từ), `idf_` từ 1,0327 đến 7,4497.

#### Cấu trúc mô hình

Logistic Regression [7] tính điểm tuyến tính $z=x^\top w+b$ rồi xác suất $p=\sigma(\operatorname{clip}(z,-35,35))$ với $\sigma(z)=1/(1+e^{-z})$. Hàm mất mát là Cross-entropy nhị phân có trọng số, lấy trung bình theo tổng trọng số $S=\sum_i s_i$ và cắt xác suất vào $[10^{-15}; 1-10^{-15}]$ trước khi lấy logarithm:

$$\ell_i=-y_i\ln\tilde p_i-(1-y_i)\ln(1-\tilde p_i), \qquad J=\frac{1}{S}\sum_i s_i\ell_i+\alpha\left[\frac{1-r}{2}\|w\|_2^2+r\|w\|_1\right].$$

Mô hình chốt có `class_weight = None` nên $s_i=1$ và $S=m$, `l1_ratio = 0` nên chỉ còn phạt L2 với $\alpha = 10^{-5}$; hệ số chặn không bị phạt. Gradient lô là $dw=\frac{1}{S}X^\top E+\alpha(1-r)w$ và $db=\frac{1}{S}\sum_i E_i$ với $E_i=s_i(p_i-y_i)$. Mô hình có 10.000 hệ số và một hệ số chặn; đầu ra `predict_proba` là $[1-p, p]$.

#### Quá trình học

Với nhãn 0/1, mô hình khởi tạo 0, duyệt 411 mini-batch mỗi epoch (lô cuối 40), Momentum 0,9. Lịch `adaptive` bắt đầu `learning_rate = 0,5`; do objective không cải thiện quá `tol = 1e-4` trong 5 epoch, $\eta$ được chia cho 5 tại epoch 62, 69, 74, 79, 84, 89, 94, 99, còn $0{,}1$; $0{,}02$; $0{,}004$; $0{,}0008$; $0{,}00016$; $3{,}2\cdot10^{-5}$; $6{,}4\cdot10^{-6}$; $1{,}28\cdot10^{-6}$. Dừng ở epoch 103 vì $\eta/5 \le 10^{-6}$ (`best_epoch_` 63, `epochs` 200, `converged = true`). Objective train 0,2386 → 0,1469; trọng số giữ là epoch cuối; đường và các mốc giảm ở khung Logistic Regression của @hinh-duong-cong.

#### Lựa chọn siêu tham số

`models/runs/review_khan/` có 9 lần chạy Logistic Regression gồm 7 cấu hình riêng biệt (hai cấu hình `balanced` và `balanced` kèm `alpha = 0,0001` chạy lặp, kết quả trùng) cùng `dummy` có PR-AUC validation 0,1340. @bang-cau-hinh-logistic liệt kê các cấu hình; TF-IDF (`max_features = 10.000`, `min_df = 2`, `ngram_max = 2`, `sublinear_tf = True`), `batch_size = 256`, `momentum = 0,9`, lịch `adaptive`, `epochs = 200`, `n_iter_no_change = 5`, `tol = 0,0001`, `l1_ratio = 0` giữ cố định.

Bảng: Các cấu hình Logistic Regression đã thử (chỉ số chính: PR-AUC) {#bang-cau-hinh-logistic cot=5.2,1.3,1.5}

| Cấu hình (khác cấu hình chốt) | PR-AUC train | PR-AUC validation |
|---|---:|---:|
| Cấu hình chốt: `learning_rate = 0,5`, `alpha = 1e-5`, `class_weight = None` | 0,9033 | **0,8698** |
| Đổi `class_weight = "balanced"` | 0,9018 | 0,8674 |
| `class_weight = "balanced"`, `alpha = 0,0001` | 0,8604 | 0,8478 |
| `class_weight = "balanced"`, `alpha = 0,0001`, `learning_rate = 0,001` | 0,7615 | 0,7589 |
| `class_weight = "balanced"`, `alpha = 0,0001`, `learning_rate = 0,01` | 0,8484 | 0,8393 |
| `class_weight = "balanced"`, `alpha = 0,0001`, `learning_rate = 0,1` | 0,8582 | 0,8465 |
| `class_weight = "balanced"`, `alpha = 0,001` | 0,7874 | 0,7834 |

Ở cùng `alpha` và `learning_rate`, không dùng `class_weight = "balanced"` có PR-AUC validation nhỉnh hơn `"balanced"` (0,8698 so với 0,8674). Cấu hình chốt có PR-AUC validation cao nhất trong 7 cấu hình đã thử; không khẳng định các giá trị cố định tốt nhất ngoài phạm vi đã thử.

#### Mô hình thu được

File `.pkl` có 10.000 hệ số và không hệ số nào bằng đúng 0; hệ số chặn là −1,9304. Hệ số có trị tuyệt đối lớn nhất là −8,8042 (từ `great`), chuẩn L2 của vectơ hệ số là 67,1278. @bang-tu-khoa-logistic liệt kê 15 từ có hệ số dương lớn nhất và 15 từ có hệ số âm nhất; cột dương đẩy về lớp khẩn, cột âm đẩy về lớp không khẩn.

Bảng: Mười lăm từ có hệ số dương và âm lớn nhất của mô hình đánh giá khẩn {#bang-tu-khoa-logistic cot=0.8,4.5,4.5}

| Hạng | Từ (hệ số dương, nghiêng lớp khẩn) | Từ (hệ số âm, nghiêng lớp không khẩn) |
|---:|---|---|
| 1 | `not` 6,6099 | `great` −8,8042 |
| 2 | `dirty` 6,3828 | `comfortable` −6,4032 |
| 3 | `rude` 5,8398 | `excellent` −5,9834 |
| 4 | `no` 5,5366 | `wonderful` −5,0761 |
| 5 | `terrible` 5,3950 | `perfect` −5,0296 |
| 6 | `worst` 5,3457 | `clean` −4,7656 |
| 7 | `not stay` 5,2463 | `loved` −4,5262 |
| 8 | `poor` 5,0756 | `nice` −4,4230 |
| 9 | `never` 4,8281 | `friendly` −4,4078 |
| 10 | `not recommend` 4,5806 | `amazing` −4,3204 |
| 11 | `horrible` 4,3332 | `spacious` −3,9466 |
| 12 | `filthy` 4,2350 | `bit` −3,8043 |
| 13 | `only good` 3,7779 | `clean and` −3,6440 |
| 14 | `will never` 3,7362 | `quiet` −3,6397 |
| 15 | `bad` 3,7074 | `was great` −3,6210 |

Cách đọc hệ số Logistic: mỗi $w_j$ cộng vào logit $z=x^\top w+b$ một lượng $w_jx_j$, với $x_j$ là trọng số TF-IDF đã chuẩn hóa L2 chứ không phải số lần xuất hiện thô. Không đọc $w_j$ như mức tăng xác suất mỗi lần từ xuất hiện; dấu cho biết chiều đẩy, còn so sánh hai từ cần tính cả $x_j$. Ví dụ `great` (−8,8042) làm logit giảm 8,8042 mỗi đơn vị TF-IDF; `not` (+6,6099) và `not stay` (+5,2463) nghiêng ngược lại. Từ dừng giữ cả `not`, `no`, `never`. Hệ số chặn −1,9304 là logit khi mọi đặc trưng bằng 0; đây là mô tả mô hình đã fit, không phải danh sách cảm xúc thủ công.

@hinh-tu-khoa biểu diễn trực quan 15 hệ số dương và 15 hệ số âm lớn nhất.

![Các từ có hệ số lớn nhất của mô hình đánh giá khẩn](hinh/tu_khoa_logistic.png){#hinh-tu-khoa rong=16}

@hinh-tu-khoa xếp 15 thanh dương màu cam đỏ ở nửa trên (từ `not` 6,61 đến `bad` 3,71) và 15 thanh âm màu xanh ở nửa dưới (từ `was great` −3,62 đến `great` −8,80) theo trục hệ số Logistic; đường thẳng đứng tại 0 ngăn hai phía. Thanh càng lệch phải càng nghiêng lớp khẩn, càng lệch trái càng nghiêng lớp không khẩn; chú giải ghi rõ màu cam đỏ là hệ số dương, màu xanh là hệ số âm.

#### Hậu xử lý và cách dùng kết quả

Logistic Regression trả xác suất $p_{\text{khẩn}}$; bước chốt chọn ngưỡng vận hành trên validation để đạt recall lớp khẩn 0,90: lấy xác suất của các đánh giá khẩn thật, sắp giảm dần, lấy vị trí $\lceil 0,90\,n_{\text{khẩn}}\rceil$ đếm từ 1. Ngưỡng lưu trong JSON là 0,20158449721508073 (khoảng 0,2016); tại đây trên validation: recall 0,9002, precision 0,6722, 17,95% bị gắn cờ; đây là ngưỡng lớn nhất mà recall vẫn đạt ít nhất 0,90. Ứng dụng lọc bằng ngưỡng này; `predict` mặc định dùng 0,5. Không hiệu chỉnh xác suất, không dùng trọng số lớp (`s_i = 1`); chi tiết theo lớp ở @muc-ket-qua.

Luồng xử lý đầy đủ từ đánh giá đến nhãn khẩn được tóm tắt ở @hinh-logistic.

![Luồng xử lý của mô hình đánh giá khẩn](hinh/logistic_khan.png){#hinh-logistic rong=16}

@hinh-logistic đi từ dữ liệu 105.000 train và 22.500 validation (lớp khẩn 13,41%), qua chuẩn hóa văn bản và TF-IDF 10.000 từ đơn/cặp từ (tần suất tối thiểu 2, co log, L2) vào Logistic Regression phạt L2 $\alpha=10^{-5}$, learning rate thích ứng 0,5, 103 epoch. Xác suất khẩn vào hình thoi ngưỡng 0,2016 (mục tiêu recall 0,90): nhánh "Có" cho "Cần phản hồi gấp" (validation recall 0,9002, precision 0,6722, cờ 17,95%), nhánh "Không" cho "Đánh giá bình thường".

### Phân loại cảm xúc với Softmax Regression {#muc-softmax}

#### Bài toán và dữ liệu vào

Bài toán phân loại cảm xúc (`cam_xuc`) gán mỗi đánh giá vào ba lớp theo `Rating`: `Tieu_cuc` nếu `Rating <= 2`, `Trung_lap` nếu `Rating = 3`, `Tich_cuc` nếu `Rating >= 4`. Tập train 105.000 đánh giá: `Tich_cuc` 73,11%, `Tieu_cuc` 13,41%, `Trung_lap` 13,49%; validation 22.500: `Tich_cuc` 73,11%, `Tieu_cuc` 13,40%, `Trung_lap` 13,48%. Thứ tự lớp nội bộ do `np.unique` sắp chữ cái là `classes_ = ['Tich_cuc', 'Tieu_cuc', 'Trung_lap']` (cột 0, 1, 2); nhóm hiển thị theo thứ tự "Tiêu cực, Trung lập, Tích cực" (`Tieu_cuc`, `Trung_lap`, `Tich_cuc`). Chỉ số chính là macro-F1 validation.

#### Tiền xử lý đặc trưng

Mô hình dùng chung quy trình văn bản với mô hình đánh giá khẩn: `normalize_text` rồi `TfidfVectorizer` (`max_features = 10.000`, `min_df = 2`, `ngram_range = (1, 2)`, `sublinear_tf = True`, `stop_words = None`, chuẩn hóa L2); đầu vào gồm 10.000 đặc trưng TF-IDF. Ba nhóm đặc trưng từ điển (`them_khen_che`, `them_phu_dinh`, `them_do_dai`) đều tắt.

#### Cấu trúc mô hình

Softmax Regression [7] là mở rộng nhiều lớp của Logistic Regression: mỗi lớp có một vectơ trọng số riêng, ghép thành ma trận $W$ (10.000 × 3), và một hệ số chặn $b$ dài 3. Với $x_i$, $z_{ik}=w_k^\top x_i+b_k$; mô hình trừ giá trị lớn nhất từng hàng để ổn định số rồi tính $p_{ik}=e^{z_{ik}-m_i}/\sum_j e^{z_{ij}-m_i}$. Nhãn mã hóa one-hot thành $Y$ ($m \times 3$); hàm mất mát là Cross-entropy có trọng số $s_i$, chia cho $S=\sum_i s_i$ và cắt xác suất tại $10^{-15}$:

$$J=\frac{1}{S}\sum_i s_i\left(-\sum_k Y_{ik}\ln\tilde p_{ik}\right)+\alpha\frac{1-r}{2}\|W\|_2^2,$$

với $r=0$. Khi `class_weight = "balanced"`, $s_i=m/(K m_{\text{lớp}})$ với $K=3$, nên trọng số lớp là `Tich_cuc` 0,4559, `Tieu_cuc` 2,4865, `Trung_lap` 2,4716. $\alpha = 10^{-5}$, `l1_ratio = 0`, hệ số chặn không bị phạt. Mô hình có 30.000 hệ số (3 × 10.000) và 3 hệ số chặn; `predict_proba` trả ba xác suất theo thứ tự nội bộ trên.

#### Quá trình học

$W$ và $b$ khởi tạo bằng 0; mỗi epoch duyệt 411 mini-batch (lô cuối 40), Momentum 0,9. Lịch `adaptive` bắt đầu $\eta=0{,}5$; do objective không cải thiện quá `tol = 0,0001` trong 5 epoch, $\eta$ được chia cho 5 tại epoch 42, 54, 60, 65, 70, 75, 80, 85, lần lượt còn $0{,}1$; $0{,}02$; $0{,}004$; $0{,}0008$; $0{,}00016$; $3{,}2\cdot10^{-5}$; $6{,}4\cdot10^{-6}$; $1{,}28\cdot10^{-6}$. Dừng ở epoch 89 (`best_epoch_` 54, `epochs` tối đa 200, `converged = true`). Objective train 0,6436 → 0,4541; mô hình giữ trọng số epoch cuối, khung Softmax Regression của @hinh-duong-cong vẽ đường và tám mốc giảm $\eta$.

#### Lựa chọn siêu tham số

`models/runs/cam_xuc/` có 8 lần chạy Softmax Regression ứng với 8 cấu hình riêng biệt và một `dummy` có macro-F1 validation 0,2816. @bang-cau-hinh-softmax liệt kê các cấu hình; TF-IDF (`max_features = 10.000`, `min_df = 2`, `ngram_max = 2`, `sublinear_tf = True`), `batch_size = 256`, `momentum = 0,9`, lịch `adaptive`, `epochs = 200`, `n_iter_no_change = 5`, `tol = 0,0001`, `l1_ratio = 0` và ba nhóm đặc trưng từ điển tắt giữ cố định.

Bảng: Các cấu hình Softmax Regression đã thử (chỉ số chính: macro-F1) {#bang-cau-hinh-softmax cot=5.2,1.3,1.5}

| Cấu hình (khác cấu hình chốt) | macro-F1 train | macro-F1 validation |
|---|---:|---:|
| Cấu hình chốt: `learning_rate = 0,5`, `alpha = 1e-5`, `class_weight = "balanced"` | 0,8001 | **0,7325** |
| Đổi `class_weight = None` | 0,7915 | 0,7280 |
| Đổi `alpha = 0,0001` | 0,7520 | 0,7252 |
| Đổi `alpha = 0,0003` | 0,7251 | 0,7120 |
| `alpha = 0,0003`, `learning_rate = 0,001` | 0,6781 | 0,6746 |
| `alpha = 0,0003`, `learning_rate = 0,01` | 0,7196 | 0,7084 |
| `alpha = 0,0003`, `learning_rate = 0,1` | 0,7234 | 0,7104 |
| Đổi `alpha = 0,001` | 0,6953 | 0,6882 |

Ở cùng `alpha` và `learning_rate`, phương án `class_weight = "balanced"` có macro-F1 validation cao hơn `None` (0,7325 so với 0,7280). Cấu hình chốt có macro-F1 validation cao nhất trong 8 cấu hình đã thử; không khẳng định các giá trị cố định là lựa chọn tốt nhất ngoài các cấu hình đã thử.

#### Mô hình thu được

Ba vectơ trọng số có tổng 30.000 hệ số, không hệ số nào bằng đúng 0; ba hệ số chặn theo thứ tự nội bộ `Tich_cuc`, `Tieu_cuc`, `Trung_lap` là 0,2861; −0,2330; −0,0532. Hệ số có trị tuyệt đối lớn nhất 7,1060 (`great` ở cột `Tich_cuc`), chuẩn L2 toàn ma trận 101,9604. Hai bảng dưới liệt kê 10 từ có hệ số dương lớn nhất và 10 từ có hệ số âm nhất của từng lớp; nhãn cột theo tên hiển thị, trong ngoặc là tên lớp nội bộ.

Bảng: Mười từ có hệ số dương lớn nhất theo từng lớp của mô hình cảm xúc {#bang-tu-khoa-softmax-duong cot=0.8,2.5,2.5,2.5}

| Hạng | Tích cực (`Tich_cuc`) | Tiêu cực (`Tieu_cuc`) | Trung lập (`Trung_lap`) |
|---:|---|---|---|
| 1 | `great` 7,1060 | `dirty` 4,6590 | `average` 5,2593 |
| 2 | `excellent` 5,7176 | `not stay` 4,5797 | `however` 3,0323 |
| 3 | `perfect` 4,9352 | `rude` 4,3534 | `but` 2,7305 |
| 4 | `wonderful` 4,5785 | `terrible` 4,3387 | `probably` 2,4241 |
| 5 | `comfortable` 4,4095 | `no` 4,3056 | `again but` 2,3874 |
| 6 | `amazing` 4,1446 | `not` 4,2053 | `location` 2,3499 |
| 7 | `loved` 4,1383 | `poor` 4,0749 | `updating` 2,2728 |
| 8 | `very clean` 3,6408 | `worst` 4,0057 | `was disappointed` 2,2186 |
| 9 | `spacious` 3,5724 | `filthy` 3,6209 | `fine` 2,2000 |
| 10 | `quiet` 3,4904 | `only good` 3,5156 | `ok` 2,1443 |

Bảng: Mười từ có hệ số âm nhất theo từng lớp của mô hình cảm xúc {#bang-tu-khoa-softmax-am cot=0.8,2.5,2.5,2.5}

| Hạng | Tích cực (`Tich_cuc`) | Tiêu cực (`Tieu_cuc`) | Trung lập (`Trung_lap`) |
|---:|---|---|---|
| 1 | `not` −5,0694 | `great` −6,4094 | `the only` −2,5605 |
| 2 | `poor` −4,9992 | `comfortable` −4,8467 | `will never` −2,3361 |
| 3 | `rude` −4,5109 | `excellent` −4,4903 | `anywhere else` −2,2395 |
| 4 | `dirty` −4,4739 | `perfect` −3,8084 | `below` −2,0682 |
| 5 | `no` −4,4501 | `wonderful` −3,7724 | `only good` −2,0655 |
| 6 | `terrible` −4,4260 | `loved` −3,6051 | `filthy` −2,0183 |
| 7 | `not stay` −4,3989 | `amazing` −3,5194 | `ever` −1,9525 |
| 8 | `would not` −3,5098 | `nice` −3,3420 | `dump` −1,9349 |
| 9 | `tiny` −3,4831 | `spacious` −3,3271 | `highly` −1,8310 |
| 10 | `dated` −3,4737 | `friendly` −3,3250 | `30pm` −1,7515 |

Đọc hai bảng theo cặp vectơ trọng số: mỗi lớp có vectơ riêng nên một từ có thể dương mạnh ở lớp này và âm mạnh ở lớp khác. Ví dụ `great` đứng đầu hệ số dương của Tích cực (7,1060) nhưng đứng đầu hệ số âm của Tiêu cực (−6,4094); Trung lập dương với `average`, `however`, `but`, `probably`, âm với `the only`, `will never`. Vì softmax bất biến khi cộng cùng một giá trị vào cả ba điểm lớp, ba vectơ chỉ có ý nghĩa tương đối; đọc một hệ số theo lớp cần so với hai lớp còn lại. Hệ số nhân với TF-IDF đã chuẩn hóa.

#### Hậu xử lý và cách dùng kết quả

Không có hiệu chỉnh xác suất hay ngưỡng riêng: nhãn là lớp có xác suất Softmax lớn nhất (`argmax`), ba xác suất giữ để hiển thị phân bố. Nhãn nội bộ ánh xạ sang nhãn hiển thị: `Tieu_cuc` → "Tiêu cực", `Trung_lap` → "Trung lập", `Tich_cuc` → "Tích cực". Trọng số lớp `balanced` chỉ tác động lúc huấn luyện hàm mất mát và gradient, không phải hiệu chỉnh xác suất sau khi học. Chỉ số theo lớp, ma trận nhầm lẫn và so sánh ở @muc-ket-qua.

Luồng xử lý của mô hình cảm xúc được vẽ ở @hinh-softmax.

![Luồng xử lý của mô hình cảm xúc](hinh/softmax_cam_xuc.png){#hinh-softmax rong=16}

@hinh-softmax đi từ dữ liệu 105.000 train và 22.500 validation với ba mức Tiêu cực (≤ 2 sao), Trung lập (= 3), Tích cực (≥ 4), qua chuẩn hóa văn bản và TF-IDF 10.000 từ đơn/cặp từ (tần suất tối thiểu 2, co log, L2) vào Softmax Regression phạt L2 $\alpha=10^{-5}$, 89 epoch, cân bằng trọng số lớp, learning rate thích ứng 0,5. Ô tính xác suất ghi thứ tự nội bộ Tích cực, Tiêu cực, Trung lập (`Tich_cuc`, `Tieu_cuc`, `Trung_lap`); kết quả chọn lớp xác suất lớn nhất rồi hiển thị Tiêu cực / Trung lập / Tích cực; macro-F1 validation 0,7325.

### Dự đoán số sao với Lasso Regression {#muc-lasso}

#### Bài toán và dữ liệu vào

Bài toán dự đoán số sao (`so_sao`) là hồi quy: đầu vào là văn bản một đánh giá, đầu ra là `Rating` 1–5 sao. Tập train gồm 105.000 đánh giá, validation 22.500 đánh giá, cùng cách chia phân tầng theo `Rating` với hai mô hình văn bản khác. Chỉ số chính là MAE trên validation.

#### Tiền xử lý đặc trưng

`TextFeatures` ghép hai nhánh trước khi vào Lasso Regression. Nhánh thứ nhất là `TfidfVectorizer` (`max_features = 10.000`, `min_df = 2`, `ngram_range = (1, 2)`, `sublinear_tf = False` — tần suất thô, không co log — IDF làm trơn và chuẩn hóa L2). Nhánh thứ hai tính bốn đặc trưng từ điển cảm xúc Hu & Liu [3][4] trên văn bản đã chuẩn hóa: tách từ bằng `\b\w+\b` trên chữ thường, $n=\max(\text{số từ},1)$, $p$ là số từ thuộc từ điển khen (2.006 từ), $q$ là số từ thuộc từ điển chê (4.783 từ); bốn đặc trưng là `ty_le_khen` $=p/n$, `ty_le_che` $=q/n$, `lan_lon_khen_che` $=\min(p,q)/n$, `can_bang_khen_che` $=(p-q)/\max(p+q,1)$. Hai từ điển là danh sách cố định, không học từ dữ liệu dự án.

`TextFeatures.fit` trên train lấy phân vị 99% của trị tuyệt đối từng cột làm `scale_` (bằng 0 thì thay bằng 1); khi biến đổi, mỗi cột chia cho `scale_` rồi cắt vào $[-1;1]$ để cùng thang với TF-IDF chuẩn hóa L2. Giá trị `scale_` đọc từ `.pkl` là 0,2222; 0,0789; 0,0571; 1,0. @bang-dac-trung-lasso tóm tắt bốn đặc trưng. Hai nhánh ghép ngang (`hstack`) thành ma trận thưa 10.004 cột (10.000 TF-IDF + 4 từ điển).

Bảng: Bốn đặc trưng từ điển cảm xúc của mô hình số sao và hệ số chia trên train {#bang-dac-trung-lasso cot=2.6,2.4,2.2}

| Đặc trưng | Công thức | `scale_` (phân vị 99% trên train) |
|---|---|---:|
| `ty_le_khen` | $p/n$ | 0,2222 |
| `ty_le_che` | $q/n$ | 0,0789 |
| `lan_lon_khen_che` | $\min(p,q)/n$ | 0,0571 |
| `can_bang_khen_che` | $(p-q)/\max(p+q,1)$ | 1,0000 |

#### Cấu trúc mô hình

Lasso Regression [6] dùng hàm tuyến tính $\hat y=x^\top w+b$ và phạt L1. Với nhãn đã chuẩn hóa $\tilde y$, hàm mục tiêu là:

$$J(w,b)=\frac{1}{2m}\sum_{i=1}^{m}\left(\hat y_i-\tilde y_i\right)^2+\alpha\|w\|_1, \qquad \alpha=10^{-6},$$

trong đó $e_i=\hat y_i-\tilde y_i$, gradient chỉ từ phần MSE là $dw=\frac{1}{m}X^\top e$, $db=\frac{1}{m}\sum_i e_i$. Sau Momentum, từng hệ số đi qua Soft-thresholding $w_j\leftarrow\operatorname{sign}(w_j)\max(|w_j|-\eta\alpha,0)$ với $\tau=\eta\alpha$; hệ số chặn không bị phạt và không qua Soft-thresholding. Sau khi học, hệ số đổi về đơn vị sao bằng $w_j\leftarrow w_j\sigma_y$, $b\leftarrow b\sigma_y+\mu_y$, rồi dự báo đi qua `ClipRegressor` cắt về $[1;5]$ (xem hậu xử lý). Mô hình có 10.004 hệ số và một hệ số chặn.

#### Quá trình học

Nhãn `Rating` trên train trung bình 3,9421, độ lệch chuẩn 1,1837. Mô hình khởi tạo 0, duyệt 411 mini-batch mỗi epoch (lô cuối 40), xáo trộn mỗi epoch, `learning_rate = 0,1`, lịch `constant`, `momentum = 0,9`, `tol = 0,001`, `n_iter_no_change = 5`, `epochs = 200` tối đa, `early_stopping = False`. Ngưỡng Soft-thresholding mỗi lần cập nhật $\tau=\eta\alpha=10^{-7}$. Mô hình dừng ở epoch 37 (`best_epoch_ = 32`) vì 5 epoch liên tiếp không cải thiện quá `tol = 0,001`: objective 0,1373 ở epoch 32, 0,1364 ở epoch 37; mức giảm cuối nhỏ hơn `tol` nên `best_epoch_` vẫn 32, trọng số giữ là epoch 37. Objective giảm 0,2075 → 0,1364, không có lần giảm learning rate (khung Lasso Regression của @hinh-duong-cong). Với $\alpha=10^{-6}$, $\tau=10^{-7}$ rất nhỏ nên không hệ số nào bị ép về đúng 0.

#### Lựa chọn siêu tham số

`models/runs/so_sao/` chứa 6 lần chạy Lasso Regression (một cấu hình `constant` chốt 28/12, năm cấu hình `adaptive` 27/12) và `dummy` có MAE validation 0,9043. Nhật ký validation 28/12 còn 5 cấu hình `constant`, `tol = 0,001` chỉ có trong nhật ký, không có JSON; @bang-cau-hinh-lasso-log ghi năm dòng này. TF-IDF (`max_features = 10.000`, `min_df = 2`, `ngram_max = 2`, `sublinear_tf = False`), `them_khen_che = True`, `batch_size = 256`, `momentum = 0,9`, `epochs = 200`, `n_iter_no_change = 5` giữ cố định.

Bảng: Các cấu hình Lasso Regression đã thử trong `models/runs` (chỉ số chính: MAE) {#bang-cau-hinh-lasso cot=5.2,1.3,1.5}

| Cấu hình (khác cấu hình chốt) | MAE train | MAE validation |
|---|---:|---:|
| Cấu hình chốt: `lr_schedule = constant`, `tol = 0,001`, `learning_rate = 0,1`, `alpha = 1e-6` | 0,4579 | **0,4805** |
| Đổi `lr_schedule = adaptive`, `tol = 0,0001` | 0,4533 | 0,4851 |
| `adaptive`, `tol = 0,0001`, `alpha = 1e-5` | 0,4600 | 0,4844 |
| `adaptive`, `tol = 0,0001`, `alpha = 3e-5` | 0,4768 | 0,4906 |
| `adaptive`, `tol = 0,0001`, `alpha = 3e-5`, `learning_rate = 0,01` | 0,4892 | 0,4989 |
| `adaptive`, `tol = 0,0001`, `alpha = 0,0001` | 0,4959 | 0,5032 |

Bảng: Năm cấu hình Lasso Regression chỉ có trong nhật ký ngày 28/12 (`constant`, `tol = 0,001`) {#bang-cau-hinh-lasso-log cot=5.2,1.3,1.5}

| Cấu hình (khác cấu hình chốt) | MAE train | MAE validation |
|---|---:|---:|
| `learning_rate = 0,01` | 0,4960 | 0,5037 |
| `learning_rate = 0,01`, `alpha = 1e-5` | 0,5001 | 0,5079 |
| `alpha = 1e-5` | 0,4744 | 0,4931 |
| `learning_rate = 0,01`, `alpha = 0,0001` | 0,5391 | 0,5420 |
| `alpha = 0,0001` | 0,4972 | 0,5040 |

`constant`/`tol = 0,001` có MAE validation thấp hơn `adaptive`/`tol = 0,0001` ở cùng `learning_rate = 0,1`, `alpha = 1e-6` (0,4805 so với 0,4851); không tách riêng được tác động của `lr_schedule` và `tol` vì hai cấu hình đổi đồng thời. Trong toàn bộ cấu hình đã thử (6 có JSON, 5 chỉ có nhật ký), cấu hình chốt có MAE validation thấp nhất; không đủ bằng chứng để khẳng định tham số cố định hay `alpha = 1e-6` tốt hơn ngoài phạm vi đã thử.

#### Mô hình thu được

File `.pkl` có 10.004 hệ số (10.000 TF-IDF + 4 từ điển), hệ số chặn 3,2475; không hệ số nào bằng đúng 0, tức 10.004 trên 10.004 khác 0. Cần nói thẳng: ở `alpha = 1e-6`, Soft-thresholding không đưa hệ số nào về đúng 0 nên không thể nói mô hình đã loại bớt từ khóa hay đặc trưng; không quy riêng kết quả này cho `alpha`. Hệ số âm nhất −2,7877 (`refund`), chuẩn L2 30,3744. Bốn hệ số từ điển: `ty_le_khen` 0,0212; `ty_le_che` 0,0297; `lan_lon_khen_che` 0,2281; `can_bang_khen_che` 0,8142. @bang-tu-khoa-lasso liệt kê 15 hệ số âm nhất và 15 dương nhất trong 10.000 cột TF-IDF.

Bảng: Mười lăm từ có hệ số âm và dương lớn nhất của mô hình số sao {#bang-tu-khoa-lasso cot=0.8,4.5,4.5}

| Hạng | Từ (hệ số âm, kéo số sao xuống) | Từ (hệ số dương, kéo số sao lên) |
|---:|---|---|
| 1 | `refund` −2,7877 | `not disappointed` 2,0255 |
| 2 | `worst` −2,6059 | `minor` 1,6735 |
| 3 | `not recommend` −2,5626 | `excellent` 1,5796 |
| 4 | `rude` −2,3729 | `problem` 1,5643 |
| 5 | `not` −2,3307 | `no problems` 1,5441 |
| 6 | `only good` −2,1206 | `negative` 1,5360 |
| 7 | `not work` −2,0651 | `fault` 1,5108 |
| 8 | `not worth` −2,0643 | `stay anywhere` 1,4332 |
| 9 | `terrible` −2,0182 | `no problem` 1,4008 |
| 10 | `not stay` −2,0066 | `great` 1,3949 |
| 11 | `will never` −1,9686 | `perfect` 1,3900 |
| 12 | `no` −1,9363 | `not hear` 1,3836 |
| 13 | `horrible` −1,9341 | `anywhere else` 1,2876 |
| 14 | `dirty` −1,9086 | `worried` 1,2678 |
| 15 | `filthy` −1,8354 | `be disappointed` 1,2429 |

Đọc @bang-tu-khoa-lasso: hệ số ở thang số sao, đóng góp của một từ là hệ số nhân giá trị TF-IDF; hệ số càng âm càng kéo sao xuống, càng dương càng kéo lên. Nhiều mục là từ đơn hoặc cụm hai từ (`not recommend`, `not disappointed`), phản ánh phủ định và ngữ cảnh đã chuẩn hóa. Một số từ dương như `problem`, `negative`, `fault`, `worried`, `minor` là hệ số của mô hình đã fit trên train, không phải danh sách cảm xúc thủ công; không đọc tách khỏi các đặc trưng khác. `can_bang_khen_che` (0,8142) lớn nhất trong bốn từ điển.

#### Hậu xử lý và cách dùng kết quả

`Pipeline` bọc Lasso Regression trong `ClipRegressor(lo=1,0, hi=5,0)`: `predict` là `np.clip(estimator_.predict(X), 1.0, 5.0)`, vì đầu ra tuyến tính có thể ngoài $[1;5]$; trong `.pkl`, `model` là `ClipRegressor` bọc `LassoRegressionGD`. Kết quả cuối là số thực trong $[1;5]$; MAE validation 0,4805, RMSE 0,6359, R² 0,7114. Không có ngưỡng hay hiệu chỉnh xác suất; khi hiển thị một đánh giá, ứng dụng ghi kèm đặc trưng đóng góp lớn nhất ($x_jw_j$), gồm cả bốn cột từ điển vì `them_khen_che = True`. Chi tiết chỉ số và so sánh với mô hình mốc ở @muc-ket-qua.

Luồng xử lý của mô hình số sao được minh họa ở @hinh-lasso.

![Luồng xử lý của mô hình số sao, có bốn đặc trưng từ điển](hinh/lasso_so_sao.png){#hinh-lasso rong=16}

@hinh-lasso đi từ dữ liệu 105.000 train và 22.500 validation với số sao thật 1–5, qua chuẩn hóa văn bản rồi tách hai nhánh: TF-IDF 10.000 cột (tần suất tối thiểu 2, không co log, L2) và 4 đặc trưng từ điển cảm xúc (2.006 từ khen, 4.783 từ chê; tỷ lệ khen, chê, lẫn lộn, cân bằng; chia phân vị 99%, cắt $[-1;1]$). Hai nhánh ghép thành 10.004 đặc trưng vào Lasso Regression phạt L1 $\alpha=10^{-6}$, 37 epoch, Soft-thresholding, 10.004/10.004 hệ số khác 0, chặn 3,2475; kết quả cắt về $[1;5]$, MAE validation 0,4805.
