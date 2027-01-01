# Chương 3. Mô hình triển khai/đề xuất — mục 3.3.3 và 3.3.4

## 3.3.3 Dự đoán số sao với Lasso Regression
**Đánh giá:** Mục rất chi tiết và bám sát `src/train_lasso.py`, `src/features.py` và cấu hình đã chốt. Tôi đã tính lại toàn bộ Bảng 3.40–3.55 và các ví dụ số trong văn bản bằng script độc lập trên dữ liệu thật: mọi giá trị đều khớp (chạy lại đúng lớp `LassoRegressionGD` và đúng pipeline nhỏ cho cùng kết quả, chênh lệch 0). Công thức idf, chuẩn hóa L2, đặc trưng khen chê, phân vị 99%, chuẩn hóa nhãn, MSE, J, gradient, Momentum, Soft-thresholding và điều kiện dừng đều đúng với mã nguồn. Không phát hiện sai lệch số học hay sai công thức; chỉ có các góp ý nhỏ về diễn đạt và quy ước ở các tiểu mục dưới.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.3 — Mô tả dữ liệu đầu vào
**Đánh giá:** Bảng 3.40 khớp đúng 6 đánh giá train và số sao trong `reviews_clean` (D1 4206, D2 3268, D3 5020, D4 64311, D5 119644, D6 35059; sao 5, 4, 4, 1, 2, 3). Bảng 3.41 khớp hoàn toàn với `models/final/so_sao__lasso.json` (max_features 10000, min_df 2, ngram 2, sublinear_tf false, chỉ bật khen chê, learning_rate 0,1, constant, 200 epoch, batch 256, momentum 0,9, early_stopping false, n_iter_no_change 5, tol 0,001, fit_intercept true, shuffle true, random_state 42, alpha 1e-6) và với run nguồn `lasso_20261228-122152-009276` (n_train 105000). Chỉ nên thêm chú thích cho cột “Dòng” và thống nhất từ “đánh giá”.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 53 | Bảng 3.40, cột “Dòng”: 4206, 3268, 5020, 64311, 119644, 35059 | Chưa nêu quy ước cột “Dòng”; các số khớp chỉ số 0-based (iloc) của bảng `reviews_clean`, không phải số dòng trong tệp CSV | Đọc `D:\ML\data\processed\reviews_clean.parquet`: df.iloc[4206] ra đúng nội dung D1 và Rating 5; lần lượt 6 dòng khớp đúng Bảng 3.40 | Gợi ý | Thêm chú thích “Dòng là chỉ số 0-based của đánh giá trong bảng `reviews_clean` đã làm sạch” |
| 2 | 53 | Bảng 3.41, hàng “Số văn bản tối thiểu chứa từ” | Dùng “văn bản” trong khi mục dùng “đánh giá”; tham số là min_df tính theo số review chứa từ | src/tasks.py:98 ghi “từ phải xuất hiện trong ít nhất min_df review”; src/features.py:85 dùng min_df | Gợi ý | Đổi thành “Số đánh giá tối thiểu chứa từ” |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Thay cụm “Số văn bản tối thiểu chứa từ” trong Bảng 3.41 bằng “Số đánh giá tối thiểu chứa từ”, và thêm ngay dưới Bảng 3.40 câu: “Trong bảng, cột Dòng là chỉ số 0-based của đánh giá trong bảng dữ liệu đã làm sạch reviews_clean.”

## 3.3.3 — Tiền xử lý
**Đánh giá:** Đã tính lại toàn bộ Bảng 3.42–3.48 và các ví dụ công thức: từ vựng “clean”, “great”, “not” (tổng 5, 5, 5; df 5, 4, 3; idf 1,1542; 1,3365; 1,5596), ma trận TF-IDF chuẩn L2, số từ/số từ khen/chê, 4 giá trị thô, phân vị 99% và giá trị sau thang đo đều khớp chính xác. Công thức idf_j = 1 + ln((1 + m)/(1 + df_j)), u_ij = tf_ij·idf_j, x_ij = u_ij/√(Σ_h u_ih²) khớp `TfidfVectorizer` mặc định (smooth_idf, norm l2) trong src/features.py:83-86; công thức thang đo khớp `TextFeatures.fit` và `transform` (src/features.py:124-131); các số đếm a, c khớp `review_stats` (src/features.py:99-110). Chỉ nên ghi rõ s_y dùng độ lệch chuẩn tổng thể.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 58 | Bước 4, “độ lệch chuẩn s_y ... √(10,8333/6) = 1,3437” | Chia cho m = 6 là độ lệch chuẩn tổng thể (ddof = 0), khác quy ước mẫu (m − 1) hay gặp; chưa ghi rõ nên dễ hiểu nhầm | src/train_lasso.py:109 dùng y.std() mặc định ddof = 0; tính lại √(10,8333/6) = 1,343710, khớp 1,3437 | Gợi ý | Ghi rõ “độ lệch chuẩn tổng thể (chia cho m)” |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Thay câu mở đầu Bước 4 (trang 58) bằng: “Bước 4: Chuẩn hóa nhãn. Số sao được trừ trung bình ȳ và chia cho độ lệch chuẩn tổng thể s_y (công thức chia cho m = 6, tương ứng np.std với ddof = 0) của sáu nhãn train, để learning rate không phụ thuộc vào thang sao:”.

## 3.3.3 — Thực hành chạy
**Đánh giá:** Phần chuyển tiếp và khởi tạo khớp mã nguồn: 7 hệ số, hệ số chặn và các vận tốc đều bắt đầu từ 0; mỗi epoch xáo trộn 6 đánh giá rồi chia hai mini-batch 3 mẫu. Tôi kiểm lại thứ tự xáo trộn của `np.random.default_rng(42).permutation(6)`: epoch 1 là D4, D3, D6, D5, D2, D1; epoch 2 là D3, D5, D1, D2, D4, D6, đúng như báo cáo và khớp với `shuffle=True`, `batch_size=3`, `random_state=42` trong src/train_lasso.py:136-139. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.3 — Bước 1: Khởi tạo
**Đánh giá:** Khớp src/train_lasso.py:121-123 và 136-139: w = v_w = [0;0;0;0;0;0;0], b = v_b = 0; mỗi epoch xáo trộn rồi chia hai batch 3 đánh giá. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.3 — Bước 2: Tính giá trị dự đoán
**Đánh giá:** Công thức y'_i = Σ_{j=1}^7 x_ij·w_j + b khớp `du_doan` (src/train_lasso.py:74-75). Với epoch 1, mini-batch 1 gồm D4, D3, D6 và mọi hệ số bằng 0 nên dự đoán đều bằng 0, đúng như báo cáo. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.3 — Bước 3: Tính sai số và hàm mất mát
**Đánh giá:** Công thức e_i = y'_i − y_i, MSE = (1/m)Σ e_i², J = MSE/2 + αΣ abs(w_j) khớp `ham_mat_mat` và `dieu_chuan` (src/train_lasso.py:78-84) và đoạn tính objective = 0,5·loss + alpha·Σ abs(w_j) (src/train_lasso.py:145-146). Vector sai số batch đầu [1,6125; −0,6202; 0,1240] và cách quy đổi Loss = MSE + 2αΣ abs(w_j) đều đúng. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.3 — Bước 4: Tính đạo hàm của một nửa MSE
**Đánh giá:** Công thức g_w = X_Bᵀ·e/m_B và g_b = (1/m_B)Σ e_i khớp `dao_ham` (src/train_lasso.py:87-92). Tính lại cho epoch 1, mini-batch 1: g_w = [−0,1149; −0,1330; 0,5649; 0,0969; 0,5638; 0,5638; −0,1861], g_b = 0,3721; ví dụ g_w3 = 0,5649 và g_b = 0,3721 đúng. Các đạo hàm epoch 1 batch 2 và epoch 2 cũng khớp Bảng 3.50, 3.52, 3.54. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.3 — Bước 5: Cập nhật tham số và áp dụng Soft-thresholding
**Đánh giá:** Công thức v_w ← μv_w − ηg_w, u = w + v_w, w_j ← sign(u_j)·max(abs(u_j) − ηα, 0), v_b ← μv_b − ηg_b, b ← b + v_b khớp `cap_nhat` (src/train_lasso.py:95-103): vận tốc giữ nguyên sau ngưỡng, hệ số chặn không bị phạt. Đã tính lại toàn bộ Bảng 3.49 và 3.50 (8 dòng mỗi bảng) và ví dụ w₁: v₁ = 0,0114860091, w₁ = 0,0114859091, khớp 0,0115 và 0,01148591 sau làm tròn. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.3 — Bước 6: Tính hàm mục tiêu sau mỗi epoch và xét điều kiện dừng
**Đánh giá:** Điều kiện “J nhỏ hơn giá trị tốt nhất trừ tol” và đếm số epoch không cải thiện khớp src/train_lasso.py:162-175 (monitor = objective, cai_thien = monitor < best − tol; dừng khi no_improve ≥ 5). Ví dụ sau epoch 1: vector sai số [−1,1881; −0,4475; −0,4628; 1,2465; 0,8114; −0,0007], MSE = 4,0383/6 = 0,6731, J = 0,336527 được tính lại khớp. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.3 — Kết quả trung gian của epoch 2
**Đánh giá:** Đã tính lại epoch 2 với thứ tự D3, D5, D1 rồi D2, D4, D6: toàn bộ Bảng 3.51, 3.52, 3.53, 3.54 khớp chính xác (nhãn chuẩn hóa, dự đoán, sai số, đạo hàm, v cũ, v mới, u, giá trị mới kể cả hệ số chặn). Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.3 — Kết quả trung gian đến khi dừng
**Đánh giá:** Bảng 3.55 khớp chính xác cả 19 epoch (MSE, J, ngưỡng J_min − tol, bộ đếm); dừng ở epoch 19 khi bộ đếm bằng 5, không phân kỳ. Hệ số cuối w = [−0,0609; 1,0302; −0,9003; 0,5236; −0,2565; −0,2565; 0,0052], b = −0,3861 và quy đổi w* = s_y·w, b* = s_y·b + ȳ (b* = 2,6479) khớp src/train_lasso.py:184-185. Chạy lại đúng lớp LassoRegressionGD cho cùng kết quả (n_iter_ = 19, best_epoch_ = 14). Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.3 — Giải thích cách mô hình tạo ra kết quả đầu ra
**Đánh giá:** Ví dụ Val dòng 10537 khớp đúng đánh giá trong tập validation, Rating 5, vectơ đặc trưng [0,6536; 0,7568; 0; 0,4659; 0; 0; 1]. Pipeline nhỏ chạy bằng `src.tasks.pipeline` với đúng cấu hình chạy tay dự đoán 3,9769386 sao (khớp 3,9769; lệch 1,023061 → 1,0231 so với 5). Mô hình đã chốt `models/final/so_sao__lasso.pkl` dự đoán 4,5973718 sao (khớp 4,5974; lệch 0,402628 → 0,4026). Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.4 Phân loại cảm xúc với Softmax Regression
**Đánh giá:** Mục trình bày đầy đủ và bám sát `src/train_softmax.py`, `src/features.py`; tôi đã tính lại toàn bộ Bảng 3.56–3.79 và các ví dụ số: mọi giá trị đều khớp (chạy lại đúng lớp SoftmaxRegressionGD cho cùng W, b, 90 epoch; pipeline nhỏ và mô hình đã chốt cũng cho cùng xác suất). Công thức softmax, cross-entropy có trọng số, đạo hàm kèm phạt L2, Momentum, mục tiêu J và điều kiện dừng đều đúng với mã nguồn. Không phát hiện sai lệch số học hay sai công thức; chỉ nên thống nhất nhãn chuyển tiếp “Thực hành chạy” như mục 3.3.3.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 71 | Tiểu mục “Bước 1: Khởi tạo tham số và mã hóa nhãn” (P814) | Thiếu nhãn chuyển tiếp “Thực hành chạy” như mục 3.3.3; trong cùng mục có hai “Bước 1” (Bước 1: TF-IDF ở Tiền xử lý và Bước 1: Khởi tạo tham số) nên dễ nhầm | van_ban/03.txt:629 P693 có “Thực hành chạy” trước P694 của 3.3.3; van_ban/03.txt:864 P814 của 3.3.4 không có dòng tương ứng | Nên sửa | Chèn dòng chữ đậm nghiêng “Thực hành chạy” trước “Bước 1: Khởi tạo tham số và mã hóa nhãn” như 3.3.3 (không thêm đề mục mới) |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.4 — Mô tả dữ liệu đầu vào
**Đánh giá:** Bảng 3.56 khớp đúng 6 đánh giá train và lớp cảm xúc (D1–D3 Tích cực, D4–D5 Tiêu cực, D6 Trung lập). Bảng 3.57 khớp hoàn toàn `models/final/cam_xuc__softmax.json` (max_features 20000, min_df 3, ngram 2, sublinear_tf true, bật khen chê, phủ định, độ dài; learning_rate 0,5, adaptive, 200 epoch, batch 256, momentum 0,9, early_stopping false, n_iter_no_change 5, tol 0,0001, fit_intercept true, shuffle true, random_state 42, alpha 2e-5, L2, class_weight balanced) và run nguồn `softmax_20261230-001006-052997` (n_train 105000). Chỉ nên thêm chú thích cho cột “Dòng” và thống nhất từ “đánh giá”.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 65 | Bảng 3.56, cột “Dòng”: 4206, 3268, 5020, 64311, 119644, 35059 | Chưa nêu quy ước cột “Dòng”; các số khớp chỉ số 0-based (iloc) của bảng `reviews_clean`, không phải số dòng trong tệp CSV | df.iloc[4206] ra đúng D1 và lớp Tích cực; lần lượt 6 dòng khớp Bảng 3.56 | Gợi ý | Thêm chú thích “Dòng là chỉ số 0-based của đánh giá trong bảng `reviews_clean` đã làm sạch” |
| 2 | 65 | Bảng 3.57, hàng “Số văn bản tối thiểu chứa từ” | Dùng “văn bản” trong khi mục dùng “đánh giá”; min_df tính theo số review chứa từ | src/tasks.py:98 ghi “từ phải xuất hiện trong ít nhất min_df review”; src/features.py:85 dùng min_df | Gợi ý | Đổi thành “Số đánh giá tối thiểu chứa từ” |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Thay cụm “Số văn bản tối thiểu chứa từ” trong Bảng 3.57 bằng “Số đánh giá tối thiểu chứa từ”, và thêm ngay dưới Bảng 3.56 câu: “Trong bảng, cột Dòng là chỉ số 0-based của đánh giá trong bảng dữ liệu đã làm sạch reviews_clean.”

## 3.3.4 — Tiền xử lý
**Đánh giá:** Đã tính lại toàn bộ Bảng 3.58–3.65: từ vựng “clean”, “great”, “not” (tổng 5, 5, 5; df 5, 4, 3; idf 1,1542; 1,3365; 1,5596), tần suất logarit f = 1 + ln tf, trọng số u, chuẩn L2 (2,5402; 1,7658; 1,7658; 1,5596; 3,4706; 2,3560; 1,7658), ma trận TF-IDF, các số đếm L, a, c, d, h, giá trị thô, phân vị 99% và giá trị sau thang đo đều khớp chính xác. Công thức f_ij, idf_j, u_ij, x_ij khớp `TfidfVectorizer(sublinear_tf=True)` và `TextFeatures` trong src/features.py:83-86, 120-131; các số đếm d, h dùng `NEGATIONS = {not, no, never}` và quy tắc nhìn hai từ kế tiếp khớp `review_stats` (src/features.py:89, 99-110). Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.4 — Bước 1: Khởi tạo tham số và mã hóa nhãn
**Đánh giá:** Thứ tự 3 lớp Tích cực, Tiêu cực, Trung lập khớp `classes_ = np.unique(...)` (src/train_softmax.py:130; nhật ký train softmax dòng 69 ghi Tich_cuc → cột 0, Tieu_cuc → cột 1, Trung_lap → cột 2). Bảng 3.66 khớp: nhãn one-hot và trọng số s_i = m/(K·m_k) cho Tích cực 0,6667; Tiêu cực 1,0000; Trung lập 2,0000 (src/train_softmax.py:133-135). W khởi tạo 10 × 3 bằng 0. Nên nêu rõ thứ tự cột lớp này để tránh nhầm với thứ tự nhãn trong metrics/config.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 71 | P815 “Ba lớp được đánh số theo thứ tự Tích cực, Tiêu cực, Trung lập.” | Nên nêu rõ đây là thứ tự `classes_` do np.unique sinh ra, khác thứ tự liệt kê nhãn trong metrics/config (Tieu_cuc, Trung_lap, Tich_cuc), để khỏi nhầm khi đối chiếu ma trận nhầm lẫn | src/train_softmax.py:130 classes_ = np.unique; src/config.py:38 SENTIMENT_CLASSES = [Tieu_cuc, Trung_lap, Tich_cuc]; log softmax_20261230-001006 dòng 69: Tich_cuc → cột 0, Tieu_cuc → cột 1, Trung_lap → cột 2 | Gợi ý | Thêm “(thứ tự này là thứ tự classes_ do np.unique sắp theo mã ký tự)” |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.4 — Bước 2: Tính điểm và xác suất Softmax
**Đánh giá:** Công thức Z = X_B·W + b, M_i = max_k(z_ik), P_ik = e^(z_ik)/Σ_j e^(z_ij) = e^(z_ik − M_i)/Σ_j e^(z_ij − M_i) khớp `du_doan` và `softmax` (src/train_softmax.py:57-60, 85-87). Với mini-batch đầu tiên mọi hệ số bằng 0 nên z = 0 và P = 1/3 = 0,3333 cho D4, đúng như báo cáo. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.4 — Bước 3: Tính Cross-entropy có trọng số
**Đánh giá:** Công thức P'_ik = min(1, max(10⁻¹⁵, P_ik)), ℓ_i = −Σ_k Y_ik·ln P'_ik, CE = Σ_i s_i·ℓ_i / Σ_i s_i khớp `ham_mat_mat` (src/train_softmax.py:90-93: clip 1e-15 đến 1,0; -Σ Y·log P; chia cho Σ s_i). Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.4 — Bước 4: Tính đạo hàm theo hệ số và hệ số chặn
**Đánh giá:** Công thức S_B = Σ_{i∈B} s_i, E_i = s_i(P_i − Y_i), g_W = X_Bᵀ·E/S_B + αW, g_b = Σ_{i∈B} E_i/S_B khớp `dao_ham` khi l1_ratio = 0 (src/train_softmax.py:99-104). Bảng 3.67 khớp chính xác: D4/D3/D6 có s = 1,0000/0,6667/2,0000, P = 1/3 mỗi lớp, E = [0,3333; −0,6667; 0,3333], [−0,4444; 0,2222; 0,2222], [0,6667; 0,6667; −1,3333]. Ví dụ g_W11 = 0,009846, g_b1 = 0,1515 đúng như tính lại. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.4 — Bước 5: Cập nhật tham số bằng Momentum
**Đánh giá:** Công thức v_W ← μv_W − ηg_W, W ← W + v_W, v_b ← μv_b − ηg_b, b ← b + v_b khớp `cap_nhat` (src/train_softmax.py:107-115). Đã tính lại toàn bộ Bảng 3.68, 3.69, 3.70 (10 hàng hệ số và hệ số chặn, cả ba lớp) cho epoch 1 mini-batch 1, mini-batch 2 và epoch 2: mọi dự đoán, xác suất, sai số có trọng số, đạo hàm, vận tốc và tham số mới đều khớp; thành phần phạt L2 αW trong gradient được tính đúng (ví dụ g_W11 = −0,201484 với α·W11 cũ = 0,000020·(−0,0049)). Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.4 — Bước 6: Tính hàm mục tiêu và kiểm tra điều kiện dừng sau mỗi epoch
**Đánh giá:** Công thức J = CE + (α/2)·Σ_{j,k} W_jk² khớp `dieu_chuan` khi l1_ratio = 0 (src/train_softmax.py:95-96, 172). Bảng 3.71 khớp chính xác từng xác suất, ℓ_i và s_i·ℓ_i; ℓ của D1 = −ln 0,512299 = 0,668846 đúng; CE = 0,797522; J = 0,797528 (ΣW² = 0,5249). Sau epoch 2: ℓ D1 = −ln 0,933427 = 0,068893 đúng; CE = 0,720116; J = 0,720166 (ΣW² = 4,9788); điều kiện J < J_min − tol và ngưỡng 0,797428 đúng. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.4 — Kết quả trung gian của epoch 2
**Đánh giá:** Thứ tự epoch 2 D3, D5, D1, D2, D4, D6 khớp `np.random.default_rng(42)`. Bảng 3.72, 3.73, 3.74, 3.75 và 3.76 khớp chính xác từng giá trị (z, P, E, dW, vận tốc, W/b mới, xác suất và mất mát cuối epoch 2). Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.4 — Kết quả trung gian đến khi dừng
**Đánh giá:** Bảng 3.77 khớp chính xác các mốc epoch 1, 2, 3, 49, 55, 60, 65, 70, 75, 80, 85, 90 (η, CE, J, J_min − tol, trạng thái), kể cả việc giảm η từ 0,5 xuống 0,1 tại epoch 49 và dừng ở epoch 90 vì η/5 = 2,56×10⁻⁷ ≤ 10⁻⁶ (src/train_softmax.py:194-201). Bảng 3.78 khớp chính xác 10 hàng hệ số × 3 lớp và hệ số chặn b = [0,8110; −0,2484; −0,5627]; mô hình dùng tham số epoch cuối (không khôi phục epoch tốt nhất) đúng mã nguồn. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.4 — Giải thích cách mô hình tạo ra kết quả đầu ra
**Đánh giá:** Ví dụ Val dòng 10537 khớp đúng đánh giá trong tập validation (Rating 5, lớp Tích cực): đặc trưng [0,6536; 0,7568; 0; 0,4659; 0; 0; 1; 0; 0; 0,9568]; điểm z = [8,110520; −10,350963; 2,240442]; z − M = [0; −18,461483; −5,870078]; exp = [1; 9,6002×10⁻⁹; 0,00282265]; tổng 1,002823; P = [0,997185; 9,5732×10⁻⁹; 0,002815] khớp Bảng 3.79. Mô hình đã chốt `models/final/cam_xuc__softmax.pkl` cho xác suất [0,9391329; 0,0016369; 0,0592303], khớp 0,939133; 0,001637; 0,059230; cả hai cùng dự đoán đúng Tích cực. Không phát hiện lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## Phạm vi đã kiểm

**Nguồn đã đọc:** `bao_cao/danh_gia_nguon/van_ban/03.txt` (P654–P925), ảnh toàn bộ 30 trang PDF p062–p091 (trang in 52–81) của `D:/ML/.ai/onni/tmp/e26f3344-106e-483a-8fc7-ed5015cf1c72/trang`, đối chiếu từng dòng với bản văn bản. Đã đọc `src/features.py`, `src/train_lasso.py`, `src/train_softmax.py`, `src/tasks.py`, `src/config.py`, `src/labels.py`, `src/runs.py`; `src/lexicon/positive.txt`, `negative.txt`; `models/final/so_sao__lasso.json` và `.pkl`, `models/final/cam_xuc__softmax.json` và `.pkl`; `models/runs/so_sao/lasso_20261228-122152-009276.json`; `models/runs/cam_xuc/softmax_20261230-001006-052997.json`; log `models/logs/so_sao/finalize__lasso__20261231-001054.log`, `models/logs/cam_xuc/finalize__softmax__20261231-001118.log`, đầu log `models/logs/cam_xuc/train__softmax__20261230-001006.log` và `models/logs/so_sao/train__lasso__20261228-122019.log`.

**Cách tính lại:** Viết script tạm trong thư mục scratchpad (không commit), chạy Python 3.14.10 với numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0. Đọc `D:/ML/data/processed/reviews_clean.parquet` (150.000 đánh giá; train 105.000, validation 22.500, test 22.500; 1 sao 9.707 = 6,5%) và áp `src.labels.add_review_labels`. Lấy đúng 6 đánh giá train + Val dòng 10537. Dùng trực tiếp `src.features.review_stats`, `tfidf_vectorizer`, `TextFeatures` để tính đặc trưng; tái hiện vòng lặp huấn luyện bằng chính các phương thức `dao_ham`, `cap_nhat`, `ham_mat_mat`, `dieu_chuan` của `LassoRegressionGD` và `SoftmaxRegressionGD` với `np.random.default_rng(42)`, rồi đối chiếu với `fit()` thật (coef/intercept/W/b trùng 0 sai khác; n_iter_ = 19 và 90) và với `src.tasks.pipeline` dựng cấu hình chạy tay nhỏ.

**Kết quả tính lại theo bảng/bước:**

| Phần / bước | Bảng / mục | Cách tính lại và bằng chứng | Kết quả |
|---|---|---|---|
| 3.3.3 Mô tả dữ liệu | Bảng 3.40, 3.41 | Đối chiếu 6 dòng + Val với reviews_clean; so từng tham số với models/final/so_sao__lasso.json và run nguồn | Khớp |
| 3.3.3 Tiền xử lý | Bảng 3.42, 3.43, 3.44, 3.45, 3.46, 3.47, 3.48 | TfidfVectorizer(min_df=2, max_features=3, ngram_range=(1,2), sublinear_tf=False).fit 6 đánh giá; review_stats; np.percentile(abs, 99); công thức scale | Khớp toàn bộ |
| 3.3.3 Thực hành chạy | Bước 1–4, đặc biệt thứ tự batch | np.random.default_rng(42).permutation(6): epoch 1 [3,2,5,4,1,0], epoch 2 [2,4,0,1,3,5]; tính lại từng đạo hàm | Khớp |
| 3.3.3 Bước 5 | Bảng 3.49, 3.50 | Mô phỏng đúng cap_nhat: momentum rồi soft-threshold w_j = sign(u)·max(abs(u) − ηα, 0); ηα = 10⁻⁷ | Khớp toàn bộ 2 bảng và ví dụ w₁ = 0,01148591 |
| 3.3.3 Bước 6 | Ví dụ epoch 1 | Tính lại e, MSE = 0,673052, J = 0,336527, ngưỡng và bộ đếm | Khớp |
| 3.3.3 Epoch 2 | Bảng 3.51, 3.52, 3.53, 3.54 | Đối chiếu từng dự đoán, sai số, đạo hàm, vận tốc, u, tham số mới với mô phỏng | Khớp toàn bộ |
| 3.3.3 Đến khi dừng | Bảng 3.55, hệ số cuối | Mô phỏng đủ 19 epoch; so từng dòng MSE/J/ngưỡng/bộ đếm; quy đổi w* = s_y·w, b* = s_y·b + ȳ | Khớp toàn bộ; dừng epoch 19; b* = 2,6479 |
| 3.3.3 Giải thích kết quả | Ví dụ Val dòng 10537 | Chạy pipeline nhỏ thật (src.tasks.pipeline) và nạp models/final/so_sao__lasso.pkl | Khớp; nhỏ 3,9769386 sao; đã chốt 4,5973718 sao |
| 3.3.4 Mô tả dữ liệu | Bảng 3.56, 3.57 | Đối chiếu 6 dòng + Val với reviews_clean; so từng tham số với models/final/cam_xuc__softmax.json và run nguồn | Khớp |
| 3.3.4 Tiền xử lý | Bảng 3.58, 3.59, 3.60, 3.61, 3.62, 3.63, 3.64, 3.65 | TfidfVectorizer(min_df=3, max_features=3, ngram_range=(1,2), sublinear_tf=True); tính f = 1 + ln tf, u, chuẩn L2; review_stats; np.percentile(abs, 99); clip [−1, 1] | Khớp toàn bộ |
| 3.3.4 Bước 1 | Bảng 3.66 | np.unique sinh classes; one-hot; trọng số m/(K·m_k); W 10 × 3 = 0 | Khớp |
| 3.3.4 Bước 2–4 | Công thức, Bảng 3.67 | Mô phỏng softmax trừ max, cross-entropy có trọng số, gradient kèm αW; so từng số với mảng thật | Khớp toàn bộ |
| 3.3.4 Bước 5 | Bảng 3.68, 3.69, 3.70 | Mô phỏng momentum; đối chiếu 10 hàng × 3 lớp và b cho epoch 1 batch 1, batch 2, epoch 2 | Khớp toàn bộ |
| 3.3.4 Bước 6 | Bảng 3.71 | Tính lại CE, J, ℓ, s·ℓ sau epoch 1 và 2; kiểm tra J < J_min − tol | Khớp toàn bộ |
| 3.3.4 Epoch 2 | Bảng 3.72, 3.73, 3.74, 3.75, 3.76 | Đối chiếu từng z, P, E, dW, vận tốc, tham số mới, xác suất/mất mát cuối epoch | Khớp toàn bộ |
| 3.3.4 Đến khi dừng | Bảng 3.77, 3.78 | Mô phỏng 90 epoch; so các mốc η/CE/J/ngưỡng; đối chiếu W, b cuối với lớp thật | Khớp toàn bộ; dừng epoch 90 |
| 3.3.4 Giải thích kết quả | Bảng 3.79 | Chạy pipeline nhỏ thật và nạp models/final/cam_xuc__softmax.pkl | Khớp; nhỏ [0,997185; 9,5732×10⁻⁹; 0,002815]; đã chốt [0,9391329; 0,0016369; 0,0592303] |

**Chưa kiểm:** Không train lại mô hình trên 105.000 mẫu (theo QUY_UOC không train) nên không kiểm lại các chỉ số validation trong `models/final/*.json`; không chạy `python -m src.test`; không đọc toàn bộ nội dung 2 log train kích thước lớn (chỉ đọc phần đầu để xác nhận cấu hình), cấu hình run nguồn được đối chiếu qua JSON cùng tên; không kiểm các mục 3.3.5, 3.3.1, 3.3.2 và các chương khác (ngoài phạm vi được giao); không kiểm lại dữ liệu gốc hay các bước làm sạch/chia tập ngoài 6 dòng được dùng làm ví dụ (đọc từ bảng đã xử lý).
