# Mục 3.3.5. Nhận diện đánh giá khẩn với Logistic Regression

## 3.3.5 Nhận diện đánh giá khẩn với Logistic Regression
**Đánh giá:** Mục trình bày đầy đủ dữ liệu chạy tay, TF-IDF, sáu bước cập nhật, các bảng trung gian, ví dụ dòng 10537 và phần ghép Task 3–5, đủ độ sâu để người đọc theo dõi từng bước. Tôi đã dựng script tạm và chạy lại đúng lớp `LogisticRegressionGD` của `src/train_logistic.py` trên sáu đánh giá: từ vựng, idf (1,559616), ma trận TF-IDF, thứ tự xáo trộn hai epoch đầu, toàn bộ z, ŷ, e, đạo hàm, cập nhật Momentum, hàm mục tiêu, learning rate, giới hạn dừng epoch 88 và tham số cuối đều khớp tuyệt đối với báo cáo. Bảng 3.81 khớp 100% tham số trong `models/final/review_khan__logistic.json` và `models/runs/review_khan/logistic_20261231-001320-837884.json`. Điểm cần chỉnh: ghi chú "thực tế dừng ở epoch 88" của Bảng 3.81 chỉ đúng cho mô hình chạy tay (mô hình chốt dừng epoch 104, lệch với Bảng PL.4); "Số từ" của D3 chỉ tính theo khoảng trắng; nên nêu rõ việc cắt z về đoạn [-35; 35] trong sigmoid.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 83 | Bảng 3.81, dòng "Số epoch tối đa": "Giữ nguyên, thực tế dừng ở epoch 88" | Ghi chú đặt chung cho cả hai cột nhưng chỉ đúng với mô hình chạy tay; mô hình đã chốt dừng ở epoch 104, dễ mâu thuẫn với Bảng PL.4 (104/200) | tính lại chạy tay: 88 epoch, best_epoch 48; models/runs/review_khan/logistic_20261231-001320-837884.json: `fit.epochs_run` = 104; models/final/review_khan__logistic.json: params khớp cột "Mô hình đã chốt" | Nên sửa | Ghi chú: "Giữ nguyên; mô hình chạy tay dừng ở epoch 88, mô hình đã chốt dừng ở epoch 104" |

**Cần thêm:** ghi rõ trong Bảng 3.81 rằng epoch 88 là của mô hình chạy tay, epoch 104 là của mô hình đã chốt.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Mô tả dữ liệu đầu vào
**Đánh giá:** Nêu đúng Task 5 là phân loại nhị phân với nhãn 1 khi đánh giá 1 sao (`URGENT_MAX_RATING = 1`, `src/config.py:37`, `src/labels.py:28-29`), đúng cách chọn 6 mẫu từ tập train. Nội dung, số sao và nhãn của D1–D6 khớp dữ liệu `reviews_clean.parquet`; sáu đánh giá thật sự dài trong khoảng 5–15 từ. Tôi chỉ thấy hai lỗi nhỏ về quy ước đếm từ và cách ghi chỉ số dòng.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 82 | Bảng 3.80, cột "Dòng": 14283, 55150, 74304, 108210, 137415, 137991 | Không nêu "Dòng" là chỉ số dòng (0-based) của bảng nào; đọc kỹ thì không trừu tượng nhất, người đọc dễ hiểu là dòng của tệp CSV gốc hoặc số thứ tự đánh giá | `reviews_clean.parquet` (150.000 dòng, chỉ số 0-based): index 14283, 55150, 74304, 108210, 137415, 137991 khớp đúng chữ D1–D6, lần lượt Rating 5,1,1,5,1,4 và đều `split = train` | Gợi ý | Thêm ngay dưới Bảng 3.80: "Dòng là chỉ số dòng (bắt đầu từ 0) trong bảng reviews_clean." |
| 2 | 82 | Bảng 3.80, D3 "Số từ 10" | D3 viết dính nhiều chỗ ("hotel!!!!!next", "bathroom,not") nên đếm theo khoảng trắng ra 10; số từ thực tế theo tokenizer của TfidfVectorizer là 15 | đếm D3: tách khoảng trắng = 10, `re.findall(r"\b\w+\b", text.lower())` = 15; TfidfVectorizer mặc định `token_pattern = (?u)\b\w\w+\b` (src/features.py:83-86); các mẫu khác đếm hai cách đều trùng giá trị báo cáo (15, 14, 15, 11, 13) | Gợi ý | Sửa "Số từ" của D3 thành 15 (vẫn trong khoảng 5–15 từ) |

**Cần thêm:** ghi chú quy ước "Dòng" cho Bảng 3.80 (và thống nhất với chỗ "dòng 10537" ở mục Giải thích cách mô hình tạo ra kết quả đầu ra).
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Tiền xử lý: TF-IDF
**Đánh giá:** Công thức f_ij = 1 + ln(tf_ij) khớp `sublinear_tf=True`; idf_j = 1 + ln((1+m)/(1+df_j)) khớp mặc định `smooth_idf=True` của scikit-learn; chuẩn hóa L2 trong công thức x_ij = f_ij·idf_j / sqrt(Σ_h (f_ih × idf_h)^2) đúng. Bảng 3.82 (df, tổng lần xuất hiện, idf), Bảng 3.83 và hai ví dụ D2, D6 tôi tính lại đều khớp từng ô: idf = 1 + ln(7/4) = 1,559616; D1 [0,5085; 0; 0,8610; 0]; D5 [0; 0,5774; 0,5774; 0,5774]; D6 [1; 0; 0; 0]. Diễn đạt rõ, đúng thứ tự từ vựng great, hotel, is, not.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Bước 1: Khởi tạo tham số
**Đánh giá:** Khởi tạo w = v_w = [0; 0; 0; 0], b = v_b = 0 đúng `src/train_logistic.py:144-146`. Hai thứ tự mini-batch được nêu khớp đúng `np.random.default_rng(42).permutation(6)` dùng trong `src/train_logistic.py:147,161`: epoch 1 cho D4, D3, D6, D5, D2, D1 và epoch 2 cho D3, D5, D1, D2, D4, D6. Không phát hiện sai sót.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Bước 2: Tính điểm và xác suất bằng hàm Sigmoid
**Đánh giá:** Công thức z_i = Σ x_ij·w_j + b và ŷ_i = σ(z_i) = 1/(1 + e^(−z_i)) đúng. Các giá trị epoch 1 mini-batch 1 (z = [0; 0; 0], ŷ = [0,5000; 0,5000; 0,5000]) và mini-batch 2 (w = [−0,1423; 0,0589; −0,0589; 0,0589], b = −0,0833, z = [−0,0493; 0,0000; −0,2064], ŷ = [0,4877; 0,5000; 0,4486]) tôi tính lại khớp hoàn toàn. Chỉ nên ghi thêm chi tiết cài đặt cắt z để tránh tràn số.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 85 | "ŷ_i = σ(z_i) = 1/(1 + e^(−z_i))" | Công thức bỏ chi tiết cài đặt: mã cắt z về đoạn [−35; 35] trước khi tính e^(−z) | src/train_logistic.py:57-58: `sigmoid(z) = 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))` | Gợi ý | Thêm câu sau công thức: "Trong cài đặt, z được cắt về đoạn [−35; 35] trước khi tính hàm mũ để tránh tràn số." |

**Cần thêm:** một câu ghi chú việc cắt z trong đoạn [−35; 35].
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Bước 3: Tính Cross-entropy nhị phân
**Đánh giá:** Định nghĩa p_i = min(1 − 10^(−15), max(10^(−15), ŷ_i)) và BCE = −(1/m)·Σ [y_i·ln p_i + (1 − y_i)·ln(1 − p_i)] khớp đúng `ham_mat_mat` trong `src/train_logistic.py:88-91` khi trọng số mẫu bằng 1. BCE được tính trên toàn bộ m đánh giá sau mỗi epoch đúng như mã (`fit`, dòng 171). Giá trị epoch 1 (0,563479) và epoch 2 (0,370170) khớp khi tính lại.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Bước 4: Tính đạo hàm theo hệ số và hệ số chặn
**Đánh giá:** e_i = ŷ_i − y_i; g_w = X_B^T·e/m_B + α·w; g_b = (1/m_B)·Σ e_i khớp `dao_ham` (`src/train_logistic.py:97-102`) với l1_ratio = 0 nên α·(1 − l1_ratio)·w = α·w. Mức phạt L2 chỉ tác động lên w, không tác động lên b đúng như mã. Tất cả giá trị epoch 1 và epoch 2 (Bảng 3.85) đã tính lại khớp: ví dụ epoch 2 mini-batch 1 g_w = [0,0709; −0,1940; 0,0294; −0,1940], g_b = −0,1638.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Bước 5: Cập nhật tham số bằng Momentum
**Đánh giá:** Công thức v_w ← μ·v_w − η·g_w; w ← w + v_w; v_b ← μ·v_b − η·g_b; b ← b + v_b khớp đúng `cap_nhat` (`src/train_logistic.py:105-113`), gồm cả việc vận tốc dùng gradient của bước hiện tại. Các số epoch 1 (v_w = [−0,1423; 0,0589; −0,0589; 0,0589], b = −0,0833), epoch 2 (Bảng 3.86, 3.87) và cuối cùng đều khớp.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Bước 6: Tính hàm mục tiêu và điều chỉnh learning rate sau mỗi epoch
**Đánh giá:** Công thức J = BCE + (α/2)·Σ w_j^2 khớp `dieu_chuan` với l1_ratio = 0 (`src/train_logistic.py:93-94,172`). Điều kiện cải thiện J < J_min − tol (tol = 0,0001), chia η cho 5 khi 5 epoch liên tiếp không cải thiện và η/5 > 10^(−6), ngược lại dừng, bộ đếm về 0 khi cải thiện hoặc khi η giảm — tất cả khớp `src/train_logistic.py:188-201`. Số sau epoch 1 (BCE 0,563479; J 0,563480) và epoch 2 (BCE 0,370170; J 0,370179) khớp khi tính lại.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 87 | "Sau epoch 1, với nhãn thật y = [0; 1; 1; 0; 1; 0]" | Các dãy z, ŷ, BCE bên dưới xếp theo thứ tự D1, D2, ..., D6 trong khi epoch 1 duyệt theo thứ tự D4, D3, D6, D5, D2, D1; mục không nói rõ nên dễ tưởng nhầm z đầu tiên là của D4 | tính lại từ w = [−0,3083; 0,2202; −0,1270; 0,2202], b = −0,0644 cho D1..D6 ra đúng z = [−0,3305; 0,2470; 0,2470; −0,3722; 0,1165; −0,3727]; BCE trong mã lấy trên toàn bộ X, y theo thứ tự gốc (src/train_logistic.py:171) | Gợi ý | Thêm "xếp theo thứ tự D1, D2, ..., D6" ngay trước dòng y |

**Cần thêm:** ghi rõ thứ tự D1..D6 của các dãy giá trị sau epoch 1.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Kết quả trung gian của epoch 2
**Đánh giá:** Bảng 3.84 (z_i, ŷ_i, e_i) và Bảng 3.85 (g_w1..g_w4, g_b) khớp từng ô; tôi tính lại được đúng 0,2470; 0,5614; −0,4386 cho D3, 0,6884; 0,6656; −0,3344 cho D2, −0,4577; 0,3875; 0,3875 cho D4, −0,4586; 0,3873; 0,3873 cho D6. Bảng 3.86 và 3.87 khớp cả ba cột giá trị cũ, vận tốc cũ và vận tốc mới (ví dụ w1: −0,3083; −0,1661; 0,0709; −0,1849; −0,4932 ở mini-batch 1 và −0,4932; −0,1849; 0,2204; −0,2766; −0,7698 ở mini-batch 2). Giá trị cuối epoch 2 khớp bảng 3.87 và 3.90: w = [−0,7698; 0,7196; −0,3171; 0,7196], b = 0,0502.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Kết quả trung gian đến khi dừng
**Đánh giá:** Bảng 3.88, 3.89, 3.90 khớp khi chạy lại: 88 epoch, lr lần lượt 0,5 → 0,1 (từ epoch 48) → 0,02 (58) → 0,004 (63) → 0,0008 (68) → 0,00016 (73) → 0,000032 (78) → 0,0000064 (83) → 0,00000128 (88); J tốt nhất 0,003206 tại epoch 48; dừng epoch 88 vì bộ đếm bằng 5 và η/5 = 2,56·10^(−7) ≤ 10^(−6) đúng mã. Mô hình giữ tham số epoch cuối vì early_stopping = False và không phân kỳ đúng `src/train_logistic.py:207-208`. Chỉ nên làm rõ câu về "epoch có J tốt nhất" vì w của epoch 48 khác w epoch cuối.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 91 | "không khôi phục tham số của epoch có J tốt nhất: w = [−6,3963; 5,6016; −2,3541; 5,6016] và b = −0,1236." | Câu không nêu epoch 48 là epoch có J tốt nhất và đặt ngay sau "epoch có J tốt nhất" các số của epoch cuối (Bảng 3.90 cho thấy epoch 48 có w = [−6,3540; 5,5621; −2,3454; 5,5621], b = −0,1248), dễ đọc nhầm | chạy tay và models/runs/review_khan/logistic_20261231-001320-837884.json `fit.best_epoch` = 48; J_min = 0,00320595; tham số cuối [−6,39626675; 5,60163703; −2,35409439; 5,60163703], b = −0,12358407; src/train_logistic.py:207-208 | Gợi ý | Viết: "không khôi phục tham số của epoch có J tốt nhất (epoch 48, J = 0,003206); mô hình dùng bộ tham số của epoch cuối: w = [−6,3963; 5,6016; −2,3541; 5,6016] và b = −0,1236." |

**Cần thêm:** nêu epoch 48 là epoch có J tốt nhất trong câu p91.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Giải thích cách mô hình tạo ra kết quả đầu ra
**Đánh giá:** Mô tả quy trình dự đoán (TF-IDF theo từ vựng đã học → tính z → Sigmoid → so ngưỡng) đúng; ví dụ dòng 10537 đúng là đánh giá 5 sao (nhãn không khẩn) trong tập validation. Các số tính lại khớp: idf1 = 1,5596; x = [1; 0; 0; 0]; z = −6,5199; ŷ = 0,0014717 (báo cáo làm tròn 0,0015) < 0,1366; mô hình đã chốt cho p = 0,0069061 < 0,1366. Cần sửa cách gọi "dòng 10537 của tập validation" và nên bổ sung bước chuẩn hóa văn bản của ứng dụng.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 91 | "đánh giá ở dòng 10537 của tập validation" | 10537 là chỉ số dòng (0-based) trong bảng reviews_clean 150.000 dòng; dòng này có split = val và là dòng thứ 1565 (1-based) của riêng tập validation. Nếu hiểu là dòng thứ 10537 của tập validation thì đó là đánh giá khác ("having read a view negative reviews...") | `reviews_clean.parquet`: index 10537 có Review = "rooms very clean. service was great. wish they had movies to order on cable.", Rating = 5, urgent = 0, split = val; vị trí trong val = 1564 (0-based) | Nên sửa | "đánh giá ở dòng 10537 của bảng reviews_clean (thuộc tập validation, dòng thứ 1565 trong tập validation)" |
| 2 | 91 | "mô hình chuyển văn bản thành vectơ TF-IDF theo từ vựng đã học" | Ứng dụng chuẩn hóa văn bản trước khi TF-IDF (chữ thường, đổi nháy cong, đưa phủ định về "not"), mục chưa nêu | src/danh_gia.py:28-29 gọi `normalize_text` rồi `predict`/`transform`; src/clean.py:122-127 | Gợi ý | Thêm: "Văn bản được chuẩn hóa (chữ thường, đưa phủ định về 'not') rồi chuyển thành vectơ TF-IDF theo từ vựng đã học..." |
| 3 | 91 | "Mô hình nhỏ cho xác suất 0,0015 < 0,1366" | Con số đúng nhưng đã làm tròn 4 chữ số thập phân; nếu muốn khớp độ chính xác 6 chữ số đang dùng cho mô hình đã chốt (0,006906) thì nên ghi thêm giá trị chưa làm tròn | tính lại: ŷ = 1/(1 + e^6,5199) = 0,0014717 | Gợi ý | Ghi "0,001472" hoặc "0,0014717" thay cho "0,0015" |

**Cần thêm:** một vế về chuẩn hóa văn bản trước TF-IDF.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.5 — Ghép kết quả của Task 3, Task 4 và Task 5
**Đánh giá:** Kết quả ba mô hình đã chốt trên dòng 10537 đều tính lại khớp: Task 3 (Lasso) 4,597372 sao (báo cáo 4,5974); Task 4 (Softmax) Tiêu cực 0,001637, Trung lập 0,059230, Tích cực 0,939133 (báo cáo 0,0016; 0,0592; 0,9391); Task 5 (Logistic) 0,0069061 < 0,1366 nên không khẩn. Bảng 3.91 khớp đúng ba điều kiện trong `find_conflict` (`src/danh_gia.py:10-18`) với ngưỡng `STAR_POSITIVE = 3.5`, `STAR_NEGATIVE = 2.5` (`src/config.py:103-104`): cả ba vế đều cho kết quả Sai. Diễn đạt gọn và đủ ý, không có sai lệch.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

