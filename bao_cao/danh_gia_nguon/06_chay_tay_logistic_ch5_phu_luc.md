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

# Chương 5. Kết luận và hướng phát triển

## 5.1 Những kết quả đã triển khai được
**Đánh giá:** Tóm tắt đúng phạm vi dự án: hai chức năng, năm task, bốn mô hình (Random Forest, Lasso Regression, Softmax Regression, Logistic Regression — đúng `MAIN_ALGO` trong `src/config.py:113-116`), quy trình đầy đủ và ứng dụng nhập mẫu hoặc CSV. Nhận định về cách xếp danh sách đã khớp mã: danh sách đơn xếp theo tiền nguy cơ mất giảm dần (`src/huy_phong.py:35-49`), danh sách đánh giá xếp theo xác suất khẩn giảm dần (`app/trang_danh_gia.py:116`), cả hai trang đều có nút mở tệp CSV (`app/trang_huy_phong.py:157,174`, `app/trang_danh_gia.py:80,103`). Chỉ nên chỉnh câu "tự cài đặt bằng NumPy" cho chính xác về thư viện dùng kèm.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 123 | "Phần huấn luyện của cả bốn mô hình được tự cài đặt bằng NumPy." | Các lớp thuật toán đúng là tự viết, nhưng cài đặt còn dùng scipy.sparse (ma trận thưa), joblib (song song cho Random Forest) và TF-IDF của scikit-learn; chỉ nêu NumPy là chưa đủ | src/train_random_forest.py:9-11; src/train_logistic.py:12-14; src/train_lasso.py:12-14; src/train_softmax.py:12-14; src/train_decision_tree.py:12-14; src/features.py:10,83-86 | Gợi ý | "Phần huấn luyện của cả bốn mô hình được tự cài đặt bằng NumPy (dùng thêm scipy.sparse cho ma trận thưa, joblib để chạy song song cây; bước TF-IDF dùng TfidfVectorizer của scikit-learn)." |

**Cần thêm:** ghi rõ các thư viện dùng kèm trong câu về tự cài đặt.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 5.2 Mức độ hoàn thành mục tiêu
**Đánh giá:** Toàn bộ số trong Bảng 5.1 khớp `docs/validation_summary.md`, `docs/results_summary.md` và các tệp `models/final/*.json`; tôi đã tính lại từ dữ liệu và mô hình: F1 Task 1 = 0,7014 (baseline 0); nhóm Thấp 6,99% với ngưỡng thấp 0,2648 và nhóm Cao đúng 80,0% với ngưỡng cao 0,6457; macro-F1 Task 2 = 0,6985 (baseline 0,2321); MAE Task 3 = 0,4805 (baseline 0,9043); macro-F1 Task 4 = 0,7393 (baseline 0,2816); PR-AUC Task 5 = 0,7847 (baseline 0,0647); recall 0,9004, precision 0,5219. Cột "Mức độ" ghi "Đạt trên tập dùng để chọn ngưỡng" là trung thực với quy trình hiện tại. Chỉ nên thêm ngưỡng số để người đọc tự kiểm hai dòng Task 1.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 123 | Bảng 5.1: "Nhóm Thấp 6,99%, nhóm Cao 80,0%" | Đúng nhưng không nêu hai ngưỡng rủi ro đã chọn, người đọc không kiểm được từ bảng | tính lại trên 13.090 đơn validation với xac_suat_huy__random_forest.pkl: rate nhóm p ≤ low (low = 0,2648438) = 0,069914; precision nhóm p ≥ high (high = 0,6456850) = 0,800000; cờ `risk_level` dùng p ≤ low và p ≥ high (src/huy_phong.py:12-14) | Gợi ý | Thêm chú thích dưới bảng: "Ngưỡng Thấp = 0,2648 (tỷ lệ hủy thật dưới ngưỡng 6,99%), ngưỡng Cao = 0,6457 (precision nhóm trên ngưỡng 80,0%)." |

**Cần thêm:** chú thích hai ngưỡng rủi ro 0,2648 và 0,6457.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 5.3 Những hạn chế còn tồn tại
**Đánh giá:** Các nhận định về hạn chế đều có số liệu đứng sau và tôi đã kiểm lại: F1 Task 1 giảm 0,8598 → 0,7014 và macro-F1 Task 2 giảm 0,7915 → 0,6985; F1 lớp Vừa 0,5884 và Trung lập 0,5260 thấp nhất trong từng task; bộ dữ liệu chỉ có City Hotel và Resort Hotel, hai bảng dữ liệu không có khóa chung. Điểm quan trọng cần sửa: câu "Các mô hình đã chốt chưa được chấm trên tập test" đã lỗi thời — trong repo đã có lần chấm test ngày 2026-12-31 14:13 và bảng kết quả test cho cả 5 task. Hai nhận định định lượng khác đúng: gần một nửa số đánh giá bị gắn cờ không phải 1 sao (1201/2512 = 47,8%, trong đó 761 đánh giá 2 sao = 63,4%) và ở mức 1 sao mô hình dự đoán trung bình 1,8886 sao với MAE 0,8886 sao, cao nhất trong 5 mức sao.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 124 | "Các mô hình đã chốt chưa được chấm trên tập test, nên kết quả có thể lạc quan hơn thực tế." | Sai với trạng thái repo hiện tại: tập test đã được chấm một lần và có kết quả cho cả 5 task; câu này còn mâu thuẫn với yêu cầu của chính dự án là chấm test một lần sau khi chốt mô hình | models/final/test_done.json:1 ghi "2026-12-31 14:13:00"; docs/results_summary.md:1-35 có khối "Kết quả trên tập test" (Task 1 F1 0,6653; Task 2 macro-F1 0,6830; Task 3 MAE 0,4812; Task 4 macro-F1 0,7373; Task 5 PR-AUC 0,7818); models/logs/test/test__20261231-141239.log:1-25; models/final/test_metrics.json:35-40; src/test.py:46-49 | Sai | "Các mô hình đã chốt đã được chấm một lần trên tập test; kết quả thấp hơn nhẹ so với validation (F1 Task 1: 0,6653 so với 0,7014; macro-F1 Task 2: 0,6830 so với 0,6985; MAE Task 3: 0,4812 so với 0,4805; macro-F1 Task 4: 0,7373 so với 0,7393; PR-AUC Task 5: 0,7818 so với 0,7847), nên kết quả validation có phần lạc quan hơn thực tế." |
| 2 | 124 | "gần một nửa số đánh giá bị gắn cờ không phải đánh giá 1 sao. Phần lớn trong số này là đánh giá 2 sao." | Đúng nhưng nên nêu số cụ thể; tôi tính lại để xác nhận | chạy review_khan__logistic.pkl trên 22.500 dòng validation với ngưỡng 0,1366484: gắn cờ 2512 (TP 1311, FP 1201 → 47,81% không phải 1 sao); phân bố FP theo Rating: 2 sao 761 (63,4%), 3 sao 312, 4 sao 70, 5 sao 58 | Gợi ý | Thêm số: "(1201/2512, tức 47,8%; trong đó 761 đánh giá 2 sao, chiếm 63,4% số cờ nhầm)" |
| 3 | 124 | "dữ liệu đánh giá chỉ có tiếng Anh" | Chỉ kiểm được hình thức, không chứng minh được tuyệt đối ngôn ngữ | tệp data/raw/tripadvisor_hotel_reviews.csv: 150.000 dòng, 96,7% chỉ gồm ký tự ASCII, phần còn lại là ký tự lỗi mã hóa; không phát hiện văn bản tiếng Việt có dấu | Gợi ý | Giữ câu này, có thể thêm "hầu hết bằng tiếng Anh" cho thận trọng |

**Cần thêm:** số cụ thể cho nhận định về cờ khẩn báo nhầm (1201/2512; 761 đánh giá 2 sao).
**Cần bớt:** Không.
**Đoạn viết lại:** Đoạn viết lại thay đoạn [P1249] nguyên văn "Về mặt đánh giá, ... lạc quan hơn thực tế.": "Về mặt đánh giá, kết quả chưa thật sự độc lập do cấu hình, phép hiệu chỉnh và các ngưỡng đều được chọn trên cùng tập validation. Các mô hình đã chốt đã được chấm một lần trên tập test; kết quả thấp hơn nhẹ so với validation (F1 Task 1: 0,6653 so với 0,7014; macro-F1 Task 2: 0,6830 so với 0,6985; MAE Task 3: 0,4812 so với 0,4805; macro-F1 Task 4: 0,7373 so với 0,7393; PR-AUC Task 5: 0,7818 so với 0,7847), nên kết quả validation có phần lạc quan hơn thực tế."

## 5.4 Hướng cải tiến mô hình
**Đánh giá:** Các hướng cải tiến bám đúng hiện trạng dự án: lưới mặc định của Random Forest chỉ có `max_features`, `min_samples_leaf`, `class_weight` nên chưa thử `max_depth` (`src/config.py:125-126`) đúng như đề xuất; Lasso hiện có 10.004/10.004 hệ số khác 0 nên nhận định chưa loại được đặc trưng nào là đúng (`models/runs/so_sao/lasso_20261228-122152-009276.json`); việc chia nhóm đơn giống hệt nhau đã có trong `split_bookings` (`src/clean.py:92-97`). Riêng câu về việc chấm tập test cần sửa cho khớp trạng thái đã chấm test một lần (như mục 5.3), nếu không sẽ mâu thuẫn với chính repo.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 125 | "Để đánh giá độc lập, cần tách riêng một phần dữ liệu để hiệu chỉnh và chọn ngưỡng, sau đó chấm các mô hình đã chốt trên tập test." | Tập test đã được chấm một lần ngày 2026-12-31; câu này nên là khuyến nghị cho lần sau, kèm trạng thái hiện tại, để không mâu thuẫn với mục 5.3 và kết quả đã có | models/final/test_done.json:1; docs/results_summary.md:1-35; src/test.py:46-49 chặn chạy lại nếu không có --force | Nên sửa | "Để kết quả độc lập hơn, lần sau nên tách riêng một phần dữ liệu để hiệu chỉnh xác suất và chọn ngưỡng, rồi mới chấm các mô hình đã chốt trên tập test (hiện phép hiệu chỉnh và chọn ngưỡng đều làm trên tập validation)." |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

# Tài liệu tham khảo và Phụ lục A–D

## Tài liệu tham khảo
**Đánh giá:** Thông tin thư mục của [1], [3], [4], [6], [7], [8], [9] đúng tác giả, tên, nơi đăng và năm (đối chiếu với bản ghi xuất bản chuẩn của các bài này); hai nguồn dữ liệu [1], [2], [5] được trích đúng nơi dùng trong Chương 1 và Chương 3. Vấn đề lớn nhất: [6]–[9] không được trích dẫn ở bất kỳ đâu trong thân bài, chỉ nằm trong danh mục. Ngoài ra thứ tự số chưa theo thứ tự trích dẫn lần đầu và các nguồn trực tuyến thiếu ngày truy cập.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 126 | "[6] R. Tibshirani...; [7] T. Hastie...; [8] L. Breiman...; [9] L. Breiman..." | Bốn tài liệu [6], [7], [8], [9] không được trích dẫn lần nào trong thân bài (toàn bộ chương 1–5 chỉ có [1]–[5]) | rà toàn bộ văn bản trích từ .docx (van_ban/01.txt:8,12; 03.txt:64,104,581,809; 09.txt:8 là mọi vị trí có [n] trong thân bài; không có [6]–[9]); nội dung tương ứng có trong dự án: Lasso (src/train_lasso.py), cây quyết định (src/train_decision_tree.py), Random Forest (src/train_random_forest.py) | Thiếu | Thêm trích dẫn tại các mục đã có, không thêm đề mục mới: [9] ở 2.2.1 và 3.3.1/3.3.2; [8] ở 2.2.1 và 3.4/3.4.1; [6] ở 2.2.2; [7] ở 2.1.3 và 2.2.2–2.2.4 |
| 2 | 126 | Thứ tự [1] đến [9] trong danh mục | [5] được trích dẫn lần đầu ở Chương 1 (01.txt:12) và Chương 3 (03.txt:64) trước [3], [4] (lần đầu ở 03.txt:104), nên thứ tự số không theo thứ tự xuất hiện lần đầu như chuẩn IEEE | van_ban/01.txt:8,12; van_ban/03.txt:64,104,581,809; van_ban/09.txt:8 | Nên sửa | Đánh số lại theo thứ tự trích dẫn: [5] → [3], [3] → [4], [4] → [5] và cập nhật mọi vị trí trích dẫn; hoặc trích dẫn [3], [4] sớm hơn ở Chương 1 hoặc đầu Chương 2 |
| 3 | 126 | "[1] ... [Trực tuyến]. Truy cập tại: https://...; [2] Kaggle, "Hotel Booking Demand," không rõ năm...; [5] Kaggle, "Hotel Reviews" (joebeachcapital)..." | Ba nguồn trực tuyến [1], [2], [5] đều thiếu ngày truy cập; [2] lấy "Kaggle" làm tác giả thay vì người đăng và ghi "không rõ năm"; [5] thiếu năm và không dẫn bài báo của Jiwei Li và cộng sự | van_ban/06.txt:2,3,6; URL [2] chứa tên tài khoản jessemostipak; Chương 4 ghi nguồn gốc 878.561 đánh giá do Jiwei Li và cộng sự công bố, lọc còn 765.959 rồi lấy mẫu 150.000 (van_ban/04.txt:5) | Gợi ý | Bổ sung "Truy cập ngày ..." cho [1], [2], [5]; [2] ghi tác giả J. Mostipak, năm 2019; [5] ghi năm và thêm số liệu gốc 878.561 đánh giá, hoặc dẫn bài báo gốc nếu có |
| 4 | 126 | Đầu trang in "PHỤ LỤC" trên trang TÀI LIỆU THAM KHẢO | Đầu trang thể hiện "PHỤ LỤC" trong khi nội dung là danh mục tài liệu tham khảo, dễ hiểu nhầm tài liệu tham khảo nằm trong phụ lục | ảnh trang PDF 136 (trang in 126) | Gợi ý | Đổi đầu trang của trang tài liệu tham khảo thành "TÀI LIỆU THAM KHẢO" hoặc bỏ đầu trang nếu mẫu cho phép |

**Cần thêm:** trích dẫn [6]–[9] trong thân bài; ngày truy cập cho các nguồn trực tuyến; năm cho [2], [5].
**Cần bớt:** Không.
**Đoạn viết lại:** Đoạn viết lại thay hai mục [2] và [5] trong danh mục: "[2] J. Mostipak, “Hotel Booking Demand,” Kaggle, 2019. [Trực tuyến]. Truy cập ngày ... tại: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand. [5] Kaggle, “Hotel Reviews” (joebeachcapital). [Trực tuyến]. Truy cập ngày ... tại: https://www.kaggle.com/datasets/joebeachcapital/hotel-reviews. Dữ liệu gốc của Jiwei Li và cộng sự (878.561 đánh giá, sau khi lọc còn 765.959; nhóm lấy mẫu phân tầng 150.000 đánh giá): https://www.cs.cmu.edu/~jiweil/html/hotel-review.html."

## Phụ lục A. Source code
**Đánh giá:** Cây thư mục mô tả đúng các thành phần thực tế của repo (đối chiếu `git ls-files` và thư mục làm việc): app (8 tệp), bao_cao, data/raw (1 tệp được theo dõi), docs (3 tệp), models/final, models/runs, models/logs, reports/figures (7 hình), src (36 tệp), tests (2 tệp), README.md, requirements.txt, run_all.sh. Mọi đường dẫn trong Bảng PL.1 đều tồn tại và vai trò mô tả khớp mã nguồn. Chỉ nên bổ sung các tệp còn thiếu trong bảng và ghi chú các thư mục sinh ra khi chạy.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 127 | Bảng PL.1 (12 dòng thành phần) | Thiếu một số tệp có vai trò rõ ràng và được gọi trực tiếp trong Chương 4, Phụ lục C: src/eda_booking.py, src/eda_reviews.py, src/make_demo.py, src/test.py, src/interpret.py, src/report_utils.py, src/train_ridge.py, app/giao_dien.py, app/ui_common.py | `git ls-files src app` có 36 tệp src và 8 tệp app; các lệnh `python -m src.clean`, `python -m src.make_demo`, `python -m src.test` xuất hiện trong Chương 4 và Phụ lục C | Gợi ý | Thêm các dòng: src/eda_booking.py, src/eda_reviews.py (khảo sát dữ liệu); src/make_demo.py (tạo dữ liệu minh họa); src/test.py (chấm một lần tập test); app/giao_dien.py, app/ui_common.py (giao diện dùng chung); src/report_utils.py (sinh bảng markdown) |
| 2 | 127 | Cây thư mục "├── data/raw/ Dữ liệu đầu vào" | Cây không có .gitignore và không ghi chú data/processed, data/demo là thư mục sinh ra khi chạy (không commit), cũng như data/raw chỉ chứa hotel_bookings.csv còn tripadvisor_hotel_reviews.csv bị bỏ qua | .gitignore:1-2,19-20; `git ls-files data` chỉ trả về data/raw/hotel_bookings.csv; src/clean.py:13-14,161-170; src/make_demo.py:68-81; worktree data/raw chỉ có hotel_bookings.csv | Gợi ý | Thêm dòng dưới cây: "data/processed/ và data/demo/ do src.clean và src.make_demo tạo ra, không commit; data/raw/ có sẵn hotel_bookings.csv, còn tripadvisor_hotel_reviews.csv chép thêm theo Phụ lục C; models/final/ có thêm test_done.json và test_metrics.json ghi lần chấm test." |

**Cần thêm:** các tệp nêu trên vào Bảng PL.1 và ghi chú thư mục sinh ra.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## Phụ lục B. Link GitHub
**Đánh giá:** Link https://github.com/doantuan22/ML khớp đúng địa chỉ remote của kho mã (`git remote -v`: origin https://github.com/doantuan22/ML.git cho cả fetch và push). Câu giới thiệu ngắn gọn, đúng nội dung. Không có sai sót.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## Phụ lục C. Hướng dẫn cài đặt và thực thi
**Đánh giá:** Các lệnh và trình tự khớp với repo: `git clone`, `cd ML`, tạo venv, `pip install -r requirements.txt` (requirements.txt ghi Python 3.14 và ghim phiên bản cho tệp .pkl); `python -m src.clean`, `python -m pytest -q tests` (2 tệp kiểm thử), `python -m src.make_demo` sinh data/demo gồm upcoming_bookings.csv, demo_today.txt, reviews_batch.csv đúng mô tả; hai ứng dụng tự thêm thư mục gốc vào sys.path (`app/hotel_app.py:6`, `app/train_ui.py:16`) nên chạy từ thư mục gốc được; lệnh `python -m src.train_logistic` nhận đủ 22 cờ đúng như liệt kê, khớp từng giá trị với `params` trong `models/final/review_khan__logistic.json`, và dòng in ra bắt đầu bằng `review_khan` rồi đến run_id (`src/runs.py:174`); `src.validate` và `src.finalize` có `--task`, `--run` và `src.finalize` ghi đè tệp cùng tên (`src/runs.py:94-97`). Hai vấn đề: thiếu nguồn của tệp tripadvisor_hotel_reviews.csv 150.000 dòng (không có trong repo) và bỏ qua bước lọc trung gian khi mô tả cách lấy mẫu; nên nói rõ `run_all.sh` không chạy tập test.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 128 | "Bước 2. Chuẩn bị dữ liệu. Kho mã đã có data/raw/hotel_bookings.csv. Chép tệp tripadvisor_hotel_reviews.csv vào data/raw/." | Repo không chứa tệp tripadvisor_hotel_reviews.csv 150.000 dòng (bị .gitignore loại) và phụ lục không nói lấy tệp ở đâu, cũng không có script tạo tệp mẫu; người nhận repo sẽ không chạy được bước 3 | `git ls-files data` chỉ có data/raw/hotel_bookings.csv; .gitignore:2,19-20; worktree data/raw chỉ có hotel_bookings.csv; tệp local D:/ML/data/raw/tripadvisor_hotel_reviews.csv có 150.000 dòng, cột [Review, Rating], phân bố Rating 1..5 là 9707/10401/20229/48186/61477 | Thiếu | Bổ sung nguồn tải hoặc link chia sẻ của tệp tripadvisor_hotel_reviews.csv đã lấy mẫu (hoặc bổ sung script tạo mẫu từ bộ gốc [5] sau khi lọc với random_state = 42 như Chương 4 mô tả) |
| 2 | 128 | "chứa 150.000 đánh giá lấy mẫu phân tầng theo Rating từ bộ Hotel Reviews [5]" | Bỏ qua bước lọc trung gian: bộ gốc có 878.561 đánh giá, sau lọc còn 765.959 rồi mới lấy mẫu 150.000 | van_ban/04.txt:5 (Chương 4 mô tả 878.561 → 765.959 → 150.000, random_state 42) | Gợi ý | "chứa 150.000 đánh giá lấy mẫu phân tầng theo Rating (random_state = 42) từ 765.959 đánh giá còn lại sau khi lọc bộ Hotel Reviews [5]" |
| 3 | 129 | "Trong Bash, lệnh bash run_all.sh chạy khảo sát dữ liệu, làm sạch, chia tập, kiểm thử, huấn luyện theo lưới, đánh giá trên tập validation, chốt kết quả và tạo dữ liệu minh họa." | Đúng với run_all.sh nhưng phụ lục không nói rõ lệnh này không chấm tập test, trong khi README có ghi; người dùng dễ tưởng đã có kết quả test | run_all.sh:3,37; README.md:54; so với kết quả test đã chạy bằng `python -m src.test` (models/final/test_done.json:1) | Gợi ý | Thêm: "Lệnh này không chạy tập test; sau khi chốt mô hình, chấm tập test một lần bằng python -m src.test." |

**Cần thêm:** nguồn tệp 150.000 dòng; bước lọc 765.959 trước khi lấy mẫu; ghi chú run_all.sh không chạy tập test.
**Cần bớt:** Không.
**Đoạn viết lại:** Đoạn viết lại thay đoạn Bước 2 trong Phụ lục C: "Bước 2. Chuẩn bị dữ liệu. Kho mã đã có data/raw/hotel_bookings.csv. Chép tệp tripadvisor_hotel_reviews.csv (150.000 dòng, hai cột Review và Rating; liên hệ nhóm để lấy tệp hoặc tạo lại bằng script lấy mẫu phân tầng theo Rating với random_state = 42 từ 765.959 đánh giá còn lại sau khi lọc bộ Hotel Reviews [5]) vào data/raw/."

## Phụ lục D. Kết quả thực nghiệm bổ sung
**Đánh giá:** Toàn bộ số trong Bảng PL.2, PL.3, PL.4 tôi đã đối chiếu và khớp với `models/final/*.json`, `models/runs/*/*.json`, `docs/validation_summary.md`, `docs/results_summary.md` và mô hình pkl: Brier/log loss thô và đã hiệu chỉnh; trung vị sai số tuyệt đối Task 3 = 0,402261; hệ số/độ quan trọng nổi bật của 5 task khớp từng giá trị; thời gian train 130,0 s; 11,9 s; 59,6 s; 221,8 s; 97,2 s; số epoch chạy 37/84/104 trên 200; số đặc trưng 144/69/10.004/20.007/20.000; số lá 366.624 và 65.828; độ sâu cây Task 1 = 55, Task 2 giới hạn 12; epoch có J tốt nhất 32, 54, 69. Câu "Task 3 chạy trên một máy Windows 11 khác" cũng kiểm được qua nhật ký huấn luyện: Task 3 chạy trên Windows 11 bản 10.0.26100 với Python 3.14.6, bốn task còn lại trên Windows 11 bản 10.0.26300 với Python 3.14.10. Diễn đạt của phụ lục rõ, không có sai lệch số.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 131 | "Task 3 chạy trên một máy Windows 11 khác với bốn task còn lại." | Đúng nhưng thiếu chi tiết để người đọc đối chiếu; có thể ghi rõ bản Windows và phiên bản Python từ nhật ký | models/logs/so_sao/train__lasso__20261228-122019.log:6,8 (máy Windows-11-10.0.26100-SP0, python 3.14.6); models/logs/xac_suat_huy/train__random_forest__20261229-230402.log; models/logs/cam_xuc/train__softmax__20261230-001006.log; models/logs/review_khan/train__logistic__20261231-001320.log đều ghi Windows-11-10.0.26300-SP0, python 3.14.10 | Gợi ý | "Task 3 được huấn luyện trên một máy Windows 11 khác (Windows 11 10.0.26100, Python 3.14.6) so với bốn task còn lại (Windows 11 10.0.26300, Python 3.14.10)." |

**Cần thêm:** chi tiết bản Windows/phiên bản Python cho câu về máy của Task 3.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## Phạm vi đã kiểm
- **Văn bản đã đọc:** toàn bộ mục 3.3.5 và đoạn ghép Task 3–5 trong `van_ban/03.txt` (dòng 1045–1221), toàn bộ `van_ban/05.txt`, `06.txt`, `07.txt`, `08.txt`, `09.txt`, `10.txt`; đối chiếu với trích văn bản theo trang `bc_pdf.txt`.
- **Ảnh PDF đã xem:** trang PDF 92–103 (trang in 82–93: hết 3.3.5, gồm Bảng 3.80–3.91 và công thức) và trang PDF 133–141 (trang in 123–131: toàn bộ Chương 5, Tài liệu tham khảo, Phụ lục A–D, Bảng PL.1–PL.4). Đã phóng to công thức TF-IDF trang 94 và các công thức trang 95 để kiểm ký hiệu.
- **Tính lại phần chạy tay (script tạm trong scratchpad, không commit):** đọc `D:/ML/data/processed/reviews_clean.parquet` (150.000 dòng; train 105.000, val 22.500, test 22.500); xác nhận D1–D6 tại index 14283, 55150, 74304, 108210, 137415, 137991 (đều split = train, nhãn 0/1/1/0/1/0); chạy `TfidfVectorizer(min_df=3, max_features=20000, ngram_range=(1,2), sublinear_tf=True)` trên 6 đánh giá; chạy đúng lớp `LogisticRegressionGD` của `src/train_logistic.py` (learning_rate 0.5, adaptive, batch_size 3, momentum 0.9, epochs 200, tol 1e-4, n_iter_no_change 5, alpha 1e-5, l1_ratio 0.0, random_state 42, shuffle True, fit_intercept True) và một bản chép tay từng bước để lấy giá trị trung gian. Kết quả khớp báo cáo: từ vựng great, hotel, is, not (df 3,3,3,3; tổng xuất hiện 5,3,4,3; idf 1,559616); ma trận TF-IDF khớp 24 ô; thứ tự xáo trộn epoch 1 = D4,D3,D6,D5,D2,D1 và epoch 2 = D3,D5,D1,D2,D4,D6; J epoch 1 = 0,563480; J epoch 2 = 0,370179; các bảng 3.84–3.90 khớp (ví dụ epoch 47 J = 0,003223; epoch 48 J = 0,003206 là J_min; dừng epoch 88 với η = 1,28·10^(−6) và η/5 = 2,56·10^(−7) ≤ 10^(−6)); w cuối [−6,39626675; 5,60163703; −2,35409439; 5,60163703], b = −0,12358407; giả lập đúng 88 epoch, best_epoch 48.
- **Đối chiếu mã nguồn:** `src/train_logistic.py` (sigmoid cắt z, BCE, đạo hàm có phạt L2, Momentum, điều kiện adaptive/dừng, giữ tham số), `src/fit.py`, `src/log_run/gradient_descent.py`, `src/features.py` (tfidf_vectorizer, TextFeatures), `src/config.py` (URGENT_MAX_RATING, STAR_NEGATIVE/POSITIVE, URGENT_RECALL, MAIN_ALGO, GRIDS), `src/tasks.py`, `src/clean.py`, `src/labels.py`, `src/danh_gia.py`, `src/huy_phong.py`, `src/metrics.py`, `src/calibrate.py`, `src/finalize.py`, `src/runs.py`, `src/validate.py`, `src/test.py`, `src/make_demo.py`, `app/hotel_app.py`, `app/train_ui.py`, `app/mo_hinh.py`, `app/trang_danh_gia.py`, `app/trang_huy_phong.py`, `app/giao_dien.py`, `app/ui_common.py`, `app/trang_mo_hinh.py`.
- **Đối chiếu mô hình/kết quả:** nạp `models/final/*.pkl` và `models/final/*.json`, `models/runs/*/*.json`, `docs/validation_summary.md`, `docs/results_summary.md`, `models/final/test_done.json`, `models/final/test_metrics.json`, `models/logs/test/test__20261231-141239.log`. Dự đoán lại dòng 10537: Task 3 = 4,5973718; Task 4 (Tiêu cực, Trung lập, Tích cực) = 0,001637; 0,059230; 0,939133; Task 5 = 0,0069061; mô hình chạy tay = 0,0014717. Kiểm hệ số/độ quan trọng Bảng PL.3 cho cả 5 task = khớp.
- **Tính lại các số Chương 5 trên validation:** train/val của mô hình chốt (Task 1 0,859843/0,701360; Task 2 0,791546/0,698525); nhóm Thấp 0,069914 (<= ngưỡng thấp 0,2648438), nhóm Cao precision 0,800000 (>= ngưỡng cao 0,6456850); Task 5 gắn cờ 2512, TP 1311, FP 1201 (47,81% không phải 1 sao; trong FP: 2 sao 761, 3 sao 312, 4 sao 70, 5 sao 58); Task 3 theo mức sao: Rating 1 dự đoán trung bình 1,8886, MAE 0,8886 (cao nhất); Lasso 10.004/10.004 hệ số khác 0.
- **Đối chiếu repo:** `git remote -v` (origin https://github.com/doantuan22/ML.git); `git ls-files` theo thư mục (app 8, bao_cao, data 1, docs 3, models 137, reports 7, src 36, tests 2, README.md, requirements.txt, run_all.sh); `.gitignore`; thư mục `data/raw` trong worktree; `data/raw/tripadvisor_hotel_reviews.csv` đọc từ `D:/ML/data/raw` (150.000 dòng, cột Review/Rating, không trùng nội dung, phân bố Rating 1..5 = 9707/10401/20229/48186/61477, 96,7% ASCII); `requirements.txt`; `README.md`; `run_all.sh`; các tham số dòng lệnh kiểm bằng cách đọc `argparse` của `src/runs.py:150-176`, `src/validate.py:123-134`, `src/finalize.py:132-146` và đối chiếu `models/final/review_khan__logistic.json`. Không sửa code, không sửa báo cáo, không train, không chạy `python -m src.test`, không chạy ứng dụng đồ họa.
- **CHƯA KIỂM:** (1) thông tin trực tuyến của [1]–[9] (URL, DOI, năm đăng) — phiên làm việc không truy cập web, nên chỉ đối chiếu với bản ghi xuất bản đã biết và nội dung dùng trong dự án; (2) nguồn gốc thật của tệp `tripadvisor_hotel_reviews.csv` 150.000 dòng so với bộ Hotel Reviews [5] trên Kaggle/CMU; (3) nội dung kiểm thử thực tế của `tests/test_chuc_nang.py`, `tests/test_no_leakage.py` (chỉ xác nhận tệp tồn tại, không chạy pytest); (4) hành vi giao diện đồ họa khi mở thực tế (chỉ đọc mã nguồn); (5) khả năng truy cập của link GitHub từ máy khác (chỉ đối chiếu remote cấu hình trong repo); (6) thứ tự xáo trộn của 105.000 đánh giá thật khi huấn luyện mô hình chốt (chỉ kiểm được phần chạy tay 6 đánh giá và lịch sử epoch đã lưu).
