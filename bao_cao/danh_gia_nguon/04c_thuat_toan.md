# Chương 3. Mục 3.4 Thuật toán

## 3.4 Thuật toán (Algorithm)
**Đánh giá:** Đoạn dẫn mở đầu mục 3.4 giới thiệu chính xác hai giai đoạn (huấn luyện và dự đoán), liệt kê đúng thuật toán của từng task và quy ước ký hiệu phép gán `←` trong giả mã. Không có sai lệch về mặt kỹ thuật.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 92 | [P1042]: "Thuật toán gồm hai giai đoạn..." | Không phát hiện sai lệch | `bc_pdf.txt` trang 92, `src/train_*.py`, `src/huy_phong.py`, `src/danh_gia.py` | Gợi ý | Giữ nguyên |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.4.1 Thuật toán huấn luyện
**Đánh giá:** Các công thức (3.3), (3.4), (3.5), (3.6), Bảng 3.92, lưu đồ Hình 3.4 và các Thuật toán 1–4 trình bày có hệ thống, sát với mã nguồn tự cài đặt trong `src/train_decision_tree.py`, `src/train_random_forest.py`, `src/train_lasso.py`, `src/train_softmax.py`, `src/train_logistic.py` và `src/finalize.py`. Công thức Sigmoid Calibration (3.6) đã được đối chiếu với cài đặt nội bộ của `scikit-learn 1.10.0` (`LogitLink` + `expit(-(aT + b))`) và hoàn toàn chính xác. Tuy nhiên, có một chỗ ký hiệu s_i hiển thị lệch cỡ chữ ở dòng 09 của Thuật toán 3 và một số chi tiết biên (ngưỡng phân kỳ `J > 10^12`, sai số tie-break `10^-12`, làm tròn trung điểm trong cây, chuẩn hóa tổng 3 xác suất về 1 ở Thuật toán 4) nên được bổ sung để giả mã và lưu đồ chặt chẽ tuyệt đối.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 96 | Thuật toán 3, dòng 09: công thức g_b | Ký hiệu s_i ở mẫu số của g_b hiển thị to hơn hẳn s_i trong g_W, trông như chữ hoa S_i | ảnh trang in 96 | Nên sửa | Mở công thức bằng MathType, đặt lại cỡ chữ để hai mẫu số giống nhau |
| 2 | 93 | Thuật toán 1, dòng 01–02: `w_c = m / (K m_c)` và `k ← max(1, ⌊0,33d⌋)` | Cố định riêng cho cấu hình đã chốt (`class_weight="balanced"`, `max_features=0.33`) thay vì tham số tổng quát; ngoài ra dòng 12–14 chưa nêu ngưỡng phân biệt làm tròn trung điểm (`t = a` nếu `(a+b)/2` làm tròn thành `b`), sai số so sánh `+ 10^-12` và điều kiện `min_impurity_decrease` | `src/train_decision_tree.py:72-73, 95-100, 118-121, 146` | Gợi ý | Ghi chú rõ Thuật toán 1 trình bày theo thiết lập đã chốt của Task 1 và Task 2 |
| 3 | 94 | Hình 3.4(b), nhánh `Còn epoch? -> Không -> Giữ W, b của epoch cuối` và nhánh `Phân kỳ? -> Có -> Khôi phục W, b tốt nhất đã lưu` | Lưu đồ chưa thể hiện bước cuối cùng của Lasso (đổi `W, b` từ thang chuẩn hóa z-score về đơn vị sao ở dòng 21 Thuật toán 3) và ghi cứng `5 epoch` thay cho `r epoch` | `p104.png`, `src/train_lasso.py:179-181` | Thiếu | Bổ sung chú thích bước quy đổi đơn vị sao cho Lasso (hoặc thêm một khối sau nhánh kết thúc nếu trình bày chung) và thay `5` bằng `r (= 5)` |
| 4 | 97 | Thuật toán 3, dòng 15: `Nếu J phân kỳ: khôi phục W, b tốt nhất đã lưu và dừng.` | Chưa định nghĩa tiêu chí phân kỳ cụ thể trong mã nguồn (`J` không hữu hạn hoặc `J > 10^12`) | `src/train_lasso.py:148`, `src/train_softmax.py:175`, `src/train_logistic.py:177` | Thiếu | Sửa thành "Nếu J không hữu hạn hoặc J > 10^12 (phân kỳ): khôi phục W, b tốt nhất đã lưu và dừng." |
| 5 | 95 | Thuật toán 2, dòng 01–04 | Trong mã nguồn, hạt giống sinh cho mỗi cây vừa dùng lấy mẫu Bootstrap vừa sinh hạt giống con cho cây đó; đồng thời rừng còn tính trung bình độ quan trọng đặc trưng qua `B` cây | `src/train_random_forest.py:42-45, 78` | Gợi ý | Có thể bổ sung 1 câu chú thích sau Thuật toán 2 về cách tính `feature_importances_` trung bình qua `B` cây |
| 6 | 98 | Thuật toán 4, dòng 02 và 08 | Trong giả mã chưa nhắc lại bước chuẩn hóa ba xác suất của Task 2 bằng cách chia cho tổng của chúng (dù đoạn [P1069] trang 97 có nêu) | `p107.png` [P1069], `p108.png`, `sklearn.calibration._CalibratedClassifier.predict_proba` | Gợi ý | Thêm chú thích "chuẩn hóa tổng ba xác suất về 1" ngay ở dòng 02 hoặc dòng 08 của Thuật toán 4 |

**Cần thêm:**
- Chỉnh cỡ chữ s_i ở mẫu số của g_b (dòng 09 Thuật toán 3).
- Nêu rõ điều kiện phân kỳ (`J` không hữu hạn hoặc `J > 10^12`) ở dòng 15 Thuật toán 3.
- Bổ sung bước đổi đơn vị sao cho Lasso trong Hình 3.4(b) hoặc chú thích dưới hình.
**Cần bớt:** Không.
**Đoạn viết lại:** (Thay dòng 15 trong Thuật toán 3, trang 97):

- Dòng 15: `Nếu J không hữu hạn hoặc J > 10^12 (phân kỳ): khôi phục W, b tốt nhất đã lưu và dừng.`

## 3.4.2 Thuật toán dự đoán cho dữ liệu mới
**Đánh giá:** Các Thuật toán 5, 6 và 7 phản ánh chính xác quy trình suy luận một mẫu, ghép Task 1–2 cho đơn đặt phòng (`src/huy_phong.py`) và ghép Task 3–4–5 cho đánh giá (`src/danh_gia.py`). Ngưỡng và thứ tự kiểm tra điều kiện trong Thuật toán 6 và Thuật toán 7 trùng khớp từng dòng với mã nguồn. Chỉ còn một vài điểm nhỏ về chi tiết cài đặt (như cắt `z` trong đoạn `[-35, 35]` ở hàm Sigmoid, chuẩn hóa tổng xác suất về 1 ở Task 2, sắp xếp theo `p_urgent` giảm dần trên màn hình danh sách đánh giá, và kiểm tra từ vựng Task 4 trên màn hình một đánh giá) có thể bổ sung ngắn gọn để nối liền thuật toán lõi với lớp ứng dụng.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 99 | Thuật toán 5, dòng 07: `Trả về p_hat sau khi hiệu chỉnh bằng Sigmoid Calibration.` | Ký hiệu `p_hat` dễ nhầm với xác suất thô trước hiệu chỉnh (trong công thức (3.6) trang 97 ký hiệu sau hiệu chỉnh là `p`, trước hiệu chỉnh là `p_hat`); đồng thời với Task 2 còn có bước chuẩn hóa 3 xác suất sau hiệu chỉnh cho tổng bằng 1 | `p107.png` eq (3.6), `p109.png` dòng 06–07 | Nên sửa | Đổi dòng 07 thành "Tính xác suất đã hiệu chỉnh p bằng Sigmoid Calibration (và chuẩn hóa tổng về 1 nếu có 3 lớp), rồi trả về p." |
| 2 | 99 | Thuật toán 5, dòng 10: `Logistic: trả về xác suất khẩn 1 / (1 + e^{-z}).` | Trong mã nguồn, `z` được giới hạn trong đoạn `[-35, 35]` trước khi lấy hàm mũ để tránh tràn số | `src/train_logistic.py:59` | Gợi ý | Giữ nguyên công thức toán học trong giả mã hoặc chú thích ngắn việc cắt `z` trong `[-35, 35]` khi cài đặt |
| 3 | 100 | Thuật toán 7, dòng 01 và 13 | Dòng 01 chưa nhắc thao tác bỏ ký tự gạch dưới/điều khiển và thu gọn khoảng trắng trong `normalize_text`; dòng 13 nêu trả về theo thứ tự đầu vào (đúng với `predict_reviews`), nhưng cần phân biệt với màn hình Tổng hợp đánh giá của ứng dụng vốn sắp xếp lại theo `u` giảm dần và màn hình một đánh giá kiểm tra từ vựng Task 4 trước khi gọi dự đoán | `src/clean.py:114-127`, `src/danh_gia.py:21-36`, `app/trang_danh_gia.py:42, 99` | Gợi ý | Thêm 1 câu chú thích dưới Thuật toán 7 nêu rõ giao diện Tổng hợp đánh giá sắp xếp danh sách theo `u` giảm dần và giao diện một đánh giá kiểm tra từ điển Task 4 trước khi phân tích |

**Cần thêm:**
- Đổi ký hiệu đầu ra ở dòng 07 Thuật toán 5 từ `p_hat` sang `p` cho thống nhất với công thức (3.6) và nhắc chuẩn hóa tổng bằng 1 cho Task 2.
**Cần bớt:** Không.
**Đoạn viết lại:** (Thay dòng 07 Thuật toán 5, trang 99):
- Dòng 07: `Trả về p sau khi hiệu chỉnh p_hat bằng Sigmoid Calibration (với bài toán 3 lớp, chia mỗi lớp cho tổng ba lớp để tổng bằng 1).`

