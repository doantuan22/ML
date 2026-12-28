# Quy ước viết báo cáo

Nguồn của báo cáo là các file `bao_cao/nguon/*.md`; `dung_docx.py` dựng ra file Word trong `bao_cao/`. Sửa nội dung thì sửa file `.md`, không sửa file Word.

## 1. Độ chính xác

- Mỗi con số phải lấy từ `models/final/*.json`, `models/runs/**`, `models/logs/**`, `docs/eda_summary.md`, `src/` hoặc file `.pkl`. Không ước lượng, không làm đẹp số, không thêm nhận định không có căn cứ.
- Không có nguồn thì viết `[cần bổ sung]`, không tự điền.
- Khi các nguồn lệch nhau, `models/final/*.json` là chuẩn cho mô hình đã chốt, `src/` là chuẩn cho cách tính.
- Báo cáo chỉ dùng điểm train và validation. Không chạy `src.test`, không nêu điểm test.
- Ví dụ tính tay phải ghi rõ số nào là số thật của dự án, số nào là giả định, và phải được tính lại bằng Python.

## 2. Phạm vi: 7 bài toán, 9 mô hình, 6 thuật toán

Hai mô hình PCA chủ đề phàn nàn và luật chủ đề đã bỏ: không nhắc đến trong báo cáo, kể cả dưới dạng "đã bỏ". Không gọi "bài 1", "bài 2", "bài toán 1"; luôn gọi bằng tên. Trong câu có thể rút gọn, ví dụ "mô hình thời điểm hủy".

| Tên bài toán (dùng thống nhất) | Mô hình | Thuật toán | Tên trong mã nguồn |
|---|---|---|---|
| Dự đoán xác suất hủy đơn | mô hình xác suất hủy | Random Forest | xac_suat_huy |
| Phân loại thời điểm hủy | mô hình thời điểm hủy | Random Forest | thoi_diem_huy |
| Xây dựng luật rủi ro hủy | cây luật rủi ro | Decision Tree | luat_rui_ro_huy |
| Dự báo số phòng có khách | ba mô hình ở mốc 7, 14 và 30 ngày | Ridge Regression | du_bao_phong_k7, k14, k30 |
| Nhận diện đánh giá khẩn | mô hình đánh giá khẩn | Logistic Regression | review_khan |
| Phân loại cảm xúc | mô hình cảm xúc | Softmax Regression | cam_xuc |
| Dự đoán số sao | mô hình số sao | Lasso Regression | so_sao |

## 3. Từ ngữ

- Tên thuật toán và kỹ thuật giữ nguyên tiếng Anh, không dịch: Decision Tree, Random Forest, Logistic Regression, Softmax Regression, Ridge Regression, Lasso Regression, Linear Regression, Mini-batch Gradient Descent, Momentum, TF-IDF, One-hot Encoding, Bootstrap, Bagging, Hard Voting, Soft Voting, Sigmoid Calibration (Platt Scaling), Soft-thresholding, Regularization L1/L2, Gini, Entropy, Cross-entropy. Sau lần đầu có thể rút gọn: Logistic, Softmax, Ridge, Lasso.
- Không viết: rừng ngẫu nhiên, cây quyết định, hồi quy Ridge, hồi quy tuyến tính, điều chuẩn, bỏ phiếu cứng/mềm, ngưỡng mềm. Được nói "cây", "lá", "nút", "luật" khi chỉ bộ phận của cây.
- Giữ tiếng Anh, viết thường: train, validation, test (tập train, tập validation, tập test), precision, recall, epoch, batch, learning rate, overfitting, baseline, pipeline. Tên chỉ số: F1, macro-F1, PR-AUC, ROC-AUC, MAE, RMSE, R².
- Tên cột và tham số viết trong dấu backtick: `lead_time`, `max_depth`.
- Số viết theo kiểu Việt Nam: 87.211 đơn; 0,7029; 27,5%.
- Xưng "nhóm". Câu ngắn, đi thẳng vào việc. Không viết câu mở đầu, câu chuyển hay câu tổng kết sáo rỗng; không lặp lại một con số ở nhiều chỗ nếu không cần.

## 4. Cú pháp file nguồn

- `# `, `## `, `### `, `#### `: Heading 1-4. Không tự đánh số; công cụ đánh số theo chương (CHƯƠNG 3, 3.2, 3.2.1).
- Mỗi đoạn văn nằm trên một dòng, cách nhau dòng trống. `**đậm**`, `*nghiêng*`, `` `mã` ``.
- Gạch đầu dòng `- `, danh sách số `1. `.
- Công thức trong dòng `$...$`, công thức riêng dòng `$$...$$` (LaTeX; dấu phẩy thập phân viết `0{,}5`).
- Bảng: dòng `Bảng: Tên bảng {#bang-ten-ngan}` rồi bảng Markdown dạng ống. Tùy chọn độ rộng: `{#bang-x cot=3,5,8}` (tỷ lệ).
- Hình: `![Tên hình](hinh/ten.png){#hinh-ten-ngan rong=16}` (cm).
- Tham chiếu: `@bang-ten-ngan`, `@hinh-ten-ngan` cho ra "Bảng 3.2", "Hình 3.1"; `@muc-ten` cho ra "mục 3.2.1" với heading có `{#muc-ten}`.
- Giả mã nằm trong khối ```` ``` ````, thụt lề bằng dấu cách.
- Trích dẫn viết thẳng `[5]` theo danh mục tài liệu tham khảo.

## 5. Hình

- Sơ đồ vẽ bằng `bao_cao/nguon/ve_so_do.py`, biểu đồ số liệu bằng `bao_cao/nguon/ve_bieu_do.py` (matplotlib), xuất vào `bao_cao/nguon/hinh/`, 200 dpi trở lên, font Times New Roman, chữ trong hình khi in rộng 16 cm không nhỏ hơn 9 pt.
- Mỗi sơ đồ trả lời đúng một câu hỏi. Ô chữ nhật: bước xử lý; ô bo tròn: dữ liệu; hình thoi: rẽ nhánh. Luồng đi một chiều, trên xuống hoặc trái sang phải; mũi tên không cắt nhau, không đè chữ.
- Màu theo loại và giống nhau ở mọi hình: dữ liệu vàng nhạt, xử lý xanh dương nhạt, mô hình xanh lá nhạt, kết quả trắng viền đậm.

## 6. Danh sách hình

Người viết dùng đúng tên file và mã dưới đây, kể cả khi hình chưa có. Hình EDA lấy từ `../../reports/figures/`.

| Mã | File trong `hinh/` | Nội dung |
|---|---|---|
| hinh-tong-quan | tong_quan.png | Chương 1. Hai nguồn dữ liệu, 7 bài toán, kết quả và quyết định của người dùng |
| hinh-ho-tuyen-tinh | ho_tuyen_tinh.png | Chương 2. Phần chung của bốn mô hình tuyến tính và chỗ khác nhau: hàm đầu ra, hàm mất mát, Regularization |
| hinh-cay-tong-quat | cay_tong_quat.png | Chương 2. Decision Tree: nút gốc, nút trong, lá, trên ví dụ hai tầng đầu của cây thật |
| hinh-bagging | bagging.png | Chương 2. Random Forest: Bootstrap, chọn cột ở mỗi nút, gộp kết quả |
| hinh-kien-truc | kien_truc.png | 3.1. Kiến trúc hệ thống: dữ liệu, đặc trưng, 9 mô hình, hậu xử lý, ứng dụng |
| hinh-phu-thuoc | phu_thuoc.png | 3.1. Đầu ra mô hình nào đi vào đâu |
| hinh-vong-doi | vong_doi.png | 3.2. Từ huấn luyện, validation, chọn cấu hình tới chốt mô hình |
| hinh-rf-xac-suat | rf_xac_suat_huy.png | 3.3. Luồng của mô hình xác suất hủy, có số cột, số cây, hiệu chỉnh, hai ngưỡng |
| hinh-hieu-chinh | hieu_chinh.png | 3.3. Đường Sigmoid Calibration thật của xác suất hủy và hai ngưỡng |
| hinh-rf-thoi-diem | rf_thoi_diem_huy.png | 3.3. Luồng của mô hình thời điểm hủy: nhãn từ xác suất thô, tiền từ xác suất hiệu chỉnh |
| hinh-cay-luat | cay_luat.png | 3.3. Cây luật thật: 15 nút chia, 16 lá, số đơn, tỷ lệ hủy, mức rủi ro |
| hinh-moc-thoi-gian | moc_thoi_gian.png | 3.3. Trục thời gian: đêm d, mốc t = d - k, đơn nào được đếm vào otb_k và exp_cancel_k |
| hinh-ridge | ridge_du_bao.png | 3.3. Luồng của ba mô hình Ridge tới số đơn nhận thêm |
| hinh-he-so-ridge | he_so_ridge.png | 3.3. Hệ số của ba mô hình Ridge |
| hinh-logistic | logistic_khan.png | 3.3. Luồng của mô hình đánh giá khẩn |
| hinh-tu-khoa | tu_khoa_logistic.png | 3.3. Các từ có hệ số lớn nhất của mô hình đánh giá khẩn |
| hinh-softmax | softmax_cam_xuc.png | 3.3. Luồng của mô hình cảm xúc |
| hinh-lasso | lasso_so_sao.png | 3.3. Luồng của mô hình số sao, có bốn đặc trưng từ điển |
| hinh-duong-cong | duong_cong_huan_luyen.png | 3.3. Hàm mục tiêu theo epoch và chỗ giảm learning rate |
| hinh-luu-do-cay | luu_do_cay.png | 3.5. Lưu đồ dựng một Decision Tree |
| hinh-luu-do-gd | luu_do_gd.png | 3.5. Lưu đồ Mini-batch Gradient Descent |
| hinh-suy-luan-don | suy_luan_don.png | 3.5. Suy luận với lô đơn đặt phòng |
| hinh-suy-luan-nhan-xet | suy_luan_nhan_xet.png | 3.5. Suy luận với lô đánh giá |
| hinh-train-val | ket_qua_train_val.png | Chương 4. Chỉ số chính trên train và validation của 9 mô hình |
| hinh-ma-tran-nhi-phan | ma_tran_nhi_phan.png | Chương 4. Ma trận nhầm lẫn của 3 mô hình nhị phân |
| hinh-ma-tran-ba-lop | ma_tran_ba_lop.png | Chương 4. Ma trận nhầm lẫn của 2 mô hình ba lớp |
| hinh-so-dummy | so_voi_dummy.png | Chương 4. So với mô hình dummy, 8 mô hình |
| hinh-do-nhay | do_nhay_cau_hinh.png | Chương 4. Điểm validation theo cấu hình, 4 mô hình phân loại có nhiều cấu hình |
| hinh-alpha-ridge | alpha_ridge.png | Chương 4. MAE validation theo alpha của ba mô hình Ridge |

## 7. Trích dẫn tài liệu

Dùng đúng số dưới đây, viết `[n]` trong văn bản. Không thêm nguồn mới nếu chưa được quản lý duyệt.

| Số | Tài liệu | Dùng cho |
|---|---|---|
| [1] | Antonio, de Almeida, Nunes (2019) | Bộ dữ liệu đơn đặt phòng |
| [2] | Kaggle, Hotel Booking Demand | Nơi tải bộ dữ liệu đơn đặt phòng |
| [3] | Hu, Liu (2004) | Từ điển khen, chê |
| [4] | Liu, Hu, Cheng (2005) | Từ điển khen, chê |
| [5] | Hoerl, Kennard (1970) | Ridge Regression, phạt L2 |
| [6] | Tibshirani (1996) | Lasso Regression, phạt L1 |
| [7] | Hastie, Tibshirani, Friedman (2009) | Logistic Regression, Softmax Regression, lý thuyết chung |
| [8] | Breiman và cộng sự (1984) | Decision Tree |
| [9] | Breiman (2001) | Random Forest |
