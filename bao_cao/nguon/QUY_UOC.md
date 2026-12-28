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

- Vẽ bằng `bao_cao/nguon/ve_hinh.py` (matplotlib), 200 dpi trở lên, font Times New Roman, chữ trong hình khi in rộng 16 cm không nhỏ hơn 9 pt.
- Mỗi sơ đồ trả lời đúng một câu hỏi. Ô chữ nhật: bước xử lý; ô bo tròn: dữ liệu; hình thoi: rẽ nhánh. Luồng đi một chiều, trên xuống hoặc trái sang phải; mũi tên không cắt nhau, không đè chữ.
- Màu theo loại và giống nhau ở mọi hình: dữ liệu vàng nhạt, xử lý xanh dương nhạt, mô hình xanh lá nhạt, kết quả trắng viền đậm.
