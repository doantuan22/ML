# Tổng hợp đánh giá

## Nhận xét chung
Báo cáo bám đúng template, đúng phạm vi hai chức năng, năm task, bốn mô hình. Số liệu phần lớn khớp với mã nguồn, dữ liệu và mô hình đã chốt; các bảng chạy tay 3.3.1 đến 3.3.5 được tính lại và khớp, chỉ có một biểu thức nhân viết sai ở phần ghép Task 1–2. Phần cần sửa nhiều nhất là: trạng thái tập test đã lỗi thời, một số công thức in sai ở Chương 2 và Chương 4, độ sâu lý thuyết của Chương 2, và độ dài của phần chạy tay.

Đánh giá theo phần:
- **Phần mở đầu, Chương 1:** đúng số liệu, diễn đạt gọn; thiếu vài trường đầu vào, chưa giải thích baseline, giới hạn đề tài chưa nêu đủ.
- **Chương 2:** công thức khớp mã nguồn phần lớn, có lỗi ký hiệu ở (2.10), (2.12), (2.19); còn nông ở chỉ số đánh giá, hiệu chỉnh xác suất, lý do chọn mô hình so với phương án khác.
- **Mục 3.1, 3.2, 3.4:** đúng quy trình và kiến trúc; cần cập nhật Bước 9 và Hình 3.2, làm rõ hai luồng nhãn của Task 2.
- **Mục 3.3:** chính xác và rất chi tiết; nhược điểm là quá dài (nhất là các bảng ngưỡng của Random Forest), thiếu quy tắc chọn khi hòa, chưa ghi rõ cột "Dòng" là chỉ số bắt đầu từ 0 của bảng đã làm sạch.
- **Chương 4:** số validation khớp; thiếu toàn bộ kết quả test, công thức (4.5) mất dấu mũ, vài chỗ lẫn số trước và sau hiệu chỉnh.
- **Chương 5, tài liệu tham khảo, phụ lục:** còn ghi chưa chấm test; [6]–[9] không được trích dẫn trong bài; Phụ lục C thiếu cách lấy tệp 150.000 đánh giá.

## Việc nên làm trước khi nộp (theo thứ tự)
- Cập nhật mọi câu nói chưa chấm tập test: trang 18, Hình 3.2 ô 9, Bước 9 (3.2.9), mục 4.6.2 và 5.3; thêm Bảng 4.11 kết quả test (đoạn và bảng viết sẵn ở mục 4.4.1 của file này). Khi so sánh Task 1 dùng 0,6653 với 0,6701, không so với 0,7014.
- Sửa công thức (2.10), (2.12), (2.19) và (4.5).
- Sửa biểu thức 0,0219 × 164 ở trang 51, trung vị số ngày đặt trước ở 4.1.3, cách ghi ngưỡng rủi ro ở 4.4.2, câu về phép cắt số sao ở 3.1.3.
- Bổ sung trích dẫn [6]–[9]; đưa script lấy mẫu dữ liệu đánh giá vào kho mã hoặc ghi link tải đúng tệp.
- Bổ sung phần lý thuyết còn thiếu ở Chương 2, sau đó mới xử lý các góp ý diễn đạt.

## Cách đọc file này
Mỗi mục của báo cáo có một đoạn đánh giá, một bảng lỗi (trang in, trích nguyên văn, bằng chứng, mức độ, cách sửa), phần cần thêm, cần bớt và đoạn viết lại. Mức độ: **Sai** (phải sửa), **Thiếu**, **Nên sửa**, **Gợi ý**. Đoạn viết lại là đề xuất; nhóm nên đọc lại trước khi dán vào báo cáo.

## Phần chưa kiểm được
- Thông tin hành chính trên bìa (mã học phần, giảng viên, mã số sinh viên).
- Thông tin thư mục trực tuyến của tài liệu tham khảo, ngày truy cập, năm của bộ dữ liệu Kaggle.
- Quy trình lọc và lấy mẫu 150.000 đánh giá (kho mã không có script).
- Cấu hình phần cứng ở Bảng 4.7.
- Ứng dụng giao diện không được mở chạy; bộ kiểm thử tự động không được chạy.

## Bảng thống kê và danh sách lỗi mức Sai
Tổng số góp ý trong các bảng: Sai 12, Thiếu 58, Nên sửa 66, Gợi ý 78. Một lỗi có thể xuất hiện ở nhiều mục.

| Mục | Trang | Vị trí | Vấn đề | Sửa thành |
|---|---|---|---|---|
| 2.2.1 Random Forest | 7 | Công thức (2.10), (2.12) và P266: "Σ_{c ∈ C} ... Trong đó, p_c là xác suất có nhãn c trong S và C là số lớp." | Lỗi ký hiệu tập hợp và số lượng: vừa định nghĩa "C là số lớp" (một số nguyên, lại mâu thuẫn với K lớp vừa dùng ở P264 ngay trên), vừa viết c ∈ C như thể C là tập hợp nhãn. | Thống nhất dùng K là số lớp (như P264) và viết tổng từ c = 1 đến K trong cả (2.10) và (2.12), hoặc định nghĩa rõ tập hợp nhãn C nếu giữ c ∈ C. |
| 2.2.3 Softmax Regression | 10 | Công thức (2.19): L = -(Σ_i s_i ln(p_i, y_i)) / (Σ_i s_i) + (α/2) Σ_{k=1}^K Σ_j w_{kj}^2 | Lỗi công thức: "ln(p_i, y_i)" bị tụt chỉ số y_i lên ngang hàng thành hàm 2 đối số p_i và y_i thay vì chỉ số dưới ln(p_{i, y_i}); ngoài ra tổng theo i thiếu cận từ i = 1 đến m. | Sửa thành J = -(Σ_(i=1)^m s_i ln(p_(i, y_i))) / (Σ_(i=1)^m s_i) + (α/2) Σ_(k=1)^K Σ_j w_(kj)². |
| 2.2.3 Softmax Regression | 10 | Công thức (2.19): số hạng phạt Σ_{k=1}^K Σ_{j}^K w_{kj}^2 | Dấu tổng thứ hai (theo đặc trưng j) bị ghi cận trên K; K là số lớp, không phải số đặc trưng | Bỏ cận trên K ở tổng theo j |
| 3.1.3 Luồng dữ liệu | 17 | [P344]: "Ứng dụng giới hạn số sao dự đoán trong đoạn từ 1 đến 5, lấy cảm xúc có xác suất cao nhất và gắn cờ khẩn khi xác suất của Task 5 đạt ngưỡng 0,1366." | Việc giới hạn số sao trong đoạn `[1, 5]` được thực hiện ngay trong pipeline đã chốt của Task 3 (`ClipRegressor`) trước khi ra khỏi mô hình, không phải do tầng ứng dụng thực hiện sau đó | Sửa thành "Pipeline Task 3 giới hạn số sao dự đoán trong đoạn từ 1 đến 5; ứng dụng lấy cảm xúc có xác suất cao nhất và gắn cờ khẩn khi xác suất của Task 5 đạt ngưỡng 0,1366." |
| 3.2 Các bước triển khai | 18 | [P362]: "Đến thời điểm viết báo cáo, các mô hình đã chốt chưa được đánh giá trên tập test; ứng dụng nạp trực tiếp các mô hình này." | Không còn đúng với hiện trạng kho mã: tập test đã được chạy một lần lúc `2026-12-31 14:13` và có đầy đủ kết quả trong `docs/results_summary.md` và `models/final/test_metrics.json` | Cập nhật lại câu thành các mô hình đã chốt được đánh giá độc lập một lần trên tập test và đồng thời được nạp trực tiếp vào ứng dụng |
| 3.2 Các bước triển khai | 19 | Hình 3.2, ô 9: "9. Đánh giá trên tập test / Đánh giá độc lập sau khi chốt (chưa thực hiện)" | Chú thích "(chưa thực hiện)" đã lỗi thời vì Bước 9 đã thực hiện xong một lần | Bỏ cụm "(chưa thực hiện)" trong ô 9 của Hình 3.2 |
| 3.3.2 Ghép kết quả của Task 1 và Task 2 | 51 | "Phép nhân dùng p_s chưa làm tròn: L = p_s × a × n = 0,0219 × 164,0000 = 3,5940" | Biểu thức số sai: 0,0219 × 164 = 3,5916, không phải 3,5940; kết quả 3,5940 chỉ đúng khi dùng p_s chưa làm tròn (0,021914657 × 164 = 3,5940038) | Ghi "p_s = 0,560489994 × 0,039099106 = 0,021914657; L = 0,021914657 × 164 = 3,5940 EUR" |
| 4.1.3 Đặc điểm và quy mô dữ liệu | 103–104 | P1097 “130, 35 và 18 ngày”; Hình 4.2 | Đổi mẫu số ngầm. | Dùng 130/36/17 cho toàn bộ hoặc ghi rõ trung vị trên train; đổi Som, Vua, Sat_ngay thành tên có dấu. |
| 4.3.2 Chỉ số cho bài toán hồi quy | 111 | (4.5) “(yᵢ − yᵢ)²”, “(yᵢ − yᵢ)” | Theo bản in, mọi sai số bằng 0; mẫu số hiện (y − ȳ)². | R² = 1 − Σᵢ₌₁ⁿ(yᵢ − ŷᵢ)² / Σᵢ₌₁ⁿ(yᵢ − ȳ)²; bias = (1/n) Σᵢ₌₁ⁿ(ŷᵢ − yᵢ). |
| 4.4.2 Nhóm bài toán về đơn đặt phòng | 113–114 | P1172; Bảng 4.11 “từ 0,2648 trở xuống… từ 0,6457 trở lên” | Dùng đúng số in để tính lại làm mỗi nhóm biên hụt một đơn. | Dùng p ≤ ngưỡng thấp và p ≥ ngưỡng cao; ghi ngưỡng hiển thị đã làm tròn. |
| 4.6.2 Ưu điểm và hạn chế | 121 | P1225 “Các mô hình đã chốt chưa được chấm trên tập test.” | Trái với hồ sơ hiện tại. | Thay bằng kết quả và giới hạn phạm vi suy rộng. |
| 5.3 Những hạn chế còn tồn tại | 124 | "Các mô hình đã chốt chưa được chấm trên tập test, nên kết quả có thể lạc quan hơn thực tế." | Sai với trạng thái repo hiện tại: tập test đã được chấm một lần và có kết quả cho cả 5 task; câu này còn mâu thuẫn với yêu cầu của chính dự án là chấm test một lần sau khi chốt mô hình | Các mô hình đã chốt đã được chấm một lần trên tập test, kết quả chênh lệch nhỏ so với validation theo cùng cách kết luận (F1 Task 1: 0,6653 so với 0,6701; macro-F1 Task 2: 0,6832 so với 0,6879; MAE Task 3: 0,4812 so với 0,4805; macro-F1 Task 4: 0,7373 so với 0,7393; PR-AUC Task 5: 0,7818 so với 0,7847). |
