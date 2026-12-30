# Kết luận và hướng phát triển

## Những kết quả đã triển khai được

Đề tài đã xây dựng một ứng dụng hỗ trợ khách sạn gồm hai chức năng: dự đoán hủy phòng và phân tích đánh giá của khách. Năm task của ứng dụng dùng bốn mô hình Random Forest, Lasso Regression, Softmax Regression và Logistic Regression. Phần huấn luyện của cả bốn mô hình được tự cài đặt bằng NumPy.

Quy trình được thực hiện đầy đủ từ làm sạch dữ liệu, chia tập, huấn luyện, chọn cấu hình đến hậu xử lý và đưa mô hình vào ứng dụng. Nhân viên có thể kiểm tra từng đơn, từng đánh giá hoặc mở một tệp CSV để nhận danh sách đã xếp theo mức ưu tiên.

## Mức độ hoàn thành mục tiêu

@bang-muc-tieu đối chiếu kết quả trên tập validation với các mục tiêu nêu ở Chương 1.

Bảng: Mức độ hoàn thành các mục tiêu {#bang-muc-tieu cot=5,7.5,3.5}
| Mục tiêu | Kết quả trên tập validation | Mức độ |
|---|---|---|
| Task 1 (Có hủy không): F1 cao hơn baseline | 0,7014 so với 0 | Đạt |
| Task 1: nhóm Thấp hủy không quá 7%, nhóm Cao ít nhất 80% | Nhóm Thấp 6,99%, nhóm Cao 80,0% | Đạt trên tập dùng để chọn ngưỡng |
| Task 2 (Thời điểm hủy): macro-F1 cao hơn baseline, cho xác suất từng thời điểm | 0,6985 so với 0,2321 | Đạt, lớp Vừa còn yếu |
| Task 3 (Số sao): MAE thấp hơn baseline | 0,4805 so với 0,9043 sao | Đạt |
| Task 4 (Cảm xúc): macro-F1 cao hơn baseline | 0,7393 so với 0,2816 | Đạt, lớp Trung lập còn yếu |
| Task 5 (Cần phản hồi gấp): PR-AUC cao hơn baseline | 0,7847 so với 0,0647 | Đạt |
| Task 5: phát hiện ít nhất 90% đánh giá khẩn | Recall 0,9004, precision 0,5219 | Đạt trên tập dùng để chọn ngưỡng |
| Ứng dụng trả về kết quả mọi task và kết quả ghép | Hai chức năng, nhập từng mẫu hoặc tệp CSV | Đạt |

## Những hạn chế còn tồn tại

- **Overfitting:** F1 của Task 1 giảm từ 0,8598 trên tập train xuống 0,7014 trên tập validation. Macro-F1 của Task 2 giảm từ 0,7915 xuống 0,6985.
- **Các lớp ở giữa khó nhận diện:** lớp Vừa của Task 2 và lớp Trung lập của Task 4 có F1 thấp nhất trong từng task, lần lượt là 0,5884 và 0,5260.
- **Nhiều cờ khẩn báo nhầm:** ở ngưỡng đã chọn, gần một nửa số đánh giá bị gắn cờ không phải đánh giá 1 sao. Phần lớn trong số này là đánh giá 2 sao.
- **Số sao bị kéo về giữa thang:** mô hình dự đoán trung bình 1,89 sao cho các đánh giá 1 sao, và MAE ở mức sao này cao nhất (0,8886 sao).
- **Đánh giá chưa độc lập:** cấu hình, phép hiệu chỉnh và các ngưỡng đều được chọn trên cùng tập validation. Các mô hình đã chốt chưa được chấm trên tập test, nên kết quả có thể lạc quan hơn thực tế.
- **Phạm vi dữ liệu hẹp:** dữ liệu đặt phòng chỉ gồm hai khách sạn, dữ liệu đánh giá chỉ có tiếng Anh. Hai bộ dữ liệu không có khóa chung, nên chưa thể liên hệ đánh giá với đơn đặt phòng của cùng một khách.

## Hướng cải tiến mô hình

- **Giảm overfitting cho Random Forest:** thử đồng thời các mức độ sâu và số mẫu tối thiểu mỗi lá, kiểm tra lại bằng cross-validation theo nhóm đơn giống nhau.
- **Cải thiện lớp Vừa của Task 2 và lớp Trung lập của Task 4:** phân tích các mẫu bị nhầm, bổ sung đặc trưng giúp tách từng lớp khỏi các lớp còn lại và thử các mức trọng số lớp khác nhau.
- **Giảm cờ khẩn báo nhầm:** bổ sung đặc trưng cho Task 5 và so sánh các mức recall khác nhau để chọn ngưỡng phù hợp với khối lượng đánh giá mà nhân viên xử lý được.
- **Rút gọn mô hình số sao:** thử hệ số phạt α lớn hơn, vì với giá trị hiện tại mọi hệ số của Lasso đều khác 0 và mô hình chưa loại được đặc trưng nào.
- **Đánh giá độc lập:** tách riêng một phần dữ liệu để hiệu chỉnh và chọn ngưỡng, sau đó chấm các mô hình đã chốt trên tập test.
- **Mở rộng dữ liệu:** thu thập đơn của nhiều khách sạn trong nhiều năm và đánh giá bằng tiếng Việt. Nếu có mã khách hàng hoặc mã đơn chung, hai chức năng có thể dùng chung thông tin.
