# Giới thiệu bài toán

## Bối cảnh và nhu cầu giải quyết bài toán

Khách hủy càng sát ngày đến, khách sạn càng ít thời gian bán lại phòng. Để ưu tiên liên hệ với khách, nhân viên cần biết đơn nào dễ bị hủy, khả năng hủy sát ngày và lý do đơn được xếp vào nhóm rủi ro cao.

Để quyết định nhận thêm đơn, khách sạn cần dự báo số phòng có khách từng đêm, có tính đến cả đơn hủy và đơn đặt thêm.

Sau kỳ lưu trú, khách có thể để lại nhận xét mà không chấm sao. Bộ phận chăm sóc khách hàng cần lọc những phản hồi nên đọc trước và tổng hợp mức độ hài lòng từ nội dung nhận xét.

## Giới thiệu bài toán

### Dữ liệu đầu vào

**Đơn đặt phòng.** Bộ Hotel Booking Demand [1], [2] gồm 119.390 dòng và 32 cột của City Hotel và Resort Hotel. Ngày đến nằm trong khoảng từ 01/07/2015 đến 31/08/2017. Sau khi loại dòng trùng và đơn có số khách hoặc giá phòng bất hợp lý, nhóm giữ lại 87.211 đơn, trong đó 27,5% bị hủy. Các thông tin chính của một đơn gồm:

- Kỳ lưu trú: khách sạn, ngày đến, số đêm, loại phòng, chế độ ăn.
- Khách: số người lớn và trẻ em, quốc gia, loại khách, số yêu cầu đặc biệt, lịch sử đặt và hủy.
- Điều kiện đặt: số ngày đặt trước, giá phòng mỗi đêm, hình thức đặt cọc, phân khúc thị trường, kênh phân phối, đại lý.

**Dữ liệu theo đêm.** Nhóm tổng hợp các đơn theo khách sạn và đêm lưu trú. Mỗi dòng cho biết số phòng đang giữ tại ngày quan sát, số hủy dự kiến, thông tin lịch và số phòng thực tế có khách. Bước này dùng dữ liệu trước khi loại dòng trùng vì một đoàn có thể đặt nhiều phòng với thông tin giống nhau. Sau khi loại các đêm bất thường, bảng còn 1.537 dòng.

**Đánh giá của khách.** Mỗi dòng trong bộ 150.000 đánh giá gồm nội dung tiếng Anh (`Review`) và số sao (`Rating`). Mô hình chỉ nhận văn bản khi dự đoán. Nhóm dùng số sao để tạo nhãn huấn luyện và đối chiếu kết quả.

### Kết quả đầu ra

@bang-bai-toan tóm tắt bảy bài toán. Nhóm xây dựng chín mô hình vì mỗi mốc dự báo trước 7, 14 và 30 ngày có một mô hình riêng.

Thời điểm hủy tính theo số ngày trước ngày đến: Sớm trên 30 ngày, Vừa từ 8 đến 30 ngày, Sát ngày từ 7 ngày trở xuống hoặc khách không đến (No-Show).

Bảng: Đầu vào, đầu ra và thuật toán của bảy bài toán {#bang-bai-toan cot=4,4,5,3}
| Bài toán | Đầu vào chính | Đầu ra | Thuật toán |
|---|---|---|---|
| Dự đoán xác suất hủy đơn | Thời gian đặt trước, giá, kênh đặt, đại lý | Xác suất hủy và mức rủi ro Thấp, Trung bình hoặc Cao | Random Forest |
| Phân loại thời điểm hủy | Thời gian đặt trước, giá, số đêm | Xác suất từng nhóm Sớm, Vừa, Sát ngày nếu đơn bị hủy | Random Forest |
| Xây dựng luật rủi ro hủy | Thông tin đơn và lịch sử đặt phòng | Điều kiện của luật, tỷ lệ hủy tại lá và gợi ý xử lý | Decision Tree |
| Dự báo số phòng có khách | Phòng đang giữ, số hủy dự kiến, lịch | Số phòng có khách theo khách sạn và đêm | Ridge Regression |
| Nhận diện đánh giá khẩn | Nội dung đánh giá | Xác suất khẩn và cờ ưu tiên phản hồi | Logistic Regression |
| Phân loại cảm xúc | Nội dung đánh giá | Tiêu cực, Trung lập hoặc Tích cực | Softmax Regression |
| Dự đoán số sao | Nội dung đánh giá | Điểm ước lượng từ 1 đến 5 sao | Lasso Regression |

### Mục tiêu cần đạt được

- Chọn ngưỡng phân nhóm trên tập validation sao cho tỷ lệ hủy ở nhóm Thấp không quá 7% và ở nhóm Cao đạt ít nhất 80%.
- Với mỗi đơn, dự đoán nhóm thời điểm hủy và trả về một luật kèm gợi ý xử lý.
- Giảm sai số tuyệt đối trung bình (MAE) so với baseline ở cả ba mốc dự báo số phòng có khách.
- Chọn ngưỡng gắn cờ để nhận diện ít nhất 90% đánh giá khẩn trên tập validation.
- So với baseline, tăng macro-F1 cho cảm xúc và giảm MAE cho số sao.

### Các điều kiện và giới hạn

- **Thông tin đầu vào:** mô hình chỉ dùng thông tin có tại thời điểm dự đoán. Các cột cho biết kết quả của đơn, như trạng thái cuối và loại phòng được giao, bị loại khỏi đầu vào.
- **Phạm vi dữ liệu:** dữ liệu đặt phòng chỉ gồm hai khách sạn trong giai đoạn 2015 đến 2017, nên chưa đủ để kết luận mô hình phù hợp với cơ sở lưu trú khác. Các mô hình văn bản chỉ xử lý tiếng Anh.
- **Sức chứa:** dữ liệu không ghi tổng số phòng của khách sạn. Nhóm ước tính sức chứa từ số phòng từng có khách.
- **Nhãn đánh giá:** nhóm quy ước đánh giá 1 hoặc 2 sao là Tiêu cực và cần xử lý khẩn, 3 sao là Trung lập, 4 hoặc 5 sao là Tích cực. Nhãn khẩn phản ánh mức điểm thấp, chưa cho biết khách có thực sự cần hỗ trợ ngay hay không.
