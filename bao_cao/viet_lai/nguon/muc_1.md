# Giới thiệu bài toán

## Bối cảnh và nhu cầu giải quyết bài toán

Khách hủy phòng càng sát ngày đến, khách sạn càng ít thời gian bán lại phòng. Để ưu tiên liên hệ khách, nhân viên cần biết đơn nào dễ bị hủy, đơn đó có khả năng bị hủy vào lúc nào và khoản doanh thu có thể mất là bao nhiêu.

Sau kỳ lưu trú, khách để lại nhận xét bằng văn bản với số lượng lớn. Đọc lần lượt từng nhận xét làm chậm việc phản hồi những khách không hài lòng. Bộ phận chăm sóc khách hàng cần lọc các đánh giá nên phản hồi trước, đồng thời tổng hợp cảm xúc và mức độ hài lòng từ nội dung nhận xét.

Đề tài giải quyết hai nhu cầu này bằng một ứng dụng có hai chức năng: dự đoán hủy phòng và phân tích đánh giá.

## Giới thiệu bài toán

### Dữ liệu đầu vào

**Đơn đặt phòng.** Bộ Hotel Booking Demand [1], [2] gồm 119.390 dòng và 32 cột của City Hotel và Resort Hotel. Ngày đến nằm trong khoảng từ 01/07/2015 đến 31/08/2017. Sau khi loại dòng trùng và đơn có số khách hoặc giá phòng bất hợp lý, dữ liệu còn 87.211 đơn, trong đó 27,5% bị hủy. Các thông tin chính của một đơn gồm:

- Kỳ lưu trú: khách sạn, ngày đến, số đêm, loại phòng, chế độ ăn.
- Khách: số người lớn và trẻ em, quốc gia, loại khách, số yêu cầu đặc biệt, số lần từng hủy.
- Điều kiện đặt: số ngày đặt trước, giá phòng mỗi đêm, hình thức đặt cọc, phân khúc thị trường, kênh phân phối, đại lý.

**Đánh giá của khách.** Bộ dữ liệu gồm 150.000 đánh giá bằng tiếng Anh, lấy mẫu từ bộ Hotel Reviews [5]. Mỗi dòng có nội dung nhận xét (`Review`) và số sao từ 1 đến 5 (`Rating`). Mô hình chỉ nhận văn bản khi dự đoán. Số sao được dùng để tạo nhãn huấn luyện và đối chiếu kết quả.

Trong ứng dụng, người dùng nhập một đơn hoặc một đánh giá, hoặc mở tệp CSV chứa nhiều mẫu.

### Kết quả đầu ra

Hai chức năng được chia thành năm task, mỗi task có một nhãn riêng. @bang-bai-toan tóm tắt các task và bốn mô hình được sử dụng. Random Forest được huấn luyện riêng cho Task 1 (Có hủy không) và Task 2 (Thời điểm hủy), với hai nhãn và hai cấu hình khác nhau.

Bảng: Nhãn, đầu ra và mô hình của năm task {#bang-bai-toan cot=2.3,2.8,3.1,2.4,3.1,2.3}
| Chức năng | Task | Nhãn | Loại bài toán | Đầu ra | Mô hình |
|---|---|---|---|---|---|
| Dự đoán hủy phòng | 1. Có hủy không | `is_canceled` | Phân loại 2 lớp | Có hoặc Không, xác suất hủy | Random Forest |
| Dự đoán hủy phòng | 2. Thời điểm hủy | `cancel_timing` | Phân loại 3 lớp | Sớm, Vừa hoặc Sát ngày | Random Forest |
| Phân tích đánh giá | 3. Số sao | `Rating` | Hồi quy | Điểm từ 1 đến 5 sao | Lasso Regression |
| Phân tích đánh giá | 4. Cảm xúc | `sentiment` | Phân loại 3 lớp | Tiêu cực, Trung lập hoặc Tích cực | Softmax Regression |
| Phân tích đánh giá | 5. Cần phản hồi gấp | `urgent` | Phân loại 2 lớp | Có hoặc Không, mức khẩn | Logistic Regression |

Thời điểm hủy tính theo số ngày từ lúc hủy đến ngày đến: Sớm trên 30 ngày, Vừa từ 8 đến 30 ngày, Sát ngày từ 7 ngày trở xuống hoặc khách không đến (No-Show). Task 2 chỉ học trên các đơn đã hủy, nên kết quả trả lời câu hỏi: nếu khách hủy thì hủy vào lúc nào.

Các dự đoán trong cùng một chức năng được ghép thành một kết quả chung:

- **Dự đoán hủy phòng:** khả năng hủy sát ngày, số tiền nguy cơ mất, mức rủi ro (Thấp, Trung bình, Cao) và việc nên làm với từng đơn.
- **Phân tích đánh giá:** số sao, cảm xúc và cờ khẩn được đối chiếu với nhau. Đánh giá có kết quả trái ngược được báo mâu thuẫn để nhân viên đọc lại.

### Mục tiêu cần đạt được

- **Task 1:** đạt F1 cao hơn baseline. Hai ngưỡng rủi ro được chọn trên tập validation sao cho tỷ lệ hủy ở nhóm Thấp không quá 7% và ở nhóm Cao ít nhất 80%.
- **Task 2:** đạt macro-F1 cao hơn baseline và cho xác suất từng thời điểm để tính khả năng hủy sát ngày.
- **Task 3:** đạt sai số tuyệt đối trung bình (MAE) thấp hơn baseline.
- **Task 4:** đạt macro-F1 cao hơn baseline trên ba lớp cảm xúc.
- **Task 5:** đạt PR-AUC cao hơn baseline. Ngưỡng gắn cờ được chọn để phát hiện ít nhất 90% đánh giá khẩn trên tập validation.
- **Ứng dụng:** với một đơn hoặc một đánh giá, trả về kết quả của mọi task thuộc chức năng đó và kết quả đã ghép.

### Các điều kiện và giới hạn

- **Thông tin đầu vào:** các cột cho biết kết quả của đơn, như trạng thái cuối và loại phòng được giao, bị loại khỏi đầu vào. Riêng cột quốc gia có thể được cập nhật khi khách nhận phòng, và dữ liệu không cho cách kiểm chứng.
- **Phạm vi dữ liệu:** dữ liệu đặt phòng chỉ gồm hai khách sạn trong giai đoạn 2015 đến 2017, chưa đủ để kết luận mô hình phù hợp với cơ sở lưu trú khác. Các mô hình văn bản chỉ xử lý tiếng Anh.
- **Hai nguồn dữ liệu độc lập:** đơn đặt phòng và đánh giá không có khóa chung, nên hai chức năng hoạt động tách biệt.
- **Nhãn đánh giá:** đánh giá 1 hoặc 2 sao được quy ước là Tiêu cực, 3 sao là Trung lập, 4 hoặc 5 sao là Tích cực. Nhãn khẩn chỉ gồm đánh giá 1 sao, hẹp hơn lớp Tiêu cực vì lớp này gồm cả đánh giá 2 sao. Nhãn này phản ánh mức điểm thấp nhất, chưa cho biết khách có thực sự cần hỗ trợ ngay hay không.
- **Giả định khi tính tiền:** phòng bị hủy trước ngày đến hơn 7 ngày được coi là vẫn bán lại được, chỉ trường hợp hủy sát ngày mới làm mất doanh thu.
