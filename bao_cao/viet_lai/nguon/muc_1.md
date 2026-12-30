# Giới thiệu bài toán

## Bối cảnh và nhu cầu giải quyết bài toán

Khách hủy phòng càng sát ngày đến, khách sạn càng có ít thời gian tìm khách thay thế để bù đắp doanh thu bị mất. Nhân viên lễ tân cần biết đơn đặt phòng nào có nguy cơ hủy cao, thời điểm hủy dự kiến nếu khách hủy và giá trị rủi ro tương ứng để chủ động liên hệ xác nhận hoặc đề nghị đặt cọc.

Sau kỳ lưu trú, khách hàng thường để lại nhận xét bằng văn bản mà không phải lúc nào cũng đi kèm điểm số hoặc phân loại mức độ ưu tiên. Bộ phận chăm sóc khách hàng cần tự động ước lượng số sao, phân loại cảm xúc, lọc ra các đánh giá cần phản hồi gấp và phát hiện những trường hợp mâu thuẫn giữa các kết quả dự đoán để rà soát kịp thời.

## Giới thiệu bài toán

### Dữ liệu đầu vào

**Đơn đặt phòng.** Bộ dữ liệu Hotel Booking Demand [1], [2] gồm 119.390 dòng và 32 cột thu thập từ hai khách sạn City Hotel và Resort Hotel, với ngày đến trong khoảng từ 01/07/2015 đến 31/08/2017. Sau khi loại bỏ 31.994 dòng trùng lặp (26,8%) và 185 dòng có thông tin phi lý (tổng số khách bằng 0 hoặc lớn hơn 5, giá phòng mỗi đêm âm hoặc lớn hơn 1.000), dữ liệu còn lại 87.211 đơn, trong đó có 23.993 đơn bị hủy (27,5%, gồm 22.981 đơn Canceled và 1.012 đơn No-Show). Thông tin đầu vào của mỗi đơn gồm ba nhóm:

- Kỳ lưu trú: khách sạn, ngày đến, số đêm trong tuần và cuối tuần, loại phòng đặt trước, chế độ bữa ăn.
- Khách: số người lớn, số trẻ em, quốc gia (`country`), loại khách, số lần từng hủy, số lần đặt không hủy trước đó, trạng thái khách quay lại, số yêu cầu đặc biệt.
- Điều kiện đặt: số ngày đặt trước (`lead_time`), giá phòng mỗi đêm (`adr`), hình thức đặt cọc (`deposit_type`), phân khúc thị trường, kênh phân phối, mã đại lý, thông tin công ty.

Khi sử dụng trên ứng dụng, chức năng Dự đoán hủy phòng nhận đầu vào là thông tin của một đơn đặt phòng nhập qua biểu mẫu hoặc một tệp CSV chứa danh sách đơn có cấu trúc cột tương ứng.

**Đánh giá của khách.** Bộ dữ liệu đánh giá gồm 150.000 dòng tiếng Anh không thiếu và không trùng, được lấy mẫu phân tầng theo `Rating` từ 765.959 đánh giá sau lọc (nguồn gốc 878.561 đánh giá TripAdvisor). Mỗi dòng gồm nội dung văn bản (`Review`) và số sao (`Rating` từ 1 đến 5, trung bình 3,942). Khi huấn luyện, `Rating` được dùng làm nhãn cho bài toán hồi quy và làm cơ sở gán nhãn cho hai bài toán phân loại cảm xúc và mức độ khẩn. Khi dự đoán, các mô hình chỉ nhận đầu vào là văn bản `Review`; trên ứng dụng, người dùng nhập một đánh giá tiếng Anh hoặc tải lên một tệp CSV có cột `Review`.

### Kết quả đầu ra

Hệ thống gồm hai chức năng với năm task và bốn mô hình học máy: Random Forest, Lasso Regression, Softmax Regression và Logistic Regression. Trong đó, Random Forest được huấn luyện riêng cho Task 1 (Có hủy không) và Task 2 (Thời điểm hủy) với hai nhãn khác nhau (`is_canceled` và `cancel_timing`) cùng hai cấu hình siêu tham số độc lập. @bang-bai-toan tổng hợp năm task của hệ thống.

Thời điểm hủy trong Task 2 được tính theo số ngày từ thời điểm hủy đến ngày đến dự kiến: Sớm khi lớn hơn 30 ngày, Vừa khi từ 8 đến 30 ngày, và Sát ngày khi từ 7 ngày trở xuống hoặc khách không đến (No-Show). Task 2 chỉ huấn luyện trên các đơn đã hủy, nên đầu ra của task này biểu thị phân phối xác suất điều kiện khi khách hủy. Đối với chức năng Phân tích đánh giá, nhãn `sentiment` chia thành Tiêu cực (1 đến 2 sao), Trung lập (3 sao) và Tích cực (4 đến 5 sao), còn nhãn `urgent` của Task 5 (Cần phản hồi gấp) chỉ gán giá trị Có cho đánh giá 1 sao để tách biệt với lớp Tiêu cực của Task 4 (Cảm xúc).

Bảng: Năm task, nhãn, loại bài toán, đầu ra và mô hình của hệ thống {#bang-bai-toan cot=3.2,2.2,2.6,4.8,3.2}
| Task | Nhãn | Loại bài toán | Đầu ra | Mô hình |
|---|---|---|---|---|
| Task 1: Có hủy không | `is_canceled` | Phân loại 2 lớp | Nhãn Có hủy / Không hủy và xác suất hủy | Random Forest |
| Task 2: Thời điểm hủy | `cancel_timing` | Phân loại 3 lớp | Xác suất Sớm, Vừa, Sát ngày nếu hủy | Random Forest |
| Task 3: Số sao | `Rating` | Hồi quy | Điểm ước lượng từ 1 đến 5 sao | Lasso Regression |
| Task 4: Cảm xúc | `sentiment` | Phân loại 3 lớp | Tiêu cực, Trung lập, Tích cực và xác suất | Softmax Regression |
| Task 5: Cần phản hồi gấp | `urgent` | Phân loại 2 lớp | Cờ Có / Không và mức độ khẩn | Logistic Regression |

Ở chức năng Dự đoán hủy phòng, kết quả đã hiệu chỉnh xác suất của Task 1 và Task 2 được ghép lại để tính các đại lượng nghiệp vụ cho từng đơn:

- Khả năng hủy sát ngày: $P(\text{hủy}) \times P(\text{Sát ngày} \mid \text{hủy})$.
- Tiền nguy cơ mất: tích của khả năng hủy sát ngày với giá trị đơn (`adr` nhân tổng số đêm), và bằng 0 nếu hình thức đặt cọc là `Non Refund`.
- Mức rủi ro: phân thành ba nhóm Thấp, Trung bình và Cao dựa trên xác suất hủy của Task 1 qua hai ngưỡng rủi ro.
- Việc nên làm: suy ra theo quy tắc cố định kết hợp mức rủi ro của Task 1, thời điểm hủy dự đoán của Task 2 và `deposit_type` (Thấp: không cần hành động; Trung bình: gửi email hoặc SMS nhắc xác nhận; Cao và `Non Refund`: gọi điện xác nhận, chuẩn bị bán lại phòng; Cao và lớp dự đoán là Sát ngày: đề nghị đặt cọc, gọi điện xác nhận trước ngày đến; Cao còn lại: gọi điện xác nhận sớm, đề nghị đặt cọc).
- Khi xử lý tệp CSV danh sách đơn sắp đến, hệ thống lọc các đơn có ngày đến sau ngày được chọn và sắp xếp theo tiền nguy cơ mất giảm dần.

Ở chức năng Phân tích đánh giá, đầu ra của Task 3 (Số sao), Task 4 và Task 5 được tổng hợp và đối chiếu nhằm phát hiện mâu thuẫn khi: cảm xúc là Tiêu cực nhưng số sao dự đoán từ 3,5 sao trở lên; cảm xúc là Tích cực nhưng số sao dự đoán dưới 2,5 sao; hoặc bị gắn cờ khẩn nhưng cảm xúc là Tích cực. Hệ thống ghi nhận lý do mâu thuẫn đầu tiên thỏa mãn để nhân viên đọc lại, không chỉnh sửa đầu ra của từng mô hình. Khi phân tích một đánh giá đơn lẻ, hệ thống hiển thị tối đa 10 từ khóa hoặc đặc điểm đóng góp nhiều nhất vào số sao của Task 3; nếu đánh giá không chứa từ nào trong từ vựng của mô hình, hệ thống báo không phân tích được. Khi xử lý tệp CSV, danh sách được sắp xếp theo mức khẩn giảm dần kèm tùy chọn lọc riêng các đánh giá cần phản hồi gấp.

### Mục tiêu cần đạt được

- **Task 1:** Đạt F1 trên tập validation cao hơn mô hình baseline; sau hiệu chỉnh xác suất, chọn hai ngưỡng phân nhóm rủi ro trên tập validation sao cho tỷ lệ hủy thực tế ở nhóm Thấp không quá 7% và precision ở nhóm Cao đạt ít nhất 80%.
- **Task 2:** Đạt macro-F1 trên tập validation cao hơn mô hình baseline, phân loại được ba nhóm Sớm, Vừa và Sát ngày để ghép với Task 1 tính khả năng hủy sát ngày và đề xuất hành động.
- **Task 3:** Đạt sai số tuyệt đối trung bình (MAE) trên tập validation thấp hơn mô hình baseline.
- **Task 4:** Đạt macro-F1 trên tập validation cao hơn mô hình baseline trên ba lớp Tiêu cực, Trung lập và Tích cực.
- **Task 5:** Đạt PR-AUC trên tập validation cao hơn mô hình baseline và chọn ngưỡng gắn cờ trên tập validation để nhận diện được ít nhất 90% đánh giá khẩn (recall từ 90% trở lên).

### Các điều kiện và giới hạn

- **Chống rò rỉ thông tin đầu vào:** Các mô hình chỉ dùng thông tin có sẵn tại thời điểm dự đoán. Những cột lộ kết quả sau cùng của đơn (`reservation_status`, `reservation_status_date`, `assigned_room_type`) và các cột cập nhật ở trạng thái cuối (`booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`) bị loại khỏi tập đặc trưng chính.
- **Phạm vi dữ liệu:** Dữ liệu đặt phòng chỉ thuộc hai khách sạn City Hotel và Resort Hotel trong giai đoạn 01/07/2015 đến 31/08/2017. Các mô hình phân tích đánh giá chỉ xử lý văn bản tiếng Anh. Hai bộ dữ liệu không có khóa chung nên hai chức năng hoạt động tách biệt.
- **Đặc thù dữ liệu và nhãn:** Nhãn `urgent` quy ước trực tiếp từ `Rating` bằng 1 sao, phản ánh mức điểm rất thấp thay vì xác nhận trực tiếp nhu cầu hỗ trợ khẩn cấp từ ngữ nghĩa câu. Cột `country` có thể đã được cập nhật khi khách nhận phòng nhưng dữ liệu gốc không cung cấp lịch sử thay đổi để kiểm chứng. Bộ dữ liệu đơn có 5.650 đơn (6,5%) trùng nhau hoàn toàn trên mọi đặc trưng cơ bản, được giữ nguyên trong cùng một tập khi chia dữ liệu.
- **Phạm vi đánh giá:** Tập validation được dùng để chọn cấu hình, hiệu chỉnh xác suất (Task 1 và Task 2) và chọn ngưỡng quyết định (Task 1 và Task 5); tập test không được sử dụng trong quá trình chọn lựa mô hình.
