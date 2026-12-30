## Lựa chọn mô hình/phương pháp

### Các mô hình liên quan đến đề tài như thế nào?

Hệ thống sử dụng bốn mô hình cho hai chức năng. Chức năng dự đoán hủy phòng phân tích từng đơn đặt phòng. Chức năng phân tích đánh giá nhận văn bản tiếng Anh của khách.

Random Forest được huấn luyện riêng cho Task 1 (Có hủy không) và Task 2 (Thời điểm hủy) với hai nhãn và hai cấu hình khác nhau. Task 1 học nhãn `is_canceled` trên cả đơn hủy và đơn không hủy. Task 2 chỉ học nhãn `cancel_timing` trên đơn đã hủy. Đơn không hủy không có thời điểm hủy để làm nhãn cho Task 2.

Ba bài toán về đánh giá đều có nhãn huấn luyện bắt nguồn từ số sao khách đã cho. Ở Task 3 (Số sao), Lasso Regression ước lượng `Rating`. Ở Task 4 (Cảm xúc), Softmax Regression dự đoán nhãn `sentiment`. Ở Task 5 (Cần phản hồi gấp), Logistic Regression ước lượng xác suất đánh giá thuộc lớp khẩn (`urgent` bằng 1). Mỗi mô hình nhận cùng một văn bản, không dùng kết quả của mô hình khác làm đầu vào.

### Vì sao nhóm chọn các mô hình này?

**Đơn đặt phòng.** Trên tập train, tỷ lệ hủy thay đổi theo số ngày đặt trước. Trung vị số ngày đặt trước cũng khác nhau giữa các lớp Sớm, Vừa và Sát ngày. Random Forest có thể chia đơn theo nhiều ngưỡng của `lead_time` và xét tiếp điều kiện đặt cọc hoặc giá phòng trên từng nhánh. Mô hình không áp đặt một mức thay đổi xác suất cố định cho mỗi ngày đặt trước.

Hai cấu hình phản ánh sự khác biệt về dữ liệu huấn luyện. Task 1 dùng thêm mã đại lý và đặc trưng lịch. Task 2 có ít mẫu hơn, dùng tập đặc trưng cơ bản và giới hạn độ sâu của cây. Giới hạn này ràng buộc số điều kiện liên tiếp mà một đơn phải thỏa mãn để đi đến lá.

**Đánh giá của khách.** Ma trận TF-IDF có nhiều cột nhưng mỗi đánh giá chỉ chứa một phần từ vựng. Ba mô hình tuyến tính có thể xử lý trực tiếp ma trận thưa này. Các phần tử bằng 0 không đóng góp vào điểm dự đoán.

Lasso giữ được khoảng cách giữa các mức sao trong hàm mất mát. Softmax học đồng thời ba lớp cảm xúc, trong đó Trung lập có bộ hệ số riêng. Logistic tách quyết định gắn cờ khỏi việc tính xác suất. Ngưỡng phản hồi gấp có thể thay đổi mà không cần huấn luyện lại mô hình.

### Các mô hình đáp ứng yêu cầu bài toán như thế nào?

**Dự đoán hủy phòng.** Xác suất hủy của Task 1 là căn cứ phân mức rủi ro. Task 2 trả lời câu hỏi về thời điểm với giả định khách sẽ hủy. Tích của xác suất hủy và xác suất Sát ngày có điều kiện cho biết khả năng một đơn bất kỳ bị hủy sát ngày. Hai đơn có cùng xác suất hủy vẫn có thể khác nhau về khả năng hủy sát ngày.

Ứng dụng kết hợp mức rủi ro, điều kiện đặt cọc và nhãn thời điểm hủy để đề xuất cách liên hệ với khách. Trong danh sách đơn sắp đến, thứ tự ưu tiên dựa trên tiền có nguy cơ mất, tính từ khả năng hủy sát ngày, giá mỗi đêm, số đêm và điều kiện hoàn cọc.

**Phân tích đánh giá.** Đánh giá 1 sao và 2 sao đều mang nhãn Tiêu cực, nhưng chỉ đánh giá 1 sao mang nhãn khẩn. Xác suất khẩn cho phép sắp xếp danh sách cần đọc trước. Ngưỡng gắn cờ là ngưỡng cao nhất trên tập validation vẫn đáp ứng yêu cầu về recall.

Ứng dụng đối chiếu ba kết quả để cảnh báo khi chúng mâu thuẫn. Chẳng hạn, một đánh giá có thể được gắn cờ khẩn trong khi Softmax dự đoán Tích cực. Ứng dụng giữ nguyên các dự đoán để nhân viên đối chiếu với văn bản gốc.

### Những hạn chế nào cần cải thiện?

**Độ tin cậy của ngưỡng quyết định.** Tập validation được dùng để chọn cấu hình, hiệu chỉnh xác suất và xác định ngưỡng. Cần kiểm tra trên dữ liệu độc lập để đánh giá mức chênh lệch giữa xác suất dự đoán và tỷ lệ hủy thực tế, cũng như khả năng phát hiện đánh giá khẩn ở ngưỡng đã chọn.

**Thông tin tại thời điểm đặt phòng.** Dữ liệu không cho phép xác minh liệu `country` có được cập nhật khi khách nhận phòng hay không. Cần đối chiếu với thông tin ghi nhận lúc đặt phòng để xác định giá trị nào thực sự có sẵn khi dự đoán.

**Nhãn và ngữ cảnh đánh giá.** Nhãn khẩn được suy ra từ số sao, không phản ánh trực tiếp quyết định ưu tiên của nhân viên. Cần đối chiếu cờ khẩn với các trường hợp thực tế cần xử lý gấp. Với đánh giá vừa khen vừa chê, các tỷ lệ từ và cụm hai từ chưa thể hiện đầy đủ quan hệ giữa các vế câu. Phân tích riêng những trường hợp này có thể làm rõ nguyên nhân nhầm lẫn giữa Trung lập và hai lớp còn lại.
