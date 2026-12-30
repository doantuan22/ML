## Lựa chọn mô hình/phương pháp

### Các mô hình liên quan đến đề tài như thế nào?

Đơn đặt phòng, đêm lưu trú và nhận xét của khách là ba đơn vị phân tích khác nhau. Một đơn có thể giữ phòng trong nhiều đêm. Ngược lại, số phòng có khách trong một đêm phụ thuộc vào nhiều đơn, kể cả những đơn chưa phát sinh tại thời điểm dự báo. Vì vậy, nhóm tách mô hình rủi ro của từng đơn khỏi mô hình dự báo theo đêm.

Với nhận xét của khách, cùng một văn bản có thể phục vụ hai nhu cầu: ưu tiên phản hồi và tổng hợp mức độ hài lòng. Nhu cầu đầu cần một quyết định có hoặc không. Nhu cầu sau cần phân biệt các nhóm cảm xúc và ước lượng mức sao.

### Vì sao nhóm chọn các mô hình này?

**Đơn đặt phòng.** Ảnh hưởng của thời gian đặt trước đến khả năng hủy có thể khác nhau giữa khách đặt qua đại lý và khách đặt trực tiếp. Random Forest cho phép xét các điều kiện kết hợp như vậy. Nhóm chọn thêm Decision Tree vì nhân viên cần đọc được luật áp dụng cho từng đơn. Cây luật được học riêng từ dữ liệu, không phải bản diễn giải của Random Forest.

**Dữ liệu theo đêm.** Số phòng đang giữ và số phòng đặt thêm trong thời gian gần đây đều bắt nguồn từ cùng lịch sử đặt phòng. Nhóm chọn Ridge để dùng đồng thời mức đặt hiện tại và tốc độ thay đổi mà không phải loại trước một trong hai nguồn thông tin.

**Đánh giá của khách.** Phần lớn từ trong từ vựng không xuất hiện trong một nhận xét cụ thể. Các mô hình tuyến tính có thể tính điểm từ những phần tử khác 0 của vectơ TF-IDF. Nhóm chọn Logistic cho quyết định gắn cờ, Softmax cho ba lớp cảm xúc và Lasso để ước lượng số sao trên một thang có thứ tự.

### Các mô hình đáp ứng yêu cầu bài toán như thế nào?

Để ưu tiên liên hệ, nhóm kết hợp xác suất hủy với xác suất hủy sát ngày nếu đơn bị hủy. Khi tính thêm giá phòng, số đêm và điều kiện hoàn tiền, nhân viên có thể phân biệt hai đơn có rủi ro hủy tương đương nhưng mức thiệt hại dự kiến khác nhau.

Để cân nhắc nhận thêm đơn, khách sạn đối chiếu số phòng dự báo với sức chứa ước tính và trừ một biên an toàn cho trường hợp dự báo thiếu. Với đơn ở nhiều đêm, nhân viên cần kiểm tra từng đêm trong kỳ lưu trú.

Đối với phản hồi của khách, ngưỡng gắn cờ cho phép điều chỉnh số nhận xét cần đọc trước. Nhãn cảm xúc và số sao ước lượng vẫn được tính trên toàn bộ nhận xét để tránh chỉ phản ánh ý kiến của nhóm khách không hài lòng. Chương 4 đối chiếu kết quả trên tập validation với các mục tiêu đã nêu ở Chương 1.

### Những hạn chế nào cần cải thiện?

Ngưỡng rủi ro và ngưỡng khẩn được chọn trên chính tập validation. Nhóm cần kiểm tra lại các ngưỡng trên dữ liệu độc lập trước khi áp dụng. Với nhóm khách thay đổi theo mùa, cần theo dõi thêm chênh lệch giữa xác suất dự đoán và tỷ lệ hủy thực tế.

Sức chứa suy ra từ số phòng từng có khách có thể khác số phòng đang mở bán. Để quyết định nhận thêm đơn, khách sạn cần cập nhật số phòng ngừng khai thác và kiểm tra mức dự báo thiếu theo từng mốc thời gian.

Với văn bản, cụm hai từ chưa thể hiện đầy đủ ý của câu có cả khen và chê. Nhóm cần xem riêng những nhận xét này, nhất là các trường hợp mô hình nhầm cảm xúc trung lập với hai lớp còn lại.
