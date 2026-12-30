## Thảo luận

### Mô hình hoạt động tốt đến mức nào?

Dự báo số phòng ở mốc 7 và 14 ngày cho kết quả tốt nhất, với R² trên 0,95. Mô hình đánh giá khẩn cũng xếp hạng tốt, PR-AUC đạt 0,8698 trong khi tỷ lệ đánh giá khẩn chỉ khoảng 13%.

Các mô hình còn lại ở mức khá. Mô hình xác suất hủy phát hiện được khoảng ba phần tư số đơn hủy. Hai mô hình ba lớp đạt macro-F1 khoảng 0,70 và 0,74. Cây luật có điểm thấp nhất và phù hợp để giải thích hơn là để dự đoán.

### Ưu điểm và hạn chế

**Ưu điểm.** Mỗi mô hình trả lời một câu hỏi cụ thể của nhân viên khách sạn. Luật của cây và hệ số của các mô hình tuyến tính có thể đọc trực tiếp. Toàn bộ phép biến đổi dữ liệu được lưu cùng mô hình, nên dữ liệu mới được xử lý giống hệt khi huấn luyện.

**Hạn chế.**

- Mô hình xác suất hủy còn overfitting: F1 giảm từ 0,8598 trên tập train xuống 0,7014 trên tập validation.
- Tập validation được dùng để chọn cấu hình, hiệu chỉnh xác suất, chọn ngưỡng và tính biên an toàn. Vì thế, điểm trên tập này có thể cao hơn điểm đạt được trên dữ liệu mới.
- Bảng theo đêm được chia theo thời gian, nhưng số hủy dự kiến lấy từ mô hình học trên các đơn chia ngẫu nhiên. Một phần đơn dùng để học có thể diễn ra sau đêm được dự báo, nên sai số thực tế có thể lớn hơn.

### Nguyên nhân của kết quả

**Dự báo phòng tốt nhờ tín hiệu mạnh.** Số phòng đang giữ đã phản ánh phần lớn số phòng sẽ có khách. Tương quan giữa hai đại lượng giảm khi mốc dự báo xa hơn, vì còn nhiều đơn chưa được đặt. Điều này phù hợp với việc sai số tăng từ mốc 7 lên mốc 30 ngày.

**Thời điểm hủy phụ thuộc nhiều vào số ngày đặt trước.** Đặc trưng này chiếm 52% tổng độ quan trọng của mô hình. Một đơn đặt trước 20 ngày không thể bị hủy trước hơn 30 ngày, nên mô hình loại được lớp Sớm. Ngược lại, đơn đặt từ rất lâu có thể bị hủy ở bất kỳ lúc nào, nên lớp Vừa và lớp Sát ngày dễ bị nhầm sang lớp Sớm.

**Xác suất hủy dựa vào nhiều tín hiệu yếu.** Ba đặc trưng quan trọng nhất là số ngày đặt trước (16%), khách đến từ Bồ Đào Nha (10%) và giá phòng (8%). Dữ liệu không ghi lý do hủy, chẳng hạn khách đổi kế hoạch, nên có những đơn hủy mà mô hình khó phát hiện từ thông tin lúc đặt.

**Văn bản rõ ý dễ phân loại hơn.** Mô hình đánh giá khẩn dựa vào các từ mang nghĩa rõ như “dirty”, “rude” hay “great”. Đánh giá 3 sao thường có cả khen và chê, trong khi TF-IDF chỉ xét từ và cụm hai từ nên khó nắm được ý chung của cả nhận xét.

### Những trường hợp mô hình hoạt động tốt và chưa tốt

@bang-tot-chua-tot tóm tắt các trường hợp tiêu biểu trên tập validation.

Bảng: Trường hợp mô hình hoạt động tốt và chưa tốt {#bang-tot-chua-tot cot=3.4,6.3,6.3}
| Bài toán | Hoạt động tốt | Chưa tốt |
|---|---|---|
| Xác suất hủy | Nhóm rủi ro Cao: 80% đơn bị hủy thật | Nhóm Trung bình: tỷ lệ hủy 45%, khó kết luận cho từng đơn |
| Thời điểm hủy | Lớp Sớm: recall 0,9028 | Lớp Vừa: recall 0,5473 |
| Số phòng có khách | Mốc 7 ngày: lệch trung bình 6,40 phòng | Mốc 30 ngày: có đêm lệch tới 52 phòng |
| Cảm xúc | Lớp Tích cực: F1 0,9115 | Lớp Trung lập: F1 0,5260 |
| Số sao | Lệch trung bình dưới nửa sao | Có đánh giá lệch 3,66 sao |

### Khả năng áp dụng thực tế

Hệ thống phù hợp để hỗ trợ nhân viên ra quyết định, chưa nên dùng để tự động hủy đơn hay tự động nhận thêm đơn.

- **Liên hệ khách:** nhân viên có thể bắt đầu từ các đơn có số tiền có thể mất lớn nhất, sau đó xem luật để chọn cách xử lý.
- **Nhận thêm đơn:** dự báo ở mốc 7 và 14 ngày đủ tốt để tham khảo hằng ngày. Dự báo ở mốc 30 ngày chỉ nên dùng để lập kế hoạch sơ bộ.
- **Phản hồi đánh giá:** với ngưỡng đã chọn, nhân viên đọc khoảng 18% số đánh giá và gặp được 90% đánh giá khẩn trên tập validation.

Khi áp dụng cho khách sạn khác, cần huấn luyện lại trên dữ liệu của khách sạn đó, đồng thời chọn lại các ngưỡng và biên an toàn.
