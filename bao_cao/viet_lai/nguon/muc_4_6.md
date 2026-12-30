## Thảo luận

### Mô hình hoạt động tốt đến mức nào?

Trên tập validation, cả năm task đều tốt hơn baseline, nhưng mức độ tin cậy khác nhau.

- **Task 5 (Cần phản hồi gấp)** xếp hạng tốt: ROC-AUC 0,9789 và PR-AUC 0,7847, trong khi lớp khẩn chỉ chiếm 6,5%.
- **Task 3 (Số sao)** có MAE 0,4805 sao và R² 0,7114, phù hợp để ước lượng mức hài lòng chung.
- **Task 4 (Cảm xúc)** nhận diện tốt lớp Tích cực và khá tốt lớp Tiêu cực, còn kết luận Trung lập có precision dưới 0,5.
- **Task 1 (Có hủy không)** có ROC-AUC 0,8923 nhưng F1 chỉ đạt 0,7014. Mô hình phù hợp để xếp thứ tự ưu tiên hơn là kết luận chắc chắn cho từng đơn.
- **Task 2 (Thời điểm hủy)** đạt macro-F1 0,6985. Lớp Sớm đáng tin cậy hơn hai lớp còn lại.

### Ưu điểm và hạn chế

**Ưu điểm:**

- Mỗi task trả lời một câu hỏi riêng, sau đó các kết quả được ghép thành thông tin dùng được ngay như số tiền nguy cơ mất và việc nên làm.
- Kết quả giải thích được qua độ quan trọng của đặc trưng (Random Forest) và hệ số của từng từ (ba mô hình còn lại).
- Các phép biến đổi được lưu cùng mô hình, nên dữ liệu mới được xử lý giống hệt dữ liệu huấn luyện.

**Hạn chế:**

- Hai mô hình Random Forest còn overfitting, thể hiện ở mức chênh lệch 0,1584 của Task 1 và 0,0930 của Task 2.
- Tập validation vừa dùng để chọn cấu hình, vừa dùng để hiệu chỉnh xác suất và chọn ngưỡng. Các kết quả phụ thuộc ngưỡng, như tỷ lệ hủy của nhóm rủi ro và recall 0,9004 của Task 5, có thể kém hơn trên dữ liệu mới. Các mô hình đã chốt chưa được chấm trên tập test.
- Cột quốc gia có thể được cập nhật khi khách nhận phòng. Nếu điều này xảy ra, kết quả của Task 1 và Task 2 có thể cao hơn thực tế, nhưng dữ liệu không cho cách kiểm chứng.
- Với hệ số phạt đã chọn, cả 10.004 hệ số của Lasso đều khác 0. Mô hình chưa tận dụng được khả năng loại đặc trưng của phạt L1.

### Nguyên nhân của kết quả

**Task 1.** Độ quan trọng phân tán trên nhiều đặc trưng: `lead_time` 0,1625, quốc gia PRT 0,1026, `adr` 0,0835, số yêu cầu đặc biệt 0,0661 và tuần đến 0,0607. Dữ liệu không ghi lý do hủy, chẳng hạn khách đổi kế hoạch, nên hai đơn có thông tin giống nhau vẫn có thể có kết quả khác nhau.

**Task 2.** Số ngày đặt trước chiếm 0,5224 tổng độ quan trọng. Đơn đặt trước không quá 30 ngày không thể thuộc lớp Sớm, nên đặc trưng này loại được một lớp. Đơn đặt trước nhiều ngày có thể bị hủy ở bất kỳ thời điểm nào, và mô hình nghiêng về lớp Sớm là lớp đông nhất. Đây là một lý do khiến 340 trong 961 đơn Vừa bị xếp sang lớp Sớm.

**Các task về đánh giá.** Mô hình dựa nhiều vào những từ có sắc thái rõ. Ở Task 5, hệ số lớn nhất thuộc về “dirty” (7,06), “worst” (6,32) và “rude” (6,01), hệ số nhỏ nhất thuộc về “great” (−8,10). Ở Task 4, lớp Trung lập gắn với “average” (4,63), “however” (2,76) và “but” (2,50). Các từ chuyển ý này cũng có thể xuất hiện trong đánh giá Tích cực có kèm một lời chê. TF-IDF chỉ dùng từ đơn và cụm hai từ, không biểu diễn được quan hệ giữa các ý trong cả đoạn.

### Những trường hợp mô hình hoạt động tốt và chưa tốt

@bang-tot-chua-tot tóm tắt các trường hợp tiêu biểu trên tập validation.

Bảng: Trường hợp mô hình hoạt động tốt và chưa tốt {#bang-tot-chua-tot cot=3.4,5.8,6.8}
| Task | Hoạt động tốt | Chưa tốt |
|---|---|---|
| 1. Có hủy không | Nhóm rủi ro Cao: 80,0% đơn bị hủy | Nhóm Trung bình: 45,0% đơn bị hủy, khó kết luận từng đơn |
| 2. Thời điểm hủy | Lớp Sớm: recall 0,9028 | Lớp Vừa: recall 0,5473 |
| 3. Số sao | Đánh giá 5 sao: MAE 0,3917 sao | Đánh giá 1 sao: MAE 0,8886 sao; sai số lớn nhất 3,6590 sao |
| 4. Cảm xúc | Lớp Tích cực: F1 0,9115 | Lớp Trung lập: F1 0,5260 |
| 5. Cần phản hồi gấp | Ngưỡng 0,1366: phát hiện 1.311 trong 1.456 đánh giá khẩn | 1.201 đánh giá bị gắn cờ nhầm, trong đó 761 đánh giá 2 sao |

### Khả năng áp dụng thực tế

Hệ thống phù hợp để hỗ trợ nhân viên sắp thứ tự công việc, chưa phù hợp để tự động hủy đơn hoặc tự động trả lời khách.

- **Đơn đặt phòng:** nhân viên xem danh sách đơn sắp đến theo số tiền nguy cơ mất giảm dần và xử lý theo việc nên làm. Các đơn rủi ro Cao cần gọi điện chỉ chiếm 15,7% số đơn của tập validation.
- **Đánh giá:** khi đọc 11,16% số đánh giá bị gắn cờ, nhân viên tiếp cận được khoảng 90% đánh giá 1 sao của tập validation. Các đánh giá có kết quả mâu thuẫn cần được đọc trực tiếp.

Khi áp dụng cho khách sạn khác, cần huấn luyện lại trên dữ liệu của khách sạn đó, đồng thời hiệu chỉnh xác suất và chọn lại các ngưỡng.
