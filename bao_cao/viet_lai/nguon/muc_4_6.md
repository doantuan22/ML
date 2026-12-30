## Thảo luận

### Mô hình hoạt động tốt đến mức nào?

Trên tập validation, năm task đều vượt xa baseline và đạt mức hiệu năng hữu ích cho công việc hỗ trợ vận hành. Task 5 (Cần phản hồi gấp) đạt khả năng xếp hạng mạnh nhất với ROC-AUC 0,9789 và PR-AUC 0,7847 trong điều kiện lớp khẩn chỉ chiếm 6,5% dữ liệu. Task 3 (Số sao) đạt MAE 0,4805 sao và R² 0,7114, giảm gần một nửa sai số so với baseline.

Ba bài toán phân loại còn lại đạt mức khá. Task 4 (Cảm xúc) đạt macro-F1 0,7393 và accuracy 0,8286, tách tốt hai lớp cực nhưng gặp khó ở lớp Trung lập. Task 1 (Có hủy không) đạt F1 0,7014 và ROC-AUC 0,8923 ở ngưỡng $0{,}5$ với xác suất thô, còn Task 2 (Thời điểm hủy) đạt macro-F1 0,6985 và accuracy 0,7464.

### Ưu điểm và hạn chế

**Ưu điểm.** Mỗi mô hình trả lời một bài toán cụ thể, sau đó kết quả được ghép theo từng chức năng để tính chỉ số tác nghiệp (khả năng hủy sát ngày, tiền nguy cơ mất, mức rủi ro, việc nên làm ở chức năng dự đoán hủy phòng; đối chiếu mâu thuẫn ở chức năng phân tích đánh giá). Bốn mô hình đều giải thích được kết quả thông qua độ quan trọng đặc trưng của Random Forest và hệ số trọng số của Lasso, Softmax, Logistic. Toàn bộ bước tiền xử lý như `One-hot Encoding`, `TF-IDF` và đặc trưng từ điển đều đóng gói trong pipeline đã lưu, bảo đảm dữ liệu mới đi qua cùng phép biến đổi như tập train.

**Hạn chế.**

- Task 1 vẫn còn overfitting khi F1 giảm từ 0,8598 trên train xuống 0,7014 trên validation (chênh 0,1584).
- Tập validation được dùng đồng thời để chọn cấu hình, hiệu chỉnh xác suất (Task 1 và Task 2), chọn ngưỡng rủi ro (Task 1) và chọn ngưỡng khẩn (Task 5), trong khi tập test chưa được đánh giá. Các chỉ số đo sau bước chọn ngưỡng như tỷ lệ hủy 6,99% ở nhóm Thấp, 80,0% ở nhóm Cao của Task 1 và recall 0,9004 tại ngưỡng 0,1366 của Task 5 được tính trên chính tập validation đã dùng để chọn ngưỡng, nên có thể cao hơn mức đạt được trên dữ liệu mới.
- Ở khía cạnh dữ liệu, cột `country` trong bộ đơn đặt phòng có thể được cập nhật lúc khách nhận phòng nhưng dữ liệu tĩnh không cho phép kiểm chứng, và hai bộ dữ liệu đơn đặt phòng với đánh giá khách sạn không có khóa liên kết chung. Ngoài ra, Task 3 sử dụng Lasso với `alpha` bằng 0,000001 nên toàn bộ 10.004 trên 10.004 hệ số đều khác 0 và mô hình chưa loại bỏ đặc trưng dư thừa.

### Nguyên nhân của kết quả

**Task 1 phụ thuộc nhiều tín hiệu phân tán và thiếu lý do hủy ngoài hệ thống.** Năm đặc trưng quan trọng nhất của Random Forest ở Task 1 là `lead_time` (0,1625), quốc gia PRT (0,1026), `adr` (0,0835), `total_of_special_requests` (0,0661) và tuần đến (0,0607). Mặt khác, tập dữ liệu có 5.650 đơn (6,5%) trùng nhau hoàn toàn trên mọi đặc trưng cơ bản và không ghi nhận yếu tố bên ngoài (như khách thay đổi kế hoạch cá nhân), khiến mô hình khó phân tách triệt để mọi trường hợp hủy.

**Task 2 chịu chi phối mạnh từ `lead_time`.** Đặc trưng `lead_time` chiếm 0,5224 tổng độ quan trọng của mô hình, vượt xa `adr` (0,0684) và `total_nights` (0,0562). Đơn đặt trước ngắn ngày không thể bị hủy trước ngày đến hơn 30 ngày, giúp loại bỏ lớp Sớm khá chắc chắn. Ngược lại, đơn đặt trước rất lâu (trung vị `lead_time` của lớp Sớm là 130 ngày, Vừa là 35 ngày, Sát ngày là 18 ngày) có thể bị hủy ở mọi khoảng thời gian trước ngày nhận phòng, dẫn đến 340 trong 961 đơn lớp Vừa bị nhầm sang lớp Sớm.

**Các mô hình văn bản phân tách rõ hai cực nhưng gặp khó ở đánh giá trung dung.** Trong Task 5, Logistic Regression gán trọng số dương lớn cho các từ mang nghĩa tiêu cực rõ như “dirty” (7,06), “worst” (6,32), “rude” (6,01), “never” (5,42) và trọng số âm lớn cho “great” (−8,10), “nice” (−5,74), “comfortable” (−5,02), “clean” (−4,99). Ở Task 3, Lasso gán trọng số kéo điểm lên cho “not disappointed” (2,03), “minor” (1,67), “excellent” (1,58) và kéo xuống cho “refund” (−2,79), “worst” (−2,61), “not recommend” (−2,56). Với Task 4, Softmax nhận diện lớp Trung lập qua các từ chuyển ý như “average” (4,63), “however” (2,76), “but” (2,50), nhưng đánh giá 3 sao thường xen lẫn cả khen lẫn chê trong khi `TF-IDF` từ đơn và cụm hai từ chưa nắm bắt trọn vẹn sắc thái cả đoạn văn, dẫn đến 2.000 đánh giá Tích cực bị nhầm sang Trung lập.

### Những trường hợp mô hình hoạt động tốt và chưa tốt

@bang-tot-chua-tot tóm tắt các vùng hoạt động hiệu quả và các điểm còn hạn chế của từng task trên tập validation.

Bảng: Trường hợp mô hình hoạt động tốt và chưa tốt trên tập validation {#bang-tot-chua-tot cot=3.8,6.1,6.1}
| Task | Hoạt động tốt | Chưa tốt |
|---|---|---|
| Task 1 (Có hủy không) | Nhóm rủi ro Cao: 80,0% đơn bị hủy thực tế | Nhóm Trung bình: tỷ lệ hủy 45,0%, khó kết luận từng đơn |
| Task 2 (Thời điểm hủy) | Lớp Sớm: recall 0,9028, F1 0,8384 | Lớp Vừa: recall 0,5473, 340 trong 961 đơn nhầm sang Sớm |
| Task 3 (Số sao) | Đánh giá 4 và 5 sao: MAE 0,4360 và 0,3917 sao | Đánh giá 1 sao: MAE 0,8886 sao; sai số tối đa 3,6590 sao |
| Task 4 (Cảm xúc) | Lớp Tích cực: F1 0,9115, precision 0,9644 | Lớp Trung lập: F1 0,5260, precision 0,4397 |
| Task 5 (Cần phản hồi gấp) | Xếp hạng ưu tiên: ROC-AUC 0,9789 | Bỏ sót ở ngưỡng $0{,}5$ (recall 0,5398); báo nhầm ở ngưỡng 0,1366 (precision 0,5219) |

### Khả năng áp dụng thực tế

Hệ thống phù hợp làm công cụ hỗ trợ ra quyết định cho nhân viên khách sạn, chưa phù hợp để tự động hủy đơn hay tự động phản hồi khách hàng.

- **Xử lý đơn đặt phòng:** Nhân viên lọc danh sách đơn sắp đến theo cột tiền nguy cơ mất giảm dần để ưu tiên các đơn rủi ro Cao (nhóm 10% đơn có khả năng hủy sát ngày cao nhất tập trung 42,5% số ca hủy sát ngày), tùy cọc `Non Refund` hay cọc thường mà gọi xác nhận sớm, đề nghị đặt cọc hoặc chuẩn bị bán lại phòng. Nhóm Trung bình được xử lý bằng email hoặc SMS chi phí thấp, còn nhóm Thấp không cần tác động.
- **Phản hồi đánh giá:** Khi đặt ngưỡng khẩn tại 0,1366, nhân viên chỉ cần đọc 11,16% lượng đánh giá đầu vào nhưng tiếp cận được 90,04% (recall 0,9004) đánh giá 1 sao trên tập validation, lưu ý rằng các mức 6,99%, 80,0% và 0,9004 đều đo trên chính tập validation dùng để chọn ngưỡng. Cơ chế đối chiếu ba kết quả chỉ ra 0,43% đánh giá mâu thuẫn để nhân viên rà soát lại, và đánh giá không chứa từ nào thuộc từ vựng tiếng Anh sẽ được báo không phân tích được.

Khi triển khai cho một khách sạn mới với tập khách hàng và chính sách đặt cọc khác, cần huấn luyện lại các mô hình trên dữ liệu lịch sử tại cơ sở đó và chọn lại đường hiệu chỉnh xác suất cùng các ngưỡng quyết định trên một tập validation độc lập.
