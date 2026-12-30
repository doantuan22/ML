# Kết luận và hướng phát triển

## Những kết quả đã triển khai được

Hệ thống hỗ trợ vận hành khách sạn đã được xây dựng gồm hai chức năng: Dự đoán hủy phòng và Phân tích đánh giá của khách. Hệ thống sử dụng bốn mô hình cho năm task: Random Forest cho Task 1 (Có hủy không) và Task 2 (Thời điểm hủy), Lasso Regression cho Task 3 (Số sao), Softmax Regression cho Task 4 (Cảm xúc) và Logistic Regression cho Task 5 (Cần phản hồi gấp). Phần huấn luyện của bốn mô hình, bao gồm các cây thành phần trong Random Forest, được tự cài đặt bằng NumPy, kết hợp với scikit-learn cho chia tập, biến đổi đặc trưng, pipeline, tính chỉ số và hiệu chỉnh xác suất.

Quy trình kỹ thuật thực hiện khép kín từ làm sạch dữ liệu theo quy tắc cố định, chia tập phân tầng 70/15/15, huấn luyện, chọn cấu hình trên tập validation đến hậu xử lý và đóng gói vào ứng dụng Tkinter. Nhân viên khách sạn có thể nhập thông tin từng đơn đặt phòng hoặc từng đánh giá đơn lẻ để xem kết quả tức thời, hoặc mở tệp CSV danh sách đơn sắp đến (sắp xếp theo tiền nguy cơ mất giảm dần) và tệp CSV đánh giá (sắp xếp theo mức khẩn giảm dần và lọc nhanh các đánh giá khẩn).

## Mức độ hoàn thành mục tiêu

@bang-muc-tieu đối chiếu kết quả thực nghiệm trên tập validation của năm task với các mục tiêu đã đặt ra ở Chương 1.

Bảng: Mức độ hoàn thành các mục tiêu {#bang-muc-tieu cot=5,7.5,3.5}
| Mục tiêu | Kết quả trên tập validation | Mức độ |
|---|---|---|
| Task 1: F1 tốt hơn baseline; nhóm Thấp hủy không quá 7%, nhóm Cao ít nhất 80% | F1 đạt 0,7014 (baseline 0,0000); sau hiệu chỉnh, nhóm Thấp hủy 6,99%, nhóm Cao đạt 80,0% | Đạt |
| Task 2: macro-F1 tốt hơn baseline; ghép Task 1 tính khả năng hủy sát ngày | macro-F1 đạt 0,6985 (baseline 0,2321); nhóm 10% khả năng hủy sát ngày cao nhất chứa 42,5% ca hủy sát ngày | Đạt một phần: lớp Vừa còn yếu (F1 0,5884) |
| Task 3: Giảm MAE so với baseline | MAE đạt 0,4805 sao (baseline 0,9043 sao; R² đạt 0,7114) | Đạt |
| Task 4: macro-F1 tốt hơn baseline ở ba lớp cảm xúc | macro-F1 đạt 0,7393 (baseline 0,2816; accuracy 0,8286 so với 0,7311) | Đạt một phần: lớp Trung lập yếu (F1 0,5260) |
| Task 5: PR-AUC tốt hơn baseline; recall lớp khẩn ít nhất 90% | PR-AUC đạt 0,7847 (baseline 0,0647); tại ngưỡng 0,1366 đạt recall 0,9004, precision 0,5219 | Đạt |

## Những hạn chế còn tồn tại

- **Overfitting trên bài toán hủy phòng:** F1 của Task 1 giảm từ 0,8598 trên tập train xuống 0,7014 trên tập validation (chênh lệch 0,1584) khi cây đạt độ sâu tới 55 tầng và tổng cộng 366.624 lá. Ở Task 2, macro-F1 giảm từ 0,7915 xuống 0,6985 dù đã giới hạn độ sâu tối đa bằng 12.
- **Chất lượng thấp ở các lớp trung gian và nhóm điểm thấp:** Ở Task 2, lớp Vừa có F1 thấp nhất (0,5884) với 340/961 đơn bị xếp nhầm sang lớp Sớm. Ở Task 4, lớp Trung lập chỉ đạt precision 0,4397 và F1 0,5260, trong đó 2.000 đánh giá Tích cực bị xếp nhầm vào lớp Trung lập. Ở Task 3, MAE trên nhóm 1 sao đạt 0,8886 sao (trung bình dự đoán 1,89), cao hơn đáng kể so với nhóm 5 sao (0,3917 sao; trung bình dự đoán 4,61).
- **Tỷ lệ báo giả khi giữ recall cao và mâu thuẫn giữa các mô hình đánh giá:** Ở Task 5, để đạt recall 0,9004 tại ngưỡng 0,1366, mô hình gắn cờ 11,16% tập validation (2.512 đánh giá), trong đó có 1.201 đánh giá không phải 1 sao (761 đánh giá 2 sao, 312 đánh giá 3 sao, 70 đánh giá 4 sao và 58 đánh giá 5 sao). Khi ghép ba mô hình đánh giá huấn luyện riêng, có 97/22.500 mẫu (0,43%) xuất hiện mâu thuẫn đầu ra (75 mẫu số sao cao nhưng cảm xúc tiêu cực và 22 mẫu khẩn nhưng cảm xúc tích cực); trên nhóm mâu thuẫn này, MAE của Task 3 tăng lên 1,1340 so với 0,4776 ở phần còn lại.
- **Đặc trưng thưa và điểm dừng huấn luyện của mô hình tuyến tính:** Với `α` bằng 0,000001 ở Task 3, toàn bộ 10.004/10.004 hệ số của Lasso đều khác 0 nên mô hình chưa loại bỏ được đặc trưng nhiễu. Cả Task 3, Task 4 và Task 5 đều giữ trọng số tại epoch cuối (37, 84 và 104) thay vì quay về epoch có hàm mục tiêu tốt nhất (32, 54 và 69).
- **Đánh giá chưa độc lập và giới hạn dữ liệu:** Tập validation được dùng đồng thời để chọn siêu tham số, hiệu chỉnh xác suất (Task 1 và Task 2) và chọn ngưỡng (Task 1 và Task 5), còn các mô hình chưa được đánh giá trên tập test. Dữ liệu đặt phòng chỉ gồm hai khách sạn City Hotel và Resort Hotel giai đoạn 01/07/2015 đến 31/08/2017, có 5.650 đơn (6,5%) trùng hoàn toàn trên mọi đặc trưng cơ bản, và cột `country` có thể đã thay đổi lúc nhận phòng mà không kiểm chứng được. Dữ liệu đánh giá chỉ gồm văn bản tiếng Anh và hai bộ dữ liệu không có khóa chung.

## Hướng cải tiến mô hình

- **Giảm overfitting cho Random Forest:** Giới hạn độ sâu tối đa và tăng số mẫu tối thiểu mỗi lá cho Task 1 để thu hẹp khoảng cách giữa train và validation, tương tự kết quả thử nghiệm giảm chênh lệch khi tăng số mẫu tối thiểu mỗi lá từ 2 lên 10 ở Task 1 hoặc giới hạn độ sâu bằng 12 ở Task 2.
- **Cải thiện phân biệt lớp Vừa, lớp Trung lập và nhóm 1 sao:** Bổ sung đặc trưng phân biệt thời điểm hủy cho Task 2 do `lead_time` đang chiếm độ quan trọng 0,5224 trong khi trung vị `lead_time` của ba lớp Sớm, Vừa, Sát ngày là 130, 35 và 18 ngày. Với văn bản, đưa thêm nhóm đặc trưng phủ định, độ dài và biểu diễn `1 + ln tf` vào Task 3 (cấu hình mở rộng trên tập validation giảm MAE từ 0,4805 xuống 0,4762), đồng thời tinh chỉnh trọng số lớp để giảm 2.000 mẫu Tích cực bị xếp nhầm sang Trung lập ở Task 4.
- **Tối ưu huấn luyện các mô hình tuyến tính:** Thử nghiệm giá trị `α` lớn hơn ở Task 3 để phạt L1 thực sự loại bỏ các đặc trưng ít tác dụng, đồng thời lưu và khôi phục trọng số tại epoch có hàm mục tiêu tốt nhất khi kết thúc huấn luyện cho Task 3, Task 4 và Task 5.
- **Giảm mâu thuẫn và báo giả ở chức năng đánh giá:** Nghiên cứu ràng buộc nhất quán giữa ba mô hình đánh giá để giảm tỷ lệ mâu thuẫn 0,43%, đồng thời tinh chỉnh ngưỡng hoặc hàm mất mát ở Task 5 nhằm giảm tỷ lệ gắn cờ nhầm các đánh giá 2 sao (761 mẫu) và 3 sao (312 mẫu).
- **Đánh giá độc lập và mở rộng nguồn dữ liệu:** Tách riêng một tập con cho hiệu chỉnh xác suất và chọn ngưỡng trước khi đánh giá một lần duy nhất trên tập test. Mở rộng dữ liệu cho nhiều khách sạn và nhiều giai đoạn hơn, lưu giữ trạng thái cột `country` tại thời điểm đặt phòng và bổ sung dữ liệu đánh giá đa ngôn ngữ.
