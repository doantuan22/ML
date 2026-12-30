## Phương pháp đánh giá

Mỗi task sử dụng một chỉ số chính trên tập validation để so sánh và lựa chọn cấu hình mô hình, như tổng hợp trong @bang-chi-so-chinh. Các chỉ số bổ sung được báo cáo kèm để phân tích chi tiết hành vi theo từng lớp và chất lượng xác suất.

Bảng: Chỉ số chính của năm task {#bang-chi-so-chinh cot=5.5,3,7.5}
| Task | Chỉ số chính | Lý do lựa chọn |
|---|---|---|
| Task 1 (Có hủy không) | F1 lớp Hủy | Cân đối giữa khả năng phát hiện đơn hủy và tỷ lệ báo nhầm |
| Task 2 (Thời điểm hủy) | macro-F1 | Coi trọng ngang nhau cả ba lớp Sớm, Vừa, Sát ngày dù số mẫu lệch |
| Task 3 (Số sao) | MAE | Đo sai số trực tiếp theo đơn vị sao |
| Task 4 (Cảm xúc) | macro-F1 | Coi trọng ngang nhau ba mức cảm xúc dù lớp Tích cực chiếm 73,1% |
| Task 5 (Cần phản hồi gấp) | PR-AUC | Đánh giá năng lực xếp hạng đánh giá khẩn qua mọi ngưỡng khi lớp dương chỉ chiếm 6,47% |

Quá trình đánh giá phân biệt rõ hai loại điểm trên cùng tập validation:

- **Điểm lúc chọn cấu hình:** đo trực tiếp từ mô hình gốc ngay sau huấn luyện, sử dụng xác suất thô và ngưỡng phân loại mặc định 0,5 (với phân loại nhị phân) hoặc lớp có xác suất thô lớn nhất (với phân loại ba lớp). Bộ điểm này là căn cứ so sánh công bằng giữa các cấu hình siêu tham số.
- **Điểm khi ứng dụng kết luận:** đo theo đúng xác suất và ngưỡng quyết định mà ứng dụng áp dụng sau bước chốt mô hình. Cụ thể, Task 1 sử dụng xác suất đã hiệu chỉnh qua Sigmoid Calibration tại ngưỡng 0,5 cho kết luận có hủy; Task 2 tính điểm theo lớp có xác suất đã hiệu chỉnh lớn nhất (dùng khi ghép tính xác suất hủy sát ngày); Task 5 giữ xác suất thô nhưng hạ ngưỡng gắn cờ khẩn xuống 0,1366 để đạt recall tối thiểu 90%. Với Task 3 và Task 4, ứng dụng dùng trực tiếp đầu ra của mô hình đã chốt nên hai mức điểm trùng nhau.

### Chỉ số cho bài toán phân loại

Accuracy không được chọn làm chỉ số chính do dữ liệu mất cân bằng lớp. Ở Task 1, một mô hình luôn dự đoán Không hủy vẫn đạt accuracy 72,50% trên tập validation nhưng chỉ số F1 bằng 0,0000; tương tự ở Task 5, dự đoán toàn bộ là Không khẩn đạt accuracy 93,53% nhưng bỏ sót hoàn toàn các đánh giá 1 sao.

**Precision và recall.** Với $TP$, $FP$, $FN$ lần lượt là số mẫu dương dự đoán đúng, số mẫu âm dự đoán nhầm thành dương và số mẫu dương bị bỏ sót:

$$\text{Precision}=\frac{TP}{TP+FP},\qquad \text{Recall}=\frac{TP}{TP+FN}$$

Precision phản ánh tỷ lệ dự đoán đúng trong số các mẫu bị gắn nhãn dương, còn recall phản ánh tỷ lệ mẫu dương thực tế được phát hiện.

**F1 và macro-F1.** Chỉ số F1 là trung bình điều hòa giữa precision và recall, chỉ đạt giá trị cao khi cả hai đại lượng đều cao. Với bài toán phân loại $K$ lớp, macro-F1 là trung bình cộng F1 của từng lớp:

$$F_1=\frac{2\cdot\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}},\qquad \text{macro-}F_1=\frac{1}{K}\sum_{k=1}^{K}F_{1,k}$$

**PR-AUC.** Chỉ số này tổng hợp precision trên toàn bộ các ngưỡng xác suất, lấy phần recall tăng thêm làm trọng số, với $P_n$ và $R_n$ lần lượt là precision và recall tại ngưỡng thứ $n$:

$$\text{PR-AUC}=\sum_n (R_n-R_{n-1})P_n$$

Khi một mô hình không có khả năng phân biệt hai lớp, đường cong precision theo recall tiệm cận tỷ lệ mẫu dương thực tế, tương ứng giá trị baseline là 0,0647 trên tập validation của Task 5.

**Chỉ số bổ sung.** Ngoài chỉ số chính, quá trình đánh giá ghi nhận thêm ROC-AUC để đo khả năng xếp hạng tổng quát giữa hai lớp, ma trận nhầm lẫn để xác định cặp lớp hay nhầm lẫn, cùng Brier score và log loss để kiểm tra độ chuẩn xác của xác suất trước và sau bước Sigmoid Calibration.

### Chỉ số cho bài toán hồi quy

Các chỉ số đánh giá cho Task 3 (Số sao) sử dụng ký hiệu $y_i$ là số sao thực tế, $\hat y_i$ là số sao dự đoán (đã cắt về đoạn $[1, 5]$), $\bar y$ là trung bình của $y_i$ và $n$ là số mẫu đánh giá:

$$\text{MAE}=\frac{1}{n}\sum_{i=1}^{n}|\hat y_i-y_i|,\qquad \text{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2}$$

$$R^2=1-\frac{\sum_{i=1}^{n}(\hat y_i-y_i)^2}{\sum_{i=1}^{n}(y_i-\bar y)^2},\qquad \text{bias}=\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)$$

- **MAE** đo sai số tuyệt đối trung bình theo đơn vị sao, phản ánh trực tiếp mức chênh lệch trung bình của dự đoán.
- **RMSE** bình phương sai số trước khi lấy căn nên phạt nặng hơn các trường hợp dự đoán lệch xa; khoảng cách giữa RMSE và MAE phản ánh mức độ xuất hiện của sai số lớn.
- **$R^2$** đo phần phương sai của số sao thực tế mà mô hình giải thích được, tiến về 1 khi dự đoán sát thực tế và bằng 0 khi mô hình chỉ dự đoán bằng trung bình cộng.
- **Bias** phản ánh hướng lệch trung bình; giá trị dương cho thấy mô hình có xu hướng chấm cao hơn số sao thực tế và giá trị âm thể hiện xu hướng chấm thấp hơn.
