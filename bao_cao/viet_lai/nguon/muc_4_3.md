## Phương pháp đánh giá

Mỗi task có một chỉ số chính trên tập validation để so sánh các cấu hình (@bang-chi-so-chinh). Các chỉ số khác được dùng để phân tích thêm từng lớp và chất lượng xác suất.

Bảng: Chỉ số chính của năm task {#bang-chi-so-chinh cot=4.8,3,8.2}
| Task | Chỉ số chính | Căn cứ lựa chọn |
|---|---|---|
| 1. Có hủy không | F1 của lớp Hủy | Cân đối giữa bỏ sót đơn hủy và báo nhầm |
| 2. Thời điểm hủy | macro-F1 | Ba lớp có vai trò ngang nhau dù số mẫu lệch |
| 3. Số sao | MAE | Sai số tính trực tiếp bằng số sao |
| 4. Cảm xúc | macro-F1 | Không để lớp Tích cực (73,1%) lấn át hai lớp còn lại |
| 5. Cần phản hồi gấp | PR-AUC | Đo khả năng xếp hạng khi lớp khẩn chỉ chiếm 6,5% |

Kết quả được báo cáo theo hai cách tính trên cùng tập validation:

- **Điểm khi chọn cấu hình:** dùng xác suất do mô hình trả về trực tiếp (xác suất thô). Bài toán hai lớp lấy ngưỡng 0,5, bài toán ba lớp lấy lớp có xác suất lớn nhất.
- **Điểm khi ứng dụng kết luận:** dùng đúng xác suất và ngưỡng của ứng dụng. Task 1 (Có hủy không) và Task 2 (Thời điểm hủy) dùng xác suất đã hiệu chỉnh, Task 5 (Cần phản hồi gấp) dùng ngưỡng 0,1366. Với Task 3 (Số sao) và Task 4 (Cảm xúc), hai cách tính cho cùng kết quả.

### Chỉ số cho bài toán phân loại

Accuracy không được dùng làm chỉ số chính vì dữ liệu mất cân bằng. Ở Task 1, dự đoán mọi đơn là Không hủy vẫn đạt accuracy 72,5% trên tập validation nhưng không phát hiện được đơn hủy nào.

**Precision và recall.** Với $TP$, $FP$ và $FN$ là số mẫu dương được dự đoán đúng, số mẫu âm bị dự đoán thành dương và số mẫu dương bị bỏ sót:

$$\text{Precision}=\frac{TP}{TP+FP},\qquad \text{Recall}=\frac{TP}{TP+FN}$$

Precision cho biết tỷ lệ đúng trong các mẫu được dự đoán là dương. Recall cho biết tỷ lệ mẫu dương được phát hiện.

**F1 và macro-F1.** F1 là trung bình điều hòa của precision và recall, chỉ cao khi cả hai cùng cao. Với $K$ lớp, macro-F1 là trung bình cộng F1 của các lớp:

$$F_1=\frac{2\cdot\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}},\qquad \text{macro-}F_1=\frac{1}{K}\sum_{k=1}^{K}F_{1,k}$$

**PR-AUC.** Chỉ số này tổng hợp precision qua mọi ngưỡng, với trọng số là phần recall tăng thêm. $P_n$ và $R_n$ là precision và recall tại ngưỡng thứ $n$:

$$\text{PR-AUC}=\sum_n (R_n-R_{n-1})P_n$$

Mô hình xếp hạng ngẫu nhiên có PR-AUC xấp xỉ tỷ lệ lớp dương, bằng 0,0647 trên tập validation của Task 5.

**Chỉ số bổ sung.** ROC-AUC đo khả năng xếp mẫu dương cao hơn mẫu âm. Ma trận nhầm lẫn cho biết các lớp hay bị nhầm với nhau. Brier và log loss đo sai số của xác suất, giá trị càng thấp càng tốt.

### Chỉ số cho bài toán hồi quy

Với $y_i$ là số sao thật, $\hat y_i$ là số sao dự đoán đã cắt về đoạn $[1, 5]$, $\bar y$ là trung bình của $y_i$ và $n$ là số mẫu:

$$\text{MAE}=\frac{1}{n}\sum_{i=1}^{n}|\hat y_i-y_i|,\qquad \text{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2}$$

$$R^2=1-\frac{\sum_{i=1}^{n}(\hat y_i-y_i)^2}{\sum_{i=1}^{n}(y_i-\bar y)^2},\qquad \text{bias}=\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)$$

- **MAE** là sai số tuyệt đối trung bình, tính bằng số sao.
- **RMSE** phạt nặng hơn các dự đoán lệch xa.
- **$R^2$** là phần biến thiên của số sao mà mô hình giải thích được, bằng 0 khi mô hình chỉ dự đoán giá trị trung bình.
- **Bias** cho biết hướng lệch: dương khi mô hình chấm cao hơn thực tế, âm khi chấm thấp hơn.
