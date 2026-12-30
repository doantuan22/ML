## Phương pháp đánh giá

Mỗi bài toán có một chỉ số chính để chọn cấu hình, như trong @bang-chi-so-chinh. Các chỉ số khác dùng để đọc kết quả kỹ hơn.

Bảng: Chỉ số chính của từng bài toán {#bang-chi-so-chinh cot=6,3,7}
| Bài toán | Chỉ số chính | Lý do chọn |
|---|---|---|
| Xác suất hủy, luật rủi ro hủy | F1 lớp Hủy | Cân đối giữa phát hiện đơn hủy và báo nhầm |
| Thời điểm hủy, cảm xúc | macro-F1 | Ba lớp có vai trò ngang nhau dù số mẫu chênh lệch |
| Đánh giá khẩn | PR-AUC | Đo khả năng xếp đánh giá khẩn lên trước, chưa cần cố định ngưỡng |
| Số phòng có khách, số sao | MAE | Đọc trực tiếp theo đơn vị phòng hoặc sao |

### Chỉ số cho bài toán phân loại

Accuracy không được dùng làm chỉ số chính vì dữ liệu lệch lớp. Ví dụ, một mô hình luôn dự đoán Không hủy vẫn đạt accuracy 72,5% nhưng không phát hiện được đơn hủy nào.

**Precision và recall.** Gọi $TP$, $FP$, $FN$ là số mẫu dương được dự đoán đúng, số mẫu âm bị báo nhầm và số mẫu dương bị bỏ sót:

$$\text{Precision}=\frac{TP}{TP+FP},\qquad \text{Recall}=\frac{TP}{TP+FN}$$

Precision cho biết trong các đơn bị đánh dấu, bao nhiêu phần thực sự bị hủy. Recall cho biết trong các đơn thực sự bị hủy, bao nhiêu phần được phát hiện.

**F1 và macro-F1.** F1 là trung bình điều hòa của precision và recall, chỉ cao khi cả hai cùng cao. Với bài toán $K$ lớp, macro-F1 là trung bình cộng F1 của các lớp:

$$F_1=\frac{2\cdot\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}},\qquad \text{macro-}F_1=\frac{1}{K}\sum_{k=1}^{K}F_{1,k}$$

**PR-AUC.** Chỉ số này tổng hợp precision qua mọi ngưỡng, với trọng số là phần recall tăng thêm. Ký hiệu $P_n$, $R_n$ là precision và recall tại ngưỡng thứ $n$:

$$\text{PR-AUC}=\sum_n (R_n-R_{n-1})P_n$$

Nếu mô hình không phân biệt được hai lớp, PR-AUC xấp xỉ tỷ lệ mẫu dương, tức khoảng 0,134 với đánh giá khẩn.

Nhóm báo cáo thêm ROC-AUC để đo khả năng xếp hạng chung và ma trận nhầm lẫn để xem các lớp bị nhầm sang nhau thế nào.

### Chỉ số cho bài toán hồi quy

Gọi $y_i$ là giá trị thực, $\hat y_i$ là dự đoán, $\bar y$ là trung bình của $y_i$ và $n$ là số quan sát.

$$\text{MAE}=\frac{1}{n}\sum_{i=1}^{n}|\hat y_i-y_i|,\qquad \text{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2}$$

$$R^2=1-\frac{\sum_{i=1}^{n}(\hat y_i-y_i)^2}{\sum_{i=1}^{n}(y_i-\bar y)^2},\qquad \text{bias}=\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)$$

- **MAE** là sai số trung bình, ví dụ MAE bằng 6 nghĩa là dự báo lệch trung bình 6 phòng mỗi đêm.
- **RMSE** phạt nặng các sai số lớn. RMSE cao hơn MAE nhiều cho thấy có những trường hợp lệch xa.
- **R²** cho biết mô hình giải thích được bao nhiêu phần biến động của giá trị thực. Giá trị càng gần 1 càng tốt.
- **Bias** cho biết hướng lệch. Với dự báo phòng, bias âm nghĩa là dự báo thiếu khách, dễ dẫn đến nhận quá số phòng.
