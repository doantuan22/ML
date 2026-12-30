## Phương pháp đánh giá

### Chỉ số cho bài toán phân loại

Nhóm không dùng accuracy làm chỉ số chính vì cả năm bài toán phân loại đều bị lệch lớp [7]. Trên tập đơn đặt phòng, đơn hủy chỉ chiếm 27,5%; một mô hình luôn dự đoán Không hủy vẫn đạt accuracy 72,5% nhưng hoàn toàn vô dụng. Tương tự, đánh giá khẩn chỉ chiếm 13,4% và lớp Trung lập chiếm 13,5%, khiến accuracy bị chi phối bởi lớp đa số và che khuất sai số trên các lớp thiểu số cần quan tâm. Accuracy chỉ được ghi nhận như chỉ số tham khảo đi kèm các thước đo chuyên biệt hơn.

Với bài toán phân loại nhị phân tại một ngưỡng quyết định, ký hiệu $TP$, $FP$, $FN$ lần lượt là số mẫu dương tính đúng, dương tính giả và âm tính giả. **Precision** đo độ tin cậy khi mô hình báo động, còn **recall** đo khả năng bao phủ hết các trường hợp mục tiêu:

$$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}$$

Hai đại lượng này thường đánh đổi lẫn nhau khi thay đổi ngưỡng xác suất. **F1** là trung bình điều hòa của precision và recall, chỉ đạt giá trị cao khi cả hai cùng tốt:

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

Nhóm chọn F1 của lớp Hủy làm chỉ số chính cho mô hình xác suất hủy và cây luật rủi ro nhằm cân bằng giữa tỷ lệ phát hiện đơn hủy thật và tỷ lệ báo nhầm gây phiền khách đến nhận phòng.

Với bài toán phân loại ba lớp (thời điểm hủy gồm Sớm, Vừa, Sát ngày; cảm xúc gồm Tiêu cực, Trung lập, Tích cực), nhóm tính F1 riêng cho từng lớp $c \in \{1, \dots, C\}$ ($C = 3$) rồi lấy trung bình cộng không trọng số để thu được **macro-F1**:

$$\text{macro-}F_1 = \frac{1}{C} \sum_{c=1}^{C} F_{1,c}$$

Macro-F1 gán trọng số ngang nhau cho cả ba lớp bất kể quy mô mẫu, buộc mô hình phải phân loại tốt cả hai lớp ít mẫu nhưng quan trọng về nghiệp vụ là lớp Vừa và lớp Trung lập, thay vì chỉ tối ưu cho lớp Sớm hay lớp Tích cực chiếm đa số.

Với bài toán nhận diện đánh giá khẩn, mô hình cần xếp hạng các nhận xét có khả năng khẩn lên đầu danh sách trước khi chốt ngưỡng phục vụ vận hành. Nhóm chọn **PR-AUC** (tính theo average precision trên đường cong precision–recall qua các ngưỡng $n$):

$$\text{PR-AUC} = \sum_{n} (R_n - R_{n-1}) P_n$$

Trong công thức trên, $P_n$ và $R_n$ là precision và recall tại ngưỡng thứ $n$. Khác với ROC-AUC vốn dễ lạc quan khi lớp âm chiếm 86,6%, PR-AUC tập trung trực tiếp vào chất lượng xếp hạng của lớp khẩn thiểu số và không phụ thuộc vào một ngưỡng cắt cố định. Ngoài ra, nhóm dùng thêm ma trận nhầm lẫn để quan sát chi tiết chiều nhầm lẫn giữa các lớp trên tập validation.

### Chỉ số cho bài toán hồi quy

Hai bài toán hồi quy là dự báo số phòng có khách (đơn vị: phòng) và dự đoán số sao (đơn vị: sao). Gọi $y_i$ là giá trị thực tế, $\hat{y}_i$ là giá trị dự đoán trên $n$ quan sát và $\bar{y}$ là trung bình của $y_i$. **MAE** (Mean Absolute Error) đo sai số tuyệt đối trung bình theo đúng đơn vị của đại lượng dự báo:

$$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

Nhóm chọn MAE làm chỉ số chính cho cả hai bài toán hồi quy vì giá trị dễ diễn giải trực tiếp trong quyết định nhận thêm đơn đặt phòng và không bị khuếch đại quá mức bởi một vài đêm hoặc nhận xét lệch lớn.

Để nhận biết các trường hợp sai số cực đoan và xu hướng lệch hệ thống, nhóm báo cáo thêm **RMSE** (Root Mean Squared Error), hệ số xác định **$R^2$** và độ lệch trung bình **bias**:

$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}, \qquad R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}, \qquad \text{bias} = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)$$

RMSE phạt nặng các sai số lớn theo bình phương nên luôn lớn hơn hoặc bằng MAE; khoảng cách giữa RMSE và MAE cho thấy mức độ xuất hiện của các trường hợp dự đoán lệch sâu. Chỉ số $R^2$ đo tỷ lệ phương sai của biến mục tiêu được mô hình giải thích so với dự đoán bằng trung bình mẫu. Trong khi đó, bias giữ nguyên dấu để chỉ rõ mô hình đang dự báo cao hơn (bias dương) hay thấp hơn (bias âm) thực tế về mặt trung bình, qua đó cảnh báo nguy cơ đánh giá thừa số phòng còn trống khi lập kế hoạch nhận thêm đơn.
