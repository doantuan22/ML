## Các mô hình/phương pháp liên quan

### Random Forest

**Nguyên lý hoạt động.** Random Forest kết hợp nhiều cây phân loại [8], [9]. Mỗi cây học trên một mẫu Bootstrap tạo bằng cách lấy ngẫu nhiên có hoàn lại $m$ đơn từ tập train gồm $m$ đơn. Một đơn có thể xuất hiện nhiều lần trong mẫu của cây này nhưng không xuất hiện trong mẫu của cây khác. Tại mỗi nút, cây chọn ngẫu nhiên một tập con đặc trưng để tìm phép chia.

Mỗi cây tính trọng số lớp trên mẫu Bootstrap của chính cây đó. Với $K$ lớp và $m_c$ đơn thuộc lớp $c$ trong mẫu, mỗi đơn của lớp này có trọng số $m/(K m_c)$. Gọi $W(S)$ là tổng trọng số tại nút $S$ và $p_c$ là tỷ trọng của lớp $c$ trong tổng đó. Hai độ đo mức độ pha trộn các lớp là Gini và Entropy:

$$G(S)=1-\sum_c p_c^2,\qquad H(S)=-\sum_{c:p_c>0}p_c\log_2 p_c$$

Cả hai độ đo đều bằng 0 khi mọi đơn tại nút thuộc cùng một lớp. Với độ đo $I$ là Gini hoặc Entropy, mức giảm khi chia $S$ thành hai nút con $L$ và $R$ là:

$$\Delta I=I(S)-\frac{W(L)}{W(S)}I(L)-\frac{W(R)}{W(S)}I(R)$$

Cây xét các ngưỡng giữa hai giá trị liên tiếp khác nhau của từng đặc trưng đã chọn. Trong các phép chia bảo đảm số mẫu tối thiểu ở mỗi lá, cây tìm phép chia có $\Delta I$ lớn nhất. Nút trở thành lá khi chỉ còn một lớp, đạt giới hạn độ sâu, không đủ mẫu hoặc không có phép chia hợp lệ làm giảm độ pha trộn.

**Kiến trúc tổng quát.** Mỗi cây nhận cùng một đơn $x$ khi dự đoán. Tại mỗi nút trong, đơn đi sang trái nếu giá trị đặc trưng không vượt ngưỡng và sang phải nếu vượt ngưỡng. Lá trả về tỷ trọng có trọng số $p_{tc}(x)$ của từng lớp $c$ trong cây thứ $t$. Với $T$ cây, Soft Voting lấy trung bình các xác suất theo từng lớp:

$$\hat{p}_c(x)=\frac{1}{T}\sum_{t=1}^{T}p_{tc}(x)$$

**Ưu điểm và hạn chế.** Các phép chia liên tiếp cho phép cây biểu diễn quan hệ giữa nhiều đặc trưng. Khi các cây không cùng mắc một sai số, phép lấy trung bình có thể giảm biến động của dự đoán. Chi phí lưu trữ và dự đoán tăng theo số cây. Đường đi của một đơn trong một cây chỉ giải thích được phần đóng góp của cây đó.

**Khả năng áp dụng vào bài toán.** Random Forest của Task 1 (Có hủy không) dùng Entropy để phân biệt đơn hủy và đơn không hủy. Random Forest của Task 2 (Thời điểm hủy) dùng Gini trên các đơn đã hủy để ước lượng xác suất của ba lớp Sớm, Vừa và Sát ngày. Các xác suất của Task 2 có điều kiện là đơn bị hủy.

### Lasso Regression

**Nguyên lý hoạt động.** Lasso Regression ước lượng một hàm tuyến tính với mức phạt L1 [6]. Gọi $y_i$ là số sao thực tế, $\mu$ và $\sigma$ là trung bình và độ lệch chuẩn của số sao trên tập train. Mô hình tính sai số $e_i$ trên thang nhãn đã chuẩn hóa. Với vectơ đặc trưng $x_i$, bộ hệ số $w$ và hệ số chặn $b$, sai số và hàm mục tiêu trên $m$ đánh giá là:

$$e_i=b+w^\top x_i-\frac{y_i-\mu}{\sigma},\qquad J=\frac{1}{2m}\sum_{i=1}^{m}e_i^2+\alpha\sum_j|w_j|$$

Sau bước Momentum, Soft-thresholding biến đổi từng hệ số tạm thời $u_j$ theo learning rate $\eta$ và cường độ phạt $\alpha$:

$$w_j=\mathrm{sign}(u_j)\max(|u_j|-\eta\alpha,0)$$

Hệ số có độ lớn không vượt $\eta\alpha$ trở về 0. Các hệ số khác giữ nguyên dấu và giảm độ lớn một lượng $\eta\alpha$. Hệ số chặn không qua bước này.

**Kiến trúc tổng quát.** Đầu vào gồm 10.000 đặc trưng TF-IDF và bốn đặc trưng khen, chê. Sau huấn luyện, mô hình quy đổi các hệ số về đơn vị sao. Dự đoán cuối cùng tương đương với việc đổi thang và giới hạn kết quả trong đoạn từ 1 đến 5:

$$\hat{y}=\max(1,\min(5,\mu+\sigma(b+w^\top x)))$$

**Ưu điểm và hạn chế.** Trước khi giới hạn kết quả, đóng góp của đặc trưng thứ $j$ vào số sao là $\sigma w_j x_j$. Dấu của tích này cho biết đặc trưng làm tăng hay giảm số sao ước lượng. L1 có khả năng loại đặc trưng, nhưng với $\alpha=0{,}000001$, cả 10.004 hệ số của Lasso trong ứng dụng đều khác 0.

**Khả năng áp dụng vào bài toán.** Task 3 (Số sao) cần một ước lượng trên thang có thứ tự. Khi độ lệch tuyệt đối tăng gấp đôi, bình phương sai số tăng gấp bốn. Ứng dụng giữ giá trị dự đoán liên tục và hiển thị các từ hoặc đặc điểm có đóng góp lớn nhất vào số sao.

### Softmax Regression

**Nguyên lý hoạt động.** Softmax Regression tính đồng thời xác suất của $K$ lớp loại trừ nhau [7]. Mỗi lớp $k$ có vectơ hệ số $w_k$ và hệ số chặn $b_k$. Với đánh giá thứ $i$, điểm tuyến tính $z_{ik}$ và xác suất $p_{ik}$ của lớp $k$ là:

$$z_{ik}=b_k+w_k^\top x_i,\qquad p_{ik}=\frac{\exp(z_{ik})}{\sum_{r=1}^{K}\exp(z_{ir})}$$

Gọi $y_i$ là lớp đúng và $m_{y_i}$ là số mẫu thuộc lớp đó trong tập train gồm $m$ mẫu. Trọng số $s_i=m/(K m_{y_i})$ làm cho các lớp có tổng trọng số bằng nhau trên tập train. Hàm mục tiêu kết hợp Cross-entropy có trọng số với mức phạt L2:

$$J=-\frac{\sum_i s_i\ln p_{i,y_i}}{\sum_i s_i}+\frac{\alpha}{2}\sum_{k=1}^{K}\sum_j w_{kj}^2$$

**Kiến trúc tổng quát.** Ba bộ hệ số cùng nhận một vectơ gồm 20.000 đặc trưng TF-IDF và bảy đặc trưng về khen, chê, phủ định và độ dài. Mẫu số chung trong công thức Softmax bảo đảm tổng xác suất của ba lớp bằng 1. Ứng dụng chọn lớp có xác suất cao nhất.

**Ưu điểm và hạn chế.** Một cụm từ có thể làm tăng điểm của lớp này nhưng giảm điểm của lớp khác. Cross-entropy không xét thứ tự giữa các lớp. Với một đánh giá tiêu cực, nếu xác suất của lớp đúng giữ nguyên thì mất mát không đổi dù phần xác suất còn lại nghiêng về Trung lập hay Tích cực.

**Khả năng áp dụng vào bài toán.** Task 4 (Cảm xúc) phân biệt Tiêu cực, Trung lập và Tích cực. Mỗi đánh giá có đúng một nhãn. Lớp Tích cực chiếm đa số trong tập train. Trọng số theo lớp làm tăng ảnh hưởng của từng mẫu Tiêu cực và Trung lập khi cập nhật hệ số.

### Logistic Regression

**Nguyên lý hoạt động.** Logistic Regression dùng hàm Sigmoid để biến điểm tuyến tính $z_i$ thành xác suất $p_i$ của lớp dương [7]. Với vectơ đặc trưng $x_i$, bộ hệ số $w$ và hệ số chặn $b$, mô hình tính:

$$z_i=b+w^\top x_i,\qquad p_i=\frac{1}{1+\exp(-z_i)}$$

Nhãn $y_i$ bằng 1 nếu đánh giá cần phản hồi gấp và bằng 0 trong trường hợp còn lại. Mỗi đánh giá trong $m$ mẫu có cùng trọng số. Hàm mục tiêu gồm Cross-entropy nhị phân trung bình và mức phạt L2:

$$J=-\frac{1}{m}\sum_{i=1}^{m}\left[y_i\ln p_i+(1-y_i)\ln(1-p_i)\right]+\frac{\alpha}{2}\sum_j w_j^2$$

**Kiến trúc tổng quát.** Mô hình nhận 20.000 đặc trưng TF-IDF và trả về một xác suất khẩn cho mỗi đánh giá. Ứng dụng gắn cờ khi $p_i\geq\tau$, với $\tau$ là ngưỡng xác định trên tập validation.

**Ưu điểm và hạn chế.** Tích $w_jx_{ij}$ cho biết đặc trưng thứ $j$ đóng góp bao nhiêu vào điểm $z_i$. Các đóng góp được cộng tuyến tính. Nếu một từ phủ định đứng cách xa từ được bổ nghĩa, đặc trưng từ đơn và cặp từ liên tiếp không biểu diễn trực tiếp quan hệ giữa hai từ đó.

**Khả năng áp dụng vào bài toán.** Task 5 (Cần phản hồi gấp) dùng đánh giá 1 sao làm lớp dương. Xác suất khẩn cho phép xếp thứ tự ưu tiên ngay cả khi nhiều đánh giá cùng được gắn cờ. Hạ ngưỡng $\tau$ có thể giảm số đánh giá khẩn bị bỏ sót nhưng làm tăng số cảnh báo sai.
