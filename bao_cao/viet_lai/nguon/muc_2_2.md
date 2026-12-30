## Các mô hình/phương pháp liên quan

### Decision Tree

**Nguyên lý hoạt động.** Decision Tree chia tập mẫu thành các nhóm ngày càng đồng nhất về nhãn [8]. Tại nút chứa tập đơn $S$, gọi $p_c$ là tỷ lệ đơn thuộc lớp $c$. Chỉ số Gini bằng 0 khi tất cả đơn tại nút cùng lớp:

$$G(S)=1-\sum_c p_c^2$$

Mỗi phép chia theo một đặc trưng và một ngưỡng tạo ra hai tập con $L$ và $R$. Cây chọn phép chia hợp lệ làm giảm Gini nhiều nhất. Với $n$, $n_L$ và $n_R$ lần lượt là số mẫu ở nút cha, nút trái và nút phải, mức giảm là:

$$\Delta G=G(S)-\frac{n_L}{n}G(L)-\frac{n_R}{n}G(R)$$

**Kiến trúc tổng quát.** Nút gốc chứa toàn bộ mẫu train. Mỗi nút trong kiểm tra một điều kiện, chẳng hạn thời gian đặt trước có vượt một ngưỡng hay không. Một đơn mới đi theo đúng một nhánh ở mỗi nút cho đến khi gặp lá. Lá lưu phân bố lớp của các đơn thỏa mãn toàn bộ điều kiện trên đường đi.

**Ưu điểm và hạn chế.** Nhân viên có thể đối chiếu từng điều kiện với thông tin trên đơn. Tuy nhiên, một thay đổi nhỏ trong dữ liệu có thể làm đổi phép chia gần gốc và các luật bên dưới. Cây quá sâu còn dễ tạo ra các luật chỉ đúng với vài đơn.

**Khả năng áp dụng vào bài toán.** Nhóm giới hạn cây luật rủi ro ở độ sâu 6 và yêu cầu mỗi lá có ít nhất 200 đơn. Tỷ lệ hủy tại lá là căn cứ để gợi ý cách xử lý cho các đơn cùng thỏa mãn một luật, chẳng hạn gửi nhắc xác nhận hoặc liên hệ với đại lý.

### Random Forest

**Nguyên lý hoạt động.** Random Forest kết hợp nhiều cây được huấn luyện trên các mẫu Bootstrap [9]. Mỗi mẫu Bootstrap được tạo bằng cách lấy mẫu có hoàn lại từ tập train. Tại mỗi nút, cây chỉ xét một tập con đặc trưng chọn ngẫu nhiên. Hai nguồn ngẫu nhiên này giúp các cây ít phụ thuộc vào cùng một đặc trưng.

Ngoài Gini, cây có thể dùng Entropy để đo mức độ pha trộn các lớp tại nút. Với $p_c$ là tỷ trọng của lớp $c$ sau khi tính trọng số mẫu, Entropy có dạng:

$$H(S)=-\sum_{c:p_c>0}p_c\log_2 p_c$$

**Kiến trúc tổng quát.** Mỗi cây nhận cùng một đơn $x$ khi dự đoán. Gọi $p_{tc}(x)$ là xác suất lớp $c$ tại lá mà đơn đi tới trong cây thứ $t$. Với $T$ cây, Soft Voting lấy trung bình các xác suất theo từng lớp:

$$\hat{p}_c(x)=\frac{1}{T}\sum_{t=1}^{T}p_{tc}(x)$$

**Ưu điểm và hạn chế.** Khi các cây mắc lỗi khác nhau, lấy trung bình giúp dự đoán ít biến động hơn so với dùng một cây. Đổi lại, mô hình cần lưu nhiều nút và phải duyệt tất cả các cây cho mỗi đơn. Một đường đi riêng lẻ không giải thích được toàn bộ dự đoán.

**Khả năng áp dụng vào bài toán.** Nhóm dùng Entropy để dự đoán xác suất hủy trên toàn bộ tập đơn và Gini để phân loại thời điểm hủy trên các đơn đã hủy. Mỗi mô hình gồm 100 cây. Mô hình thứ hai ước lượng xác suất có điều kiện, nên tỷ lệ Sát ngày chỉ có ý nghĩa khi giả định khách sẽ hủy.

### Ridge Regression

**Nguyên lý hoạt động.** Ridge Regression tìm hàm dự báo tuyến tính có sai số bình phương nhỏ, đồng thời hạn chế độ lớn của các hệ số bằng Regularization L2 [5]. Với mẫu $i$, dự báo và sai số được tính như sau:

$$\hat{y}_i=b+\sum_{j=1}^{d}w_j x_{ij},\qquad e_i=\hat{y}_i-y_i$$

Trong đó, $x_{ij}$ là giá trị đặc trưng thứ $j$, $w_j$ là hệ số tương ứng, $b$ là hệ số chặn và $y_i$ là số phòng có khách thực tế. Trên $m$ mẫu và $d$ đặc trưng, mô hình cực tiểu hóa:

$$J=\frac{1}{2m}\sum_{i=1}^{m}e_i^2+\frac{\alpha}{2}\sum_{j=1}^{d}w_j^2$$

**Kiến trúc tổng quát.** Một dòng đầu vào biểu diễn một khách sạn trong một đêm. Mỗi đặc trưng đóng góp một lượng $w_j x_{ij}$ vào dự báo. Mô hình cộng các phần đóng góp với hệ số chặn để trả về một giá trị thực. Nhóm huấn luyện riêng bộ hệ số cho từng khoảng thời gian dự báo.

**Ưu điểm và hạn chế.** Khi nhiều cột mang thông tin gần giống nhau, các bộ hệ số rất khác nhau có thể cho dự báo tương tự. Với $\alpha>0$, Ridge ưu tiên bộ hệ số có tổng bình phương nhỏ hơn nếu sai số bằng nhau. Tuy nhiên, mô hình không tự học được quan hệ phi tuyến từ các cột gốc.

**Khả năng áp dụng vào bài toán.** Số phòng đang giữ cho cùng một đêm ở các lần thống kê gần nhau thường biến động cùng chiều. Ridge cho phép giữ các cột này để dự báo số phòng có khách. Nhóm bổ sung logarit của số phòng đang giữ sau khi cộng 1 và bình phương tỷ lệ hủy kỳ vọng để biểu diễn quan hệ phi tuyến.

### Lasso Regression

**Nguyên lý hoạt động.** Lasso Regression dùng Regularization L1 để chọn đặc trưng trong quá trình ước lượng hệ số [6]. Gọi $e_i$ là chênh lệch giữa số sao dự đoán và số sao thực tế của nhận xét thứ $i$. Với $m$ nhận xét, $d$ đặc trưng và cường độ phạt $\alpha$, hàm mục tiêu là:

$$J=\frac{1}{2m}\sum_{i=1}^{m}e_i^2+\alpha\sum_{j=1}^{d}|w_j|$$

Sau bước cập nhật bằng Momentum, nhóm áp dụng Soft-thresholding cho từng hệ số tạm thời $u_j$. Với learning rate $\eta$, hệ số mới là:

$$w_j=\mathrm{sign}(u_j)\max(|u_j|-\eta\alpha,0)$$

Phép biến đổi giữ dấu của hệ số có độ lớn vượt $\eta\alpha$ và đưa các hệ số còn lại về 0. Hệ số chặn không qua bước này.

**Kiến trúc tổng quát.** Mô hình ghép vectơ TF-IDF với bốn đặc trưng từ điển khen, chê [3], [4]. Tổng có trọng số của các đặc trưng cộng với hệ số chặn cho mức sao ước lượng. Khi dự đoán, nhóm giới hạn giá trị này trong đoạn từ 1 đến 5.

**Ưu điểm và hạn chế.** Chỉ các đặc trưng có hệ số khác 0 mới đóng góp vào dự đoán. Điều này giúp thu hẹp danh sách từ cần xem xét. Nếu nhiều cụm từ gần nghĩa thường xuất hiện cùng nhau, mô hình có thể giữ một cụm và loại các cụm còn lại. Hệ số bằng 0 vì thế chưa đủ để kết luận một từ không mang thông tin.

**Khả năng áp dụng vào bài toán.** Lasso cho phép ước lượng mức sao từ văn bản mà không cần làm tròn thành nhãn nguyên. Hàm mất mát phạt nặng hơn khi dự đoán cách xa mức sao khách đã chọn. Cường độ phạt được chọn cho dữ liệu này rất nhỏ nên các hệ số chỉ bị thu nhỏ, chưa bị đưa về 0. Tác dụng của L1 trong mô hình vì vậy là hạn chế overfitting, không phải rút gọn danh sách từ.

### Logistic Regression

**Nguyên lý hoạt động.** Logistic Regression mô hình hóa xác suất của một trong hai lớp [7]. Với vectơ đặc trưng $x$, bộ hệ số $w$ và hệ số chặn $b$, hàm Sigmoid biến điểm tuyến tính $z$ thành xác suất khẩn $p$:

$$z=b+w^\top x,\qquad p=\frac{1}{1+\exp(-z)}$$

Nhãn $y$ bằng 1 nếu đánh giá thuộc lớp khẩn và bằng 0 trong trường hợp còn lại. Cross-entropy cho một mẫu là:

$$\ell=-y\ln p-(1-y)\ln(1-p)$$

Khi đánh giá thuộc lớp khẩn, mất mát tăng nếu $p$ tiến về 0. Với lớp còn lại, mất mát tăng nếu $p$ tiến về 1.

**Kiến trúc tổng quát.** Mô hình nhận vectơ TF-IDF gồm 10.000 đặc trưng. Mỗi từ hoặc cụm từ có một hệ số. Sau bước tính xác suất, ứng dụng gắn cờ khi $p$ lớn hơn hoặc bằng ngưỡng $\tau$ đã chọn trên tập validation.

**Ưu điểm và hạn chế.** Với mỗi nhận xét, tích $w_jx_j$ cho biết đặc trưng thứ $j$ làm tăng hay giảm điểm $z$ và đóng góp bao nhiêu. Tuy nhiên, mô hình cộng các đóng góp độc lập nên khó nhận ra một lời khen mang ý mỉa mai hoặc một phủ định nằm xa từ được bổ nghĩa.

**Khả năng áp dụng vào bài toán.** Khi cần ưu tiên phát hiện đánh giá khẩn, nhóm có thể hạ ngưỡng $\tau$ mà không phải huấn luyện lại. Cách này giảm nguy cơ bỏ sót nhưng có thể làm tăng số đánh giá thông thường mà nhân viên phải đọc.

### Softmax Regression

**Nguyên lý hoạt động.** Softmax Regression tính đồng thời xác suất của các lớp loại trừ nhau [7]. Mỗi lớp $k$ có vectơ hệ số $w_k$ và hệ số chặn $b_k$. Với cùng một nhận xét $x$, mô hình tính điểm $z_k$ và xác suất $p_k$ cho từng lớp:

$$z_k=b_k+w_k^\top x,\qquad p_k=\frac{\exp(z_k)}{\sum_{j=1}^{K}\exp(z_j)}$$

Trong đó, $K$ là số lớp. Mẫu số chung đảm bảo tổng các xác suất bằng 1. Mô hình chọn lớp có xác suất cao nhất và dùng Cross-entropy của lớp đúng để học các hệ số.

**Kiến trúc tổng quát.** Nhóm ghép 20.000 đặc trưng TF-IDF với bảy đặc trưng về từ khen, từ chê, phủ định và độ dài nhận xét. Ba bộ hệ số cùng nhận vectơ này và lần lượt cho điểm của các lớp Tiêu cực, Trung lập và Tích cực. Mô hình dùng trọng số lớp khi tính mất mát và dùng Regularization L2 cho cả ba bộ hệ số.

**Ưu điểm và hạn chế.** Một cụm từ có thể làm tăng điểm của lớp này nhưng giảm điểm của lớp khác. Tuy nhiên, hàm mất mát chỉ xét xác suất của lớp đúng. Với cùng xác suất gán cho lớp Tiêu cực trên một mẫu tiêu cực, mô hình chịu cùng mức phạt dù phần xác suất còn lại nghiêng về Trung lập hay Tích cực.

**Khả năng áp dụng vào bài toán.** Với ba nhãn cảm xúc, khách sạn có thể theo dõi riêng tỷ trọng lời khen và nhận xét trung lập. Chẳng hạn, tỷ trọng đánh giá tiêu cực có thể giữ nguyên trong khi nhiều khách chuyển từ hài lòng sang trung lập. Chỉ theo dõi số đánh giá khẩn sẽ khó nhận ra thay đổi này.
