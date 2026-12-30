# Cơ sở lý thuyết và mô hình liên quan

## Kiến thức nền tảng

### One-hot Encoding và chuẩn hóa z-score

One-hot Encoding biểu diễn mỗi giá trị của một thuộc tính phân loại bằng một cột nhị phân. Cách mã hóa này tránh gán thứ tự số cho các giá trị như tên khách sạn hay kênh đặt phòng.

$$x_j=\mathbf{1}(c=c_j)$$

Với giá trị quan sát $c$, cột $x_j$ nhận 1 nếu $c$ trùng với giá trị $c_j$ và nhận 0 nếu khác. Nhóm dùng cách mã hóa này cho các mô hình cây trên dữ liệu đơn và cho Ridge Regression trên dữ liệu theo đêm.

Các cột số của Ridge có đơn vị khác nhau. Chẳng hạn, số phòng đang giữ là số đếm, còn tỷ lệ hủy kỳ vọng là một tỷ số. Nhóm chuẩn hóa từng cột theo z-score để thang đo ban đầu ít ảnh hưởng đến mức phạt trên hệ số.

$$z=\frac{x-\mu}{\sigma}$$

Trong đó, $x$ là giá trị gốc, $\mu$ và $\sigma$ là trung bình và độ lệch chuẩn của cột trên tập train. Nhóm giữ nguyên hai tham số này khi biến đổi dữ liệu mới. Với cột có phương sai bằng 0, nhóm dùng mẫu số bằng 1.

### TF-IDF

TF-IDF gán trọng số cao cho từ hoặc cụm từ xuất hiện nhiều trong một nhận xét nhưng ít gặp trong toàn bộ tập nhận xét. Nhóm xét cả từ đơn và cặp từ liên tiếp để phân biệt các cách diễn đạt như “clean” và “not clean”.

$$u_{td}=\mathrm{tf}_{td}\left(1+\ln\frac{1+N}{1+n_t}\right),\qquad x_{td}=\frac{u_{td}}{\sqrt{\sum_j u_{jd}^2}}$$

Với nhận xét $d$, $u_{td}$ là trọng số của từ hoặc cụm từ $t$ trước khi chuẩn hóa. Trong $N$ nhận xét của tập train, có $n_t$ nhận xét chứa $t$. Mẫu số của $x_{td}$ là độ dài của vectơ trọng số trên toàn bộ từ vựng. Nếu không có từ nào thuộc từ vựng, vectơ vẫn bằng 0.

Gọi $f$ là số lần $t$ xuất hiện trong $d$. Khi $f>0$, Logistic Regression và Softmax Regression dùng $\mathrm{tf}_{td}=1+\ln f$ để giảm ảnh hưởng của từ lặp lại. Lasso Regression dùng $\mathrm{tf}_{td}=f$. Khi $f=0$, cả ba mô hình đều gán trọng số bằng 0.

### Hàm mất mát và Regularization L1/L2

Hàm mất mát đo mức chênh lệch giữa dự đoán và nhãn thật trên từng mẫu. Với giá trị thực $y_i$ và dự đoán $\hat{y}_i$, Ridge và Lasso dùng một nửa bình phương sai số. Với lớp đúng $y_i$ có xác suất dự đoán $p_{i,y_i}$, Logistic và Softmax dùng Cross-entropy [7].

$$\ell_i^{\mathrm{reg}}=\frac{1}{2}(\hat{y}_i-y_i)^2,\qquad \ell_i^{\mathrm{cls}}=-\ln p_{i,y_i}$$

Nhóm cộng mức phạt lên hệ số vào mất mát trung bình để hạn chế overfitting. Với $m$ mẫu, trọng số mẫu $s_i$ và tập hệ số $w$, hàm mục tiêu là:

$$J=\frac{\sum_{i=1}^{m}s_i\ell_i}{\sum_{i=1}^{m}s_i}+R(w)$$

Softmax dùng trọng số theo lớp để tăng ảnh hưởng của lớp ít mẫu. Ba mô hình còn lại trong nhóm tuyến tính dùng $s_i=1$. Hệ số chặn không chịu phạt. Với $\alpha$ là cường độ phạt, hai dạng Regularization là:

$$R_1(w)=\alpha\sum_j |w_j|,\qquad R_2(w)=\frac{\alpha}{2}\sum_j w_j^2$$

Lasso dùng L1 để đưa một số hệ số về 0 [6]. Ridge, Logistic và Softmax dùng L2 để thu nhỏ các hệ số có độ lớn cao [5], [7]. Với Softmax, tổng trải trên hệ số của tất cả các lớp.

### Mini-batch Gradient Descent và Momentum

Ridge, Lasso, Logistic và Softmax cập nhật tham số sau mỗi batch thay vì đợi xử lý hết tập train. Momentum giữ lại một phần bước cập nhật trước, giúp mô hình tiến nhanh hơn khi các batch liên tiếp cho cùng hướng giảm.

$$v_t=\beta v_{t-1}-\eta_t g_t,\qquad \theta'_t=\theta_{t-1}+v_t$$

Ở bước $t$, $g_t$ là gradient của phần khả vi trong hàm mục tiêu trên batch hiện tại, $\eta_t$ là learning rate và $\beta$ là hệ số Momentum. Vectơ $v_t$ biểu diễn bước cập nhật, với $v_0=0$. Tham số $\theta$ gồm hệ số và hệ số chặn.

Ridge, Logistic và Softmax dùng trực tiếp $\theta'_t$. Riêng Lasso còn áp dụng Soft-thresholding cho các hệ số để xử lý phần phạt L1 như trình bày ở mục 2.2.

### Sigmoid Calibration

Khi Random Forest dùng trọng số để cân bằng lớp, xác suất thô có thể lệch khỏi tỷ lệ hủy quan sát được. Nhóm giữ cố định mô hình đã huấn luyện và dùng tập validation để ước lượng hai hệ số $a$, $b$ của phép hiệu chỉnh:

$$s=\ln\frac{p}{1-p},\qquad q(s)=\frac{1}{1+\exp(as+b)}$$

Trong đó, $p$ là xác suất thô đã được giới hạn cách hai đầu 0 và 1 một lượng dương rất nhỏ để logit $s$ hữu hạn. Nhóm dùng xác suất hủy sau hiệu chỉnh $q(s)$ để phân mức rủi ro.

Với mô hình thời điểm hủy, nhóm hiệu chỉnh riêng từng lớp theo cách phân biệt lớp đó với các lớp còn lại. Gọi $q_k$ là kết quả của lớp $k$. Nhóm chuẩn hóa để các xác suất có tổng bằng 1:

$$p_k=\frac{q_k}{\sum_{j=1}^{3}q_j}$$

Nhóm dùng xác suất đã hiệu chỉnh để ước tính khoản tiền có thể mất khi khách hủy sát ngày. Nhãn thời điểm hủy vẫn lấy theo lớp có xác suất thô cao nhất.
