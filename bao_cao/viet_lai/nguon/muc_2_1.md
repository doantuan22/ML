# Cơ sở lý thuyết và mô hình liên quan

## Kiến thức nền tảng

### One-hot Encoding

One-hot Encoding biểu diễn các giá trị của một thuộc tính phân loại bằng các cột nhị phân. Cách mã hóa này cho phép Random Forest kiểm tra từng loại khách sạn hoặc kênh đặt phòng mà không gán thứ tự cho các giá trị đó.

$$x_j=\mathbf{1}(c=c_j)$$

Với giá trị quan sát $c$, cột $x_j$ nhận 1 nếu $c$ trùng với giá trị $c_j$ và nhận 0 nếu khác. Bộ mã hóa xác định danh sách cột trên tập train và giữ nguyên danh sách này khi xử lý đơn mới.

Cả hai bài toán về đơn đặt phòng đều gộp các quốc gia ít gặp vào một cột chung. Task 1 (Có hủy không) áp dụng cách gộp tương tự cho mã đại lý. Task 2 (Thời điểm hủy) không dùng mã đại lý. Các cột số như số ngày đặt trước và tổng số đêm lưu trú giữ nguyên giá trị khi đưa vào cây.

### TF-IDF

TF-IDF biểu diễn mỗi đánh giá bằng một vectơ trọng số của các từ đơn và cặp từ liên tiếp. Chẳng hạn, “clean” và “not clean” có thể nhận hai hệ số riêng. Từ vựng và tần suất xuất hiện của từng từ trong tập văn bản được xác định trên tập train.

Gọi $f_{td}$ là số lần từ hoặc cụm từ $t$ xuất hiện trong đánh giá $d$. Khi $f_{td}>0$, Lasso Regression dùng $\mathrm{tf}_{td}=f_{td}$. Softmax Regression và Logistic Regression dùng $\mathrm{tf}_{td}=1+\ln f_{td}$ để giảm ảnh hưởng của việc lặp từ. Khi $f_{td}=0$, cả ba mô hình đều đặt $\mathrm{tf}_{td}=0$.

Trong $N$ đánh giá của tập train, có $n_t$ đánh giá chứa $t$. Với cùng số lần xuất hiện trong một đánh giá, từ càng phổ biến trên tập train càng có trọng số $u_{td}$ thấp. Mỗi phần tử của vectơ trọng số khác 0 được chia cho chuẩn L2 của vectơ để thu được đặc trưng $x_{td}$:

$$u_{td}=\mathrm{tf}_{td}\left(1+\ln\frac{1+N}{1+n_t}\right),\qquad x_{td}=\frac{u_{td}}{\sqrt{\sum_j u_{jd}^2}}$$

Tổng ở mẫu số tính trên toàn bộ từ vựng. Nếu đánh giá không chứa từ hoặc cụm từ nào thuộc từ vựng, vectơ TF-IDF vẫn bằng 0.

Lasso và Softmax ghép thêm bốn đặc trưng tính theo từ điển khen, chê [3], [4]. Gọi $L$ là số từ trong đánh giá, $n=\max(L,1)$, $a$ và $b$ lần lượt là số lần xuất hiện của từ khen và từ chê. Hai tỷ lệ $a/n$ và $b/n$ đo tần suất khen và chê. Hai đặc trưng còn lại đo mức độ xuất hiện đồng thời và độ chênh lệch tương đối giữa hai loại từ:

$$r=\frac{\min(a,b)}{n},\qquad h=\frac{a-b}{\max(a+b,1)}$$

Softmax bổ sung hai đặc trưng phủ định và một đặc trưng độ dài. Đặc trưng thứ nhất là số lần xuất hiện của “not”, “no” hoặc “never” chia cho $n$. Đặc trưng thứ hai chỉ đếm những lần có ít nhất một từ khen trong hai từ kế tiếp rồi chia cho $n$. Cách đếm này bao quát cả “not good” và “not very clean”. Đặc trưng độ dài là $\ln(1+L)$.

Mỗi cột bổ sung có một hệ số tỷ lệ riêng bằng phân vị thứ 99 của giá trị tuyệt đối trên tập train. Nếu phân vị này bằng 0, hệ số tỷ lệ nhận giá trị 1. Với giá trị gốc $v$ và hệ số tỷ lệ $s$, giá trị đưa vào mô hình nằm trong đoạn $[-1,1]$:

$$v'=\max(-1,\min(1,v/s))$$

Logistic chỉ nhận vectơ TF-IDF.

### Hàm mất mát và Regularization L1/L2

Hàm mất mát đo sai lệch giữa dự đoán và nhãn thật. Lasso tính bình phương sai số trên thang nhãn dùng khi huấn luyện. Softmax và Logistic dùng Cross-entropy, tức logarit âm của xác suất gán cho lớp đúng [7]. Với mẫu $i$, hai dạng mất mát là:

$$\ell_i^{\mathrm{reg}}=(\hat{y}_i-y_i)^2,\qquad \ell_i^{\mathrm{cls}}=-\ln p_{i,y_i}$$

Hàm mục tiêu của Lasso cộng mức phạt L1 vào một nửa sai số bình phương trung bình. Softmax và Logistic cộng mức phạt L2 vào Cross-entropy trung bình. Softmax tính trung bình có trọng số để tăng ảnh hưởng của các lớp ít mẫu. Logistic gán trọng số như nhau cho mọi mẫu.

Với cường độ phạt $\alpha$ và các hệ số $w_j$, hai dạng Regularization là:

$$R_1(w)=\alpha\sum_j |w_j|,\qquad R_2(w)=\frac{\alpha}{2}\sum_j w_j^2$$

L1 có thể đưa hệ số về đúng 0 [6]. L2 phạt theo bình phương độ lớn của hệ số [7]. Với Softmax, tổng bình phương bao gồm hệ số của tất cả các lớp. Cả ba mô hình đều không phạt hệ số chặn.

### Mini-batch Gradient Descent và Momentum

Lasso, Softmax và Logistic cập nhật tham số sau mỗi batch. Một epoch kết thúc khi mô hình đã xử lý hết các batch của tập train. Momentum giữ lại một phần bước cập nhật trước để tích lũy các bước cùng hướng.

$$v_t=\beta v_{t-1}-\eta_t g_t,\qquad \theta'_t=\theta_{t-1}+v_t$$

Ở bước $t$, $\theta$ gồm các hệ số và hệ số chặn, $g_t$ là gradient của phần khả vi trong hàm mục tiêu trên batch hiện tại. Đại lượng $\eta_t$ là learning rate, $\beta$ là hệ số Momentum và $v_0=0$. Lasso giữ $\eta_t$ cố định. Softmax và Logistic chia $\eta_t$ cho 5 khi hàm mục tiêu không cải thiện trong 5 epoch liên tiếp.

Với Softmax và Logistic, $g_t$ đã bao gồm gradient của mức phạt L2. Hai mô hình dùng trực tiếp $\theta'_t$ làm tham số mới. Với Lasso, $g_t$ chỉ phụ thuộc vào sai số dự đoán và dữ liệu của batch. Bước Soft-thresholding ở mục 2.2 xử lý riêng mức phạt L1.

### Sigmoid Calibration

Khi Random Forest cân bằng lớp bằng trọng số, tỷ trọng của một lớp tại lá có thể khác tần suất quan sát của lớp đó. Sigmoid Calibration giữ cố định các cây và ước lượng hai tham số $a$, $b$ trên tập validation. Gọi $p_0$ là xác suất thô của lớp cần hiệu chỉnh và $s$ là logit của $p_0$. Giá trị $p_0$ được chặn trong khoảng $(0, 1)$ trước khi lấy logarit. Xác suất sau hiệu chỉnh là:

$$s=\ln\frac{p_0}{1-p_0},\qquad q(s)=\frac{1}{1+\exp(as+b)}$$

Ở Task 1, ứng dụng dùng xác suất hủy đã hiệu chỉnh để kết luận có hủy hay không và phân mức rủi ro. Ở Task 2, mỗi lớp có một hàm Sigmoid riêng để phân biệt lớp đó với hai lớp còn lại. Gọi $q_k$ là đầu ra của hàm thứ $k$. Phép chuẩn hóa sau đây bảo đảm tổng ba xác suất bằng 1:

$$p_k=\frac{q_k}{\sum_{j=1}^{3}q_j}$$

Ứng dụng lấy lớp có xác suất đã hiệu chỉnh $p_k$ cao nhất làm nhãn thời điểm hủy.
