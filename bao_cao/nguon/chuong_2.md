# Cơ sở lý thuyết và mô hình liên quan

## Kiến thức nền tảng

### Biểu diễn dữ liệu dạng bảng

Đơn vị quan sát phụ thuộc vào câu hỏi cần trả lời. Khi dự đoán khả năng hủy, mỗi mẫu là một đơn đặt phòng. Khi dự báo số phòng có khách, mỗi mẫu ứng với một khách sạn trong một đêm. Với dữ liệu văn bản, mỗi mẫu là một đánh giá của khách. Sự khác biệt này quyết định cách xác định nhãn và những thông tin có thể dùng để dự đoán.

Ký hiệu $N$ là số mẫu trong tập đang xét. Mẫu thứ $i$ gồm vectơ đặc trưng $x_i$ và nhãn thực $y_i$. Mô hình nhận $x_i$ để đưa ra dự đoán $\hat y_i$. Với bài toán phân loại, nhãn chỉ một trong $K$ lớp. Với bài toán dự báo một đại lượng, nhãn là giá trị quan sát được của đại lượng đó. Chẳng hạn, cùng một đánh giá có thể dùng để nhận diện tình trạng khẩn hoặc dự đoán số sao, nhưng hai đầu ra có ý nghĩa khác nhau.

**One-hot Encoding.** Các giá trị của một biến như tên khách sạn không có thứ tự lớn nhỏ. Nếu gán cho mỗi tên một số nguyên rồi dùng như một đại lượng liên tục, mô hình tuyến tính sẽ coi khoảng cách giữa các mã là có ý nghĩa. One-hot Encoding dành một cột riêng cho mỗi mức cần biểu diễn.

Gọi $g(x_i)$ là mức của biến đang xét sau khi gom nhóm nếu cần, $c_j$ là mức ứng với cột thứ $j$. Hàm chỉ thị $\mathbf{1}$ nhận giá trị một khi điều kiện trong ngoặc đúng và bằng không khi điều kiện sai. Giá trị của cột chỉ thị là:

$$h_{ij}=\mathbf{1}\{g(x_i)=c_j\}$$

Khi một biến có nhiều mức hiếm, việc gộp chúng vào một nhóm chung giúp hạn chế số cột có rất ít quan sát. Đổi lại, mô hình không còn phân biệt được các mức trong nhóm này. Tùy quy tắc mã hóa, một mức chưa gặp trên tập train có thể được xếp vào nhóm hiếm hoặc cho giá trị không trên tất cả các cột của biến đó.

**Chuẩn hóa z-score.** Với cột số thứ $j$, gọi $x_{ij}$ là giá trị ban đầu của mẫu $i$, $\bar x_j$ và $d_j$ lần lượt là trung bình và độ lệch chuẩn trên tập train. Khi đó, giá trị chuẩn hóa $z_{ij}$ được tính theo:

$$d_j^2=\frac{1}{N}\sum_{i=1}^{N}(x_{ij}-\bar x_j)^2,\qquad z_{ij}=\frac{x_{ij}-\bar x_j}{d_j}$$

Nếu cột có giá trị không đổi trên tập train, mẫu số trong phép chuẩn hóa được thay bằng một. Khi xử lý mẫu mới, nhóm dùng lại các đại lượng đã tính trên tập train. Nhờ vậy, cùng một giá trị đầu vào luôn được biểu diễn trên cùng thang đo, bất kể các mẫu đi cùng nó.

Thang đo ảnh hưởng đến độ lớn của hệ số trong mô hình tuyến tính. Chẳng hạn, khi đổi đơn vị thời gian từ ngày sang giờ, hệ số tương ứng phải nhỏ đi để giữ nguyên mức đóng góp vào dự đoán. Vì vậy, chuẩn hóa có ý nghĩa khi hàm mục tiêu có thành phần phạt theo độ lớn hệ số. Với cây, phép chia dựa trên thứ tự các giá trị so với một ngưỡng nên không đòi hỏi bước chuẩn hóa này.

### Biểu diễn văn bản bằng TF-IDF

Một n-gram là một dãy gồm $n$ đơn vị liên tiếp trong văn bản. Khi xét theo từ, unigram biểu diễn từng từ riêng lẻ, còn bigram biểu diễn một cặp từ liền nhau. Chẳng hạn, trong cụm “not clean”, bigram giữ được quan hệ giữa từ phủ định và tính từ đứng sau. Nếu chỉ dùng unigram, mô hình biết cả hai từ có mặt nhưng không biết chúng có đứng cạnh nhau hay không.

TF-IDF kết hợp hai thông tin: một n-gram xuất hiện bao nhiêu lần trong đánh giá đang xét và có bao nhiêu đánh giá trong tập train chứa n-gram đó. Gọi $c_{it}$ là số lần n-gram $t$ xuất hiện trong đánh giá $i$. Khi $c_{it}>0$, thành phần tần suất $f_{it}$ có thể dùng số đếm trực tiếp hoặc dạng logarit:

$$f_{it}=c_{it}\qquad\text{hoặc}\qquad f_{it}=1+\ln c_{it}$$

Khi n-gram vắng mặt, cả hai cách đều cho $f_{it}=0$. Dạng logarit làm giảm ảnh hưởng của việc lặp lại nhiều lần cùng một từ. Gọi $\mathrm{df}_t$ là số văn bản trên tập train có chứa $t$. Một từ lặp lại nhiều lần trong cùng một đánh giá vẫn chỉ đóng góp một đơn vị vào $\mathrm{df}_t$. Trọng số TF-IDF trước khi chuẩn hóa là:

$$u_{it}=f_{it}\left[1+\ln\left(\frac{1+N}{1+\mathrm{df}_t}\right)\right]$$

Với cùng tần suất trong một đánh giá, n-gram xuất hiện ở ít văn bản hơn có trọng số lớn hơn. Một n-gram có mặt trong mọi văn bản vẫn có hệ số nhân bằng một. Trọng số lớn phản ánh mức độ đặc trưng của cách dùng từ, chưa cho biết từ đó gắn với lời khen hay lời chê.

Gọi $u_i$ là vectơ gồm các trọng số của đánh giá $i$ và $\|u_i\|_2$ là độ dài Euclid của vectơ. Với $u_i$ khác vectơ không, phần đặc trưng văn bản được chuẩn hóa theo từng hàng:

$$x_i=\frac{u_i}{\|u_i\|_2}$$

Nếu đánh giá không chứa n-gram nào thuộc từ vựng đã học, vectơ vẫn bằng không. Một đánh giá thường chỉ sử dụng một phần nhỏ của từ vựng nên phần lớn các phần tử trong hàng bằng không. Cách biểu diễn thưa này giữ được thông tin về từ và cụm từ ngắn, nhưng không mô tả đầy đủ trật tự từ trong cả câu.

### Hàm mục tiêu và trọng số mẫu

Khi huấn luyện mô hình tuyến tính, nhóm cần xác định mức phạt cho từng dự đoán sai và cách tổng hợp sai số trên nhiều mẫu. Gọi $\ell_i$ là mất mát của mẫu $i$ và $s_i$ là trọng số của mẫu đó. Nếu các mẫu đóng góp như nhau thì $s_i=1$. Trong phân loại, khi cần cân bằng đóng góp của các lớp, có thể dùng trọng số tỉ lệ nghịch với số mẫu của lớp:

$$s_i=\frac{N}{K N_{y_i}}$$

Ở đây, $N_{y_i}$ là số mẫu có cùng nhãn với mẫu $i$. Khi cộng trọng số trên toàn bộ tập dùng để tính chúng, mỗi lớp có tổng trọng số như nhau. Cách làm này tăng mức phạt khi dự đoán sai một mẫu thuộc lớp ít gặp. Tỉ lệ lớp sau khi tính trọng số vì thế có thể khác tỉ lệ quan sát trong dữ liệu.

Với tập chỉ số $B$, ký hiệu $S_B$ là tổng trọng số và $L_B$ là mất mát trung bình có trọng số:

$$S_B=\sum_{i\in B}s_i,\qquad L_B=\frac{1}{S_B}\sum_{i\in B}s_i\ell_i$$

Khi mọi trọng số đều bằng một, mẫu số là số mẫu thực có trong $B$. Khi sử dụng trọng số lớp, hai batch có cùng số mẫu vẫn có thể có tổng trọng số khác nhau.

Gọi $\mathbf{w}$ là vectơ hệ số của các đặc trưng và $b$ là hệ số chặn. Regularization L1/L2 bổ sung thành phần phạt vào mất mát trung bình trên tập train, ký hiệu là $L_{\mathrm{train}}$. Với mức phạt $\alpha\geq 0$ và tỉ lệ L1 là $r$ trong đoạn từ không đến một, hàm mục tiêu có dạng [5], [6], [7]:

$$J=L_{\mathrm{train}}+\alpha\left[\frac{1-r}{2}\|\mathbf{w}\|_2^2+r\|\mathbf{w}\|_1\right]$$

Thành phần L2 dùng tổng bình phương các hệ số nên phạt mạnh những hệ số có độ lớn cao. Thành phần L1 dùng tổng giá trị tuyệt đối nên có thể đưa một số hệ số về đúng không. Hệ số chặn không chịu phạt. Nếu mô hình có một bộ hệ số cho mỗi lớp, thành phần phạt được cộng trên tất cả các bộ hệ số.

### Mini-batch Gradient Descent và Momentum

Một epoch là một lượt duyệt tập train. Mini-batch Gradient Descent chia các mẫu sau khi hoán vị thành từng batch và cập nhật tham số sau mỗi batch. Trong một lượt, mỗi mẫu được lấy một lần và batch cuối có thể ngắn hơn các batch trước. Gradient tính trên một batch phụ thuộc vào thành phần của batch đó nên hướng cập nhật có thể thay đổi giữa hai bước liên tiếp.

Tại bước $t$, gọi $B_t$ là batch hiện tại, $\eta_t$ là learning rate và $\mu$ là hệ số Momentum. Gradient $g_t$ của phần khả vi được tính tại tham số của bước trước. Vectơ vận tốc $v_t$ kết hợp hướng thay đổi hiện tại với một phần vận tốc trước đó, bắt đầu từ $v_0=0$:

$$g_t=\nabla_{\mathbf{w}}L_{B_t}+\alpha(1-r)\mathbf{w}_{t-1},\qquad v_t=\mu v_{t-1}-\eta_t g_t$$

Khi các gradient liên tiếp cùng hướng, đóng góp của chúng tích lũy qua vận tốc. Khi hướng thay đổi liên tục, các đóng góp có thể bù trừ một phần. Learning rate quyết định mức tác động của gradient mới lên vận tốc.

Với L1, hàm giá trị tuyệt đối không khả vi tại không. Thay vì đưa L1 vào $g_t$, nhóm dùng Soft-thresholding sau bước Momentum. Với một giá trị $u$, ngưỡng $\tau$ không âm và hàm lấy dấu $\mathrm{sign}$, phép biến đổi $S_\tau$ và bước cập nhật là:

$$S_\tau(u)=\mathrm{sign}(u)\max(|u|-\tau,0),\qquad \mathbf{w}_t=S_{\eta_t\alpha r}(\mathbf{w}_{t-1}+v_t)$$

Phép biến đổi tác động riêng lên từng hệ số. Nếu độ lớn của hệ số tạm thời không vượt quá ngưỡng, hệ số mới bằng không. Các hệ số còn lại giữ nguyên dấu và giảm độ lớn một lượng bằng ngưỡng. Khi chỉ dùng L2, ngưỡng bằng không. Hệ số chặn cũng được cập nhật bằng Momentum nhưng chỉ dùng đạo hàm của mất mát và không qua Soft-thresholding.

**Early stopping.** Mất mát trên tập train có thể tiếp tục giảm trong khi sai số trên dữ liệu khác tăng lên. Early stopping theo dõi một chỉ số trên tập dữ liệu dành riêng và dừng khi chỉ số đó không cải thiện đủ trong một số epoch liên tiếp. Cần phân biệt tiêu chí này với việc dừng vì hàm mục tiêu trên tập train gần như không đổi. Tiêu chí thứ hai phản ánh tiến triển của quá trình tối ưu, không trực tiếp đo khả năng dự đoán trên mẫu mới.

### Hiệu chỉnh xác suất

Một mô hình có thể xếp các đơn dễ hủy lên trước nhưng vẫn ước lượng quá cao xác suất hủy. Để diễn giải xác suất, cần đối chiếu các đơn có mức dự đoán gần nhau với tỉ lệ hủy quan sát được trong nhóm đó. Sự khác biệt giữa thứ tự rủi ro và giá trị xác suất đặc biệt quan trọng khi dùng xác suất để ước lượng số đơn có thể hủy.

Sigmoid Calibration (Platt Scaling) dùng một hàm Sigmoid để biến đổi điểm dự đoán. Với đầu vào là xác suất thô $p$, nhóm tính logit trước khi hiệu chỉnh. Gọi $\varepsilon$ là một số dương nhỏ hơn một nửa. Phép $\mathrm{clip}$ giới hạn $p$ trong đoạn từ $\varepsilon$ đến $1-\varepsilon$ để logit $z$ luôn hữu hạn:

$$\tilde p=\mathrm{clip}(p,\varepsilon,1-\varepsilon),\qquad z=\ln\left(\frac{\tilde p}{1-\tilde p}\right)$$

Gọi $a$ và $b$ là hai hệ số riêng của phép hiệu chỉnh, ước lượng từ điểm dự đoán và nhãn quan sát. Với hàm Sigmoid $\sigma(u)=1/(1+e^{-u})$, xác suất sau biến đổi là:

$$q=\sigma(-(az+b))=\frac{1}{1+\exp(az+b)}$$

Trong trường hợp nhị phân, xác suất đã hiệu chỉnh của lớp dương là $p'=q$. Với nhiều lớp, mỗi lớp $k$ có một cặp hệ số riêng và cho giá trị $q_k$. Vì các phép biến đổi được thực hiện riêng rẽ, cần chuẩn hóa lại để tổng xác suất bằng một:

$$p'_k=\frac{q_k}{\sum_{j=1}^{K}q_j}$$

Thứ tự giữa các lớp có thể thay đổi sau bước này. Vì vậy, cần xác định rõ loại xác suất dùng để chọn nhãn. Với mô hình thời điểm hủy, gọi $p_{ik}$ là xác suất thô của lớp $k$ trên mẫu $i$. Nhãn dự đoán là lớp có $p_{ik}$ lớn nhất, còn phân phối sau hiệu chỉnh được dùng khi tính giá trị kỳ vọng.

### Chỉ số đánh giá

**Phân loại tại một ngưỡng.** Khi nhận diện đánh giá khẩn, có hai câu hỏi khác nhau: trong các đánh giá được báo khẩn, bao nhiêu trường hợp thật sự khẩn; và trong các đánh giá thật sự khẩn, bao nhiêu trường hợp được phát hiện? Precision và recall lần lượt trả lời hai câu hỏi này.

Gọi $TP$ là số mẫu dương được nhận diện đúng, $FP$ là số mẫu âm bị báo nhầm và $FN$ là số mẫu dương bị bỏ sót. Ký hiệu $P$ là precision và $R$ là recall. F1 là trung bình điều hòa của hai chỉ số:

$$P=\frac{TP}{TP+FP},\qquad R=\frac{TP}{TP+FN},\qquad F_1=\frac{2TP}{2TP+FP+FN}$$

Nếu mẫu số bằng không, chỉ số tương ứng được quy ước bằng không. Hạ ngưỡng cảnh báo sẽ mở rộng hoặc giữ nguyên tập mẫu được báo dương. Khi đó recall không giảm, nhưng số cảnh báo nhầm có thể tăng. F1 cho phép xem xét đồng thời cả hai mặt tại ngưỡng đã chọn.

**Phân loại nhiều lớp.** Để tính $F_{1,k}$, lần lượt coi lớp $k$ là lớp dương và gộp các lớp còn lại thành lớp âm. Macro-F1 lấy trung bình các giá trị này:

$$F_{1,\mathrm{macro}}=\frac{1}{K}\sum_{k=1}^{K}F_{1,k}$$

Mỗi lớp có cùng trọng số trong phép lấy trung bình, dù số mẫu khác nhau. Cách tính này phù hợp khi cần xem xét cả khả năng nhận diện các lớp ít gặp. Để biết hai lớp nào thường bị nhầm lẫn, cần đọc thêm ma trận nhầm lẫn.

**Xếp hạng theo điểm.** Average precision (AP) tổng hợp precision tại các mức recall khác nhau. Xét lần lượt các ngưỡng điểm phân biệt theo thứ tự giảm dần. Gọi $P_n$ và $R_n$ là precision và recall tại ngưỡng thứ $n$, với $R_0=0$. Khi đó:

$$\mathrm{AP}=\sum_n(R_n-R_{n-1})P_n$$

Mỗi lần mở rộng tập dự đoán dương, precision tại ngưỡng mới được nhân với phần recall tăng thêm. Các mẫu có cùng điểm đi vào cùng một bước. Trong báo cáo, PR-AUC được tính theo AP, không dùng phép nội suy hình thang giữa hai điểm liên tiếp. AP phản ánh khả năng xếp hạng và không cho biết xác suất đã sát với tần suất thực hay chưa.

**Dự đoán giá trị số.** Đặt $e_i=y_i-\hat y_i$ là sai số của mẫu $i$. MAE là trung bình độ lớn sai số, còn RMSE là căn bậc hai của trung bình bình phương sai số:

$$\mathrm{MAE}=\frac{1}{N}\sum_{i=1}^{N}|e_i|,\qquad \mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}e_i^2}$$

MAE và RMSE có cùng đơn vị với đại lượng cần dự báo. Trong bài toán dự báo số phòng có khách, mỗi quan sát tương ứng với một đêm tại một khách sạn. MAE cho biết trung bình mỗi dự báo lệch bao nhiêu phòng so với thực tế. Những sai số lớn ảnh hưởng đến RMSE nhiều hơn đến MAE. Cả hai chỉ số đều không phân biệt dự báo thừa với dự báo thiếu.

Khi nhãn không phải là hằng số, R² so sánh tổng bình phương sai số của mô hình với trường hợp luôn dự đoán bằng trung bình $\bar y$ của nhãn trên tập đang đánh giá:

$$R^2=1-\frac{\sum_{i=1}^{N}e_i^2}{\sum_{i=1}^{N}(y_i-\bar y)^2}$$

R² bằng không khi hai tổng bình phương sai số bằng nhau và có thể âm nếu mô hình có sai số lớn hơn cách dự đoán bằng trung bình. Khác với MAE, R² không thể diễn giải trực tiếp thành số phòng hay số sao.

## Các mô hình/phương pháp liên quan

### Họ mô hình tuyến tính

**Cơ sở chung: Linear Regression.** Mỗi đặc trưng đóng góp vào dự đoán thông qua một hệ số. Tích vô hướng $\mathbf{w}^{\top}x_i$ cộng các đóng góp này. Với phương pháp bình phương nhỏ nhất thông thường (OLS), mô hình chọn hệ số và hệ số chặn để cực tiểu hóa hàm mục tiêu $J_{\mathrm{OLS}}$ [7]:

$$\hat y_i=\mathbf{w}^{\top}x_i+b,\qquad J_{\mathrm{OLS}}=\frac{1}{2N}\sum_{i=1}^{N}(\hat y_i-y_i)^2$$

Hệ số một nửa giúp rút gọn đạo hàm và không làm thay đổi nghiệm cực tiểu. OLS là trường hợp không phạt dùng để giải thích Ridge và Lasso. Nhóm không huấn luyện thêm một mô hình Linear Regression riêng.

Trong @hinh-ho-tuyen-tinh, Ridge và Lasso dùng trực tiếp điểm tuyến tính để dự đoán một giá trị số. Hai thuật toán khác nhau ở thành phần phạt. Logistic và Softmax biến đổi điểm thành xác suất rồi dùng Cross-entropy để đo mức phù hợp với nhãn. Số điểm cần tính cho mỗi mẫu phụ thuộc vào cách biểu diễn các lớp.

![Điểm tuyến tính, hàm đầu ra, mất mát và Regularization của bốn thuật toán](hinh/ho_tuyen_tinh.png){#hinh-ho-tuyen-tinh rong=16}

#### Ridge Regression

**Nguyên lý hoạt động.** Ridge Regression bổ sung Regularization L2 vào mục tiêu OLS [5]. Mức phạt phụ thuộc vào tổng bình phương các hệ số:

$$J_{\mathrm{Ridge}}=J_{\mathrm{OLS}}+\frac{\alpha}{2}\|\mathbf{w}\|_2^2$$

**Kiến trúc tổng quát.** Kiến trúc vẫn gồm một bộ hệ số và một hệ số chặn cho một đầu ra. Mô hình nhân từng đặc trưng với hệ số tương ứng rồi cộng các tích với hệ số chặn.

**Ưu điểm và hạn chế.** Khi nhiều cột mang thông tin gần nhau, những bộ hệ số rất khác nhau có thể cho dự đoán gần giống nhau. L2 ưu tiên bộ hệ số có tổng bình phương nhỏ hơn nếu sai số như nhau. Nhờ đó, Ridge có thể hạn chế biến động của hệ số khi các đặc trưng tương quan mạnh. Tuy nhiên, mức phạt quá lớn có thể làm mô hình phản ứng quá ít trước thay đổi của đầu vào.

**Khả năng áp dụng vào bài toán.** Trong dự báo số phòng có khách, số đơn đặt phòng ở nhiều mốc cùng mô tả một đêm lưu trú. Ridge cho phép kết hợp các thông tin này với đặc trưng lịch. Nhóm còn đưa số đơn dự kiến hủy vào mô hình. Mỗi mốc dự báo có một bộ hệ số riêng. Với dạng cộng tuyến tính, ảnh hưởng của một đặc trưng không tự thay đổi theo mùa nếu đầu vào không biểu diễn tương tác đó.

#### Lasso Regression

**Nguyên lý hoạt động.** Lasso Regression dùng cùng kiến trúc một đầu ra như Ridge, nhưng thay tổng bình phương bằng tổng giá trị tuyệt đối của các hệ số [6]:

$$J_{\mathrm{Lasso}}=J_{\mathrm{OLS}}+\alpha\|\mathbf{w}\|_1$$

**Kiến trúc tổng quát.** Một bộ hệ số và một hệ số chặn biến vectơ đặc trưng thành một giá trị số. Khi huấn luyện, nhóm áp dụng Soft-thresholding cho từng hệ số đặc trưng sau bước Momentum.

**Ưu điểm và hạn chế.** Ưu điểm của L1 là khả năng đưa hệ số về đúng không. Khi đó, các đặc trưng tương ứng không còn đóng góp trực tiếp vào dự đoán. Tính chất này hữu ích với văn bản có nhiều từ và cụm từ. Tuy nhiên, L1 không bảo đảm nghiệm thu được sẽ thưa. Khi các cụm từ thường đi cùng nhau, việc xác định riêng đóng góp của từng cụm cũng có thể thiếu ổn định.

**Khả năng áp dụng vào bài toán.** Với bài toán dự đoán số sao, Lasso kết hợp các trọng số TF-IDF với đặc trưng về lời khen và lời chê để cho một giá trị số. Mất mát bình phương phân biệt sai lệch nhỏ với sai lệch lớn trên thang sao. Do đầu ra tuyến tính không bị chặn, dự đoán có thể nằm ngoài miền hợp lệ của thang điểm.

#### Logistic Regression

**Nguyên lý hoạt động.** Hàm Sigmoid biến điểm tuyến tính thành xác suất $p_i$ của lớp dương. Với nhãn $y_i$ bằng không hoặc một, mất mát Cross-entropy của mẫu là [7]:

$$p_i=\sigma(\mathbf{w}^{\top}x_i+b),\qquad \ell_i=-y_i\ln p_i-(1-y_i)\ln(1-p_i)$$

Nếu mẫu thuộc lớp dương, mất mát chỉ còn số đối của logarit xác suất lớp dương. Nếu mẫu thuộc lớp âm, đại lượng tương ứng là xác suất lớp âm. Mô hình chịu phạt lớn khi gán xác suất rất thấp cho lớp đúng.

**Kiến trúc tổng quát.** Logistic Regression dùng một bộ hệ số chung cho hai lớp. Mô hình so sánh xác suất lớp dương với ngưỡng để đưa ra nhãn nhị phân.

**Ưu điểm và hạn chế.** Một ưu điểm của Logistic là có thể điều chỉnh ngưỡng báo khẩn mà không cần thay đổi bộ hệ số. Dấu của hệ số cho biết chiều tác động lên logit khi giữ các đặc trưng khác cố định. Tuy vậy, ranh giới phân lớp tại một ngưỡng cố định là tuyến tính trong không gian đặc trưng.

**Khả năng áp dụng vào bài toán.** Nhóm dùng điểm Logistic từ các đặc trưng TF-IDF để xếp hạng đánh giá và đặt ngưỡng báo khẩn. Với đánh giá của khách, những cách diễn đạt có nghĩa phụ thuộc vào ngữ cảnh dài có thể khó nhận diện chỉ từ các từ và cặp từ.

#### Softmax Regression

**Nguyên lý hoạt động.** Softmax Regression biến các điểm tuyến tính thành một phân phối xác suất trên các lớp và dùng Cross-entropy để đo mất mát [7].

**Kiến trúc tổng quát.** Softmax Regression dành cho mỗi lớp $k$ một vectơ hệ số $\mathbf{w}_k$ và một hệ số chặn $b_k$ [7]. Gọi $z_{ik}$ là điểm của lớp đó và $m_i$ là điểm lớn nhất trên cùng một mẫu:

$$z_{ik}=\mathbf{w}_k^{\top}x_i+b_k,\qquad m_i=\max_k z_{ik}$$

Trừ cùng một giá trị $m_i$ khỏi mọi điểm giúp tránh lấy hàm mũ của số dương quá lớn mà vẫn giữ nguyên tỉ lệ giữa các lớp. Xác suất và mất mát Cross-entropy được tính như sau:

$$p_{ik}=\frac{e^{z_{ik}-m_i}}{\sum_{j=1}^{K}e^{z_{ij}-m_i}},\qquad \ell_i=-\sum_{k=1}^{K}\mathbf{1}\{y_i=k\}\ln p_{ik}$$

**Ưu điểm và hạn chế.** Các lớp dùng chung mẫu số nên tổng xác suất bằng một. Đây là ưu điểm khi mỗi đánh giá chỉ nhận một nhãn cảm xúc: tích cực, trung lập hoặc tiêu cực. Cùng một cụm từ có thể có hệ số khác nhau ở từng lớp. Tuy nhiên, mô hình không tự biểu diễn thứ tự giữa các mức cảm xúc. Nếu xác suất gán cho lớp đúng không đổi, mất mát cũng không đổi dù phần xác suất còn lại được phân bổ khác nhau giữa các lớp sai.

**Khả năng áp dụng vào bài toán.** Nhóm chọn lớp có xác suất Softmax lớn nhất làm nhãn cảm xúc cho từng đánh giá.

### Họ mô hình cây

#### Decision Tree

**Nguyên lý hoạt động.** Decision Tree phân chia tập mẫu theo một chuỗi điều kiện [8]. Ở mỗi bước, cây tìm phép chia hợp lệ làm giảm nhiều nhất mức độ pha trộn giữa các lớp.

**Kiến trúc tổng quát.** Nút gốc nhận toàn bộ mẫu. Mỗi nút trong so sánh một đặc trưng với một ngưỡng để chuyển mẫu sang một trong hai nút con. Khi đến lá, mô hình dùng phân bố lớp tại lá để dự đoán.

Trong @hinh-cay-tong-quat, điều kiện đầu tiên xét khoảng thời gian từ lúc đặt phòng đến ngày đến. Một đơn chỉ đi theo một nhánh sau phép so sánh này. Điều kiện ở nút kế tiếp vì thế chỉ áp dụng cho các đơn đã thỏa mãn điều kiện trên nhánh dẫn đến nút đó. Khi đọc một phần của cây, cần phân biệt nút còn chia tiếp với lá kết thúc một luật.

![Nút gốc và các nhánh đầu của cây luật rủi ro hủy](hinh/cay_tong_quat.png){#hinh-cay-tong-quat rong=16}

Tại nút $t$, gọi $W_t$ là tổng trọng số của các mẫu đến nút, $W_{tk}$ là phần trọng số thuộc lớp $k$ và $p_{tk}=W_{tk}/W_t$ là tỉ lệ có trọng số của lớp đó. Hai cách đo mức độ pha trộn giữa các lớp là Gini $G_t$ và Entropy $H_t$:

$$G_t=1-\sum_{k=1}^{K}p_{tk}^2,\qquad H_t=-\sum_{k:p_{tk}>0}p_{tk}\log_2 p_{tk}$$

Cả hai đều bằng không khi mọi mẫu trong nút thuộc cùng một lớp. Gọi $I_t$ là giá trị của tiêu chí đang dùng. Với hai nút con trái và phải ký hiệu lần lượt là $L$ và $R$, mức giảm sau phép chia là:

$$\Delta_t=I_t-\frac{W_L I_L+W_R I_R}{W_t}$$

Trong các phép chia hợp lệ, cây ưu tiên phép chia có mức giảm lớn nhất. Việc lấy trung bình theo trọng số giúp phản ánh cả quy mô lẫn mức độ pha trộn của từng nút con. Tại lá, lớp có tổng trọng số lớn nhất là nhãn dự đoán.

**Ưu điểm và hạn chế.** Ưu điểm của một cây có độ sâu giới hạn là có thể đọc đường đi từ gốc đến lá thành luật và kiểm tra từng điều kiện trên đơn cụ thể. Đặc điểm này phù hợp với yêu cầu giải thích mức rủi ro hủy. Tuy nhiên, một thay đổi ở phép chia gần gốc có thể làm thay đổi nhiều luật phía dưới. Nếu tiếp tục chia đến khi mỗi lá chỉ còn rất ít mẫu, tỉ lệ hủy tại lá cũng dễ biến động.

**Khả năng áp dụng vào bài toán.** Để giải thích mức rủi ro hủy của một đơn, nhóm kiểm tra từng điều kiện trên đường đi của đơn và đối chiếu với tỉ lệ hủy tại lá tương ứng.

#### Random Forest

**Nguyên lý hoạt động.** Random Forest kết hợp nhiều cây bằng Bagging và chọn ngẫu nhiên đặc trưng tại từng nút [9]. Với Bootstrap, mỗi cây nhận một tập gồm $N$ lượt rút đều, độc lập và có hoàn lại từ $N$ mẫu train. Một mẫu có thể xuất hiện nhiều lần trong tập của một cây nhưng vắng mặt ở cây khác. Khi cân bằng trọng số lớp, số mẫu của từng lớp được tính trên mẫu Bootstrap của cây, không tính lại ở mỗi nút.

**Kiến trúc tổng quát.** @hinh-bagging phân biệt hai lần chọn ngẫu nhiên. Bootstrap chọn các hàng dữ liệu để dựng từng cây. Tại mỗi nút, cây chọn một tập con các cột không hoàn lại rồi tìm phép chia trên những cột đó. Khi dự đoán, cùng một mẫu đi qua tất cả các cây trước khi các đầu ra được gộp lại.

![Bootstrap, chọn đặc trưng tại từng nút và gộp dự đoán trong Random Forest](hinh/bagging.png){#hinh-bagging rong=16}

Gọi $T$ là số cây, $\hat y_{it}$ là nhãn và $p_{itk}$ là xác suất lớp $k$ mà cây thứ $t$ đưa ra cho mẫu $i$. Hard Voting lấy tỉ lệ cây chọn lớp $k$, còn Soft Voting lấy trung bình xác suất của lớp đó:

$$p_{ik}^{H}=\frac{1}{T}\sum_{t=1}^{T}\mathbf{1}\{\hat y_{it}=k\},\qquad p_{ik}^{S}=\frac{1}{T}\sum_{t=1}^{T}p_{itk}$$

Hai cây chọn cùng nhãn đóng góp như nhau trong Hard Voting, dù phân bố lớp ở hai lá khác nhau. Soft Voting giữ lại sự khác biệt này.

**Ưu điểm và hạn chế.** Khi các cây không mắc cùng một sai số, lấy trung bình có thể giảm biến động của dự đoán so với dùng một cây. Lợi ích này bị hạn chế nếu đầu ra của các cây tương quan mạnh. Random Forest có thể biểu diễn nhiều tổ hợp điều kiện trên dữ liệu đặt phòng, nhưng khó giải thích toàn bộ kết quả bằng một đường đi duy nhất như với Decision Tree.

**Khả năng áp dụng vào bài toán.** Với bài toán xác suất hủy, tỉ lệ cây chọn hủy là điểm thô để hiệu chỉnh. Với bài toán thời điểm hủy, mô hình lấy trung bình xác suất từng lớp rồi chọn lớp có xác suất thô lớn nhất.

## Lựa chọn mô hình/phương pháp

### Mô hình liên quan đến đề tài như thế nào

Từ dữ liệu đặt phòng, nhóm dự đoán xác suất hủy từng đơn, phân loại thời điểm hủy nếu đơn bị hủy, xây dựng luật rủi ro và dự báo số phòng có khách theo đêm. Từ văn bản đánh giá, nhóm nhận diện đánh giá khẩn, phân loại cảm xúc và dự đoán số sao.

Riêng với bài toán dự báo số phòng có khách, nhóm sử dụng ba mô hình Ridge Regression, mỗi mô hình ứng với một mốc dự báo trước 7, 14 hoặc 30 ngày. Như vậy, nhóm triển khai tổng cộng chín mô hình từ sáu thuật toán để giải quyết bảy bài toán.

### Vì sao lựa chọn mô hình

@bang-lua-chon-mo-hinh đối chiếu yêu cầu của từng bài toán với đặc điểm của thuật toán. Cùng dùng dữ liệu đặt phòng, mô hình xác suất hủy cần cho điểm từng đơn, còn cây luật cần đưa ra các điều kiện có thể kiểm tra trực tiếp.

Bảng: Lựa chọn thuật toán theo yêu cầu của từng bài toán {#bang-lua-chon-mo-hinh cot=5,4,8}
| Bài toán | Thuật toán | Căn cứ lựa chọn |
|---|---|---|
| Dự đoán xác suất hủy đơn | Random Forest | Kết hợp các điều kiện trên đơn đặt phòng và dùng tỉ lệ cây chọn hủy làm đầu vào cho bước hiệu chỉnh. |
| Phân loại thời điểm hủy | Random Forest | Cần phân bố xác suất trên các khoảng thời gian hủy đối với những đơn bị hủy. |
| Xây dựng luật rủi ro hủy | Decision Tree | Mỗi đường từ gốc đến lá cho một tập điều kiện để giải thích mức rủi ro. |
| Dự báo số phòng có khách | Ridge Regression | Đầu ra là số phòng theo đêm. L2 cho phép giữ đồng thời các đặc trưng về lượng đặt phòng ở nhiều mốc. |
| Nhận diện đánh giá khẩn | Logistic Regression | Nhãn nhị phân cho phép dùng một xác suất và một ngưỡng cảnh báo trên dữ liệu văn bản. |
| Phân loại cảm xúc | Softmax Regression | Mỗi đánh giá nhận một trong ba nhãn, với xác suất các lớp được chuẩn hóa chung. |
| Dự đoán số sao | Lasso Regression | Cần dự đoán trên thang số từ nhiều đặc trưng văn bản. L1 có thể đưa hệ số của một số đặc trưng về không. |

Nhóm đối chiếu đầu ra cần có với kết quả trên tập validation. Trong @bang-validation-lua-chon, tám mô hình có mốc so sánh là mô hình dummy. Riêng cây luật, nhóm so sánh hai cấu hình có độ sâu tối đa là 4 và 3. F1, macro-F1 và PR-AUC càng cao càng tốt; MAE càng thấp càng tốt.

Bảng: Kết quả validation của mô hình được chọn và mốc so sánh {#bang-validation-lua-chon cot=6,4,3,3,3}
| Bài toán | Thuật toán | Chỉ số | Mô hình | Mốc so sánh |
|---|---|---|---|---|
| Dự đoán xác suất hủy đơn | Random Forest | F1 | 0,7029 | 0,0000 |
| Phân loại thời điểm hủy | Random Forest | macro-F1 | 0,6985 | 0,2321 |
| Xây dựng luật rủi ro hủy | Decision Tree | F1 | 0,5585 | 0,4681 |
| Dự báo số phòng có khách trước 7 ngày | Ridge Regression | MAE (phòng) | 7,5915 | 40,4178 |
| Dự báo số phòng có khách trước 14 ngày | Ridge Regression | MAE (phòng) | 9,9171 | 40,4178 |
| Dự báo số phòng có khách trước 30 ngày | Ridge Regression | MAE (phòng) | 14,3926 | 40,4178 |
| Nhận diện đánh giá khẩn | Logistic Regression | PR-AUC | 0,8698 | 0,1340 |
| Phân loại cảm xúc | Softmax Regression | macro-F1 | 0,7325 | 0,2816 |
| Dự đoán số sao | Lasso Regression | MAE (sao) | 0,4805 | 0,9043 |

Nhóm tính F1 của lớp hủy ở ngưỡng 0,5. Với điểm thô trước hiệu chỉnh, Random Forest nhận diện được 76,50% số đơn hủy, trong khi mô hình dummy không phát hiện đơn hủy nào. Với cây luật, nhóm chọn độ sâu tối đa 4 vì F1 cao hơn so với cây có độ sâu tối đa 3 mà mỗi luật vẫn có nhiều nhất bốn điều kiện.

Với thời điểm hủy và cảm xúc, nhóm dùng macro-F1 để mỗi lớp có vai trò ngang nhau khi so sánh. Với đánh giá khẩn, PR-AUC đo khả năng đưa các trường hợp khẩn lên đầu danh sách trước khi chọn ngưỡng. Cả ba mô hình đều vượt mốc dummy theo chỉ số tương ứng. Ridge và Lasso có MAE thấp hơn mốc dummy ở cả ba mốc dự báo phòng và trên thang sao.

### Mô hình đáp ứng yêu cầu bài toán như thế nào

**Đơn đặt phòng.** Random Forest cho điểm từng đơn để hiệu chỉnh thành xác suất hủy. Nếu đơn bị hủy, mô hình thời điểm hủy cho biết khoảng thời gian có xác suất thô cao nhất. Decision Tree bổ sung các điều kiện có thể kiểm tra trực tiếp để giải thích rủi ro. Ba mô hình Ridge dùng lượng đặt phòng đã biết ở từng mốc để dự báo số phòng có khách trong cùng một đêm.

**Đánh giá của khách.** Logistic cho phép đặt ngưỡng báo khẩn theo mức ưu tiên phản hồi. Softmax gán một nhãn cảm xúc cho mỗi đánh giá. Lasso cho điểm số liên tục nên có thể đo mức chênh lệch với số sao khách đã cho.

### Hạn chế cần cải thiện

Trên tập validation, MAE của Ridge tăng khi dự báo xa hơn. Nhóm cần xem xét riêng các đêm có sai số lớn ở mốc 30 ngày. Với Softmax, F1 của lớp trung lập chỉ đạt 0,5167, thấp hơn lớp tiêu cực (0,7699) và tích cực (0,9109). Cần kiểm tra các đánh giá trung lập bị nhầm sang hai lớp còn lại trước khi điều chỉnh đặc trưng văn bản.
