## Thuật toán (Algorithm)

Mục này trình bày các thuật toán theo hai giai đoạn: huấn luyện mô hình từ dữ liệu đã có nhãn và dự đoán kết quả cho dữ liệu mới. Hệ thống có bốn mô hình: Random Forest, Lasso Regression, Softmax Regression và Logistic Regression. Random Forest được huấn luyện riêng cho Task 1 (Có hủy không) và Task 2 (Thời điểm hủy). Lasso Regression dùng cho Task 3 (Số sao), Softmax Regression dùng cho Task 4 (Cảm xúc), Logistic Regression dùng cho Task 5 (Cần phản hồi gấp). Random Forest học bằng cách dựng nhiều cây thành phần; ba mô hình Lasso, Softmax và Logistic học bằng Mini-batch Gradient Descent với Momentum. Mỗi thuật toán được viết dưới dạng giả mã, trong đó dấu ← là phép gán.

### Thuật toán huấn luyện

Đầu vào của giai đoạn này là ma trận đặc trưng $X$ và nhãn $y$ của tập train, sau các bước tiền xử lý ở mục 3.2. @hinh-luu-do tóm tắt hai cách học. Ở lưu đồ (a), một cây trong Random Forest được dựng bằng cách chia nút cho đến khi không còn nút nào cần xét. Ở lưu đồ (b), các hệ số được cập nhật qua nhiều epoch cho đến khi hàm mục tiêu ngừng giảm hoặc đạt số epoch tối đa.

![Lưu đồ huấn luyện: (a) dựng một cây trong Random Forest; (b) Mini-batch Gradient Descent](hinh/luu_do_huan_luyen.png){#hinh-luu-do rong=14.5}

**Dựng một cây trong Random Forest.** Thuật toán này là thuật toán con của Random Forest, dựng một cây thành phần. Tại mỗi nút, thuật toán tìm đặc trưng $j$ và ngưỡng $t$ để chia các mẫu thành hai nhánh đồng nhất hơn về nhãn. Chất lượng của một cách chia được đo bằng mức giảm độ hỗn loạn:

$$G = I(S) - \frac{w_L I(S_L) + w_R I(S_R)}{w_S}$$

Trong đó, $S$ là tập mẫu tại nút, $S_L$ và $S_R$ là hai tập con sau khi chia, $w$ là tổng trọng số mẫu của từng tập. Độ hỗn loạn $I$ là Gini hoặc Entropy, tính từ tỷ lệ trọng số $p_c$ của từng lớp $c$:

$$I_{\text{Gini}}(S) = 1 - \sum_c p_c^2, \qquad I_{\text{Entropy}}(S) = -\sum_c p_c \log_2 p_c$$

$G$ càng lớn thì cách chia càng tốt.

```
Thuật toán 1. Dựng một cây trong Random Forest
Đầu vào: Ma trận đặc trưng X, nhãn y, độ đo I, độ sâu tối đa,
         min_samples_split, min_samples_leaf, max_features,
         min_impurity_decrease, class_weight, hạt giống.
Đầu ra:  Cây đã huấn luyện.
01  Mã hóa nhãn thành chỉ số lớp 0, 1, ..., K - 1.
02  Nếu class_weight = "balanced": mẫu thuộc lớp c có trọng số m/(K·m_c);
    ngược lại mọi mẫu có trọng số 1.
03  Dựng ma trận Y_w: mỗi dòng là One-hot của mẫu nhân trọng số mẫu.
04  Tính số đặc trưng xét mỗi nút k theo max_features: tất cả d nếu không giới hạn;
    max(1, ⌊tỉ lệ·d⌋) nếu max_features là tỉ lệ; max(1, ⌊√d⌋) nếu là sqrt;
    max(1, ⌊log₂ d⌋) nếu là log2; max(1, min(d, max_features)) nếu là số nguyên.
05  Tạo nút gốc chứa toàn bộ mẫu, độ sâu 0; đưa (nút gốc, chỉ số mẫu) vào ngăn xếp.
06  Trong khi ngăn xếp chưa rỗng:
07      Lấy (nút S, tập chỉ số I) ở đỉnh ngăn xếp.
08      Nếu độ hỗn loạn của S ≤ 10⁻¹², độ sâu S ≥ độ sâu tối đa, |I| < min_samples_split
        hoặc |I| < 2·min_samples_leaf:
09          Giữ S làm lá và quay lại dòng 06.
10      Chọn k đặc trưng: toàn bộ d đặc trưng nếu k = d, ngược lại k đặc trưng
        ngẫu nhiên lấy không lặp.
11      Với mỗi đặc trưng j trong tập đã chọn:
12          Sắp xếp các mẫu của S theo giá trị x_j tăng dần.
13          Với mỗi vị trí cắt i sao cho hai nhánh mỗi bên có ít nhất
            min_samples_leaf mẫu và x_j[i] < x_j[i + 1]:
14              S_L, S_R ← tổng trọng số theo lớp của hai nhánh;
                w_L, w_R ← tổng trọng số của từng nhánh.
15              G ← I(S) − (w_L·I(S_L) + w_R·I(S_R)) / w_S.
16              t ← (x_j[i] + x_j[i + 1]) / 2; nếu không có x_j[i] ≤ t < x_j[i + 1]
                thì t ← x_j[i].
17              Nếu G > gain tốt nhất + 10⁻¹²: cập nhật (j, t, G) tốt nhất.
18      Nhân gain tốt nhất với tỉ lệ tổng trọng số của nút trên tổng trọng số toàn cây.
19      Nếu không có cách chia hoặc gain sau nhân < min_impurity_decrease:
20          Giữ S làm lá và quay lại dòng 06.
21      Đưa mẫu có x_j ≤ t sang nút trái, còn lại sang nút phải; tạo hai nút con.
22      Đưa nút phải vào ngăn xếp, sau đó đưa nút trái vào ngăn xếp.
23  Tại mỗi lá, tính xác suất từng lớp bằng tổng trọng số của lớp chia tổng trọng số của lá.
24  Trả về cây.
```

Trong Random Forest, Thuật toán 1 nhận mẫu Bootstrap của từng cây. Khi `class_weight = balanced`, trọng số mẫu được tính lại trên chính mẫu Bootstrap đó. Độ hỗn loạn và xác suất tại lá đều dùng tổng trọng số của từng lớp thay vì số mẫu.

**Huấn luyện Random Forest.** Thuật toán này được dùng cho Random Forest của Task 1 và Task 2. Random Forest gồm nhiều cây thành phần được huấn luyện độc lập. Các cây khác nhau nhờ hai yếu tố ngẫu nhiên: mỗi cây học trên một mẫu Bootstrap riêng và mỗi nút chỉ xét một phần đặc trưng. Mỗi cây có hạt giống riêng nên kết quả không phụ thuộc số nhân CPU dù các cây được dựng song song.

```
Thuật toán 2. Huấn luyện Random Forest
Đầu vào: Ma trận X có n mẫu và d đặc trưng, nhãn y, số cây B,
         cấu hình của từng cây.
Đầu ra:  Rừng gồm B cây.
01  Mã hóa nhãn thành chỉ số lớp 0, 1, ..., K - 1.
02  Tạo B hạt giống con từ hạt giống của rừng, mỗi cây dùng một hạt giống.
03  Với mỗi cây b = 1, 2, ..., B (dựng song song):
04      Lấy ngẫu nhiên có hoàn lại n chỉ số mẫu từ 1 đến n làm mẫu Bootstrap
        bằng bộ sinh ngẫu nhiên của cây b.
05      Tạo cây b với cấu hình chung và hạt giống riêng lấy từ bộ sinh ngẫu nhiên của cây b.
06      Huấn luyện cây b theo Thuật toán 1 trên mẫu Bootstrap; trọng số lớp
        cân bằng được tính trên chính mẫu Bootstrap của cây b.
07  Trả về rừng gồm B cây.
```

Hai Random Forest đều có 100 cây, `class_weight = balanced` và gộp kết quả bằng Soft Voting. Random Forest của Task 1 dùng Entropy, không giới hạn độ sâu, mẫu tối thiểu mỗi lá là 7; Random Forest của Task 2 dùng Gini, độ sâu tối đa 12, mẫu tối thiểu mỗi lá là 2. Mỗi nút xét 33% số đặc trưng, tức phần nguyên của 0,33·d và ít nhất 1: 47 với 144 đặc trưng của Task 1, 22 với 69 đặc trưng của Task 2. Trọng số lớp tính theo từng mẫu Bootstrap giúp lớp ít mẫu có ảnh hưởng ngang với lớp nhiều mẫu khi chọn cách chia.

**Huấn luyện các mô hình tuyến tính.** Ba thuật toán Lasso, Softmax và Logistic dùng chung một quy trình. Với mỗi mẫu, mô hình tính tổng có trọng số $z = xW + b$, trong đó $W$ là hệ số và $b$ là hệ số tự do. Mục tiêu là tìm $W$ và $b$ làm nhỏ nhất hàm:

$$J(W, b) = \frac{\sum_i s_i\, \ell(y_i, z_i)}{\sum_i s_i} + R(W)$$

Trong đó, $\ell$ là hàm mất mát, $s_i$ là trọng số của mẫu $i$ và $R$ là phần phạt với hệ số $\alpha$. Trọng số $s_i$ chỉ khác 1 ở Softmax vì Softmax có `class_weight = balanced`: mẫu thuộc lớp $c$ có trọng số $n/(K n_c)$, với $n$ là số mẫu train, $K$ là số lớp và $n_c$ là số mẫu của lớp $c$. Lasso và Logistic dùng trọng số đều bằng 1. Ba thuật toán khác nhau ở đầu ra, hàm mất mát và phần phạt, như trong @bang-tuyen-tinh. Ký hiệu $\hat{y}$ là đầu ra của mô hình. Với Softmax, $y$ là nhãn dạng One-hot Encoding. Chỉ Lasso chuẩn hóa nhãn $y$ trước khi huấn luyện bằng cách trừ trung bình và chia độ lệch chuẩn; hệ số được đổi về đơn vị gốc của số sao sau khi huấn luyện.

Bảng: Thành phần của hàm mục tiêu ở ba mô hình tuyến tính {#bang-tuyen-tinh cot=2.4,3,4.4,2.6,3.6}
| Mô hình | Đầu ra $\hat{y}$ | Hàm mất mát $\ell$ | Đạo hàm theo $z$ | Phần phạt $R(W)$ |
|---|---|---|---|---|
| Lasso | $z$ | $\frac{1}{2}(\hat{y}-y)^2$ | $\hat{y}-y$ | L1: $\alpha\sum_j \lvert w_j\rvert$ |
| Softmax | Softmax của $z$ | Cross-entropy nhiều lớp | $\hat{y}-y$ | L2: $\frac{\alpha}{2}\sum_{j,c} W_{jc}^2$ |
| Logistic | Sigmoid của $z$ | Cross-entropy hai lớp | $\hat{y}-y$ | L2: $\frac{\alpha}{2}\sum_j w_j^2$ |

Đạo hàm theo $z$ của cả ba mô hình có cùng dạng $\hat{y}-y$, nhân thêm trọng số mẫu $s_i$ khi có, nên có thể viết chung một thuật toán. Lasso dùng phạt L1; Softmax và Logistic dùng phạt L2 với `l1_ratio = 0`.

```
Thuật toán 3. Huấn luyện bằng Mini-batch Gradient Descent với Momentum
Đầu vào: Ma trận X, nhãn y, learning rate η, hệ số Momentum μ,
         hệ số phạt α, cỡ batch, số epoch tối đa, mức giảm tối thiểu ε,
         số epoch chờ r, cách điều chỉnh learning rate, trọng số lớp.
Đầu ra:  Hệ số W và hệ số tự do b.
01  Chuẩn bị nhãn: Lasso chuẩn hóa y bằng (y − trung bình)/độ lệch chuẩn;
    Logistic mã hóa y thành 0 và 1; Softmax mã hóa y thành One-hot.
02  Gán trọng số s_i cho từng mẫu: bằng 1, riêng Softmax cân bằng lớp
    dùng s_i = m/(K·n_c) với mẫu thuộc lớp c.
03  W ← 0; b ← 0; vận tốc V_W ← 0; V_b ← 0; η ← learning_rate.
04  J_tốt ← ∞; bộ đếm a ← 0; phân kỳ ← sai.
05  Với mỗi epoch, cho đến số epoch tối đa:
06      Nếu learning rate giảm theo epoch: η ← η_0/(epoch + 1)^power_t.
07      Xáo trộn thứ tự tập train.
08      Với mỗi batch (X_B, y_B) có trọng số s_B:
09          Tính Z = X_B·W + b và đầu ra Ŷ: z với Lasso, sigmoid với Logistic,
            softmax với Softmax.
10          E ← (Ŷ − y_B) nhân trọng số s_B của từng mẫu.
11          g_W ← X_Bᵀ·E / tổng(s_B); g_b ← tổng các dòng của E / tổng(s_B).
12          Nếu phần phạt là L2: g_W ← g_W + α·W.
13          V_W ← μ·V_W − η·g_W; V_b ← μ·V_b − η·g_b.
14          W ← W + V_W; b ← b + V_b.
15          Nếu phần phạt là L1: mỗi w ← dấu(w)·max(0, |w| − η·α).
16      Tính loss trên toàn bộ tập train (MSE với Lasso, cross-entropy với
        Softmax và Logistic) và J = loss + R(W); riêng Lasso J = ½·loss + α·∑_j |w_j|.
17      Nếu J không hữu hạn hoặc J > 10¹²:
18          phân kỳ ← đúng; dừng huấn luyện.
19      Nếu J < J_tốt − ε: J_tốt ← J; lưu W, b tốt nhất; a ← 0.
20      Ngược lại: a ← a + 1.
21      Nếu a = r:
22          Nếu learning rate thích ứng và η/5 > 10⁻⁶:
23              η ← η/5; a ← 0.
24          Ngược lại: dừng huấn luyện.
25  Nếu phân kỳ: W, b ← W, b tốt nhất.
26  Với Lasso, đổi W và b về đơn vị gốc của nhãn: y = y_scale·(X·w + b) + y_mean.
27  Trả về W và b.
```

Momentum ở dòng 13 cộng một phần của bước cập nhật trước vào bước hiện tại, giúp giảm dao động giữa các batch. Dòng 15 là Soft-thresholding của Lasso: hệ số có trị tuyệt đối không vượt quá $\eta\alpha$ được đưa về đúng 0, nên mô hình có thể loại bớt đặc trưng. Hệ số tự do $b$ không bị phạt ở cả ba mô hình. Dòng 12 chỉ thực hiện với Softmax và Logistic; Lasso không có thành phần L2. Dòng 15 chỉ thực hiện với Lasso; Softmax và Logistic có `l1_ratio = 0` nên không có thành phần L1. Ba mô hình dùng batch 256, Momentum 0,9, tối đa 200 epoch và số epoch chờ 5; `tol` bằng 0,001 với Lasso, bằng 0,0001 với Softmax và Logistic. Lasso giữ learning rate cố định; Softmax và Logistic dùng learning rate thích ứng, chia η cho 5 khi η/5 > 10⁻⁶. Ba mô hình đều huấn luyện với `early_stopping = False`: khi dừng bình thường do hội tụ hoặc hết số epoch, mô hình giữ trọng số của epoch cuối cùng; chỉ khi hàm mục tiêu phân kỳ mới khôi phục bộ trọng số tốt nhất.

**Tính các thông số sau huấn luyện.** Đầu ra của mô hình chưa đủ để ra quyết định. Hệ thống cần thêm xác suất đã hiệu chỉnh cho hai Random Forest, hai ngưỡng rủi ro cho Task 1 và ngưỡng khẩn cho Task 5. Hai Random Forest đều dùng `class_weight = balanced` nên xác suất thô $p_0$ lệch khỏi tỷ lệ thật. Sigmoid Calibration sửa độ lệch này bằng hàm:

$$p = \frac{1}{1 + e^{A u + B}}, \qquad u = \ln\frac{p_0}{1 - p_0}$$

Hai số $A$ và $B$ được học trên tập validation. Với Task 2, mỗi lớp có một cặp $A$, $B$ riêng, sau đó ba xác suất được chia cho tổng của chúng để có tổng bằng 1. Các mô hình đã huấn luyện được giữ nguyên trong bước này; chỉ bộ hiệu chỉnh và các ngưỡng được tính trên tập validation.

```
Thuật toán 4. Tính các thông số sau huấn luyện
Đầu vào: Hai Random Forest của Task 1 và Task 2 đã huấn luyện,
         mô hình Logistic của Task 5 đã huấn luyện, tập validation.
Đầu ra:  Bộ hiệu chỉnh xác suất cho Task 1 và Task 2; ngưỡng Thấp L,
         ngưỡng Cao H; ngưỡng khẩn τ.
Hiệu chỉnh xác suất
01  Học A, B cho xác suất hủy của Task 1 trên các đơn validation.
02  Học A, B cho từng lớp thời điểm hủy của Task 2 trên các đơn validation đã hủy.
Chọn ngưỡng rủi ro từ xác suất hủy p đã hiệu chỉnh của Task 1
03  Sắp các đơn validation theo p tăng dần; L ← giá trị p lớn nhất sao cho
    các đơn có p ≤ L có tỷ lệ hủy không quá 7%.
04  Sắp các đơn validation theo p giảm dần; H ← giá trị p nhỏ nhất sao cho
    các đơn có p ≥ H có precision ít nhất 80%.
Chọn ngưỡng khẩn từ xác suất khẩn của Task 5
05  Sắp xác suất khẩn của N đánh giá validation thực sự khẩn theo thứ tự giảm dần.
06  τ ← giá trị đứng ở vị trí ⌈0,9·N⌉.
07  Trả về bộ hiệu chỉnh và các ngưỡng L, H, τ.
```

Ngưỡng $\tau$ là ngưỡng lớn nhất vẫn phát hiện được ít nhất 90% đánh giá khẩn trên tập validation. Ngưỡng $L$, $H$ chỉ được đặt tại các giá trị $p$ có thật, ở vị trí cuối của các đơn có cùng $p$, nên các đơn cùng xác suất luôn được xếp vào cùng một mức. Bộ hiệu chỉnh chỉ được học khi `class_weight = balanced`; hai Random Forest của hệ thống đều dùng cân bằng lớp.

### Thuật toán dự đoán cho dữ liệu mới

Khi dự đoán, hệ thống không học lại bất kỳ tham số nào. Dữ liệu mới được tính đặc trưng và biến đổi bằng đúng pipeline đã lưu, sau đó đi vào mô hình. Thuật toán 5 mô tả cách từng loại mô hình tính kết quả cho một mẫu. Thuật toán 6 ghép hai Random Forest cho một hoặc nhiều đơn đặt phòng; Thuật toán 7 ghép ba mô hình văn bản cho một hoặc nhiều đánh giá.

```
Thuật toán 5. Dự đoán cho một mẫu mới
Đầu vào: Mẫu mới và pipeline đã huấn luyện.
Đầu ra:  Xác suất từng lớp hoặc giá trị dự đoán.
01  x ← kết quả biến đổi đặc trưng của mẫu qua pipeline.
02  Nếu mô hình là Random Forest:
03      total ← 0.
04      Với mỗi cây trong rừng:
05          Bắt đầu từ nút gốc; trong khi chưa đến lá, sang nút trái nếu
            x_j ≤ t, ngược lại sang nút phải.
06          p_tree ← tổng trọng số từng lớp tại lá chia tổng trọng số của lá.
07          Nếu Hard Voting: total ← total + One-hot của lớp lớn nhất trong p_tree.
08          Nếu Soft Voting: total ← total + p_tree.
09      Trả về total / B.
10  Nếu mô hình là Lasso: z ← x·w + b; trả về min(5, max(1, z)).
11  Nếu mô hình là Logistic: z ← x·w + b; u ← 1/(1 + e^(−z)); xác suất hai lớp là 1 − u và u.
12  Nếu mô hình là Softmax: z ← x·W + b; trả về e^(z_c) / tổng_k e^(z_k).
```

Dòng 10 giới hạn kết quả của Lasso trong khoảng từ 1 đến 5 vì đây là số sao. Với Logistic, $z$ được cắt vào đoạn $[-35, 35]$ trước khi tính $e^{-z}$ để tránh tràn số. Với Softmax, mỗi dòng của $z$ được trừ giá trị lớn nhất trước khi lấy $e$ để tránh tràn số. Hai Random Forest đều dùng Soft Voting với 100 cây. Xác suất của Random Forest được đưa qua Sigmoid Calibration ở Thuật toán 4 trước khi sử dụng; với Task 2, nhãn thời điểm hủy là lớp có xác suất đã hiệu chỉnh lớn nhất.

**Dự đoán hủy phòng cho một hoặc nhiều đơn.** Thuật toán 6 ghép Random Forest của Task 1 và Random Forest của Task 2 trên cùng một đơn, rồi xếp mức rủi ro và việc nên làm.

```
Thuật toán 6. Dự đoán hủy phòng cho một hoặc nhiều đơn
Đầu vào: Một hoặc nhiều đơn cùng các cột như dữ liệu đặt phòng;
         hai Random Forest của Task 1 và Task 2 đã hiệu chỉnh;
         hai ngưỡng L và H.
Đầu ra:  Từng đơn kèm xác suất hủy, kết luận có hủy, thời điểm hủy,
         khả năng hủy sát ngày, tiền nguy cơ mất, mức rủi ro và việc nên làm.
01  Tính các đặc trưng suy ra cho từng đơn: tổng số đêm, tổng số khách,
    ngày đặt, mã đại lý, đặc trưng lịch và các tỷ lệ lịch sử; thống nhất mã bữa ăn
    và ghi quốc gia thiếu là Unknown.
02  Chọn các cột đặc trưng của đơn; mỗi mô hình biến đổi các cột này bằng
    pipeline đã huấn luyện của task đó.
03  Với mỗi đơn trong tập đầu vào:
04      p ← xác suất hủy đã hiệu chỉnh của Task 1.
05      p_time ← ba xác suất thời điểm hủy đã hiệu chỉnh của Task 2
             (Sớm, Vừa, Sát ngày), ứng với trường hợp đơn bị hủy.
06      thời điểm hủy ← lớp có xác suất lớn nhất trong p_time.
07      khả năng hủy sát ngày ← p × p_time[Sát ngày].
08      giá trị đơn ← giá mỗi đêm × số đêm.
09      Nếu loại đặt cọc là Non Refund: tiền nguy cơ mất ← 0.
10      Ngược lại: tiền nguy cơ mất ← khả năng hủy sát ngày × giá trị đơn.
11      Nếu p ≥ H: mức rủi ro ← Cao.
12      Ngược lại, nếu p ≤ L: mức rủi ro ← Thấp.
13      Ngược lại: mức rủi ro ← Trung bình.
14      có hủy ← đúng nếu p ≥ 0,5.
15      việc nên làm ← theo các quy tắc gợi ý hành động dưới đây.
16  Sắp xếp các đơn theo tiền nguy cơ mất giảm dần, giữ nguyên thứ tự khi bằng nhau.
17  Trả về bảng kết quả kèm p_Sớm, p_Vừa, p_Sát ngày.
```

Quy tắc gợi ý hành động, xét theo thứ tự:

- **Mức Thấp:** không cần hành động.
- **Mức Trung bình:** gửi email / SMS nhắc xác nhận.
- **Mức Cao và loại đặt cọc Non Refund:** gọi điện xác nhận, chuẩn bị bán lại phòng.
- **Mức Cao và thời điểm hủy dự đoán là Sát ngày:** đề nghị đặt cọc, gọi điện xác nhận trước ngày đến.
- **Mức Cao còn lại:** gọi điện xác nhận sớm, đề nghị đặt cọc.

Danh sách được xếp theo tiền nguy cơ mất, không theo xác suất hủy. Một đơn có xác suất hủy cao vẫn có thể đứng sau đơn khác nếu giá trị đơn nhỏ hoặc khả năng hủy sát ngày thấp. Ứng dụng dùng cùng thuật toán này cho một đơn và cho cả tệp đơn sắp đến; trên tệp, hệ thống lọc các đơn có ngày đến sau ngày chọn rồi giữ thứ tự theo tiền nguy cơ mất.

**Phân tích một hoặc nhiều đánh giá.** Thuật toán 7 chạy ba mô hình văn bản trên cùng một đánh giá để dự đoán số sao, cảm xúc, mức khẩn và đối chiếu ba kết quả.

```
Thuật toán 7. Phân tích một hoặc nhiều đánh giá
Đầu vào: Một hoặc nhiều đánh giá tiếng Anh; ba mô hình văn bản của Task 3,
         Task 4 và Task 5; ngưỡng khẩn τ.
Đầu ra:  Với từng đánh giá: số sao, cảm xúc, mức khẩn, cờ khẩn và lý do mâu thuẫn.
01  Chuẩn hóa văn bản: chuyển về chữ thường, sửa ký tự lỗi mã hóa, đưa mọi dạng
    phủ định về "not", gom khoảng trắng thừa và bỏ khoảng trắng hai đầu.
02  Với mỗi đánh giá:
03      Số sao ← dự đoán của Lasso, cắt về đoạn [1, 5].
04      p_sent ← xác suất ba lớp cảm xúc của Softmax; cảm xúc ← lớp lớn nhất.
05      p_urgent ← xác suất lớp khẩn của Logistic; khẩn ← đúng nếu p_urgent ≥ τ.
06      lý do mâu thuẫn ← rỗng.
07      Nếu cảm xúc = Tiêu cực và số sao ≥ 3,5:
08          lý do mâu thuẫn ← "số sao cao nhưng cảm xúc tiêu cực".
09      Ngược lại, nếu cảm xúc = Tích cực và số sao < 2,5:
10          lý do mâu thuẫn ← "số sao thấp nhưng cảm xúc tích cực".
11      Ngược lại, nếu khẩn và cảm xúc = Tích cực:
12          lý do mâu thuẫn ← "cần phản hồi gấp nhưng cảm xúc tích cực".
13  Trả về bảng kết quả theo đúng thứ tự đánh giá đầu vào, kèm p_urgent và
    xác suất từng lớp cảm xúc.
```

Ba quy tắc mâu thuẫn được xét theo thứ tự ở các dòng 07 đến 12; lý do đầu tiên khớp được ghi lại và kết quả của ba mô hình không bị sửa. Chênh lệch một bậc, ví dụ 3,6 sao và cảm xúc Trung lập, không bị coi là mâu thuẫn. Một đánh giá được gắn cờ khẩn phụ thuộc duy nhất vào xác suất $p_{urgent}$ so với ngưỡng $\tau$; cảm xúc và số sao dự đoán là thông tin bổ sung. Trên màn hình Kiểm tra một đánh giá, ứng dụng kiểm tra đánh giá có ít nhất một từ trong từ vựng TF-IDF của mô hình cảm xúc trước khi phân tích; đánh giá không có từ nào được báo không phân tích được. Màn hình này cũng tính đóng góp của từng từ và đặc trưng vào số sao bằng hệ số Lasso nhân giá trị đặc trưng, rồi hiển thị tối đa 10 đóng góp có ảnh hưởng lớn nhất.

Trên trang Tổng hợp đánh giá, bảng kết quả được xếp theo mức khẩn giảm dần, thống kê số đánh giá, số sao trung bình, tỷ lệ từng lớp cảm xúc, số đánh giá khẩn và số mâu thuẫn, có tùy chọn chỉ hiện đánh giá khẩn.
