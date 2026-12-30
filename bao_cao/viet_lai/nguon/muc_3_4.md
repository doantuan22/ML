## Thuật toán (Algorithm)

Các thuật toán được trình bày theo hai giai đoạn: huấn luyện trên dữ liệu đã có nhãn và dự đoán cho dữ liệu mới. Random Forest của Task 1 (Có hủy không) và Task 2 (Thời điểm hủy) được huấn luyện bằng cách dựng nhiều cây. Lasso Regression của Task 3 (Số sao), Softmax Regression của Task 4 (Cảm xúc) và Logistic Regression của Task 5 (Cần phản hồi gấp) được huấn luyện bằng Mini-batch Gradient Descent với Momentum. Trong giả mã, dấu ← là phép gán.

### Thuật toán huấn luyện

Đầu vào của giai đoạn này là ma trận đặc trưng $X$ và nhãn $y$ của tập train, sau các bước tiền xử lý ở mục 3.2. @hinh-luu-do tóm tắt hai cách học. Ở lưu đồ (a), một cây trong Random Forest được dựng bằng cách chia nút cho đến khi không còn nút nào cần xét. Ở lưu đồ (b), các hệ số được cập nhật qua nhiều epoch cho đến khi hàm mục tiêu ngừng giảm hoặc đạt số epoch tối đa.

**Dựng một cây trong Random Forest.** Tại mỗi nút, thuật toán tìm đặc trưng $j$ và ngưỡng $t$ chia các mẫu thành hai nhánh đồng nhất hơn về nhãn. Chất lượng của một cách chia được đo bằng mức giảm độ hỗn tạp:

$$G = I(S) - \frac{w_L I(S_L) + w_R I(S_R)}{w_S}$$

Trong đó, $S$ là tập mẫu tại nút, $S_L$ và $S_R$ là hai tập con sau khi chia, $w$ là tổng trọng số mẫu của từng tập. Độ hỗn tạp $I$ là Gini hoặc Entropy, tính từ tỷ lệ trọng số $p_c$ của từng lớp $c$:

$$I_{\text{Gini}}(S) = 1 - \sum_c p_c^2, \qquad I_{\text{Entropy}}(S) = -\sum_c p_c \log_2 p_c$$

$G$ càng lớn thì cách chia càng tốt.

![Lưu đồ huấn luyện: (a) dựng một cây trong Random Forest; (b) Mini-batch Gradient Descent](hinh/luu_do_huan_luyen.png){#hinh-luu-do rong=14.5}

```
Thuật toán 1. Dựng một cây trong Random Forest
Đầu vào: Mẫu Bootstrap (X, y) có m mẫu, d đặc trưng, K lớp; độ đo I; độ sâu
         tối đa; số mẫu tối thiểu để chia nút; số mẫu tối thiểu mỗi lá.
Đầu ra:  Cây đã huấn luyện.
01  Gán mỗi mẫu thuộc lớp c trọng số m/(K·m_c), với m_c là số mẫu của lớp c.
02  k ← max(1, ⌊0,33·d⌋).
03  Đưa nút gốc chứa toàn bộ mẫu, độ sâu 0, vào ngăn xếp.
04  Trong khi ngăn xếp chưa rỗng:
05      Lấy nút S ở đỉnh ngăn xếp.
06      Nếu S chỉ còn một lớp, đạt độ sâu tối đa hoặc không đủ mẫu để chia:
07          Giữ S làm lá và quay lại dòng 04.
08      Chọn ngẫu nhiên k đặc trưng khác nhau.
09      Với mỗi đặc trưng j đã chọn:
10          Sắp xếp các mẫu của S theo x_j tăng dần.
11          Với mỗi cặp giá trị liên tiếp a < b sao cho hai nhánh đều có đủ
            số mẫu tối thiểu mỗi lá:
12              t ← (a + b)/2; tính G khi chia S theo x_j ≤ t.
13              Nếu G lớn hơn mức tốt nhất: lưu (j, t, G).
14      Nếu không có cách chia nào với G > 0:
15          Giữ S làm lá và quay lại dòng 04.
16      Đưa các mẫu có x_j ≤ t sang nút trái, các mẫu còn lại sang nút phải.
17      Đưa hai nút con vào ngăn xếp.
18  Tại mỗi lá, xác suất của lớp c ← tổng trọng số của lớp c / tổng trọng số
    của lá.
19  Trả về cây.
```

Trọng số ở dòng 01 làm các lớp có tổng trọng số bằng nhau tại nút gốc. Độ hỗn tạp và xác suất tại lá đều tính bằng trọng số, không tính bằng số mẫu.

**Huấn luyện Random Forest.** Các cây được huấn luyện độc lập và khác nhau nhờ hai yếu tố ngẫu nhiên: mẫu Bootstrap riêng của từng cây và tập đặc trưng được chọn tại từng nút.

```
Thuật toán 2. Huấn luyện Random Forest
Đầu vào: Tập train (X, y) có n mẫu, số cây B, cấu hình của cây.
Đầu ra:  Rừng gồm B cây.
01  Tạo B hạt giống ngẫu nhiên từ random_state.
02  Với mỗi cây b = 1, 2, ..., B (dựng song song):
03      Lấy ngẫu nhiên có hoàn lại n mẫu từ tập train làm mẫu Bootstrap.
04      Dựng cây b trên mẫu Bootstrap theo Thuật toán 1.
05  Trả về rừng gồm B cây.
```

Mỗi cây có hạt giống riêng, nên kết quả không phụ thuộc vào thứ tự dựng cây hay số nhân CPU. Hai Random Forest đều có 100 cây. Task 1 dùng Entropy, không giới hạn độ sâu và cần ít nhất 7 mẫu mỗi lá. Task 2 dùng Gini, giới hạn độ sâu ở 12 và cần ít nhất 2 mẫu mỗi lá. Số đặc trưng xét tại mỗi nút là 47 trong 144 đặc trưng ở Task 1 và 22 trong 69 đặc trưng ở Task 2.

**Huấn luyện các mô hình tuyến tính.** Lasso, Softmax và Logistic dùng chung một quy trình. Với mỗi mẫu, mô hình tính $z = xW + b$, trong đó $W$ là hệ số và $b$ là hệ số chặn. Mục tiêu là tìm $W$ và $b$ làm nhỏ nhất hàm:

$$J(W, b) = \frac{\sum_i s_i\, \ell(y_i, z_i)}{\sum_i s_i} + R(W)$$

Trong đó, $\ell$ là hàm mất mát, $s_i$ là trọng số của mẫu $i$ và $R$ là phần phạt với hệ số $\alpha$. Softmax cân bằng lớp bằng trọng số $s_i = n/(K n_c)$, với $n$ là số mẫu train, $K$ là số lớp và $n_c$ là số mẫu của lớp chứa mẫu $i$. Lasso và Logistic dùng $s_i = 1$. @bang-tuyen-tinh nêu các thành phần khác nhau giữa ba mô hình, với $\hat{y}$ là đầu ra của mô hình.

Bảng: Thành phần của hàm mục tiêu ở ba mô hình tuyến tính {#bang-tuyen-tinh cot=2.4,3,4.4,2.6,3.6}
| Mô hình | Đầu ra $\hat{y}$ | Hàm mất mát $\ell$ | Đạo hàm theo $z$ | Phần phạt $R(W)$ |
|---|---|---|---|---|
| Lasso | $z$ | $\frac{1}{2}(\hat{y}-y)^2$ | $\hat{y}-y$ | L1: $\alpha\sum_j \lvert w_j\rvert$ |
| Softmax | Softmax của $z$ | Cross-entropy nhiều lớp | $\hat{y}-y$ | L2: $\frac{\alpha}{2}\sum_{j,c} W_{jc}^2$ |
| Logistic | Sigmoid của $z$ | Cross-entropy hai lớp | $\hat{y}-y$ | L2: $\frac{\alpha}{2}\sum_j w_j^2$ |

Đạo hàm theo $z$ của cả ba mô hình có cùng dạng $\hat{y}-y$, nên có thể viết chung một thuật toán.

```
Thuật toán 3. Huấn luyện bằng Mini-batch Gradient Descent với Momentum
Đầu vào: Tập train (X, y); learning rate η; hệ số Momentum μ; hệ số phạt α;
         cỡ batch; số epoch tối đa; ngưỡng cải thiện tol; số epoch chờ r.
Đầu ra:  Hệ số W và hệ số chặn b.
01  Chuẩn bị nhãn: Lasso chuẩn hóa z-score; Logistic mã hóa thành 0 và 1;
    Softmax mã hóa One-hot.
02  Gán trọng số s_i cho từng mẫu.
03  W ← 0; b ← 0; V_W ← 0; V_b ← 0; J_tốt ← ∞; đếm ← 0.
04  Với mỗi epoch, cho đến số epoch tối đa:
05      Xáo trộn tập train và chia thành các batch.
06      Với mỗi batch (X_B, y_B) có trọng số s_B:
07          Tính đầu ra Ŷ từ Z = X_B·W + b.
08          E ← (Ŷ − y_B), nhân từng dòng với trọng số của mẫu.
09          g_W ← X_Bᵀ·E / tổng(s_B); g_b ← tổng theo cột(E) / tổng(s_B).
10          Nếu dùng phạt L2: g_W ← g_W + α·W.
11          V_W ← μ·V_W − η·g_W; V_b ← μ·V_b − η·g_b.
12          W ← W + V_W; b ← b + V_b.
13          Nếu dùng phạt L1: w ← dấu(w)·max(0, |w| − η·α) với mỗi hệ số w.
14      Tính J trên toàn bộ tập train.
15      Nếu J phân kỳ: khôi phục W, b tốt nhất đã lưu và dừng.
16      Nếu J < J_tốt − tol: J_tốt ← J; lưu W, b; đếm ← 0.
17      Ngược lại: đếm ← đếm + 1.
18      Nếu đếm = r:
19          Nếu dùng learning rate thích ứng và η/5 > 10⁻⁶: η ← η/5; đếm ← 0.
20          Ngược lại: dừng huấn luyện.
21  Với Lasso, đổi W và b về đơn vị sao.
22  Trả về W và b.
```

Momentum ở dòng 11 cộng một phần của bước cập nhật trước vào bước hiện tại, giúp giảm dao động giữa các batch. Dòng 13 là Soft-thresholding của Lasso: hệ số có trị tuyệt đối không vượt quá $\eta\alpha$ được đưa về đúng 0. Hệ số chặn không bị phạt.

Lasso giữ learning rate cố định, còn Softmax và Logistic dùng learning rate thích ứng. Khi dừng ở dòng 20 hoặc khi hết số epoch, mô hình giữ trọng số của epoch cuối. Bộ trọng số đã lưu ở dòng 16 chỉ được dùng khi hàm mục tiêu phân kỳ.

**Tính các thông số sau huấn luyện.** Để ra quyết định, hệ thống cần thêm bộ hiệu chỉnh xác suất cho hai Random Forest, hai ngưỡng rủi ro cho Task 1 và ngưỡng khẩn cho Task 5. Các thông số này được tính trên tập validation, trong khi mô hình đã huấn luyện được giữ nguyên.

Trọng số cân bằng lớp làm xác suất thô $p_0$ của Random Forest lệch khỏi tỷ lệ thật. Sigmoid Calibration sửa độ lệch này bằng hàm:

$$p = \frac{1}{1 + e^{A u + B}}, \qquad u = \ln\frac{p_0}{1 - p_0}$$

Hai số $A$ và $B$ được học từ nhãn thật của tập validation. Với Task 2, mỗi lớp có một cặp $A$, $B$ riêng, sau đó ba xác suất được chia cho tổng của chúng để có tổng bằng 1.

```
Thuật toán 4. Tính các thông số sau huấn luyện
Đầu vào: Mô hình đã huấn luyện của Task 1, Task 2 và Task 5; tập validation.
Đầu ra:  Bộ hiệu chỉnh của Task 1 và Task 2; ngưỡng rủi ro T_thấp, T_cao;
         ngưỡng khẩn τ.
01  Học A, B cho xác suất hủy của Task 1 trên các đơn validation.
02  Học A, B cho từng lớp của Task 2 trên các đơn validation đã hủy.
03  p ← xác suất hủy đã hiệu chỉnh của các đơn validation.
04  T_thấp ← giá trị p lớn nhất sao cho các đơn có p ≤ T_thấp có tỷ lệ hủy
    không quá 7%.
05  T_cao ← giá trị p nhỏ nhất sao cho các đơn có p ≥ T_cao có tỷ lệ hủy
    ít nhất 80%.
06  Sắp xác suất khẩn của N đánh giá validation thực sự khẩn theo thứ tự
    giảm dần.
07  τ ← giá trị ở vị trí ⌈0,9·N⌉.
08  Trả về bộ hiệu chỉnh và các ngưỡng T_thấp, T_cao, τ.
```

Cách chọn ở dòng 07 cho ngưỡng lớn nhất vẫn phát hiện được ít nhất 90% đánh giá khẩn trên tập validation.

### Thuật toán dự đoán cho dữ liệu mới

Khi dự đoán, hệ thống không học lại tham số nào. Dữ liệu mới đi qua đúng pipeline đã lưu. Thuật toán 5 tính kết quả của một mô hình, Thuật toán 6 và Thuật toán 7 ghép kết quả cho từng chức năng.

```
Thuật toán 5. Dự đoán cho một mẫu mới
Đầu vào: Mẫu mới và pipeline đã huấn luyện.
Đầu ra:  Xác suất từng lớp hoặc số sao dự đoán.
01  x ← kết quả biến đổi đặc trưng của mẫu qua pipeline.
02  Nếu mô hình là Random Forest:
03      Với mỗi cây b = 1, 2, ..., B:
04          Đi từ nút gốc đến lá: sang trái nếu x_j ≤ t, ngược lại sang phải.
05          p_b ← xác suất các lớp tại lá.
06      p ← trung bình của p_1, ..., p_B (Soft Voting).
07      Trả về p sau khi hiệu chỉnh bằng Sigmoid Calibration.
08  z ← x·W + b.
09  Lasso:    trả về min(5, max(1, z)).
10  Logistic: trả về xác suất khẩn 1/(1 + e^(−z)).
11  Softmax:  trả về e^(z_c) / tổng_k e^(z_k) với từng lớp c.
```

**Dự đoán hủy phòng.** Thuật toán 6 ghép kết quả của Task 1 và Task 2 trên cùng một đơn, dùng cho cả một đơn và một tệp nhiều đơn.

```
Thuật toán 6. Dự đoán hủy phòng cho một hoặc nhiều đơn
Đầu vào: Các đơn đặt phòng; Random Forest đã hiệu chỉnh của Task 1 và Task 2;
         ngưỡng T_thấp, T_cao.
Đầu ra:  Các đơn kèm kết quả dự đoán, mức rủi ro và việc nên làm.
01  Chuẩn hóa mã và tính các đặc trưng suy ra của từng đơn.
02  Với mỗi đơn:
03      p ← xác suất hủy của Task 1.
04      q ← xác suất ba lớp Sớm, Vừa, Sát ngày của Task 2.
05      Có hủy ← đúng nếu p ≥ 0,5.
06      Thời điểm hủy ← lớp có xác suất lớn nhất trong q.
07      p_s ← p × q[Sát ngày].
08      Tiền nguy cơ mất ← p_s × giá mỗi đêm × số đêm; bằng 0 nếu cọc là
        Non Refund.
09      Mức rủi ro ← Cao nếu p ≥ T_cao; Thấp nếu p ≤ T_thấp; còn lại là
        Trung bình.
10      Nếu rủi ro Thấp: việc nên làm ← không cần hành động.
11      Nếu rủi ro Trung bình: việc nên làm ← gửi email hoặc SMS
        nhắc xác nhận.
12      Nếu rủi ro Cao:
13          Cọc Non Refund: gọi điện xác nhận, chuẩn bị bán lại phòng.
14          Ngược lại, nếu thời điểm hủy là Sát ngày: đề nghị đặt cọc,
            gọi điện xác nhận trước ngày đến.
15          Còn lại: gọi điện xác nhận sớm, đề nghị đặt cọc.
16  Sắp xếp các đơn theo tiền nguy cơ mất giảm dần và trả về danh sách.
```

Danh sách được xếp theo tiền nguy cơ mất, không theo xác suất hủy. Một đơn có xác suất hủy cao vẫn có thể đứng sau đơn khác nếu giá trị đơn nhỏ hoặc khả năng hủy sát ngày thấp.

**Phân tích đánh giá.** Thuật toán 7 chạy ba mô hình trên cùng một đánh giá và đối chiếu ba kết quả.

```
Thuật toán 7. Phân tích một hoặc nhiều đánh giá
Đầu vào: Các đánh giá tiếng Anh; mô hình của Task 3, Task 4 và Task 5;
         ngưỡng khẩn τ.
Đầu ra:  Số sao, cảm xúc, mức khẩn, cờ khẩn và lý do mâu thuẫn
         của từng đánh giá.
01  Chuẩn hóa văn bản: chuyển về chữ thường, sửa ký tự lỗi, đưa các dạng
    phủ định về "not".
02  Với mỗi đánh giá:
03      Số sao ← dự đoán của Lasso.
04      Cảm xúc ← lớp có xác suất lớn nhất của Softmax.
05      u ← xác suất khẩn của Logistic; cờ khẩn ← đúng nếu u ≥ τ.
06      Nếu cảm xúc là Tiêu cực và số sao ≥ 3,5:
07          Lý do mâu thuẫn ← số sao cao nhưng cảm xúc tiêu cực.
08      Ngược lại, nếu cảm xúc là Tích cực và số sao < 2,5:
09          Lý do mâu thuẫn ← số sao thấp nhưng cảm xúc tích cực.
10      Ngược lại, nếu có cờ khẩn và cảm xúc là Tích cực:
11          Lý do mâu thuẫn ← cần phản hồi gấp nhưng cảm xúc tích cực.
12      Ngược lại: lý do mâu thuẫn ← rỗng.
13  Trả về kết quả theo thứ tự đánh giá đầu vào.
```

Chênh lệch một bậc, ví dụ 3,6 sao và cảm xúc Trung lập, không bị coi là mâu thuẫn. Khi có mâu thuẫn, ba kết quả được giữ nguyên để nhân viên đối chiếu với văn bản. Cờ khẩn chỉ phụ thuộc vào xác suất $u$ và ngưỡng $\tau$, không phụ thuộc vào số sao hay cảm xúc dự đoán.
