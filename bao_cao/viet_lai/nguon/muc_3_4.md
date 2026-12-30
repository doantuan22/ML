## Thuật toán (Algorithm)

Mục này trình bày các thuật toán theo hai giai đoạn: huấn luyện mô hình từ dữ liệu đã có nhãn và dự đoán kết quả cho dữ liệu mới. Chín mô hình dùng sáu thuật toán học máy, chia thành hai nhóm. Decision Tree và Random Forest học bằng cách chia dữ liệu thành các nút. Ridge, Lasso, Logistic và Softmax Regression học bằng Mini-batch Gradient Descent. Mỗi thuật toán được viết dưới dạng giả mã, trong đó dấu ← là phép gán.

### Thuật toán huấn luyện

Đầu vào của giai đoạn này là ma trận đặc trưng $X$ và nhãn $y$ của tập train, sau các bước tiền xử lý ở mục 3.2. @hinh-luu-do tóm tắt hai cách học. Ở lưu đồ (a), cây được chia tiếp cho đến khi không còn nút nào cần xét. Ở lưu đồ (b), các hệ số được cập nhật qua nhiều epoch cho đến khi hàm mục tiêu ngừng giảm.

![Lưu đồ huấn luyện: (a) Decision Tree; (b) Mini-batch Gradient Descent](hinh/luu_do_huan_luyen.png){#hinh-luu-do rong=14.5}

**Huấn luyện Decision Tree.** Thuật toán này tạo ra mô hình cây luật rủi ro, đồng thời dựng từng cây trong Random Forest. Tại mỗi nút, thuật toán tìm đặc trưng $j$ và ngưỡng $t$ để chia các mẫu thành hai nhóm đồng nhất hơn về nhãn. Chất lượng của một cách chia được đo bằng mức giảm độ hỗn loạn:

$$G = I(S) - \frac{w_L I(S_L) + w_R I(S_R)}{w_S}$$

Trong đó, $S$ là tập mẫu tại nút, $S_L$ và $S_R$ là hai tập con sau khi chia, $w$ là tổng trọng số mẫu của từng tập. Độ hỗn loạn $I$ là Gini hoặc Entropy. $G$ càng lớn thì cách chia càng tốt.

```
Thuật toán 1. Huấn luyện Decision Tree
Đầu vào: Ma trận đặc trưng X, nhãn y, độ đo I, độ sâu tối đa,
         số mẫu tối thiểu mỗi lá, số đặc trưng xét tại mỗi nút,
         trọng số của từng mẫu.
Đầu ra:  Cây đã huấn luyện.
01  Gán trọng số cho từng mẫu; nếu không cân bằng lớp thì đều bằng 1.
02  Tạo nút gốc chứa toàn bộ mẫu và đưa vào ngăn xếp.
03  Trong khi ngăn xếp chưa rỗng:
04      Lấy nút S ở đỉnh ngăn xếp.
05      Nếu S chỉ có một lớp, đạt độ sâu tối đa hoặc không đủ mẫu để chia:
06          Giữ S làm lá và quay lại dòng 03.
07      Chọn tập đặc trưng cần xét: tất cả hoặc một phần ngẫu nhiên.
08      Với mỗi đặc trưng j trong tập đó:
09          Sắp xếp các mẫu của S theo giá trị của j.
10          Với mỗi cặp giá trị liền kề khác nhau:
11              t ← trung bình cộng của hai giá trị.
12              Bỏ qua t nếu một trong hai nhánh có ít mẫu hơn mức tối thiểu.
13              Tính mức giảm độ hỗn loạn G của cách chia (j, t).
14      Nếu không có cách chia nào cho G > 0:
15          Giữ S làm lá và quay lại dòng 03.
16      Chọn cách chia (j, t) có G lớn nhất và lưu vào nút S.
17      Đưa mẫu có giá trị của j ≤ t sang nút trái, còn lại sang nút phải.
18      Đưa hai nút con vào ngăn xếp.
19  Tại mỗi lá, tính xác suất từng lớp theo tỷ lệ trọng số của lớp đó.
20  Trả về cây.
```

Mô hình cây luật rủi ro dùng Gini, xét toàn bộ đặc trưng tại mỗi nút và không cân bằng lớp. Vì vậy, xác suất hủy tại một lá chính là tỷ lệ đơn bị hủy trong số các đơn train rơi vào lá đó.

**Huấn luyện Random Forest.** Thuật toán này được dùng cho mô hình xác suất hủy và thời điểm hủy. Random Forest gồm nhiều Decision Tree được huấn luyện độc lập. Các cây khác nhau nhờ hai yếu tố ngẫu nhiên: mỗi cây học trên một mẫu Bootstrap riêng và mỗi nút chỉ xét một phần đặc trưng.

```
Thuật toán 2. Huấn luyện Random Forest
Đầu vào: Ma trận X có n mẫu và d đặc trưng, nhãn y, số cây B,
         cấu hình của từng cây.
Đầu ra:  Rừng gồm B cây.
01  Tạo B hạt giống ngẫu nhiên, mỗi cây dùng một hạt giống.
02  Với mỗi cây b = 1, 2, ..., B (chạy song song):
03      Lấy ngẫu nhiên có hoàn lại n mẫu từ (X, y) làm mẫu Bootstrap.
04      Đếm số lớp K và số mẫu n_c của từng lớp c trong mẫu Bootstrap.
05      Gán trọng số n / (K · n_c) cho mỗi mẫu thuộc lớp c.
06      Huấn luyện cây b theo Thuật toán 1 trên mẫu Bootstrap,
        mỗi nút chọn ngẫu nhiên ⌊0,33·d⌋ đặc trưng để xét.
07  Trả về tập gồm B cây.
```

Cả hai mô hình đều có 100 cây. Mô hình xác suất hủy dùng Entropy, mô hình thời điểm hủy dùng Gini. Trọng số ở dòng 05 giúp lớp ít mẫu có ảnh hưởng ngang với lớp nhiều mẫu khi chọn cách chia.

**Huấn luyện các mô hình tuyến tính.** Bốn thuật toán Ridge, Lasso, Logistic và Softmax Regression dùng chung một quy trình. Với mỗi mẫu, mô hình tính tổng có trọng số $z = xW + b$, trong đó $W$ là các hệ số và $b$ là hệ số tự do. Mục tiêu là tìm $W$ và $b$ làm nhỏ nhất hàm:

$$J(W, b) = \frac{\sum_i s_i\, \ell(y_i, z_i)}{\sum_i s_i} + R(W)$$

Trong đó, $\ell$ là hàm mất mát, $s_i$ là trọng số của mẫu $i$ và $R$ là phần phạt với hệ số $\alpha$. Trọng số $s_i$ chỉ khác 1 ở Softmax, vì mô hình cảm xúc có cân bằng lớp: mẫu thuộc lớp $c$ có trọng số $n/(K n_c)$, với $n$ là số mẫu train, $K$ là số lớp và $n_c$ là số mẫu của lớp $c$. Bốn thuật toán khác nhau ở đầu ra, hàm mất mát và phần phạt, như trong @bang-tuyen-tinh. Ký hiệu $\hat{y}$ là đầu ra của mô hình. Với Softmax, $y$ là nhãn dạng One-hot Encoding.

Bảng: Thành phần của hàm mục tiêu ở bốn mô hình tuyến tính {#bang-tuyen-tinh cot=2.4,3,4.4,2.6,3.6}
| Mô hình | Đầu ra $\hat{y}$ | Hàm mất mát $\ell$ | Đạo hàm theo $z$ | Phần phạt $R(W)$ |
|---|---|---|---|---|
| Ridge | $z$ | $\frac{1}{2}(\hat{y}-y)^2$ | $\hat{y}-y$ | L2: $\frac{\alpha}{2}\sum_j w_j^2$ |
| Lasso | $z$ | $\frac{1}{2}(\hat{y}-y)^2$ | $\hat{y}-y$ | L1: $\alpha\sum_j \lvert w_j\rvert$ |
| Logistic | Sigmoid của $z$ | Cross-entropy hai lớp | $\hat{y}-y$ | L2: $\frac{\alpha}{2}\sum_j w_j^2$ |
| Softmax | Softmax của $z$ | Cross-entropy nhiều lớp | $\hat{y}-y$ | L2: $\frac{\alpha}{2}\sum_{j,c} W_{jc}^2$ |

Đạo hàm theo $z$ của cả bốn mô hình có cùng dạng $\hat{y}-y$, nên có thể viết chung một thuật toán.

```
Thuật toán 3. Huấn luyện bằng Mini-batch Gradient Descent với Momentum
Đầu vào: Ma trận X, nhãn y, learning rate η, hệ số Momentum μ,
         hệ số phạt α, cỡ batch, số epoch tối đa,
         mức giảm tối thiểu ε, số epoch chờ r.
Đầu ra:  Hệ số W và hệ số tự do b.
01  Chuẩn bị nhãn: chuẩn hóa y với Ridge và Lasso,
    mã hóa y thành 0 và 1 với Logistic, thành One-hot với Softmax.
02  W ← 0; b ← 0; vận tốc V_W ← 0; V_b ← 0.
03  J_tốt ← ∞; bộ đếm a ← 0.
04  Với mỗi epoch, cho đến số epoch tối đa:
05      Xáo trộn tập train và chia thành các batch.
06      Với mỗi batch (X_B, y_B) có trọng số mẫu s_B:
07          Tính đầu ra Ŷ từ Z = X_B·W + b.
08          E ← (Ŷ − y_B) nhân với trọng số s_B của từng mẫu.
09          g_W ← X_Bᵀ·E / tổng(s_B); g_b ← tổng các dòng của E / tổng(s_B).
10          Nếu phần phạt là L2: g_W ← g_W + α·W.
11          V_W ← μ·V_W − η·g_W; V_b ← μ·V_b − η·g_b.
12          W ← W + V_W; b ← b + V_b.
13          Nếu phần phạt là L1: mỗi w ← dấu(w)·max(0, |w| − η·α).
14      Tính hàm mục tiêu J trên toàn bộ tập train.
15      Nếu J phân kỳ: khôi phục W, b tốt nhất và dừng huấn luyện.
16      Nếu J < J_tốt − ε: J_tốt ← J, lưu W, b tốt nhất; a ← 0.
17      Ngược lại: a ← a + 1.
18      Nếu a = r:
19          Nếu dùng learning rate thích ứng và η/5 > 10⁻⁶:
20              η ← η / 5; a ← 0.
21          Ngược lại: dừng huấn luyện.
22  Với Ridge và Lasso, đổi W và b về đơn vị gốc của nhãn.
23  Trả về W và b.
```

Momentum ở dòng 11 cộng một phần của bước cập nhật trước vào bước hiện tại, giúp giảm dao động giữa các batch. Dòng 13 là phép Soft-thresholding của Lasso: hệ số có trị tuyệt đối không vượt quá $\eta\alpha$ được đưa về đúng 0, nhờ đó mô hình tự loại bớt đặc trưng. Hệ số tự do $b$ không bị phạt ở cả bốn mô hình. Số epoch chờ $r$ bằng 5. Logistic và Softmax dùng learning rate thích ứng, còn Ridge và Lasso giữ learning rate cố định.

**Tính các thông số sau huấn luyện.** Đầu ra của mô hình chưa đủ để ra quyết định. Hệ thống cần thêm xác suất đã hiệu chỉnh, các ngưỡng và biên an toàn. Hai Random Forest được cân bằng lớp nên xác suất thô $p_0$ lệch khỏi tỷ lệ thật. Sigmoid Calibration sửa độ lệch này bằng hàm:

$$p = \frac{1}{1 + e^{A u + B}}, \qquad u = \ln\frac{p_0}{1 - p_0}$$

Hai số $A$ và $B$ được học trên tập validation. Với thời điểm hủy, mỗi lớp có một cặp $A$, $B$ riêng, sau đó ba xác suất được chia cho tổng của chúng để có tổng bằng 1. Nhãn thời điểm hủy vẫn được chọn từ xác suất thô. Các mô hình đã huấn luyện được giữ nguyên trong bước này.

```
Thuật toán 4. Tính các thông số sau huấn luyện
Đầu vào: Các mô hình đã huấn luyện, tập train và tập validation.
Đầu ra:  Bộ hiệu chỉnh; ngưỡng Thấp L, ngưỡng Cao H, ngưỡng khẩn τ;
         bảng hành động theo lá; sức chứa C và biên an toàn M.
Hiệu chỉnh xác suất
01  Học A, B cho xác suất hủy trên các đơn validation.
02  Học A, B cho từng lớp thời điểm hủy trên các đơn validation đã hủy.
Chọn ngưỡng rủi ro từ xác suất hủy p đã hiệu chỉnh
03  L ← giá trị lớn nhất sao cho các đơn có p ≤ L có tỷ lệ hủy ≤ 7%.
04  H ← giá trị nhỏ nhất sao cho các đơn có p ≥ H có tỷ lệ hủy ≥ 80%.
Chọn ngưỡng khẩn
05  Sắp xác suất khẩn của N đánh giá thực sự khẩn theo thứ tự giảm dần.
06  τ ← giá trị đứng ở vị trí ⌈0,9·N⌉.
Lập bảng hành động
07  Với mỗi lá của cây luật, tính trên train tỷ lệ hủy, tỷ lệ khách đoàn
    và tỷ lệ đơn không đặt cọc.
08  Gán hành động cho lá theo bộ quy tắc cố định.
Tính thông số dự báo phòng
09  C ← phân vị 99% số phòng có khách trên train, tính theo khách sạn.
10  Với mỗi mốc k thuộc {7, 14, 30}:
11      Lấy các đêm validation có số phòng thực tế lớn hơn dự báo.
12      M_k ← phân vị 90% của phần chênh lệch ở các đêm đó.
13  Trả về tất cả thông số.
```

Ngưỡng $\tau$ là ngưỡng lớn nhất vẫn phát hiện được ít nhất 90% đánh giá khẩn trên tập validation. Ngưỡng $L$, $H$ chỉ được đặt tại các giá trị $p$ có thật, và các đơn có cùng $p$ luôn được xếp vào cùng một mức.

### Thuật toán dự đoán cho dữ liệu mới

Khi dự đoán, hệ thống không học lại bất kỳ tham số nào. Dữ liệu mới được tính đặc trưng và biến đổi bằng đúng pipeline đã lưu, sau đó đi vào mô hình. Thuật toán 5 mô tả cách từng loại mô hình tính kết quả cho một mẫu. Ba thuật toán tiếp theo dùng kết quả đó để xử lý một lô đơn đặt phòng, dự báo phòng và xử lý một lô đánh giá.

```
Thuật toán 5. Dự đoán cho một mẫu mới
Đầu vào: Mẫu mới và pipeline đã huấn luyện.
Đầu ra:  Xác suất từng lớp hoặc giá trị dự đoán.
01  x ← kết quả của bộ biến đổi đặc trưng trong pipeline.
02  Nếu mô hình là Decision Tree:
03      Bắt đầu từ nút gốc.
04      Trong khi chưa đến lá:
05          Sang nút trái nếu x_j ≤ t, ngược lại sang nút phải.
06      Trả về xác suất từng lớp tại lá.
07  Nếu mô hình là Random Forest:
08      Lấy xác suất từng lớp của mỗi cây theo các dòng 03 đến 06.
09      Trả về trung bình cộng của B cây (Soft Voting).
10  Nếu mô hình là mô hình tuyến tính:
11      z ← x·W + b.
12      Ridge:    trả về z.
13      Lasso:    trả về min(5, max(1, z)).
14      Logistic: u ← 1 / (1 + e⁻ᶻ); xác suất hai lớp là 1 − u và u.
15      Softmax:  với mỗi lớp c, trả về e^(z_c) / tổng các e^(z_k).
```

Dòng 13 giới hạn kết quả của Lasso trong khoảng từ 1 đến 5 vì đây là số sao. Với hai Random Forest, xác suất ở dòng 09 còn đi qua Sigmoid Calibration trước khi được sử dụng.

**Xử lý một lô đơn đặt phòng.** Thuật toán 6 kết hợp ba mô hình về đơn đặt phòng để xếp thứ tự các đơn cần liên hệ.

```
Thuật toán 6. Xếp thứ tự ưu tiên cho một lô đơn đặt phòng
Đầu vào: Lô đơn sắp đến, ba mô hình về đơn, hai ngưỡng L và H,
         bảng hành động theo lá.
Đầu ra:  Danh sách đơn đã sắp xếp.
01  Tính ngày đặt, tổng số đêm và các đặc trưng khác của mỗi đơn.
02  Với mỗi đơn trong lô:
03      p ← xác suất hủy đã hiệu chỉnh.
04      q ← xác suất Sát ngày đã hiệu chỉnh, với điều kiện đơn bị hủy.
05      V ← giá mỗi đêm × số đêm.
06      Nếu đơn thuộc loại Non Refund: tiền có thể mất ← 0.
07      Ngược lại: tiền có thể mất ← p × q × V.
08      Nếu p ≥ H: mức rủi ro ← Cao.
09      Ngược lại, nếu p ≤ L: mức rủi ro ← Thấp.
10      Ngược lại: mức rủi ro ← Trung bình.
11      Tìm lá của đơn trong cây luật và tra hành động gợi ý.
12  Sắp xếp các đơn theo tiền có thể mất giảm dần.
13  Trả về danh sách kèm p, mức rủi ro, tiền có thể mất và hành động.
```

Danh sách được xếp theo tiền có thể mất, không theo xác suất hủy. Vì vậy, một đơn có xác suất hủy cao vẫn có thể đứng sau đơn khác nếu giá trị nhỏ hoặc ít có khả năng hủy sát ngày.

**Dự báo số phòng có khách.** Thuật toán 7 dùng xác suất hủy $p$ từ Thuật toán 6 và ba mô hình Ridge để dự báo cho 30 đêm tới.

```
Thuật toán 7. Dự báo phòng và tính số đơn có thể nhận thêm
Đầu vào: Lô đơn còn hiệu lực kèm p, ngày hiện tại T, ba mô hình Ridge,
         sức chứa C của từng khách sạn, biên an toàn M_k của từng mốc.
Đầu ra:  Dự báo và số đơn nhận thêm theo từng khách sạn, từng đêm.
01  Tách mỗi đơn thành các đêm lưu trú, không tính ngày trả phòng.
02  Với mỗi khách sạn và mỗi đêm d từ T + 1 đến T + 30:
03      h ← số ngày từ T đến d.
04      k ← mốc lớn nhất trong {7, 14, 30} không vượt quá h;
        nếu h < 7 thì k ← 7.
05      Đếm số đơn có đêm d đã được đặt tính đến các ngày
        T, T − 7 và T − 14.
06      Số hủy dự kiến ← tổng p của các đơn có đêm d, đã đặt tính đến
        ngày T và có ngày đến sau T.
07      Ghép các giá trị trên với tên khách sạn và đặc trưng lịch của d.
08      F ← dự báo của mô hình Ridge ở mốc k.
09      Số đơn nhận thêm ← max(0, ⌊C − F − M_k⌋).
10  Trả về bảng kết quả.
```

Kết quả của thuật toán này là gần đúng trong hai trường hợp. Thứ nhất, lô đơn hiện tại không còn các đơn đã bị hủy trước ngày $T$, nên số đơn đếm tại $T-7$ và $T-14$ có thể thấp hơn thực tế ở các ngày đó. Thứ hai, chỉ có ba mô hình cho ba mốc, nên các đêm có $h$ khác 7, 14 và 30 phải dùng mô hình của mốc $k$ gần đúng. Ví dụ, đêm cách hiện tại 10 ngày dùng mô hình 7 ngày.

**Xử lý một lô đánh giá.** Thuật toán 8 chạy ba mô hình văn bản trên cùng một lô đánh giá để thống kê cảm xúc và lọc các đánh giá cần phản hồi gấp.

```
Thuật toán 8. Xử lý một lô đánh giá của khách
Đầu vào: Lô đánh giá, ba mô hình văn bản, ngưỡng khẩn τ.
Đầu ra:  Tỷ lệ từng nhóm cảm xúc, danh sách đánh giá khẩn.
01  Với mỗi đánh giá trong lô:
02      Chuyển về chữ thường, sửa ký tự lỗi, thống nhất dạng phủ định.
03      u ← xác suất khẩn từ mô hình Logistic.
04      Cảm xúc ← lớp có xác suất lớn nhất từ mô hình Softmax.
05      Số sao ← giá trị dự đoán từ mô hình Lasso.
06  Tính tỷ lệ từng nhóm cảm xúc trên toàn bộ lô.
07  Lấy các đánh giá có u ≥ τ và sắp xếp theo u giảm dần.
08  Trả về các tỷ lệ và danh sách khẩn kèm cảm xúc, số sao.
```

Một đánh giá có được xếp vào nhóm khẩn hay không chỉ phụ thuộc vào xác suất $u$. Cảm xúc và số sao dự đoán là thông tin bổ sung để nhân viên tham khảo khi đọc nhận xét.
