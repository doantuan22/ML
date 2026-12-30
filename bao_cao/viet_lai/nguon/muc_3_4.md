## Thuật toán (Algorithm)

### Thuật toán huấn luyện

```
Thuật toán 1. Dựng Decision Tree
Đầu vào: X, y; tiêu chí I; giới hạn độ sâu, số mẫu và độ giảm.
Đầu ra: Cây lưu phép chia và tổng trọng số từng lớp tại mỗi nút.
01  Gán trọng số mẫu, tạo nút gốc và đưa vào ngăn xếp.
02  Khi ngăn xếp còn phần tử:
03    Lấy nút S trên cùng; đọc độ sâu, số mẫu và I(S).
04    Nếu S thuần, đạt độ sâu tối đa hoặc thiếu mẫu: xét nút kế tiếp.
05    Xét mọi cột hoặc chọn ngẫu nhiên một tập cột.
06    Với mỗi cột, sắp tăng các giá trị tại S.
07      Xét điểm giữa hai giá trị kề khác nhau, đủ mẫu mỗi phía.
08      Gọi L, R là hai nhánh; w là tổng trọng số tại một nút.
09      G ← I(S) − [w(L)I(L) + w(R)I(R)] / w(S).
10    Chọn cột j và ngưỡng t cho G dương lớn nhất.
11    Nếu không có hoặc G·w(S)/w(gốc) dưới giới hạn: xét nút kế tiếp.
12    Lưu (j,t); tách trái khi xⱼ ≤ t, phải khi xⱼ > t.
13    Đưa nút phải rồi nút trái vào ngăn xếp.
14  Trả về cây.
```

Một nút chỉ được chia khi đủ số mẫu tối thiểu cho nút và cho cả hai lá con. Cây luật dùng Gini và trọng số mẫu bằng nhau, nên tỷ lệ hủy tại lá chính là tỷ lệ đơn hủy quan sát được trên tập train.

```
Thuật toán 2. Huấn luyện Random Forest
Đầu vào: X có n dòng và d cột, nhãn y, cấu hình cây, số cây B.
Đầu ra: B cây và thứ tự lớp dùng chung.
01  Mã hóa các lớp thành chỉ số và tạo B hạt giống độc lập.
02  Với mỗi hạt giống, thực hiện song song:
03    Lấy mẫu Bootstrap gồm n dòng có hoàn lại từ (X,y).
04    Đếm số lớp K và số mẫu nᶜ của từng lớp c trong mẫu này.
05    Gán cho mỗi mẫu thuộc lớp c trọng số n/(K·nᶜ).
06    Đặt số cột xét tại mỗi nút là max(1, ⌊0,33d⌋).
07    Dựng cây theo thuật toán 1, chọn lại cột ở mỗi nút.
08  Tập hợp B cây; lấy trung bình độ quan trọng của từng cột.
09  Trả về mô hình Random Forest.
```

Mô hình xác suất hủy dùng Entropy, còn mô hình thời điểm hủy dùng Gini. Khi dự đoán, Soft Voting lấy trung bình xác suất của từng lớp trên các cây, tính bằng 0 nếu cây không có lớp đó.

Với thuật toán 3, @bang-tuyen-tinh nêu cách tính đầu ra và đạo hàm theo $z=XW+b$ cho từng mẫu trước khi nhân trọng số. Ký hiệu $p$ là xác suất dự đoán, $Y$ là nhãn dạng One-hot Encoding.

Bảng: Các thành phần của hàm mục tiêu và đạo hàm theo z {#bang-tuyen-tinh cot=2.7,2.6,4,3,3.7}
| Mô hình | Đầu ra | Hàm mất mát | Đạo hàm | Regularization |
|---|---|---|---|---|
| Ridge | $z$ | $\frac{1}{2}(z-y)^2$ | $z-y$ | L2: $\frac{\alpha}{2}\sum_j w_j^2$ |
| Lasso | $z$ | $\frac{1}{2}(z-y)^2$ | $z-y$ | L1: $\alpha\sum_j \lvert w_j\rvert$ |
| Logistic | Sigmoid | Cross-entropy nhị phân | $p-y$ | L2: $\frac{\alpha}{2}\sum_j w_j^2$ |
| Softmax | Softmax | Cross-entropy đa lớp | $p-Y$ | L2: $\frac{\alpha}{2}\sum_{j,c} W_{jc}^2$ |

```
Thuật toán 3. Mini-batch Gradient Descent với Momentum
Đầu vào: X, y; learning rate η, Momentum μ, α, cỡ batch, số epoch,
         mức cải thiện tối thiểu ε và số epoch chờ r.
Đầu ra: Hệ số W và hệ số tự do b.
01  Chuẩn hóa y cho Ridge, Lasso; mã hóa nhãn cho phân loại.
02  Gán trọng số s theo lớp cho Softmax, còn lại đặt s = 1.
03  Đặt θ = (W,b) ← 0, θ* ← θ, vận tốc v ← 0, J* ← ∞, bộ đếm a ← 0.
04  Với mỗi epoch, xáo trộn mẫu rồi chia thành các batch.
05    Với mỗi batch (X,y,s), tính z ← XW + b và đầu ra.
06      E ← đạo hàm theo z nhân s theo dòng; m ← tổng s.
07      g ← (XᵀE/m, tổng các dòng E/m).
08      Nếu dùng L2, cộng αW vào thành phần của W trong g.
09      v ← μv − ηg; θ ← θ + v.
10      Với Lasso, thay từng w bằng dấu(w)·max(0, |w| − ηα).
11    J ← mất mát trung bình có trọng số trên train + phần phạt.
12    Nếu J không hữu hạn hoặc J > 10¹², đặt θ ← θ* và dừng.
13    Nếu J < J* − ε, đặt θ* ← θ, J* ← J, a ← 0; nếu không, tăng a.
14    Khi a ≥ r:
15      Nếu η thích ứng và η/5 > 10⁻⁶, đặt η ← η/5 và a ← 0.
16      Nếu không, dừng.
17  Với Ridge và Lasso, đổi W, b về đơn vị gốc của nhãn.
18  Trả về W, b.
```

Soft-thresholding ở dòng 10 đưa các hệ số có trị tuyệt đối không vượt quá $\eta\alpha$ về 0. Cả bốn mô hình đều không phạt hệ số tự do.

```
Thuật toán 4. Hiệu chỉnh xác suất và chọn ngưỡng
Đầu vào: Hai Random Forest, Logistic và các tập validation tương ứng.
Đầu ra: Hai bộ hiệu chỉnh, ngưỡng Thấp, Cao và ngưỡng khẩn.
01  Giữ cố định các mô hình đã huấn luyện.
02  Học Sigmoid Calibration cho xác suất hủy trên các đơn.
03  Chỉ dùng đơn đã hủy để hiệu chỉnh từng lớp thời điểm hủy.
04  Chuẩn hóa ba xác suất thời điểm để tổng bằng 1.
05  Gọi p là xác suất hủy đã hiệu chỉnh; nhóm các đơn bằng p.
06  Duyệt các nhóm theo p tăng dần, tính tỷ lệ hủy tích lũy.
07  Lấy p lớn nhất có tỷ lệ tích lũy ≤ 7% làm ngưỡng Thấp.
08  Duyệt lại theo p giảm dần, tính tỷ lệ hủy tích lũy.
09  Lấy p nhỏ nhất có tỷ lệ tích lũy ≥ 80% làm ngưỡng Cao.
10  Để trống ngưỡng nào không có nhóm thỏa điều kiện.
11  Sắp giảm xác suất Logistic của N đánh giá thực sự khẩn.
12  Lấy giá trị thứ ⌈0,9N⌉ làm ngưỡng khẩn; nếu N = 0, dùng 1.
13  Trả về các bộ hiệu chỉnh và ngưỡng.
```

Xét trọn nhóm đơn có cùng xác suất giúp tỷ lệ hủy khi áp dụng ngưỡng khớp với tỷ lệ đã tính. Với thời điểm hủy, mô hình vẫn chọn nhãn từ xác suất thô và dùng xác suất đã hiệu chỉnh để tính tiền.

### Thuật toán dự đoán cho dữ liệu mới

```
Thuật toán 5. Xử lý một lô đơn đặt phòng
Đầu vào: Lô đơn, ba pipeline, ngưỡng L và H, bảng hành động theo lá.
Đầu ra: Danh sách đơn theo thứ tự ưu tiên.
01  Tính ngày đặt, ngày đến và số đêm; chọn các cột đầu vào.
02  Với mỗi đơn, áp dụng bộ biến đổi của từng pipeline.
03    p ← xác suất hủy đã hiệu chỉnh.
04    Q ← ba xác suất thời điểm đã hiệu chỉnh với điều kiện hủy.
05    q ← thành phần Sát ngày của Q; V ← giá mỗi đêm × số đêm.
06    Doanh thu kỳ vọng ← (1 − p)V; tiền có thể mất ← p·q·V.
07    Nếu Non Refund, thay hai giá trị trên lần lượt bằng V và 0.
08    Mức rủi ro ← Cao nếu p ≥ H, Thấp nếu p ≤ L, còn lại Trung bình.
09    Đi theo cây luật đến lá và tra hành động của lá.
10    Ghi p, Q, p·q, V, doanh thu, tiền có thể mất, mức rủi ro và hành động.
11  Trả về danh sách sắp giảm theo tiền có thể mất.
```

Một đơn có xác suất hủy cao vẫn có thể xếp sau đơn ít rủi ro hơn nếu giá trị đơn nhỏ hoặc khả năng hủy sát ngày thấp.

```
Thuật toán 6. Dự báo số phòng có khách cho các đêm tới
Đầu vào: Lô đơn còn hiệu lực đã tính p, hôm nay T, ba pipeline Ridge,
         sức chứa C theo khách sạn và biên an toàn M theo mốc.
Đầu ra: Dự báo phòng và số đơn có thể nhận thêm theo khách sạn, đêm.
01  Tách mỗi đơn có số đêm dương thành từng đêm lưu trú.
02  Với mỗi khách sạn và mỗi đêm d từ T + 1 đến T + 30:
03    Chọn các đơn có đêm d tại khách sạn đó.
04    Với u ∈ {0, 7, 14}, đếm Aᵤ đơn có ngày đặt ≤ T − u.
05    S ← tổng p của các đơn có ngày đặt ≤ T và ngày đến > T.
06    Đặt các số đếm và tổng rỗng bằng 0; h ← d − T.
07    k ← mốc lớn nhất trong {7, 14, 30} không vượt h; nếu h < 7, k ← 7.
08    Gán ba số đếm vào các cột ứng với k, k + 7 và k + 14.
09    Ghép S, khách sạn và đặc trưng lịch của d vào dòng dữ liệu.
10    F ← dự báo từ pipeline Ridge ở mốc k.
11    Phòng trống ← C − F; số đơn nhận thêm ← max(0, ⌊C − F − Mₖ⌋).
12  Trả về bảng theo khách sạn và đêm.
```

Các số đếm ở hai mốc quá khứ chỉ là xấp xỉ vì lô hiện tại không còn các đơn đã hủy sau những mốc đó. Với đêm cách hôm nay dưới 7 ngày, ứng dụng dùng mô hình 7 ngày vì đây là mốc gần nhất.

```
Thuật toán 7. Xử lý một lô đánh giá
Đầu vào: Nội dung đánh giá, ba pipeline văn bản và ngưỡng khẩn τ.
Đầu ra: Tỷ lệ từng nhóm cảm xúc và danh sách cần phản hồi gấp.
01  Chuẩn hóa chữ, ký tự lỗi và các dạng phủ định.
02  Với mỗi đánh giá, tạo đặc trưng theo từng pipeline đã lưu.
03    u ← xác suất khẩn từ Logistic.
04    c ← lớp có xác suất Softmax lớn nhất.
05    a ← dự đoán từ Lasso; số sao ← min(5, max(1, a)).
06    Ghép u, c và số sao với dòng đánh giá gốc.
07  Giữ các dòng có u ≥ τ và sắp giảm theo u.
08  Tính tỷ lệ từng lớp cảm xúc trên toàn bộ lô.
09  Trả về các tỷ lệ và danh sách đã sắp xếp.
```

Cờ khẩn phụ thuộc vào xác suất Logistic, không phụ thuộc vào số sao dự đoán. Nhân viên có thể đọc nguyên văn nhận xét khi xem danh sách cần phản hồi.
