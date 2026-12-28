## Thuật toán {#muc-thuat-toan}

### Huấn luyện

#### Dựng một Decision Tree

Trong @hinh-luu-do-cay, mỗi lượt xử lý một nút lấy từ ngăn xếp. Có hai thời điểm có thể giữ nút làm lá: trước khi xét các cột và sau khi đã tìm phép chia. Kết thúc xử lý một lá chỉ loại nút đó khỏi công việc còn lại.

![Điều kiện giữ lá và cách đưa hai nút con vào ngăn xếp](hinh/luu_do_cay.png){#hinh-luu-do-cay rong=16}

Nhánh quay lại ngăn xếp cho phép tiếp tục với các nút khác ngay cả khi nút vừa xét đã thuần nhất. Nút phải được đưa vào trước để nút trái được lấy ra trước. Chỉ khi ngăn xếp rỗng thì toàn bộ cây mới hoàn tất.

Trong giả mã, $n$ là số dòng ở nút, $W$ là tổng trọng số của các dòng đó và $I$ là Gini. Ký hiệu $L$ chỉ số dòng tối thiểu ở mỗi lá, $S$ chỉ số dòng tối thiểu để thử chia, $D$ là giới hạn độ sâu và $\delta$ là mức giảm tối thiểu sau khi tính tỷ trọng của nút. Nếu không giới hạn độ sâu, đặt $D=+\infty$.

```
Mã hóa lớp theo thứ tự tăng; tính trọng số từng dòng
Tạo gốc ở độ sâu 0; đưa gốc và mọi chỉ số dòng vào ngăn xếp
Trong khi ngăn xếp chưa rỗng:
  Lấy nút trên cùng; mặc định nút này là lá
  Nếu I ≤ 10⁻¹² hoặc độ sâu ≥ D: sang lượt tiếp
  Nếu n < S hoặc n < 2L: sang lượt tiếp
  Chọn các cột cần thử; g ← 0; chưa có phép chia
  Với từng cột đã chọn:
    Sắp xếp ổn định các dòng theo giá trị cột
    Xét các cặp kề a < b mà mỗi phía có ít nhất L dòng
    Nếu không có cặp hợp lệ: sang cột tiếp
    Cộng dồn trọng số từng lớp bên trái; suy ra bên phải
    G ← I − (Wtrái·Itrái + Wphải·Iphải)/W tại mỗi cặp
    Chọn cặp đầu tiên đạt G lớn nhất trong cột
    Nếu G > g + 10⁻¹²:
      t ← (a + b)/2; nếu t ngoài [a,b) thì t ← a
      Lưu cột và t; g ← G
  Nếu chưa có phép chia hoặc g·W/Wgốc < δ: sang lượt tiếp
  Cộng g·W/Wgốc vào độ quan trọng của cột đã lưu
  Tạo con trái với x ≤ t và con phải với x > t trên cột đó
  Đưa con phải rồi con trái cùng chỉ số dòng vào ngăn xếp
Chuẩn hóa độ quan trọng nếu tổng dương; trả về cây
```

Hai phép đếm trong thuật toán có vai trò khác nhau. Điều kiện kích thước lá đếm dòng, kể cả dòng lặp trong mẫu Bootstrap. Phép tính Gini dùng tổng trọng số theo lớp. Trong một cột, nếu nhiều vị trí cùng đạt mức giảm lớn nhất, thứ tự tăng của giá trị cột quyết định vị trí được chọn. Giữa các cột, ứng viên sau phải vượt ứng viên đang giữ hơn $10^{-12}$ mới thay thế được.

#### Huấn luyện Random Forest

Cây luật thử mọi cột. Với Random Forest, mỗi nút đủ điều kiện chia lại lấy một tập cột không hoàn lại. Việc lấy dòng diễn ra ở cấp cây và có hoàn lại. Vì vậy, hai cây có thể nhận số dòng bằng nhau nhưng có số dòng phân biệt và tỷ lệ lớp khác nhau.

```
Mã hóa nhãn của M dòng train theo thứ tự lớp chung
Từ hạt giống ban đầu, sinh 100 dãy số ngẫu nhiên riêng
Với mỗi dãy, thực hiện độc lập:
  Lấy M chỉ số có hoàn lại trong các chỉ số từ 0 đến M − 1
  Sinh hạt giống cho việc chọn cột trong cây
  Đếm K lớp có mặt và số dòng m_c mỗi lớp trong mẫu
  Gán trọng số M/(K·m_c) cho từng dòng thuộc lớp c
  Đặt số cột thử ở mỗi nút là max(1, ⌊0,33·d⌋) trong d cột
  Dựng Decision Tree trên mẫu với các tham số đã chọn
Thu các cây theo thứ tự các dãy đã sinh
Lấy trung bình độ quan trọng từng cột qua các cây
Lưu các cây, thứ tự lớp và cách gộp xác suất
```

Hai cấu hình đã chốt đều dùng trọng số cân bằng tính lại trên từng mẫu Bootstrap. Khi dự đoán, ứng dụng căn các cột xác suất của mỗi cây theo thứ tự lớp chung, điền 0 cho lớp vắng mặt. Với Hard Voting, chỉ lớp có xác suất cao nhất tại lá nhận một phiếu. Với Soft Voting, giữ cả dãy xác suất. Cả hai cách đều chia tổng theo từng lớp cho số cây. Khi cần chọn một lớp mà có nhiều cực đại bằng nhau, lấy lớp đầu tiên trong thứ tự đang dùng.

#### Mini-batch Gradient Descent với Momentum

@hinh-luu-do-gd phân biệt vòng lặp cập nhật theo batch và vòng lặp kiểm tra theo epoch. Một lần cập nhật sử dụng các dòng trong batch hiện tại. Quyết định giảm learning rate hoặc dừng lại dựa vào hàm mục tiêu tính sau khi đã duyệt hết các batch.

![Cập nhật tham số theo batch và kiểm tra điều kiện dừng sau mỗi epoch](hinh/luu_do_gd.png){#hinh-luu-do-gd rong=16}

Khi đi theo nhánh giảm learning rate, thuật toán đặt lại bộ đếm số epoch chưa cải thiện và tiếp tục từ bộ tham số hiện tại. Các biến Momentum vẫn giữ giá trị đã tích lũy. Khi đi theo nhánh dừng, cần phân biệt dừng bình thường với phân kỳ để biết bộ tham số nào được trả về.

Giả mã mô tả các cấu hình đã chốt, đều tắt early stopping. Với Ridge và Lasso, nhãn được trừ trung bình rồi chia cho độ lệch chuẩn trên tập train, dùng mẫu số 1 nếu độ lệch chuẩn bằng 0. Với Softmax, nhãn là véc-tơ One-hot và trọng số dòng $s$ tỷ lệ nghịch với số mẫu của lớp, theo cùng công thức cân bằng như trên nhưng tính trên toàn tập train. Các mô hình còn lại dùng $s=1$.

```
Chuẩn bị X, Y, s; đặt W, b, hai vận tốc và bộ đếm r bằng 0
Jmin ← +∞; lưu bản sao ban đầu; η ← learning rate ban đầu
Chọn đầu ra P và hàm mục tiêu J theo mô hình, Z = XW + b:
  Ridge:    P = Z;          J = MSE/2 + α·‖W‖²/2
  Lasso:    P = Z;          J = MSE/2 + α·‖W‖₁
  Logistic: P = Sigmoid(Z); J = Cross-entropy nhị phân + α·‖W‖²/2
  Softmax:  P = Softmax(Z); J = Cross-entropy đa lớp + α·‖W‖_F²/2
Lặp tối đa số epoch quy định:
  Dùng cùng một hoán vị để duyệt X, Y, s của tập train
  Với từng batch có tối đa 256 dòng:
    Tính P; E ← s·(P − Y) theo dòng; m ← tổng s của batch
    G ← XᵀE/m; H ← tổng E theo các dòng chia m
    Nếu không phải Lasso: G ← G + αW
    V ← 0,9V − ηG; v ← 0,9v − ηH
    W ← W + V; b ← b + v
    Nếu là Lasso: W ← sign(W)·max(|W| − ηα, 0)
  Tính lại J trên toàn tập train
  Nếu J không hữu hạn hoặc J > 10¹²: phục hồi bản lưu; dừng
  Nếu J < Jmin − tol: lưu W, b; Jmin ← J; r ← 0
  Ngược lại: r ← r + 1
  Nếu r ≥ 5:
    Nếu lịch adaptive và η/5 > 10⁻⁶: η ← η/5; r ← 0
    Ngược lại: dừng, giữ W và b hiện tại
Với Ridge và Lasso, đổi hệ số về đơn vị gốc của nhãn
Trả về W và b
```

Trong vòng lặp theo batch, $X,Y,s$ chỉ phần tương ứng của batch. Cross-entropy lấy trung bình theo trọng số dòng. Với Softmax, $W$ là ma trận trọng số và $\|W\|_F^2$ ký hiệu chuẩn Frobenius bình phương (tổng bình phương mọi phần tử của $W$). Soft-thresholding của Lasso tác động lên từng phần tử của $W$ sau bước Momentum, không tác động lên hệ số chặn hay vận tốc. Với độ lệch chuẩn $\sigma$ và trung bình $\mu$ đã dùng cho nhãn, bước đổi đơn vị trả về $\sigma W$ và $\sigma b+\mu$.

Khi hết số epoch hoặc dừng vì không còn cải thiện đủ lớn, các cấu hình này giữ hệ số của epoch cuối. Chẳng hạn, Logistic ghi nhận lần cải thiện đủ lớn cuối cùng ở epoch 63 nhưng giữ hệ số ở epoch 103. Dùng bản lưu của epoch 63 để tính lại ví dụ sẽ không tái hiện đúng mô hình đã chốt.

#### Hiệu chỉnh và chọn ngưỡng

Nhóm giữ cố định các mô hình đã học trên tập train. Với hai Random Forest dùng trọng số cân bằng, nhóm dùng Sigmoid Calibration của scikit-learn trên tập validation tương ứng. Mô hình thời điểm hủy chỉ xét các đơn đã hủy. Các ngưỡng khẩn, ngưỡng rủi ro và biên an toàn cũng được xác định trên tập validation của từng bài toán.

```
Giữ cố định hai Random Forest; học Sigmoid Calibration
Với thời điểm: giữ nhãn thô; chuẩn hóa ba đầu ra Sigmoid
p ← xác suất hủy đã hiệu chỉnh trên validation
Sắp p tăng dần; tính tỷ lệ hủy lũy kế
  Ngưỡng Thấp ← p lớn nhất ở cuối nhóm có tỷ lệ ≤ 7%
Sắp p giảm dần; tính precision lũy kế của lớp hủy
  Ngưỡng Cao ← p nhỏ nhất ở cuối nhóm có precision ≥ 80%
Nếu không có nhóm đạt yêu cầu: để trống ngưỡng tương ứng
Sắp giảm xác suất Logistic của N đánh giá thật sự khẩn
Ngưỡng khẩn ← giá trị thứ ⌈0,9N⌉ nếu N > 0, nếu không lấy 1
Gán mức và hành động theo thống kê từng lá trên train
Với mỗi mốc Ridge:
  Sức chứa ← phân vị 99% số phòng có khách theo khách sạn trên train
  Tính thực tế trừ dự báo trên validation; chỉ giữ hiệu dương
  Biên ← phân vị 90% các hiệu đã giữ, hoặc 0 nếu không có
Lưu mô hình và các thông tin dùng khi suy luận
```

Một nhóm gồm các dòng có xác suất bằng nhau. Chỉ xét cuối nhóm để phép so sánh có dấu bằng khi suy luận chọn đúng toàn bộ những dòng đã dùng để tính tỷ lệ lũy kế. Với ngưỡng khẩn, vị trí được đếm từ 1 và chỉ đếm trong các đánh giá thật sự khẩn. Nếu nhiều đánh giá bằng điểm tại ngưỡng, ứng dụng giữ tất cả nên recall có thể vượt mức yêu cầu.

### Suy luận

#### Xử lý một lô đơn đặt phòng

@hinh-suy-luan-don cho thấy các kết quả cần ghép trên cùng một đơn. Xác suất hủy quyết định mức rủi ro, xác suất thời điểm tham gia tính tiền, còn mã lá dùng để tra hành động.

![Từ lô đơn đặt phòng đến danh sách ưu tiên và dữ liệu dự báo đêm](hinh/suy_luan_don.png){#hinh-suy-luan-don rong=16}

Tại điểm ghép, mỗi đơn vẫn giữ cả ba xác suất thời điểm có điều kiện. Chỉ xác suất Sát ngày đi vào phép nhân tính tiền có thể mất. Không cần chọn một nhãn thời điểm để thực hiện phép nhân này.

```
Đọc lô đơn; tạo cột dẫn xuất và chọn đặc trưng dùng lúc đặt
Chạy từng pipeline trên cùng lô, giữ đúng thứ tự dòng
Với mỗi đơn:
  p ← xác suất hủy sau hiệu chỉnh
  Lấy ba xác suất thời điểm sau hiệu chỉnh; q ← cột Sát ngày
  V ← giá trung bình mỗi đêm × số đêm; xác suất sát ngày ← pq
  Nếu Non Refund: kỳ vọng ← V; tiền có thể mất ← 0
  Ngược lại: kỳ vọng ← (1 − p)V; tiền có thể mất ← pqV
  Nếu p ≥ ngưỡng Cao: mức ← Cao
  Nếu không, xét p ≤ ngưỡng Thấp: đúng thì Thấp, sai thì Trung bình
  Tra hành động theo mã lá của Decision Tree
Sắp giảm theo tiền có thể mất; giữ toàn bộ lô để dự báo
Hiển thị các đơn có ngày đến sau ngày đang xét
```

Trường hợp đặt cọc không hoàn lại (Non Refund) áp dụng giả định khách sạn giữ được toàn bộ giá trị đơn. Điều kiện này thay đổi hai khoản tiền, còn xác suất hủy vẫn được lưu để tổng hợp theo đêm. Việc lọc theo ngày đến chỉ áp dụng cho danh sách đơn sắp đến trên giao diện.

#### Dự báo 30 đêm tiếp theo

Gọi $T$ là ngày người dùng chọn. Đơn đã nhận phòng trước hoặc trong ngày $T$ vẫn có thể chiếm phòng ở đêm sau. Vì vậy, thuật toán tách đêm từ cả lô đã tính xác suất rồi mới xét điều kiện ngày đến khi cộng xác suất hủy.

```
Bỏ đơn có số đêm ≤ 0 khi tách đêm
Tách các đêm lưu trú, tính cả ngày đến và loại ngày trả phòng
Với mỗi khách sạn của lô và mỗi h từ 1 đến 30:
  d ← T + h ngày; lấy các dòng của khách sạn có đêm d
  Với j trong {0, 7, 14}:
    H_j ← số dòng có ngày đặt ≤ T − j ngày
  A ← tổng p của dòng có ngày đặt ≤ T và ngày đến > T
  Điền 0 cho tổng và số đếm thiếu; thêm đặc trưng lịch của d
  k ← mốc lớn nhất trong {7, 14, 30} không vượt h
  Nếu không có mốc phù hợp: k ← 7
  Gán H_0, H_7, H_14 vào các cột giữ phòng k, k+7, k+14
  Gán A vào cột tổng xác suất hủy của mốc k
  F ← dự báo Ridge tương ứng; B ← biên của mốc k
  C ← sức chứa khách sạn từ thông tin của mốc 7
  Còn lại ← C − F; nhận thêm ← max(0, ⌊C − F − B⌋)
Trả bảng theo khách sạn và đêm
```

Ba lần đếm đều lấy ngày $T$ làm gốc. Nếu $h$ khác $k$, ngày đếm không trùng với mốc lịch sử $d-k$ dùng khi huấn luyện. Ngoài ra, lô hiện tại không có các đơn từng giữ phòng rồi hủy trước ngày $T$. Vì thế hai số đếm lùi một tuần và hai tuần chỉ xấp xỉ số đơn từng có ở các ngày đó.

#### Xử lý một lô đánh giá

Trong @hinh-suy-luan-nhan-xet, cả ba mô hình cùng nhận văn bản đã chuẩn hóa. Mỗi pipeline dùng bộ biến đổi lưu cùng mô hình, riêng Lasso ghép thêm các thống kê từ điển trước khi nhân hệ số.

![Ba kết quả cho mỗi đánh giá và cách lập danh sách cần phản hồi gấp](hinh/suy_luan_nhan_xet.png){#hinh-suy-luan-nhan-xet rong=16}

Nhánh tổng hợp cảm xúc dùng toàn bộ lô. Nhánh lập danh sách phản hồi mới lọc theo xác suất khẩn. Nếu lọc ngay sau khi chạy Logistic, tỷ lệ cảm xúc sẽ chỉ mô tả những đánh giá cần phản hồi gấp.

```
Đọc cột Review; thay ô thiếu bằng chuỗi rỗng
Đổi sang chữ thường, chuẩn hóa phủ định, xử lý ký tự lỗi
Loại khoảng trắng ở hai đầu; giữ chỉ số từng dòng
Với toàn bộ văn bản đã chuẩn hóa:
  p ← xác suất lớp khẩn từ Logistic
  Cảm xúc ← lớp đầu tiên đạt xác suất lớn nhất từ Softmax
  Sao ← dự đoán Lasso giới hạn trong đoạn [1, 5]
Ghép p, tên cảm xúc và số sao với dòng gốc
Tính tỷ lệ từng lớp cảm xúc trên toàn lô
Giữ các dòng có p ≥ ngưỡng khẩn; sắp giảm theo p
Hiển thị số đánh giá, tỷ lệ cảm xúc, số và danh sách cần xử lý
```
