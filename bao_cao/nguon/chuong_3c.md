### Khung huấn luyện chung của bốn thuật toán tuyến tính {#muc-gd-chung}

Ridge Regression [5], Lasso Regression [6], Logistic Regression và Softmax Regression [7] đều tính một tổng có trọng số của các đặc trưng. Nhóm tự cài đặt phần học của cả bốn bằng NumPy và dùng scikit-learn cho tiền xử lý, ghép pipeline và tính chỉ số. Vì chung một vòng lặp Mini-batch Gradient Descent, phần này mô tả vòng lặp đó một lần. Các mục sau chỉ nêu điểm riêng của từng mô hình.

#### Vòng lặp huấn luyện

1. **Chuẩn bị nhãn.** Ridge và Lasso chuẩn hóa nhãn bằng trung bình $\mu_y$ và độ lệch chuẩn $\sigma_y$ của tập train. Logistic dùng nhãn 0 và 1. Softmax đổi nhãn thành ba cột chỉ thị, mỗi cột ứng với một lớp.
2. **Khởi tạo.** Mọi hệ số, hệ số chặn và vận tốc bắt đầu từ 0.
3. **Chia batch.** Đầu mỗi epoch, nhóm xáo trộn tập train rồi chia thành các batch 256 mẫu. Với 807 dòng của bảng theo đêm, mỗi epoch có 4 batch và batch cuối có 39 dòng. Với 105.000 đánh giá, mỗi epoch có 411 batch và batch cuối có 40 đánh giá. Gradient luôn chia cho số mẫu hoặc tổng trọng số thực có trong batch.
4. **Cập nhật.** Sau mỗi batch, vận tốc mới bằng 0,9 lần vận tốc cũ trừ đi learning rate nhân gradient, rồi được cộng vào hệ số. Vận tốc không bị đặt lại khi sang epoch mới hay khi learning rate giảm.
5. **Soft-thresholding.** Chỉ Lasso dùng bước này sau mỗi lần cập nhật. Logistic và Softmax cũng hỗ trợ L1, nhưng cấu hình được chọn chỉ dùng L2. Hệ số chặn không bị phạt trong cả bốn thuật toán.
6. **Theo dõi hàm mục tiêu.** Cuối mỗi epoch, nhóm tính hàm mục tiêu trên toàn tập train. Một epoch được coi là có cải thiện khi hàm mục tiêu thấp hơn giá trị tốt nhất trước đó một lượng lớn hơn ngưỡng dừng.
7. **Giảm learning rate hoặc dừng.** Sau 5 epoch liên tiếp không cải thiện, lịch cố định dừng huấn luyện. Lịch thích ứng chia learning rate cho 5 rồi chạy tiếp, và chỉ dừng khi giá trị mới không còn lớn hơn $10^{-6}$.

Nhóm không bật Early stopping trên dữ liệu dành riêng, nên mô hình giữ hệ số của epoch cuối. Với Ridge và Lasso, bước cuối cùng là nhân hệ số với $\sigma_y$ và cộng $\mu_y$ vào hệ số chặn để dự đoán theo đơn vị phòng hoặc sao. Lưu đồ và giả mã của vòng lặp nằm ở @muc-thuat-toan.

#### Điểm khác nhau giữa bốn thuật toán

@bang-khac-biet-tuyen-tinh ghi những lựa chọn tạo nên sự khác nhau giữa các mô hình. Trong bảng, $\alpha$ là mức phạt và $\eta$ là learning rate ban đầu.

Bảng: Những điểm khác nhau giữa bốn thuật toán tuyến tính {#bang-khac-biet-tuyen-tinh cot=2.5,2.8,3.2,2.9,2.5,2.1}
| Thuật toán | Đầu ra | Hàm mất mát | Regularization | Learning rate | Ngưỡng dừng |
|---|---|---|---|---|---|
| Ridge Regression | Số phòng | Bình phương sai số trên nhãn chuẩn hóa | L2, $\alpha=0{,}03$ (mốc 7, 14) hoặc $0{,}1$ (mốc 30) | Cố định, $\eta=0{,}01$ | $10^{-5}$ |
| Logistic Regression | Xác suất khẩn | Cross-entropy hai lớp, không trọng số lớp | L2, $\alpha=10^{-5}$ | Thích ứng, $\eta=0{,}5$ | $10^{-4}$ |
| Softmax Regression | Xác suất của ba lớp | Cross-entropy ba lớp, có trọng số lớp | L2, $\alpha=10^{-5}$ | Thích ứng, $\eta=0{,}5$ | $10^{-4}$ |
| Lasso Regression | Số sao, cắt về từ 1 đến 5 | Bình phương sai số trên nhãn chuẩn hóa | L1, $\alpha=10^{-6}$ | Cố định, $\eta=0{,}1$ | $10^{-3}$ |

@hinh-duong-cong minh họa quá trình huấn luyện bốn mô hình. Do mỗi khung sử dụng thang đo riêng, khi đối chiếu các khung, chỉ nên so sánh hình dạng của các đường biểu diễn, không so sánh độ cao. Vạch đứt đánh dấu vòng huấn luyện (epoch) mà tốc độ học giảm, còn vạch liền đánh dấu vòng huấn luyện cuối cùng.

Ridge ở mốc 7 ngày và Lasso giữ nguyên learning rate, nên hai khung này không có vạch đứt. Logistic và Softmax cùng giảm learning rate 8 lần. Các vạch đứt xuất hiện từ khoảng giữa quá trình học, khi hàm mục tiêu gần như đi ngang. Những lần giảm này chỉ hạ hàm mục tiêu thêm rất ít.

![Hàm mục tiêu theo epoch và các lần giảm learning rate của bốn mô hình tuyến tính](hinh/duong_cong_huan_luyen.png){#hinh-duong-cong rong=16}

### Dự báo số phòng có khách với Ridge Regression {#muc-ridge}

#### Bài toán và dữ liệu vào

Mỗi mẫu là một khách sạn trong một đêm, và nhãn là số phòng thực tế có khách đêm đó. Nhóm huấn luyện ba mô hình riêng cho ba thời điểm dự báo: trước đêm cần dự báo 7, 14 và 30 ngày. Càng gần ngày đến, số phòng đang giữ càng sát kết quả cuối cùng, nên nhóm để mỗi thời điểm có bộ hệ số riêng.

Tập train có 807 dòng thuộc các đêm trước 01/09/2016. Tập validation có 362 dòng, gồm 181 đêm từ 01/09/2016 đến 28/02/2017 tại hai khách sạn. Nhóm dựng bảng này từ dữ liệu gốc chưa bỏ dòng trùng, tách mỗi đơn thành từng đêm lưu trú, rồi loại 21 đêm bất thường của City Hotel. @bang-bang-dem-ridge liệt kê 22 cột của bảng.

Bảng: Các cột của bảng theo đêm {#bang-bang-dem-ridge cot=4,1.5,10.5}
| Nhóm cột | Số cột | Nội dung |
|---|---:|---|
| Khóa | 2 | Khách sạn và đêm |
| Nhãn | 1 | Số phòng có khách |
| Số phòng đang giữ | 7 | Tại các mốc 7, 14, 21, 28, 30, 37 và 44 ngày trước đêm cần dự báo |
| Số hủy dự kiến | 7 | Tại cùng bảy mốc trên |
| Lịch | 4 | Thứ trong tuần, cuối tuần hay không, tháng, năm |
| Chia tập | 1 | Train, validation hoặc test |
| Tổng | 22 | |

#### Đếm đơn tại một mốc

Khi dự báo đêm $d$ trước $k$ ngày, mô hình chỉ được biết những gì đã xảy ra đến ngày $t=d-k$. Hai đại lượng quan trọng nhất được đếm như sau:

- **Số phòng đang giữ tại mốc $k$ ngày** gồm các đơn có đêm lưu trú $d$ và được đặt không muộn hơn ngày $t$. Đơn đã hủy trước ngày $t$ bị loại. Đơn hủy đúng ngày $t$ vẫn được đếm, vì phép so sánh chỉ loại ngày hủy nhỏ hơn $t$. Đơn mà khách không đến nhận phòng cũng được đếm, vì khách chưa từng báo hủy.
- **Số hủy dự kiến tại mốc $k$ ngày** là tổng xác suất hủy đã hiệu chỉnh của các đơn trên, chỉ tính những đơn có ngày đến sau ngày $t$. Khách đã nhận phòng thì không còn hủy được nữa.

@hinh-moc-thoi-gian áp dụng hai quy tắc cho năm đơn giả định, với đêm cần dự báo là 10/07/2016 và $k=7$. Đơn 2 hủy trước mốc nên không được đếm, còn đơn 3 hủy đúng ngày mốc nên vẫn được đếm. Đơn 4 đã nhận phòng nên chỉ góp vào số phòng đang giữ. Đơn 5 đặt sau mốc nên mô hình chưa thể biết.

![Cách đếm số phòng đang giữ và số hủy dự kiến tại mốc 7 ngày](hinh/moc_thoi_gian.png){#hinh-moc-thoi-gian rong=16}

Kết quả của ví dụ là 3 phòng đang giữ và 0,85 lượt hủy dự kiến. Các xác suất trong hình chỉ dùng để minh họa cách cộng, không lấy từ dữ liệu.

#### Tiền xử lý đặc trưng

Mỗi mô hình dùng 9 cột của bảng theo đêm: số phòng đang giữ ở ba mốc cách nhau một tuần, số hủy dự kiến tại mốc dự báo và năm cột về khách sạn và lịch. Chẳng hạn, mô hình ở mốc 7 ngày dùng số phòng đang giữ tại các mốc 7, 14 và 21 ngày. Ba giá trị liên tiếp cho biết lượng đặt phòng đang tăng nhanh hay chậm. Mô hình ở mốc 14 dùng các mốc 14, 21, 28 và mô hình ở mốc 30 dùng các mốc 30, 37, 44.

Bảng: Từ 9 cột đầu vào thành 27 đặc trưng của mô hình Ridge Regression {#bang-dac-trung-ridge cot=5.5,1.8,6.5,2.2}
| Nhóm | Cột vào | Phép biến đổi | Đặc trưng ra |
|---|---:|---|---:|
| Số phòng đang giữ ở ba mốc, số hủy dự kiến, cuối tuần, năm | 6 | Trừ trung bình, chia độ lệch chuẩn của tập train | 6 |
| Khách sạn | 1 | One-hot Encoding | 2 |
| Thứ trong tuần | 1 | One-hot Encoding | 7 |
| Tháng | 1 | One-hot Encoding | 12 |
| Tổng | 9 | | 27 |

@bang-dac-trung-ridge cho thấy 6 cột số được chuẩn hóa, còn ba cột phân loại tạo thành 21 cột chỉ thị. Nếu không chuẩn hóa, cùng một mức phạt L2 sẽ tác động rất khác nhau lên số phòng, vốn có độ lệch chuẩn khoảng 58 đến 65, và lên cột cuối tuần chỉ nhận 0 hoặc 1.

#### Cấu trúc mô hình và quá trình học

Mỗi mô hình có 27 hệ số và một hệ số chặn. Gọi $m$ là số mẫu và $\tilde y_i$ là nhãn đã chuẩn hóa. Hàm mục tiêu và gradient là:

$$J=\frac{1}{2m}\sum_{i=1}^{m}\left(\mathbf{w}^\top x_i+b-\tilde y_i\right)^2+\frac{\alpha}{2}\|\mathbf{w}\|_2^2$$

$$\nabla_{\mathbf{w}} J=\frac{1}{m}\sum_{i=1}^{m} e_i x_i+\alpha \mathbf{w}, \qquad \frac{\partial J}{\partial b}=\frac{1}{m}\sum_{i=1}^{m} e_i$$

Ở đây $e_i=\mathbf{w}^\top x_i+b-\tilde y_i$ là sai số trên thang chuẩn hóa. Trên tập train, số phòng có khách có trung bình 153,5143 và độ lệch chuẩn 52,6666. Hai giá trị này dùng để đổi hệ số về đơn vị phòng sau khi học.

Hai mô hình ở mốc 7 và 14 ngày cùng dừng ở epoch 93, còn mô hình ở mốc 30 ngày dừng ở epoch 43. Từ epoch đầu đến epoch cuối, hàm mục tiêu giảm từ 0,2632 xuống 0,0310 ở mốc 7, từ 0,2703 xuống 0,0449 ở mốc 14 và từ 0,2976 xuống 0,0913 ở mốc 30. Dự báo càng xa thì giá trị cuối càng cao. Một phần chênh lệch ở mốc 30 đến từ mức phạt lớn hơn.

#### Lựa chọn siêu tham số

Nhóm thử 6 cấu hình cho mỗi mốc 7 và 14 ngày, 5 cấu hình cho mốc 30 ngày, và chọn theo MAE validation. Mỗi dòng của @bang-cau-hinh-ridge chỉ đổi một tham số so với cấu hình được chọn. Mô hình dummy luôn dự đoán trung bình của tập train và có MAE validation 40,4178 phòng ở cả ba mốc.

Bảng: MAE của các cấu hình Ridge Regression đã thử, tính bằng phòng {#bang-cau-hinh-ridge cot=2,7,3.5,3.5}
| Mốc | Cấu hình | MAE train | MAE validation |
|---|---|---:|---:|
| 7 ngày | Được chọn: $\alpha=0{,}03$, learning rate 0,01 | 8,1548 | **7,5915** |
| 7 ngày | Đổi mức phạt $\alpha$ thành $0{,}0001$ | 7,4712 | 8,1302 |
| 7 ngày | Đổi mức phạt $\alpha$ thành $0{,}001$ | 7,4782 | 8,0862 |
| 7 ngày | Đổi mức phạt $\alpha$ thành $0{,}01$ | 7,8860 | 8,2871 |
| 7 ngày | Đổi mức phạt $\alpha$ thành $0{,}1$ | 9,0126 | 7,8941 |
| 7 ngày | Learning rate 0,001 | 8,4961 | 7,7520 |
| 14 ngày | Được chọn: $\alpha=0{,}03$, learning rate 0,01 | 10,1756 | **9,9171** |
| 14 ngày | Đổi mức phạt $\alpha$ thành $0{,}0001$ | 9,6998 | 11,0918 |
| 14 ngày | Đổi mức phạt $\alpha$ thành $0{,}001$ | 9,7071 | 11,0312 |
| 14 ngày | Đổi mức phạt $\alpha$ thành $0{,}01$ | 9,9399 | 10,8071 |
| 14 ngày | Đổi mức phạt $\alpha$ thành $0{,}1$ | 10,9326 | 10,1948 |
| 14 ngày | Learning rate 0,001 | 10,4628 | 9,9758 |
| 30 ngày | Được chọn: $\alpha=0{,}1$, learning rate 0,01 | 14,3954 | **14,3926** |
| 30 ngày | Đổi mức phạt $\alpha$ thành $0{,}0001$ | 13,2229 | 16,2651 |
| 30 ngày | Đổi mức phạt $\alpha$ thành $0{,}001$ | 13,2317 | 16,2079 |
| 30 ngày | Đổi mức phạt $\alpha$ thành $0{,}01$ | 13,3349 | 15,7276 |
| 30 ngày | Learning rate 0,001 | 14,6615 | 14,6762 |

Khi mức phạt gần bằng 0, MAE train thấp nhất nhưng MAE validation tăng ở cả ba mốc. Ở mốc 30 ngày, giảm $\alpha$ từ 0,1 xuống 0,0001 làm MAE train giảm 1,17 phòng và MAE validation tăng 1,87 phòng. Đây là dấu hiệu overfitting, và Regularization L2 giúp hạn chế nó. Tuy nhiên, phạt mạnh hơn không phải lúc nào cũng tốt: ở mốc 7 và 14 ngày, $\alpha=0{,}1$ cho kết quả kém hơn $\alpha=0{,}03$.

#### Mô hình thu được

@bang-he-so-ridge ghi toàn bộ hệ số của ba mô hình. Với sáu dòng đầu, hệ số là số phòng dự báo thay đổi khi đặc trưng tăng một độ lệch chuẩn và các đặc trưng khác giữ nguyên. Với các dòng còn lại, hệ số là phần đóng góp khi mẫu thuộc mức đó.

Bảng: Hệ số của ba mô hình Ridge Regression, tính bằng phòng {#bang-he-so-ridge cot=7,3,3,3}
| Đặc trưng | Mốc 7 ngày | Mốc 14 ngày | Mốc 30 ngày |
|---|---:|---:|---:|
| Số phòng đang giữ tại mốc $k$ | 31,7003 | 32,6364 | 21,3881 |
| Số phòng đang giữ tại mốc $k+7$ | 14,5276 | 11,9191 | 14,8437 |
| Số phòng đang giữ tại mốc $k+14$ | 2,9467 | 2,3003 | 7,5341 |
| Số hủy dự kiến tại mốc $k$ | −1,8465 | −1,1795 | −0,0997 |
| Cuối tuần | −1,2426 | −1,6460 | −1,6111 |
| Năm | 0,8510 | 0,7648 | 1,3802 |
| City Hotel | 0,7214 | 2,6411 | 4,6058 |
| Resort Hotel | −0,9465 | −2,9227 | −4,5383 |
| Thứ Hai | −0,8759 | −1,3559 | −1,3940 |
| Thứ Ba | 1,8265 | 1,4466 | 1,7533 |
| Thứ Tư | 2,1527 | 2,4935 | 1,4237 |
| Thứ Năm | −0,4230 | −0,1894 | −0,0583 |
| Thứ Sáu | −2,2804 | −1,8530 | −0,9492 |
| Thứ Bảy | 1,6758 | 2,1157 | 2,2950 |
| Chủ Nhật | −2,3009 | −2,9390 | −3,0031 |
| Tháng 1 | −6,5380 | −9,1542 | −7,8799 |
| Tháng 2 | 1,8159 | 3,1062 | 1,8929 |
| Tháng 3 | 3,4810 | 5,3834 | 6,1200 |
| Tháng 4 | 1,2791 | 1,1873 | 0,8656 |
| Tháng 5 | 0,7702 | 1,4071 | 1,1137 |
| Tháng 6 | −0,1949 | 0,1798 | −0,2391 |
| Tháng 7 | 0,2081 | 0,1328 | −0,1160 |
| Tháng 8 | 4,9075 | 4,8453 | 1,3789 |
| Tháng 9 | 5,0921 | 7,0712 | 5,4389 |
| Tháng 10 | 3,4598 | 5,5868 | 5,9332 |
| Tháng 11 | −6,0567 | −9,0420 | −5,3442 |
| Tháng 12 | −8,4492 | −10,9854 | −9,0967 |
| Hệ số chặn | 153,1427 | 153,1218 | 153,5084 |

Số phòng đang giữ là tín hiệu mạnh nhất ở cả ba mốc. Ở mốc 7 ngày, một độ lệch chuẩn của đặc trưng này là 58,1950 phòng. Do đó, mỗi phòng đang giữ thêm tương ứng với $31{,}7003/58{,}1950\approx0{,}5447$ phòng dự báo thêm. Số hủy dự kiến có hệ số âm, đúng với ý nghĩa của nó, nhưng ảnh hưởng nhỏ và gần bằng 0 ở mốc 30 ngày.

One-hot Encoding giữ lại mọi mức nên cần đọc hiệu giữa hai mức thay vì từng hệ số riêng. Nếu mọi thông tin khác giống nhau, dự báo của City Hotel cao hơn Resort Hotel 1,6679 phòng ở mốc 7 ngày và 5,5638 phòng ở mốc 14 ngày.

@hinh-he-so-ridge đặt ba mô hình cạnh nhau để so sánh. Các tháng 11, 12 và 1 kéo dự báo xuống ở cả ba mốc, còn tháng 3, 9 và 10 kéo lên. Chênh lệch giữa hai khách sạn lớn dần khi dự báo xa hơn.

Các cột số phòng đang giữ ở ba mốc liên quan chặt với nhau, nên mức đóng góp có thể được chia giữa chúng. Vì vậy, nhóm không diễn giải một hệ số riêng lẻ như quan hệ nhân quả.

![Hệ số của ba mô hình Ridge Regression theo nhóm đặc trưng](hinh/he_so_ridge.png){#hinh-he-so-ridge rong=16}

#### Hậu xử lý và cách dùng kết quả

Dự báo số phòng có khách chưa trả lời ngay câu hỏi còn nhận thêm được bao nhiêu đơn. Nhóm cần thêm hai đại lượng:

- **Sức chứa $C$** là phân vị 99% của số phòng có khách trên tập train: 225 phòng cho City Hotel và 184 phòng cho Resort Hotel. Dữ liệu không ghi số phòng thực của khách sạn nên đây chỉ là ước lượng.
- **Biên an toàn $B$** phòng trường hợp mô hình dự báo thiếu. Trên tập validation, nhóm chỉ xét những đêm có số phòng thực tế cao hơn dự báo, rồi lấy phân vị 90% của phần chênh lệch.

Bảng: Kết quả huấn luyện và biên an toàn của ba mô hình Ridge Regression {#bang-tom-tat-ridge cot=2.5,1.8,2.2,2.6,3.4,3.5}
| Mốc | $\alpha$ | Số epoch | MAE validation | Số dòng dự báo thiếu trên 362 | Biên an toàn (phòng) |
|---|---:|---:|---:|---:|---:|
| 7 ngày | 0,03 | 93 | 7,5915 | 206 | 18,7796 |
| 14 ngày | 0,03 | 93 | 9,9171 | 205 | 23,6652 |
| 30 ngày | 0,1 | 43 | 14,3926 | 192 | 35,9356 |

Theo @bang-tom-tat-ridge, biên an toàn lớn hơn MAE nhiều vì nó phải bao phủ 90% số lần dự báo thiếu, không chỉ sai số trung bình. Dự báo càng xa thì biên càng lớn và số đơn có thể nhận thêm càng ít.

@hinh-ridge nối các bước trên với quyết định cuối cùng. Với mỗi đêm trong 30 đêm tới, ứng dụng chọn mốc lớn nhất không vượt quá số ngày còn lại: đêm cách 1 đến 13 ngày dùng mô hình mốc 7, đêm cách 14 đến 29 ngày dùng mốc 14 và đêm cách 30 ngày dùng mốc 30. Số đơn có thể nhận thêm bằng sức chứa trừ dự báo trừ biên an toàn, làm tròn xuống và không nhỏ hơn 0.

![Từ bảng theo đêm đến số đơn có thể nhận thêm](hinh/ridge_du_bao.png){#hinh-ridge rong=16}

**Khác biệt giữa huấn luyện và vận hành.** Khi huấn luyện, nhóm biết ngày hủy của từng đơn nên dựng lại được số phòng đang giữ ở mọi mốc. Khi vận hành, tệp tải lên chỉ có các đơn còn hiệu lực ở ngày xét. Ứng dụng đếm số phòng đang giữ hôm nay, cách đây 7 ngày và cách đây 14 ngày theo ngày đặt, rồi đưa vào ba đặc trưng tương ứng. Các đơn đã hủy trong hai tuần gần nhất không còn trong tệp, nên hai giá trị sau có thể thấp hơn thực tế.

### Nhận diện đánh giá khẩn với Logistic Regression {#muc-logistic}

#### Bài toán và dữ liệu vào

Một đánh giá được coi là khẩn khi khách chấm 1 hoặc 2 sao. Mô hình chỉ đọc nội dung nhận xét và trả về xác suất khẩn. Tập train có 105.000 đánh giá, trong đó 13,41% là khẩn. Tập validation có 22.500 đánh giá với 3.016 đánh giá khẩn (13,40%). Do lớp khẩn chiếm tỷ lệ nhỏ, nhóm dùng PR-AUC để so sánh các cấu hình.

#### Tiền xử lý đặc trưng

Trước hết, nhóm chuyển văn bản về chữ thường, sửa dấu nháy và lỗi mã hóa, bỏ ký tự rác và gộp khoảng trắng. Những cách viết phủ định như “didn't” hay “didnt” được đưa về dạng có từ “not”. Bước này quan trọng vì “not” và “no” là tín hiệu mạnh của lời chê. Cũng vì lý do đó, nhóm không loại các từ dừng.

Tiếp theo, TF-IDF tạo 10.000 đặc trưng từ các từ đơn và cụm hai từ có mặt trong ít nhất 2 đánh giá của tập train. Nhóm dùng dạng logarit của tần suất, nên một từ lặp lại mười lần không nặng gấp mười lần một từ xuất hiện một lần. Mỗi đánh giá sau đó được chuẩn hóa về độ dài 1. Trong từ vựng, hệ số IDF thấp nhất là 1,0327 và cao nhất là 7,4497.

#### Cấu trúc mô hình và quá trình học

Mô hình có 10.000 hệ số và một hệ số chặn. Điểm tuyến tính $z_i=\mathbf{w}^\top x_i+b$ đi qua hàm Sigmoid để thành xác suất khẩn $p_i$. Với cấu hình được chọn, mọi đánh giá có trọng số như nhau và chỉ dùng L2:

$$J=-\frac{1}{m}\sum_{i=1}^{m}\left[y_i\ln p_i+(1-y_i)\ln(1-p_i)\right]+\frac{\alpha}{2}\|\mathbf{w}\|_2^2$$

$$\nabla_{\mathbf{w}} J=\frac{1}{m}\sum_{i=1}^{m}(p_i-y_i)x_i+\alpha\mathbf{w}, \qquad \frac{\partial J}{\partial b}=\frac{1}{m}\sum_{i=1}^{m}(p_i-y_i)$$

Để tránh tràn số, nhóm giới hạn $z_i$ trong khoảng từ −35 đến 35 và giữ xác suất cách 0 và 1 ít nhất $10^{-15}$ khi lấy logarit.

Learning rate bắt đầu ở 0,5 rồi được chia cho 5 tám lần. Các giá trị mới có hiệu lực từ epoch 62, 69, 74, 79, 84, 89, 94 và 99. Mô hình dừng ở epoch 103 vì lần giảm tiếp theo sẽ đưa learning rate xuống dưới $10^{-6}$. Hàm mục tiêu trên tập train giảm từ 0,2386 xuống 0,1469.

#### Lựa chọn siêu tham số

Nhóm chạy 9 lần với 7 cấu hình khác nhau. Hai cấu hình được chạy lặp và cho cùng kết quả. @bang-cau-hinh-logistic so sánh ba yếu tố: cân bằng lớp, mức phạt và learning rate.

Bảng: PR-AUC của các cấu hình Logistic Regression đã thử {#bang-cau-hinh-logistic cot=3,3,3.5,3,3.5}
| Cân bằng lớp | $\alpha$ | Learning rate | Tập train | Tập validation |
|---|---:|---:|---:|---:|
| Không | 0,00001 | 0,5 | 0,9033 | **0,8698** |
| Có | 0,00001 | 0,5 | 0,9018 | 0,8674 |
| Có | 0,0001 | 0,5 | 0,8604 | 0,8478 |
| Có | 0,0001 | 0,1 | 0,8582 | 0,8465 |
| Có | 0,0001 | 0,01 | 0,8484 | 0,8393 |
| Có | 0,0001 | 0,001 | 0,7615 | 0,7589 |
| Có | 0,001 | 0,5 | 0,7874 | 0,7834 |
| Mô hình dummy | — | — | — | 0,1340 |

Khi cân bằng lớp và learning rate bằng 0,5, tăng $\alpha$ từ 0,00001 lên 0,001 làm PR-AUC validation giảm từ 0,8674 xuống 0,7834. PR-AUC train cũng giảm theo. Mức phạt lớn khiến mô hình underfitting: hệ số bị kéo về gần 0 đến mức không còn phân biệt tốt các từ. Learning rate 0,001 cho kết quả thấp nhất.

Ở cùng mức phạt và learning rate, không cân bằng lớp cho PR-AUC cao hơn một chút, 0,8698 so với 0,8674. Nhóm chọn cấu hình này. Việc thiếu cân bằng giữa hai lớp được xử lý ở bước chọn ngưỡng.

#### Mô hình thu được

Cả 10.000 hệ số đều khác 0 vì L2 chỉ thu nhỏ hệ số. Hệ số chặn là −1,9304. @bang-tu-khoa-logistic ghi các từ có hệ số lớn nhất về hai phía. Hệ số dương đẩy đánh giá về lớp khẩn, hệ số âm đẩy về lớp không khẩn.

Bảng: Mười lăm từ hoặc cụm từ có hệ số lớn nhất về mỗi phía của mô hình đánh giá khẩn {#bang-tu-khoa-logistic cot=1.5,4.5,2.75,4.5,2.75}
| Hạng | Nghiêng về khẩn | Hệ số | Nghiêng về không khẩn | Hệ số |
|---:|---|---:|---|---:|
| 1 | not | 6,6099 | great | −8,8042 |
| 2 | dirty | 6,3828 | comfortable | −6,4032 |
| 3 | rude | 5,8398 | excellent | −5,9834 |
| 4 | no | 5,5366 | wonderful | −5,0761 |
| 5 | terrible | 5,3950 | perfect | −5,0296 |
| 6 | worst | 5,3457 | clean | −4,7656 |
| 7 | not stay | 5,2463 | loved | −4,5262 |
| 8 | poor | 5,0756 | nice | −4,4230 |
| 9 | never | 4,8281 | friendly | −4,4078 |
| 10 | not recommend | 4,5806 | amazing | −4,3204 |
| 11 | horrible | 4,3332 | spacious | −3,9466 |
| 12 | filthy | 4,2350 | bit | −3,8043 |
| 13 | only good | 3,7779 | clean and | −3,6440 |
| 14 | will never | 3,7362 | quiet | −3,6397 |
| 15 | bad | 3,7074 | was great | −3,6210 |

Đóng góp của một từ vào điểm $z$ bằng hệ số nhân với giá trị TF-IDF của từ đó trong đánh giá. Vì vậy, 6,6099 không phải là mức tăng xác suất mỗi khi gặp “not”. Tác động thực còn phụ thuộc vào độ hiếm của từ và độ dài của đánh giá.

@hinh-tu-khoa vẽ cùng 30 hệ số này. Nửa trên là các từ nghiêng về khẩn, nửa dưới là các từ nghiêng về không khẩn. Từ “great” có thanh dài nhất, vượt cả “not” và “dirty”: khi quyết định một đánh giá có khẩn hay không, mô hình dựa nhiều vào cả lời khen chứ không chỉ lời chê.

![Các từ có hệ số lớn nhất của mô hình đánh giá khẩn](hinh/tu_khoa_logistic.png){#hinh-tu-khoa rong=16}

#### Hậu xử lý và cách dùng kết quả

Với nhân viên chăm sóc khách hàng, bỏ sót một đánh giá khẩn tệ hơn đọc thừa một đánh giá bình thường. Do đó, nhóm không dùng ngưỡng 0,5 mà chọn ngưỡng sao cho recall trên validation đạt ít nhất 0,90. Nhóm xếp xác suất của 3.016 đánh giá khẩn từ cao xuống thấp và lấy giá trị ở vị trí thứ 2.715, tức 90% số đánh giá khẩn sau khi làm tròn lên. Đây là ngưỡng cao nhất còn giữ được mức recall đã đặt.

Ngưỡng thu được là 0,2016. Trên tập validation, recall là 0,9002, precision là 0,6722 và 17,95% đánh giá được gắn cờ. Nói cách khác, cứ ba đánh giá trong danh sách thì khoảng hai đánh giá thật sự khẩn. Ứng dụng xếp danh sách theo xác suất giảm dần, nên những trường hợp chắc chắn nhất được đọc trước. @hinh-logistic tóm tắt toàn bộ luồng này.

![Luồng xử lý của mô hình đánh giá khẩn](hinh/logistic_khan.png){#hinh-logistic rong=16}

### Phân loại cảm xúc với Softmax Regression {#muc-softmax}

#### Bài toán và dữ liệu vào

Mô hình xếp mỗi đánh giá vào một trong ba lớp dựa trên nội dung nhận xét. Nhãn được suy từ số sao: Tiêu cực khi khách chấm 1 hoặc 2 sao, Trung lập khi chấm 3 sao và Tích cực khi chấm 4 hoặc 5 sao. Trong 105.000 đánh giá train, lớp Tích cực chiếm 73,11%, Tiêu cực 13,41% và Trung lập 13,49%. Tỷ lệ trên validation gần như giống hệt.

Một mô hình luôn trả lời Tích cực đã đúng 73,11% số trường hợp nhưng không giúp ích gì cho khách sạn. Vì thế, nhóm chọn cấu hình theo macro-F1, trong đó ba lớp có vai trò ngang nhau.

#### Tiền xử lý đặc trưng

Văn bản được làm sạch và biến đổi thành 10.000 đặc trưng TF-IDF giống như ở @muc-logistic. Cách tính tần suất, chuẩn hóa và số từ vựng đều không đổi.

#### Cấu trúc mô hình và quá trình học

Logistic Regression chỉ cần một bộ hệ số cho hai lớp. Softmax Regression có một bộ hệ số riêng cho từng lớp, nên mô hình có 30.000 hệ số và 3 hệ số chặn. Với mỗi đánh giá, mô hình tính ba điểm rồi dùng hàm softmax để đổi thành ba xác suất có tổng bằng 1. Gọi $s_i$ là trọng số của mẫu $i$ và $p_{i,y_i}$ là xác suất mô hình gán cho lớp đúng, hàm mục tiêu là:

$$J=-\frac{1}{\sum_i s_i}\sum_{i=1}^{m} s_i\ln p_{i,y_i}+\frac{\alpha}{2}\|\mathbf{W}\|_2^2$$

Khác với mô hình đánh giá khẩn, cấu hình được chọn có cân bằng lớp. Trọng số của một mẫu tỷ lệ nghịch với số mẫu trong lớp của nó: 0,4559 cho Tích cực, 2,4865 cho Tiêu cực và 2,4716 cho Trung lập. Như vậy, sai một đánh giá Trung lập bị phạt nặng gấp khoảng 5,4 lần sai một đánh giá Tích cực.

Learning rate bắt đầu ở 0,5 và cũng giảm tám lần, với giá trị mới có hiệu lực từ epoch 42, 54, 60, 65, 70, 75, 80 và 85. Mô hình dừng ở epoch 89. Hàm mục tiêu trên tập train giảm từ 0,6436 xuống 0,4541.

#### Lựa chọn siêu tham số

@bang-cau-hinh-softmax ghi 8 cấu hình đã thử. Ngoài mức phạt và learning rate, nhóm kiểm tra tác động của việc cân bằng lớp ở dòng thứ hai.

Bảng: Macro-F1 của các cấu hình Softmax Regression đã thử {#bang-cau-hinh-softmax cot=3,3,3.5,3,3.5}
| Cân bằng lớp | $\alpha$ | Learning rate | Tập train | Tập validation |
|---|---:|---:|---:|---:|
| Có | 0,00001 | 0,5 | 0,8001 | **0,7325** |
| Không | 0,00001 | 0,5 | 0,7915 | 0,7280 |
| Có | 0,0001 | 0,5 | 0,7520 | 0,7252 |
| Có | 0,0003 | 0,5 | 0,7251 | 0,7120 |
| Có | 0,0003 | 0,1 | 0,7234 | 0,7104 |
| Có | 0,0003 | 0,01 | 0,7196 | 0,7084 |
| Có | 0,0003 | 0,001 | 0,6781 | 0,6746 |
| Có | 0,001 | 0,5 | 0,6953 | 0,6882 |
| Mô hình dummy | — | — | — | 0,2816 |

Cân bằng lớp nâng macro-F1 validation từ 0,7280 lên 0,7325. Mức phạt nhỏ nhất cho điểm validation cao nhất, nhưng cũng có khoảng cách lớn nhất giữa hai tập: 0,8001 trên train so với 0,7325 trên validation. Với $\alpha=0{,}0001$, khoảng cách này thu hẹp còn 0,0268, đổi lại điểm validation giảm 0,0073. Nhóm chọn theo điểm validation và ghi nhận mức overfitting này ở @muc-thao-luan.

#### Mô hình thu được

Hai bảng sau cho biết mỗi lớp dựa vào những từ nào. Cả 30.000 hệ số đều khác 0. Hệ số chặn của lớp Tích cực là 0,2861, của lớp Tiêu cực là −0,2330 và của lớp Trung lập là −0,0532.

Bảng: Mười từ hoặc cụm từ có hệ số dương lớn nhất của từng lớp cảm xúc {#bang-tu-khoa-softmax-duong cot=1.3,3,1.9,3,1.9,3,1.9}
| Hạng | Tích cực | Hệ số | Tiêu cực | Hệ số | Trung lập | Hệ số |
|---:|---|---:|---|---:|---|---:|
| 1 | great | 7,1060 | dirty | 4,6590 | average | 5,2593 |
| 2 | excellent | 5,7176 | not stay | 4,5797 | however | 3,0323 |
| 3 | perfect | 4,9352 | rude | 4,3534 | but | 2,7305 |
| 4 | wonderful | 4,5785 | terrible | 4,3387 | probably | 2,4241 |
| 5 | comfortable | 4,4095 | no | 4,3056 | again but | 2,3874 |
| 6 | amazing | 4,1446 | not | 4,2053 | location | 2,3499 |
| 7 | loved | 4,1383 | poor | 4,0749 | updating | 2,2728 |
| 8 | very clean | 3,6408 | worst | 4,0057 | was disappointed | 2,2186 |
| 9 | spacious | 3,5724 | filthy | 3,6209 | fine | 2,2000 |
| 10 | quiet | 3,4904 | only good | 3,5156 | ok | 2,1443 |

Bảng: Mười từ hoặc cụm từ có hệ số âm lớn nhất của từng lớp cảm xúc {#bang-tu-khoa-softmax-am cot=1.3,3,1.9,3,1.9,3,1.9}
| Hạng | Tích cực | Hệ số | Tiêu cực | Hệ số | Trung lập | Hệ số |
|---:|---|---:|---|---:|---|---:|
| 1 | not | −5,0694 | great | −6,4094 | the only | −2,5605 |
| 2 | poor | −4,9992 | comfortable | −4,8467 | will never | −2,3361 |
| 3 | rude | −4,5109 | excellent | −4,4903 | anywhere else | −2,2395 |
| 4 | dirty | −4,4739 | perfect | −3,8084 | below | −2,0682 |
| 5 | no | −4,4501 | wonderful | −3,7724 | only good | −2,0655 |
| 6 | terrible | −4,4260 | loved | −3,6051 | filthy | −2,0183 |
| 7 | not stay | −4,3989 | amazing | −3,5194 | ever | −1,9525 |
| 8 | would not | −3,5098 | nice | −3,3420 | dump | −1,9349 |
| 9 | tiny | −3,4831 | spacious | −3,3271 | highly | −1,8310 |
| 10 | dated | −3,4737 | friendly | −3,3250 | 30pm | −1,7515 |

Tích cực và Tiêu cực gần như là hai mặt của cùng một nhóm từ. Trong @bang-tu-khoa-softmax-duong, “great” dẫn đầu lớp Tích cực với 7,1060. Trong @bang-tu-khoa-softmax-am, chính từ này có hệ số âm nhất của lớp Tiêu cực.

Lớp Trung lập khác hẳn. Ngoài “average”, các từ dẫn đầu là từ nối và từ dè dặt như “however”, “but”, “probably” và “ok”, với hệ số nhỏ hơn. Những từ này cũng có thể xuất hiện trong lời khen hoặc lời chê. Điều này có thể góp phần khiến lớp Trung lập khó nhận diện hơn hai lớp còn lại.

Khi so sánh, cần đặt hệ số của cùng một từ ở cả ba lớp cạnh nhau. Nếu cộng cùng một số vào cả ba điểm, ba xác suất không đổi, nên một hệ số đứng riêng không cho biết từ đó nghiêng về lớp nào.

#### Hậu xử lý và cách dùng kết quả

Nhãn dự đoán là lớp có xác suất lớn nhất. Nhóm không đặt ngưỡng riêng và không hiệu chỉnh xác suất cho mô hình này. Khi kiểm tra một đánh giá, nhân viên thấy cả ba xác suất. Với một lô đánh giá, ứng dụng tổng hợp tỷ lệ của từng lớp.

@hinh-softmax tóm tắt luồng xử lý. Mô hình lưu ba lớp theo thứ tự Tích cực, Tiêu cực, Trung lập, còn giao diện hiển thị theo thứ tự Tiêu cực, Trung lập, Tích cực. Ứng dụng tra kết quả theo tên lớp để tránh nhầm cột.

![Luồng xử lý của mô hình cảm xúc](hinh/softmax_cam_xuc.png){#hinh-softmax rong=16}

### Dự đoán số sao với Lasso Regression {#muc-lasso}

#### Bài toán và dữ liệu vào

Khách có thể viết nhận xét mà không chấm sao. Mô hình này ước tính số sao từ nội dung, giúp khách sạn đặt các nhận xét đó lên cùng thang với những nhận xét có sẵn điểm. Tập train và validation giống hai mô hình văn bản trước. Trên tập train, số sao có trung bình 3,9421 và độ lệch chuẩn 1,1837. Nhóm dùng MAE vì đơn vị của nó là sao, dễ diễn giải.

#### Tiền xử lý đặc trưng

Ngoài 10.000 đặc trưng TF-IDF, mô hình còn dùng 4 đặc trưng tính từ hai từ điển cảm xúc [3] [4]. Từ điển khen có 2.006 từ và từ điển chê có 4.783 từ. Đây là các danh sách có sẵn, không học từ dữ liệu của dự án. TF-IDF ở đây dùng số lần xuất hiện trực tiếp thay vì dạng logarit như hai mô hình trước.

Gọi $n$ là số từ của đánh giá, $u$ là số từ khen và $v$ là số từ chê. @bang-dac-trung-lasso ghi công thức của bốn đặc trưng. Để đưa về cùng thang với TF-IDF, nhóm chia mỗi đặc trưng cho phân vị 99% của giá trị tuyệt đối trên tập train, rồi cắt kết quả vào khoảng từ −1 đến 1.

Bảng: Bốn đặc trưng từ điển của mô hình số sao {#bang-dac-trung-lasso cot=4,4.5,4,3.5}
| Đặc trưng | Công thức | Phân vị 99% trên train | Hệ số trong mô hình |
|---|---|---:|---:|
| Tỷ lệ từ khen | $u/n$ | 0,2222 | 0,0212 |
| Tỷ lệ từ chê | $v/n$ | 0,0789 | 0,0297 |
| Mức lẫn lộn khen và chê | $\min(u,v)/n$ | 0,0571 | 0,2281 |
| Cân bằng khen và chê | $(u-v)/\max(u+v,1)$ | 1,0000 | 0,8142 |

#### Cấu trúc mô hình và quá trình học

Mô hình có 10.004 hệ số và một hệ số chặn. Hàm mục tiêu giữ phần bình phương sai số như Ridge nhưng thay L2 bằng L1:

$$J=\frac{1}{2m}\sum_{i=1}^{m}\left(\mathbf{w}^\top x_i+b-\tilde y_i\right)^2+\alpha\|\mathbf{w}\|_1$$

Gradient chỉ tính cho phần bình phương sai số. Phần L1 được xử lý bằng Soft-thresholding sau mỗi lần cập nhật: mỗi hệ số bị kéo về phía 0 một lượng $\tau$, và bằng đúng 0 nếu độ lớn không vượt quá $\tau$. Với learning rate 0,1 và $\alpha=10^{-6}$, lượng này là:

$$\tau=\eta\alpha=0{,}1\times10^{-6}=10^{-7}$$

Mô hình dừng ở epoch 37. Hàm mục tiêu giảm từ 0,2075 ở epoch đầu xuống 0,1373 ở epoch 32 và 0,1364 ở epoch cuối. Trong 5 epoch sau cùng, hàm mục tiêu có lúc tăng lúc giảm. Mức thấp nhất trong đoạn này chỉ thấp hơn epoch 32 khoảng 0,0009, chưa vượt ngưỡng dừng 0,001, nên quá trình học dừng lại.

#### Lựa chọn siêu tham số

Nhóm thử hai nhóm cấu hình, khác nhau ở lịch learning rate và ngưỡng dừng. Năm cấu hình dùng lịch thích ứng với ngưỡng dừng 0,0001. Các cấu hình còn lại dùng lịch cố định với ngưỡng dừng 0,001. @bang-cau-hinh-lasso ghi sáu lần chạy được lưu đầy đủ, dòng đầu là cấu hình được chọn.

Bảng: MAE của các cấu hình Lasso Regression được lưu đầy đủ, tính bằng sao {#bang-cau-hinh-lasso cot=3,2.6,2.8,2.8,2.2,2.6}
| Lịch learning rate | Ngưỡng dừng | Learning rate | $\alpha$ | Tập train | Tập validation |
|---|---:|---:|---:|---:|---:|
| Cố định | 0,001 | 0,1 | 0,000001 | 0,4579 | **0,4805** |
| Thích ứng | 0,0001 | 0,1 | 0,000001 | 0,4533 | 0,4851 |
| Thích ứng | 0,0001 | 0,1 | 0,00001 | 0,4600 | 0,4844 |
| Thích ứng | 0,0001 | 0,1 | 0,00003 | 0,4768 | 0,4906 |
| Thích ứng | 0,0001 | 0,01 | 0,00003 | 0,4892 | 0,4989 |
| Thích ứng | 0,0001 | 0,1 | 0,0001 | 0,4959 | 0,5032 |
| Mô hình dummy | — | — | — | — | 0,9043 |

Trong ngày 28/12, nhóm còn thử năm cấu hình khác cùng lịch cố định và ngưỡng dừng 0,001. Điểm của chúng chỉ còn trong nhật ký, không có tệp kết quả riêng, nên được tách ra ở @bang-cau-hinh-lasso-log.

Bảng: MAE của năm cấu hình Lasso Regression chỉ còn trong nhật ký, tính bằng sao {#bang-cau-hinh-lasso-log cot=4,4,4,4}
| Learning rate | $\alpha$ | Tập train | Tập validation |
|---:|---:|---:|---:|
| 0,1 | 0,00001 | 0,4744 | 0,4931 |
| 0,1 | 0,0001 | 0,4972 | 0,5040 |
| 0,01 | 0,000001 | 0,4960 | 0,5037 |
| 0,01 | 0,00001 | 0,5001 | 0,5079 |
| 0,01 | 0,0001 | 0,5391 | 0,5420 |

Cấu hình được chọn có MAE validation thấp nhất trong cả 11 cấu hình. Ở cùng learning rate và mức phạt, lịch thích ứng khớp train tốt hơn (0,4533 so với 0,4579) nhưng kém hơn trên validation (0,4851 so với 0,4805). Hai cấu hình này khác nhau cả ở lịch lẫn ngưỡng dừng, nên nhóm không thể tách riêng tác động của từng yếu tố.

#### Mô hình thu được

Người ta thường chọn Lasso để loại bớt đặc trưng, nhưng ở đây điều đó không xảy ra: cả 10.004 hệ số đều khác 0. Mức kéo $10^{-7}$ mỗi lần cập nhật rất nhỏ so với các hệ số, nên không hệ số nào dừng ở đúng 0. Vì vậy, báo cáo không coi mô hình này là một bộ chọn từ khóa.

Hệ số chặn là 3,2475. Trong bốn đặc trưng từ điển ở @bang-dac-trung-lasso, mức cân bằng giữa khen và chê có hệ số lớn nhất, 0,8142. @bang-tu-khoa-lasso ghi các từ ảnh hưởng mạnh nhất trong phần TF-IDF.

Bảng: Mười lăm từ hoặc cụm từ có hệ số lớn nhất về mỗi phía của mô hình số sao {#bang-tu-khoa-lasso cot=1.5,4.5,2.75,4.5,2.75}
| Hạng | Kéo số sao xuống | Hệ số | Kéo số sao lên | Hệ số |
|---:|---|---:|---|---:|
| 1 | refund | −2,7877 | not disappointed | 2,0255 |
| 2 | worst | −2,6059 | minor | 1,6735 |
| 3 | not recommend | −2,5626 | excellent | 1,5796 |
| 4 | rude | −2,3729 | problem | 1,5643 |
| 5 | not | −2,3307 | no problems | 1,5441 |
| 6 | only good | −2,1206 | negative | 1,5360 |
| 7 | not work | −2,0651 | fault | 1,5108 |
| 8 | not worth | −2,0643 | stay anywhere | 1,4332 |
| 9 | terrible | −2,0182 | no problem | 1,4008 |
| 10 | not stay | −2,0066 | great | 1,3949 |
| 11 | will never | −1,9686 | perfect | 1,3900 |
| 12 | no | −1,9363 | not hear | 1,3836 |
| 13 | horrible | −1,9341 | anywhere else | 1,2876 |
| 14 | dirty | −1,9086 | worried | 1,2678 |
| 15 | filthy | −1,8354 | be disappointed | 1,2429 |

Cột bên phải có vài từ thoạt nhìn ngược nghĩa, như “problem”, “negative” hay “be disappointed”. Cần đọc chúng cùng các đặc trưng đi kèm. Chẳng hạn, cụm “not disappointed” kích hoạt cả từ “not” với hệ số −2,3307 lẫn cụm hai từ với hệ số 2,0255. Phần dương của cụm bù lại phần âm của từ đơn. Vì vậy, không nên dùng riêng một dòng trong bảng để kết luận về cảm xúc của khách.

#### Hậu xử lý và cách dùng kết quả

Tổng tuyến tính có thể vượt ra ngoài thang điểm, nên nhóm cắt kết quả về khoảng từ 1 đến 5. Đầu ra vẫn là số thực, không làm tròn thành sao nguyên. Trên validation, mô hình đạt MAE 0,4805 sao, RMSE 0,6359 và R² 0,7114.

@hinh-lasso cho thấy hai nhánh đặc trưng ghép lại trước khi vào mô hình. Khi nhân viên kiểm tra một đánh giá, ứng dụng hiển thị số sao ước tính cùng các đặc trưng có đóng góp lớn nhất, tính bằng hệ số nhân giá trị đặc trưng. Nhờ vậy, nhân viên biết từ nào đã kéo điểm lên hoặc xuống.

![Luồng xử lý của mô hình số sao với hai nhánh đặc trưng](hinh/lasso_so_sao.png){#hinh-lasso rong=16}

Kết quả chi tiết trên validation và so sánh giữa các mô hình được trình bày ở @muc-ket-qua.
