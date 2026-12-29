### Dự đoán số sao với Lasso Regression

#### Mô tả dữ liệu đầu vào

Từ nội dung `Review`, nhóm dự đoán số sao `Rating` mà khách chấm cho khách sạn. Nhóm dùng lại sáu đánh giá tiếng Anh của bài phân loại cảm xúc, chọn có chủ đích từ tập train của `reviews_clean`. Các câu ngắn, có từ chung để tính TF-IDF và có đủ mức từ 1 đến 5 sao.

Bảng: Đánh giá nguyên văn và chỉ số dòng sau tiền xử lý {#bang-ss-dl cot=1,2,11,1}
| Mã | Dòng | `Review` | Sao |
|---|---:|---|---:|
| D1 | 4206 | great hotel for the price you pay. very clean, good beds, great service. | 5 |
| D2 | 3268 | room was clean and staff was great. | 4 |
| D3 | 5020 | we had great rooms for price paid. very clean. would stay here again | 4 |
| D4 | 64311 | did not like how they handled my bill -- very questionable | 1 |
| D5 | 119644 | not clean. staff unattentive. rooms are small. will not stay here again. will not recommend. | 2 |
| D6 | 35059 | not great. clean, loud due to tenants, convenient to restaurants...you get what you pay for | 3 |

Bảng: Tham số của Lasso Regression {#bang-ss-ts cot=4.3,3,2.3,5.9}
| Tham số | Mô hình đã chốt | Chạy tay | Ghi chú |
|---|---|---|---|
| `max_features` | 10.000 | 3 | Giữ ba cột để tính tay. |
| `min_df`, `ngram_max` | 2; 2 | 2; 2 | Đếm từ đơn và cặp từ. |
| Đặc trưng khen, chê | 4 cột | 1 cột | Chỉ giữ cân bằng khen, chê. |
| `batch_size` | 256 | 3 | Chia thành hai mini-batch. |
| `alpha` | 0,000001 | 0,3 | Tăng để thấy hệ số về 0. |
| `learning_rate` | 0,1 | 0,1 | Giữ cố định. |
| `momentum` | 0,9 | 0,9 | Giữ quán tính. |
| `random_state` | 42 | 42 | Xáo trộn mỗi epoch. |
| `epochs` | 200 | 200 | Số epoch tối đa. |
| `tol` | 0,001 | 0,001 | Mức giảm cần vượt. |
| `n_iter_no_change` | 5 | 5 | Số epoch chờ. |

Nhóm ký hiệu learning rate là $\eta$, độ mạnh Regularization L1 là $\alpha$. Ngưỡng $\eta\alpha$ tăng từ 0,0000001 lên 0,03. Các phép tính dùng số chưa làm tròn nên nếu tính lại từ bảng, chữ số cuối có thể lệch một đơn vị.

#### Tiền xử lý

**TF-IDF.** Nhóm đổi chữ thường, lấy các từ dài ít nhất hai ký tự và ghép từng cặp từ kề nhau. Trong các từ hoặc cặp từ xuất hiện ở ít nhất hai đánh giá, nhóm giữ ba mục có tổng số lần xuất hiện cao nhất. Vì `sublinear_tf = False`, tf là số lần xuất hiện, không lấy logarit. Với $m$ đánh giá train, $df_j$ đếm số đánh giá chứa từ thứ $j$. Từ càng phổ biến thì idf càng nhỏ.

$$idf_j=1+\ln\frac{1+m}{1+df_j},\qquad u_{ij}=tf_{ij}\cdot idf_j,\qquad x_{ij}=\frac{u_{ij}}{\sqrt{\sum_{k=1}^3 u_{ik}^2}}$$

Bảng: Từ vựng học trên sáu đánh giá {#bang-ss-idf cot=4,3,3,4}
| Từ | Tổng tf | df | idf |
|---|---:|---:|---:|
| clean | 5 | 5 | 1,1542 |
| great | 5 | 4 | 1,3365 |
| not | 5 | 3 | 1,5596 |

D1 có một lần “clean”, hai lần “great” và không có “not”. Chia cho độ dài L2 để mỗi hàng TF-IDF có độ dài bằng 1.

$$idf_2=1+\ln\frac{1+6}{1+4}=1{,}3365,\qquad u_1=[1{,}1542;\; 2{,}6729;\; 0{,}0000]$$

$$\|u_1\|_2=\sqrt{1{,}1542^2+2{,}6729^2}=2{,}9115,\qquad x_{12}=\frac{2{,}6729}{2{,}9115}=0{,}9181$$

**Cân bằng khen, chê.** Nhóm tra từng từ trong từ điển Hu và Liu. Gọi $a$ là số lượt khen, $c$ là số lượt chê. Mẫu số ít nhất bằng 1 để tránh chia cho 0. Nhóm chia `can_bang_khen_che` cho phân vị 99 của trị tuyệt đối trên train rồi cắt về đoạn [−1; 1].

$$r_i=\frac{a_i-c_i}{\max(a_i+c_i;\,1)},\qquad q=P_{99}(|r|),\qquad x_{i4}=\min(1;\,\max(-1;\,r_i/q))$$

D6 có từ khen “great, clean, convenient” và từ chê “loud”. Từ điển vẫn đếm “great” trong “not great”; cột “not” ghi nhận từ phủ định riêng.

$$q=P_{99}([0{,}0;\; 0{,}5;\; 1{,}0;\; 1{,}0;\; 1{,}0;\; 1{,}0])=1$$

$$r_6=\frac{3-1}{3+1}=0{,}5000,\qquad x_{64}=0{,}5000/1=0{,}5000$$

Bảng: Số lần xuất hiện và ma trận đầu vào X {#bang-ss-x cot=1,2.1,1.8,1.4,1.2,1.8,1.8,1.8,1.8}
| Mã | tf theo thứ tự cột | L2 | Khen | Chê | clean | great | not | $x_4$ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 1; 2; 0 | 2,9115 | 4 | 0 | 0,3964 | 0,9181 | 0,0000 | 1,0000 |
| D2 | 1; 1; 0 | 1,7658 | 2 | 0 | 0,6536 | 0,7568 | 0,0000 | 1,0000 |
| D3 | 1; 1; 0 | 1,7658 | 2 | 0 | 0,6536 | 0,7568 | 0,0000 | 1,0000 |
| D4 | 0; 0; 1 | 1,5596 | 1 | 1 | 0,0000 | 0,0000 | 1,0000 | 0,0000 |
| D5 | 1; 0; 3 | 4,8191 | 2 | 0 | 0,2395 | 0,0000 | 0,9709 | 1,0000 |
| D6 | 1; 1; 1 | 2,3560 | 3 | 1 | 0,4899 | 0,5673 | 0,6620 | 0,5000 |

**Chuẩn hóa nhãn.** Trừ trung bình rồi chia cho độ lệch chuẩn của sáu nhãn để đưa số sao về thang đo có trung bình bằng 0.

$$\bar y=\frac{5+4+4+1+2+3}{6}=3{,}1667$$

$$s_y=\sqrt{\frac{\sum_i(y_i-\bar y)^2}{m}}=\sqrt{\frac{10{,}8333}{6}}=1{,}3437$$

$$y'_i=\frac{y_i-\bar y}{s_y},\qquad y'_1=\frac{5-3{,}1667}{1{,}3437}=1{,}3644$$

$$y'=[1{,}3644;\; 0{,}6202;\; 0{,}6202;\; -1{,}6125;\; -0{,}8682;\; -0{,}1240]$$

#### Bước 1: Khởi tạo

Mỗi cột của X có một trọng số. Nhóm đặt trọng số, hệ số tự do và vận tốc ban đầu bằng 0.

Mã nguồn mở rộng cách cập nhật trong tài liệu bằng Mini-batch Gradient Descent, xáo trộn, Momentum và Soft-thresholding. Mỗi epoch dùng một hoán vị mới từ `np.random.default_rng(42)`. Bước 2 đến 5 chạy lần lượt trên từng nhóm.

$$w=v_w=[0;\; 0;\; 0;\; 0],\qquad b=v_b=0$$

#### Bước 2: Tính giá trị dự đoán

Dự đoán trên thang chuẩn hóa là tổng các đặc trưng nhân với trọng số tương ứng, cộng thêm hệ số tự do.

$$\hat y'_i=\sum_{j=1}^4 x_{ij}w_j+b$$

**Epoch 1, mini-batch 1: D4, D3, D6.**

$$\hat y'_{4}=1{,}0000\cdot 0{,}0000+0{,}0000=0{,}0000$$

$$\hat y'=[0{,}0000;\; 0{,}0000;\; 0{,}0000],\qquad y'=[-1{,}6125;\; 0{,}6202;\; -0{,}1240]$$

#### Bước 3: Tính sai số và hàm mất mát

Với nhóm B gồm N dòng, sai số dương nghĩa là dự đoán cao hơn nhãn. MSE lấy trung bình bình phương sai số. Phần phạt L1 chỉ tính trên trọng số.

$$e_i=\hat y'_i-y'_i,\qquad MSE=\frac{1}{N}\sum_{i\in B}e_i^2,\qquad J=\frac{MSE}{2}+\alpha\sum_j|w_j|$$

Tài liệu viết $Loss=MSE+\lambda\sum_j|w_j|$. Với $\lambda=2\alpha$, mã nguồn dùng $J=Loss/2$. Nhân cả hàm với một nửa không đổi điểm cực tiểu và triệt tiêu hệ số 2 khi lấy đạo hàm.

$$e=\hat y'-y'=[1{,}6125;\; -0{,}6202;\; 0{,}1240]$$

$$MSE=\frac{1{,}6125^2+(-0{,}6202)^2+0{,}1240^2}{3}=1{,}0000$$

$$J=\frac{1{,}0000}{2}+0{,}3\cdot 0{,}0000=0{,}5000$$

#### Bước 4: Tính đạo hàm phần MSE

Đạo hàm của nửa bình phương sai số theo dự đoán là chính sai số. Với trọng số, nhân thêm giá trị đặc trưng; với hệ số tự do, nhân với 1.

$$dw=\frac{X_B^Te}{N},\qquad db=\frac{1}{N}\sum_{i\in B}e_i$$

$$dw_{3}=\frac{1{,}0000\cdot 1{,}6125+0{,}6620\cdot 0{,}1240}{3}=0{,}5649$$

$$db=\frac{1{,}6125+(-0{,}6202)+0{,}1240}{3}=0{,}3721$$

#### Bước 5: Cập nhật tham số và áp dụng Soft-thresholding

Momentum giữ một phần vận tốc cũ. Khi $\mu=0$, bước tạm trở về cập nhật thông thường. Với trọng số khác 0, đạo hàm phần phạt là $\alpha\,\mathrm{sign}(w_j)$. Mã nguồn xử lý L1 riêng bằng cách giảm độ lớn của trọng số tạm, không cho vượt qua 0.

$$v_w\leftarrow\mu v_w-\eta\,dw,\qquad u=w+v_w$$

$$v_b\leftarrow\mu v_b-\eta\,db,\qquad b\leftarrow b+v_b$$

$$w_j\leftarrow\mathrm{sign}(u_j)\max(|u_j|-\eta\alpha;\,0)$$

$$v_1=0{,}9\cdot 0{,}0000-0{,}1\cdot (-0{,}1149)=0{,}0115$$

$$u_1=0{,}0000+0{,}0115=0{,}0115,\qquad w_1=\max(0{,}0115-0{,}03;\,0)=0{,}0000$$

$$v_b=0{,}9\cdot 0{,}0000-0{,}1\cdot 0{,}3721=-0{,}0372$$

$$b=0{,}0000+(-0{,}0372)=-0{,}0372$$

Bảng: Cập nhật ở epoch 1, mini-batch 1 {#bang-ss-cap11 cot=1.5,2,2,2.3,2.4,2,2.4}
| Hệ số | Giá trị cũ | Đạo hàm | Vận tốc cũ | Vận tốc mới | Tạm | Sau cập nhật |
|---|---:|---:|---:|---:|---:|---:|
| $w_1$ | 0,0000 | −0,1149 | 0,0000 | 0,0115 | 0,0115 | 0,0000 |
| $w_2$ | 0,0000 | −0,1330 | 0,0000 | 0,0133 | 0,0133 | 0,0000 |
| $w_3$ | 0,0000 | 0,5649 | 0,0000 | −0,0565 | −0,0565 | −0,0265 |
| $w_4$ | 0,0000 | −0,1861 | 0,0000 | 0,0186 | 0,0186 | 0,0000 |
| $b$ | 0,0000 | 0,3721 | 0,0000 | −0,0372 | −0,0372 | −0,0372 |

Ba hệ số của “clean”, “great” và `can_bang_khen_che` về đúng 0 vì độ lớn tạm không vượt ngưỡng. Các đặc trưng này bị loại khỏi dự đoán ở đầu mini-batch tiếp theo. Vận tốc vẫn được giữ nên hệ số có thể khác 0 sau lần cập nhật sau.

#### Lặp Bước 2 đến Bước 5 cho mini-batch thứ hai

**Epoch 1, mini-batch 2: D5, D2, D1.**

$$\hat y'_{5}=0{,}9709\cdot (-0{,}0265)+(-0{,}0372)=-0{,}0629$$

$$\hat y'=[-0{,}0629;\; -0{,}0372;\; -0{,}0372],\qquad y'=[-0{,}8682;\; 0{,}6202;\; 1{,}3644]$$

$$e=\hat y'-y'=[0{,}8053;\; -0{,}6574;\; -1{,}4016]$$

$$MSE=\frac{0{,}8053^2+(-0{,}6574)^2+(-1{,}4016)^2}{3}=1{,}0151$$

$$J=\frac{1{,}0151}{2}+0{,}3\cdot 0{,}0265=0{,}5155$$

$$dw_{2}=\frac{0{,}7568\cdot (-0{,}6574)+0{,}9181\cdot (-1{,}4016)}{3}=-0{,}5948$$

$$db=\frac{0{,}8053+(-0{,}6574)+(-1{,}4016)}{3}=-0{,}4179$$

$$v_1=0{,}9\cdot 0{,}0115-0{,}1\cdot (-0{,}2641)=0{,}0368$$

$$u_1=0{,}0000+0{,}0368=0{,}0368,\qquad w_1=\max(0{,}0368-0{,}03;\,0)=0{,}0068$$

$$v_b=0{,}9\cdot (-0{,}0372)-0{,}1\cdot (-0{,}4179)=0{,}0083$$

$$b=-0{,}0372+0{,}0083=-0{,}0289$$

Bảng: Cập nhật ở epoch 1, mini-batch 2 {#bang-ss-cap12 cot=1.5,2,2,2.3,2.4,2,2.4}
| Hệ số | Giá trị cũ | Đạo hàm | Vận tốc cũ | Vận tốc mới | Tạm | Sau cập nhật |
|---|---:|---:|---:|---:|---:|---:|
| $w_1$ | 0,0000 | −0,2641 | 0,0115 | 0,0368 | 0,0368 | 0,0068 |
| $w_2$ | 0,0000 | −0,5948 | 0,0133 | 0,0714 | 0,0714 | 0,0414 |
| $w_3$ | −0,0265 | 0,2606 | −0,0565 | −0,0769 | −0,1034 | −0,0734 |
| $w_4$ | 0,0000 | −0,4179 | 0,0186 | 0,0585 | 0,0585 | 0,0285 |
| $b$ | −0,0372 | −0,4179 | −0,0372 | 0,0083 | −0,0289 | −0,0289 |

#### Bước 6: Tính loss sau mỗi epoch và xét điều kiện dừng

Nhóm dùng tham số sau cả hai lần cập nhật để tính lại MSE và J trên sáu dòng train. Vì `early_stopping = False`, mã nguồn theo dõi J, không tách thêm dữ liệu. Chỉ khi J nhỏ hơn giá trị tốt nhất cũ trừ `tol` thì thay mốc tốt nhất và đặt bộ đếm về 0. Nếu không, tăng bộ đếm lên 1.

$$e=[-1{,}3240;\; -0{,}5848;\; -0{,}5848;\; 1{,}5102;\; 0{,}7982;\; 0{,}0876]$$

$$MSE=\frac{5{,}3624}{6}=0{,}8937,\qquad J=\frac{0{,}8937}{2}+0{,}3\cdot 0{,}1501=0{,}491901$$

Epoch 1 có J = 0,491901, nhỏ hơn mốc ban đầu là +∞. Bộ đếm bằng 0.

#### Kết quả trung gian của epoch 2

Giữ cả tham số và vận tốc cuối epoch 1. Các bảng dưới đây ghi kết quả theo thứ tự tính.

**Epoch 2, mini-batch 1: D3, D5, D1.**

Bảng: Dự đoán và sai số trước cập nhật {#bang-ss-du1 cot=2,5,4,4}
| Mã | Nhãn chuẩn hóa | Dự đoán | Sai số |
|---|---:|---:|---:|
| D3 | 0,6202 | 0,0354 | −0,5848 |
| D5 | −0,8682 | −0,0700 | 0,7982 |
| D1 | 1,3644 | 0,0403 | −1,3240 |

MSE = 0,9107; tổng trị tuyệt đối các trọng số = 0,1501; J = 0,5004.

Bảng: Cập nhật ở epoch 2, mini-batch 1 {#bang-ss-cap21 cot=1.5,2,2,2.3,2.4,2,2.4}
| Hệ số | Giá trị cũ | Đạo hàm | Vận tốc cũ | Vận tốc mới | Tạm | Sau cập nhật |
|---|---:|---:|---:|---:|---:|---:|
| $w_1$ | 0,0068 | −0,2386 | 0,0368 | 0,0569 | 0,0637 | 0,0337 |
| $w_2$ | 0,0414 | −0,5527 | 0,0714 | 0,1196 | 0,1610 | 0,1310 |
| $w_3$ | −0,0734 | 0,2583 | −0,0769 | −0,0950 | −0,1684 | −0,1384 |
| $w_4$ | 0,0285 | −0,3702 | 0,0585 | 0,0897 | 0,1182 | 0,0882 |
| $b$ | −0,0289 | −0,3702 | 0,0083 | 0,0445 | 0,0156 | 0,0156 |

**Epoch 2, mini-batch 2: D2, D4, D6.**

Bảng: Dự đoán và sai số trước cập nhật {#bang-ss-du2 cot=2,5,4,4}
| Mã | Nhãn chuẩn hóa | Dự đoán | Sai số |
|---|---:|---:|---:|
| D2 | 0,6202 | 0,2250 | −0,3952 |
| D4 | −1,6125 | −0,1229 | 1,4896 |
| D6 | −0,1240 | 0,0589 | 0,1829 |

MSE = 0,8028; tổng trị tuyệt đối các trọng số = 0,3914; J = 0,5188.

Bảng: Cập nhật ở epoch 2, mini-batch 2 {#bang-ss-cap22 cot=1.5,2,2,2.3,2.4,2,2.4}
| Hệ số | Giá trị cũ | Đạo hàm | Vận tốc cũ | Vận tốc mới | Tạm | Sau cập nhật |
|---|---:|---:|---:|---:|---:|---:|
| $w_1$ | 0,0337 | −0,0562 | 0,0569 | 0,0569 | 0,0906 | 0,0606 |
| $w_2$ | 0,1310 | −0,0651 | 0,1196 | 0,1141 | 0,2451 | 0,2151 |
| $w_3$ | −0,1384 | 0,5369 | −0,0950 | −0,1392 | −0,2777 | −0,2477 |
| $w_4$ | 0,0882 | −0,1012 | 0,0897 | 0,0909 | 0,1791 | 0,1491 |
| $b$ | 0,0156 | 0,4258 | 0,0445 | −0,0025 | 0,0130 | 0,0130 |

$$e=[-0{,}9807;\; -0{,}2556;\; -0{,}2556;\; 1{,}3778;\; 0{,}8044;\; 0{,}1994]$$

$$MSE=\frac{3{,}6778}{6}=0{,}6130,\qquad J=\frac{0{,}6130}{2}+0{,}3\cdot 0{,}6724=0{,}508218$$

Epoch 2 có J = 0,508218 > 0,491901 − 0,001000 = 0,490901. Bộ đếm bằng 1.

#### Kết quả trung gian đến khi dừng

Bảng: Hàm mất mát trên toàn bộ mẫu train {#bang-ss-lich cot=2,3,3,5,2.3}
| Epoch | MSE | J | Tốt nhất cũ − `tol` | Bộ đếm |
|---:|---:|---:|---:|---:|
| 1 | 0,893733 | 0,491901 | +∞ | 0 |
| 2 | 0,612968 | 0,508218 | 0,490901 | 1 |
| 3 | 0,340871 | 0,547701 | 0,490901 | 2 |
| 4 | 0,144894 | 0,651485 | 0,490901 | 3 |
| 5 | 0,062973 | 0,779215 | 0,490901 | 4 |
| 6 | 0,084944 | 0,909879 | 0,490901 | 5 |

Ở epoch 6, đã có 5 epoch liên tiếp không cải thiện đủ. Từ epoch 1 đến 5, MSE giảm nhưng mức phạt tăng làm J tăng. Ở epoch cuối, cả MSE và J đều tăng. Mã nguồn giữ hệ số cuối vì không bật `early_stopping` và quá trình tính không phân kỳ. Để đổi về đơn vị sao, nhóm nhân dự đoán chuẩn hóa với độ lệch chuẩn rồi cộng trung bình.

$$w=[0{,}1727;\; 0{,}8737;\; -1{,}3958;\; 0{,}4492],\qquad b=-0{,}3257$$

$$w^*=s_yw=[0{,}2321;\; 1{,}1740;\; -1{,}8755;\; 0{,}6036],\qquad b^*=s_y b+\bar y=2{,}7290$$

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Dòng 10537 của tập validation: “rooms very clean. service was great. wish they had movies to order on cable.”

Giữ nguyên từ vựng, idf và phân vị của train. Câu này có tf theo thứ tự “clean”, “great”, “not” là (1; 1; 0), có 2 lượt khen và 0 lượt chê.

$$u=[1{,}1542;\; 1{,}3365;\; 0{,}0000],\qquad \|u\|_2=1{,}7658$$

$$x_4=\frac{2-0}{2+0}/1=1{,}0000,\qquad x=[0{,}6536;\; 0{,}7568;\; 0{,}0000;\; 1{,}0000]$$

$$\hat y=xw^*+b^*=0{,}6536\cdot 0{,}2321+0{,}7568\cdot 1{,}1740+1{,}0000\cdot 0{,}6036+2{,}7290$$

$$\hat y=1{,}6438+2{,}7290=4{,}3727$$

$$\hat y_{\text{sao}}=\min(5;\,\max(1;\,4{,}3727))=4{,}3727$$

`ClipRegressor` giữ dự đoán trong khoảng từ 1 đến 5 sao. Khách chấm 5 sao, mô hình nhỏ dự đoán thấp hơn 0,6273 sao.

Nhóm đã đối chiếu với `TextFeatures`, `LassoRegressionGD` và `ClipRegressor`. Ma trận đặc trưng, lịch sử MSE và J, số epoch, trọng số, hệ số tự do và dự đoán trước và sau khi cắt đều khớp khi chạy một epoch, hai epoch và đến khi dừng.
