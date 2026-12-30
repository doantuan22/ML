### Dự đoán số sao với Lasso Regression

#### Mô tả dữ liệu đầu vào

Bài toán dự đoán số sao đánh giá khách sạn (`Rating`, từ 1 đến 5) từ nội dung `Review` bằng Lasso Regression. Dữ liệu chạy tay gồm 6 đánh giá tiếng Anh thật lấy từ tập train của `reviews_clean` (đủ mức 1–5 sao), biến đổi thành 3 đặc trưng TF-IDF (`clean`, `great`, `not`) và 1 đặc trưng cân bằng khen/chê (`can_bang_khen_che`):

Bảng: Đánh giá nguyên văn và chỉ số dòng sau tiền xử lý {#bang-ss-dl cot=1,2,11,1}
| Mã | Dòng | `Review` | Sao |
|---|---:|---|---:|
| D1 | 4206 | great hotel for the price you pay. very clean, good beds, great service. | 5 |
| D2 | 3268 | room was clean and staff was great. | 4 |
| D3 | 5020 | we had great rooms for price paid. very clean. would stay here again | 4 |
| D4 | 64311 | did not like how they handled my bill -- very questionable | 1 |
| D5 | 119644 | not clean. staff unattentive. rooms are small. will not stay here again. will not recommend. | 2 |
| D6 | 35059 | not great. clean, loud due to tenants, convenient to restaurants...you get what you pay for | 3 |

**Tham số** (chốt → chạy tay): `max_features`: 10.000 → 3; `min_df = 2`, `ngram_max = 2`; đặc trưng khen/chê: 4 → 1 (`can_bang_khen_che`); `batch_size`: 256 → 3; `alpha` $\alpha$: 0,000001 → 0,3 (ngưỡng $\eta\alpha$: 0,0000001 → 0,03); `learning_rate` $\eta=0,1$; `momentum` $\mu=0,9$; `random_state = 42`; `epochs = 200`; `tol = 0,001`; `n_iter_no_change = 5`.

#### Tiền xử lý

**TF-IDF** (`sublinear_tf = False`, `min_df = 2`, `max_features = 3`):

$$idf_j=1+\ln\frac{1+m}{1+df_j},\qquad u_{ij}=tf_{ij}\cdot idf_j,\qquad x_{ij}=\frac{u_{ij}}{\sqrt{\sum_{k=1}^3 u_{ik}^2}}$$

Bảng: Từ vựng học trên sáu đánh giá {#bang-ss-idf cot=4,3,3,4}
| Từ | Tổng tf | df | idf |
|---|---:|---:|---:|
| clean | 5 | 5 | 1,1542 |
| great | 5 | 4 | 1,3365 |
| not | 5 | 3 | 1,5596 |

$$idf_2=1+\ln\frac{1+6}{1+4}=1{,}3365,\qquad u_1=[1{,}1542;\; 2{,}6729;\; 0{,}0000]$$

$$\|u_1\|_2=\sqrt{1{,}1542^2+2{,}6729^2}=2{,}9115,\qquad x_{12}=\frac{2{,}6729}{2{,}9115}=0{,}9181$$

**Cân bằng khen, chê** (từ điển Hu & Liu) và **chuẩn hóa nhãn**:

$$r_i=\frac{a_i-c_i}{\max(a_i+c_i;\,1)},\qquad q=P_{99}(|r|),\qquad x_{i4}=\min(1;\,\max(-1;\,r_i/q))$$

$$q=P_{99}([0{,}0;\; 0{,}5;\; 1{,}0;\; 1{,}0;\; 1{,}0;\; 1{,}0])=1,\qquad r_6=\frac{3-1}{3+1}=0{,}5000,\qquad x_{64}=0{,}5000/1=0{,}5000$$

Bảng: Số lần xuất hiện và ma trận đầu vào X {#bang-ss-x cot=1,2.1,1.8,1.3,1.2,1.8,1.8,1.8,1.8}
| Mã | tf | L2 | Khen | Chê | clean | great | not | $x_4$ |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 1; 2; 0 | 2,9115 | 4 | 0 | 0,3964 | 0,9181 | 0,0000 | 1,0000 |
| D2 | 1; 1; 0 | 1,7658 | 2 | 0 | 0,6536 | 0,7568 | 0,0000 | 1,0000 |
| D3 | 1; 1; 0 | 1,7658 | 2 | 0 | 0,6536 | 0,7568 | 0,0000 | 1,0000 |
| D4 | 0; 0; 1 | 1,5596 | 1 | 1 | 0,0000 | 0,0000 | 1,0000 | 0,0000 |
| D5 | 1; 0; 3 | 4,8191 | 2 | 0 | 0,2395 | 0,0000 | 0,9709 | 1,0000 |
| D6 | 1; 1; 1 | 2,3560 | 3 | 1 | 0,4899 | 0,5673 | 0,6620 | 0,5000 |

$$\bar y=\frac{5+4+4+1+2+3}{6}=3{,}1667,\qquad s_y=\sqrt{\frac{\sum_i(y_i-\bar y)^2}{m}}=\sqrt{\frac{10{,}8333}{6}}=1{,}3437$$

$$y'_i=\frac{y_i-\bar y}{s_y},\quad y'_1=\frac{5-3{,}1667}{1{,}3437}=1{,}3644,\quad y'=[1{,}3644;\; 0{,}6202;\; 0{,}6202;\; -1{,}6125;\; -0{,}8682;\; -0{,}1240]$$

#### Bước 1: Khởi tạo

$$w=v_w=[0;\; 0;\; 0;\; 0],\qquad b=v_b=0$$

#### Bước 2: Tính giá trị dự đoán

$$\hat y'_i=\sum_{j=1}^4 x_{ij}w_j+b$$

**Epoch 1, mini-batch 1: D4, D3, D6.**

$$\hat y'_{4}=1{,}0000\cdot 0{,}0000+0{,}0000=0{,}0000$$

$$\hat y'=[0{,}0000;\; 0{,}0000;\; 0{,}0000],\qquad y'=[-1{,}6125;\; 0{,}6202;\; -0{,}1240]$$

#### Bước 3: Tính sai số và hàm mất mát

$$e_i=\hat y'_i-y'_i,\qquad MSE=\frac{1}{N}\sum_{i\in B}e_i^2,\qquad J=\frac{MSE}{2}+\alpha\sum_j|w_j|$$

$$e=\hat y'-y'=[1{,}6125;\; -0{,}6202;\; 0{,}1240],\qquad MSE=\frac{1{,}6125^2+(-0{,}6202)^2+0{,}1240^2}{3}=1{,}0000,\qquad J=\frac{1{,}0000}{2}+0{,}3\cdot 0{,}0000=0{,}5000$$

#### Bước 4: Tính đạo hàm phần MSE

$$dw=\frac{X_B^Te}{N},\qquad db=\frac{1}{N}\sum_{i\in B}e_i$$

$$dw_{3}=\frac{1{,}0000\cdot 1{,}6125+0{,}6620\cdot 0{,}1240}{3}=0{,}5649,\qquad db=\frac{1{,}6125+(-0{,}6202)+0{,}1240}{3}=0{,}3721$$

#### Bước 5: Cập nhật tham số và áp dụng Soft-thresholding

$$v_w\leftarrow\mu v_w-\eta\,dw,\quad u=w+v_w,\quad v_b\leftarrow\mu v_b-\eta\,db,\quad b\leftarrow b+v_b$$

$$w_j\leftarrow\mathrm{sign}(u_j)\max(|u_j|-\eta\alpha;\,0)$$

$$v_1=0{,}9\cdot 0{,}0000-0{,}1\cdot (-0{,}1149)=0{,}0115,\quad u_1=0{,}0000+0{,}0115=0{,}0115,\quad w_1=\max(0{,}0115-0{,}03;\,0)=0{,}0000$$

$$v_b=0{,}9\cdot 0{,}0000-0{,}1\cdot 0{,}3721=-0{,}0372,\qquad b=0{,}0000+(-0{,}0372)=-0{,}0372$$

Bảng: Cập nhật ở epoch 1, mini-batch 1 {#bang-ss-cap11 cot=1.5,2,2,2.2,2.2,2,2.2}
| Hệ số | Cũ | Đạo hàm | $v$ cũ | $v$ mới | Tạm | Sau |
|---|---:|---:|---:|---:|---:|---:|
| $w_1$ | 0,0000 | −0,1149 | 0,0000 | 0,0115 | 0,0115 | 0,0000 |
| $w_2$ | 0,0000 | −0,1330 | 0,0000 | 0,0133 | 0,0133 | 0,0000 |
| $w_3$ | 0,0000 | 0,5649 | 0,0000 | −0,0565 | −0,0565 | −0,0265 |
| $w_4$ | 0,0000 | −0,1861 | 0,0000 | 0,0186 | 0,0186 | 0,0000 |
| $b$ | 0,0000 | 0,3721 | 0,0000 | −0,0372 | −0,0372 | −0,0372 |

#### Lặp Bước 2 đến Bước 5 cho mini-batch thứ hai

**Epoch 1, mini-batch 2: D5, D2, D1.**

$$\hat y'_{5}=0{,}9709\cdot (-0{,}0265)+(-0{,}0372)=-0{,}0629$$

$$\hat y'=[-0{,}0629;\; -0{,}0372;\; -0{,}0372],\qquad y'=[-0{,}8682;\; 0{,}6202;\; 1{,}3644]$$

$$e=\hat y'-y'=[0{,}8053;\; -0{,}6574;\; -1{,}4016],\qquad MSE=\frac{0{,}8053^2+(-0{,}6574)^2+(-1{,}4016)^2}{3}=1{,}0151,\qquad J=\frac{1{,}0151}{2}+0{,}3\cdot 0{,}0265=0{,}5155$$

$$dw_{2}=\frac{0{,}7568\cdot (-0{,}6574)+0{,}9181\cdot (-1{,}4016)}{3}=-0{,}5948,\qquad db=\frac{0{,}8053+(-0{,}6574)+(-1{,}4016)}{3}=-0{,}4179$$

$$v_1=0{,}9\cdot 0{,}0115-0{,}1\cdot (-0{,}2641)=0{,}0368,\quad u_1=0{,}0000+0{,}0368=0{,}0368,\quad w_1=\max(0{,}0368-0{,}03;\,0)=0{,}0068$$

$$v_b=0{,}9\cdot (-0{,}0372)-0{,}1\cdot (-0{,}4179)=0{,}0083,\qquad b=-0{,}0372+0{,}0083=-0{,}0289$$

Bảng: Cập nhật ở epoch 1, mini-batch 2 {#bang-ss-cap12 cot=1.5,2,2,2.2,2.2,2,2.2}
| Hệ số | Cũ | Đạo hàm | $v$ cũ | $v$ mới | Tạm | Sau |
|---|---:|---:|---:|---:|---:|---:|
| $w_1$ | 0,0000 | −0,2641 | 0,0115 | 0,0368 | 0,0368 | 0,0068 |
| $w_2$ | 0,0000 | −0,5948 | 0,0133 | 0,0714 | 0,0714 | 0,0414 |
| $w_3$ | −0,0265 | 0,2606 | −0,0565 | −0,0769 | −0,1034 | −0,0734 |
| $w_4$ | 0,0000 | −0,4179 | 0,0186 | 0,0585 | 0,0585 | 0,0285 |
| $b$ | −0,0372 | −0,4179 | −0,0372 | 0,0083 | −0,0289 | −0,0289 |

#### Bước 6: Tính loss sau mỗi epoch và xét điều kiện dừng

$$e=[-1{,}3240;\; -0{,}5848;\; -0{,}5848;\; 1{,}5102;\; 0{,}7982;\; 0{,}0876],\qquad MSE=\frac{5{,}3624}{6}=0{,}8937,\qquad J=\frac{0{,}8937}{2}+0{,}3\cdot 0{,}1501=0{,}491901$$

Epoch 1: $J = 0,491901 < +\infty$, bộ đếm = 0.

#### Kết quả trung gian của epoch 2

**Epoch 2, mini-batch 1: D3, D5, D1.**

Bảng: Dự đoán và sai số trước cập nhật {#bang-ss-du1 cot=2,5,4,4}
| Mã | Nhãn chuẩn hóa | Dự đoán | Sai số |
|---|---:|---:|---:|
| D3 | 0,6202 | 0,0354 | −0,5848 |
| D5 | −0,8682 | −0,0700 | 0,7982 |
| D1 | 1,3644 | 0,0403 | −1,3240 |

MSE = 0,9107, $\sum|w_j| = 0,1501$, $J = 0,5004$.

Bảng: Cập nhật ở epoch 2, mini-batch 1 {#bang-ss-cap21 cot=1.5,2,2,2.2,2.2,2,2.2}
| Hệ số | Cũ | Đạo hàm | $v$ cũ | $v$ mới | Tạm | Sau |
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

MSE = 0,8028, $\sum|w_j| = 0,3914$, $J = 0,5188$.

Bảng: Cập nhật ở epoch 2, mini-batch 2 {#bang-ss-cap22 cot=1.5,2,2,2.2,2.2,2,2.2}
| Hệ số | Cũ | Đạo hàm | $v$ cũ | $v$ mới | Tạm | Sau |
|---|---:|---:|---:|---:|---:|---:|
| $w_1$ | 0,0337 | −0,0562 | 0,0569 | 0,0569 | 0,0906 | 0,0606 |
| $w_2$ | 0,1310 | −0,0651 | 0,1196 | 0,1141 | 0,2451 | 0,2151 |
| $w_3$ | −0,1384 | 0,5369 | −0,0950 | −0,1392 | −0,2777 | −0,2477 |
| $w_4$ | 0,0882 | −0,1012 | 0,0897 | 0,0909 | 0,1791 | 0,1491 |
| $b$ | 0,0156 | 0,4258 | 0,0445 | −0,0025 | 0,0130 | 0,0130 |

$$e=[-0{,}9807;\; -0{,}2556;\; -0{,}2556;\; 1{,}3778;\; 0{,}8044;\; 0{,}1994],\qquad MSE=\frac{3{,}6778}{6}=0{,}6130,\qquad J=\frac{0{,}6130}{2}+0{,}3\cdot 0{,}6724=0{,}508218$$

Epoch 2: $J = 0,508218 > 0,491901 - 0,001000 = 0,490901$, bộ đếm = 1.

#### Kết quả trung gian đến khi dừng

Bảng: Hàm mất mát trên toàn bộ mẫu train {#bang-ss-lich cot=2,3,3,5,2}
| Epoch | MSE | J | Tốt nhất cũ − `tol` | Đếm |
|---:|---:|---:|---:|---:|
| 1 | 0,893733 | 0,491901 | +∞ | 0 |
| 2 | 0,612968 | 0,508218 | 0,490901 | 1 |
| 3 | 0,340871 | 0,547701 | 0,490901 | 2 |
| 4 | 0,144894 | 0,651485 | 0,490901 | 3 |
| 5 | 0,062973 | 0,779215 | 0,490901 | 4 |
| 6 | 0,084944 | 0,909879 | 0,490901 | 5 |

Dừng ở epoch 6 (bộ đếm = 5). Quy đổi về đơn vị sao:

$$w=[0{,}1727;\; 0{,}8737;\; -1{,}3958;\; 0{,}4492],\quad b=-0{,}3257,\qquad w^*=s_yw=[0{,}2321;\; 1{,}1740;\; -1{,}8755;\; 0{,}6036],\quad b^*=s_y b+\bar y=2{,}7290$$

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Với đánh giá mới, mô hình trích xuất vector đặc trưng $x$ theo bộ biến đổi của tập train, nhân với trọng số đã quy đổi về thang sao ($\hat y = xw^* + b^*$; đặc trưng bị phạt L1 về 0 không đóng góp vào dự đoán) rồi cắt kết quả về đoạn $[1; 5]$ qua `ClipRegressor`. Minh họa trên dòng 10537: “rooms very clean. service was great. wish they had movies to order on cable.” (tf = (1; 1; 0), khen = 2, chê = 0, thực tế = 5 sao):

$$u=[1{,}1542;\; 1{,}3365;\; 0{,}0000],\qquad \|u\|_2=1{,}7658,\qquad x_4=\frac{2-0}{2+0}/1=1{,}0000,\qquad x=[0{,}6536;\; 0{,}7568;\; 0{,}0000;\; 1{,}0000]$$

$$\hat y=xw^*+b^*=0{,}6536\cdot 0{,}2321+0{,}7568\cdot 1{,}1740+1{,}0000\cdot 0{,}6036+2{,}7290=1{,}6438+2{,}7290=4{,}3727$$

$$\hat y_{\text{sao}}=\min(5;\,\max(1;\,4{,}3727))=4{,}3727$$

Dự đoán 4,3727 sao (lệch 0,6273 sao). Khớp `TextFeatures`, `LassoRegressionGD`, `ClipRegressor`.
