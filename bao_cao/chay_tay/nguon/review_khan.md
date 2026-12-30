### Nhận diện đánh giá khẩn với Logistic Regression

#### Mô tả dữ liệu đầu vào

Task 5 (Cần phản hồi gấp) nhận diện đánh giá khách sạn cần phản hồi gấp (nhãn nhị phân `urgent`: 1 khi `Rating = 1`, 0 khi `Rating ≥ 2`; đánh giá 2 sao là không khẩn) bằng Logistic Regression trên đặc trưng TF-IDF. Dữ liệu chạy tay gồm 6 đánh giá được chọn theo chỉ số dòng trong tập train của `reviews_clean`: 3 đánh giá 1 sao (`urgent = 1`) và 3 đánh giá 4–5 sao (`urgent = 0`), mỗi đánh giá từ 5 đến 15 từ, chọn để sau `min_df = 3` còn đúng 4 từ (`great`, `hotel`, `is`, `not`) và `max_features` thu nhỏ còn 4 giữ đủ 4 từ:

Bảng: 6 đánh giá train dùng cho bản chạy tay {#bang-ct-lr-du-lieu cot=1.0,1.4,9.6,0.9,1.2,1.2}
| Mã | Dòng | Review (nguyên văn) | Từ | `Rating` | `urgent` |
|:---:|---|---|---:|:---:|:---:|
| Đ1 | 14283 | great food- especially the breakfast buffet. pool is nice and service is quick and accomodating. | 15 | 5 | 0 |
| Đ2 | 55150 | the hotel was small, old and dirty. i could not wait to check out | 14 | 1 | 1 |
| Đ3 | 74304 | very noisy hotel!!!!!next to e.r.,lots of sirens!!!!!!tiny bathroom,not very clean!!!!!! | 10 | 1 | 1 |
| Đ4 | 108210 | new lounge is great. friendly staff. soft bed. lots of shopping near by. stay here. | 15 | 5 | 0 |
| Đ5 | 137415 | staff is nice, but completely incompetent. would not recommend this hotel. | 11 | 1 | 1 |
| Đ6 | 137991 | great location has a starbucks bar has great drinks great service loved it!! | 13 | 4 | 0 |

Bảng: Cấu hình huấn luyện {#bang-ct-lr-tham-so cot=2.2,2.4,2.4,4.6}
| Tham số | Mô hình đã chốt | Chạy tay | Ghi chú |
|---|---|---|---|
| Số đánh giá train | 105.000 | 6 | thu nhỏ mẫu để chạy tay; chọn thủ công 3 đánh giá 1 sao và 3 đánh giá 4–5 sao |
| `max_features` | 20.000 | 4 | thu nhỏ số từ TF-IDF vì mẫu chỉ có 6 đánh giá; mẫu được chọn để giữ đủ 4 từ sau `min_df` |
| `min_df` | 3 | 3 | giữ nguyên |
| `ngram_max` | 2 | 2 | giữ nguyên |
| `sublinear_tf` | true | true | giữ nguyên |
| Đặc trưng văn bản bổ sung | không có | không có | `them_khen_che = them_phu_dinh = them_do_dai = false` |
| `learning_rate` $\eta$ | 0,5 | 0,5 | giữ nguyên |
| `lr_schedule` | adaptive | adaptive | giữ nguyên |
| `power_t` | 0,5 | 0,5 | không dùng vì `lr_schedule = adaptive` |
| `epochs` | 200 | 200 | giữ nguyên; dừng ở epoch 88 |
| `batch_size` | 256 | 3 | thu nhỏ còn 2 mini-batch 3 đánh giá vì mẫu có 6 dòng |
| `momentum` $\mu$ | 0,9 | 0,9 | giữ nguyên |
| `early_stopping` | false | false | không dùng nhánh holdout |
| `validation_fraction` | 0,1 | 0,1 | chỉ dùng khi `early_stopping = true` |
| `n_iter_no_change` | 5 | 5 | giữ nguyên |
| `tol` | 0,0001 | 0,0001 | giữ nguyên |
| `fit_intercept` | true | true | giữ nguyên |
| `shuffle` | true | true | giữ nguyên |
| `random_state` | 42 | 42 | giữ nguyên |
| `alpha` $\alpha$ | 0,00001 | 0,00001 | giữ nguyên; Regularization L2 vì `l1_ratio = 0` |
| `l1_ratio` | 0 | 0 | Regularization L2 |
| `class_weight` | None | None | giữ nguyên |
| `threshold` | 0,13664835300496603 | 0,13664835300496603 | gắn cờ khẩn khi xác suất ≥ `threshold`; chọn trên validation để recall lớp khẩn ≥ 0,90 |

Các phép tính dùng số chưa làm tròn. Khi thay số đã hiển thị, chữ số cuối có thể lệch một đơn vị.

Ký hiệu $\eta$ chỉ learning rate, $\alpha$ chỉ độ mạnh Regularization. So với tài liệu môn học, mã nguồn mở rộng bằng Mini-batch Gradient Descent, xáo trộn trước mỗi epoch, Momentum, Regularization L2 và lịch adaptive.

#### Tiền xử lý: TF-IDF

$$tf_{t,d} = \text{số lần } t \text{ xuất hiện trong đánh giá } d, \qquad \bar{tf}_{t,d} = \begin{cases} 1 + \ln(tf_{t,d}) & \text{nếu } tf_{t,d} > 0 \\ 0 & \text{nếu } tf_{t,d} = 0 \end{cases}$$

$$idf_t = \ln\left(\frac{1 + m}{1 + df_t}\right) + 1, \qquad x_{t,d} = \frac{\bar{tf}_{t,d} \cdot idf_t}{\sqrt{\sum_{k} \left(\bar{tf}_{k,d} \cdot idf_k\right)^2}}$$

Bảng: Từ vựng còn lại sau `min_df = 3` {#bang-ct-lr-tu-vung cot=2.2,1.1,4.2,2.0,2.2}
| Từ | df | Xuất hiện trong | Tổng tf | idf |
|---|:---:|---|---:|---:|
| `great` | 3 | Đ1, Đ4, Đ6 | 5 | 1,5596 |
| `hotel` | 3 | Đ2, Đ3, Đ5 | 3 | 1,5596 |
| `is` | 3 | Đ1, Đ4, Đ5 | 4 | 1,5596 |
| `not` | 3 | Đ2, Đ3, Đ5 | 3 | 1,5596 |

Bảng: Ma trận TF-IDF của 6 đánh giá {#bang-ct-lr-tfidf cot=1.2,1.6,1.6,1.6,1.6,1.4}
| Mã | `great` | `hotel` | `is` | `not` | `urgent` |
|:---:|---:|---:|---:|---:|:---:|
| Đ1 | 0,5085 | 0,0000 | 0,8610 | 0,0000 | 0 |
| Đ2 | 0,0000 | 0,7071 | 0,0000 | 0,7071 | 1 |
| Đ3 | 0,0000 | 0,7071 | 0,0000 | 0,7071 | 1 |
| Đ4 | 0,7071 | 0,0000 | 0,7071 | 0,0000 | 0 |
| Đ5 | 0,0000 | 0,5774 | 0,5774 | 0,5774 | 1 |
| Đ6 | 1,0000 | 0,0000 | 0,0000 | 0,0000 | 0 |

Ví dụ **Đ2** (55150) và **Đ6** ($tf_{great} = 3$):

$$tf_{great,\text{Đ2}} = 0,\quad tf_{hotel,\text{Đ2}} = 1,\quad tf_{is,\text{Đ2}} = 0,\quad tf_{not,\text{Đ2}} = 1$$

$$idf_{hotel} = \ln\left(\frac{1 + 6}{1 + 3}\right) + 1 = 1{,}5596,\quad idf_{not} = \ln\left(\frac{1 + 6}{1 + 3}\right) + 1 = 1{,}5596, \quad \|x_{\cdot,\text{Đ2}}\|_2 = \sqrt{(1{,}0000 \times 1{,}5596)^2 + (1{,}0000 \times 1{,}5596)^2} = 2{,}2056$$

$$x_{\cdot,\text{Đ2}} = \frac{1}{2{,}2056}\,[0{,}0000;\; 1{,}5596;\; 0{,}0000;\; 1{,}5596] = [0{,}0000;\; 0{,}7071;\; 0{,}0000;\; 0{,}7071]$$

$$\bar{tf}_{great,\text{Đ6}} = 1 + \ln 3 = 2{,}0986, \quad x_{great,\text{Đ6}} = \frac{2{,}0986 \times 1{,}5596}{2{,}0986 \times 1{,}5596} = 1{,}0000$$

#### Bước 1: Khởi tạo tham số

$$w^{(0)} = [0;\; 0;\; 0;\; 0],\quad b^{(0)} = 0,\qquad v_w^{(0)} = [0;\; 0;\; 0;\; 0],\quad v_b^{(0)} = 0$$

Hoán vị (`default_rng(42)`): Epoch 1 = $[3;\; 2;\; 5;\; 4;\; 1;\; 0]$ (MB1: Đ4, Đ3, Đ6; MB2: Đ5, Đ2, Đ1); Epoch 2 = $[2;\; 4;\; 0;\; 1;\; 3;\; 5]$ (MB1: Đ3, Đ5, Đ1; MB2: Đ2, Đ4, Đ6).

#### Bước 2: Tính z và xác suất dự đoán bằng Sigmoid

$$z_i = x_i \cdot w + b = \sum_{j=1}^{4} x_{i,j} w_j + b, \qquad \hat{y}_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}$$

**Epoch 1, MB1** (Đ4, Đ3, Đ6):

$$z = X_b w^{(0)} + b^{(0)} = [0{,}0000;\; 0{,}0000;\; 0{,}0000], \qquad \hat{y} = \sigma(z) = [0{,}5000;\; 0{,}5000;\; 0{,}5000]$$

**Epoch 1, MB2** (Đ5, Đ2, Đ1; $w = [-0{,}1423;\; 0{,}0589;\; -0{,}0589;\; 0{,}0589]$, $b = -0{,}0833$):

$$z = X_b w + b = [-0{,}0493;\; 0{,}0000;\; -0{,}2064], \qquad \hat{y} = \sigma(z) = [0{,}4877;\; 0{,}5000;\; 0{,}4486]$$

#### Bước 3: Hàm mất mát BCE

Mã nguồn tính BCE trên toàn bộ $m$ đánh giá train sau mỗi epoch (thay số ở Bước 6). Xác suất được chặn trong đoạn $[10^{-15};\; 1-10^{-15}]$ trước khi lấy logarit để tránh $\ln 0$.

$$p_i = \min\left(1-10^{-15};\ \max(10^{-15};\ \hat{y}_i)\right), \qquad BCE = -\frac{1}{m}\sum_{i=1}^{m}\left[y_i \ln p_i + (1 - y_i)\ln(1 - p_i)\right]$$

#### Bước 4: Đạo hàm dw, db (có Regularization L2)

Mỗi mini-batch có $m_b$ đánh giá. Regularization L2 chỉ tác động lên $w$, không tác động lên $b$.

$$e_i = \hat{y}_i - y_i, \qquad dw = \frac{1}{m_b} X_b^{\top} e + \alpha w, \qquad db = \frac{1}{m_b}\sum_{i=1}^{m_b} e_i$$

**Epoch 1, MB1:**

$$e = \hat{y} - y = [0{,}5000;\; 0{,}5000;\; 0{,}5000] - [0;\; 1;\; 0] = [0{,}5000;\; -0{,}5000;\; 0{,}5000]$$

$$X_b^{\top} e = [0{,}8536;\; -0{,}3536;\; 0{,}3536;\; -0{,}3536],\qquad \alpha w^{(0)} = [0;\; 0;\; 0;\; 0]$$

$$dw = \frac{1}{3}\, [0{,}8536;\; -0{,}3536;\; 0{,}3536;\; -0{,}3536] + \alpha w = [0{,}2845;\; -0{,}1179;\; 0{,}1179;\; -0{,}1179]$$

$$db = \frac{1}{3}\left(0{,}5000 + (-0{,}5000) + 0{,}5000\right) = 0{,}1667$$

**Epoch 1, MB2:**

$$e = \hat{y} - y = [0{,}4877;\; 0{,}5000;\; 0{,}4486] - [1;\; 1;\; 0] = [-0{,}5123;\; -0{,}5000;\; 0{,}4486]$$

$$X_b^{\top} e = [0{,}2281;\; -0{,}6493;\; 0{,}0905;\; -0{,}6493],\qquad \frac{1}{3}\, X_b^{\top} e = [0{,}0760;\; -0{,}2164;\; 0{,}0302;\; -0{,}2164],\qquad \alpha w = [-0{,}000001;\; 0{,}000001;\; -0{,}000001;\; 0{,}000001]$$

$$dw = \frac{1}{3}\, [0{,}2281;\; -0{,}6493;\; 0{,}0905;\; -0{,}6493] + \alpha w = [0{,}0760;\; -0{,}2164;\; 0{,}0301;\; -0{,}2164]$$

$$db = \frac{1}{3}\left((-0{,}5123) + (-0{,}5000) + 0{,}4486\right) = -0{,}1879$$

#### Bước 5: Cập nhật tham số với Momentum

$$v_w \leftarrow \mu\, v_w - \eta\, dw,\quad w \leftarrow w + v_w, \qquad v_b \leftarrow \mu\, v_b - \eta\, db,\quad b \leftarrow b + v_b$$

**Epoch 1, MB1:**

$$v_w = 0{,}9 \cdot [0{,}0000;\; 0{,}0000;\; 0{,}0000;\; 0{,}0000] - 0{,}5 \cdot [0{,}2845;\; -0{,}1179;\; 0{,}1179;\; -0{,}1179] = [-0{,}1423;\; 0{,}0589;\; -0{,}0589;\; 0{,}0589]$$

$$w = [0{,}0000;\; 0{,}0000;\; 0{,}0000;\; 0{,}0000] + v_w = [-0{,}1423;\; 0{,}0589;\; -0{,}0589;\; 0{,}0589]$$

$$v_b = 0{,}9 \cdot 0 - 0{,}5 \cdot 0{,}1667 = -0{,}0833,\qquad b = 0 + (-0{,}0833) = -0{,}0833$$

**Epoch 1, MB2:**

$$v_w = 0{,}9 \cdot [-0{,}1423;\; 0{,}0589;\; -0{,}0589;\; 0{,}0589] - 0{,}5 \cdot [0{,}0760;\; -0{,}2164;\; 0{,}0301;\; -0{,}2164] = [-0{,}1661;\; 0{,}1613;\; -0{,}0681;\; 0{,}1613]$$

$$w = [-0{,}1423;\; 0{,}0589;\; -0{,}0589;\; 0{,}0589] + v_w = [-0{,}3083;\; 0{,}2202;\; -0{,}1270;\; 0{,}2202]$$

$$v_b = 0{,}9 \cdot (-0{,}0833) - 0{,}5 \cdot (-0{,}1879) = 0{,}0190,\qquad b = -0{,}0833 + 0{,}0190 = -0{,}0644$$

#### Bước 6: Loss sau epoch, hàm mục tiêu J và quy tắc adaptive

$$J = BCE + \frac{\alpha}{2}\sum_{j=1}^{4} w_j^2$$

$J$ được coi là cải thiện khi $J < J_{best} - tol$ với $tol = 0{,}0001$. Sau 5 epoch liên tiếp không cải thiện, chia $\eta$ cho 5 nếu $\eta/5 > 10^{-6}$, ngược lại dừng. Bộ đếm trở về 0 khi $J$ cải thiện hoặc khi $\eta$ giảm.

**Epoch 1** ($y = [0;\; 1;\; 1;\; 0;\; 1;\; 0]$; $J_{best} = 0{,}563480$, bộ đếm bằng 0):

$$z = [-0{,}3305;\; 0{,}2470;\; 0{,}2470;\; -0{,}3722;\; 0{,}1165;\; -0{,}3727]$$

$$\hat{y} = [0{,}4181;\; 0{,}5614;\; 0{,}5614;\; 0{,}4080;\; 0{,}5291;\; 0{,}4079]$$

$$BCE = -\frac{1}{6}\left[\ln(1 - 0{,}4181) + \ln 0{,}5614 + \ln 0{,}5614 + \ln(1 - 0{,}4080) + \ln 0{,}5291 + \ln(1 - 0{,}4079)\right] = 0{,}563479$$

$$J = 0{,}563479 + 0{,}000001 = 0{,}563480$$

**Epoch 2** ($w = [-0{,}7698;\; 0{,}7196;\; -0{,}3171;\; 0{,}7196]$, $b = 0{,}0502$; $J_{best} = 0{,}370179$, bộ đếm bằng 0):

$$z = [-0{,}6143;\; 1{,}0679;\; 1{,}0679;\; -0{,}7183;\; 0{,}6981;\; -0{,}7196]$$

$$\hat{y} = [0{,}3511;\; 0{,}7442;\; 0{,}7442;\; 0{,}3278;\; 0{,}6678;\; 0{,}3275]$$

$$BCE = -\frac{1}{6}\left[\ln(1 - 0{,}3511) + \ln 0{,}7442 + \ln 0{,}7442 + \ln(1 - 0{,}3278) + \ln 0{,}6678 + \ln(1 - 0{,}3275)\right] = 0{,}370170$$

$$J = 0{,}370170 + 0{,}000009 = 0{,}370179$$

Bảng: Epoch 2: $z$, xác suất và sai số của từng đánh giá {#bang-ct-lr-e2-mau cot=1.3,1.2,1.0,1.6,1.6,1.6}
| MB | Mã | $y_i$ | $z_i$ | $\hat{y}_i$ | $e_i$ |
|:---:|:---:|:---:|---:|---:|---:|
| MB 1 | Đ3 | 1 | 0,2470 | 0,5614 | −0,4386 |
| MB 1 | Đ5 | 1 | 0,1165 | 0,5291 | −0,4709 |
| MB 1 | Đ1 | 0 | −0,3305 | 0,4181 | 0,4181 |
| MB 2 | Đ2 | 1 | 0,6884 | 0,6656 | −0,3344 |
| MB 2 | Đ4 | 0 | −0,4577 | 0,3875 | 0,3875 |
| MB 2 | Đ6 | 0 | −0,4586 | 0,3873 | 0,3873 |

Bảng: Epoch 2: đạo hàm $dw$ và $db$ của hai mini-batch {#bang-ct-lr-e2-dh cot=3.2,1.5,1.5,1.5,1.5,1.5}
| Mini-batch | $dw_{great}$ | $dw_{hotel}$ | $dw_{is}$ | $dw_{not}$ | $db$ |
|---|---:|---:|---:|---:|---:|
| MB 1 (Đ3, Đ5, Đ1) | 0,0709 | −0,1940 | 0,0294 | −0,1940 | −0,1638 |
| MB 2 (Đ2, Đ4, Đ6) | 0,2204 | −0,0788 | 0,0913 | −0,0788 | 0,1468 |

Bảng: Epoch 2, mini-batch 1: cập nhật Momentum {#bang-ct-lr-e2-capnhat1 cot=1.8,2.2,2.2,2.2,2.2,2.2}
| Tham số | Trước | $v$ trước | $dw$ / $db$ | $v$ sau | Sau |
|---|---:|---:|---:|---:|---:|
| `great` | −0,3083 | −0,1661 | 0,0709 | −0,1849 | −0,4932 |
| `hotel` | 0,2202 | 0,1613 | −0,1940 | 0,2421 | 0,4623 |
| `is` | −0,1270 | −0,0681 | 0,0294 | −0,0760 | −0,2030 |
| `not` | 0,2202 | 0,1613 | −0,1940 | 0,2421 | 0,4623 |
| `b` | −0,0644 | 0,0190 | −0,1638 | 0,0990 | 0,0346 |

Bảng: Epoch 2, mini-batch 2: cập nhật Momentum {#bang-ct-lr-e2-capnhat2 cot=1.8,2.2,2.2,2.2,2.2,2.2}
| Tham số | Trước | $v$ trước | $dw$ / $db$ | $v$ sau | Sau |
|---|---:|---:|---:|---:|---:|
| `great` | −0,4932 | −0,1849 | 0,2204 | −0,2766 | −0,7698 |
| `hotel` | 0,4623 | 0,2421 | −0,0788 | 0,2573 | 0,7196 |
| `is` | −0,2030 | −0,0760 | 0,0913 | −0,1141 | −0,3171 |
| `not` | 0,4623 | 0,2421 | −0,0788 | 0,2573 | 0,7196 |
| `b` | 0,0346 | 0,0990 | 0,1468 | 0,0157 | 0,0502 |

#### Kết quả trung gian đến khi dừng

Bảng: Lịch sử từng epoch {#bang-ct-lr-lichsu cot=1.1,1.6,1.6,1.6,1.6,1.3,3.0}
| Epoch | $\eta$ | BCE | J | J tốt nhất | Bộ đếm | Ghi chú |
|:---:|---:|---:|---:|---:|---:|---|
| 1 | 0,5 | 0,563479 | 0,563480 | 0,563480 | 0 | Cải thiện |
| 2 | 0,5 | 0,370170 | 0,370179 | 0,370179 | 0 | Cải thiện |
| 3 | 0,5 | 0,215192 | 0,215220 | 0,215220 | 0 | Cải thiện |
| 4 | 0,5 | 0,119085 | 0,119144 | 0,119144 | 0 | Cải thiện |
| 5 | 0,5 | 0,067536 | 0,067635 | 0,067635 | 0 | Cải thiện |
| 6 | 0,5 | 0,041773 | 0,041915 | 0,041915 | 0 | Cải thiện |
| 7 | 0,5 | 0,028059 | 0,028244 | 0,028244 | 0 | Cải thiện |
| 8 | 0,5 | 0,020093 | 0,020320 | 0,020320 | 0 | Cải thiện |
| 9 | 0,5 | 0,015144 | 0,015408 | 0,015408 | 0 | Cải thiện |
| 10 | 0,5 | 0,011846 | 0,012144 | 0,012144 | 0 | Cải thiện |
| 11 | 0,5 | 0,009621 | 0,009949 | 0,009949 | 0 | Cải thiện |
| 12 | 0,5 | 0,008068 | 0,008423 | 0,008423 | 0 | Cải thiện |
| 13 | 0,5 | 0,006974 | 0,007352 | 0,007352 | 0 | Cải thiện |
| 14 | 0,5 | 0,006166 | 0,006563 | 0,006563 | 0 | Cải thiện |
| 15 | 0,5 | 0,005554 | 0,005967 | 0,005967 | 0 | Cải thiện |
| 16 | 0,5 | 0,005071 | 0,005499 | 0,005499 | 0 | Cải thiện |
| 17 | 0,5 | 0,004697 | 0,005137 | 0,005137 | 0 | Cải thiện |
| 18 | 0,5 | 0,004401 | 0,004852 | 0,004852 | 0 | Cải thiện |
| 19 | 0,5 | 0,004170 | 0,004629 | 0,004629 | 0 | Cải thiện |
| 20 | 0,5 | 0,003982 | 0,004449 | 0,004449 | 0 | Cải thiện |
| 21 | 0,5 | 0,003828 | 0,004301 | 0,004301 | 0 | Cải thiện |
| 22 | 0,5 | 0,003699 | 0,004179 | 0,004179 | 0 | Cải thiện |
| 23 | 0,5 | 0,003588 | 0,004073 | 0,004073 | 0 | Cải thiện |
| 24 | 0,5 | 0,003497 | 0,003986 | 0,004073 | 1 | Không cải thiện |
| 25 | 0,5 | 0,003418 | 0,003911 | 0,003911 | 0 | Cải thiện |
| 26 | 0,5 | 0,003348 | 0,003844 | 0,003911 | 1 | Không cải thiện |
| 27 | 0,5 | 0,003288 | 0,003788 | 0,003788 | 0 | Cải thiện |
| 28 | 0,5 | 0,003233 | 0,003736 | 0,003788 | 1 | Không cải thiện |
| 29 | 0,5 | 0,003186 | 0,003691 | 0,003788 | 2 | Không cải thiện |
| 30 | 0,5 | 0,003143 | 0,003651 | 0,003651 | 0 | Cải thiện |
| 31 | 0,5 | 0,003103 | 0,003613 | 0,003651 | 1 | Không cải thiện |
| 32 | 0,5 | 0,003067 | 0,003579 | 0,003651 | 2 | Không cải thiện |
| 33 | 0,5 | 0,003033 | 0,003547 | 0,003547 | 0 | Cải thiện |
| 34 | 0,5 | 0,003000 | 0,003517 | 0,003547 | 1 | Không cải thiện |
| 35 | 0,5 | 0,002971 | 0,003489 | 0,003547 | 2 | Không cải thiện |
| 36 | 0,5 | 0,002942 | 0,003462 | 0,003547 | 3 | Không cải thiện |
| 37 | 0,5 | 0,002914 | 0,003435 | 0,003435 | 0 | Cải thiện |
| 38 | 0,5 | 0,002887 | 0,003410 | 0,003435 | 1 | Không cải thiện |
| 39 | 0,5 | 0,002861 | 0,003386 | 0,003435 | 2 | Không cải thiện |
| 40 | 0,5 | 0,002837 | 0,003364 | 0,003435 | 3 | Không cải thiện |
| 41 | 0,5 | 0,002814 | 0,003342 | 0,003435 | 4 | Không cải thiện |
| 42 | 0,5 | 0,002790 | 0,003320 | 0,003320 | 0 | Cải thiện |
| 43 | 0,5 | 0,002768 | 0,003299 | 0,003320 | 1 | Không cải thiện |
| 44 | 0,5 | 0,002747 | 0,003280 | 0,003320 | 2 | Không cải thiện |
| 45 | 0,5 | 0,002726 | 0,003260 | 0,003320 | 3 | Không cải thiện |
| 46 | 0,5 | 0,002705 | 0,003241 | 0,003320 | 4 | Không cải thiện |
| 47 | 0,5 | 0,002685 | 0,003223 | 0,003320 | 5 | Giảm η → 0,1 |
| 48 | 0,1 | 0,002667 | 0,003206 | 0,003206 | 0 | Cải thiện (J tốt nhất) |
| 49 | 0,1 | 0,002652 | 0,003192 | 0,003206 | 1 | Không cải thiện |
| 50 | 0,1 | 0,002639 | 0,003180 | 0,003206 | 2 | Không cải thiện |
| 51 | 0,1 | 0,002628 | 0,003169 | 0,003206 | 3 | Không cải thiện |
| 52 | 0,1 | 0,002618 | 0,003161 | 0,003206 | 4 | Không cải thiện |
| 53 | 0,1 | 0,002610 | 0,003153 | 0,003206 | 5 | Giảm η → 0,02 |
| 54 | 0,02 | 0,002603 | 0,003146 | 0,003206 | 1 | Không cải thiện |
| 55 | 0,02 | 0,002597 | 0,003141 | 0,003206 | 2 | Không cải thiện |
| 56 | 0,02 | 0,002592 | 0,003136 | 0,003206 | 3 | Không cải thiện |
| 57 | 0,02 | 0,002588 | 0,003132 | 0,003206 | 4 | Không cải thiện |
| 58 | 0,02 | 0,002584 | 0,003129 | 0,003206 | 5 | Giảm η → 0,004 |
| 59 | 0,004 | 0,002582 | 0,003127 | 0,003206 | 1 | Không cải thiện |
| 60 | 0,004 | 0,002579 | 0,003124 | 0,003206 | 2 | Không cải thiện |
| 61 | 0,004 | 0,002577 | 0,003123 | 0,003206 | 3 | Không cải thiện |
| 62 | 0,004 | 0,002576 | 0,003121 | 0,003206 | 4 | Không cải thiện |
| 63 | 0,004 | 0,002574 | 0,003120 | 0,003206 | 5 | Giảm η → 0,0008 |
| 64 | 0,0008 | 0,002573 | 0,003119 | 0,003206 | 1 | Không cải thiện |
| 65 | 0,0008 | 0,002573 | 0,003118 | 0,003206 | 2 | Không cải thiện |
| 66 | 0,0008 | 0,002572 | 0,003118 | 0,003206 | 3 | Không cải thiện |
| 67 | 0,0008 | 0,002571 | 0,003117 | 0,003206 | 4 | Không cải thiện |
| 68 | 0,0008 | 0,002571 | 0,003117 | 0,003206 | 5 | Giảm η → 0,00016 |
| 69 | 0,00016 | 0,002570 | 0,003116 | 0,003206 | 1 | Không cải thiện |
| 70 | 0,00016 | 0,002570 | 0,003116 | 0,003206 | 2 | Không cải thiện |
| 71 | 0,00016 | 0,002570 | 0,003116 | 0,003206 | 3 | Không cải thiện |
| 72 | 0,00016 | 0,002570 | 0,003116 | 0,003206 | 4 | Không cải thiện |
| 73 | 0,00016 | 0,002569 | 0,003115 | 0,003206 | 5 | Giảm η → 0,000032 |
| 74 | 0,000032 | 0,002569 | 0,003115 | 0,003206 | 1 | Không cải thiện |
| 75 | 0,000032 | 0,002569 | 0,003115 | 0,003206 | 2 | Không cải thiện |
| 76 | 0,000032 | 0,002569 | 0,003115 | 0,003206 | 3 | Không cải thiện |
| 77 | 0,000032 | 0,002569 | 0,003115 | 0,003206 | 4 | Không cải thiện |
| 78 | 0,000032 | 0,002569 | 0,003115 | 0,003206 | 5 | Giảm η → 0,0000064 |
| 79 | 0,0000064 | 0,002569 | 0,003115 | 0,003206 | 1 | Không cải thiện |
| 80 | 0,0000064 | 0,002569 | 0,003115 | 0,003206 | 2 | Không cải thiện |
| 81 | 0,0000064 | 0,002569 | 0,003115 | 0,003206 | 3 | Không cải thiện |
| 82 | 0,0000064 | 0,002569 | 0,003115 | 0,003206 | 4 | Không cải thiện |
| 83 | 0,0000064 | 0,002569 | 0,003115 | 0,003206 | 5 | Giảm η → 0,00000128 |
| 84 | 0,00000128 | 0,002569 | 0,003115 | 0,003206 | 1 | Không cải thiện |
| 85 | 0,00000128 | 0,002569 | 0,003115 | 0,003206 | 2 | Không cải thiện |
| 86 | 0,00000128 | 0,002569 | 0,003115 | 0,003206 | 3 | Không cải thiện |
| 87 | 0,00000128 | 0,002569 | 0,003115 | 0,003206 | 4 | Không cải thiện |
| 88 | 0,00000128 | 0,002569 | 0,003115 | 0,003206 | 5 | Dừng |

Bảng: Tham số tại các mốc giảm η và khi dừng {#bang-ct-lr-moc cot=1.1,1.6,1.6,1.6,1.3,1.3,1.3,1.3,1.3,2.3}
| Epoch | $\eta$ | BCE | J | $w_1$ | $w_2$ | $w_3$ | $w_4$ | $b$ | Ghi chú |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0,5 | 0,563479 | 0,563480 | −0,3083 | 0,2202 | −0,1270 | 0,2202 | −0,0644 | Cải thiện |
| 2 | 0,5 | 0,370170 | 0,370179 | −0,7698 | 0,7196 | −0,3171 | 0,7196 | 0,0502 | Cải thiện |
| 47 | 0,5 | 0,002685 | 0,003223 | −6,3465 | 5,5549 | −2,3441 | 5,5549 | −0,1254 | Giảm η → 0,1 |
| 48 | 0,1 | 0,002667 | 0,003206 | −6,3540 | 5,5621 | −2,3454 | 5,5621 | −0,1248 | Cải thiện (J tốt nhất) |
| 53 | 0,1 | 0,002610 | 0,003153 | −6,3783 | 5,5851 | −2,3503 | 5,5851 | −0,1238 | Giảm η → 0,02 |
| 58 | 0,02 | 0,002584 | 0,003129 | −6,3894 | 5,5953 | −2,3526 | 5,5953 | −0,1237 | Giảm η → 0,004 |
| 63 | 0,004 | 0,002574 | 0,003120 | −6,3938 | 5,5993 | −2,3536 | 5,5993 | −0,1236 | Giảm η → 0,0008 |
| 68 | 0,0008 | 0,002571 | 0,003117 | −6,3954 | 5,6008 | −2,3539 | 5,6008 | −0,1236 | Giảm η → 0,00016 |
| 73 | 0,00016 | 0,002569 | 0,003115 | −6,3960 | 5,6014 | −2,3540 | 5,6014 | −0,1236 | Giảm η → 0,000032 |
| 78 | 0,000032 | 0,002569 | 0,003115 | −6,3962 | 5,6015 | −2,3541 | 5,6015 | −0,1236 | Giảm η → 0,0000064 |
| 83 | 0,0000064 | 0,002569 | 0,003115 | −6,3962 | 5,6016 | −2,3541 | 5,6016 | −0,1236 | Giảm η → 0,00000128 |
| 88 | 0,00000128 | 0,002569 | 0,003115 | −6,3963 | 5,6016 | −2,3541 | 5,6016 | −0,1236 | Dừng |

Dừng ở epoch 88 vì bộ đếm bằng 5 và $\eta/5 \le 10^{-6}$. Không tách holdout và không xảy ra phân kỳ nên mô hình dùng $w$, $b$ sau epoch cuối, không khôi phục tham số của epoch có $J$ tốt nhất: $w = [-6{,}3963;\; 5{,}6016;\; -2{,}3541;\; 5{,}6016]$, $b = -0{,}1236$.

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Khi dự đoán một đánh giá mới, mô hình chuyển văn bản sang vector TF-IDF theo từ vựng đã học, tính điểm tuyến tính $z = x\cdot w + b$ (từ tiêu cực có trọng số dương đẩy $z$ tăng, từ tích cực có trọng số âm kéo $z$ giảm), đưa qua hàm Sigmoid ra xác suất $\hat{y}$ rồi so với ngưỡng quyết định. Minh họa trên dòng 10537: “rooms very clean. service was great. wish they had movies to order on cable.” (`Rating` $= 5$, `urgent` $= 0$; trong từ vựng chỉ có `great` xuất hiện 1 lần):

$$idf_{great} = \ln\left(\frac{1 + 6}{1 + 3}\right) + 1 = 1{,}5596, \qquad x_{\text{validation}} = [1{,}0000;\; 0{,}0000;\; 0{,}0000;\; 0{,}0000] \quad \text{(great, hotel, is, not)}$$

$$w = [-6{,}3963;\; 5{,}6016;\; -2{,}3541;\; 5{,}6016],\qquad b = -0{,}1236$$

$$z = [1{,}0000;\; 0{,}0000;\; 0{,}0000;\; 0{,}0000] \cdot [-6{,}3963;\; 5{,}6016;\; -2{,}3541;\; 5{,}6016] + (-0{,}1236) = -6{,}5199,\qquad \hat{y} = \sigma(z) = \frac{1}{1 + e^{6{,}5199}} = 0{,}0015$$

Ứng dụng gắn cờ khẩn khi xác suất đạt `threshold`, bằng 0,1366 sau làm tròn. Mô hình nhỏ cho $0{,}0015 < 0{,}1366$, kết luận không khẩn (đúng so với nhãn thật). Mô hình đã chốt `review_khan__logistic` trên cùng dòng cho $0{,}006906 < 0{,}1366$, kết luận không khẩn (đúng so với nhãn thật).

#### Ghép Task 3 (Số sao), Task 4 (Cảm xúc) và Task 5 (Cần phản hồi gấp) trên dòng 10537

Ba mô hình đã chốt dự đoán trên đúng đánh giá validation dòng 10537. Task 3 (Số sao) dùng Lasso: số sao 4,5974 (cắt về [1, 5]). Task 4 (Cảm xúc) dùng Softmax: xác suất Tiêu cực 0,0016, Trung lập 0,0592, Tích cực 0,9391, lớp có xác suất lớn nhất là Tích cực. Task 5 (Cần phản hồi gấp) dùng Logistic: $0{,}006906 < 0{,}1366$ nên `urgent = 0` (không khẩn).

Ba điều kiện mâu thuẫn trong `find_conflict` (`src/danh_gia.py`) xét lần lượt:

Bảng: Ba điều kiện mâu thuẫn trên dòng 10537 {#bang-ct-lr-mau-thuan cot=5.6,3.6,3.6,2.0}
| Điều kiện | Vế thứ nhất | Vế thứ hai | Kết quả |
|---|---|---|:---:|
| Cảm xúc Tiêu cực và số sao từ 3,5 trở lên | Tích cực: sai | 4,5974 ≥ 3,5: đúng | Sai |
| Cảm xúc Tích cực và số sao dưới 2,5 | Tích cực: đúng | 4,5974 < 2,5: sai | Sai |
| Cờ khẩn và cảm xúc Tích cực | `urgent = 0`: sai | Tích cực: đúng | Sai |

Kết quả ghép: ba dự đoán không mâu thuẫn. Kết quả này trùng với `find_conflict` và `predict_reviews`.

Đã đối chiếu với `src/train_logistic.py`: các đại lượng TF-IDF, trọng số, bias, loss từng epoch, hàm mục tiêu, dự đoán và nhãn `urgent` trùng với mô hình tính tay; phần ghép trùng `src/danh_gia.py` (`find_conflict`, `predict_reviews`).
