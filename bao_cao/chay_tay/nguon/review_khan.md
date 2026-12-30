### Nhận diện đánh giá khẩn với Logistic Regression

#### Mô tả dữ liệu đầu vào

Bài toán nhận diện đánh giá khách sạn cần phản hồi gấp (nhãn nhị phân `urgent`: 1 khi `Rating ≤ 2`, 0 khi ngược lại) bằng Logistic Regression trên đặc trưng TF-IDF. Dữ liệu chạy tay gồm 6 đánh giá tiếng Anh thật lấy từ tập train của `reviews_clean` (3 khẩn, 3 không khẩn) để giữ 4 từ mang nghĩa sau bước lọc `min_df = 2`:

Bảng: 6 đánh giá train dùng cho bản chạy tay {#bang-ct-lr-du-lieu cot=1.0,1.4,9.6,0.9,1.2,1.2}
| Mã | Dòng | Review (nguyên văn) | Từ | `Rating` | `urgent` |
|:---:|---|---|---:|:---:|:---:|
| Đ1 | 19588 | great area, suites are a nice size for nyc. great for kids. | 12 | 5 | 0 |
| Đ2 | 55150 | the hotel was small, old and dirty. i could not wait to check out | 14 | 1 | 1 |
| Đ3 | 64311 | did not like how they handled my bill -- very questionable | 11 | 1 | 1 |
| Đ4 | 108210 | new lounge is great. friendly staff. soft bed. lots of shopping near by. stay here. | 15 | 5 | 0 |
| Đ5 | 136387 | overpriced. dirty. old. should have stayed somewhere else. | 8 | 2 | 1 |
| Đ6 | 137991 | great location has a starbucks bar has great drinks great service loved it!! | 13 | 4 | 0 |

**Tham số** (chốt → chạy tay): `max_features`: 10.000 → 4; `min_df = 2`; `ngram_max = 2`; `sublinear_tf = true`; `learning_rate` $\eta=0,5$; `lr_schedule = adaptive`; `power_t = 0,5`; `epochs = 200` (dừng ở 77); `batch_size`: 256 → 3; `momentum` $\mu=0,9$; `early_stopping = false`; `validation_fraction = 0,1`; `n_iter_no_change = 5`; `tol = 0,0001`; `fit_intercept = true`; `shuffle = true`; `random_state = 42`; `alpha` $\alpha=0,00001$; `l1_ratio = 0`; `class_weight = None`.

#### Tiền xử lý: TF-IDF

$$tf_{t,d} = \text{số lần } t \text{ xuất hiện trong đánh giá } d, \qquad \bar{tf}_{t,d} = \begin{cases} 1 + \ln(tf_{t,d}) & \text{nếu } tf_{t,d} > 0 \\ 0 & \text{nếu } tf_{t,d} = 0 \end{cases}$$

$$idf_t = \ln\left(\frac{1 + m}{1 + df_t}\right) + 1, \qquad x_{t,d} = \frac{\bar{tf}_{t,d} \cdot idf_t}{\sqrt{\sum_{k} \left(\bar{tf}_{k,d} \cdot idf_k\right)^2}}$$

Bảng: Từ vựng còn lại sau `min_df = 2` {#bang-ct-lr-tu-vung cot=2.2,1.1,4.2,2.0,2.2}
| Từ | df | Xuất hiện trong | Tổng tf | idf |
|---|:---:|---|---:|---:|
| `dirty` | 2 | Đ2, Đ5 | 2 | 1,8473 |
| `great` | 3 | Đ1, Đ4, Đ6 | 6 | 1,5596 |
| `not` | 2 | Đ2, Đ3 | 2 | 1,8473 |
| `old` | 2 | Đ2, Đ5 | 2 | 1,8473 |

Bảng: Ma trận TF-IDF của 6 đánh giá {#bang-ct-lr-tfidf cot=1.2,1.6,1.6,1.6,1.6,1.4}
| Mã | `dirty` | `great` | `not` | `old` | `urgent` |
|:---:|---:|---:|---:|---:|:---:|
| Đ1 | 0,0000 | 1,0000 | 0,0000 | 0,0000 | 0 |
| Đ2 | 0,5774 | 0,0000 | 0,5774 | 0,5774 | 1 |
| Đ3 | 0,0000 | 0,0000 | 1,0000 | 0,0000 | 1 |
| Đ4 | 0,0000 | 1,0000 | 0,0000 | 0,0000 | 0 |
| Đ5 | 0,7071 | 0,0000 | 0,0000 | 0,7071 | 1 |
| Đ6 | 0,0000 | 1,0000 | 0,0000 | 0,0000 | 0 |

Ví dụ **Đ2** (55150) và **Đ6** ($tf_{great} = 3$):

$$tf_{dirty,\text{Đ2}} = 1,\quad tf_{great,\text{Đ2}} = 0,\quad tf_{not,\text{Đ2}} = 1,\quad tf_{old,\text{Đ2}} = 1$$

$$idf_{dirty} = idf_{not} = idf_{old} = \ln\left(\frac{1 + 6}{1 + 2}\right) + 1 = 1{,}8473, \quad \|x_{\cdot,\text{Đ2}}\|_2 = \sqrt{3} \times 1{,}8473 = 3{,}1996$$

$$x_{\cdot,\text{Đ2}} = \frac{1}{3{,}1996}\,[1{,}8473;\; 0{,}0000;\; 1{,}8473;\; 1{,}8473] = [0{,}5774;\; 0{,}0000;\; 0{,}5774;\; 0{,}5774]$$

$$\bar{tf}_{great,\text{Đ6}} = 1 + \ln 3 = 2{,}0986, \quad x_{great,\text{Đ6}} = \frac{2{,}0986 \times 1{,}5596}{2{,}0986 \times 1{,}5596} = 1{,}0000$$

#### Bước 1: Khởi tạo tham số

$$w^{(0)} = [0;\; 0;\; 0;\; 0],\quad b^{(0)} = 0,\qquad v_w^{(0)} = [0;\; 0;\; 0;\; 0],\quad v_b^{(0)} = 0$$

Hoán vị (`default_rng(42)`): Epoch 1 = $[3;\; 2;\; 5;\; 4;\; 1;\; 0]$ (MB1: Đ4, Đ3, Đ6; MB2: Đ5, Đ2, Đ1); Epoch 2 = $[2;\; 4;\; 0;\; 1;\; 3;\; 5]$ (MB1: Đ3, Đ5, Đ1; MB2: Đ2, Đ4, Đ6).

#### Bước 2: Tính z và xác suất dự đoán bằng Sigmoid

$$z_i = x_i \cdot w + b = \sum_{j=1}^{4} x_{i,j} w_j + b, \qquad \hat{y}_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}$$

**Epoch 1, MB1** (Đ4, Đ3, Đ6):

$$z = X_b w^{(0)} + b^{(0)} = [0{,}0000;\; 0{,}0000;\; 0{,}0000], \qquad \hat{y} = \sigma(z) = [0{,}5000;\; 0{,}5000;\; 0{,}5000]$$

**Epoch 1, MB2** (Đ5, Đ2, Đ1; $w = [0{,}0000;\; -0{,}1667;\; 0{,}0833;\; 0{,}0000]$, $b = -0{,}0833$):

$$z = X_b w + b = [-0{,}0833;\; -0{,}0352;\; -0{,}2500], \qquad \hat{y} = \sigma(z) = [0{,}4792;\; 0{,}4912;\; 0{,}4378]$$

#### Bước 3: Hàm mất mát BCE

$$BCE = -\frac{1}{m_b}\sum_{i=1}^{m_b}\left[y_i \ln \hat{y}_i + (1 - y_i)\ln(1 - \hat{y}_i)\right]$$

**Epoch 1, MB1** ($y = [0;\; 1;\; 0]$) và **MB2** ($y = [1;\; 1;\; 0]$):

$$BCE = -\frac{1}{3}\left[\ln(1 - 0{,}5000) + \ln 0{,}5000 + \ln(1 - 0{,}5000)\right] = 0{,}6931$$

$$BCE = -\frac{1}{3}\left[\ln 0{,}4792 + \ln 0{,}4912 + \ln(1 - 0{,}4378)\right] = 0{,}6742$$

#### Bước 4: Đạo hàm dw, db (có Regularization L2)

$$dw = \frac{1}{m_b} X_b^{\top} e + \alpha w, \qquad db = \frac{1}{m_b}\sum_{i=1}^{m_b} e_i$$

**Epoch 1, MB1** ($e = [0{,}5000;\; -0{,}5000;\; 0{,}5000]$):

$$X_b^{\top} e = [0{,}0000;\; 1{,}0000;\; -0{,}5000;\; 0{,}0000],\qquad \alpha w^{(0)} = [0;\; 0;\; 0;\; 0]$$

$$dw = \frac{1}{3}\, [0{,}0000;\; 1{,}0000;\; -0{,}5000;\; 0{,}0000] + \alpha w = [0{,}0000;\; 0{,}3333;\; -0{,}1667;\; 0{,}0000]$$

$$db = \frac{1}{3}\left(0{,}5000 + (-0{,}5000) + 0{,}5000\right) = 0{,}1667$$

**Epoch 1, MB2** ($e = [-0{,}5208;\; -0{,}5088;\; 0{,}4378]$):

$$X_b^{\top} e = [-0{,}6620;\; 0{,}4378;\; -0{,}2938;\; -0{,}6620],\qquad \frac{1}{3}\, X_b^{\top} e = [-0{,}2207;\; 0{,}1459;\; -0{,}0979;\; -0{,}2207],\qquad \alpha w = [0{,}000000;\; -0{,}000002;\; 0{,}000001;\; 0{,}000000]$$

$$dw = \frac{1}{3}\, [-0{,}6620;\; 0{,}4378;\; -0{,}2938;\; -0{,}6620] + \alpha w = [-0{,}2207;\; 0{,}1459;\; -0{,}0979;\; -0{,}2207]$$

$$db = \frac{1}{3}\left((-0{,}5208) + (-0{,}5088) + 0{,}4378\right) = -0{,}1973$$

#### Bước 5: Cập nhật tham số với Momentum

$$v_w \leftarrow \mu\, v_w - \eta\, dw,\quad w \leftarrow w + v_w, \qquad v_b \leftarrow \mu\, v_b - \eta\, db,\quad b \leftarrow b + v_b$$

**Epoch 1, MB1:**

$$v_w = 0{,}9 \cdot [0{,}0000;\; 0{,}0000;\; 0{,}0000;\; 0{,}0000] - 0{,}5 \cdot [0{,}0000;\; 0{,}3333;\; -0{,}1667;\; 0{,}0000] = [0{,}0000;\; -0{,}1667;\; 0{,}0833;\; 0{,}0000]$$

$$w = [0{,}0000;\; 0{,}0000;\; 0{,}0000;\; 0{,}0000] + v_w = [0{,}0000;\; -0{,}1667;\; 0{,}0833;\; 0{,}0000]$$

$$v_b = 0{,}9 \cdot 0 - 0{,}5 \cdot 0{,}1667 = -0{,}0833,\qquad b = 0 + (-0{,}0833) = -0{,}0833$$

**Epoch 1, MB2:**

$$v_w = 0{,}9 \cdot [0{,}0000;\; -0{,}1667;\; 0{,}0833;\; 0{,}0000] - 0{,}5 \cdot [-0{,}2207;\; 0{,}1459;\; -0{,}0979;\; -0{,}2207] = [0{,}1103;\; -0{,}2230;\; 0{,}1240;\; 0{,}1103]$$

$$w = [0{,}0000;\; -0{,}1667;\; 0{,}0833;\; 0{,}0000] + v_w = [0{,}1103;\; -0{,}3896;\; 0{,}2073;\; 0{,}1103]$$

$$v_b = 0{,}9 \cdot (-0{,}0833) - 0{,}5 \cdot (-0{,}1973) = 0{,}0236,\qquad b = -0{,}0833 + 0{,}0236 = -0{,}0597$$

#### Bước 6: Loss sau epoch, hàm mục tiêu J và quy tắc adaptive

$$BCE = -\frac{1}{m}\sum_{i=1}^{m}\left[y_i \ln \hat{y}_i + (1 - y_i)\ln(1 - \hat{y}_i)\right]\ (m = 6), \qquad J = BCE + \frac{\alpha}{2}\sum_{j=1}^{4} w_j^2$$

Cải thiện khi $J < \text{best} - \text{tol}$ (`tol` $= 0,0001$); sau 5 epoch không cải thiện, chia $\eta$ cho 5 nếu $\eta/5 > 10^{-6}$, ngược lại dừng.

**Epoch 1** ($y = [0;\; 1;\; 1;\; 0;\; 1;\; 0]$; `best` $\leftarrow 0{,}558762$, `no_improve` $= 0$):

$$z = [-0{,}4493;\; 0{,}1874;\; 0{,}1476;\; -0{,}4493;\; 0{,}0963;\; -0{,}4493]$$

$$\hat{y} = [0{,}3895;\; 0{,}5467;\; 0{,}5368;\; 0{,}3895;\; 0{,}5241;\; 0{,}3895]$$

$$J = 0{,}558761 + 0{,}000001 = 0{,}558762$$

**Epoch 2** ($w = [0{,}4399;\; -1{,}0122;\; 0{,}6003;\; 0{,}4399]$, $b = 0{,}0963$; `best` $\leftarrow 0{,}356322$, `no_improve` $= 0$):

$$z = [-0{,}9159;\; 0{,}9508;\; 0{,}6966;\; -0{,}9159;\; 0{,}7184;\; -0{,}9159]$$

$$\hat{y} = [0{,}2858;\; 0{,}7213;\; 0{,}6674;\; 0{,}2858;\; 0{,}6723;\; 0{,}2858]$$

$$J = 0{,}356314 + 0{,}000009 = 0{,}356322$$

Bảng: Epoch 2: $z$, xác suất và sai số của từng đánh giá {#bang-ct-lr-e2-mau cot=1.3,1.2,1.0,1.6,1.6,1.6}
| MB | Mã | $y_i$ | $z_i$ | $\hat{y}_i$ | $e_i$ |
|:---:|:---:|:---:|---:|---:|---:|
| MB 1 | Đ3 | 1 | 0,1476 | 0,5368 | −0,4632 |
| MB 1 | Đ5 | 1 | 0,0963 | 0,5241 | −0,4759 |
| MB 1 | Đ1 | 0 | −0,4493 | 0,3895 | 0,3895 |
| MB 2 | Đ2 | 1 | 0,5887 | 0,6431 | −0,3569 |
| MB 2 | Đ4 | 0 | −0,6021 | 0,3539 | 0,3539 |
| MB 2 | Đ6 | 0 | −0,6021 | 0,3539 | 0,3539 |

Bảng: Epoch 2: BCE, đạo hàm $dw$ và $db$ của hai mini-batch {#bang-ct-lr-e2-dh cot=3.2,1.5,1.5,1.5,1.5,1.5,1.5}
| Mini-batch | BCE | $dw_{dirty}$ | $dw_{great}$ | $dw_{not}$ | $dw_{old}$ | $db$ |
|---|---:|---:|---:|---:|---:|---:|
| MB 1 (Đ3, Đ5, Đ1) | 0,5872 | −0,1122 | 0,1298 | −0,1544 | −0,1122 | −0,1832 |
| MB 2 (Đ2, Đ4, Đ6) | 0,4383 | −0,0687 | 0,2359 | −0,0687 | −0,0687 | 0,1169 |

Bảng: Epoch 2, mini-batch 1: cập nhật Momentum {#bang-ct-lr-e2-capnhat1 cot=1.8,2.2,2.2,2.2,2.2,2.2}
| Tham số | Trước | $v$ trước | $dw$ / $db$ | $v$ sau | Sau |
|---|---:|---:|---:|---:|---:|
| `dirty` | 0,1103 | 0,1103 | −0,1122 | 0,1554 | 0,2657 |
| `great` | −0,3896 | −0,2230 | 0,1298 | −0,2656 | −0,6552 |
| `not` | 0,2073 | 0,1240 | −0,1544 | 0,1888 | 0,3960 |
| `old` | 0,1103 | 0,1103 | −0,1122 | 0,1554 | 0,2657 |
| `b` | −0,0597 | 0,0236 | −0,1832 | 0,1129 | 0,0532 |

Bảng: Epoch 2, mini-batch 2: cập nhật Momentum {#bang-ct-lr-e2-capnhat2 cot=1.8,2.2,2.2,2.2,2.2,2.2}
| Tham số | Trước | $v$ trước | $dw$ / $db$ | $v$ sau | Sau |
|---|---:|---:|---:|---:|---:|
| `dirty` | 0,2657 | 0,1554 | −0,0687 | 0,1742 | 0,4399 |
| `great` | −0,6552 | −0,2656 | 0,2359 | −0,3570 | −1,0122 |
| `not` | 0,3960 | 0,1888 | −0,0687 | 0,2042 | 0,6003 |
| `old` | 0,2657 | 0,1554 | −0,0687 | 0,1742 | 0,4399 |
| `b` | 0,0532 | 0,1129 | 0,1169 | 0,0431 | 0,0963 |

#### Kết quả trung gian đến khi dừng

Bảng: Các mốc thay đổi η, best, dừng và tham số {#bang-ct-lr-moc cot=0.8,1.6,1.6,1.6,1.3,1.3,1.3,1.3,1.3,2.3}
| Ep | $\eta$ | loss | J | $w_1$ | $w_2$ | $w_3$ | $w_4$ | $b$ | Ghi chú |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0,5 | 0,558761 | 0,558762 | 0,1103 | −0,3896 | 0,2073 | 0,1103 | −0,0597 | Cải thiện |
| 2 | 0,5 | 0,356314 | 0,356322 | 0,4399 | −1,0122 | 0,6003 | 0,4399 | 0,0963 | Cải thiện |
| 36 | 0,5 | 0,002020 | 0,002515 | 3,4333 | −7,4364 | 4,4959 | 3,4333 | 1,0723 | Giảm η → 0,1 |
| 37 | 0,1 | 0,002004 | 0,002501 | 3,4370 | −7,4448 | 4,5025 | 3,4370 | 1,0756 | Best cuối |
| 42 | 0,1 | 0,001956 | 0,002457 | 3,4488 | −7,4716 | 4,5239 | 3,4488 | 1,0861 | Giảm η → 0,02 |
| 47 | 0,02 | 0,001935 | 0,002437 | 3,4539 | −7,4834 | 4,5334 | 3,4539 | 1,0906 | Giảm η → 0,004 |
| 52 | 0,004 | 0,001927 | 0,002430 | 3,4558 | −7,4880 | 4,5371 | 3,4558 | 1,0924 | Giảm η → 0,0008 |
| 57 | 0,0008 | 0,001924 | 0,002427 | 3,4566 | −7,4897 | 4,5385 | 3,4566 | 1,0931 | Giảm η → 0,00016 |
| 62 | 0,00016 | 0,001923 | 0,002426 | 3,4568 | −7,4903 | 4,5390 | 3,4568 | 1,0933 | Giảm η → 0,000032 |
| 67 | 0,000032 | 0,001923 | 0,002426 | 3,4569 | −7,4905 | 4,5391 | 3,4569 | 1,0934 | Giảm η → 0,0000064 |
| 72 | 0,0000064 | 0,001923 | 0,002426 | 3,4570 | −7,4906 | 4,5392 | 3,4570 | 1,0934 | Giảm η → 0,00000128 |
| 77 | 0,00000128 | 0,001923 | 0,002426 | 3,4570 | −7,4906 | 4,5392 | 3,4570 | 1,0934 | Dừng |

Dừng ở epoch 77 (`best_epoch_` $= 37$, `converged_` $= true$): $w = [3{,}4570;\; -7{,}4906;\; 4{,}5392;\; 3{,}4570]$, $b = 1{,}0934$.

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Khi dự đoán một đánh giá mới, mô hình chuyển văn bản sang vector TF-IDF theo từ vựng đã học, tính điểm tuyến tính $z = x\cdot w + b$ (từ tiêu cực có trọng số dương đẩy $z$ tăng, từ tích cực có trọng số âm kéo $z$ giảm), đưa qua hàm Sigmoid ra xác suất $\hat{y}$ rồi so với ngưỡng quyết định. Minh họa trên dòng 149319: “do not use the valet parking.....they wrecked our truck and they lied about it....!” (`Rating` $= 2$, `urgent` $= 1$; chỉ có `not` xuất hiện 1 lần):

$$idf_{not} = \ln\left(\frac{1 + 6}{1 + 2}\right) + 1 = 1{,}8473, \qquad x_{\text{validation}} = [0{,}0000;\; 0{,}0000;\; 1{,}0000;\; 0{,}0000] \quad \text{(dirty, great, not, old)}$$

$$w = [3{,}4570;\; -7{,}4906;\; 4{,}5392;\; 3{,}4570],\qquad b = 1{,}0934$$

$$z = [0{,}0000;\; 0{,}0000;\; 1{,}0000;\; 0{,}0000] \cdot [3{,}4570;\; -7{,}4906;\; 4{,}5392;\; 3{,}4570] + (1{,}0934) = 5{,}6326,\qquad \hat{y} = \sigma(z) = \frac{1}{1 + e^{-5{,}6326}} = 0{,}9964$$

Mô hình nhỏ (ngưỡng 0,5): $\hat{y} = 0,9964 \ge 0{,}5 \to$ `urgent = 1` (nhãn thật: 1). Mô hình đã chốt (10.000 đặc trưng, 105.000 mẫu train): xác suất $= 0,366106$, ngưỡng recall $\ge 0,90$ là 0,201584 (0,2016) → gắn cờ `urgent = 1` (tại ngưỡng 0,5 là 0). Khớp `src/train_logistic.py`.
