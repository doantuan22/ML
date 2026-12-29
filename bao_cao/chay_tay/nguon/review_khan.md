### Nhận diện đánh giá khẩn với Logistic Regression

#### Mô tả dữ liệu đầu vào

Bài toán dự đoán một đánh giá khách sạn có cần phản hồi gấp hay không: nhãn nhị phân `urgent`, bằng 1 khi `Rating ≤ 2` (theo `URGENT_MAX_RATING = 2` trong `src/config.py`) và bằng 0 khi ngược lại. Mô hình biến mỗi đánh giá thành vector TF-IDF theo `tfidf_vectorizer` của dự án rồi phân loại bằng Logistic Regression.

Dữ liệu chạy tay là 6 đánh giá thật lấy từ tập train của bảng đã tiền xử lý `reviews_clean` (`doc_bang('reviews')`), ở các dòng 19588, 55150, 64311, 108210, 136387, 137991. Cách chọn: lọc các đánh giá tiếng Anh ngắn (khoảng 5–15 từ) của tập train có cả hai nhãn `urgent`, rồi chọn thủ công 3 đánh giá khẩn (chứa `dirty`, `not`, `old`) và 3 đánh giá không khẩn (chứa `great`) sao cho khi gọi `tfidf_vectorizer(min_df=2, max_features=4, ngram_max=2, sublinear_tf=True)` trên đúng 6 đánh giá này, sau bước lọc `min_df = 2` chỉ còn các từ mang nghĩa `dirty`, `great`, `not`, `old` (không từ dừng nào và không cụm 2 từ nào xuất hiện trong từ 2 đánh giá trở lên). Vì vậy `max_features = 4` giữ đúng 4 từ đó, không phải cắt từ nào và cũng không có chỗ hòa tần suất ở biên. Đây là cách chọn có chủ đích để minh họa, không phải rút ngẫu nhiên.

Bảng: 6 đánh giá train dùng cho bản chạy tay {#bang-ct-lr-du-lieu cot=1.15,1.5,9.3,1.05,1.5,1.5}
| Mã | Dòng trong bảng | Review (nguyên văn) | Số từ | `Rating` | `urgent` |
|:---:|---|---|---:|:---:|:---:|
| Đ1 | 19588 | great area, suites are a nice size for nyc. great for kids. | 12 | 5 | 0 |
| Đ2 | 55150 | the hotel was small, old and dirty. i could not wait to check out | 14 | 1 | 1 |
| Đ3 | 64311 | did not like how they handled my bill -- very questionable | 11 | 1 | 1 |
| Đ4 | 108210 | new lounge is great. friendly staff. soft bed. lots of shopping near by. stay here. | 15 | 5 | 0 |
| Đ5 | 136387 | overpriced. dirty. old. should have stayed somewhere else. | 8 | 2 | 1 |
| Đ6 | 137991 | great location has a starbucks bar has great drinks great service loved it!! | 13 | 4 | 0 |

Mỗi đánh giá đi qua đúng phép biến đổi TF-IDF của mô hình đã chốt: `ngram_max = 2` (từ đơn và cụm 2 từ), `min_df = 2`, `max_features = 4`, `sublinear_tf = True`. Mã nguồn không đặt `stop_words`, nên các từ phủ định như `not` được giữ lại. Bảng tham số dưới đây lấy cột “Mô hình đã chốt” từ `models/final/review_khan__logistic.json`; bản chạy tay khác mô hình đã chốt ở `max_features` (giảm còn 4 vì chỉ có 6 đánh giá) và `batch_size` (giảm còn 3 để chia 6 đánh giá thành 2 mini-batch).

Bảng: Tham số của mô hình đã chốt và của bản chạy tay {#bang-ct-lr-tham-so cot=4.2,2.6,2.2,6.6}
| Tham số | Mô hình đã chốt | Chạy tay | Ghi chú |
|---|:---:|:---:|:---:|
| `max_features` | 10.000 | 4 | Giảm còn 4 vì chỉ có 6 đánh giá, giữ đủ 4 từ mang nghĩa |
| `min_df` | 2 | 2 | Giữ nguyên |
| `ngram_max` | 2 | 2 | Giữ nguyên: từ đơn và cụm 2 từ |
| `sublinear_tf` | true | true | Giữ nguyên: tf thay bằng 1 + ln(tf) |
| `learning_rate` | 0,5 | 0,5 | Giữ nguyên |
| `lr_schedule` | adaptive | adaptive | Giữ nguyên: chia η cho 5 khi J ngừng giảm |
| `power_t` | 0,5 | 0,5 | Không dùng vì `lr_schedule = adaptive` |
| `epochs` | 200 | 200 | Giữ nguyên; mã nguồn dừng sớm ở epoch 77 |
| `batch_size` | 256 | 3 | Giảm còn 3; 6 đánh giá chia thành 2 mini-batch |
| `momentum` | 0,9 | 0,9 | Giữ nguyên |
| `early_stopping` | false | false | Giữ nguyên: không tách holdout |
| `validation_fraction` | 0,1 | 0,1 | Không dùng vì `early_stopping = false` |
| `n_iter_no_change` | 5 | 5 | Giữ nguyên |
| `tol` | 0,0001 | 0,0001 | Giữ nguyên |
| `fit_intercept` | true | true | Giữ nguyên: có học hệ số chặn b |
| `shuffle` | true | true | Giữ nguyên: xáo trộn đầu mỗi epoch |
| `random_state` | 42 | 42 | Hạt giống của `np.random.default_rng` |
| `alpha` | 0,00001 | 0,00001 | Giữ nguyên: phạt L2, J thêm (α/2)Σw² |
| `l1_ratio` | 0 | 0 | Giữ nguyên: chỉ L2, không soft-threshold |
| `class_weight` | None | None | Mỗi đánh giá có trọng số 1 |

Mọi phép tính dùng số chưa làm tròn; kết quả viết ra bốn chữ số thập phân (riêng loss và J viết sáu chữ số vì các giá trị này nhỏ). Nếu nhân lại từ các số đã làm tròn, chữ số cuối có thể lệch 1 đơn vị.

#### Tiền xử lý: TF-IDF

`tfidf_vectorizer` gọi `TfidfVectorizer` của scikit-learn với `min_df = 2`, `max_features = 4`, `ngram_range = (1, 2)`, `sublinear_tf = true`, giữ mặc định `smooth_idf = True`, `norm = 'l2'`, `use_idf = True`. Mặc định của sklearn tách chữ thường theo mẫu `(?u)\b\w\w+\b` (token có ít nhất 2 ký tự chữ/số), rồi ghép các cặp từ liền nhau thành cụm 2 từ. Gọi $m = 6$ là số đánh giá, $df_t$ là số đánh giá chứa từ hoặc cụm $t$, và $tf_{t,d}$ là số lần $t$ xuất hiện trong đánh giá $d$:

$$tf_{t,d} = \text{số lần } t \text{ xuất hiện trong đánh giá } d$$

$$\bar{tf}_{t,d} = \begin{cases} 1 + \ln(tf_{t,d}) & \text{nếu } tf_{t,d} > 0 \\ 0 & \text{nếu } tf_{t,d} = 0 \end{cases}$$

$$idf_t = \ln\left(\frac{1 + m}{1 + df_t}\right) + 1$$

$$x_{t,d} = \frac{\bar{tf}_{t,d} \cdot idf_t}{\sqrt{\sum_{k} \left(\bar{tf}_{k,d} \cdot idf_k\right)^2}}$$

Ở đây $\bar{tf}_{t,d} = 1 + \ln(tf_{t,d})$ là công thức `sublinear_tf = True`: số lần xuất hiện tăng theo logarit nên một từ lặp 3 lần (như `great` ở Đ6) không mạnh gấp 3 lần từ lặp 1 lần. Công thức $idf_t$ có dạng smooth của sklearn (`smooth_idf = True`): thêm 1 vào tử và mẫu để không chia cho 0, cộng thêm 1 ở ngoài để từ xuất hiện trong mọi đánh giá vẫn có $idf = 1$ thay vì 0. Mẫu số của $x_{t,d}$ là chuẩn L2 của vector trong đánh giá $d$: chia cho chuẩn làm các đánh giá có độ dài khác nhau nằm trên cùng thang, để tổng bình phương các thành phần bằng 1.

Tách từ và cụm 2 từ trên 6 đánh giá cho 122 từ/cụm khác nhau. Bước `min_df = 2` loại các từ/cụm chỉ xuất hiện trong 1 đánh giá (ví dụ `the`, `hotel`, `was`, `and`, `small`, `for`, `is`, `has`); không có cụm 2 từ nào xuất hiện trong từ 2 đánh giá trở lên. Còn lại đúng 4 từ, nên `max_features = 4` giữ hết cả 4 từ (nếu còn nhiều hơn 4, sklearn giữ 4 từ có tổng $tf$ thô lớn nhất):

Bảng: Từ vựng còn lại sau `min_df = 2` {#bang-ct-lr-tu-vung cot=2.2,1.1,4.2,2.0,2.2}
| Từ | df | Xuất hiện trong | Tổng tf thô | idf |
|---|:---:|---|---:|---:|
| `dirty` | 2 | Đ2, Đ5 | 2 | 1,8473 |
| `great` | 3 | Đ1, Đ4, Đ6 | 6 | 1,5596 |
| `not` | 2 | Đ2, Đ3 | 2 | 1,8473 |
| `old` | 2 | Đ2, Đ5 | 2 | 1,8473 |

Bảng: Ma trận TF-IDF của 6 đánh giá (thứ tự cột theo từ vựng) {#bang-ct-lr-tfidf cot=1.2,1.6,1.6,1.6,1.6,1.4}
| Đánh giá | `dirty` | `great` | `not` | `old` | `urgent` |
|:---:|---:|---:|---:|---:|:---:|
| Đ1 | 0,0000 | 1,0000 | 0,0000 | 0,0000 | 0 |
| Đ2 | 0,5774 | 0,0000 | 0,5774 | 0,5774 | 1 |
| Đ3 | 0,0000 | 0,0000 | 1,0000 | 0,0000 | 1 |
| Đ4 | 0,0000 | 1,0000 | 0,0000 | 0,0000 | 0 |
| Đ5 | 0,7071 | 0,0000 | 0,0000 | 0,7071 | 1 |
| Đ6 | 0,0000 | 1,0000 | 0,0000 | 0,0000 | 0 |

Ví dụ tính đầy đủ cho **Đ2** (55150, đánh giá khẩn). Sau khi tách từ, đánh giá này chứa `dirty`, `not`, `old` mỗi từ 1 lần và không có `great`; không có cụm 2 từ nào thuộc từ vựng. Ba từ `dirty`, `not`, `old` cùng có $df = 2$ nên cùng $idf$; từ `great` có $df = 3$:

$$tf_{dirty,\text{Đ2}} = 1,\quad tf_{great,\text{Đ2}} = 0,\quad tf_{not,\text{Đ2}} = 1,\quad tf_{old,\text{Đ2}} = 1$$

$$idf_{dirty} = idf_{not} = idf_{old} = \ln\left(\frac{1 + 6}{1 + 2}\right) + 1 = 1{,}8473$$

$$\|x_{\cdot,\text{Đ2}}\|_2 = \sqrt{3} \times 1{,}8473 = 3{,}1996$$

$$x_{\cdot,\text{Đ2}} = \frac{1}{3{,}1996}\,[1{,}8473;\; 0{,}0000;\; 1{,}8473;\; 1{,}8473] = [0{,}5774;\; 0{,}0000;\; 0{,}5774;\; 0{,}5774]$$

Cột thứ tự là [`dirty`, `great`, `not`, `old`]. Với $tf = 1$ thì $\bar{tf} = 1 + \ln 1 = 1$. Từ `great` có $idf = \ln(7/4) + 1 = 1{,}5596$. Ở **Đ6**, `great` lặp $tf = 3$ lần nên $\bar{tf} = 1 + \ln 3 = 2{,}0986$: đây là đặc trưng duy nhất khác 0 của Đ6 nên sau khi chia cho chuẩn L2, giá trị bằng 1:

$$\bar{tf}_{great,\text{Đ6}} = 1 + \ln 3 = 2{,}0986$$

$$x_{great,\text{Đ6}} = \frac{2{,}0986 \times 1{,}5596}{2{,}0986 \times 1{,}5596} = 1{,}0000$$

3 đánh giá không khẩn (Đ1, Đ4, Đ6) chỉ có `great` là thành phần khác 0 (dù $tf$ thô lần lượt là 2, 1, 3), nên sau chuẩn hóa L2 cả 3 đều có `great` bằng 1; Đ3 chỉ có `not` bằng 1; Đ5 có `dirty` và `old` cùng bằng 0,7071 vì hai cột này giống nhau trên cả 6 đánh giá; Đ2 có `dirty`, `not`, `old` cùng bằng 0,5774. Ma trận trên tính khớp với `tfidf_vectorizer` (từ vựng, `idf_` và ma trận `transform` đều trùng).

#### Bước 1: Khởi tạo tham số

Mã nguồn tạo $n = 4$ trọng số, một hệ số chặn $b$, hai vận tốc Momentum khởi tạo bằng 0, và dùng $\eta = 0,5$, $\mu = 0,9$, $\alpha = 0,00001$, `tol` $= 0,0001$, `n_iter_no_change` $= 5$, `batch_size` $= 3$, `epochs` tối đa $= 200$:

$$w^{(0)} = [0;\; 0;\; 0;\; 0],\qquad b^{(0)} = 0$$

$$v_w^{(0)} = [0;\; 0;\; 0;\; 0],\qquad v_b^{(0)} = 0$$

Bốn trọng số $w_{dirty}, w_{great}, w_{not}, w_{old}$ ứng với bốn từ trong thứ tự từ vựng; $b$ là hệ số chặn. $v_w, v_b$ là vận tốc momentum (mở rộng so với công thức gốc của tài liệu: khi $\mu = 0$ chúng bằng đúng bước cập nhật gradient thường). Mã nguồn cũng tạo `rng = np.random.default_rng(42)` một lần ở đây; ở đầu mỗi epoch nó gọi `order = rng.permutation(6)`. Hai lần gọi đầu tiên cho:

- Epoch 1: `order` = $[3;\; 2;\; 5;\; 4;\; 1;\; 0]$ (chỉ số 0-based) → Đ4, Đ3, Đ6, Đ5, Đ2, Đ1;
- Epoch 2: `order` = $[2;\; 4;\; 0;\; 1;\; 3;\; 5]$ → Đ3, Đ5, Đ1, Đ2, Đ4, Đ6.

Với `batch_size = 3`, epoch 1 cắt `order` thành 2 mini-batch: mini-batch 1 gồm Đ4, Đ3, Đ6 (nhãn $y = [0;\; 1;\; 0]$) và mini-batch 2 gồm Đ5, Đ2, Đ1 (nhãn $y = [1;\; 1;\; 0]$); epoch 2 có mini-batch 1 gồm Đ3, Đ5, Đ1 (nhãn $y = [1;\; 1;\; 0]$) và mini-batch 2 gồm Đ2, Đ4, Đ6 (nhãn $y = [1;\; 0;\; 0]$).

#### Bước 2: Tính z và xác suất dự đoán bằng Sigmoid

Với mỗi hàng $x_i$ (một đánh giá) trong mini-batch hiện tại, mã nguồn tính điểm logit $z_i$ rồi đưa qua hàm Sigmoid để được xác suất dự đoán lớp 1 ($\hat{y}_i$ là xác suất `urgent = 1`):

$$z_i = x_i \cdot w + b = \sum_{j=1}^{4} x_{i,j} w_j + b$$

$$\hat{y}_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}$$

Mã nguồn cắt $z$ về $[-35; 35]$ trước khi lấy mũ để tránh tràn số; ở ví dụ này $|z|$ nhỏ nên không bị cắt. Với mini-batch có $m_b = 3$ hàng, công thức áp dụng cho từng hàng và cho vector $z, \hat{y}$ có $m_b$ phần tử.

**Epoch 1, mini-batch 1** (Đ4, Đ3, Đ6). Ba hàng đầu vào lần lượt là $[0{,}0000;\; 1{,}0000;\; 0{,}0000;\; 0{,}0000]$, $[0{,}0000;\; 0{,}0000;\; 1{,}0000;\; 0{,}0000]$, $[0{,}0000;\; 1{,}0000;\; 0{,}0000;\; 0{,}0000]$. Vì $w^{(0)} = [0;\; 0;\; 0;\; 0]$ và $b^{(0)} = 0$, mọi $z_i = 0$ và mọi $\hat{y}_i = \sigma(0) = 0{,}5$:

$$z = X_b w^{(0)} + b^{(0)} = [0{,}0000;\; 0{,}0000;\; 0{,}0000]$$

$$\hat{y} = \sigma(z) = [0{,}5000;\; 0{,}5000;\; 0{,}5000]$$

**Epoch 1, mini-batch 2** (Đ5, Đ2, Đ1). Lúc này $w, b$ là kết quả sau khi cập nhật của mini-batch 1 (xem Bước 5 ở dưới): $w = [0{,}0000;\; -0{,}1667;\; 0{,}0833;\; 0{,}0000]$, $b = -0{,}0833$. Ba hàng lần lượt là $[0{,}7071;\; 0{,}0000;\; 0{,}0000;\; 0{,}7071]$, $[0{,}5774;\; 0{,}0000;\; 0{,}5774;\; 0{,}5774]$, $[0{,}0000;\; 1{,}0000;\; 0{,}0000;\; 0{,}0000]$; thay từng hàng vào $z_i = x_i \cdot w + b$ (xem ví dụ Đ2: $0{,}5774 \times 0{,}0833 + (-0{,}0833) = -0{,}0352$) được:

$$z = X_b w + b = [-0{,}0833;\; -0{,}0352;\; -0{,}2500]$$

$$\hat{y} = \sigma(z) = [0{,}4792;\; 0{,}4912;\; 0{,}4378]$$

#### Bước 3: Hàm mất mát BCE

Hàm mất mát Binary Cross-entropy đo độ lệch giữa xác suất dự đoán $\hat{y}_i$ và nhãn thật $y_i \in \{0, 1\}$. Mã nguồn kẹp $\hat{y}$ trong $[10^{-15}; 1 - 10^{-15}]$ trước khi lấy log để $\ln$ không âm vô cùng:

$$BCE = -\frac{1}{m_b}\sum_{i=1}^{m_b}\left[y_i \ln \hat{y}_i + (1 - y_i)\ln(1 - \hat{y}_i)\right]$$

Trong từng mini-batch, $m = m_b = 3$ (BCE của mini-batch được tính thêm để dễ theo dõi; mã nguồn chỉ cần đạo hàm ở Bước 4 để cập nhật, còn `loss_train` của mỗi epoch được tính trên cả 6 đánh giá ở Bước 6).

**Epoch 1, mini-batch 1**: $\hat{y} = [0{,}5000;\; 0{,}5000;\; 0{,}5000]$, $y = [0;\; 1;\; 0]$:

$$BCE = -\frac{1}{3}\left[\ln(1 - 0{,}5000) + \ln 0{,}5000 + \ln(1 - 0{,}5000)\right] = 0{,}6931$$

**Epoch 1, mini-batch 2**: $\hat{y} = [0{,}4792;\; 0{,}4912;\; 0{,}4378]$, $y = [1;\; 1;\; 0]$:

$$BCE = -\frac{1}{3}\left[\ln 0{,}4792 + \ln 0{,}4912 + \ln(1 - 0{,}4378)\right] = 0{,}6742$$

#### Bước 4: Đạo hàm dw, db (có Regularization L2)

Đặt $e_i = \hat{y}_i - y_i$ là sai số xác suất. Với `class_weight = None`, mỗi đánh giá có trọng số 1, nên đạo hàm trung bình trên mini-batch $m_b$ hàng và cộng thêm phần phạt L2 của $\alpha$ (mã nguồn viết `alpha * (1 - l1_ratio) * w`; ở đây `l1_ratio = 0` nên phần L1 bằng 0 và không có bước soft-threshold):

$$dw = \frac{1}{m_b} X_b^{\top} e + \alpha w, \qquad db = \frac{1}{m_b}\sum_{i=1}^{m_b} e_i$$

Vì sao có dạng này: đạo hàm của BCE theo $z_i$ là $\hat{y}_i - y_i$, nên đạo hàm theo từng trọng số là trung bình của $x_{i,j} e_i$; đạo hàm của số hạng phạt $(\alpha/2) w_j^2$ là $\alpha w_j$. Khi $w = 0$ thì $\alpha w = 0$; khi $w \ne 0$ thì phần $\alpha w$ được giữ nguyên trong code.

**Epoch 1, mini-batch 1**: $e = \hat{y} - y = [0{,}5000;\; -0{,}5000;\; 0{,}5000]$. Nhân $X_b^{\top} e$ (các cột là bốn từ):

$$X_b^{\top} e = [0{,}0000;\; 1{,}0000;\; -0{,}5000;\; 0{,}0000],\qquad \alpha w^{(0)} = [0;\; 0;\; 0;\; 0]$$

Chia 3 rồi cộng phần phạt (bằng 0 vì $w^{(0)} = 0$):

$$dw = \frac{1}{3}\, [0{,}0000;\; 1{,}0000;\; -0{,}5000;\; 0{,}0000] + \alpha w = [0{,}0000;\; 0{,}3333;\; -0{,}1667;\; 0{,}0000]$$

$$db = \frac{1}{3}\left(0{,}5000 + (-0{,}5000) + 0{,}5000\right) = 0{,}1667$$

**Epoch 1, mini-batch 2**: $e = \hat{y} - y = [-0{,}5208;\; -0{,}5088;\; 0{,}4378]$. Nhân $X_b^{\top} e$:

$$X_b^{\top} e = [-0{,}6620;\; 0{,}4378;\; -0{,}2938;\; -0{,}6620]$$

Chia 3 được $X_b^{\top} e / 3$; phần phạt L2 lúc này khác 0 vì $w$ đã cập nhật ở mini-batch 1 (rất nhỏ, nhưng mã nguồn vẫn cộng vào trước khi làm tròn):

$$\frac{1}{3}\, X_b^{\top} e = [-0{,}2207;\; 0{,}1459;\; -0{,}0979;\; -0{,}2207]$$

$$\alpha w = [0{,}000000;\; -0{,}000002;\; 0{,}000001;\; 0{,}000000]$$

Cộng hai số hạng rồi tính $db$:

$$dw = \frac{1}{3}\, [-0{,}6620;\; 0{,}4378;\; -0{,}2938;\; -0{,}6620] + \alpha w = [-0{,}2207;\; 0{,}1459;\; -0{,}0979;\; -0{,}2207]$$

$$db = \frac{1}{3}\left((-0{,}5208) + (-0{,}5088) + 0{,}4378\right) = -0{,}1973$$

#### Bước 5: Cập nhật tham số với Momentum

Mã nguồn dùng Momentum (mở rộng so với công thức tài liệu $w \leftarrow w - \eta\,dw$, $b \leftarrow b - \eta\,db$; khi $\mu = 0$ thì hai công thức trùng nhau). Vận tốc cộng dồn hướng của các bước trước với hệ số $\mu$ rồi mới cộng vào tham số; vì `fit_intercept = True` nên hệ số chặn $b$ cũng được cập nhật theo cùng cách:

$$v_w \leftarrow \mu\, v_w - \eta\, dw, \qquad w \leftarrow w + v_w$$

$$v_b \leftarrow \mu\, v_b - \eta\, db, \qquad b \leftarrow b + v_b$$

Các bước giữa hai mini-batch dùng cùng $\eta = 0,5$ và $\mu = 0,9$; `l1_ratio = 0` nên không có bước soft-threshold.

**Epoch 1, mini-batch 1**: dùng $dw$ và $db$ ở Bước 4, vận tốc trước bằng 0:

$$v_w = 0{,}9 \cdot [0{,}0000;\; 0{,}0000;\; 0{,}0000;\; 0{,}0000] - 0{,}5 \cdot [0{,}0000;\; 0{,}3333;\; -0{,}1667;\; 0{,}0000] = [0{,}0000;\; -0{,}1667;\; 0{,}0833;\; 0{,}0000]$$

$$w = [0{,}0000;\; 0{,}0000;\; 0{,}0000;\; 0{,}0000] + v_w = [0{,}0000;\; -0{,}1667;\; 0{,}0833;\; 0{,}0000]$$

$$v_b = 0{,}9 \cdot 0 - 0{,}5 \cdot 0{,}1667 = -0{,}0833$$

$$b = 0 + (-0{,}0833) = -0{,}0833$$

**Epoch 1, mini-batch 2**: dùng $w, b$ vừa có ở trên và $dw, db$ của mini-batch 2 ở Bước 4:

$$v_w = 0{,}9 \cdot [0{,}0000;\; -0{,}1667;\; 0{,}0833;\; 0{,}0000] - 0{,}5 \cdot [-0{,}2207;\; 0{,}1459;\; -0{,}0979;\; -0{,}2207] = [0{,}1103;\; -0{,}2230;\; 0{,}1240;\; 0{,}1103]$$

$$w = [0{,}0000;\; -0{,}1667;\; 0{,}0833;\; 0{,}0000] + v_w = [0{,}1103;\; -0{,}3896;\; 0{,}2073;\; 0{,}1103]$$

$$v_b = 0{,}9 \cdot (-0{,}0833) - 0{,}5 \cdot (-0{,}1973) = 0{,}0236$$

$$b = -0{,}0833 + 0{,}0236 = -0{,}0597$$

Hết epoch 1, tham số là $w = [0{,}1103;\; -0{,}3896;\; 0{,}2073;\; 0{,}1103]$, $b = -0{,}0597$.

#### Bước 6: Loss sau epoch, hàm mục tiêu J và quy tắc adaptive

Sau khi duyệt hết 6 đánh giá của một epoch, mã nguồn tính `loss_train` = BCE trên toàn bộ 6 đánh giá với $(w, b)$ cuối epoch (không phải BCE trung bình các mini-batch), rồi cộng số hạng Regularization L2. Ở đây `l1_ratio = 0` nên hàm mục tiêu là:

$$BCE = -\frac{1}{m}\sum_{i=1}^{m}\left[y_i \ln \hat{y}_i + (1 - y_i)\ln(1 - \hat{y}_i)\right], \qquad m = 6$$

$$J = BCE + \frac{\alpha}{2}\sum_{j=1}^{4} w_j^2$$

Vì `early_stopping = false`, mã nguồn so $J$ với số tốt nhất `best` đã ghi (khởi tạo $+\infty$) theo điều kiện cải thiện $J < \text{best} - \text{tol}$, với `tol` $= 0,0001$. Nếu cải thiện thì `best` $\leftarrow J$ và `no_improve` $\leftarrow 0$; nếu không thì `no_improve` tăng thêm 1. Khi `no_improve` đạt `n_iter_no_change` $= 5$, mã nguồn xét `lr_schedule = adaptive`: nếu $\eta / 5 > 10^{-6}$ thì giảm $\eta \leftarrow \eta / 5$, đặt lại `no_improve` $\leftarrow 0$ rồi chạy tiếp; nếu $\eta / 5 \le 10^{-6}$ thì đặt `converged_ = True` và dừng. (Nhánh `invscaling` của mã nguồn không dùng ở đây; `power_t` vì vậy không ảnh hưởng.) Nếu $J$ không hữu hạn hoặc $J > 10^{12}$ thì mô hình bị coi là phân kỳ và dừng.

**Epoch 1**: sau hai mini-batch $w = [0{,}1103;\; -0{,}3896;\; 0{,}2073;\; 0{,}1103]$, $b = -0{,}0597$. Với cả 6 hàng của ma trận TF-IDF:

$$z = [-0{,}4493;\; 0{,}1874;\; 0{,}1476;\; -0{,}4493;\; 0{,}0963;\; -0{,}4493]$$

$$\hat{y} = [0{,}3895;\; 0{,}5467;\; 0{,}5368;\; 0{,}3895;\; 0{,}5241;\; 0{,}3895]$$

Nhãn $y = [0;\; 1;\; 1;\; 0;\; 1;\; 0]$. Thay vào BCE được `loss_train` $= 0{,}558761$; số hạng phạt $\alpha/2 \sum w_j^2 = 0{,}000001$ nên

$$J = 0{,}558761 + 0{,}000001 = 0{,}558762$$

Vì $J < +\infty - \text{tol}$, epoch 1 cải thiện: `best` $\leftarrow 0{,}558762$, `no_improve` $= 0$.

**Epoch 2**: tham số sau epoch 2 là $w = [0{,}4399;\; -1{,}0122;\; 0{,}6003;\; 0{,}4399]$, $b = 0{,}0963$. Với cả 6 hàng của ma trận TF-IDF:

$$z = [-0{,}9159;\; 0{,}9508;\; 0{,}6966;\; -0{,}9159;\; 0{,}7184;\; -0{,}9159]$$

$$\hat{y} = [0{,}2858;\; 0{,}7213;\; 0{,}6674;\; 0{,}2858;\; 0{,}6723;\; 0{,}2858]$$

Thay vào BCE được `loss_train` $= 0{,}356314$, số hạng phạt $= 0{,}000009$:

$$J = 0{,}356314 + 0{,}000009 = 0{,}356322$$

$J = 0{,}356322 < \text{best} - \text{tol} = 0{,}558662$ nên epoch 2 cũng cải thiện: `best` $\leftarrow 0{,}356322$, `no_improve` $= 0$.

Bảng dưới đây ghi đủ kết quả hai mini-batch của epoch 2 theo thứ tự tính của mã nguồn: trước hết là $z_i, \hat{y}_i, e_i$ cho từng đánh giá, kế đến là BCE, $dw$, $db$ của từng mini-batch, và cuối cùng là giá trị trước, vận tốc, đạo hàm, vận tốc sau, giá trị sau của từng tham số trong Bước 5.

Bảng: Epoch 2: $z$, xác suất và sai số của từng đánh giá {#bang-ct-lr-e2-mau cot=1.5,1.6,1.1,1.6,1.6,1.6}
| Mini-batch | Đánh giá | $y_i$ | $z_i$ | $\hat{y}_i$ | $e_i$ |
|:---:|:---:|:---:|---:|---:|---:|
| MB 1 | Đ3 | 1 | 0,1476 | 0,5368 | −0,4632 |
| MB 1 | Đ5 | 1 | 0,0963 | 0,5241 | −0,4759 |
| MB 1 | Đ1 | 0 | −0,4493 | 0,3895 | 0,3895 |
| MB 2 | Đ2 | 1 | 0,5887 | 0,6431 | −0,3569 |
| MB 2 | Đ4 | 0 | −0,6021 | 0,3539 | 0,3539 |
| MB 2 | Đ6 | 0 | −0,6021 | 0,3539 | 0,3539 |

Bảng: Epoch 2: BCE, đạo hàm $dw$ và $db$ của hai mini-batch {#bang-ct-lr-e2-dh cot=3.2,1.5,1.5,1.5,1.5,1.5,1.5}
| Mini-batch | BCE | $dw$ `dirty` | $dw$ `great` | $dw$ `not` | $dw$ `old` | $db$ |
|---|---:|---:|---:|---:|---:|---:|
| MB 1 (Đ3, Đ5, Đ1) | 0,5872 | −0,1122 | 0,1298 | −0,1544 | −0,1122 | −0,1832 |
| MB 2 (Đ2, Đ4, Đ6) | 0,4383 | −0,0687 | 0,2359 | −0,0687 | −0,0687 | 0,1169 |

Bảng: Epoch 2, mini-batch 1: cập nhật theo Momentum {#bang-ct-lr-e2-capnhat1 cot=1.8,2.4,2.3,2.3,2.3,2.4}
| Tham số | giá trị trước | $v$ trước | $dw$ / $db$ | $v$ sau | giá trị sau |
|---|---:|---:|---:|---:|---:|
| `dirty` | 0,1103 | 0,1103 | −0,1122 | 0,1554 | 0,2657 |
| `great` | −0,3896 | −0,2230 | 0,1298 | −0,2656 | −0,6552 |
| `not` | 0,2073 | 0,1240 | −0,1544 | 0,1888 | 0,3960 |
| `old` | 0,1103 | 0,1103 | −0,1122 | 0,1554 | 0,2657 |
| `b` | −0,0597 | 0,0236 | −0,1832 | 0,1129 | 0,0532 |

Bảng: Epoch 2, mini-batch 2: cập nhật theo Momentum {#bang-ct-lr-e2-capnhat2 cot=1.8,2.4,2.3,2.3,2.3,2.4}
| Tham số | giá trị trước | $v$ trước | $dw$ / $db$ | $v$ sau | giá trị sau |
|---|---:|---:|---:|---:|---:|
| `dirty` | 0,2657 | 0,1554 | −0,0687 | 0,1742 | 0,4399 |
| `great` | −0,6552 | −0,2656 | 0,2359 | −0,3570 | −1,0122 |
| `not` | 0,3960 | 0,1888 | −0,0687 | 0,2042 | 0,6003 |
| `old` | 0,2657 | 0,1554 | −0,0687 | 0,1742 | 0,4399 |
| `b` | 0,0532 | 0,1129 | 0,1169 | 0,0431 | 0,0963 |

#### Kết quả trung gian: chạy tiếp tới khi mã nguồn dừng

Sau epoch 2, mã nguồn chạy tiếp và dừng ở epoch 77 (chưa dùng hết `epochs = 200` vì luật adaptive dừng sớm). Các mốc thay đổi $\eta$, đổi `best`, epoch dừng và kết quả $J$, loss, $w$, $b$ ở những mốc đó:

Bảng: Các mốc giảm η, đổi best và lần dừng {#bang-ct-lr-moc cot=1.45,2.2,1.85,1.85,8.0}
| Epoch | $\eta$ | loss | J | Diễn biến |
|:---:|---:|---:|---:|---|
| 1 | 0,5 | 0,558761 | 0,558762 | minh họa đầy đủ ở trên |
| 2 | 0,5 | 0,356314 | 0,356322 | minh họa đầy đủ ở trên |
| 36 | 0,5 | 0,002020 | 0,002515 | `no_improve = 5` → $\eta$ sau $= 0,1$ |
| 37 | 0,1 | 0,002004 | 0,002501 | J < best − tol → best = J (lần cuối J giảm quá tol) |
| 42 | 0,1 | 0,001956 | 0,002457 | `no_improve = 5` → $\eta$ sau $= 0,02$ |
| 47 | 0,02 | 0,001935 | 0,002437 | `no_improve = 5` → $\eta$ sau $= 0,004$ |
| 52 | 0,004 | 0,001927 | 0,002430 | `no_improve = 5` → $\eta$ sau $= 0,0008$ |
| 57 | 0,0008 | 0,001924 | 0,002427 | `no_improve = 5` → $\eta$ sau $= 0,00016$ |
| 62 | 0,00016 | 0,001923 | 0,002426 | `no_improve = 5` → $\eta$ sau $= 0,000032$ |
| 67 | 0,000032 | 0,001923 | 0,002426 | `no_improve = 5` → $\eta$ sau $= 0,0000064$ |
| 72 | 0,0000064 | 0,001923 | 0,002426 | `no_improve = 5` → $\eta$ sau $= 0,00000128$ |
| 77 | 0,00000128 | 0,001923 | 0,002426 | dừng (η/5 $\le 10^{-6}$) |

Bảng: Trọng số và hệ số chặn tại các mốc {#bang-ct-lr-moc-w cot=1.45,2.3,2.3,2.3,2.3,2.3}
| Epoch | $w_{dirty}$ | $w_{great}$ | $w_{not}$ | $w_{old}$ | $b$ |
|:---:|---:|---:|---:|---:|---:|
| 1 | 0,1103 | −0,3896 | 0,2073 | 0,1103 | −0,0597 |
| 2 | 0,4399 | −1,0122 | 0,6003 | 0,4399 | 0,0963 |
| 36 | 3,4333 | −7,4364 | 4,4959 | 3,4333 | 1,0723 |
| 37 | 3,4370 | −7,4448 | 4,5025 | 3,4370 | 1,0756 |
| 42 | 3,4488 | −7,4716 | 4,5239 | 3,4488 | 1,0861 |
| 47 | 3,4539 | −7,4834 | 4,5334 | 3,4539 | 1,0906 |
| 52 | 3,4558 | −7,4880 | 4,5371 | 3,4558 | 1,0924 |
| 57 | 3,4566 | −7,4897 | 4,5385 | 3,4566 | 1,0931 |
| 62 | 3,4568 | −7,4903 | 4,5390 | 3,4568 | 1,0933 |
| 67 | 3,4569 | −7,4905 | 4,5391 | 3,4569 | 1,0934 |
| 72 | 3,4570 | −7,4906 | 4,5392 | 3,4570 | 1,0934 |
| 77 | 3,4570 | −7,4906 | 4,5392 | 3,4570 | 1,0934 |

Sau epoch 37, $J$ vẫn giảm nhưng tổng mức giảm so với `best` không vượt quá `tol`, nên `best_epoch_` dừng ở 37. Vì `early_stopping = false`, mã nguồn trả về tham số của epoch cuối cùng, không quay lại epoch 37.

Kết quả cuối của bản chạy tay sau khi mã nguồn dừng: $w = [3{,}4570;\; -7{,}4906;\; 4{,}5392;\; 3{,}4570]$, $b = 1{,}0934$, `n_iter_` $= 77$, `best_epoch_` $= 37$, `converged_` $= true$. Các giá trị `loss_train`, `objective`, `lr` của mọi epoch và `coef_`, `intercept_`, `n_iter_` đều khớp với `LogisticRegressionGD` trong `src/train_logistic.py` (cũng khớp cho `epochs = 1` và `epochs = 2`).

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Lấy một đánh giá validation thật, ngắn, chưa hề dùng để học: dòng 149319 của tập validation, nguyên văn “do not use the valet parking.....they wrecked our truck and they lied about it....!”. Đánh giá có `Rating` $= 2$ nên nhãn thật `urgent` $= 1$. Tách từ đánh giá này chỉ có `not` nằm trong 4 từ của từ vựng (xuất hiện 1 lần); `dirty`, `great`, `old` không có nên bằng 0. Dùng đúng $idf$ đã học ở trên cho `not`:

$$idf_{not} = \ln\left(\frac{1 + 6}{1 + 2}\right) + 1 = 1{,}8473$$

Đánh giá này chỉ có một thành phần khác 0 nên sau chuẩn hóa L2:

$$x_{\text{validation}} = [0{,}0000;\; 0{,}0000;\; 1{,}0000;\; 0{,}0000] \qquad \text{(cột: dirty, great, not, old)}$$

Thay vào Bước 2 với tham số cuối cùng:

$$w = [3{,}4570;\; -7{,}4906;\; 4{,}5392;\; 3{,}4570],\qquad b = 1{,}0934$$

$$z = [0{,}0000;\; 0{,}0000;\; 1{,}0000;\; 0{,}0000] \cdot [3{,}4570;\; -7{,}4906;\; 4{,}5392;\; 3{,}4570] + (1{,}0934) = 5{,}6326$$

$$\hat{y} = \sigma(z) = \frac{1}{1 + e^{-5{,}6326}} = 0{,}9964$$

Hàm `predict` của mô hình nhỏ so $\hat{y} = 0,9964$ với ngưỡng $0{,}5$: vì $0,9964 \ge 0{,}5$ nên dự đoán `urgent = 1`. Nhãn thật là 1 nên mô hình nhỏ dự đoán đúng. Nếu đánh giá chứa `great` mà không có từ khẩn nào khác, $z = -7{,}4906 + 1{,}0934 = -6{,}3972$ và Sigmoid cho xác suất rất nhỏ, tức mô hình đẩy về `urgent = 0`.

**Giải thích dấu của $w$.** Các trọng số có dấu phản ánh từ nào đi với lớp nào trong 6 đánh giá đã học: $w_{dirty} = 3{,}4570$ và $w_{old} = 3{,}4570$ dương, bằng nhau (vì `dirty` và `old` cùng xuất hiện ở các đánh giá khẩn Đ2, Đ5, với cùng $tf = 1$ nên hai cột đầu vào giống nhau; gradient và momentum cho hai trọng số giống nhau từ đầu); $w_{great} = -7{,}4906$ âm vì `great` chỉ có trong 3 đánh giá không khẩn (Đ1, Đ4, Đ6); $w_{not} = 4{,}5392$ dương vì `not` chỉ có trong 2 đánh giá khẩn (Đ2, Đ3). Hệ số chặn $b = 1{,}0934$ dương: khi mọi đặc trưng bằng 0 thì $z = b$ nghiêng về lớp 1; khi có `great` thì $w_{great}$ kéo $z$ xuống mạnh, còn khi có `dirty`/`not`/`old` thì các trọng số dương kéo $z$ lên.

**So với mô hình đã chốt.** Đưa nguyên văn đánh giá dòng 149319 qua `mo_hinh_chot('review_khan__logistic')` (Pipeline TF-IDF 10.000 đặc trưng + Logistic RegressionGD đã huấn luyện trên tập train đầy đủ): xác suất lớp khẩn là $0,366106$. Ngưỡng lưu trong `models/final/review_khan__logistic.json` là `threshold` $= 0,201584$ (viết gọn 0,2016), được chọn trên validation bởi `threshold_for_recall` trong `src/finalize.py` với `URGENT_RECALL` $= 0,90$: sắp xác suất của các đánh giá `urgent = 1` trên validation giảm dần, lấy $k = \text{ceil}(0,90 \times 3016) = 2715$ (trên 22.500 đánh giá validation có 13,40% là khẩn), ngưỡng là xác suất thứ $k$. Vì vậy với ngưỡng 0,2016, xác suất $0,366106$ của đánh giá này $\ge$ 0,2016 nên mô hình đã chốt gắn cờ `urgent = 1`; tại ngưỡng mặc định $0{,}5$ của `predict` thì $0,366106 < 0{,}5$ nên `predict` trả về 0 (bỏ sót). Đây là vai trò của ngưỡng thấp hơn $0{,}5$: đánh đổi precision để recall lớp khẩn đạt mục tiêu (trong json, recall validation tại ngưỡng $0{,}5$ là 0,7092).

**Không áp ngưỡng 0,2016 cho mô hình nhỏ.** Bản chạy tay chỉ so $\hat{y}$ với ngưỡng $0{,}5$ của hàm `predict`, không so với 0,2016 và không dùng 0,2016 làm ngưỡng cho mô hình 4 đặc trưng. Lý do: ngưỡng 0,2016 được chọn trên validation cho mô hình đã chốt có 10.000 đặc trưng học từ 105.000 đánh giá train, gắn với phân bố xác suất của chính mô hình đó và mục tiêu recall $\ge 0,90$ trên validation; mô hình nhỏ chỉ có 4 đặc trưng học từ 6 đánh giá, không có cùng thang xác suất nên một ngưỡng chép sang không còn bảo đảm recall. Hơn nữa xác suất của hai mô hình không so sánh trực tiếp được: ở đánh giá này mô hình nhỏ cho 0,9964 còn mô hình đã chốt cho 0,366106.

Khi chạy mã nguồn huấn luyện của dự án (`src/train_logistic.py`) trên cùng dữ liệu và tham số, ma trận TF-IDF, từ vựng, `idf_`, `loss_train`, `objective`, `lr` từng epoch, `coef_`, `intercept_`, `n_iter_`, `predict_proba` (cả `epochs = 1`, `epochs = 2` và lần chạy đủ tới epoch dừng) đều trùng với kết quả tính tay.
