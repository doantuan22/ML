### Phân loại thời điểm hủy với Random Forest

#### Mô tả dữ liệu đầu vào

Bài toán phân loại thời điểm hủy của các đơn đã hủy (`is_canceled = 1`) thành 3 lớp `Sat_ngay`, `Som`, `Vua` dựa trên số ngày hủy trước khi đến (`cancel_gap`). Dữ liệu chạy tay gồm 9 đơn thật rút từ tập train của `bookings_clean` (2 `Sat_ngay`, 4 `Som`, 3 `Vua`, `random_state = 0`), qua One-hot Encoding và giữ 7 đặc trưng: $x_1$ `lead_time`, $x_2$ `adr`, $x_3$ `total_nights`, $x_4$ `distribution_channel_TA/TO`, $x_5$ `total_of_special_requests`, $x_6$ `market_segment_Online TA`, $x_7$ `total_guests`.

$$y = \begin{cases} \text{Sát ngày} & \text{nếu } gap \le 7 \text{ hoặc No-Show} \\ \text{Vừa} & \text{nếu } 8 \le gap \le 30 \\ \text{Sớm} & \text{nếu } gap > 30 \end{cases}$$

$$x_4 = \begin{cases} 1 & \text{nếu kênh phân phối là TA/TO} \\ 0 & \text{nếu khác} \end{cases} \qquad x_6 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}$$

Bảng: 9 đơn train và bảy đặc trưng sau tiền xử lý {#bang-rf-dac-trung cot=0.8,1.3,0.9,1.8,0.9,1.1,0.7,0.7,0.7,0.7,0.7,1.5}
| Đơn | Dòng | `gap` | Cọc | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ | $x_6$ | $x_7$ | $y$ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| D1 | 8365 | 128 | No Deposit | 289 | 64 | 3 | 1 | 0 | 0 | 2 | Som |
| D2 | 10108 | 134 | No Deposit | 134 | 26 | 14 | 1 | 0 | 0 | 2 | Som |
| D3 | 12887 | 61 | No Deposit | 151 | 151 | 7 | 1 | 0 | 0 | 2 | Som |
| D4 | 52177 | 26 | No Deposit | 77 | 116,1 | 3 | 1 | 0 | 1 | 2 | Vua |
| D5 | 60131 | 5 | No Deposit | 28 | 148,91 | 10 | 1 | 1 | 1 | 1 | Sat_ngay |
| D6 | 63085 | 14 | No Deposit | 19 | 88 | 2 | 1 | 1 | 1 | 2 | Vua |
| D7 | 65932 | 75 | No Deposit | 77 | 101,25 | 4 | 0 | 1 | 0 | 2 | Som |
| D8 | 68173 | 0 | No Deposit | 68 | 110 | 3 | 0 | 0 | 0 | 1 | Sat_ngay |
| D9 | 71093 | 21 | No Deposit | 170 | 117 | 2 | 1 | 0 | 1 | 2 | Vua |

**Tham số** (chốt → chạy tay): `n_estimators`: 100 → 3; `max_depth`: 12 → 3; `max_features = 0,33` ($m=22\to 2$); `criterion = gini`; `min_samples_split = 2`; `min_samples_leaf = 2`; `min_impurity_decrease = 0,0`; `class_weight = balanced`; `voting = soft`; `random_state`: 42 → 20. Thứ tự lớp: `Sat_ngay`, `Som`, `Vua`.

#### Bước 1: Tạo mẫu Bootstrap

$$i_r^{(b)} \sim \text{Uniform}\{1, \ldots, N\}, \qquad r = 1, \ldots, N, \quad \text{rút có hoàn lại}$$

Bảng: Ba mẫu Bootstrap và trọng số lớp của ba cây {#bang-rf-bootstrap cot=0.7,1.8,3.6,1.6,1.8,1.5,2.2}
| Cây | Seed | 9 lần rút | Bị bỏ | Tỷ lệ | $m_c$ | $w_c$ |
|:---:|---|---|---|---|:---:|:---:|
| 1 | 2077350636 | D7, D2, D6, D2, D5, D9, D5, D2, D5 | D1, D3, D4, D8 | 5/9 = 0,5556 | 3/4/2 | 1/0,75/1,5 |
| 2 | 610234345 | D7, D5, D7, D6, D8, D1, D7, D3, D2 | D4, D9 | 7/9 = 0,7778 | 2/6/1 | 1,5/0,5/3 |
| 3 | 296773877 | D1, D8, D4, D6, D2, D1, D3, D9, D4 | D5, D7 | 7/9 = 0,7778 | 1/4/4 | 3/0,75/0,75 |

#### Bước 2: Dựng ba cây độc lập

$$w_c = \frac{m}{K \cdot m_c}, \qquad p_c(S) = \frac{W_c(S)}{W(S)}, \qquad Gini(S) = 1 - \sum_{c=1}^{3} p_c(S)^2$$

$$t = \frac{a + b}{2}, \qquad GG(S;\ j, t) = Gini(S) - \frac{W(S_\text{trái})}{W(S)}\,Gini(S_\text{trái}) - \frac{W(S_\text{phải})}{W(S)}\,Gini(S_\text{phải})$$

**Cây 1** ($w = (1, 0,75, 1,5)$):

**Nút 0** (sâu 0, $n = 9$, $W = 9$: 3 / 3 / 3; rút $x_6$ Online TA và $x_2$ adr):

$$Gini(S_{1,0}) = 1 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 = 0{,}6667$$

Bảng: Cây 1, nút 0: mọi ngưỡng hợp lệ {#bang-rf-cay1-nut0 cot=2.7,1.9,1.6,2.4,1.5,2.4,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_6$ Online TA | **0 và 1** | **0,5** | 0 / 3 / 0 | 0,0000 | 3 / 0 / 3 | 0,5000 | **0,3333** |
| $x_2$ adr | 26 và 88 | 57 | 0 / 2,25 / 0 | 0,0000 | 3 / 0,75 / 3 | 0,5926 | 0,2222 |
| $x_2$ adr | 88 và 101,25 | 94,625 | 0 / 2,25 / 1,5 | 0,4800 | 3 / 0,75 / 1,5 | 0,5714 | 0,1333 |
| $x_2$ adr | 101,25 và 117 | 109,125 | 0 / 3 / 1,5 | 0,4444 | 3 / 0 / 1,5 | 0,4444 | 0,2222 |
| $x_2$ adr | 117 và 148,91 | 132,955 | 0 / 3 / 3 | 0,5000 | 3 / 0 / 0 | 0,0000 | 0,3333 |

Chọn $x_6$ Online TA $\le 0{,}5$ → nút 1, nút 2:

$$Gini(S_\text{trái}) = 1 - \left(\frac{0}{3}\right)^2 - \left(\frac{3}{3}\right)^2 - \left(\frac{0}{3}\right)^2 = 0{,}0000, \qquad Gini(S_\text{phải}) = 1 - \left(\frac{3}{6}\right)^2 - \left(\frac{0}{6}\right)^2 - \left(\frac{3}{6}\right)^2 = 0{,}5000$$

$$GG(S_{1,0};\ x_6 \le 0{,}5) = 0{,}6667 - \frac{3}{9} \times 0{,}0000 - \frac{6}{9} \times 0{,}5000 = 0{,}3333$$

**Nút 1** (lá, Gini = 0, nút đã thuần khiết): $n = 4$, $W = (0 / 3 / 0)$, $Gini = 0,0000$, $p = [0{,}0000;\; 1{,}0000;\; 0{,}0000]$.

**Nút 2** (sâu 1, $n = 5$, $W = 6$: 3 / 0 / 3; rút $x_2$ adr và $x_3$ total_nights):

$$Gini(S_{1,2}) = 1 - \left(\frac{3}{6}\right)^2 - \left(\frac{0}{6}\right)^2 - \left(\frac{3}{6}\right)^2 = 0{,}5000$$

Bảng: Cây 1, nút 2: mọi ngưỡng hợp lệ {#bang-rf-cay1-nut2 cot=2.7,1.9,1.6,2.4,1.5,2.4,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_2$ adr | **117 và 148,91** | **132,955** | 0 / 0 / 3 | 0,0000 | 3 / 0 / 0 | 0,0000 | **0,5000** |
| $x_3$ total_nights | 2 và 10 | 6 | 0 / 0 / 3 | 0,0000 | 3 / 0 / 0 | 0,0000 | 0,5000 |

Chọn $x_2$ adr $\le 132{,}955$ → nút 3, nút 4:

$$Gini(S_\text{trái}) = 1 - \left(\frac{0}{3}\right)^2 - \left(\frac{0}{3}\right)^2 - \left(\frac{3}{3}\right)^2 = 0{,}0000, \qquad Gini(S_\text{phải}) = 1 - \left(\frac{3}{3}\right)^2 - \left(\frac{0}{3}\right)^2 - \left(\frac{0}{3}\right)^2 = 0{,}0000$$

$$GG(S_{1,2};\ x_2 \le 132{,}955) = 0{,}5000 - \frac{3}{6} \times 0{,}0000 - \frac{3}{6} \times 0{,}0000 = 0{,}5000$$

**Nút 3** (lá, Gini = 0, nút đã thuần khiết): $n = 2$, $W = (0 / 0 / 3)$, $Gini = 0,0000$, $p = [0{,}0000;\; 0{,}0000;\; 1{,}0000]$.

**Nút 4** (lá, Gini = 0, nút đã thuần khiết): $n = 3$, $W = (3 / 0 / 0)$, $Gini = 0,0000$, $p = [1{,}0000;\; 0{,}0000;\; 0{,}0000]$.

**Cây 2** ($w = (1,5, 0,5, 3)$):

**Nút 0** ($n = 9$, $W = (3 / 3 / 3)$; rút $x_5$ yêu cầu và $x_7$ total_guests):

$$Gini(S_{2,0}) = 1 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 = 0{,}6667$$

Bảng: Cây 2, nút 0: mọi ngưỡng hợp lệ {#bang-rf-cay2-nut0 cot=2.7,1.9,1.6,2.4,1.5,2.4,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_5$ yêu cầu | 0 và 1 | 0,5 | 1,5 / 1,5 / 0 | 0,5000 | 1,5 / 1,5 / 3 | 0,6250 | 0,0833 |
| $x_7$ total_guests | **1 và 2** | **1,5** | 3 / 0 / 0 | 0,0000 | 0 / 3 / 3 | 0,5000 | **0,3333** |

Chọn $x_7$ total_guests $\le 1{,}5$ → nút 1, nút 2:

$$GG(S_{2,0};\ x_7 \le 1{,}5) = 0{,}6667 - \frac{3}{9} \times 0{,}0000 - \frac{6}{9} \times 0{,}5000 = 0{,}3333$$

**Nút 1** (lá, Gini = 0, nút đã thuần khiết): $n = 2$, $W = (3 / 0 / 0)$, $Gini = 0,0000$, $p = [1{,}0000;\; 0{,}0000;\; 0{,}0000]$.

**Nút 2** (sâu 1, $n = 7$, $W = (0 / 3 / 3)$, $Gini = 0,5000$; rút $x_7$ total_guests và $x_4$ TA/TO):

Bảng: Cây 2, nút 2: mọi ngưỡng hợp lệ {#bang-rf-cay2-nut2 cot=2.7,1.9,1.6,2.4,1.5,2.4,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_4$ TA/TO | **0 và 1** | **0,5** | 0 / 1,5 / 0 | 0,0000 | 0 / 1,5 / 3 | 0,4444 | **0,1667** |

Chọn $x_4$ TA/TO $\le 0{,}5$ → nút 3, nút 4:

$$GG(S_{2,2};\ x_4 \le 0{,}5) = 0{,}5000 - \frac{1{,}5}{6} \times 0{,}0000 - \frac{4{,}5}{6} \times 0{,}4444 = 0{,}1667$$

**Nút 3** (lá, Gini = 0, nút đã thuần khiết): $n = 3$, $W = (0 / 1,5 / 0)$, $Gini = 0,0000$, $p = [0{,}0000;\; 1{,}0000;\; 0{,}0000]$.

**Nút 4** (lá, không có ngưỡng hợp lệ): $n = 4$, $W = (0 / 1,5 / 3)$, $Gini = 0,4444$, $p = [0{,}0000;\; 0{,}3333;\; 0{,}6667]$.

**Cây 3** ($w = (3, 0,75, 0,75)$):

**Nút 0** ($n = 9$, $W = (3 / 3 / 3)$; rút $x_5$ yêu cầu và $x_1$ lead_time):

$$Gini(S_{3,0}) = 1 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 = 0{,}6667$$

Bảng: Cây 3, nút 0: mọi ngưỡng hợp lệ {#bang-rf-cay3-nut0 cot=2.7,1.9,1.6,2.4,1.5,2.4,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_1$ lead_time | **68 và 77** | **72,5** | 3 / 0 / 0,75 | 0,3200 | 0 / 3 / 2,25 | 0,4898 | **0,2476** |
| $x_1$ lead_time | 77 và 134 | 105,5 | 3 / 0 / 2,25 | 0,4898 | 0 / 3 / 0,75 | 0,3200 | 0,2476 |
| $x_1$ lead_time | 134 và 151 | 142,5 | 3 / 0,75 / 2,25 | 0,5938 | 0 / 2,25 / 0,75 | 0,3750 | 0,1458 |
| $x_1$ lead_time | 151 và 170 | 160,5 | 3 / 1,5 / 2,25 | 0,6420 | 0 / 1,5 / 0,75 | 0,4444 | 0,0741 |
| $x_1$ lead_time | 170 và 289 | 229,5 | 3 / 1,5 / 3 | 0,6400 | 0 / 1,5 / 0 | 0,0000 | 0,1333 |

Chọn $x_1$ lead_time $\le 72{,}5$ → nút 1, nút 2:

$$GG(S_{3,0};\ x_1 \le 72{,}5) = 0{,}6667 - \frac{3{,}75}{9} \times 0{,}3200 - \frac{5{,}25}{9} \times 0{,}4898 = 0{,}2476$$

**Nút 1** (lá, 2 < 2 × `min_samples_leaf` = 4): $n = 2$, $W = (3 / 0 / 0,75)$, $Gini = 0,3200$, $p = [0{,}8000;\; 0{,}0000;\; 0{,}2000]$.

**Nút 2** (sâu 1, $n = 7$, $W = (0 / 3 / 2,25)$, $Gini = 0,4898$; rút $x_2$ adr và $x_3$ total_nights):

Bảng: Cây 3, nút 2: mọi ngưỡng hợp lệ {#bang-rf-cay3-nut2 cot=2.7,1.9,1.6,2.4,1.5,2.4,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_2$ adr | **64 và 116,1** | **90,05** | 0 / 2,25 / 0 | 0,0000 | 0 / 0,75 / 2,25 | 0,3750 | **0,2755** |
| $x_2$ adr | 116,1 và 117 | 116,55 | 0 / 2,25 / 1,5 | 0,4800 | 0 / 0,75 / 0,75 | 0,5000 | 0,0041 |
| $x_3$ total_nights | 3 và 7 | 5 | 0 / 1,5 / 2,25 | 0,4800 | 0 / 1,5 / 0 | 0,0000 | 0,1469 |

Chọn $x_2$ adr $\le 90{,}05$ → nút 3, nút 4:

$$GG(S_{3,2};\ x_2 \le 90{,}05) = 0{,}4898 - \frac{2{,}25}{5{,}25} \times 0{,}0000 - \frac{3}{5{,}25} \times 0{,}3750 = 0{,}2755$$

**Nút 3** (lá, Gini = 0, nút đã thuần khiết): $n = 3$, $W = (0 / 2,25 / 0)$, $Gini = 0,0000$, $p = [0{,}0000;\; 1{,}0000;\; 0{,}0000]$.

**Nút 4** (sâu 2, $n = 4$, $W = (0 / 0,75 / 2,25)$, $Gini = 0,3750$; rút $x_5$ yêu cầu và $x_1$ lead_time):

Bảng: Cây 3, nút 4: mọi ngưỡng hợp lệ {#bang-rf-cay3-nut4 cot=2.7,1.9,1.6,2.4,1.5,2.4,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_1$ lead_time | **77 và 151** | **114** | 0 / 0 / 1,5 | 0,0000 | 0 / 0,75 / 0,75 | 0,5000 | **0,1250** |

Chọn $x_1$ lead_time $\le 114$ → nút 5, nút 6:

$$GG(S_{3,4};\ x_1 \le 114) = 0{,}3750 - \frac{1{,}5}{3} \times 0{,}0000 - \frac{1{,}5}{3} \times 0{,}5000 = 0{,}1250$$

**Nút 5** (lá, Gini = 0, nút đã thuần khiết): $n = 2$, $W = (0 / 0 / 1,5)$, $Gini = 0,0000$, $p = [0{,}0000;\; 0{,}0000;\; 1{,}0000]$.

**Nút 6** (lá, đã ở độ sâu 3 = `max_depth`): $n = 2$, $W = (0 / 0,75 / 0,75)$, $Gini = 0,5000$, $p = [0{,}0000;\; 0{,}5000;\; 0{,}5000]$.

#### Bước 3: Tổng hợp ba cây theo Soft Voting

$$p_c(\text{lá}) = \frac{W_c(\text{lá})}{W(\text{lá})}, \qquad p^{(b)} = [p_\text{Sat}^{(b)};\ p_\text{Som}^{(b)};\ p_\text{Vua}^{(b)}], \qquad P_\text{soft} = \frac{1}{B}\sum_{b=1}^{B} p^{(b)}$$

$$\hat{y}^{(b)} = \text{argmax}_c\ p_c^{(b)}, \qquad P_\text{hard}(c) = \frac{\text{số cây dự đoán lớp } c}{B}$$

Bảng: Xác suất ba lớp tại các lá của ba cây {#bang-rf-la cot=0.7,0.7,0.7,2.2,1.3,1.3,1.3,1.6}
| Cây | Lá | $n$ | $W$ Sat/Som/Vua | $p_\text{Sat}$ | $p_\text{Som}$ | $p_\text{Vua}$ | Lớp |
|:---:|:---:|:---:|---:|---:|---:|---:|:---:|
| 1 | 1 | 4 | 0 / 3 / 0 | 0,0000 | 1,0000 | 0,0000 | Som |
| 1 | 3 | 2 | 0 / 0 / 3 | 0,0000 | 0,0000 | 1,0000 | Vua |
| 1 | 4 | 3 | 3 / 0 / 0 | 1,0000 | 0,0000 | 0,0000 | Sat_ngay |
| 2 | 1 | 2 | 3 / 0 / 0 | 1,0000 | 0,0000 | 0,0000 | Sat_ngay |
| 2 | 3 | 3 | 0 / 1,5 / 0 | 0,0000 | 1,0000 | 0,0000 | Som |
| 2 | 4 | 4 | 0 / 1,5 / 3 | 0,0000 | 0,3333 | 0,6667 | Vua |
| 3 | 1 | 2 | 3 / 0 / 0,75 | 0,8000 | 0,0000 | 0,2000 | Sat_ngay |
| 3 | 3 | 3 | 0 / 2,25 / 0 | 0,0000 | 1,0000 | 0,0000 | Som |
| 3 | 5 | 2 | 0 / 0 / 1,5 | 0,0000 | 0,0000 | 1,0000 | Vua |
| 3 | 6 | 2 | 0 / 0,75 / 0,75 | 0,0000 | 0,5000 | 0,5000 | Som |

#### Kết quả trung gian: ba cây và độ quan trọng thuộc tính

Bảng: Các nút của cây 1 {#bang-rf-cay1 cot=0.9,4.0,0.7,2.2,1.2,4.6}
| Nút | Đường đi từ gốc | $n$ | $W$ Sat/Som/Vua | Gini | Phép chia / dừng |
|:---:|---|:---:|---:|---:|---|
| 0 | Gốc | 9 | 3 / 3 / 3 | 0,6667 | $x_6 \le 0{,}5$ (GG 0,3333) |
| 1 | $x_6 \le 0{,}5$ | 4 | 0 / 3 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 2 | $x_6 > 0{,}5$ | 5 | 3 / 0 / 3 | 0,5000 | $x_2 \le 132{,}955$ (GG 0,5000) |
| 3 | $x_6 > 0{,}5$; $x_2 \le 132{,}955$ | 2 | 0 / 0 / 3 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 4 | $x_6 > 0{,}5$; $x_2 > 132{,}955$ | 3 | 3 / 0 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |

Bảng: Các nút của cây 2 {#bang-rf-cay2 cot=0.9,4.0,0.7,2.2,1.2,4.6}
| Nút | Đường đi từ gốc | $n$ | $W$ Sat/Som/Vua | Gini | Phép chia / dừng |
|:---:|---|:---:|---:|---:|---|
| 0 | Gốc | 9 | 3 / 3 / 3 | 0,6667 | $x_7 \le 1{,}5$ (GG 0,3333) |
| 1 | $x_7 \le 1{,}5$ | 2 | 3 / 0 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 2 | $x_7 > 1{,}5$ | 7 | 0 / 3 / 3 | 0,5000 | $x_4 \le 0{,}5$ (GG 0,1667) |
| 3 | $x_7 > 1{,}5$; $x_4 \le 0{,}5$ | 3 | 0 / 1,5 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 4 | $x_7 > 1{,}5$; $x_4 > 0{,}5$ | 4 | 0 / 1,5 / 3 | 0,4444 | Lá: không có ngưỡng hợp lệ |

Bảng: Các nút của cây 3 {#bang-rf-cay3 cot=0.9,4.0,0.7,2.2,1.2,4.6}
| Nút | Đường đi từ gốc | $n$ | $W$ Sat/Som/Vua | Gini | Phép chia / dừng |
|:---:|---|:---:|---:|---:|---|
| 0 | Gốc | 9 | 3 / 3 / 3 | 0,6667 | $x_1 \le 72{,}5$ (GG 0,2476) |
| 1 | $x_1 \le 72{,}5$ | 2 | 3 / 0 / 0,75 | 0,3200 | Lá: 2 < 2 × `min_samples_leaf` = 4 |
| 2 | $x_1 > 72{,}5$ | 7 | 0 / 3 / 2,25 | 0,4898 | $x_2 \le 90{,}05$ (GG 0,2755) |
| 3 | $x_1 > 72{,}5$; $x_2 \le 90{,}05$ | 3 | 0 / 2,25 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 4 | $x_1 > 72{,}5$; $x_2 > 90{,}05$ | 4 | 0 / 0,75 / 2,25 | 0,3750 | $x_1 \le 114$ (GG 0,1250) |
| 5 | $x_1 > 72{,}5$; $x_2 > 90{,}05$; $x_1 \le 114$ | 2 | 0 / 0 / 1,5 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 6 | $x_1 > 72{,}5$; $x_2 > 90{,}05$; $x_1 > 114$ | 2 | 0 / 0,75 / 0,75 | 0,5000 | Lá: đã ở độ sâu 3 = `max_depth` |

$$I_j^{(b)} = \sum_{S \text{ chia bởi } j \text{ trong cây } b} \frac{W(S)}{W_\text{gốc}}\,GG(S), \qquad \tilde I_j^{(b)} = \frac{I_j^{(b)}}{\sum_k I_k^{(b)}}, \qquad \bar I_j = \frac{1}{B}\sum_{b=1}^{B} \tilde I_j^{(b)}$$

$$I_{2}^{(1)} = \frac{6}{9} \times 0{,}5000 = 0{,}3333, \qquad \tilde I_{2}^{(1)} = \frac{0{,}3333}{0{,}6667} = 0{,}5000$$

$$I_{6}^{(1)} = \frac{9}{9} \times 0{,}3333 = 0{,}3333, \qquad \tilde I_{6}^{(1)} = \frac{0{,}3333}{0{,}6667} = 0{,}5000$$

Bảng: Độ quan trọng thuộc tính của ba cây và trung bình {#bang-rf-quan-trong cot=1.8,1.5,1.5,1.5,1.5,1.5,1.5,1.5}
| Cây | $\tilde I_1$ | $\tilde I_2$ | $\tilde I_3$ | $\tilde I_4$ | $\tilde I_5$ | $\tilde I_6$ | $\tilde I_7$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cây 1 | 0,0000 | 0,5000 | 0,0000 | 0,0000 | 0,0000 | 0,5000 | 0,0000 |
| Cây 2 | 0,0000 | 0,0000 | 0,0000 | 0,2500 | 0,0000 | 0,0000 | 0,7500 |
| Cây 3 | 0,6429 | 0,3571 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| Trung bình $\bar I_j$ | 0,2143 | 0,2857 | 0,0000 | 0,0833 | 0,0000 | 0,1667 | 0,2500 |

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Với mỗi đơn mới, Random Forest cho vector đặc trưng $x$ đi qua từng cây để lấy vector xác suất 3 lớp tại lá, rồi tính trung bình (Soft Voting) và chọn lớp lớn nhất. Ở mô hình chốt (100 cây), nhãn giữ theo xác suất thô còn xác suất hiệu chỉnh Sigmoid dùng để ước tính tiền có thể mất. Minh họa trên đơn validation dòng 69 (`cancel_gap` = 15, `deposit_type` = No Deposit), $x = [63;\; 82;\; 2;\; 1;\; 2;\; 1;\; 2]$:

- Cây 1: Nút 0: $x_6 = 1 > 0{,}5$ → 2; Nút 2: $x_2 = 82 \le 132{,}955$ → 3 (lá 3, $W = (0 / 0 / 3)$, $p^{(1)} = [0{,}0000;\; 0{,}0000;\; 1{,}0000]$).

- Cây 2: Nút 0: $x_7 = 2 > 1{,}5$ → 2; Nút 2: $x_4 = 1 > 0{,}5$ → 4 (lá 4, $W = (0 / 1,5 / 3)$, $p^{(2)} = [0{,}0000;\; 0{,}3333;\; 0{,}6667]$).

- Cây 3: Nút 0: $x_1 = 63 \le 72{,}5$ → 1 (lá 1, $W = (3 / 0 / 0,75)$, $p^{(3)} = [0{,}8000;\; 0{,}0000;\; 0{,}2000]$).

$$\bar P = \frac{1}{3}\left([0{,}0000;\; 0{,}0000;\; 1{,}0000] + [0{,}0000;\; 0{,}3333;\; 0{,}6667] + [0{,}8000;\; 0{,}0000;\; 0{,}2000]\right) = [0{,}2667;\; 0{,}1111;\; 0{,}6222]$$

Soft Voting → `Vua` (nhãn thật: `Vua`); Hard Voting (Vua, Vua, Sat_ngay) → $P_\text{hard} = [0{,}3333;\; 0{,}0000;\; 0{,}6667]$, nhãn `Vua`.

**Hậu xử lý (Sigmoid Calibration trên mô hình chốt 100 cây):** $p_\text{thô} = [0{,}0953;\; 0{,}4129;\; 0{,}4918]$, $\epsilon = 2{,}22 \times 10^{-16}$:

$$\tilde p_c = \text{clip}(p_c;\ \epsilon,\ 1-\epsilon), \qquad T_c = \ln\frac{\tilde p_c}{1-\tilde p_c}, \qquad q_c = \frac{1}{1 + e^{a_c T_c + b_c}}, \qquad P^\text{cal}_c = \frac{q_c}{\sum_{c'} q_{c'}}$$

Bảng: Sigmoid Calibration cho đơn validation dòng 69 {#bang-rf-hieu-chinh cot=1.6,1.7,1.7,1.9,1.9,1.7,2.2}
| Lớp | $a_c$ | $b_c$ | $p_c$ thô | $T_c$ | $q_c$ | $P^\text{cal}_c$ |
|---|---:|---:|---:|---:|---:|---:|
| Sat_ngay | −1,2657 | 0,2778 | 0,0953 | −2,2504 | 0,0420 | 0,0391 |
| Som | −1,2713 | −0,6084 | 0,4129 | −0,3520 | 0,5401 | 0,5023 |
| Vua | −1,3390 | −0,0162 | 0,4918 | −0,0328 | 0,4931 | 0,4586 |

Kết quả $P^\text{cal} = [0{,}0391;\; 0{,}5023;\; 0{,}4586]$; nhãn từ xác suất thô = `Vua` (`CalibratedKeepLabel.predict` = `Vua`), từ hiệu chỉnh = `Som`.

**Tiền có thể mất** (`adr` = 82, số đêm = 2, giá trị = 164,00, $P(\text{hủy}) = 0,5605$, $P(\text{Sát ngày}|\text{hủy}) = 0,0391$):

$$\text{giá trị đơn} = adr \times \text{số đêm}, \qquad \text{tiền có thể mất} = \begin{cases} 0 & \text{nếu cọc Non Refund} \\ P(\text{hủy}) \cdot P(\text{Sát ngày} \mid \text{hủy}) \cdot adr \cdot \text{số đêm} & \text{nếu khác} \end{cases}$$

$$\text{tiền có thể mất} = 0{,}5605 \times 0{,}0391 \times 82{,}00 \times 2 = 3{,}5940$$

Mọi kết quả khớp `src/train_random_forest.py`, `predict_proba` mô hình chốt (16.792 đơn, 69 đặc trưng) và `revenue.money_at_risk`.
