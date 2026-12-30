### Phân loại thời điểm hủy với Random Forest

#### Mô tả dữ liệu đầu vào

Task 2 (Thời điểm hủy) phân loại các đơn đã hủy (`is_canceled = 1`) thành 3 lớp **Sát ngày** (`Sat_ngay`), **Sớm** (`Som`), **Vừa** (`Vua`); nhãn được xác định từ số ngày hủy trước khi đến (`cancel_gap`), cột này không thuộc các đặc trưng đầu vào. Dữ liệu chạy tay gồm 9 đơn thật rút từ tập train của `bookings_clean` (2 Sát ngày, 4 Sớm, 3 Vừa, `random_state = 0`), qua tiền xử lý của mô hình chốt (One-hot Encoding cho cột phân loại, giữ nguyên cột số) và giữ 7 đặc trưng: $x_1$ `lead_time`, $x_2$ `adr`, $x_3$ `total_nights`, $x_4$ `distribution_channel_TA/TO`, $x_5$ `total_of_special_requests`, $x_6$ `market_segment_Online TA`, $x_7$ `total_guests`.

$$y = \begin{cases} \text{Sát ngày} & \text{nếu } gap \le 7 \text{ hoặc No-Show} \\ \text{Vừa} & \text{nếu } 8 \le gap \le 30 \\ \text{Sớm} & \text{nếu } gap > 30 \end{cases}$$

$$x_4 = \begin{cases} 1 & \text{nếu kênh phân phối là TA/TO} \\ 0 & \text{nếu khác} \end{cases} \qquad x_6 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}$$

Bảng: 9 đơn train và bảy đặc trưng sau tiền xử lý {#bang-rf-dac-trung cot=0.8,1.3,0.9,1.8,0.9,1.1,0.7,0.7,0.7,0.7,0.7,1.5}
| Đơn | Dòng | `gap` | Cọc | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ | $x_6$ | $x_7$ | $y$ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| D1 | 8365 | 128 | No Deposit | 289 | 64 | 3 | 1 | 0 | 0 | 2 | Sớm |
| D2 | 10108 | 134 | No Deposit | 134 | 26 | 14 | 1 | 0 | 0 | 2 | Sớm |
| D3 | 12887 | 61 | No Deposit | 151 | 151 | 7 | 1 | 0 | 0 | 2 | Sớm |
| D4 | 52177 | 26 | No Deposit | 77 | 116,1 | 3 | 1 | 0 | 1 | 2 | Vừa |
| D5 | 60131 | 5 | No Deposit | 28 | 148,91 | 10 | 1 | 1 | 1 | 1 | Sát ngày |
| D6 | 63085 | 14 | No Deposit | 19 | 88 | 2 | 1 | 1 | 1 | 2 | Vừa |
| D7 | 65932 | 75 | No Deposit | 77 | 101,25 | 4 | 0 | 1 | 0 | 2 | Sớm |
| D8 | 68173 | 0 | No Deposit | 68 | 110 | 3 | 0 | 0 | 0 | 1 | Sát ngày |
| D9 | 71093 | 21 | No Deposit | 170 | 117 | 2 | 1 | 0 | 1 | 2 | Vừa |

Thứ tự lớp của mô hình: `Sat_ngay`, `Som`, `Vua`. Khi ghép Task 1 (Có hủy không) và Task 2 (Thời điểm hủy), `src/huy_phong.py` dùng thứ tự `TIMING_CLASSES`: `Som`, `Vua`, `Sat_ngay`.

Bảng: Tham số mô hình đã chốt và mô hình chạy tay {#bang-rf-tham-so cot=1.3,2.6,2.3,4.8}
| Tham số | Mô hình đã chốt | Chạy tay | Ghi chú |
|---|---|---|---|
| `n_estimators` | 100 | 3 | Mẫu chỉ 9 đơn; giữ 3 cây để trình bày đủ ba cây |
| `max_depth` | 12 | 12 | Giữ nguyên 12 |
| `max_features` | 0,33 ($m=22$) | 0,33 ($m=2$) | Giữ nguyên tỷ lệ 0,33; thu từ 69 xuống 7 cột nên $m = \lfloor 0{,}33 \times 7 \rfloor = 2$ |
| `criterion` | gini | gini | Giữ nguyên |
| `min_samples_split` | 2 | 2 | Giữ nguyên |
| `min_samples_leaf` | 2 | 2 | Giữ nguyên |
| `min_impurity_decrease` | 0,0 | 0,0 | Giữ nguyên |
| `class_weight` | balanced | balanced | Giữ nguyên |
| `voting` | soft | soft | Giữ nguyên; mô hình chốt dùng Soft Voting |
| `random_state` | 42 | 20 | Đổi hạt giống để ba mẫu bootstrap của mẫu 9 đơn có đủ ba lớp và cả ba cây chia được |
| Tập cột | 69 đặc trưng sau tiền xử lý | 7 đặc trưng: $x_1$ lead_time, $x_2$ adr, $x_3$ total_nights, $x_4$ TA/TO, $x_5$ yêu cầu, $x_6$ Online TA, $x_7$ total_guests | Giữ 7 cột để tính tay; tiền xử lý và One-hot dùng đúng `prep` của mô hình chốt |
| Tiền xử lý | `changeable = false`, `country_max_categories = 11`, `agent_max_categories = 21`, `them_dai_ly = false`, `them_lich = false`, `them_gia = false`, `them_lich_su = false` | Như mô hình chốt | Không đổi |

Các phép tính dùng số chưa làm tròn. Khi thay số đã hiển thị, chữ số cuối có thể lệch một đơn vị.

So với tài liệu môn học, mã nguồn mở rộng bằng trọng số lớp `class_weight = balanced`, tỷ lệ đặc trưng xét ở mỗi nút 0,33 thay cho $\sqrt{n}$, Soft Voting và Sigmoid Calibration ở mô hình đã chốt.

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

**Cây 1** ($w = (1; 0{,}75; 1{,}5)$):

**Nút 0** (sâu 0, $n = 9$, $W = 9$: 3 / 3 / 3; rút $x_6$ Online TA và $x_2$ adr):

$$Gini(S_{1{,}0}) = 1 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 = 0{,}6667$$

Bảng: Cây 1, nút 0: mọi ngưỡng hợp lệ {#bang-rf-cay1-nut0 cot=2.6,1.9,1.6,2.6,1.5,2.6,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sát ngày / Sớm / Vừa | $Gini_\text{trái}$ | Phải: Sát ngày / Sớm / Vừa | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_6$ Online TA | **0 và 1** | **0,5** | 0 / 3 / 0 | 0,0000 | 3 / 0 / 3 | 0,5000 | **0,3333** |
| $x_2$ adr | 26 và 88 | 57 | 0 / 2,25 / 0 | 0,0000 | 3 / 0,75 / 3 | 0,5926 | 0,2222 |
| $x_2$ adr | 88 và 101,25 | 94,625 | 0 / 2,25 / 1,5 | 0,4800 | 3 / 0,75 / 1,5 | 0,5714 | 0,1333 |
| $x_2$ adr | 101,25 và 117 | 109,125 | 0 / 3 / 1,5 | 0,4444 | 3 / 0 / 1,5 | 0,4444 | 0,2222 |
| $x_2$ adr | 117 và 148,91 | 132,955 | 0 / 3 / 3 | 0,5000 | 3 / 0 / 0 | 0,0000 | 0,3333 |

Chọn $x_6$ Online TA $\le 0{,}5$ → nút 1, nút 2:

$$Gini(S_\text{trái}) = 1 - \left(\frac{0}{3}\right)^2 - \left(\frac{3}{3}\right)^2 - \left(\frac{0}{3}\right)^2 = 0{,}0000, \qquad Gini(S_\text{phải}) = 1 - \left(\frac{3}{6}\right)^2 - \left(\frac{0}{6}\right)^2 - \left(\frac{3}{6}\right)^2 = 0{,}5000$$

$$GG(S_{1{,}0};\ x_6 \le 0{,}5) = 0{,}6667 - \frac{3}{9} \times 0{,}0000 - \frac{6}{9} \times 0{,}5000 = 0{,}3333$$

**Nút 1** (lá, Gini = 0, nút đã thuần khiết): $n = 4$, $W = (0 / 3 / 0)$, $Gini = 0{,}0000$, $p = [0{,}0000;\; 1{,}0000;\; 0{,}0000]$.

**Nút 2** (sâu 1, $n = 5$, $W = 6$: 3 / 0 / 3; rút $x_2$ adr và $x_3$ total_nights):

$$Gini(S_{1{,}2}) = 1 - \left(\frac{3}{6}\right)^2 - \left(\frac{0}{6}\right)^2 - \left(\frac{3}{6}\right)^2 = 0{,}5000$$

Bảng: Cây 1, nút 2: mọi ngưỡng hợp lệ {#bang-rf-cay1-nut2 cot=2.6,1.9,1.6,2.6,1.5,2.6,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sát ngày / Sớm / Vừa | $Gini_\text{trái}$ | Phải: Sát ngày / Sớm / Vừa | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_2$ adr | **117 và 148,91** | **132,955** | 0 / 0 / 3 | 0,0000 | 3 / 0 / 0 | 0,0000 | **0,5000** |
| $x_3$ total_nights | 2 và 10 | 6 | 0 / 0 / 3 | 0,0000 | 3 / 0 / 0 | 0,0000 | 0,5000 |

Chọn $x_2$ adr $\le 132{,}955$ → nút 3, nút 4:

$$Gini(S_\text{trái}) = 1 - \left(\frac{0}{3}\right)^2 - \left(\frac{0}{3}\right)^2 - \left(\frac{3}{3}\right)^2 = 0{,}0000, \qquad Gini(S_\text{phải}) = 1 - \left(\frac{3}{3}\right)^2 - \left(\frac{0}{3}\right)^2 - \left(\frac{0}{3}\right)^2 = 0{,}0000$$

$$GG(S_{1{,}2};\ x_2 \le 132{,}955) = 0{,}5000 - \frac{3}{6} \times 0{,}0000 - \frac{3}{6} \times 0{,}0000 = 0{,}5000$$

**Nút 3** (lá, Gini = 0, nút đã thuần khiết): $n = 2$, $W = (0 / 0 / 3)$, $Gini = 0{,}0000$, $p = [0{,}0000;\; 0{,}0000;\; 1{,}0000]$.

**Nút 4** (lá, Gini = 0, nút đã thuần khiết): $n = 3$, $W = (3 / 0 / 0)$, $Gini = 0{,}0000$, $p = [1{,}0000;\; 0{,}0000;\; 0{,}0000]$.

**Cây 2** ($w = (1{,}5; 0{,}5; 3)$):

**Nút 0** ($n = 9$, $W = (3 / 3 / 3)$; rút $x_5$ yêu cầu và $x_7$ total_guests):

$$Gini(S_{2{,}0}) = 1 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 = 0{,}6667$$

Bảng: Cây 2, nút 0: mọi ngưỡng hợp lệ {#bang-rf-cay2-nut0 cot=2.6,1.9,1.6,2.6,1.5,2.6,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sát ngày / Sớm / Vừa | $Gini_\text{trái}$ | Phải: Sát ngày / Sớm / Vừa | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_5$ yêu cầu | 0 và 1 | 0,5 | 1,5 / 1,5 / 0 | 0,5000 | 1,5 / 1,5 / 3 | 0,6250 | 0,0833 |
| $x_7$ total_guests | **1 và 2** | **1,5** | 3 / 0 / 0 | 0,0000 | 0 / 3 / 3 | 0,5000 | **0,3333** |

Chọn $x_7$ total_guests $\le 1{,}5$ → nút 1, nút 2:

$$GG(S_{2{,}0};\ x_7 \le 1{,}5) = 0{,}6667 - \frac{3}{9} \times 0{,}0000 - \frac{6}{9} \times 0{,}5000 = 0{,}3333$$

**Nút 1** (lá, Gini = 0, nút đã thuần khiết): $n = 2$, $W = (3 / 0 / 0)$, $Gini = 0{,}0000$, $p = [1{,}0000;\; 0{,}0000;\; 0{,}0000]$.

**Nút 2** (sâu 1, $n = 7$, $W = (0 / 3 / 3)$, $Gini = 0{,}5000$; rút $x_7$ total_guests và $x_4$ TA/TO):

Bảng: Cây 2, nút 2: mọi ngưỡng hợp lệ {#bang-rf-cay2-nut2 cot=2.6,1.9,1.6,2.6,1.5,2.6,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sát ngày / Sớm / Vừa | $Gini_\text{trái}$ | Phải: Sát ngày / Sớm / Vừa | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_4$ TA/TO | **0 và 1** | **0,5** | 0 / 1,5 / 0 | 0,0000 | 0 / 1,5 / 3 | 0,4444 | **0,1667** |

Chọn $x_4$ TA/TO $\le 0{,}5$ → nút 3, nút 4:

$$GG(S_{2{,}2};\ x_4 \le 0{,}5) = 0{,}5000 - \frac{1{,}5}{6} \times 0{,}0000 - \frac{4{,}5}{6} \times 0{,}4444 = 0{,}1667$$

**Nút 3** (lá, Gini = 0, nút đã thuần khiết): $n = 3$, $W = (0 / 1{,}5 / 0)$, $Gini = 0{,}0000$, $p = [0{,}0000;\; 1{,}0000;\; 0{,}0000]$.

**Nút 4** (lá, không có ngưỡng hợp lệ): $n = 4$, $W = (0 / 1{,}5 / 3)$, $Gini = 0{,}4444$, $p = [0{,}0000;\; 0{,}3333;\; 0{,}6667]$.

**Cây 3** ($w = (3; 0{,}75; 0{,}75)$):

**Nút 0** ($n = 9$, $W = (3 / 3 / 3)$; rút $x_5$ yêu cầu và $x_1$ lead_time):

$$Gini(S_{3{,}0}) = 1 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 = 0{,}6667$$

Bảng: Cây 3, nút 0: mọi ngưỡng hợp lệ {#bang-rf-cay3-nut0 cot=2.6,1.9,1.6,2.6,1.5,2.6,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sát ngày / Sớm / Vừa | $Gini_\text{trái}$ | Phải: Sát ngày / Sớm / Vừa | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_1$ lead_time | **68 và 77** | **72,5** | 3 / 0 / 0,75 | 0,3200 | 0 / 3 / 2,25 | 0,4898 | **0,2476** |
| $x_1$ lead_time | 77 và 134 | 105,5 | 3 / 0 / 2,25 | 0,4898 | 0 / 3 / 0,75 | 0,3200 | 0,2476 |
| $x_1$ lead_time | 134 và 151 | 142,5 | 3 / 0,75 / 2,25 | 0,5938 | 0 / 2,25 / 0,75 | 0,3750 | 0,1458 |
| $x_1$ lead_time | 151 và 170 | 160,5 | 3 / 1,5 / 2,25 | 0,6420 | 0 / 1,5 / 0,75 | 0,4444 | 0,0741 |
| $x_1$ lead_time | 170 và 289 | 229,5 | 3 / 1,5 / 3 | 0,6400 | 0 / 1,5 / 0 | 0,0000 | 0,1333 |

Chọn $x_1$ lead_time $\le 72{,}5$ → nút 1, nút 2:

$$GG(S_{3{,}0};\ x_1 \le 72{,}5) = 0{,}6667 - \frac{3{,}75}{9} \times 0{,}3200 - \frac{5{,}25}{9} \times 0{,}4898 = 0{,}2476$$

**Nút 1** (lá, 2 < 2 × `min_samples_leaf` = 4): $n = 2$, $W = (3 / 0 / 0{,}75)$, $Gini = 0{,}3200$, $p = [0{,}8000;\; 0{,}0000;\; 0{,}2000]$.

**Nút 2** (sâu 1, $n = 7$, $W = (0 / 3 / 2{,}25)$, $Gini = 0{,}4898$; rút $x_2$ adr và $x_3$ total_nights):

Bảng: Cây 3, nút 2: mọi ngưỡng hợp lệ {#bang-rf-cay3-nut2 cot=2.6,1.9,1.6,2.6,1.5,2.6,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sát ngày / Sớm / Vừa | $Gini_\text{trái}$ | Phải: Sát ngày / Sớm / Vừa | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_2$ adr | **64 và 116,1** | **90,05** | 0 / 2,25 / 0 | 0,0000 | 0 / 0,75 / 2,25 | 0,3750 | **0,2755** |
| $x_2$ adr | 116,1 và 117 | 116,55 | 0 / 2,25 / 1,5 | 0,4800 | 0 / 0,75 / 0,75 | 0,5000 | 0,0041 |
| $x_3$ total_nights | 3 và 7 | 5 | 0 / 1,5 / 2,25 | 0,4800 | 0 / 1,5 / 0 | 0,0000 | 0,1469 |

Chọn $x_2$ adr $\le 90{,}05$ → nút 3, nút 4:

$$GG(S_{3{,}2};\ x_2 \le 90{,}05) = 0{,}4898 - \frac{2{,}25}{5{,}25} \times 0{,}0000 - \frac{3}{5{,}25} \times 0{,}3750 = 0{,}2755$$

**Nút 3** (lá, Gini = 0, nút đã thuần khiết): $n = 3$, $W = (0 / 2{,}25 / 0)$, $Gini = 0{,}0000$, $p = [0{,}0000;\; 1{,}0000;\; 0{,}0000]$.

**Nút 4** (sâu 2, $n = 4$, $W = (0 / 0{,}75 / 2{,}25)$, $Gini = 0{,}3750$; rút $x_5$ yêu cầu và $x_1$ lead_time):

Bảng: Cây 3, nút 4: mọi ngưỡng hợp lệ {#bang-rf-cay3-nut4 cot=2.6,1.9,1.6,2.6,1.5,2.6,1.5,1.3}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sát ngày / Sớm / Vừa | $Gini_\text{trái}$ | Phải: Sát ngày / Sớm / Vừa | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_1$ lead_time | **77 và 151** | **114** | 0 / 0 / 1,5 | 0,0000 | 0 / 0,75 / 0,75 | 0,5000 | **0,1250** |

Chọn $x_1$ lead_time $\le 114$ → nút 5, nút 6:

$$GG(S_{3{,}4};\ x_1 \le 114) = 0{,}3750 - \frac{1{,}5}{3} \times 0{,}0000 - \frac{1{,}5}{3} \times 0{,}5000 = 0{,}1250$$

**Nút 5** (lá, Gini = 0, nút đã thuần khiết): $n = 2$, $W = (0 / 0 / 1{,}5)$, $Gini = 0{,}0000$, $p = [0{,}0000;\; 0{,}0000;\; 1{,}0000]$.

**Nút 6** (lá, 2 < 2 × `min_samples_leaf` = 4): $n = 2$, $W = (0 / 0{,}75 / 0{,}75)$, $Gini = 0{,}5000$, $p = [0{,}0000;\; 0{,}5000;\; 0{,}5000]$.

#### Bước 3: Tổng hợp ba cây theo Soft Voting

$$p_c(\text{lá}) = \frac{W_c(\text{lá})}{W(\text{lá})}, \qquad p^{(b)} = [p_\text{Sát ngày}^{(b)};\ p_\text{Sớm}^{(b)};\ p_\text{Vừa}^{(b)}], \qquad P_\text{soft} = \frac{1}{B}\sum_{b=1}^{B} p^{(b)}$$

Bảng: Xác suất ba lớp tại các lá của ba cây {#bang-rf-la cot=0.7,0.7,0.7,2.3,1.4,1.2,1.2,1.5}
| Cây | Lá | $n$ | $W$ Sát ngày/Sớm/Vừa | $p_\text{Sát ngày}$ | $p_\text{Sớm}$ | $p_\text{Vừa}$ | Lớp |
|:---:|:---:|:---:|---:|---:|---:|---:|:---:|
| 1 | 1 | 4 | 0 / 3 / 0 | 0,0000 | 1,0000 | 0,0000 | Sớm |
| 1 | 3 | 2 | 0 / 0 / 3 | 0,0000 | 0,0000 | 1,0000 | Vừa |
| 1 | 4 | 3 | 3 / 0 / 0 | 1,0000 | 0,0000 | 0,0000 | Sát ngày |
| 2 | 1 | 2 | 3 / 0 / 0 | 1,0000 | 0,0000 | 0,0000 | Sát ngày |
| 2 | 3 | 3 | 0 / 1,5 / 0 | 0,0000 | 1,0000 | 0,0000 | Sớm |
| 2 | 4 | 4 | 0 / 1,5 / 3 | 0,0000 | 0,3333 | 0,6667 | Vừa |
| 3 | 1 | 2 | 3 / 0 / 0,75 | 0,8000 | 0,0000 | 0,2000 | Sát ngày |
| 3 | 3 | 3 | 0 / 2,25 / 0 | 0,0000 | 1,0000 | 0,0000 | Sớm |
| 3 | 5 | 2 | 0 / 0 / 1,5 | 0,0000 | 0,0000 | 1,0000 | Vừa |
| 3 | 6 | 2 | 0 / 0,75 / 0,75 | 0,0000 | 0,5000 | 0,5000 | Sớm |

#### Kết quả trung gian: ba cây và độ quan trọng thuộc tính

Bảng: Các nút của cây 1 {#bang-rf-cay1 cot=0.9,4.0,0.7,2.3,1.2,4.6}
| Nút | Đường đi từ gốc | $n$ | $W$ Sát ngày/Sớm/Vừa | Gini | Phép chia / dừng |
|:---:|---|:---:|---:|---:|---|
| 0 | Gốc | 9 | 3 / 3 / 3 | 0,6667 | $x_6 \le 0{,}5$ (GG 0,3333) |
| 1 | $x_6 \le 0{,}5$ | 4 | 0 / 3 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 2 | $x_6 > 0{,}5$ | 5 | 3 / 0 / 3 | 0,5000 | $x_2 \le 132{,}955$ (GG 0,5000) |
| 3 | $x_6 > 0{,}5$; $x_2 \le 132{,}955$ | 2 | 0 / 0 / 3 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 4 | $x_6 > 0{,}5$; $x_2 > 132{,}955$ | 3 | 3 / 0 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |

Bảng: Các nút của cây 2 {#bang-rf-cay2 cot=0.9,4.0,0.7,2.3,1.2,4.6}
| Nút | Đường đi từ gốc | $n$ | $W$ Sát ngày/Sớm/Vừa | Gini | Phép chia / dừng |
|:---:|---|:---:|---:|---:|---|
| 0 | Gốc | 9 | 3 / 3 / 3 | 0,6667 | $x_7 \le 1{,}5$ (GG 0,3333) |
| 1 | $x_7 \le 1{,}5$ | 2 | 3 / 0 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 2 | $x_7 > 1{,}5$ | 7 | 0 / 3 / 3 | 0,5000 | $x_4 \le 0{,}5$ (GG 0,1667) |
| 3 | $x_7 > 1{,}5$; $x_4 \le 0{,}5$ | 3 | 0 / 1,5 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 4 | $x_7 > 1{,}5$; $x_4 > 0{,}5$ | 4 | 0 / 1,5 / 3 | 0,4444 | Lá: không có ngưỡng hợp lệ |

Bảng: Các nút của cây 3 {#bang-rf-cay3 cot=0.9,4.0,0.7,2.3,1.2,4.6}
| Nút | Đường đi từ gốc | $n$ | $W$ Sát ngày/Sớm/Vừa | Gini | Phép chia / dừng |
|:---:|---|:---:|---:|---:|---|
| 0 | Gốc | 9 | 3 / 3 / 3 | 0,6667 | $x_1 \le 72{,}5$ (GG 0,2476) |
| 1 | $x_1 \le 72{,}5$ | 2 | 3 / 0 / 0,75 | 0,3200 | Lá: 2 < 2 × `min_samples_leaf` = 4 |
| 2 | $x_1 > 72{,}5$ | 7 | 0 / 3 / 2,25 | 0,4898 | $x_2 \le 90{,}05$ (GG 0,2755) |
| 3 | $x_1 > 72{,}5$; $x_2 \le 90{,}05$ | 3 | 0 / 2,25 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 4 | $x_1 > 72{,}5$; $x_2 > 90{,}05$ | 4 | 0 / 0,75 / 2,25 | 0,3750 | $x_1 \le 114$ (GG 0,1250) |
| 5 | $x_1 > 72{,}5$; $x_2 > 90{,}05$; $x_1 \le 114$ | 2 | 0 / 0 / 1,5 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 6 | $x_1 > 72{,}5$; $x_2 > 90{,}05$; $x_1 > 114$ | 2 | 0 / 0,75 / 0,75 | 0,5000 | Lá: 2 < 2 × `min_samples_leaf` = 4 |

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

Với mỗi đơn mới, Random Forest cho vector đặc trưng $x$ đi qua từng cây để lấy vector xác suất 3 lớp tại lá, rồi tính trung bình (Soft Voting) và chọn lớp lớn nhất. Ở mô hình chốt (100 cây), xác suất thô được hiệu chỉnh Sigmoid; lớp có xác suất đã hiệu chỉnh lớn nhất là nhãn kết luận theo `src/huy_phong.py`, còn xác suất Sát ngày đã hiệu chỉnh dùng để tính khả năng hủy sát ngày. Minh họa trên đơn validation dòng 69 (`cancel_gap` = 15, `deposit_type` = No Deposit, `is_canceled` = 1, `cancel_timing` = Vừa), $x = [63;\; 82;\; 2;\; 1;\; 2;\; 1;\; 2]$:

- Cây 1: Nút 0: $x_6 = 1 > 0{,}5$ → 2; Nút 2: $x_2 = 82 \le 132{,}955$ → 3 (lá 3, $W = (0 / 0 / 3)$, $p^{(1)} = [0{,}0000;\; 0{,}0000;\; 1{,}0000]$).

- Cây 2: Nút 0: $x_7 = 2 > 1{,}5$ → 2; Nút 2: $x_4 = 1 > 0{,}5$ → 4 (lá 4, $W = (0 / 1{,}5 / 3)$, $p^{(2)} = [0{,}0000;\; 0{,}3333;\; 0{,}6667]$).

- Cây 3: Nút 0: $x_1 = 63 \le 72{,}5$ → 1 (lá 1, $W = (3 / 0 / 0{,}75)$, $p^{(3)} = [0{,}8000;\; 0{,}0000;\; 0{,}2000]$).

$$\bar P = \frac{1}{3}\left([0{,}0000;\; 0{,}0000;\; 1{,}0000] + [0{,}0000;\; 0{,}3333;\; 0{,}6667] + [0{,}8000;\; 0{,}0000;\; 0{,}2000]\right) = [0{,}2667;\; 0{,}1111;\; 0{,}6222]$$

Mô hình nhỏ Soft Voting → **Vừa** (`Vua`); nhãn thật: **Vừa** (`Vua`); mô hình nhỏ dự đoán đúng.

**Kết quả mô hình chốt (Sigmoid Calibration trên 100 cây):** $p_\text{thô} = [0{,}0953;\; 0{,}4129;\; 0{,}4918]$, $\epsilon = 2{,}22 \times 10^{-16}$:

$$\tilde p_c = \text{clip}(p_c;\ \epsilon,\ 1-\epsilon), \qquad T_c = \ln\frac{\tilde p_c}{1-\tilde p_c}, \qquad r_c = \frac{1}{1 + e^{a_c T_c + b_c}}, \qquad P^\text{cal}_c = \frac{r_c}{\sum_{c'} r_{c'}}$$

Bảng: Sigmoid Calibration cho đơn validation dòng 69 {#bang-rf-hieu-chinh cot=1.6,1.7,1.7,1.9,1.9,1.7,2.2}
| Lớp | $a_c$ | $b_c$ | $p_c$ thô | $T_c$ | $r_c$ | $P^\text{cal}_c$ |
|---|---:|---:|---:|---:|---:|---:|
| Sát ngày | −1,2657 | 0,2778 | 0,0953 | −2,2504 | 0,0420 | 0,0391 |
| Sớm | −1,2713 | −0,6084 | 0,4129 | −0,3520 | 0,5401 | 0,5023 |
| Vừa | −1,3390 | −0,0162 | 0,4918 | −0,0328 | 0,4931 | 0,4586 |

Kết quả $P^\text{cal} = [0{,}0391;\; 0{,}5023;\; 0{,}4586]$; lớp có xác suất đã hiệu chỉnh lớn nhất là **Sớm**, nên kết luận của mô hình chốt theo `src/huy_phong.py` là **Sớm**. Lớp có xác suất thô lớn nhất là **Vừa**; `CalibratedKeepLabel.predict` trả nhãn theo xác suất thô, còn `predict_bookings` dùng xác suất đã hiệu chỉnh. Nhãn thật: **Vừa** (`Vua`).

#### Ghép Task 1 (Có hủy không) và Task 2 (Thời điểm hủy) trên đơn validation dòng 69

Task 1 (Có hủy không) dự đoán xác suất một đơn bị hủy; Task 2 (Thời điểm hủy) dự đoán xác suất ba thời điểm với điều kiện khách hủy đơn. Hai xác suất đã hiệu chỉnh trên đơn validation dòng 69 (`adr` = 82, số đêm = 2, `deposit_type` = No Deposit, `is_canceled` = 1, `cancel_timing` = Vừa): $p = P(\text{hủy}) = 0{,}5605$; $q_\text{Sát ngày} = 0{,}0391$, $q_\text{Sớm} = 0{,}5023$, $q_\text{Vừa} = 0{,}4586$.

**Kết luận có hủy** theo `CANCEL_THRESHOLD`:

$$\text{có hủy} = \begin{cases} \text{có} & p \ge 0{,}5 \\ \text{không} & p < 0{,}5 \end{cases}, \qquad p = 0{,}5605 \ge 0{,}5$$

$p = 0{,}5605 \ge 0{,}5$ → **có hủy**.

**Thời điểm hủy** là lớp có xác suất đã hiệu chỉnh lớn nhất:

$$q_\text{Sát ngày} = 0{,}0391, \qquad q_\text{Sớm} = 0{,}5023, \qquad q_\text{Vừa} = 0{,}4586, \qquad \arg\max_c q_c = \text{Sớm}$$

**Khả năng hủy sát ngày** là tích xác suất hủy của Task 1 và xác suất Sát ngày có điều kiện của Task 2:

$$p_\text{late} = P(\text{hủy}) \cdot P(\text{Sát ngày} \mid \text{hủy})$$

$$p_\text{late} = 0{,}5605 \times 0{,}0391 = 0{,}0219$$

**Tiền nguy cơ mất.** Giá trị đơn $= adr \times \text{số đêm} = 82 \times 2 = 164{,}0000$.

$$\text{tiền nguy cơ mất} = \begin{cases} 0 & \text{nếu cọc Non Refund} \\ p_\text{late} \times \text{giá trị đơn} & \text{nếu khác} \end{cases}$$

$$\text{tiền nguy cơ mất} = 0{,}0219 \times 164{,}0000 = 3{,}5940$$

**Mức rủi ro** theo hai ngưỡng của Task 1 (`low` = 0,2648, `high` = 0,6457):

$$\text{mức rủi ro} = \begin{cases} \text{Cao} & p \ge 0{,}6457 \\ \text{Trung bình} & 0{,}2648 < p < 0{,}6457 \\ \text{Thấp} & p \le 0{,}2648 \end{cases}$$

$p = 0{,}5605$ → mức **Trung bình**.

**Việc nên làm** theo quy tắc cố định `suggest_action(risk, timing, deposit_type)`:

- Mức rủi ro Thấp → "Không cần hành động".
- Mức rủi ro Trung bình → "Gửi email / SMS nhắc xác nhận".
- Mức rủi ro Cao và cọc `Non Refund` → "Gọi điện xác nhận, chuẩn bị bán lại phòng".
- Mức rủi ro Cao, cọc khác, thời điểm Sát ngày → "Đề nghị đặt cọc, gọi điện xác nhận trước ngày đến".
- Mức rủi ro Cao, cọc khác, thời điểm Sớm hoặc Vừa → "Gọi điện xác nhận sớm, đề nghị đặt cọc".

Mức rủi ro **Trung bình** → việc nên làm: "Gửi email / SMS nhắc xác nhận".

**Kết quả ghép trên đơn dòng 69:** có hủy, thời điểm nếu hủy là **Sớm**, khả năng hủy sát ngày $p_\text{late} = 0{,}0219$, tiền nguy cơ mất = 3,5940 EUR, mức rủi ro **Trung bình**, việc nên làm "Gửi email / SMS nhắc xác nhận". Nhãn thật: `is_canceled` = 1, `cancel_timing` = Vừa.

Mọi kết quả khớp `src/train_random_forest.py`, mô hình chốt (16.792 đơn hủy, 69 đặc trưng) và `src/huy_phong.py` (`predict_bookings`, `money_at_risk`, `risk_level`, `suggest_action`).
