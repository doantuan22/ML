### Dự đoán xác suất hủy với Random Forest

#### Mô tả dữ liệu đầu vào

Task 1 (Có hủy không) dự đoán xác suất một đơn đặt phòng bị hủy (`is_canceled`: 1 là hủy, 0 là không hủy) bằng Random Forest. Dữ liệu chạy tay gồm 8 đơn thật rút từ tập train của `bookings_clean` (5 không hủy, 3 hủy, `random_state = 75`), qua tiền xử lý của mô hình chốt (One-hot Encoding cho cột phân loại, giữ nguyên cột số) và giữ 7 đặc trưng: `lead_time` ($x_1$), `country_PRT` ($x_2$), `adr` ($x_3$), `total_of_special_requests` ($x_4$), `arrival_date_week_number` ($x_5$), `market_segment_Online TA` ($x_6$), `total_nights` ($x_7$).

$$x_2 = \begin{cases} 1 & \text{nếu quốc gia là PRT} \\ 0 & \text{nếu khác} \end{cases} \qquad x_6 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}$$

Bảng: 8 đơn train và bảy đặc trưng sau tiền xử lý {#bang-ct-rf-dac-trung cot=0.8,1.3,1.2,1.9,0.9,0.7,1.1,0.7,0.8,0.7,0.7,0.6}
| Đơn | Dòng | Quốc gia | Phân khúc | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ | $x_6$ | $x_7$ | $y$ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 10216 | DEU | Direct | 6 | 0 | 68 | 1 | 8 | 0 | 3 | 1 |
| D2 | 22641 | PRT | Online TA | 14 | 1 | 51,3 | 1 | 14 | 1 | 3 | 0 |
| D3 | 27705 | PRT | Direct | 186 | 1 | 159,6 | 0 | 36 | 0 | 6 | 0 |
| D4 | 53632 | GBR | Online TA | 98 | 0 | 91,5 | 0 | 27 | 1 | 3 | 1 |
| D5 | 55135 | FRA | Online TA | 147 | 0 | 114,3 | 1 | 32 | 1 | 1 | 1 |
| D6 | 94337 | GBR | Online TA | 4 | 0 | 121 | 1 | 32 | 1 | 1 | 0 |
| D7 | 101212 | JPN | Online TA | 13 | 0 | 134,75 | 1 | 46 | 1 | 2 | 0 |
| D8 | 118552 | AGO | Online TA | 2 | 0 | 204,5 | 1 | 34 | 1 | 2 | 0 |

Bảng: Tham số mô hình đã chốt và mô hình chạy tay {#bang-ct-rf-tham-so cot=1.3,2.6,2.3,4.8}
| Tham số | Mô hình đã chốt | Chạy tay | Ghi chú |
|---|---|---|---|
| `n_estimators` | 100 | 3 | Mẫu chỉ 8 đơn; giữ 3 cây để trình bày đủ ba cây |
| `max_features` | 0,33 ($q=47$) | 0,33 ($q=2$) | Giữ nguyên tỷ lệ 0,33; thu từ 144 xuống 7 cột nên $q = \lfloor 0{,}33 \times 7 \rfloor = 2$ |
| `criterion` | entropy | entropy | Giữ nguyên |
| `max_depth` | None | None | Giữ nguyên |
| `min_samples_split` | 2 | 2 | Giữ nguyên |
| `min_samples_leaf` | 7 | 2 | Thu nhỏ vì mẫu chỉ 8 đơn; lá tối thiểu 7 đơn thì cây không tách được |
| `min_impurity_decrease` | 0,0 | 0,0 | Giữ nguyên |
| `class_weight` | balanced | balanced | Giữ nguyên |
| `voting` | soft | soft | Giữ nguyên; mô hình chốt dùng Soft Voting |
| `random_state` | 42 | 28 | Đổi hạt giống để mỗi mẫu bootstrap của ba cây có đủ hai lớp, cả ba cây chia được và cây 1 sâu từ 3 tầng; 28 là giá trị nhỏ nhất thỏa cả ba điều kiện |
| Tập cột | 144 đặc trưng sau tiền xử lý | 7 đặc trưng: `lead_time`, `country_PRT`, `adr`, `total_of_special_requests`, `arrival_date_week_number`, `market_segment_Online TA`, `total_nights` | Giữ 7 cột để tính tay; tiền xử lý và One-hot dùng đúng `prep` của mô hình chốt |
| Tiền xử lý | `changeable = false`, `country_max_categories = 31`, `agent_max_categories = 51`, `them_dai_ly = true`, `them_lich = true`, `them_gia = false`, `them_lich_su = false` | Như mô hình chốt | Không đổi |

Các phép tính dùng số chưa làm tròn. Khi thay số đã hiển thị, chữ số cuối có thể lệch một đơn vị.

So với tài liệu môn học, mã nguồn mở rộng bằng trọng số lớp `class_weight = balanced`, tỷ lệ đặc trưng xét ở mỗi nút 0,33 thay cho $\sqrt{n}$, Soft Voting và Sigmoid Calibration ở mô hình đã chốt.

#### Bước 1: Tạo mẫu bootstrap

Bảng: Mẫu bootstrap của ba cây {#bang-ct-rf-bootstrap cot=0.7,3.6,1.3,1.0,1.0,1.0,1.8}
| Cây | 8 lượt rút (theo thứ tự) | Dòng bị bỏ | Khác nhau | Tỷ lệ | $m_0 / m_1$ | $w_0 / w_1$ |
|:---:|---|:---:|:---:|:---:|:---:|:---:|
| 1 | D2, D1, D3, D5, D6, D4, D7, D6 | D8 | 7 | 87,5% | 5 / 3 | 0,8000 / 1,3333 |
| 2 | D4, D2, D5, D3, D2, D4, D1, D7 | D6, D8 | 6 | 75% | 4 / 4 | 1,0000 / 1,0000 |
| 3 | D8, D3, D2, D7, D1, D2, D7, D8 | D4, D5, D6 | 5 | 62,5% | 7 / 1 | 0,5714 / 4,0000 |

Hạt giống rút đặc trưng của 3 cây: 1328877249, 1202049142, 349226374.

#### Bước 2: Dựng ba cây

Mỗi nút rút ngẫu nhiên $q = \lfloor 0{,}33 \times 7 \rfloor = 2$ đặc trưng (`min_samples_leaf = 2`, `class_weight = balanced`):

$$w_c = \frac{m}{K \, m_c}, \qquad p_c(S) = \frac{W_c(S)}{W(S)}, \qquad H(S) = -\sum_{c=0}^{1} p_c \log_2 p_c \quad (0 \log_2 0 = 0)$$

$$t = \frac{a + b}{2}, \qquad IG(S, A) = H(S) - \frac{W_{\text{trái}}}{W(S)} H(S_{\text{trái}}) - \frac{W_{\text{phải}}}{W(S)} H(S_{\text{phải}})$$

**Cây 1** ($m_0/m_1 = 5/3$, thứ tự duyệt 0 → 1 → 3 → 4 → 5 → 6 → 2):

$$w_0 = \frac{8}{2 \times 5} = 0{,}8000, \qquad w_1 = \frac{8}{2 \times 3} = 1{,}3333$$

**Nút 0** (Gốc, sâu 0): D1, D2, D3, D4, D5, D6×2, D7 ($W_0/W_1 = 4{,}0000/4{,}0000$, $W = 8{,}0000$). Rút `total_of_special_requests`, `country_PRT`:

$$H(S_0) = -0{,}5000 \log_2 0{,}5000 - 0{,}5000 \log_2 0{,}5000 = 1{,}0000$$

Bảng: Mọi ngưỡng hợp lệ tại nút 0 của cây 1 {#bang-ct-rf-c1-nut0 cot=2.8,2.3,1.6,1.7,1.4,1.7,1.4,1.5}
| Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: $W_0 / W_1$ | $H$ trái | Phải: $W_0 / W_1$ | $H$ phải | $IG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_4$ | 0 và 1 | 0,5 | 0,8000 / 1,3333 | 0,9544 | 3,2000 / 2,6667 | 0,9940 | 0,0165 |
| $x_2$ | **0 và 1** | **0,5** | 2,4000 / 4,0000 | 0,9544 | 1,6000 / 0,0000 | 0,0000 | **0,2365** |

Chọn `country_PRT` $\le 0{,}5$ → nút 1 (D1, D4, D5, D6×2, D7), nút 2 (D2, D3):

$$IG(S_0;\ x_2 \le 0{,}5) = 1{,}0000 - \frac{6{,}4000}{8{,}0000} \times 0{,}9544 - \frac{1{,}6000}{8{,}0000} \times 0{,}0000 = 0{,}2365$$

**Nút 1** ($x_2 \le 0{,}5$, sâu 1): D1, D4, D5, D6×2, D7 ($W_0/W_1 = 2{,}4000/4{,}0000$, $W = 6{,}4000$). Rút `lead_time`, `total_nights`:

$$H(S_1) = -0{,}3750 \log_2 0{,}3750 - 0{,}6250 \log_2 0{,}6250 = 0{,}9544$$

Bảng: Mọi ngưỡng hợp lệ tại nút 1 của cây 1 {#bang-ct-rf-c1-nut1 cot=2.8,2.3,1.6,1.7,1.4,1.7,1.4,1.5}
| Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: $W_0 / W_1$ | $H$ trái | Phải: $W_0 / W_1$ | $H$ phải | $IG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_1$ | **4 và 6** | **5,0** | 1,6000 / 0,0000 | 0,0000 | 0,8000 / 4,0000 | 0,6500 | **0,4669** |
| $x_1$ | 6 và 13 | 9,5 | 1,6000 / 1,3333 | 0,9940 | 0,8000 / 2,6667 | 0,7793 | 0,0767 |
| $x_1$ | 13 và 98 | 55,5 | 2,4000 / 1,3333 | 0,9403 | 0,0000 / 2,6667 | 0,0000 | 0,4059 |
| $x_7$ | 1 và 2 | 1,5 | 1,6000 / 1,3333 | 0,9940 | 0,8000 / 2,6667 | 0,7793 | 0,0767 |
| $x_7$ | 2 và 3 | 2,5 | 2,4000 / 1,3333 | 0,9403 | 0,0000 / 2,6667 | 0,0000 | 0,4059 |

Chọn `lead_time` $\le 5{,}0$ → nút 3 (D6×2), nút 4 (D1, D4, D5, D7):

$$IG(S_1;\ x_1 \le 5{,}0) = 0{,}9544 - \frac{1{,}6000}{6{,}4000} \times 0{,}0000 - \frac{4{,}8000}{6{,}4000} \times 0{,}6500 = 0{,}4669$$

**Nút 2** ($x_2 > 0{,}5$, sâu 1): D2, D3 ($W_0/W_1 = 1{,}6000/0{,}0000$, $W = 1{,}6000$). Lá (nút đã thuần khiết):

$$H(S_2) = 0{,}0000, \qquad p_0 = \frac{1{,}6000}{1{,}6000} = 1{,}0000, \qquad p_1 = \frac{0{,}0000}{1{,}6000} = 0{,}0000$$

**Nút 3** ($x_2 \le 0{,}5$; $x_1 \le 5{,}0$, sâu 2): D6×2 ($W_0/W_1 = 1{,}6000/0{,}0000$, $W = 1{,}6000$). Lá (nút đã thuần khiết):

$$H(S_3) = 0{,}0000, \qquad p_0 = \frac{1{,}6000}{1{,}6000} = 1{,}0000, \qquad p_1 = \frac{0{,}0000}{1{,}6000} = 0{,}0000$$

**Nút 4** ($x_2 \le 0{,}5$; $x_1 > 5{,}0$, sâu 2): D1, D4, D5, D7 ($W_0/W_1 = 0{,}8000/4{,}0000$, $W = 4{,}8000$). Rút `lead_time`, `total_of_special_requests`:

$$H(S_4) = -0{,}1667 \log_2 0{,}1667 - 0{,}8333 \log_2 0{,}8333 = 0{,}6500$$

Bảng: Mọi ngưỡng hợp lệ tại nút 4 của cây 1 {#bang-ct-rf-c1-nut4 cot=2.8,2.3,1.6,1.7,1.4,1.7,1.4,1.5}
| Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: $W_0 / W_1$ | $H$ trái | Phải: $W_0 / W_1$ | $H$ phải | $IG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_1$ | **13 và 98** | **55,5** | 0,8000 / 1,3333 | 0,9544 | 0,0000 / 2,6667 | 0,0000 | **0,2258** |

Chọn `lead_time` $\le 55{,}5$ → nút 5 (D1, D7), nút 6 (D4, D5):

$$IG(S_4;\ x_1 \le 55{,}5) = 0{,}6500 - \frac{2{,}1333}{4{,}8000} \times 0{,}9544 - \frac{2{,}6667}{4{,}8000} \times 0{,}0000 = 0{,}2258$$

**Nút 5** ($x_2 \le 0{,}5$; $x_1 > 5{,}0$; $x_1 \le 55{,}5$, sâu 3): D1, D7 ($W_0/W_1 = 0{,}8000/1{,}3333$, $W = 2{,}1333$). Lá (2 < 2 × min_samples_leaf = 4):

$$H(S_5) = -0{,}3750 \log_2 0{,}3750 - 0{,}6250 \log_2 0{,}6250 = 0{,}9544, \qquad p_0 = \frac{0{,}8000}{2{,}1333} = 0{,}3750, \qquad p_1 = \frac{1{,}3333}{2{,}1333} = 0{,}6250$$

**Nút 6** ($x_2 \le 0{,}5$; $x_1 > 5{,}0$; $x_1 > 55{,}5$, sâu 3): D4, D5 ($W_0/W_1 = 0{,}0000/2{,}6667$, $W = 2{,}6667$). Lá (nút đã thuần khiết):

$$H(S_6) = 0{,}0000, \qquad p_0 = \frac{0{,}0000}{2{,}6667} = 0{,}0000, \qquad p_1 = \frac{2{,}6667}{2{,}6667} = 1{,}0000$$

**Cây 2** ($m_0/m_1 = 4/4$, thứ tự 0 → 1 → 2 → 3 → 4):

$$w_0 = \frac{8}{2 \times 4} = 1{,}0000, \qquad w_1 = \frac{8}{2 \times 4} = 1{,}0000, \qquad H(S_0) = -0{,}5000 \log_2 0{,}5000 - 0{,}5000 \log_2 0{,}5000 = 1{,}0000$$

Bảng: Các nút của cây 2 {#bang-ct-rf-c2-nut cot=0.9,3.3,2.3,1.8,1.3,1.5,3.8}
| Nút | Điều kiện từ gốc | Lượt rút | $W_0 / W_1$ | $H$ | Rút | Kết quả |
|:---:|---|---|:---:|:---:|:---:|---|
| 0 | Gốc | D1, D2×2, D3, D4×2, D5, D7 | 4,0000 / 4,0000 | 1,0000 | $x_7$, $x_3$ | Chọn $x_3 \le 59{,}65$ (IG = 0,3113) |
| 1 | $x_3 \le 59{,}65$ | D2×2 | 2,0000 / 0,0000 | 0,0000 | — | Lá — nút đã thuần khiết |
| 2 | $x_3 > 59{,}65$ | D1, D3, D4×2, D5, D7 | 2,0000 / 4,0000 | 0,9183 | $x_3$, $x_6$ | Chọn $x_3 \le 124{,}525$ (IG = 0,9183) |
| 3 | $x_3 > 59{,}65$; $x_3 \le 124{,}525$ | D1, D4×2, D5 | 0,0000 / 4,0000 | 0,0000 | — | Lá — nút đã thuần khiết |
| 4 | $x_3 > 59{,}65$; $x_3 > 124{,}525$ | D3, D7 | 2,0000 / 0,0000 | 0,0000 | — | Lá — nút đã thuần khiết |

Bảng: Mọi ngưỡng hợp lệ của cây 2 {#bang-ct-rf-c2-nguong cot=0.9,2.2,2.2,1.5,1.7,1.4,1.7,1.4,1.5}
| Nút | Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: $W_0 / W_1$ | $H$ trái | Phải: $W_0 / W_1$ | $H$ phải | $IG$ |
|:---:|---|:---:|---:|:---:|---:|:---:|---:|---:|
| 0 | $x_7$ | 2 và 3 | 2,5 | 1,0000 / 1,0000 | 1,0000 | 3,0000 / 3,0000 | 1,0000 | 0,0000 |
| 0 | $x_3$ | **51,3 và 68** | **59,65** | 2,0000 / 0,0000 | 0,0000 | 2,0000 / 4,0000 | 0,9183 | **0,3113** |
| 0 | $x_3$ | 68 và 91,5 | 79,75 | 2,0000 / 1,0000 | 0,9183 | 2,0000 / 3,0000 | 0,9710 | 0,0488 |
| 0 | $x_3$ | 91,5 và 114,3 | 102,9 | 2,0000 / 3,0000 | 0,9710 | 2,0000 / 1,0000 | 0,9183 | 0,0488 |
| 0 | $x_3$ | 114,3 và 134,75 | 124,525 | 2,0000 / 4,0000 | 0,9183 | 2,0000 / 0,0000 | 0,0000 | 0,3113 |
| 2 | $x_3$ | 91,5 và 114,3 | 102,9 | 0,0000 / 3,0000 | 0,0000 | 2,0000 / 1,0000 | 0,9183 | 0,4591 |
| 2 | $x_3$ | **114,3 và 134,75** | **124,525** | 0,0000 / 4,0000 | 0,0000 | 2,0000 / 0,0000 | 0,0000 | **0,9183** |
| 2 | $x_6$ | 0 và 1 | 0,5 | 1,0000 / 1,0000 | 1,0000 | 1,0000 / 3,0000 | 0,8113 | 0,0441 |

**Cây 3** ($m_0/m_1 = 7/1$, thứ tự 0 → 1 → 2):

$$w_0 = \frac{8}{2 \times 7} = 0{,}5714, \qquad w_1 = \frac{8}{2 \times 1} = 4{,}0000, \qquad H(S_0) = -0{,}5000 \log_2 0{,}5000 - 0{,}5000 \log_2 0{,}5000 = 1{,}0000$$

Bảng: Các nút của cây 3 {#bang-ct-rf-c3-nut cot=0.9,3.3,2.3,1.8,1.3,1.5,3.8}
| Nút | Điều kiện từ gốc | Lượt rút | $W_0 / W_1$ | $H$ | Rút | Kết quả |
|:---:|---|---|:---:|:---:|:---:|---|
| 0 | Gốc | D1, D2×2, D3, D7×2, D8×2 | 4,0000 / 4,0000 | 1,0000 | $x_6$, $x_2$ | Chọn $x_6 \le 0{,}5$ (IG = 0,6894) |
| 1 | $x_6 \le 0{,}5$ | D1, D3 | 0,5714 / 4,0000 | 0,5436 | — | Lá — 2 < 2 × min_samples_leaf = 4 |
| 2 | $x_6 > 0{,}5$ | D2×2, D7×2, D8×2 | 3,4286 / 0,0000 | 0,0000 | — | Lá — nút đã thuần khiết |

Bảng: Mọi ngưỡng hợp lệ của cây 3 {#bang-ct-rf-c3-nguong cot=0.9,2.2,2.2,1.5,1.7,1.4,1.7,1.4,1.5}
| Nút | Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: $W_0 / W_1$ | $H$ trái | Phải: $W_0 / W_1$ | $H$ phải | $IG$ |
|:---:|---|:---:|---:|:---:|---:|:---:|---:|---:|
| 0 | $x_6$ | **0 và 1** | **0,5** | 0,5714 / 4,0000 | 0,5436 | 3,4286 / 0,0000 | 0,0000 | **0,6894** |
| 0 | $x_2$ | 0 và 1 | 0,5 | 2,2857 / 4,0000 | 0,9457 | 1,7143 / 0,0000 | 0,0000 | 0,2570 |

#### Kết quả trung gian: ba cây và độ quan trọng thuộc tính

Bảng: Ba cây của mô hình chạy tay {#bang-ct-rf-cay cot=0.9,1.2,2.0,1.2,1.0,0.9,4.2}
| Cây | $m_0 / m_1$ | $w_0 / w_1$ | Nút chia | Số lá | Sâu | Thuộc tính chia |
|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 1 | 5 / 3 | 0,8000 / 1,3333 | 3 | 4 | 3 | `lead_time`, `country_PRT` |
| 2 | 4 / 4 | 1,0000 / 1,0000 | 2 | 3 | 2 | `adr` |
| 3 | 7 / 1 | 0,5714 / 4,0000 | 1 | 2 | 1 | `market_segment_Online TA` |

Bảng: Các lá của ba cây {#bang-ct-rf-la cot=0.8,0.8,3.5,2.5,2.2,1.3,1.3}
| Cây | Lá | Điều kiện từ gốc | Lượt rút | $W_0 / W_1$ | $p_0$ | $p_1$ |
|:---:|:---:|---|---|:---:|---:|---:|
| 1 | 2 | $x_2 > 0{,}5$ | D2, D3 | 1,6000 / 0,0000 | 1,0000 | 0,0000 |
| 1 | 3 | $x_2 \le 0{,}5$; $x_1 \le 5{,}0$ | D6×2 | 1,6000 / 0,0000 | 1,0000 | 0,0000 |
| 1 | 5 | $x_2 \le 0{,}5$; $x_1 > 5{,}0$; $x_1 \le 55{,}5$ | D1, D7 | 0,8000 / 1,3333 | 0,3750 | 0,6250 |
| 1 | 6 | $x_2 \le 0{,}5$; $x_1 > 5{,}0$; $x_1 > 55{,}5$ | D4, D5 | 0,0000 / 2,6667 | 0,0000 | 1,0000 |
| 2 | 1 | $x_3 \le 59{,}65$ | D2×2 | 2,0000 / 0,0000 | 1,0000 | 0,0000 |
| 2 | 3 | $x_3 > 59{,}65$; $x_3 \le 124{,}525$ | D1, D4×2, D5 | 0,0000 / 4,0000 | 0,0000 | 1,0000 |
| 2 | 4 | $x_3 > 59{,}65$; $x_3 > 124{,}525$ | D3, D7 | 2,0000 / 0,0000 | 1,0000 | 0,0000 |
| 3 | 1 | $x_6 \le 0{,}5$ | D1, D3 | 0,5714 / 4,0000 | 0,1250 | 0,8750 |
| 3 | 2 | $x_6 > 0{,}5$ | D2×2, D7×2, D8×2 | 3,4286 / 0,0000 | 1,0000 | 0,0000 |

$$I_j^{(t)} = \sum_{S \text{ chia theo } j} \frac{W_S}{W_\text{gốc}^{(t)}}\,IG(S), \qquad \tilde I_j^{(t)} = \frac{I_j^{(t)}}{\sum_k I_k^{(t)}}, \qquad \tilde I_j = \frac{1}{T}\sum_{t=1}^{T}\tilde I_j^{(t)}$$

$$I_{1}^{(1)} = \frac{6{,}4000}{8{,}0000} \times 0{,}4669 + \frac{4{,}8000}{8{,}0000} \times 0{,}2258 = 0{,}5090, \qquad I_{2}^{(1)} = \frac{8{,}0000}{8{,}0000} \times 0{,}2365 = 0{,}2365$$

$$I_{3}^{(2)} = \frac{8{,}0000}{8{,}0000} \times 0{,}3113 + \frac{6{,}0000}{8{,}0000} \times 0{,}9183 = 1{,}0000$$

$$I_{6}^{(3)} = \frac{8{,}0000}{8{,}0000} \times 0{,}6894 = 0{,}6894$$

$$\tilde{I}_{1}^{(1)} = \frac{0{,}5090}{0{,}7455} = 0{,}6828, \qquad \tilde{I}_{2}^{(1)} = \frac{0{,}2365}{0{,}7455} = 0{,}3172$$

$$\tilde{I}_{3}^{(2)} = \frac{1{,}0000}{1{,}0000} = 1{,}0000, \qquad \tilde{I}_{6}^{(3)} = \frac{0{,}6894}{0{,}6894} = 1{,}0000$$

Bảng: Độ quan trọng của bảy đặc trưng ở từng cây và trung bình {#bang-ct-rf-quan-trong cot=5.8,2.0,2.0,2.0,2.4}
| Thuộc tính | Cây 1 | Cây 2 | Cây 3 | Trung bình |
|---|---:|---:|---:|---:|
| `lead_time` | 0,6828 | 0,0000 | 0,0000 | 0,2276 |
| `country_PRT` | 0,3172 | 0,0000 | 0,0000 | 0,1057 |
| `adr` | 0,0000 | 1,0000 | 0,0000 | 0,3333 |
| `total_of_special_requests` | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| `arrival_date_week_number` | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| `market_segment_Online TA` | 0,0000 | 0,0000 | 1,0000 | 0,3333 |
| `total_nights` | 0,0000 | 0,0000 | 0,0000 | 0,0000 |

#### Bước 3: Tổng hợp xác suất — Soft Voting

$$p_t(c \mid \text{lá}) = \frac{W_c(\text{lá})}{W(\text{lá})}, \qquad \hat p^S(c \mid x) = \frac{1}{T}\sum_{t=1}^{T} p_t(c \mid \text{lá}_t(x))$$

Bảng: Xác suất lá và tổng hợp của ba cây trên 8 đơn train {#bang-ct-rf-tong-hop cot=0.7,1.9,1.9,1.9,1.4,1.0,0.7}
| Đơn | Cây 1: lá; $p_1$ | Cây 2: lá; $p_1$ | Cây 3: lá; $p_1$ | Soft $p_1$ | Nhãn | $y$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| D1 | 5; 0,6250 | 3; 1,0000 | 1; 0,8750 | 0,8333 | 1 | 1 |
| D2 | 2; 0,0000 | 1; 0,0000 | 2; 0,0000 | 0,0000 | 0 | 0 |
| D3 | 2; 0,0000 | 4; 0,0000 | 1; 0,8750 | 0,2917 | 0 | 0 |
| D4 | 6; 1,0000 | 3; 1,0000 | 2; 0,0000 | 0,6667 | 1 | 1 |
| D5 | 6; 1,0000 | 3; 1,0000 | 2; 0,0000 | 0,6667 | 1 | 1 |
| D6 | 3; 0,0000 | 3; 1,0000 | 2; 0,0000 | 0,3333 | 0 | 0 |
| D7 | 5; 0,6250 | 4; 0,0000 | 2; 0,0000 | 0,2083 | 0 | 0 |
| D8 | 3; 0,0000 | 4; 0,0000 | 2; 0,0000 | 0,0000 | 0 | 0 |

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Khi nhận một đơn mới, mô hình đưa vector đặc trưng $x$ đi từ gốc đến một lá trên từng cây để lấy xác suất hủy có trọng số $p_t(1\mid\text{lá})$, rồi lấy trung bình cộng (Soft Voting) để ra xác suất dự đoán. Ở mô hình chốt (100 cây), xác suất thô tiếp tục qua Sigmoid Calibration; kết luận có hủy khi xác suất đã hiệu chỉnh từ $0{,}5$ trở lên và mức rủi ro theo hai ngưỡng `low`/`high`. Minh họa trên đơn validation dòng 69: $x = [63;\; 1;\; 82;\; 2;\; 27;\; 1;\; 2]$ (`country` = PRT, `market_segment` = Online TA, `is_canceled` = 1).

**Cây 1:** Nút 0: $x_2 = 1 > 0{,}5$ → nút 2 (lá 2, $W_0/W_1 = 1{,}6000/0{,}0000$, $p_0 = 1{,}0000$, $p_1 = 0{,}0000$).

**Cây 2:** Nút 0: $x_3 = 82 > 59{,}65$ → nút 2; Nút 2: $x_3 = 82 \le 124{,}525$ → nút 3 (lá 3, $W_0/W_1 = 0{,}0000/4{,}0000$, $p_0 = 0{,}0000$, $p_1 = 1{,}0000$).

**Cây 3:** Nút 0: $x_6 = 1 > 0{,}5$ → nút 2 (lá 2, $W_0/W_1 = 3{,}4286/0{,}0000$, $p_0 = 1{,}0000$, $p_1 = 0{,}0000$).

$$\hat p^S(1 \mid x) = \frac{0{,}0000 + 1{,}0000 + 0{,}0000}{3} = 0{,}3333, \qquad \hat p^S(0 \mid x) = 1 - 0{,}3333 = 0{,}6667$$

Mô hình nhỏ dự đoán nhãn 0 ($p_1 = 0{,}3333$); nhãn thật = 1 (mô hình nhỏ dự đoán sai).

**Kết quả mô hình chốt (Sigmoid Calibration trên mô hình 100 cây):** với $p_\text{thô} = 0{,}6768$:

$$a = -1{,}051297, \qquad b = 0{,}534019, \qquad \tilde p = \mathrm{clip}(p_\text{thô};\ \varepsilon;\ 1-\varepsilon) = 0{,}6768, \qquad z = \ln\left(\frac{0{,}6768}{1 - 0{,}6768}\right) = 0{,}7392$$

$$a z + b = (-1{,}051297)(0{,}7392) + 0{,}534019 = -0{,}2432, \qquad p' = \sigma(-(az+b)) = \frac{1}{1 + \exp(-0{,}2432)} = 0{,}5605$$

Sau hiệu chỉnh $p' = 0{,}5605$ ($p'_0 = 0{,}4395$). Ngưỡng `CANCEL_THRESHOLD` = 0,5: $p' \ge 0{,}5$ → kết luận **có hủy**. Ngưỡng rủi ro: `low` = 0,2648, `high` = 0,6457 → mức **Trung bình**. Nhãn thật = 1. Toàn bộ kết quả khớp `src/train_random_forest.py`, mô hình chốt và `src/huy_phong.risk_level`.
