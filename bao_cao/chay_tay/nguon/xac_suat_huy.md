### Dự đoán xác suất hủy với Random Forest

#### Mô tả dữ liệu đầu vào

Random Forest dự đoán một đơn đặt phòng có bị hủy hay không (`is_canceled`: 1 là hủy, 0 là không hủy). Mỗi cây cho xác suất hủy tại lá mà đơn rơi vào; mô hình tổng hợp các cây rồi đưa kết quả qua bước hậu xử lý (Sigmoid Calibration và hai ngưỡng rủi ro) khi chốt. Dữ liệu chạy tay là 8 đơn thật lấy từ tập train của bảng đã tiền xử lý `bookings_clean`, rút ngẫu nhiên 5 đơn không hủy và 3 đơn hủy (`random_state = 75`). Hạt giống lấy mẫu và `random_state` của mô hình chạy tay được chọn để mỗi mẫu bootstrap có đủ hai lớp và cả ba cây đều chia được; cách chọn ghi ở Bước 1.

Các đơn đi qua đúng bước `prep` của mô hình đã chốt: cột số giữ nguyên, cột phân loại đổi sang One-hot Encoding; bước này tạo ra 144 đặc trưng. Bản chạy tay giữ bảy đặc trưng có độ quan trọng cao nhất trong mô hình đã chốt: `lead_time` ($x_1$), `country_PRT` ($x_2$), `adr` ($x_3$), `total_of_special_requests` ($x_4$), `arrival_date_week_number` ($x_5$), `market_segment_Online TA` ($x_6$) và `total_nights` ($x_7$). Hai cột chỉ thị:

$$x_2 = \begin{cases} 1 & \text{nếu quốc gia là PRT} \\ 0 & \text{nếu khác} \end{cases} \qquad x_6 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}$$

Bảng: 8 đơn train được lấy mẫu {#bang-ct-rf-du-lieu cot=1.1,1.9,1.4,2.2,0.9}
| Đơn | Dòng trong bảng | Quốc gia | Phân khúc | $y$ |
|---|---:|---|---|:---:|
| D1 | 10216 | DEU | Direct | 1 |
| D2 | 22641 | PRT | Online TA | 0 |
| D3 | 27705 | PRT | Direct | 0 |
| D4 | 53632 | GBR | Online TA | 1 |
| D5 | 55135 | FRA | Online TA | 1 |
| D6 | 94337 | GBR | Online TA | 0 |
| D7 | 101212 | JPN | Online TA | 0 |
| D8 | 118552 | AGO | Online TA | 0 |

Bảng: 8 đơn train và bảy đặc trưng sau tiền xử lý {#bang-ct-rf-dac-trung cot=0.8,1.5,1.0,0.9,1.1,1.0,1.2,0.9,1.0,0.8}
| Đơn | Dòng | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ | $x_6$ | $x_7$ | $y$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 10216 | 6 | 0 | 68 | 1 | 8 | 0 | 3 | 1 |
| D2 | 22641 | 14 | 1 | 51,3 | 1 | 14 | 1 | 3 | 0 |
| D3 | 27705 | 186 | 1 | 159,6 | 0 | 36 | 0 | 6 | 0 |
| D4 | 53632 | 98 | 0 | 91,5 | 0 | 27 | 1 | 3 | 1 |
| D5 | 55135 | 147 | 0 | 114,3 | 1 | 32 | 1 | 1 | 1 |
| D6 | 94337 | 4 | 0 | 121 | 1 | 32 | 1 | 1 | 0 |
| D7 | 101212 | 13 | 0 | 134,75 | 1 | 46 | 1 | 2 | 0 |
| D8 | 118552 | 2 | 0 | 204,5 | 1 | 34 | 1 | 2 | 0 |

Bảng: Tham số của mô hình đã chốt và của bản chạy tay {#bang-ct-rf-tham-so cot=3.8,2.6,1.8,6.6}
| Tham số | Mô hình đã chốt | Chạy tay | Ghi chú |
|---|---|---|---|
| `n_estimators` | 100 | 3 | Giảm vì chỉ có 8 đơn |
| `max_features` | 0,33 | 0,33 | Giữ nguyên; d = 144 → m = 47; d = 7 → m = ⌊0,33 × 7⌋ = 2 |
| `criterion` | entropy | entropy | Giữ nguyên |
| `max_depth` | None | None | Giữ nguyên |
| `min_samples_split` | 2 | 2 | Giữ nguyên |
| `min_samples_leaf` | 7 | 2 | Giảm vì chỉ có 8 đơn |
| `class_weight` | balanced | balanced | Giữ nguyên |
| `voting` | soft | soft | Giữ nguyên |
| `random_state` | 42 | 28 | Chọn ở Bước 1 để mọi bootstrap có hai lớp và các cây chia được |

Mọi phép tính dùng số chưa làm tròn, kết quả viết ra làm tròn 4 chữ số thập phân. Nếu nhân lại từ các số đã làm tròn, chữ số cuối có thể lệch 1 đơn vị.

#### Bước 1: Tạo mẫu bootstrap

Mã nguồn sinh hạt giống cho từng cây bằng `np.random.SeedSequence(random_state).spawn(n_estimators)`. Với mỗi hạt giống con, cây lấy mẫu bằng `rng = np.random.default_rng(seed)` rồi `idx = rng.integers(0, len(y), size=len(y))`: mỗi cây rút $M = 8$ lượt có hoàn lại từ $M = 8$ dòng train. Tiếp theo, cùng `rng` đó lấy `int(rng.integers(2**31))` làm hạt giống rút đặc trưng khi dựng cây. Một dòng không được rút với xác suất:

$$P(\text{không được rút}) = \left(1 - \frac{1}{M}\right)^{M} = \left(\frac{7}{8}\right)^{8} = 0{,}3436$$

$$E[\text{số dòng khác nhau}] = M\left[1 - \left(1 - \frac{1}{M}\right)^{M}\right] = 5{,}2511$$

Vì vậy mỗi mẫu chứa khoảng 65,6% số dòng khác nhau khi $M = 8$, ít hơn mức 63,2% của công thức tiệm cận vì $M$ nhỏ. Mỗi cây nhận một mẫu khác nhau nên các cây học từ dữ liệu không giống nhau. Hạt giống lấy mẫu là 75; với mẫu này, `random_state` được quét từ 0 theo điều kiện: mọi mẫu bootstrap có đủ hai lớp, cả ba cây chia được ở nút gốc và cây 1 sâu ít nhất 3 tầng để thấy vòng lặp chia nút. Trong 28 giá trị `random_state` từ 0 đến 27, có 24 giá trị thỏa hai điều kiện đầu và tất cả đều có cây 1 sâu tối đa 2 tầng (giá trị nhỏ nhất là 0); 28 là giá trị đầu tiên có cây 1 sâu 3 tầng, nên chọn `random_state = 28`.

Bảng: Mẫu bootstrap của ba cây {#bang-ct-rf-bootstrap cot=0.7,3.6,1.3,1.1,1.0,1.0,1.8}
| Cây | 8 lượt rút (theo thứ tự) | Dòng bị bỏ | Dòng khác nhau | Tỷ lệ | $m_0 / m_1$ | $w_0 / w_1$ |
|:---:|---|:---:|:---:|:---:|:---:|:---:|
| 1 | D2, D1, D3, D5, D6, D4, D7, D6 | D8 | 7 | 87,5% | 5 / 3 | 0,8000 / 1,3333 |
| 2 | D4, D2, D5, D3, D2, D4, D1, D7 | D6, D8 | 6 | 75% | 4 / 4 | 1,0000 / 1,0000 |
| 3 | D8, D3, D2, D7, D1, D2, D7, D8 | D4, D5, D6 | 5 | 62,5% | 7 / 1 | 0,5714 / 4,0000 |

Mẫu bootstrap nào cũng có cả hai lớp; cột $m_0 / m_1$ là số dòng không hủy / hủy trong mẫu, $w_0 / w_1$ là trọng số lớp ở Bước 2. Hạt giống rút đặc trưng lấy tiếp từ cùng bộ sinh số lần lượt là 1328877249, 1202049142, 349226374.

Cột “Dòng bị bỏ” là các đơn không có mặt trong mẫu (out-of-bag); ví dụ cây 3 bỏ D4, D5, D6. Tỷ lệ dòng khác nhau tính bằng số dòng khác nhau chia cho 8, trùng với giá trị mà `_fit_tree` của mã nguồn trả về (khop đạt).

#### Bước 2: Dựng ba cây

Mỗi cây dùng thuật toán Decision Tree của `src/train_decision_tree.py`. Ở mỗi nút, nếu nút chưa dừng, cây rút ngẫu nhiên $m = \lfloor 0{,}33 \times 7 \rfloor = 2$ trong 7 đặc trưng bằng `rng.choice(7, 2, replace=False)` trên bộ sinh số có hạt giống lấy sau bootstrap, theo thứ tự duyệt chiều sâu nhánh trái trước. Thuộc tính không có trong bảng ứng viên là thuộc tính đã rút nhưng không còn ngưỡng hợp lệ. Trọng số lớp tính một lần trên mẫu bootstrap của cây (phần mở rộng `class_weight = "balanced"` so với tài liệu):

$$w_c = \frac{m}{K \, m_c}, \qquad p_c(S) = \frac{W_c(S)}{W(S)}$$

$m$ là số dòng của mẫu bootstrap ($m = 8$), $K = 2$ là số lớp, $m_c$ là số dòng lớp $c$ trong mẫu bootstrap, $W_c(S)$ là tổng trọng số của các dòng lớp $c$ trong nút $S$ và $W(S)$ là tổng trọng số của nút. Vì mỗi dòng lớp $c$ có trọng số $w_c$, tổng trọng số của từng lớp ở nút gốc bằng $m_c w_c = m/2 = 4$; tức là $p_c$ luôn tính theo tổng trọng số, không theo số dòng thô. Độ hỗn loạn dùng Entropy (tài liệu buổi 12, 13):

$$H(S) = -\sum_{c=0}^{1} p_c \log_2 p_c, \qquad 0 \log_2 0 = 0$$

Với mỗi đặc trưng, các dòng trong nút được sắp theo giá trị tăng dần; thuật toán chỉ thử ngưỡng giữa hai giá trị liền kề khác nhau $a < b$ và yêu cầu mỗi nhánh có ít nhất `min_samples_leaf = 2` dòng. Dòng có $x_A \le t$ sang nhánh trái. Information Gain có trọng số:

$$t = \frac{a + b}{2}, \qquad IG(S, A) = H(S) - \frac{W_{\text{trái}}}{W(S)} H(S_{\text{trái}}) - \frac{W_{\text{phải}}}{W(S)} H(S_{\text{phải}})$$

Tại mỗi đặc trưng được rút, thuật toán lấy ngưỡng có $IG$ lớn nhất; sau đó chọn trong hai đặc trưng rút được đặc trưng có $IG$ lớn nhất (ứng viên cùng $IG$ đứng sau không thay thế ứng viên đứng trước). Trong các bảng ngưỡng, thuộc tính ghi bằng ký hiệu $x_k$ đã định nghĩa ở Mô tả dữ liệu đầu vào; tên đầy đủ của đặc trưng rút in ngay trước bảng. Nút chỉ chia khi $IG > 10^{-12}$. Độ quan trọng của cây được cộng dồn $(W_S / W_\text{gốc}) \times IG$ tại các nút chia theo đặc trưng đó. Các điều kiện dừng của mã nguồn: nút thuần khiết ($H \le 10^{-12}$); độ sâu chạm `max_depth` (ở đây `max_depth = None` nên không dừng vì độ sâu); số dòng rút $n <$ `min_samples_split` (2); $n < 2 \times$ `min_samples_leaf` (4); hoặc không có cách chia nào làm giảm độ hỗn loạn; hoặc $(W_S / W_\text{gốc})\,IG <$ `min_impurity_decrease` (0,0). Soft Voting là phần mở rộng của mã nguồn so với Hard Voting mặc định trong tài liệu; mô hình đã chốt đặt `voting = "soft"`, còn bước dựng cây thì hai cách không khác nhau.

**Cây 1.** Mẫu bootstrap có 5 đơn không hủy và 3 đơn hủy, nên trọng số lớp:

$$w_0 = \frac{8}{2 \times 5} = 0{,}8000, \qquad w_1 = \frac{8}{2 \times 3} = 1{,}3333$$

Thứ tự xét nút theo chiều sâu, nhánh trái trước, là 0 → 1 → 3 → 4 → 5 → 6 → 2; các lần rút đặc trưng xảy ra ở nút 0, 1, 4 (nút gặp điều kiện dừng thì không rút).

**Nút 0** (Gốc, độ sâu 0): D1, D2, D3, D4, D5, D6×2, D7 — 8 lượt rút, $W_0 = 4,0000$, $W_1 = 4,0000$, $W = 8,0000$; $p_0 = 0,5000$, $p_1 = 0,5000$. Nút chưa dừng ($H > 10^{-12}$, $n = 8 \ge 4$, `max_depth = None`). Entropy có trọng số:

$$H(S_0) = -0{,}5000 \log_2 0{,}5000 - 0{,}5000 \log_2 0{,}5000 = 1{,}0000$$

Đặc trưng rút ngẫu nhiên, theo thứ tự rút: `total_of_special_requests`, `country_PRT`. Mọi ngưỡng hợp lệ:

Bảng: Mọi ngưỡng hợp lệ tại nút 0 của cây 1 {#bang-ct-rf-c1-nut0 cot=2.8,2.3,1.6,1.7,1.4,1.7,1.4,1.5}
| Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: $W_0 / W_1$ | $H$ trái | Phải: $W_0 / W_1$ | $H$ phải | $IG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_4$ | 0 và 1 | 0,5 | 0,8000 / 1,3333 | 0,9544 | 3,2000 / 2,6667 | 0,9940 | 0,0165 |
| $x_2$ | **0 và 1** | **0,5** | 2,4000 / 4,0000 | 0,9544 | 1,6000 / 0,0000 | 0,0000 | **0,2365** |

IG lớn nhất thuộc về `country_PRT` với $x_2 \le 0,5$:

$$IG(S_0;\ x_2 \le 0{,}5) = 1{,}0000 - \frac{6{,}4000}{8{,}0000} \times 0{,}9544 - \frac{1{,}6000}{8{,}0000} \times 0{,}0000 = 0{,}2365$$

Nút 0 chia thành nút 1 (D1, D4, D5, D6×2, D7) và nút 2 (D2, D3).

**Nút 1** ($x_2 \le 0{,}5$, độ sâu 1): D1, D4, D5, D6×2, D7 — 6 lượt rút, $W_0 = 2,4000$, $W_1 = 4,0000$, $W = 6,4000$; $p_0 = 0,3750$, $p_1 = 0,6250$. Nút chưa dừng ($H > 10^{-12}$, $n = 6 \ge 4$, `max_depth = None`). Entropy có trọng số:

$$H(S_1) = -0{,}3750 \log_2 0{,}3750 - 0{,}6250 \log_2 0{,}6250 = 0{,}9544$$

Đặc trưng rút ngẫu nhiên, theo thứ tự rút: `lead_time`, `total_nights`. Mọi ngưỡng hợp lệ:

Bảng: Mọi ngưỡng hợp lệ tại nút 1 của cây 1 {#bang-ct-rf-c1-nut1 cot=2.8,2.3,1.6,1.7,1.4,1.7,1.4,1.5}
| Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: $W_0 / W_1$ | $H$ trái | Phải: $W_0 / W_1$ | $H$ phải | $IG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_1$ | **4 và 6** | **5,0** | 1,6000 / 0,0000 | 0,0000 | 0,8000 / 4,0000 | 0,6500 | **0,4669** |
| $x_1$ | 6 và 13 | 9,5 | 1,6000 / 1,3333 | 0,9940 | 0,8000 / 2,6667 | 0,7793 | 0,0767 |
| $x_1$ | 13 và 98 | 55,5 | 2,4000 / 1,3333 | 0,9403 | 0,0000 / 2,6667 | 0,0000 | 0,4059 |
| $x_7$ | 1 và 2 | 1,5 | 1,6000 / 1,3333 | 0,9940 | 0,8000 / 2,6667 | 0,7793 | 0,0767 |
| $x_7$ | 2 và 3 | 2,5 | 2,4000 / 1,3333 | 0,9403 | 0,0000 / 2,6667 | 0,0000 | 0,4059 |

IG lớn nhất thuộc về `lead_time` với $x_1 \le 5,0$:

$$IG(S_1;\ x_1 \le 5{,}0) = 0{,}9544 - \frac{1{,}6000}{6{,}4000} \times 0{,}0000 - \frac{4{,}8000}{6{,}4000} \times 0{,}6500 = 0{,}4669$$

Nút 1 chia thành nút 3 (D6×2) và nút 4 (D1, D4, D5, D7).

**Nút 2** ($x_2 > 0{,}5$, độ sâu 1): D2, D3 — 2 lượt rút, $W_0 = 1,6000$, $W_1 = 0,0000$, $W = 1,6000$; $p_0 = 1,0000$, $p_1 = 0,0000$. Nút dừng và trở thành lá vì nút đã thuần khiết. Entropy có trọng số:

$$H(S_2) = 0{,}0000$$

$$p_0 = \frac{1{,}6000}{1{,}6000} = 1{,}0000, \qquad p_1 = \frac{0{,}0000}{1{,}6000} = 0{,}0000$$

**Nút 3** ($x_2 \le 0{,}5$; $x_1 \le 5{,}0$, độ sâu 2): D6×2 — 2 lượt rút, $W_0 = 1,6000$, $W_1 = 0,0000$, $W = 1,6000$; $p_0 = 1,0000$, $p_1 = 0,0000$. Nút dừng và trở thành lá vì nút đã thuần khiết. Entropy có trọng số:

$$H(S_3) = 0{,}0000$$

$$p_0 = \frac{1{,}6000}{1{,}6000} = 1{,}0000, \qquad p_1 = \frac{0{,}0000}{1{,}6000} = 0{,}0000$$

**Nút 4** ($x_2 \le 0{,}5$; $x_1 > 5{,}0$, độ sâu 2): D1, D4, D5, D7 — 4 lượt rút, $W_0 = 0,8000$, $W_1 = 4,0000$, $W = 4,8000$; $p_0 = 0,1667$, $p_1 = 0,8333$. Nút chưa dừng ($H > 10^{-12}$, $n = 4 \ge 4$, `max_depth = None`). Entropy có trọng số:

$$H(S_4) = -0{,}1667 \log_2 0{,}1667 - 0{,}8333 \log_2 0{,}8333 = 0{,}6500$$

Đặc trưng rút ngẫu nhiên, theo thứ tự rút: `lead_time`, `total_of_special_requests`. Mọi ngưỡng hợp lệ:

Bảng: Mọi ngưỡng hợp lệ tại nút 4 của cây 1 {#bang-ct-rf-c1-nut4 cot=2.8,2.3,1.6,1.7,1.4,1.7,1.4,1.5}
| Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: $W_0 / W_1$ | $H$ trái | Phải: $W_0 / W_1$ | $H$ phải | $IG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_1$ | **13 và 98** | **55,5** | 0,8000 / 1,3333 | 0,9544 | 0,0000 / 2,6667 | 0,0000 | **0,2258** |

Đặc trưng `total_of_special_requests` được rút nhưng không có ngưỡng hợp lệ (mọi cách cắt đều để một nhánh dưới 2 đơn hoặc hai giá trị liền kề bằng nhau).

IG lớn nhất thuộc về `lead_time` với $x_1 \le 55,5$:

$$IG(S_4;\ x_1 \le 55{,}5) = 0{,}6500 - \frac{2{,}1333}{4{,}8000} \times 0{,}9544 - \frac{2{,}6667}{4{,}8000} \times 0{,}0000 = 0{,}2258$$

Nút 4 chia thành nút 5 (D1, D7) và nút 6 (D4, D5).

**Nút 5** ($x_2 \le 0{,}5$; $x_1 > 5{,}0$; $x_1 \le 55{,}5$, độ sâu 3): D1, D7 — 2 lượt rút, $W_0 = 0,8000$, $W_1 = 1,3333$, $W = 2,1333$; $p_0 = 0,3750$, $p_1 = 0,6250$. Nút dừng và trở thành lá vì 2 < 2 × min_samples_leaf = 4. Entropy có trọng số:

$$H(S_5) = -0{,}3750 \log_2 0{,}3750 - 0{,}6250 \log_2 0{,}6250 = 0{,}9544$$

$$p_0 = \frac{0{,}8000}{2{,}1333} = 0{,}3750, \qquad p_1 = \frac{1{,}3333}{2{,}1333} = 0{,}6250$$

**Nút 6** ($x_2 \le 0{,}5$; $x_1 > 5{,}0$; $x_1 > 55{,}5$, độ sâu 3): D4, D5 — 2 lượt rút, $W_0 = 0,0000$, $W_1 = 2,6667$, $W = 2,6667$; $p_0 = 0,0000$, $p_1 = 1,0000$. Nút dừng và trở thành lá vì nút đã thuần khiết. Entropy có trọng số:

$$H(S_6) = 0{,}0000$$

$$p_0 = \frac{0{,}0000}{2{,}6667} = 0{,}0000, \qquad p_1 = \frac{2{,}6667}{2{,}6667} = 1{,}0000$$

**Cây 2.** Mẫu bootstrap có 4 đơn không hủy và 4 đơn hủy, nên trọng số lớp:

$$w_0 = \frac{8}{2 \times 4} = 1{,}0000, \qquad w_1 = \frac{8}{2 \times 4} = 1{,}0000$$

Nút gốc có $W_0 = 4,0000$, $W_1 = 4,0000$, $W = 8,0000$; $p_0 = 0,5000$, $p_1 = 0,5000$. Entropy có trọng số:

$$H(S_0) = -0{,}5000 \log_2 0{,}5000 - 0{,}5000 \log_2 0{,}5000 = 1{,}0000$$

Thứ tự xét nút là 0 → 1 → 2 → 3 → 4; các lần rút đặc trưng xảy ra ở nút 0, 2.

Các đặc trưng rút theo thứ tự ở từng nút: nút 0: `total_nights` ($x_7$), `adr` ($x_3$); nút 2: `adr` ($x_3$), `market_segment_Online TA` ($x_6$).

Bảng: Các nút của cây 2 {#bang-ct-rf-c2-nut cot=1.1,3.3,2.3,1.8,1.5,2.5,3.8}
| Nút | Điều kiện từ gốc | Lượt rút | $W_0 / W_1$ | $H$ | Đặc trưng rút | Kết quả |
|:---:|---|---|:---:|:---:|:---:|---|
| 0 | Gốc | D1, D2×2, D3, D4×2, D5, D7 | 4,0000 / 4,0000 | 1,0000 | $x_7$, $x_3$ | Chọn $x_3 \le 59,65$ (IG = 0,3113) |
| 1 | $x_3 \le 59{,}65$ | D2×2 | 2,0000 / 0,0000 | 0,0000 | — | Lá — nút đã thuần khiết |
| 2 | $x_3 > 59{,}65$ | D1, D3, D4×2, D5, D7 | 2,0000 / 4,0000 | 0,9183 | $x_3$, $x_6$ | Chọn $x_3 \le 124,525$ (IG = 0,9183) |
| 3 | $x_3 > 59{,}65$; $x_3 \le 124{,}525$ | D1, D4×2, D5 | 0,0000 / 4,0000 | 0,0000 | — | Lá — nút đã thuần khiết |
| 4 | $x_3 > 59{,}65$; $x_3 > 124{,}525$ | D3, D7 | 2,0000 / 0,0000 | 0,0000 | — | Lá — nút đã thuần khiết |

Bảng: Mọi ngưỡng hợp lệ của cây 2 {#bang-ct-rf-c2-nguong cot=1.0,2.5,2.2,1.5,1.7,1.5,1.7,1.5,1.5}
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

**Cây 3.** Mẫu bootstrap có 7 đơn không hủy và 1 đơn hủy, nên trọng số lớp:

$$w_0 = \frac{8}{2 \times 7} = 0{,}5714, \qquad w_1 = \frac{8}{2 \times 1} = 4{,}0000$$

Nút gốc có $W_0 = 4,0000$, $W_1 = 4,0000$, $W = 8,0000$; $p_0 = 0,5000$, $p_1 = 0,5000$. Entropy có trọng số:

$$H(S_0) = -0{,}5000 \log_2 0{,}5000 - 0{,}5000 \log_2 0{,}5000 = 1{,}0000$$

Thứ tự xét nút là 0 → 1 → 2; các lần rút đặc trưng xảy ra ở nút 0.

Các đặc trưng rút theo thứ tự ở từng nút: nút 0: `market_segment_Online TA` ($x_6$), `country_PRT` ($x_2$).

Bảng: Các nút của cây 3 {#bang-ct-rf-c3-nut cot=1.1,3.3,2.3,1.8,1.5,2.5,3.8}
| Nút | Điều kiện từ gốc | Lượt rút | $W_0 / W_1$ | $H$ | Đặc trưng rút | Kết quả |
|:---:|---|---|:---:|:---:|:---:|---|
| 0 | Gốc | D1, D2×2, D3, D7×2, D8×2 | 4,0000 / 4,0000 | 1,0000 | $x_6$, $x_2$ | Chọn $x_6 \le 0,5$ (IG = 0,6894) |
| 1 | $x_6 \le 0{,}5$ | D1, D3 | 0,5714 / 4,0000 | 0,5436 | — | Lá — 2 < 2 × min_samples_leaf = 4 |
| 2 | $x_6 > 0{,}5$ | D2×2, D7×2, D8×2 | 3,4286 / 0,0000 | 0,0000 | — | Lá — nút đã thuần khiết |

Bảng: Mọi ngưỡng hợp lệ của cây 3 {#bang-ct-rf-c3-nguong cot=1.0,2.5,2.2,1.5,1.7,1.5,1.7,1.5,1.5}
| Nút | Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: $W_0 / W_1$ | $H$ trái | Phải: $W_0 / W_1$ | $H$ phải | $IG$ |
|:---:|---|:---:|---:|:---:|---:|:---:|---:|---:|
| 0 | $x_6$ | **0 và 1** | **0,5** | 0,5714 / 4,0000 | 0,5436 | 3,4286 / 0,0000 | 0,0000 | **0,6894** |
| 0 | $x_2$ | 0 và 1 | 0,5 | 2,2857 / 4,0000 | 0,9457 | 1,7143 / 0,0000 | 0,0000 | 0,2570 |

#### Kết quả trung gian: ba cây của mô hình chạy tay

Bảng: Ba cây của mô hình chạy tay {#bang-ct-rf-cay cot=0.9,1.2,2.0,1.2,1.0,1.0,4.2}
| Cây | $m_0 / m_1$ | $w_0 / w_1$ | Số nút chia | Số lá | Độ sâu | Thuộc tính được dùng để chia |
|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 1 | 5 / 3 | 0,8000 / 1,3333 | 3 | 4 | 3 | `lead_time`, `country_PRT` |
| 2 | 4 / 4 | 1,0000 / 1,0000 | 2 | 3 | 2 | `adr` |
| 3 | 7 / 1 | 0,5714 / 4,0000 | 1 | 2 | 1 | `market_segment_Online TA` |

Bảng: Các lá của ba cây {#bang-ct-rf-la cot=0.9,0.8,3.5,2.5,2.2,1.3,1.3}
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

**Độ quan trọng của thuộc tính.** Mã nguồn cộng dồn $(W_S / W_\text{gốc}) \times IG$ tại mọi nút chia theo đặc trưng $j$, chuẩn hóa từng cây về tổng 1, rồi lấy trung bình các cây:

$$I_j^{(t)} = \sum_{S \text{ chia theo } j} \frac{W_S}{W_\text{gốc}^{(t)}}\,IG(S), \qquad \tilde I_j^{(t)} = \frac{I_j^{(t)}}{\sum_k I_k^{(t)}}, \qquad \tilde I_j = \frac{1}{T}\sum_{t=1}^{T}\tilde I_j^{(t)}$$

$W_\text{gốc}^{(t)} = m = 8$ là tổng trọng số ở nút gốc của cây $t$. Từng cây chuẩn hóa riêng, sau đó mã nguồn lấy `np.mean` trên các cây. Thay số:

$$I_{1}^{(1)} = \frac{6{,}4000}{8{,}0000} \times 0{,}4669 + \frac{4{,}8000}{8{,}0000} \times 0{,}2258 = 0{,}5090$$

$$I_{2}^{(1)} = \frac{8{,}0000}{8{,}0000} \times 0{,}2365 = 0{,}2365$$

$$I_{3}^{(2)} = \frac{8{,}0000}{8{,}0000} \times 0{,}3113 + \frac{6{,}0000}{8{,}0000} \times 0{,}9183 = 1{,}0000$$

$$I_{6}^{(3)} = \frac{8{,}0000}{8{,}0000} \times 0{,}6894 = 0{,}6894$$

$$\tilde{I}_{1}^{(1)} = \frac{0{,}5090}{0{,}7455} = 0{,}6828, \qquad \tilde{I}_{2}^{(1)} = \frac{0{,}2365}{0{,}7455} = 0{,}3172$$

$$\tilde{I}_{3}^{(2)} = \frac{1{,}0000}{1{,}0000} = 1{,}0000$$

$$\tilde{I}_{6}^{(3)} = \frac{0{,}6894}{0{,}6894} = 1{,}0000$$

Bảng: Độ quan trọng của bảy đặc trưng ở từng cây và trung bình {#bang-ct-rf-quan-trong cot=5.8,2.0,2.0,2.0,2.4}
| Thuộc tính | Cây 1 | Cây 2 | Cây 3 | Trung bình (mô hình) |
|---|---:|---:|---:|---:|
| `lead_time` | 0,6828 | 0,0000 | 0,0000 | 0,2276 |
| `country_PRT` | 0,3172 | 0,0000 | 0,0000 | 0,1057 |
| `adr` | 0,0000 | 1,0000 | 0,0000 | 0,3333 |
| `total_of_special_requests` | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| `arrival_date_week_number` | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| `market_segment_Online TA` | 0,0000 | 0,0000 | 1,0000 | 0,3333 |
| `total_nights` | 0,0000 | 0,0000 | 0,0000 | 0,0000 |

Thuộc tính không được chia trong cây nào có độ quan trọng 0. Vector trung bình này trùng với `feature_importances_` của `RandomForest` (khop đạt).

#### Bước 3: Tổng hợp xác suất — Soft Voting và Hard Voting

Xác suất lớp $c$ tại lá của cây $t$ là tỷ lệ tổng trọng số lớp đó trên tổng trọng số của lá (`leaf_proba` trong mã nguồn):

$$p_t(c \mid \text{lá}) = \frac{W_c(\text{lá})}{W(\text{lá})}$$

Soft Voting lấy trung bình xác suất ở lá của $T$ cây. Hard Voting cho mỗi cây một phiếu theo lớp có xác suất lớn nhất tại lá rồi đếm tỷ lệ phiếu:

$$\hat p^S(c \mid x) = \frac{1}{T}\sum_{t=1}^{T} p_t(c \mid \text{lá}_t(x))$$

Với Hard Voting, gọi $\hat y_t(x)$ là lớp có xác suất lớn nhất của cây $t$ tại $x$ (hai lớp bằng nhau thì lấy lớp đứng trước, giống `argmax`):

$$\hat p^H(c \mid x) = \frac{1}{T}\sum_{t=1}^{T}\mathbf{1}\{\hat y_t(x) = c\}$$

Nhãn dự đoán là lớp có xác suất tổng hợp lớn nhất ở cả hai cách; với hai lớp, $\hat p(0 \mid x) = 1 - \hat p(1 \mid x)$. Mô hình đã chốt dùng `voting = "soft"` (phần mở rộng của mã nguồn); Hard Voting là quy tắc trong tài liệu và là giá trị mặc định của mã nguồn, được tính thêm để so sánh.

Bảng: Xác suất lá và tổng hợp của ba cây trên 8 đơn train {#bang-ct-rf-tong-hop cot=0.7,1.8,1.8,1.8,1.3,1.1,1.3,1.1,0.7}
| Đơn | Cây 1: lá; $p_1$ | Cây 2: lá; $p_1$ | Cây 3: lá; $p_1$ | Soft $p_1$ | Nhãn Soft | Hard $p_1$ | Nhãn Hard | $y$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| D1 | 5; 0,6250 | 3; 1,0000 | 1; 0,8750 | 0,8333 | 1 | 1,0000 | 1 | 1 |
| D2 | 2; 0,0000 | 1; 0,0000 | 2; 0,0000 | 0,0000 | 0 | 0,0000 | 0 | 0 |
| D3 | 2; 0,0000 | 4; 0,0000 | 1; 0,8750 | 0,2917 | 0 | 0,3333 | 0 | 0 |
| D4 | 6; 1,0000 | 3; 1,0000 | 2; 0,0000 | 0,6667 | 1 | 0,6667 | 1 | 1 |
| D5 | 6; 1,0000 | 3; 1,0000 | 2; 0,0000 | 0,6667 | 1 | 0,6667 | 1 | 1 |
| D6 | 3; 0,0000 | 3; 1,0000 | 2; 0,0000 | 0,3333 | 0 | 0,3333 | 0 | 0 |
| D7 | 5; 0,6250 | 4; 0,0000 | 2; 0,0000 | 0,2083 | 0 | 0,3333 | 0 | 0 |
| D8 | 3; 0,0000 | 4; 0,0000 | 2; 0,0000 | 0,0000 | 0 | 0,0000 | 0 | 0 |

Trên 8 đơn train, hai cách cho cùng nhãn (không có đơn nào lệch nhãn). Giá trị $p_1$ khác nhau ở D1, D3, D7 vì Hard Voting chỉ tính một phiếu cho mỗi cây chọn lớp 1, còn Soft Voting giữ nguyên độ lớn xác suất ở lá; ví dụ ở D1, ba cây có $p_1$ tại lá lần lượt là 0,6250, 1,0000, 0,8750, nên Hard Voting cho $p_1 = 1,0000$ còn Soft Voting cho $p_1 = 0,8333$. Nhãn theo cả hai cách đều lấy lớp đứng trước khi hai giá trị bằng nhau.

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Lấy một đơn chưa dùng để dựng cây, dòng 1010 của tập validation: `lead_time` = 19, `country` = RUS, `market_segment` = Online TA, `adr` = 221, `total_of_special_requests` = 2, `arrival_date_week_number` = 33, `total_nights` = 3. Sau tiền xử lý, $x = [19;\; 0;\; 221;\; 2;\; 33;\; 1;\; 3]$. Đơn đi qua ba cây:

**Cây 1:** Nút 0: $x_2 = 0 \le 0{,}5$ nên sang nhánh trái, tới nút 1; Nút 1: $x_1 = 19 > 5{,}0$ nên sang nhánh phải, tới nút 4; Nút 4: $x_1 = 19 \le 55{,}5$ nên sang nhánh trái, tới nút 5; tới lá 5. Lá 5 có $W_0 = 0,8000$, $W_1 = 1,3333$, $W = 2,1333$, nên $p_0 = 0,3750$, $p_1 = 0,6250$.

**Cây 2:** Nút 0: $x_3 = 221 > 59{,}65$ nên sang nhánh phải, tới nút 2; Nút 2: $x_3 = 221 > 124{,}525$ nên sang nhánh phải, tới nút 4; tới lá 4. Lá 4 có $W_0 = 2,0000$, $W_1 = 0,0000$, $W = 2,0000$, nên $p_0 = 1,0000$, $p_1 = 0,0000$.

**Cây 3:** Nút 0: $x_6 = 1 > 0{,}5$ nên sang nhánh phải, tới nút 2; tới lá 2. Lá 2 có $W_0 = 3,4286$, $W_1 = 0,0000$, $W = 3,4286$, nên $p_0 = 1,0000$, $p_1 = 0,0000$.

Ba xác suất hủy tại lá lần lượt là các giá trị ở trên. Soft Voting:

$$\hat p^S(1 \mid x) = \frac{0{,}6250 + 0{,}0000 + 0{,}0000}{3} = 0{,}2083$$

$$\hat p^S(0 \mid x) = 1 - 0{,}2083 = 0{,}7917$$

Nhãn theo Soft Voting là 0 (không hủy). Với Hard Voting, ba cây bỏ phiếu lần lượt cho lớp 1, 0, 0; tỷ lệ phiếu hủy là $\hat p^H(1 \mid x) = 1/3 = 0{,}3333$ và $\hat p^H(0 \mid x) = 2/3 = 0{,}6667$, nhãn theo Hard Voting là 0.

Hai cách cho cùng nhãn 0. Nhãn thật của đơn dòng 1010 là 0 (không hủy). Mô hình chạy tay dự đoán đúng.

**Hậu xử lý của mô hình đã chốt.** Ba cây chạy tay giữ nguyên xác suất thô $p_1 = 0{,}2083$; không áp hệ số hiệu chỉnh vào mô hình ba cây. Mô hình đã chốt là `CalibratedClassifierCV` (`method = "sigmoid"`) bọc `FrozenEstimator` của pipeline `prep` + `RandomForest` (100 cây, 144 đặc trưng, `min_samples_leaf = 7`, `class_weight = "balanced"`, `voting = "soft"`). Trong `src/finalize.py`, vì `class_weight = "balanced"` làm xác suất thô lệch so với tỷ lệ hủy thật, mô hình được hiệu chỉnh trên tập validation bằng `CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")`. Từ mô hình nạp được, lấy pipeline gốc qua `calibrated_classifiers_[0].estimator.estimator` (lớp bọc ngoài là `FrozenEstimator`). Hai hệ số lưu trong calibrator:

$$a = -1{,}051297, \qquad b = 0{,}534019$$

Với chính đơn dòng 1010, pipeline gốc của mô hình đã chốt (Random Forest 100 cây, 144 đặc trưng) cho xác suất thô của lớp hủy $p_\text{thô} = 0{,}3566$ (đây là $p_\text{thô}$ của mô hình đã chốt, không phải $p_1 = 0{,}2083$ của ba cây chạy tay). Kiểm tra mã nguồn `sklearn.calibration` (scikit-learn 1.10.0): với `predict_proba` và `method = "sigmoid"`, `_get_calibration_logits` gọi `_ensure_logits`, chặn xác suất vào $[\varepsilon, 1 - \varepsilon]$ rồi lấy logit $z = \ln\left(\frac{\tilde p}{1 - \tilde p}\right)$ trước khi đưa vào calibrator; vì vậy hệ số không áp trực tiếp lên xác suất thô. Với $0 < p_\text{thô} < 1$, phép chặn không đổi giá trị:

$$\tilde p = \mathrm{clip}(p_\text{thô}, \varepsilon, 1-\varepsilon) = 0{,}3566, \qquad z = \ln\left(\frac{0{,}3566}{1 - 0{,}3566}\right) = -0{,}5900$$

$$a z + b = (-1{,}051297)(-0{,}5900) + 0{,}534019 = 1{,}1543$$

$$p' = \sigma(-(az+b)) = \frac{1}{1 + \exp(1{,}1543)} = 0{,}2397$$

Xác suất sau hiệu chỉnh của lớp hủy là $p' = 0{,}2397$, lớp không hủy $p'_0 = 1 - p' = 0{,}7603$. Hai giá trị này khớp với `predict_proba` của mô hình đã chốt (khop đạt). Nếu áp công thức trực tiếp lên $p_\text{thô}$ mà không qua logit sẽ ra 0,4603, lệch khỏi mô hình đã chốt, nên bước lấy logit phải kiểm tra đúng theo mã nguồn.

Trong `models/final/xac_suat_huy__random_forest.json`, `risk_thresholds` có `low` = 0,2648 và `high` = 0,6457. Hàm `risk_level` của `src/revenue.py` gán mức Cao khi $p' \ge$ `high`, mức Thấp khi $p' \le$ `low`, còn lại là Trung bình. Vì $p' = 0{,}2397 \le 0{,}2648$, đơn dòng 1010 có mức rủi ro **Thấp**. Nếu so ngưỡng với xác suất thô 0,3566 (chưa hiệu chỉnh) thì đơn này rơi vào mức Trung bình, nên phép hiệu chỉnh làm đổi mức rủi ro; ứng dụng dùng xác suất đã hiệu chỉnh.

Khi chạy `RandomForest` của `src/train_random_forest.py` trên cùng 8 đơn và tham số (3 cây, `max_features = 0,33`, `criterion = entropy`, `max_depth = None`, `min_samples_split = 2`, `min_samples_leaf = 2`, `class_weight = balanced`, `voting = soft`, `random_state = 28`), `feature_`, `threshold_`, `value_`, `impurity_`, `n_node_samples_`, `children_left_`, `children_right_` của từng cây, tỷ lệ dòng khác nhau trong mỗi mẫu bootstrap, `predict_proba` (Soft Voting và Hard Voting), `feature_importances_` và lá của từng đơn đều trùng với kết quả tính tay; công thức Sigmoid Calibration theo logit ở trên cũng khớp `predict_proba` của mô hình đã chốt.
