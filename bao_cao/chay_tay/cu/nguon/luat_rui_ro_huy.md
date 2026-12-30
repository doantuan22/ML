### Xây dựng luật rủi ro hủy với Decision Tree

#### Mô tả dữ liệu đầu vào

Bài toán xây dựng cây luật phân loại đơn đặt phòng bị hủy (`is_canceled`: 1 là hủy, 0 là không hủy) và gắn hành động ứng phó cho từng lá. Dữ liệu chạy tay gồm 10 đơn thật rút từ tập train của `bookings_clean` (5 không hủy, 5 hủy, `random_state = 75`), qua One-hot Encoding và giữ 4 đặc trưng quan trọng nhất: `lead_time` ($x_1$), `total_of_special_requests` ($x_2$), `country_PRT` ($x_3$), `market_segment_Online TA` ($x_4$).

$$x_3 = \begin{cases} 1 & \text{nếu quốc gia là PRT} \\ 0 & \text{nếu khác} \end{cases} \qquad x_4 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}$$

Bảng: 10 đơn train và bốn đặc trưng sau tiền xử lý {#bang-ct-dt-du-lieu cot=1.0,1.6,1.6,2.4,1.3,1.1,1.0,1.0,0.8}
| Đơn | Dòng | Quốc gia | Phân khúc | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $y$ |
|---|---:|---|---|---:|---:|---:|---:|---:|
| D1 | 10216 | DEU | Direct | 6 | 1 | 0 | 0 | 1 |
| D2 | 13495 | ESP | Online TA | 245 | 2 | 0 | 1 | 1 |
| D3 | 22641 | PRT | Online TA | 14 | 1 | 1 | 1 | 0 |
| D4 | 27705 | PRT | Direct | 186 | 0 | 1 | 0 | 0 |
| D5 | 53632 | GBR | Online TA | 98 | 0 | 0 | 1 | 1 |
| D6 | 55135 | FRA | Online TA | 147 | 1 | 0 | 1 | 1 |
| D7 | 71649 | PRT | Groups | 297 | 0 | 1 | 0 | 1 |
| D8 | 94337 | GBR | Online TA | 4 | 1 | 0 | 1 | 0 |
| D9 | 101212 | JPN | Online TA | 13 | 1 | 0 | 1 | 0 |
| D10 | 118552 | AGO | Online TA | 2 | 1 | 0 | 1 | 0 |

**Tham số** (mô hình chốt → chạy tay): `criterion = gini`, `class_weight = None`, `min_samples_split = 2`; `max_depth`: 6 → 2; `min_samples_leaf`: 200 → 2. Các phép tính dùng số chưa làm tròn, hiển thị 4 chữ số thập phân.

#### Bước 1: Tính độ hỗn loạn Gini của nút gốc

$$Gini(S) = 1 - \sum_{c} p_c^2, \qquad p_c = \frac{\text{số đơn nhãn } c \text{ trong } S}{|S|}$$

Nút gốc (nút 0) có 10 đơn (5 không hủy, 5 hủy):

$$Gini(S_0) = 1 - \left(\frac{5}{10}\right)^2 - \left(\frac{5}{10}\right)^2 = 0{,}5000$$

#### Bước 2: Tính Gini Gain cho từng thuộc tính tại nút gốc

$$t = \frac{a + b}{2}, \qquad GG(S, A) = Gini(S) - \frac{|S_\text{trái}|}{|S|}\,Gini(S_\text{trái}) - \frac{|S_\text{phải}|}{|S|}\,Gini(S_\text{phải})$$

Xét `lead_time` tăng dần: D10 (2), D8 (4), D1 (6), D9 (13), D3 (14), D5 (98), D6 (147), D4 (186), D2 (245), D7 (297). Với `min_samples_leaf = 2`, điểm cắt giữa 14 và 98 cho trái 5 đơn (4/1), phải 5 đơn (1/4):

$$t = \frac{14 + 98}{2} = 56{,}0$$

$$Gini(S_\text{trái}) = 1 - \left(\frac{4}{5}\right)^2 - \left(\frac{1}{5}\right)^2 = 0{,}3200, \qquad Gini(S_\text{phải}) = 1 - \left(\frac{1}{5}\right)^2 - \left(\frac{4}{5}\right)^2 = 0{,}3200$$

$$GG(S_0;\ x_1 \le 56{,}0) = 0{,}5000 - \frac{5}{10} \times 0{,}3200 - \frac{5}{10} \times 0{,}3200 = 0{,}1800$$

Bảng: Mọi ngưỡng hợp lệ tại nút 0 {#bang-ct-dt-nut0 cot=4.6,2.2,1.6,1.5,1.4,1.5,1.4,1.6}
| Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: 0 / 1 | Gini trái | Phải: 0 / 1 | Gini phải | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| `lead_time` | 4 và 6 | 5,0 | 2 / 0 | 0,0000 | 3 / 5 | 0,4688 | 0,1250 |
| `lead_time` | 6 và 13 | 9,5 | 2 / 1 | 0,4444 | 3 / 4 | 0,4898 | 0,0238 |
| `lead_time` | 13 và 14 | 13,5 | 3 / 1 | 0,3750 | 2 / 4 | 0,4444 | 0,0833 |
| `lead_time` | **14 và 98** | **56,0** | 4 / 1 | 0,3200 | 1 / 4 | 0,3200 | **0,1800** |
| `lead_time` | 98 và 147 | 122,5 | 4 / 2 | 0,4444 | 1 / 3 | 0,3750 | 0,0833 |
| `lead_time` | 147 và 186 | 166,5 | 4 / 3 | 0,4898 | 1 / 2 | 0,4444 | 0,0238 |
| `lead_time` | 186 và 245 | 215,5 | 5 / 3 | 0,4688 | 0 / 2 | 0,0000 | 0,1250 |
| `total_of_special_requests` | 0 và 1 | 0,5 | 1 / 2 | 0,4444 | 4 / 3 | 0,4898 | 0,0238 |
| `country_PRT` | 0 và 1 | 0,5 | 3 / 4 | 0,4898 | 2 / 1 | 0,4444 | 0,0238 |
| `market_segment_Online TA` | 0 và 1 | 0,5 | 1 / 2 | 0,4444 | 4 / 3 | 0,4898 | 0,0238 |

#### Bước 3: Chọn phép chia tốt nhất và lặp lại cho nút con

Chọn `lead_time` $\le 56,0$ ($GG = 0,1800$): nút 1 (D1, D3, D8, D9, D10) và nút 2 (D2, D4, D5, D6, D7).

**Nút 1** (4 không hủy, 1 hủy):

$$Gini(S_1) = 1 - \left(\frac{4}{5}\right)^2 - \left(\frac{1}{5}\right)^2 = 0{,}3200$$

Bảng: Mọi ngưỡng hợp lệ tại nút 1 {#bang-ct-dt-nut1 cot=4.6,2.2,1.6,1.5,1.4,1.5,1.4,1.6}
| Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: 0 / 1 | Gini trái | Phải: 0 / 1 | Gini phải | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| `lead_time` | **4 và 6** | **5,0** | 2 / 0 | 0,0000 | 2 / 1 | 0,4444 | **0,0533** |
| `lead_time` | 6 và 13 | 9,5 | 2 / 1 | 0,4444 | 2 / 0 | 0,0000 | 0,0533 |

Chọn `lead_time` $\le 5,0$ → nút 3 (D8, D10) và nút 4 (D1, D3, D9):

$$GG(S_1;\ x_1 \le 5{,}0) = 0{,}3200 - \frac{2}{5} \times 0{,}0000 - \frac{3}{5} \times 0{,}4444 = 0{,}0533$$

**Nút 2** (1 không hủy, 4 hủy):

$$Gini(S_2) = 1 - \left(\frac{1}{5}\right)^2 - \left(\frac{4}{5}\right)^2 = 0{,}3200$$

Bảng: Mọi ngưỡng hợp lệ tại nút 2 {#bang-ct-dt-nut2 cot=4.6,2.2,1.6,1.5,1.4,1.5,1.4,1.6}
| Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: 0 / 1 | Gini trái | Phải: 0 / 1 | Gini phải | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| `lead_time` | 147 và 186 | 166,5 | 0 / 2 | 0,0000 | 1 / 2 | 0,4444 | 0,0533 |
| `lead_time` | 186 và 245 | 215,5 | 1 / 2 | 0,4444 | 0 / 2 | 0,0000 | 0,0533 |
| `total_of_special_requests` | 0 và 1 | 0,5 | 1 / 2 | 0,4444 | 0 / 2 | 0,0000 | 0,0533 |
| `country_PRT` | **0 và 1** | **0,5** | 0 / 3 | 0,0000 | 1 / 1 | 0,5000 | **0,1200** |
| `market_segment_Online TA` | 0 và 1 | 0,5 | 1 / 1 | 0,5000 | 0 / 3 | 0,0000 | 0,1200 |

Chọn `country_PRT` $\le 0,5$ → nút 5 (D2, D5, D6) và nút 6 (D4, D7):

$$GG(S_2;\ x_3 \le 0{,}5) = 0{,}3200 - \frac{3}{5} \times 0{,}0000 - \frac{2}{5} \times 0{,}5000 = 0{,}1200$$

Điều kiện dừng (lá): nút 3: Gini = 0, nút đã thuần khiết; nút 4: đã ở độ sâu 2 = `max_depth`; nút 5: Gini = 0, nút đã thuần khiết; nút 6: đã ở độ sâu 2 = `max_depth`.

#### Kết quả trung gian: cây thu được

Bảng: Các nút của cây chạy tay {#bang-ct-dt-cay cot=1,5,4.4,1.8,1.5,1.8}
| Nút | Điều kiện từ gốc | Đơn | 0 / 1 | Gini | $GG$ |
|:---:|---|---|:---:|---:|---:|
| 0 | Gốc | Cả 10 đơn | 5 / 5 | 0,5000 | 0,1800 |
| 1 | $x_1 \le 56{,}0$ | D1, D3, D8, D9, D10 | 4 / 1 | 0,3200 | 0,0533 |
| 2 | $x_1 > 56{,}0$ | D2, D4, D5, D6, D7 | 1 / 4 | 0,3200 | 0,1200 |
| 3 | $x_1 \le 56{,}0$; $x_1 \le 5{,}0$ | D8, D10 | 2 / 0 | 0,0000 | Lá |
| 4 | $x_1 \le 56{,}0$; $x_1 > 5{,}0$ | D1, D3, D9 | 2 / 1 | 0,4444 | Lá |
| 5 | $x_1 > 56{,}0$; $x_3 \le 0{,}5$ | D2, D5, D6 | 0 / 3 | 0,0000 | Lá |
| 6 | $x_1 > 56{,}0$; $x_3 > 0{,}5$ | D4, D7 | 1 / 1 | 0,5000 | Lá |

**Độ quan trọng thuộc tính:**

$$I_j = \sum_{S \text{ chia theo } j} \frac{|S|}{N}\,GG(S), \qquad \tilde{I}_j = \frac{I_j}{\sum_k I_k}$$

$$I_{1} = \frac{10}{10} \times 0{,}1800 + \frac{5}{10} \times 0{,}0533 = 0{,}2067, \qquad I_{3} = \frac{5}{10} \times 0{,}1200 = 0{,}0600$$

$$\tilde{I}_{1} = \frac{0{,}2067}{0{,}2667} = 0{,}7750,\qquad \tilde{I}_{3} = \frac{0{,}0600}{0{,}2667} = 0{,}2250$$

#### Bước 4: Dự đoán tại lá và gắn hành động

$$P(y = 1 \mid \text{lá}) = \frac{\text{số đơn hủy trong lá}}{\text{số đơn trong lá}}$$

Mức rủi ro: Cao ($\ge 80\%$), Thấp ($\le 7\%$), còn lại Trung bình.

Bảng: Tỷ lệ hủy, mức rủi ro và hành động của bốn lá {#bang-ct-dt-la cot=0.9,2.7,1.1,1.6,1.8,2.0,5.4}
| Lá | Tỷ lệ hủy | Nhãn | Nhóm | Không cọc | Rủi ro | Hành động |
|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 3 | $\frac{0}{2} = 0{,}0000$ | 0 | 0,00 | 1,00 | Thấp | Không cần hành động |
| 4 | $\frac{1}{3} = 0{,}3333$ | 0 | 0,00 | 1,00 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 5 | $\frac{3}{3} = 1{,}0000$ | 1 | 0,00 | 1,00 | Cao | Đề nghị yêu cầu đặt cọc |
| 6 | $\frac{1}{2} = 0{,}5000$ | 0 | 0,50 | 0,50 | Trung bình | Gửi email / SMS nhắc xác nhận |

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Mô hình đưa đơn mới đi từ nút gốc theo từng điều kiện rẽ nhánh cho tới khi rơi vào một lá; tỷ lệ hủy tại lá đó quyết định nhãn dự đoán, mức rủi ro và hành động đề xuất (mỗi đường đi từ gốc đến lá là một luật dễ đọc). Minh họa trên đơn validation dòng 29586 (`lead_time` = 123, yêu cầu = 1, `country` = NLD, `market_segment` = Online TA), $x = [123;\; 1;\; 0;\; 1]$: Nút 0: $x_1 = 123 > 56{,}0$ → nút 2; Nút 2: $x_3 = 0 \le 0{,}5$ → nút 5.

Kết quả tại lá 5: $P(y=1) = 1,0000$, nhãn dự đoán = 1, rủi ro Cao, hành động “Đề nghị yêu cầu đặt cọc” (nhãn thật: 0). Mọi kết quả khớp với `src/train_decision_tree.py` (mô hình chốt học trên 61.051 đơn, 96 đặc trưng).
