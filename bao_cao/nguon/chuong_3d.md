## Minh họa hoạt động của mô hình {#muc-minh-hoa}

Mục này thực hiện chạy tay (Manual Execution) sáu thuật toán của hệ thống trên các tập dữ liệu nhỏ giả định (4 đến 6 mẫu, 2 đến 3 đặc trưng) theo đúng công thức cài đặt trong `src/`. Mỗi thuật toán được trình bày nhất quán qua bốn phần: mô tả dữ liệu đầu vào, thực hiện lần lượt các bước, bảng kết quả trung gian tại từng bước, và giải thích cách tạo kết quả đầu ra trên một mẫu mới. Mọi phép tính đều đã được kiểm chứng lại bằng Python.

### Decision Tree: cây luật rủi ro

#### Mô tả dữ liệu đầu vào

Tập dữ liệu giả định gồm 6 đơn đặt phòng với 2 đặc trưng: `lead_time` (số ngày đặt trước) và `requests` (số yêu cầu đặc biệt). Nhãn mục tiêu `is_canceled` nhận giá trị `0` (không hủy) hoặc `1` (hủy). Tham số cấu hình: `criterion = gini`, `max_depth = 2`, `min_samples_split = 2`, `min_samples_leaf = 1`.

Bảng: Tập dữ liệu nhỏ minh họa Decision Tree {#bang-tay-dt-data cot=1.5,3,3,2.5}
| Đơn | `lead_time` | `requests` | `is_canceled` |
|---:|---:|---:|---:|
| 1 | 5 | 1 | 0 |
| 2 | 10 | 0 | 0 |
| 3 | 20 | 0 | 1 |
| 4 | 30 | 0 | 1 |
| 5 | 40 | 1 | 0 |
| 6 | 50 | 1 | 1 |

#### Thực hiện lần lượt các bước của mô hình

**Bước 1 — Tính độ bất thuần khiết Gini tại nút gốc (#0):** Nút gốc chứa toàn bộ 6 đơn với phân bố lớp $[3; 3]$ ($n = 6$, gồm 3 đơn `0` và 3 đơn `1`):

$$Gini(S_0) = 1 - \left(\frac{3}{6}\right)^2 - \left(\frac{3}{6}\right)^2 = 1 - 0{,}25 - 0{,}25 = 0{,}5000$$

**Bước 2 — Thử các ngưỡng chia và chọn phép chia tại nút gốc (#0):** Với từng thuộc tính, sắp xếp giá trị tăng dần và thử mọi ngưỡng trung điểm $t = (a + b)/2$ giữa hai giá trị liên tiếp. Độ giảm Gini được tính theo công thức:

$$Gain(S, t) = Gini(S) - \frac{n_\text{trái}}{n}\,Gini(S_\text{trái}) - \frac{n_\text{phải}}{n}\,Gini(S_\text{phải})$$

Ngưỡng `lead_time` $\le 15{,}0$ đạt $Gain = 0{,}2500$ cao nhất (xem @bang-tay-dt-split0), nên nút #0 được chia thành nút con trái #1 (Đơn 1, 2) và nút con phải #2 (Đơn 3, 4, 5, 6).

**Bước 3 — Xử lý hai nút ở độ sâu 1:** Nút trái #1 có phân bố $[2; 0]$ nên $Gini = 0 \le 10^{-12}$, dừng thành **Lá #1** (nhãn `0`, tỷ lệ hủy $0\%$). Nút phải #2 có phân bố $[1; 3]$, tính $Gini(S_2) = 1 - (1/4)^2 - (3/4)^2 = 0{,}3750$. Thử tiếp các ngưỡng trên 4 đơn còn lại, phép chia `lead_time` $\le 35{,}0$ đạt $Gain = 0{,}1250$ cao nhất (bằng `requests` $\le 0{,}5$, thuật toán giữ ứng viên đứng trước theo quy tắc chỉ thay thế khi vượt hơn $10^{-12}$).

**Bước 4 — Tạo các lá ở độ sâu 2:** Nút #3 (Đơn 3, 4; $[0; 2]$) thuần nhất nên thành **Lá #3** (nhãn `1`, tỷ lệ hủy $100\%$). Nút #4 (Đơn 5, 6; $[1; 1]$) chạm giới hạn `max_depth = 2` nên dừng thành **Lá #4** (tỷ lệ hủy $50\%$, hai lớp bằng nhau nên cây chọn nhãn đứng trước là `0`).

#### Kết quả trung gian tại từng bước

Bảng: Kết quả thử các ngưỡng chia tại nút gốc #0 và nút #2 {#bang-tay-dt-split0 cot=2,3.5,2.5,2.5,2}
| Nút | Phép chia ($x \le t$) | Nút trái $[0; 1]$ ($Gini$) | Nút phải $[0; 1]$ ($Gini$) | $Gain$ |
|---|---|---|---|---:|
| #0 | `lead_time` $\le 7{,}5$ | $[1; 0]$ ($0{,}0000$) | $[2; 3]$ ($0{,}4800$) | 0,1000 |
| #0 | **`lead_time` $\le 15{,}0$** | **$[2; 0]$ ($0{,}0000$)** | **$[1; 3]$ ($0{,}3750$)** | **0,2500** |
| #0 | `lead_time` $\le 25{,}0$ | $[2; 1]$ ($0{,}4444$) | $[1; 2]$ ($0{,}4444$) | 0,0556 |
| #0 | `lead_time` $\le 35{,}0$ | $[2; 2]$ ($0{,}5000$) | $[1; 1]$ ($0{,}5000$) | 0,0000 |
| #0 | `lead_time` $\le 45{,}0$ | $[3; 2]$ ($0{,}4800$) | $[0; 1]$ ($0{,}0000$) | 0,1000 |
| #0 | `requests` $\le 0{,}5$ | $[1; 2]$ ($0{,}4444$) | $[2; 1]$ ($0{,}4444$) | 0,0556 |
| #2 | `lead_time` $\le 25{,}0$ | $[0; 1]$ ($0{,}0000$) | $[1; 2]$ ($0{,}4444$) | 0,0417 |
| #2 | **`lead_time` $\le 35{,}0$** | **$[0; 2]$ ($0{,}0000$)** | **$[1; 1]$ ($0{,}5000$)** | **0,1250** |
| #2 | `lead_time` $\le 45{,}0$ | $[1; 2]$ ($0{,}4444$) | $[0; 1]$ ($0{,}0000$) | 0,0417 |
| #2 | `requests` $\le 0{,}5$ | $[0; 2]$ ($0{,}0000$) | $[1; 1]$ ($0{,}5000$) | 0,1250 |

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Xét đơn mới có `lead_time` = 42, `requests` = 1. Tại nút #0, vì $42 > 15{,}0$ nên đơn đi sang nhánh phải tới nút #2. Tại nút #2, vì $42 > 35{,}0$ nên đơn đi sang nhánh phải tới **Lá #4**. Cây trả về nhãn `0` (không hủy) do quy tắc chọn lớp đứng trước khi hòa, nhưng bảng hành động đọc tỷ lệ hủy tại lá ($1/2 = 50\%$) để xếp đơn vào mức rủi ro **Trung bình**.

---

### Random Forest: mô hình xác suất hủy và thời điểm hủy

#### Mô tả dữ liệu đầu vào

Tập dữ liệu giả định gồm 4 đơn đặt phòng (A, B, C, D) với 3 đặc trưng (`lead_time`, `adr`, `requests`) và nhãn `is_canceled` $\in \{0, 1\}$. Rừng gồm $B = 3$ cây; mỗi cây lấy mẫu Bootstrap 4 dòng có hoàn lại và dùng trọng số cân bằng $w_c = M / (K \cdot m_c)$ ($M = 4$, $K = 2$). Tại mỗi nút, cây chỉ xét ngẫu nhiên $m = \max(1, \lfloor 0{,}33 \times 3 \rfloor) = 1$ đặc trưng.

Bảng: Tập dữ liệu nhỏ và ba mẫu Bootstrap minh họa Random Forest {#bang-tay-rf-data cot=1.5,2.5,2,2,2,5}
| Đơn | `lead_time` | `adr` | `requests` | Nhãn | Mẫu Bootstrap và trọng số lớp |
|---|---:|---:|---:|---:|---|
| A | 5 | 80 | 1 | 0 | Cây 1: $[A, B, C, C]$ ($m_0=2, m_1=2 \Rightarrow w_0=1, w_1=1$) |
| B | 12 | 110 | 1 | 0 | Cây 2: $[A, C, D, D]$ ($m_0=1, m_1=3 \Rightarrow w_0=2, w_1=2/3$) |
| C | 45 | 150 | 0 | 1 | Cây 3: $[B, B, C, D]$ ($m_0=2, m_1=2 \Rightarrow w_0=1, w_1=1$) |
| D | 60 | 200 | 0 | 1 | |

#### Thực hiện lần lượt các bước của mô hình

**Bước 1 — Dựng 3 cây độc lập trên từng mẫu Bootstrap:** Mỗi cây chọn ngưỡng chia tốt nhất trên đặc trưng được cấp:
- **Cây 1** (xét `lead_time`): chia `lead_time` $\le 28{,}5 \to$ lá trái $[2; 0]$ (nhãn `0`), lá phải $[0; 2]$ (nhãn `1`).
- **Cây 2** (xét `adr`): chia `adr` $\le 115{,}0 \to$ lá trái $[1; 0]$ (nhãn `0`), lá phải $[0; 3]$ (nhãn `1`).
- **Cây 3** (xét `requests`): chia `requests` $\le 0{,}5 \to$ lá trái $[0; 2]$ (nhãn `1`), lá phải $[2; 0]$ (nhãn `0`).

**Bước 2 — Gộp phiếu theo Hard Voting (`xac_suat_huy`) và Sigmoid Calibration:** Với đơn mới $x_\text{mới} = (\text{lead\_time}=35, \text{adr}=130, \text{requests}=1)$, Cây 1 bỏ phiếu `1`, Cây 2 bỏ phiếu `1`, Cây 3 bỏ phiếu `0`. Xác suất thô của lớp hủy là $r = (1 + 1 + 0)/3 = 0{,}666667$. Áp dụng Sigmoid Calibration với hệ số thật của mô hình chốt dự án ($a = -0{,}8786622910$, $b = 0{,}6384653208$):

$$z = \ln\left(\frac{r}{1-r}\right) = \ln\left(\frac{0{,}666667}{0{,}333333}\right) = 0{,}693147$$

$$p = \frac{1}{1 + \exp(a \cdot z + b)} = \frac{1}{1 + \exp(-0{,}878662 \times 0{,}693147 + 0{,}638465)} = 0{,}492645$$

**Bước 3 — Gộp xác suất theo Soft Voting (`thoi_diem_huy`):** Với bài toán 3 lớp (Sát ngày, Sớm, Vừa), mỗi cây giữ cả phân phối xác suất tại lá. Giả sử 3 cây trả về $[0{,}10; 0{,}60; 0{,}30]$, $[0{,}20; 0{,}20; 0{,}60]$ và $[0{,}15; 0{,}40; 0{,}45]$. Trung bình cộng 3 cây cho xác suất thô $r = [0{,}15; 0{,}40; 0{,}45]$, sau đó hiệu chỉnh từng lớp bằng công thức Sigmoid Calibration với bộ $(a_c, b_c)$ của mô hình chốt rồi chia cho tổng $\sum u_c$ để chuẩn hóa về phân phối xác suất.

#### Kết quả trung gian tại từng bước

Bảng: Kết quả trung gian của Hard Voting và Soft Voting trên đơn mới {#bang-tay-rf-soft cot=3,2,2,2.5,2.5}
| Mô hình / Lớp | Xác suất thô $r$ | Giá trị $z$ | Sigmoid $u$ | Chuẩn hóa $q$ |
|---|---:|---:|---:|---:|
| `xac_suat_huy` (Hủy) | 0,666667 | 0,693147 | 0,492645 | — |
| `thoi_diem_huy` — Sát ngày | 0,150000 | −1,734601 | 0,077749 | 0,074890 |
| `thoi_diem_huy` — Sớm | 0,400000 | −0,405465 | 0,523220 | **0,503980** |
| `thoi_diem_huy` — Vừa | **0,450000** | −0,200671 | 0,437207 | 0,421130 |

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Ở bài toán xác suất hủy, xác suất sau hiệu chỉnh $p = 0{,}492645$ nằm giữa hai ngưỡng thật của dự án ($0{,}255667$ và $0{,}653759$), nên đơn được gán mức rủi ro **Trung bình**. Ở bài toán thời điểm hủy, mô hình giữ nhãn theo xác suất thô lớn nhất là **Vừa** ($0{,}45$), dù sau hiệu chỉnh lớp Sớm cao hơn ($0{,}503980$); còn xác suất $q_\text{Sát ngày} = 0{,}074890$ được giữ lại để nhân với $p$ và giá trị đơn khi ước tính tiền có thể mất.

---

### Ridge Regression: mô hình dự báo số phòng có khách

#### Mô tả dữ liệu đầu vào

Tập dữ liệu giả định gồm 4 đêm lưu trú với 2 đặc trưng: $x_1 = \text{otb}_7$ (số phòng đang giữ trước 7 ngày) và $x_2 = \text{exp\_cancel}_7$ (số hủy dự kiến); nhãn $y$ là số phòng thực tế có khách. Tham số huấn luyện: `batch_size = 2` (2 mini-batch mỗi epoch), $\eta = 0{,}1$, `momentum` $= 0{,}9$, hệ số phạt L2 $\alpha = 0{,}1$.

Bảng: Tập dữ liệu nhỏ và giá trị chuẩn hóa cho Ridge Regression {#bang-tay-ridge-data cot=1.5,2.5,2.5,2.5,2.5,2.5,2.5}
| Đêm | $x_1$ | $x_2$ | $y$ | $x'_1$ | $x'_2$ | $y'$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100 | 8 | 95 | −1,341641 | −1,162476 | −1,274946 |
| 2 | 120 | 15 | 108 | −0,447214 | 0,464991 | −0,611974 |
| 3 | 140 | 10 | 132 | 0,447214 | −0,697486 | 0,611974 |
| 4 | 160 | 19 | 145 | 1,341641 | 1,394972 | 1,274946 |

#### Thực hiện lần lượt các bước của mô hình

**Bước 1 — Chuẩn hóa và khởi tạo:** Tính trên 4 đêm được $\mu_X = [130; 13]$, $\sigma_X = [22{,}360680; 4{,}301163]$, $\mu_y = 120{,}0$, $\sigma_y = 19{,}608672$. Biến đổi $x' = (x - \mu_X)/\sigma_X$ và $y' = (y - \mu_y)/\sigma_y$. Khởi tạo $w^{(0)} = [0; 0]^T$, $b^{(0)} = 0$, $v_w^{(0)} = [0; 0]^T$, $v_b^{(0)} = 0$.

**Bước 2 — Chạy Mini-batch 1 (Đêm 1, Đêm 2; $m_b = 2$):**
- Dự đoán và sai số: $\hat{y}' = X'_1 w^{(0)} + b^{(0)} = [0; 0]^T$, $e = \hat{y}' - y' = [1{,}274946; 0{,}611974]^T$, $\mathrm{MSE}_1 = \frac{1}{2}(1{,}274946^2 + 0{,}611974^2) = 1{,}000000$.
- Gradient có phạt L2: $g_w = \frac{1}{2}X_1'^T e + \alpha w^{(0)} = [-0{,}992101; -0{,}598766]^T$, $g_b = \frac{1}{2}\sum e_i = 0{,}943460$.
- Cập nhật Momentum: $v_w^{(1)} = 0{,}9 v_w^{(0)} - 0{,}1 g_w = [0{,}099210; 0{,}059877]^T$, $v_b^{(1)} = -0{,}094346$; suy ra $w^{(1)} = w^{(0)} + v_w^{(1)}$, $b^{(1)} = b^{(0)} + v_b^{(1)}$.

**Bước 3 — Chạy Mini-batch 2 (Đêm 3, Đêm 4; $m_b = 2$):** Tính $\hat{y}' = X'_2 w^{(1)} + b^{(1)}$, sai số $e$, gradient $g_w = \frac{1}{2}X_2'^T e + 0{,}1 w^{(1)}$, $g_b$, rồi cộng dồn vận tốc Momentum $v^{(2)} = 0{,}9 v^{(1)} - 0{,}1 g$ để cập nhật $w^{(2)}, b^{(2)}$.

**Bước 4 — Đánh giá hàm mục tiêu và quy đổi đơn vị phòng:** Kết thúc Epoch 1, hàm mục tiêu toàn tập là $J = \frac{1}{2}\mathrm{MSE} + \frac{\alpha}{2}\|w\|_2^2 = 0{,}211190$. Quy đổi hệ số về đơn vị gốc:

$$w_\text{gốc} = \sigma_y w^{(2)} = [5{,}501519;\; 3{,}314292]^T, \qquad b_\text{gốc} = \sigma_y b^{(2)} + \mu_y = 118{,}305054$$

#### Kết quả trung gian tại từng bước

Bảng: Kết quả trung gian của Epoch 1 — Ridge Regression {#bang-tay-ridge-steps cot=2,2,2.5,2.5,2.5,2}
| Bước | $\mathrm{MSE}_\text{batch}$ | $g_w$ | $g_b$ | $w$ sau cập nhật | $b$ sau cập nhật |
|---|---:|---|---:|---|---:|
| Khởi tạo | — | — | — | $[0{,}000000;\; 0{,}000000]$ | 0,000000 |
| Mini-batch 1 | 1,000000 | $[-0{,}992101;\; -0{,}598766]$ | 0,943460 | $[0{,}099210;\; 0{,}059877]$ | −0,094346 |
| Mini-batch 2 | 0,911922 | $[-0{,}920663;\; -0{,}552562]$ | −0,928188 | $[0{,}280566;\; 0{,}169022]$ | −0,086439 |

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Với đêm mới $x_\text{mới} = (150; 12)$, mô hình chuẩn hóa theo thống kê tập train được $x'_\text{mới} = [0{,}894427;\; -0{,}232495]$, rồi tính:

$$\hat{y} = 5{,}501519 \times 0{,}894427 + 3{,}314292 \times (-0{,}232495) + 118{,}305054 = 122{,}455205\text{ phòng}$$

Nếu sức chứa là 140 phòng và biên an toàn là 10 phòng, số đơn có thể nhận thêm là $\max(0, \lfloor 140 - 122{,}455205 - 10 \rfloor) = 7$ phòng.

---

### Logistic Regression: mô hình đánh giá khẩn

#### Mô tả dữ liệu đầu vào

Tập dữ liệu giả định gồm 4 câu đánh giá đã biểu diễn bằng 2 đặc trưng TF-IDF là `dirty` ($x_1$) và `great` ($x_2$), cùng nhãn `urgent` $\in \{0, 1\}$. Tham số: `batch_size = 2`, $\eta = 0{,}5$, `momentum` $= 0{,}9$, $\alpha = 0{,}01$ (L2).

Bảng: Tập dữ liệu nhỏ minh họa Logistic Regression {#bang-tay-logistic-data cot=2,3,3,2}
| Đánh giá | `dirty` ($x_1$) | `great` ($x_2$) | `urgent` ($y$) |
|---:|---:|---:|---:|
| 1 | 1,0 | 0,0 | 1 |
| 2 | 0,8 | 0,6 | 1 |
| 3 | 0,0 | 1,0 | 0 |
| 4 | 0,4 | 0,9 | 0 |

#### Thực hiện lần lượt các bước của mô hình

**Bước 1 — Khởi tạo và Mini-batch 1 (Mẫu 1, Mẫu 2; $m_b = 2$):** Khởi tạo $w^{(0)} = [0; 0]^T$, $b^{(0)} = 0$, $v_w^{(0)} = [0; 0]^T$, $v_b^{(0)} = 0$.
- Tính điểm tuyến tính $z = X_1 w^{(0)} + b^{(0)} = [0; 0]^T$ và xác suất Sigmoid $\hat{p} = \frac{1}{1+e^{-z}} = [0{,}5; 0{,}5]^T$.
- Tính mất mát Binary Cross-entropy: $\mathrm{BCE}_1 = -\frac{1}{2}[\ln(0{,}5) + \ln(0{,}5)] = 0{,}693147$.
- Sai số $e = \hat{p} - y = [-0{,}5; -0{,}5]^T$; gradient $g_w = \frac{1}{2}X_1^T e + \alpha w^{(0)} = [-0{,}45; -0{,}15]^T$, $g_b = -0{,}5$.
- Cập nhật Momentum: $v_w^{(1)} = -0{,}5 g_w = [0{,}225; 0{,}075]^T$, $v_b^{(1)} = 0{,}25$; suy ra $w^{(1)} = [0{,}225; 0{,}075]^T$, $b^{(1)} = 0{,}25$.

**Bước 2 — Mini-batch 2 (Mẫu 3, Mẫu 4; $m_b = 2$):** Tính $z = [0{,}325; 0{,}4075]^T$, qua Sigmoid được $\hat{p} = [0{,}580542; 0{,}600488]^T$, $\mathrm{BCE}_2 = 0{,}893152$. Tính $e = \hat{p} - y$, $g_w = \frac{1}{2}X_2^T e + 0{,}01 w^{(1)}$, $g_b$, rồi cập nhật Momentum $v^{(2)} = 0{,}9 v^{(1)} - 0{,}5 g$ để ra $w^{(2)}, b^{(2)}$.

**Bước 3 — Đánh giá cuối Epoch 1:** Trên cả 4 mẫu, $\mathrm{BCE} = 0{,}621849$ và hàm mục tiêu $J = \mathrm{BCE} + \frac{\alpha}{2}\|w\|_2^2 = 0{,}622615$. Từ khóa `dirty` nhận trọng số dương ($+0{,}366326$) còn `great` nhận trọng số âm ($-0{,}138120$).

#### Kết quả trung gian tại từng bước

Bảng: Kết quả trung gian của Epoch 1 — Logistic Regression {#bang-tay-logistic-steps cot=2,2,2.5,2.5,2.5,2}
| Bước | $\mathrm{BCE}_\text{batch}$ | $g_w$ | $g_b$ | $w$ sau cập nhật | $b$ sau cập nhật |
|---|---:|---|---:|---|---:|
| Khởi tạo | — | — | — | $[0{,}000000;\; 0{,}000000]$ | 0,000000 |
| Mini-batch 1 | 0,693147 | $[-0{,}450000;\; -0{,}150000]$ | −0,500000 | $[0{,}225000;\; 0{,}075000]$ | 0,250000 |
| Mini-batch 2 | 0,893152 | $[0{,}122348;\; 0{,}561241]$ | 0,590515 | $[0{,}366326;\; -0{,}138120]$ | 0,179742 |

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Với đánh giá mới có TF-IDF $x_\text{mới} = [0{,}7; 0{,}7]$, mô hình tính tổ hợp tuyến tính rồi đưa qua hàm Sigmoid:

$$z = 0{,}366326 \times 0{,}7 + (-0{,}138120) \times 0{,}7 + 0{,}179742 = 0{,}339486 \implies \hat{p} = \frac{1}{1 + e^{-0{,}339486}} = 0{,}584066$$

Vì $\hat{p} = 0{,}584066$ vượt ngưỡng phân loại ($0{,}5$, hoặc ngưỡng $0{,}201584$ của dự án), mô hình gắn cờ đây là đánh giá **Khẩn**.

---

### Softmax Regression: mô hình cảm xúc

#### Mô tả dữ liệu đầu vào

Tập dữ liệu giả định gồm 4 đánh giá với 2 đặc trưng TF-IDF là `great` ($x_1$) và `dirty` ($x_2$), phân vào 3 lớp: `Tich_cuc` (cột 0), `Tieu_cuc` (cột 1) và `Trung_lap` (cột 2). Trọng số cân bằng lớp $s_c = M / (K \cdot m_c)$ với $M = 4, K = 3$ và số mẫu $[2, 1, 1]$ cho $s_\text{Tích cực} = 2/3$, $s_\text{Tiêu cực} = 4/3$, $s_\text{Trung lập} = 4/3$. Tham số: `batch_size = 2`, $\eta = 0{,}5$, `momentum` $= 0{,}9$, $\alpha = 0{,}01$.

Bảng: Tập dữ liệu nhỏ minh họa Softmax Regression {#bang-tay-softmax-data cot=1.5,2.5,2.5,3,2.5,2}
| Mẫu | `great` ($x_1$) | `dirty` ($x_2$) | Nhãn One-hot $Y$ | Trọng số $s$ | Batch |
|---:|---:|---:|---|---:|---:|
| 1 | 0,9 | 0,1 | $[1;\; 0;\; 0]$ (`Tich_cuc`) | 2/3 | 1 |
| 2 | 0,8 | 0,2 | $[1;\; 0;\; 0]$ (`Tich_cuc`) | 2/3 | 2 |
| 3 | 0,1 | 0,9 | $[0;\; 1;\; 0]$ (`Tieu_cuc`) | 4/3 | 1 |
| 4 | 0,5 | 0,5 | $[0;\; 0;\; 1]$ (`Trung_lap`) | 4/3 | 2 |

#### Thực hiện lần lượt các bước của mô hình

**Bước 1 — Khởi tạo và Mini-batch 1 (Mẫu 1, Mẫu 3; $m = 2/3 + 4/3 = 2$):** Khởi tạo $W^{(0)} = 0_{2\times 3}$, $b^{(0)} = [0; 0; 0]$, $V_W^{(0)} = 0$, $v_b^{(0)} = 0$.
- Điểm $Z = X_1 W^{(0)} + b^{(0)} = 0_{2\times 3} \Rightarrow$ xác suất Softmax đều $P_{ik} = e^0 / (e^0 + e^0 + e^0) = 1/3$.
- Cross-entropy có trọng số: $\mathrm{CE}_1 = -\frac{1}{2}[(2/3)\ln(1/3) + (4/3)\ln(1/3)] = \ln 3 = 1{,}098612$.
- Sai số có trọng số $E_i = s_i(P_i - Y_i)$, gradient $G_W = \frac{1}{2}X_1^T E + \alpha W^{(0)}$ và $G_b = \frac{1}{2}(E_1 + E_2) = [0;\; -1/3;\; 1/3]$.
- Cập nhật Momentum cho $W^{(1)}$ và $b^{(1)} = [0{,}000000;\; 0{,}166667;\; -0{,}166667]$.

**Bước 2 — Mini-batch 2 (Mẫu 2, Mẫu 4; $m = 2$):** Tính $Z = X_2 W^{(1)} + b^{(1)}$, áp dụng Softmax $P_{ik} = e^{Z_{ik}} / \sum_j e^{Z_{ij}}$ được $\mathrm{CE}_2 = 1{,}266309$. Tính $E, G_W, G_b$ và cập nhật Momentum $V_W^{(2)} = 0{,}9 V_W^{(1)} - 0{,}5 G_W$ để thu được $W^{(2)}, b^{(2)}$.

**Bước 3 — Đánh giá cuối Epoch 1:** Trên cả 4 mẫu, $\mathrm{CE} = 1{,}006451$ và hàm mục tiêu $J = \mathrm{CE} + \frac{\alpha}{2}\|W\|_F^2 = 1{,}007455$.

#### Kết quả trung gian tại từng bước

Bảng: Kết quả trung gian của Epoch 1 — Softmax Regression {#bang-tay-softmax-steps cot=2,2,4.5,4.5}
| Bước | $\mathrm{CE}_\text{batch}$ | Ma trận $W$ (hàng `great`, `dirty`) | Vector chặn $b$ |
|---|---:|---|---|
| Khởi tạo | — | $\begin{bmatrix}0 & 0 & 0 \\ 0 & 0 & 0\end{bmatrix}$ | $[0;\; 0;\; 0]$ |
| Mini-batch 1 | 1,098612 | $\begin{bmatrix}0{,}088889 & -0{,}027778 & -0{,}061111 \\ -0{,}088889 & 0{,}194444 & -0{,}105556\end{bmatrix}$ | $[0{,}000000;\; 0{,}166667;\; -0{,}166667]$ |
| Mini-batch 2 | 1,266309 | $\begin{bmatrix}0{,}201179 & -0{,}175104 & -0{,}026075 \\ -0{,}201073 & 0{,}285452 & -0{,}084380\end{bmatrix}$ | $[0{,}000107;\; 0{,}111181;\; -0{,}111288]$ |

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Với đánh giá mới $x_\text{mới} = [0{,}6; 0{,}4]$, mô hình tính điểm $z = x_\text{mới} W^{(2)} + b^{(2)} = [0{,}040385;\; 0{,}120299;\; -0{,}160684]$, sau đó tính hàm Softmax với tổng $S = e^{0{,}040385} + e^{0{,}120299} + e^{-0{,}160684} = 3{,}020776$:

$$P = \left[\frac{e^{0{,}040385}}{S};\; \frac{e^{0{,}120299}}{S};\; \frac{e^{-0{,}160684}}{S}\right] = [0{,}344703;\; \mathbf{0{,}373380};\; 0{,}281917]$$

Lớp có xác suất lớn nhất là `Tieu_cuc` ($0{,}373380$), nên mô hình gán nhãn **Tiêu cực**.

---

### Lasso Regression: mô hình số sao

#### Mô tả dữ liệu đầu vào

Tập dữ liệu giả định gồm 4 đánh giá với 3 đặc trưng: hai trọng số TF-IDF (`great`, `noisy`) và một thống kê từ điển (`ty_le_khen`); nhãn $y$ là số sao nguyên từ 1 đến 5. Tham số: `batch_size = 2`, $\eta = 0{,}2$, `momentum` $= 0{,}9$, $\alpha = 0{,}1 \Rightarrow$ ngưỡng Soft-thresholding $\tau = \eta\alpha = 0{,}02$.

Bảng: Tập dữ liệu nhỏ minh họa Lasso Regression {#bang-tay-lasso-data cot=1.5,2.5,2.5,2.5,2.5,2.5}
| Mẫu | `great` ($x_1$) | `noisy` ($x_2$) | `ty_le_khen` ($x_3$) | Số sao $y$ | Nhãn chuẩn hóa $y'$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 0,9 | 0,0 | 0,8 | 5 | 1,264911 |
| 2 | 0,6 | 0,2 | 0,5 | 4 | 0,632456 |
| 3 | 0,2 | 0,7 | 0,2 | 2 | −0,632456 |
| 4 | 0,0 | 0,9 | 0,0 | 1 | −1,264911 |

#### Thực hiện lần lượt các bước của mô hình

**Bước 1 — Chuẩn hóa nhãn và khởi tạo:** Với $\mu_y = 3{,}0$ và $\sigma_y = 1{,}581139$, chuẩn hóa $y' = (y - \mu_y)/\sigma_y$. Khởi tạo $w^{(0)} = [0; 0; 0]^T$, $b^{(0)} = 0$, $v_w^{(0)} = [0; 0; 0]^T$, $v_b^{(0)} = 0$.

**Bước 2 — Mini-batch 1 (Mẫu 1, Mẫu 2; $m_b = 2$):**
- Dự đoán $\hat{y}' = [0; 0]^T$, sai số $e = [-1{,}264911; -0{,}632456]^T$, $\mathrm{MSE}_1 = 1{,}000000$.
- Gradient phần MSE (chưa cộng L1): $g_w = \frac{1}{2}X_1^T e = [-0{,}758947; -0{,}063246; -0{,}664078]^T$, $g_b = -0{,}948683$.
- Cập nhật Momentum tạm thời: $w_\text{tạm} = [0{,}151789;\; 0{,}012649;\; 0{,}132816]^T$, $b^{(1)} = 0{,}189737$.
- Áp dụng **Soft-thresholding** $w_j^{(1)} = \mathrm{sign}(w_{\text{tạm}, j})\max(|w_{\text{tạm}, j}| - 0{,}02, 0)$: hệ số `noisy` có $|0{,}012649| \le 0{,}02$ nên **bị đưa về đúng $0$**, hai hệ số còn lại co về $0$ một lượng $0{,}02$, thu được $w^{(1)} = [0{,}131789;\; \mathbf{0{,}000000};\; 0{,}112816]^T$.

**Bước 3 — Mini-batch 2 (Mẫu 3, Mẫu 4; $m_b = 2$):** Tính $\hat{y}' = X_2 w^{(1)} + b^{(1)}$, sai số $e$, gradient $g_w, g_b$, cập nhật Momentum ra $w_\text{tạm} = [0{,}250977;\; -0{,}180512;\; 0{,}214927]^T$, rồi qua Soft-thresholding ($\tau = 0{,}02$) được $w^{(2)} = [0{,}230977;\; -0{,}160512;\; 0{,}194927]^T$ và $b^{(2)} = 0{,}127924$.

**Bước 4 — Đánh giá cuối Epoch 1 và đổi về đơn vị sao:** Trên cả 4 mẫu, $\mathrm{MSE} = 0{,}696040$ và $J = \frac{1}{2}\mathrm{MSE} + \alpha\|w\|_1 = 0{,}406661$. Quy đổi về đơn vị gốc:

$$w_\text{gốc} = \sigma_y w^{(2)} = [0{,}365207;\; -0{,}253792;\; 0{,}308207]^T, \qquad b_\text{gốc} = \sigma_y b^{(2)} + \mu_y = 3{,}202265$$

#### Kết quả trung gian tại từng bước

Bảng: Kết quả trung gian của Epoch 1 — Lasso Regression {#bang-tay-lasso-steps cot=2,1.8,3.2,3.2,1.8}
| Bước | $\mathrm{MSE}_\text{batch}$ | $w_\text{tạm}$ (trước ngưỡng) | $w$ sau Soft-thresholding | $b$ |
|---|---:|---|---|---:|
| Khởi tạo | — | — | $[0{,}000000;\; 0{,}000000;\; 0{,}000000]$ | 0,000000 |
| Mini-batch 1 | 1,000000 | $[0{,}151789;\; 0{,}012649;\; 0{,}132816]$ | $[0{,}131789;\; \mathbf{0{,}000000};\; 0{,}112816]$ | 0,189737 |
| Mini-batch 2 | 1,437419 | $[0{,}250977;\; -0{,}180512;\; 0{,}214927]$ | $[0{,}230977;\; -0{,}160512;\; 0{,}194927]$ | 0,127924 |

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Với đánh giá mới $x_\text{mới} = [0{,}8; 0{,}1; 0{,}6]$, mô hình tính tích vô hướng với $w_\text{gốc}$ và cộng $b_\text{gốc}$:

$$\hat{y} = 0{,}365207 \times 0{,}8 + (-0{,}253792) \times 0{,}1 + 0{,}308207 \times 0{,}6 + 3{,}202265 = 3{,}653976\text{ sao}$$

Giá trị nằm trong đoạn $[1; 5]$ nên bước giới hạn giữ nguyên, trả về kết quả dự đoán **3,65 sao**.
