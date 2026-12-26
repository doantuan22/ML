## 3.3. Minh họa hoạt động của mô hình

Mục này minh họa từng bước cơ chế tính toán thủ công (chạy tay) của 7 thuật toán cốt lõi và toàn bộ hai luồng suy diễn của hệ thống trên dữ liệu thật của dự án (trừ mục 3.3.5 dùng 4 đánh giá ngắn tự đặt để đủ gọn cho phép tính tay). Mọi công thức, thứ tự bước và quy tắc hậu xử lý bám sát mã nguồn trong `src/train_*.py`, `src/features.py`, `src/actions.py`, `src/revenue.py` và cấu hình mô hình đã chốt trong `models/final/`. Các con số trong văn bản được trình bày làm tròn đến 4 chữ số thập phân (riêng tiền tệ làm tròn 2 chữ số, xác suất trong một số công thức giữ thêm chữ số để khớp phép tính trung gian); nếu phép tính lại từ số đã làm tròn gây lệch nhẹ ở chữ số cuối sẽ được ghi chú rõ.

---

### 3.3.1. Cây quyết định (Decision Tree) trên 8 đơn đặt phòng thật

Ví dụ này minh họa thuật toán xây dựng cây phân loại nhị phân (`src/train_decision_tree.py`) trên một tập con nhỏ trích từ dữ liệu thật trước khi áp dụng cho bài toán `luat_rui_ro_huy` trên toàn bộ tập huấn luyện.

#### Dữ liệu vào

Lấy 8 đơn đặt phòng thật từ tập huấn luyện (`train`), giữ 3 đặc trưng số đầu vào gồm số ngày đặt trước (`lead_time`), số yêu cầu đặc biệt (`total_of_special_requests`), tổng số đêm lưu trú (`total_nights`) và nhãn mục tiêu `is_canceled` (`1`: hủy, `0`: không hủy). Để minh họa cây phân chia trọn vẹn đến nút thuần khiết trên 8 mẫu, cây minh họa dùng `criterion = "gini"`, `min_samples_leaf = 1`, `max_features = None`.

| Thứ tự | Chỉ số dòng gốc | `lead_time` | `total_of_special_requests` | `total_nights` | `is_canceled` |
|---:|---:|---:|---:|---:|---:|
| 0 | 51558 | 23 | 0 | 2 | 1 |
| 1 | 11207 | 37 | 0 | 2 | 1 |
| 2 | 61300 | 96 | 1 | 4 | 1 |
| 3 | 3461 | 33 | 2 | 3 | 1 |
| 4 | 31414 | 117 | 0 | 7 | 0 |
| 5 | 117135 | 159 | 2 | 1 | 0 |
| 6 | 110187 | 172 | 2 | 2 | 0 |
| 7 | 2597 | 0 | 0 | 2 | 0 |

#### Bước 1: Tính độ hỗn loạn Gini tại nút gốc

Tập gốc $S$ có $m = 8$ mẫu gồm 4 đơn lớp `0` (không hủy) và 4 đơn lớp `1` (hủy), tức phân bố lớp $[4,\, 4]$. Công thức độ hỗn loạn Gini:

$$\text{Gini}(S) = 1 - \sum_{c \in \{0, 1\}} p_c^2$$

Thay số vào nút gốc:

$$\text{Gini}(S) = 1 - \left(\frac{4}{8}\right)^2 - \left(\frac{4}{8}\right)^2 = 1 - 0,2500 - 0,2500 = 0,5000$$

#### Bước 2: Thử 13 ngưỡng ứng viên và tính Gini Gain

Thuật toán sắp xếp giá trị của từng đặc trưng theo thứ tự tăng dần và đặt ngưỡng cắt $t$ tại điểm giữa hai giá trị kề nhau có giá trị khác nhau (sao cho mỗi nhánh có ít nhất `min_samples_leaf = 1` mẫu):

- `lead_time` (giá trị tăng dần: `0, 23, 33, 37, 96, 117, 159, 172`): có 7 ngưỡng ứng viên.
- `total_of_special_requests` (giá trị tăng dần: `0, 1, 2`): có 2 ngưỡng ứng viên.
- `total_nights` (giá trị tăng dần: `1, 2, 3, 4, 7`): có 4 ngưỡng ứng viên.

Tổng cộng có $7 + 2 + 4 = 13$ ngưỡng cần tính Gini Gain:

$$GG(S,\, A \le t) = \text{Gini}(S) - \left(\frac{|S_{\text{trái}}|}{|S|}\,\text{Gini}(S_{\text{trái}}) + \frac{|S_{\text{phải}}|}{|S|}\,\text{Gini}(S_{\text{phải}})\right)$$

**Tính tay chi tiết cho ngưỡng tốt nhất `lead_time <= 106,5`:**

- Điểm giữa hai giá trị liên tiếp `96` và `117` là $t = \frac{96 + 117}{2} = 106,5$.
- Nhánh trái (`lead_time <= 106,5`): gồm các dòng `{0, 1, 2, 3, 7}` với `lead_time` lần lượt là `23, 37, 96, 33, 0`. Có 1 đơn lớp `0` (dòng 7) và 4 đơn lớp `1` (các dòng 0, 1, 2, 3), tức phân bố $[1,\, 4]$, tổng $|S_{\text{trái}}| = 5$:
  $$\text{Gini}(S_{\text{trái}}) = 1 - \left(\frac{1}{5}\right)^2 - \left(\frac{4}{5}\right)^2 = 1 - 0,0400 - 0,6400 = 0,3200$$
- Nhánh phải (`lead_time > 106,5`): gồm các dòng `{4, 5, 6}` với `lead_time` là `117, 159, 172`. Cả 3 đơn đều thuộc lớp `0`, tức phân bố $[3,\, 0]$, tổng $|S_{\text{phải}}| = 3$:
  $$\text{Gini}(S_{\text{phải}}) = 1 - \left(\frac{3}{3}\right)^2 - \left(\frac{0}{3}\right)^2 = 1 - 1,0000 - 0,0000 = 0,0000$$
- Gini Gain của ngưỡng `lead_time <= 106,5`:
  $$GG = 0,5000 - \left(\frac{5}{8}\cdot 0,3200 + \frac{3}{8}\cdot 0,0000\right) = 0,5000 - 0,2000 = 0,3000$$

Bảng kết quả trung gian đầy đủ cho toàn bộ 13 ngưỡng tại nút gốc:

| Đặc trưng | Ngưỡng $t$ | Nhánh trái `[0, 1]` | $\text{Gini}_{\text{trái}}$ | Nhánh phải `[0, 1]` | $\text{Gini}_{\text{phải}}$ | Gini Gain |
|---|---|---|---:|---|---:|---:|
| `lead_time` | $\le 11,5$ | `[1, 0]` | 0,0000 | `[3, 4]` | 0,4898 | 0,0714 |
| `lead_time` | $\le 28,0$ | `[1, 1]` | 0,5000 | `[3, 3]` | 0,5000 | 0,0000 |
| `lead_time` | $\le 35,0$ | `[1, 2]` | 0,4444 | `[3, 2]` | 0,4800 | 0,0333 |
| `lead_time` | $\le 66,5$ | `[1, 3]` | 0,3750 | `[3, 1]` | 0,3750 | 0,1250 |
| **`lead_time`** | **$\le 106,5$** | **`[1, 4]`** | **0,3200** | **`[3, 0]`** | **0,0000** | **0,3000** |
| `lead_time` | $\le 138,0$ | `[2, 4]` | 0,4444 | `[2, 0]` | 0,0000 | 0,1667 |
| `lead_time` | $\le 165,5$ | `[3, 4]` | 0,4898 | `[1, 0]` | 0,0000 | 0,0714 |
| `total_of_special_requests` | $\le 0,5$ | `[2, 2]` | 0,5000 | `[2, 2]` | 0,5000 | 0,0000 |
| `total_of_special_requests` | $\le 1,5$ | `[2, 3]` | 0,4800 | `[2, 1]` | 0,4444 | 0,0333 |
| `total_nights` | $\le 1,5$ | `[1, 0]` | 0,0000 | `[3, 4]` | 0,4898 | 0,0714 |
| `total_nights` | $\le 2,5$ | `[3, 2]` | 0,4800 | `[1, 2]` | 0,4444 | 0,0333 |
| `total_nights` | $\le 3,5$ | `[3, 3]` | 0,5000 | `[1, 1]` | 0,5000 | 0,0000 |
| `total_nights` | $\le 5,5$ | `[3, 4]` | 0,4898 | `[1, 0]` | 0,0000 | 0,0714 |

#### Bước 3: Tách tiếp nhánh trái và hình thành cây cuối

- Ngưỡng có Gini Gain lớn nhất ở nút gốc là `lead_time <= 106,5` ($GG = 0,3000$).
- **Nhánh phải** (`lead_time > 106,5`) có phân bố $[3,\, 0]$ và $\text{Gini} = 0,0000$ (thuần khiết) nên dừng ngay thành **lá lớp `0`** (`n = 3, p = 1,000`).
- **Nhánh trái** (`lead_time <= 106,5`) có 5 mẫu (`{7, 0, 3, 1, 2}` theo `lead_time` tăng dần: `0, 23, 33, 37, 96`), phân bố $[1,\, 4]$, $\text{Gini} = 0,3200 > 0$ nên tiếp tục tách. Khi chia tại điểm giữa hai giá trị đầu tiên `0` và `23` là $t = \frac{0 + 23}{2} = 11,5$:
  - Con trái (`lead_time <= 11,5`): chỉ có dòng `7` (`lead_time = 0`), phân bố $[1,\, 0]$, $\text{Gini} = 0,0000$ $\Rightarrow$ **lá lớp `0`** (`n = 1, p = 1,000`).
  - Con phải (`lead_time > 11,5`): gồm 4 dòng `{0, 1, 2, 3}`, phân bố $[0,\, 4]$, $\text{Gini} = 0,0000$ $\Rightarrow$ **lá lớp `1`** (`n = 4, p = 1,000`).
  - Gini Gain tại nhánh này đạt mức tối đa có thể: $GG = 0,3200 - \left(\frac{1}{5}\cdot 0 + \frac{4}{5}\cdot 0\right) = 0,3200$.

Mọi lá đều đã thuần khiết nên cây dừng xây dựng ở độ sâu 2 với 3 lá:

```mermaid
flowchart TD
    N0["Nút gốc: n = 8, [4, 4], Gini = 0,5000 | lead_time <= 106,5"]
    N1["Nhánh trái: n = 5, [1, 4], Gini = 0,3200 | lead_time <= 11,5"]
    L2["Lá: Lớp 0 (Không hủy) | n = 1, p = 1,000"]
    L3["Lá: Lớp 1 (Hủy) | n = 4, p = 1,000"]
    L4["Lá: Lớp 0 (Không hủy) | n = 3, p = 1,000"]
    N0 -->|"<= 106,5"| N1
    N0 -->|"> 106,5"| L4
    N1 -->|"<= 11,5"| L2
    N1 -->|"> 11,5"| L3
```

**Độ quan trọng đặc trưng và giải thích đầu ra:** Theo `src/train_decision_tree.py`, độ quan trọng của mỗi đặc trưng là tổng $(n_{\text{nút}} / n_{\text{tổng}}) \times GG$ tại các nút chia theo đặc trưng đó, sau đó chuẩn hóa về tổng bằng `1`. Ở đây cả hai lần chia đều chọn `lead_time` (đóng góp $(8/8)\cdot 0,3000 + (5/8)\cdot 0,3200 = 0,5000$), còn `total_of_special_requests` và `total_nights` không được chọn lần nào, nên độ quan trọng chuẩn hóa lần lượt là `lead_time: 1,0000`, `total_of_special_requests: 0,0000`, `total_nights: 0,0000`. Khi dự đoán đơn mới (`lead_time = 60`, `total_of_special_requests = 0`, `total_nights = 3`), đơn thỏa `60 <= 106,5` và `60 > 11,5` nên rơi vào lá lớp `1` với xác suất `[0,0000; 1,0000]` (dự đoán hủy).

---

### 3.3.2. Random Forest 3 cây trên cùng 8 đơn đặt phòng

Ví dụ này minh họa thuật toán Random Forest (`src/train_random_forest.py`) bằng một **rừng thu nhỏ gồm 3 cây** (`n_estimators = 3`, `max_features = "sqrt"`, `min_samples_leaf = 1`, `voting = "hard"`, `random_state = 42`) trên chính 8 đơn của mục 3.3.1. Mô hình thật đã chốt cho `xac_suat_huy` và `thoi_diem_huy` dùng **100 cây**, `max_features = 0,33` và `min_samples_leaf = 5`.

#### Dữ liệu vào và tham số chọn đặc trưng

- Đầu vào: cùng bảng 8 đơn ở mục 3.3.1, đánh số dòng từ `0` đến `7`, có $d = 3$ đặc trưng.
- Số đặc trưng xét ngẫu nhiên ở mỗi nút: với `max_features = "sqrt"`, thuật toán lấy $m = \max(1,\, \lfloor \sqrt{3} \rfloor) = 1$ đặc trưng ở mỗi lần chia nút.

#### Bước 1 và Bước 2: Lấy mẫu bootstrap và xây dựng 3 cây độc lập

Mỗi cây lấy ngẫu nhiên có hoàn lại $M = 8$ chỉ số dòng từ tập `{0, 1, 2, 3, 4, 5, 6, 7}` rồi dựng một `DecisionTree` với `m = 1`:

| Cây | Chỉ số dòng bootstrap (thứ tự 0–7) | Số dòng khác nhau | Tỷ lệ dòng khác nhau |
|---|---|---:|---:|
| Cây 1 | `[3, 7, 4, 7, 1, 7, 2, 2]` | 5 dòng (`1, 2, 3, 4, 7`) | $5/8 = 0,625$ |
| Cây 2 | `[0, 3, 1, 0, 5, 4, 3, 0]` | 5 dòng (`0, 1, 3, 4, 5`) | $5/8 = 0,625$ |
| Cây 3 | `[5, 0, 6, 5, 0, 0, 1, 2]` | 5 dòng (`0, 1, 2, 5, 6`) | $5/8 = 0,625$ |

Do lấy mẫu có hoàn lại (ở cả ba cây chỉ có $5/8$ số dòng xuất hiện trong mẫu) và mỗi nút chỉ xét ngẫu nhiên $m = 1$ đặc trưng, ba cây thu được có cấu trúc luật khác nhau hẳn:

- **Luật Cây 1** (3 lá):
  - Nếu `lead_time <= 16,500` $\rightarrow$ lớp `0` (`n = 3, p = 1,000`).
  - Nếu `16,500 < lead_time <= 106,500` $\rightarrow$ lớp `1` (`n = 4, p = 1,000`).
  - Nếu `lead_time > 106,500` $\rightarrow$ lớp `0` (`n = 1, p = 1,000`).
- **Luật Cây 2** (2 lá):
  - Nếu `lead_time <= 77,000` $\rightarrow$ lớp `1` (`n = 6, p = 1,000`).
  - Nếu `lead_time > 77,000` $\rightarrow$ lớp `0` (`n = 2, p = 1,000`).
- **Luật Cây 3** (4 lá — nút gốc chọn ngẫu nhiên trúng `total_nights` thay vì `lead_time`):
  - Nếu `total_nights <= 1,500` $\rightarrow$ lớp `0` (`n = 2, p = 1,000`).
  - Nếu `1,500 < total_nights <= 3,000` và `total_of_special_requests <= 1,000` $\rightarrow$ lớp `1` (`n = 4, p = 1,000`).
  - Nếu `1,500 < total_nights <= 3,000` và `total_of_special_requests > 1,000` $\rightarrow$ lớp `0` (`n = 1, p = 1,000`).
  - Nếu `total_nights > 3,000` $\rightarrow$ lớp `1` (`n = 1, p = 1,000`).

```mermaid
flowchart LR
    X["Đơn mới: lead_time = 90, yêu cầu = 0, số đêm = 3"]
    T1["Cây 1: 16,5 < 90 <= 106,5 -> Phiếu lớp 1"]
    T2["Cây 2: 90 > 77,0 -> Phiếu lớp 0"]
    T3["Cây 3: 1,5 < 3 <= 3,0 và 0 <= 1,0 -> Phiếu lớp 1"]
    V["Tổng hợp phiếu (hard voting): Lớp 0 = 1/3 (0,3333), Lớp 1 = 2/3 (0,6667) -> Kết luận: Hủy (1)"]
    X --> T1 --> V
    X --> T2 --> V
    X --> T3 --> V
```

#### Bước 3: Dự đoán đơn mới và giải thích đầu ra

Xét đơn đặt phòng mới có `lead_time = 90`, `total_of_special_requests = 0`, `total_nights = 3`:

| Thành phần | Điều kiện rẽ nhánh thỏa mãn | Xác suất ở lá `[P(0), P(1)]` | Phiếu (`hard voting`) |
|---|---|---:|---:|
| Cây 1 | `lead_time = 90 > 16,5` và `90 <= 106,5` | `[0,0000; 1,0000]` | Lớp `1` (Hủy) |
| Cây 2 | `lead_time = 90 > 77,0` | `[1,0000; 0,0000]` | Lớp `0` (Không hủy) |
| Cây 3 | `total_nights = 3 > 1,5`, `3 <= 3,0` và `total_of_special_requests = 0 <= 1,0` | `[0,0000; 1,0000]` | Lớp `1` (Hủy) |

Tổng hợp theo cơ chế `voting = "hard"` (mỗi cây bỏ một phiếu cho lớp có xác suất lớn nhất ở lá của nó):

$$P(\text{Không hủy}) = \frac{1}{3} = 0,3333, \qquad P(\text{Hủy}) = \frac{2}{3} = 0,6667$$

Vì $0,6667 > 0,3333$, rừng dự đoán đơn mới sẽ **hủy** (lớp `1`). Cơ chế tổng hợp phiếu giúp giảm phương sai cục bộ của từng cây đơn lẻ: dù Cây 2 đặt ngưỡng cắt ở `77,0` khiến đơn `lead_time = 90` bị xếp không hủy, hai cây còn lại (Cây 1 và Cây 3) kéo kết luận chung về lớp hủy. (Với đơn `lead_time = 60, yêu cầu = 0, số đêm = 3`, cả 3 cây đều bỏ phiếu lớp `1` nên tỷ lệ phiếu đạt `1,0000`).

---

### 3.3.3. Một đơn đặt phòng thật của tập validation qua toàn bộ Chức năng 1

Ví dụ này lần theo toàn bộ chuỗi xử lý của Chức năng 1 (3 mô hình đã chốt: `xac_suat_huy`, `thoi_diem_huy`, `luat_rui_ro_huy` và tầng tính tiền `src/revenue.py`) trên một đơn thật thuộc tập `val`.

#### Dữ liệu vào

Đơn có chỉ số dòng gốc `3307` trong bảng dữ liệu đã làm sạch (`split = val`):

- **Thông tin gốc và suy ra:** `hotel = Resort Hotel`, `lead_time = 66` ngày, ngày đến `2015-12-05` (ngày đặt `2015-09-30`, tuần `49`, `arrival_dow = 5`, `booking_dow = 2`), `total_nights = 2` (`stays_in_weekend_nights = 1`, `stays_in_week_nights = 1`), `total_guests = 2` (`adults = 2`, `children = 0`, `babies = 0`, `has_children = 0`), `meal = FB`, `country = PRT`, `market_segment = Groups`, `distribution_channel = TA/TO`, `customer_type = Transient-Party`, `reserved_room_type = A`, `deposit_type = No Deposit`, `adr = 64,0` EUR (`total_price = 128,0` EUR, `adr_per_guest = 32,0`), `agent_id = 155` (`has_agent = 1`, `has_company = 0`), `previous_cancellations = 0`, `previous_bookings_not_canceled = 0`, `total_of_special_requests = 0`, `is_repeated_guest = 0`.
- **Nhãn thật (chỉ dùng để đối chiếu sau cùng):** `is_canceled = 1`, `cancel_gap = 3,0` ngày, `cancel_timing = Sat_ngay` (khách hủy trước ngày nhận phòng 3 ngày).
- **Biểu diễn sau tiền xử lý:**
  - Qua bộ tiền xử lý `xac_suat_huy` (**94** đặc trưng, có bật `them_dai_ly` và `them_lich`), vector đầu vào có đúng **19** giá trị khác 0 (`lead_time = 66`, `adr = 64`, `total_nights = 2`, `total_guests = 2`, `has_agent = 1`, `arrival_dow = 5`, `booking_dow = 2`, `arrival_date_week_number = 49`, `stays_in_weekend_nights = 1`, cùng các cờ one-hot bằng `1`: `country_PRT`, `deposit_type_No Deposit`, `market_segment_Groups`, `distribution_channel_TA/TO`, `customer_type_Transient-Party`, `hotel_Resort Hotel`, `arrival_date_month_December`, `meal_FB`, `reserved_room_type_A`, `agent_id_infrequent_sklearn` do đại lý `155` không thuộc 20 đại lý phổ biến nhất trên tập train).
  - Qua bộ tiền xử lý `thoi_diem_huy` và `luat_rui_ro_huy` (**69** đặc trưng, không dùng `them_dai_ly` và `them_lich`), vector bỏ 5 cột lịch/đại lý trên và giữ các cột còn lại.

#### Bước 1: Dự đoán xác suất hủy, hiệu chỉnh Platt và phân mức rủi ro (`xac_suat_huy`)

1. **Bỏ phiếu thô từ Random Forest (100 cây):** trong 100 cây, có `82` cây bỏ phiếu lớp `1` (Hủy) và `18` cây bỏ phiếu lớp `0`:
   $$f = \frac{82}{100} = 0,8200$$
2. **Hiệu chỉnh xác suất (Platt / `sigmoid` trên validation):** vì mô hình dùng `class_weight = "balanced"`, xác suất thô bị đẩy cao hơn tỷ lệ thật. Khi chốt mô hình, `CalibratedClassifierCV(method="sigmoid")` đã fit đường cong logistic theo $\text{logit}(f)$ với $a = -0,878662$ và $b = 0,638465$:
   $$\text{logit}(f) = \ln\left(\frac{f}{1 - f}\right) = \ln\left(\frac{0,82}{0,18}\right) = 1,516347$$
   $$P(\text{hủy}) = \frac{1}{1 + \exp\big(a \cdot \text{logit}(f) + b\big)}$$
   Thay số:
   $$a \cdot \text{logit}(f) + b = (-0,878662)(1,516347) + 0,638465 = -1,332357 + 0,638465 = -0,693892$$
   $$P(\text{hủy}) = \frac{1}{1 + e^{-0,693892}} = 0,666832 \approx 0,6668$$
   *(Ghi chú: tính với $\text{logit}(f)$ làm tròn 4 chữ số `1,5163` cũng cho kết quả `0,6668`).*
3. **So sánh ngưỡng rủi ro:** ngưỡng `Thấp` $\le 0,3536$ (tương ứng $\le 51/100$ phiếu) và ngưỡng `Cao` $\ge 0,6538$ (tương ứng $\ge 81/100$ phiếu). Vì $0,6668 \ge 0,6538$ (và $82 \ge 81$ phiếu), đơn được xếp vào mức rủi ro **Cao**.

#### Bước 2: Dự đoán thời điểm hủy (`thoi_diem_huy`) và tính tiền (`src/revenue.py`)

- **Thời điểm hủy (Random Forest 100 cây, `voting = "soft"`, không cân bằng lớp):** trung bình phân bố xác suất ở lá qua 100 cây cho:
  $$P(\text{Sớm} \mid \text{hủy}) = 0,1194, \quad P(\text{Vừa} \mid \text{hủy}) = 0,3192, \quad P(\text{Sát ngày} \mid \text{hủy}) = 0,5614$$
  (Tổng xác suất $0,1194 + 0,3192 + 0,5614 = 1,0000$). Lớp cao nhất là **Sát ngày** (`Sat_ngay`), đúng với nhãn thật (hủy trước 3 ngày $\le 7$).
- **Tính tiền (`money_at_risk`):** vì `deposit_type = No Deposit` (không phải `Non Refund`), áp dụng các công thức:
  - **Giá trị đơn:** $\text{adr} \times \text{total\_nights} = 64,0 \times 2 = 128,00\text{ EUR}$.
  - **Doanh thu kỳ vọng:**
    $$(1 - P(\text{hủy})) \times \text{giá trị} = (1 - 0,666832) \times 128,0 = 0,333168 \times 128,0 = 42,6455 \approx 42,65\text{ EUR}$$
  - **Tiền có thể mất:**
    $$P(\text{hủy}) \times P(\text{Sát ngày} \mid \text{hủy}) \times \text{giá trị} = 0,666832 \times 0,561368 \times 128,0 = 47,9153 \approx 47,92\text{ EUR}$$
  *(Ghi chú: nếu thay thẳng hai số làm tròn 4 chữ số `0,6668` và `0,5614`, ta được $(1 - 0,6668)\times 128 = 42,6496$ và $0,6668 \times 0,5614 \times 128 = 47,9157$, làm tròn 2 chữ số đều giữ nguyên `42,65` và `47,92` EUR).*

#### Bước 3: Đi qua cây luật nhóm rủi ro (`luat_rui_ro_huy`) tới lá 23

Đơn đi từ gốc của cây quyết định độ sâu 4 (16 lá) trên 69 đặc trưng:

1. **Nút gốc (`lead_time <= 14,500`):** đơn có `lead_time = 66 > 14,500` $\rightarrow$ rẽ **phải**.
2. **Nút tầng 1 (`market_segment_Online TA <= 0,500`):** đơn thuộc `Groups`, nên `market_segment_Online TA = 0 <= 0,500` $\rightarrow$ rẽ **trái**.
3. **Nút tầng 2 (`country_PRT <= 0,500`):** đơn có `country = PRT`, nên `country_PRT = 1 > 0,500` $\rightarrow$ rẽ **phải**.
4. **Nút tầng 3 (`deposit_type_Non Refund <= 0,500`):** đơn là `No Deposit`, nên `deposit_type_Non Refund = 0 <= 0,500` $\rightarrow$ rẽ **trái** $\rightarrow$ dừng ở **Lá 23**.

```mermaid
flowchart TD
    B["Đơn gốc 3307: Resort Hotel, PRT, Groups, No Deposit | lead_time = 66, adr = 64, 2 đêm"]
    RF1["xac_suat_huy (RF 100 cây): 82/100 phiếu -> Platt P = 0,6668 | Mức rủi ro: Cao"]
    RF2["thoi_diem_huy (RF 100 cây): Sớm 0,1194, Vừa 0,3192, Sát ngày 0,5614 | Tiền mất = 47,92 EUR"]
    DT0["luat_rui_ro_huy (Gốc): lead_time = 66 > 14,500"]
    DT1["market_segment_Online TA = 0 <= 0,500"]
    DT2["country_PRT = 1 > 0,500"]
    DT3["deposit_type_Non Refund = 0 <= 0,500"]
    L23["Lá 23 (n = 5.240, hủy = 0,40): Trung bình | Gửi email / SMS nhắc xác nhận"]
    B --> RF1
    B --> RF2
    B --> DT0 -->|"> 14,500"| DT1 -->|"<= 0,500"| DT2 -->|"> 0,500"| DT3 -->|"<= 0,500"| L23
```

Trên tập train, **Lá 23** chứa `n = 5.240` đơn (`class: 0, p = 0,600` tức 60% không hủy và **tỷ lệ hủy `cancel_rate = 0,40`**), tỷ lệ hủy sát ngày `0,1065`, tỷ lệ nhóm/đoàn `0,3876`, tỷ lệ không đặt cọc `0,9975`, trung vị `lead_time = 77,0`. Đối chiếu bảng quy tắc `LEAF_ACTION_RULES` trong `src/config.py`: các điều kiện `cancel_rate >= 0,80` đều không thỏa, điều kiện tiếp theo `cancel_rate > 0,10` thỏa (`0,40 > 0,10`), do đó lá 23 có mức rủi ro **Trung bình** và đề xuất hành động **"Gửi email / SMS nhắc xác nhận"**.

#### Bảng tổng hợp kết quả và giải thích vì sao hai mô hình cho mức khác nhau

| Thành phần | Giá trị đầu ra | Đối chiếu thực tế / quy tắc |
|---|---|---|
| `xac_suat_huy` | `82/100` phiếu $\rightarrow P = 0,6668$ $\rightarrow$ **Cao** | Đúng (đơn thật có `is_canceled = 1`) |
| `thoi_diem_huy` | Sát ngày `0,5614` (cao nhất) | Đúng (đơn thật hủy trước `3` ngày $\le 7$) |
| Tài chính (`src/revenue.py`) | Giá trị `128,00` EUR; kỳ vọng `42,65` EUR; có thể mất `47,92` EUR | Cọc `No Deposit` nên tính phần hủy sát ngày |
| `luat_rui_ro_huy` (Lá 23) | Tỷ lệ hủy `0,40` $\rightarrow$ **Trung bình**; *"Gửi email / SMS nhắc xác nhận"* | Khác mức `Cao` của `xac_suat_huy` |

**Vì sao `xac_suat_huy` xếp mức Cao còn `luat_rui_ro_huy` xếp mức Trung bình?** Hai mô hình được huấn luyện độc lập cho hai mục đích khác nhau (và trong `src/revenue.py`, mức rủi ro hiển thị lấy từ `xac_suat_huy`, còn hành động lấy từ lá của `luat_rui_ro_huy`):
1. `xac_suat_huy` là rừng 100 cây không giới hạn độ sâu trên **94** đặc trưng (bao gồm `agent_id` và lịch đặt/đến), đánh giá chi tiết tổ hợp đặc trưng của đơn 3307 (đến tháng 12, nhóm `Groups`, `Transient-Party`, `meal = FB`, `adr = 64`, đại lý ít gặp) nên 82/100 cây bỏ phiếu hủy (`P = 0,6668 >= 0,6538`, mức **Cao**).
2. `luat_rui_ro_huy` là một cây duy nhất bị ràng buộc `max_depth = 4` và `min_samples_leaf = 200` trên **69** đặc trưng để giữ được đúng 16 luật ngắn gọn cho nhân viên đọc. Nhánh đi tới Lá 23 chỉ kiểm tra 4 điều kiện tổng quát (`lead_time > 14,5`, không qua `Online TA`, khách `PRT`, không đặt cọc không hoàn lại), gộp chung `5.240` đơn đa dạng về nguồn khách, mùa và giá phòng nên tỷ lệ hủy bình quân của cả cụm chỉ là `0,40` (nằm trong khoảng `(0,10; 0,80)` tương ứng mức **Trung bình**).

---

### 3.3.4. Hồi quy Ridge: 3 epoch Gradient Descent và dự báo 1 đêm thật

Mục này gồm hai phần: (1) chạy tay 3 epoch Gradient Descent của `RidgeRegressionGD` (`src/train_ridge.py`) trên 4 đêm thật; (2) áp dụng mô hình `du_bao_phong_k7` đã chốt cho một đêm thật trong tập validation (`City Hotel`, ngày `15/10/2016`).

#### Phần A: 3 epoch Gradient Descent trên 4 đêm thật (1 biến `otb_7`)

**Dữ liệu vào và chuẩn hóa:** lấy 4 đêm thật ở các chỉ số `21, 221, 421, 621` từ tập huấn luyện, với đầu vào $x = \text{otb\_7}$ và nhãn $y = \text{occupied\_rooms}$, chạy toàn batch ($m = 4$) với $\eta = 0,01$, `momentum = 0,9`, $\alpha = 0,03$.

| Chỉ số | Đêm (`night`) | `otb_7` ($x$) | `occupied_rooms` ($y$) | $x_z = (x - \bar{x}) / s_x$ | $y_z = (y - \bar{y}) / s_y$ |
|---:|---|---:|---:|---:|---:|
| 21 | 2015-08-05 | 114 | 101 | -0,0826 | -0,3125 |
| 221 | 2015-11-13 | 57 | 58 | -1,3389 | -1,2082 |
| 421 | 2016-02-21 | 115 | 114 | -0,0606 | -0,0417 |
| 621 | 2016-05-31 | 185 | 191 | 1,4822 | 1,5623 |

Trung bình và độ lệch chuẩn mẫu (`ddof = 0` như `StandardScaler` và `np.std`):
$$\bar{x} = \frac{114 + 57 + 115 + 185}{4} = 117,75, \qquad s_x = \sqrt{\frac{1}{4}\sum_{i=1}^4 (x_i - 117,75)^2} = 45,3728$$
$$\bar{y} = \frac{101 + 58 + 114 + 191}{4} = 116,00, \qquad s_y = \sqrt{\frac{1}{4}\sum_{i=1}^4 (y_i - 116,00)^2} = 48,0052$$

Ví dụ dòng đầu: $x_{z,1} = (114 - 117,75)/45,372762 = -0,082649$; $y_{z,1} = (101 - 116)/48,005208 = -0,312466$.

**Công thức cập nhật mỗi epoch** (khởi tạo $w = 0,\, b = 0,\, v_w = 0,\, v_b = 0$):
- Bước 2 (dự đoán): $\hat{y}_i = w \cdot x_{z,i} + b$.
- Bước 3 (sai số và hàm mục tiêu): $e_i = \hat{y}_i - y_{z,i}$, $\quad J = \frac{1}{2m}\sum_{i=1}^m e_i^2 + \frac{\alpha}{2}w^2$.
- Bước 4 (đạo hàm): $dw = \frac{1}{m}\sum_{i=1}^m x_{z,i} e_i + \alpha w$, $\quad db = \frac{1}{m}\sum_{i=1}^m e_i$.
- Bước 5 (momentum + cập nhật): $v_w = 0,9\,v_w - 0,01\,dw,\; w = w + v_w$; $\quad v_b = 0,9\,v_b - 0,01\,db,\; b = b + v_b$.

**Tính thay số qua 3 epoch:**

1. **Epoch 1** ($w = 0,\; b = 0$):
   - $\hat{y} = [0;\; 0;\; 0;\; 0]$, nên $e = \hat{y} - y_z = [0,312466;\; 1,208202;\; 0,041662;\; -1,562330]$.
   - $J = \frac{1}{8}\sum e_i^2 + 0 = 0,500000$ (vì $y_z$ đã chuẩn hóa nên $\frac{1}{4}\sum y_{z,i}^2 = 1$).
   - $dw = \frac{1}{4}\big((-0,082649)(0,312466) + (-1,338909)(1,208202) + (-0,060609)(0,041662) + (1,482167)(-1,562330)\big) + 0,03(0) = -0,990414$.
   - $db = \frac{1}{4}(0,312466 + 1,208202 + 0,041662 - 1,562330) = 0,000000$.
   - Cập nhật: $v_w = 0,9(0) - 0,01(-0,990414) = 0,009904 \Rightarrow w = 0 + 0,009904 = 0,009904$; $v_b = 0 \Rightarrow b = 0$.

2. **Epoch 2** ($w = 0,009904,\; b = 0,\; v_w = 0,009904$):
   - $\hat{y} = 0,009904 \cdot x_z = [-0,000819;\; -0,013261;\; -0,000600;\; 0,014680]$.
   - $e = \hat{y} - y_z = [0,311648;\; 1,194941;\; 0,041062;\; -1,547651]$.
   - $J = \frac{1}{8}\sum e_i^2 + \frac{0,03}{2}(0,009904)^2 = 0,490240 + 0,000001 = 0,490241$.
   - $dw = \frac{1}{4}\sum x_{z,i} e_i + 0,03(0,009904) = -0,980510 + 0,000297 = -0,980213$; $db = 0,000000$.
   - Cập nhật: $v_w = 0,9(0,009904) - 0,01(-0,980213) = 0,008914 + 0,009802 = 0,018716 \Rightarrow w = 0,009904 + 0,018716 = 0,028620$; $b = 0$.

3. **Epoch 3** ($w = 0,028620,\; b = 0,\; v_w = 0,018716$):
   - $\hat{y} = 0,028620 \cdot x_z = [-0,002365;\; -0,038320;\; -0,001735;\; 0,042420]$.
   - $e = \hat{y} - y_z = [0,310101;\; 1,169883;\; 0,039928;\; -1,519911]$.
   - $J = \frac{1}{8}\sum e_i^2 + \frac{0,03}{2}(0,028620)^2 = 0,472064 + 0,000012 = 0,472076$.
   - $dw = \frac{1}{4}\sum x_{z,i} e_i + 0,03(0,028620) = -0,961795 + 0,000859 = -0,960936$; $db = 0,000000$.
   - Cập nhật: $v_w = 0,9(0,018716) - 0,01(-0,960936) = 0,016844 + 0,009609 = 0,026454 \Rightarrow w = 0,028620 + 0,026454 = 0,055074$; $b = 0$.

| Epoch | $J$ (trước cập nhật) | $dw$ | $db$ | $v_w$ | $w$ (chuẩn hóa) | $b$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,500000 | -0,990414 | 0,000000 | 0,009904 | 0,009904 | 0,0000 |
| 2 | 0,490241 | -0,980213 | 0,000000 | 0,018716 | 0,028620 | 0,0000 |
| 3 | 0,472076 | -0,960936 | 0,000000 | 0,026454 | 0,055074 | 0,0000 |

Quy đổi hệ số về đơn vị gốc sau 3 epoch: $\text{coef} = w \cdot s_y = 0,055074 \times 48,005208 = 2,6438$, $\text{intercept} = b \cdot s_y + \bar{y} = 0 + 116,00 = 116,00$. Giải phương trình $\frac{\partial J}{\partial w} = 0$ cho nghiệm hội tụ lý thuyết trên thang chuẩn hóa là $w^* = \frac{\frac{1}{4}\sum x_{z,i}y_{z,i}}{\frac{1}{4}\sum x_{z,i}^2 + \alpha} = \frac{0,990414}{1 + 0,03} = 0,961567 \approx 0,9616$; như vậy sau 3 epoch đầu, trọng số đã di chuyển đúng hướng dương về phía nghiệm tối ưu nhưng cần thêm nhiều epoch mới hội tụ (mô hình `du_bao_phong_k7` thật chạy 93 epoch).

#### Phần B: Đêm thật `City Hotel`, 15/10/2016 qua mô hình `du_bao_phong_k7`

**Dữ liệu vào:** đêm chỉ số `895` thuộc tập `val` (`hotel = City Hotel`, `night = 2016-10-15`, `day_of_week = Saturday`, `is_weekend = 1`, `month = October`, `year = 2016`), số phòng có khách thực tế `occupied_rooms = 222`. Các biến đầu vào ở mốc $k = 7$ ngày trước đó: `otb_7 = 217`, `otb_14 = 215`, `otb_21 = 219`, `exp_cancel_7 = 24,881817`.

Mô hình `du_bao_phong_k7` có 27 cột đầu vào (6 biến số được chuẩn hóa bằng trung bình $\mu_{\text{train}}$ và độ lệch chuẩn $\sigma_{\text{train}}$ trên tập huấn luyện, 21 cột one-hot giữ nguyên `0` hoặc `1`). Với đêm `895`, có đúng **9** cột khác `0`:

| Đặc trưng | Giá trị gốc $x$ | $\mu_{\text{train}}$ | $\sigma_{\text{train}}$ | Giá trị chuẩn hóa $z$ | Hệ số $w$ | Đóng góp $z \times w$ |
|---|---:|---:|---:|---:|---:|---:|
| `otb_7` | 217,0000 | 143,2416 | 58,1950 | 1,2674 | 31,7003 | 40,1781 |
| `otb_14` | 215,0000 | 135,6394 | 60,3628 | 1,3147 | 14,5276 | 19,0998 |
| `otb_21` | 219,0000 | 130,1128 | 61,8212 | 1,4378 | 2,9467 | 4,2369 |
| `exp_cancel_7` | 24,8818 | 21,8468 | 13,3979 | 0,2265 | -1,8465 | -0,4183 |
| `is_weekend` | 1,0000 | 0,2850 | 0,4514 | 1,5839 | -1,2426 | -1,9681 |
| `year` | 2016,0000 | 2015,6047 | 0,4889 | 0,8085 | 0,8510 | 0,6880 |
| `hotel_City Hotel` | 1,0000 | — | — | 1,0000 | 0,7214 | 0,7214 |
| `day_of_week_Saturday` | 1,0000 | — | — | 1,0000 | 1,6758 | 1,6758 |
| `month_October` | 1,0000 | — | — | 1,0000 | 3,4598 | 3,4598 |

*(Ghi chú: với `is_weekend`, tính bằng $\mu_{\text{train}} = 0,285006$ và $\sigma_{\text{train}} = 0,451417$ cho $z = 1,583888$, lệch `0,000002` so với giá trị chưa làm tròn `1,583886` nên làm tròn 4 chữ số vẫn cùng là `1,5839`; tổng $\sum z_j w_j$ từ các tích chưa làm tròn là `67,6734`; cộng `67,6734` với `153,1427` đã làm tròn ra `220,8161`, còn số chưa làm tròn cho `220,8160`).*

**Tính dự báo và số đơn nhận thêm (`src/revenue.py`):**
- Cộng tổng đóng góp với hệ số chặn $b = 153,1427$ (`153,142670`):
  $$\hat{y} = \sum_{j} z_j w_j + b = 67,6734 + 153,1427 = 220,8160 \approx 220,82\text{ phòng}$$
  So với thực tế `occupied_rooms = 222`, dự báo chỉ thấp hơn thực tế `1,18` phòng (`220,82` so với `222`).
- Áp dụng công thức overbooking an toàn `can_accept` với sức chứa $C = 225,0$ phòng (phân vị 99% của `City Hotel` trên tập train) và biên an toàn $\text{MAE}_{\text{val}} = 7,5915 \approx 7,59$ phòng:
  - Số phòng còn trống dự kiến: $C - \hat{y} = 225,0 - 220,8160 = 4,1840 \approx 4,18\text{ phòng}$.
  - Trừ biên an toàn MAE: $4,1840 - 7,5915 = -3,4075 < 0$.
  - Số đơn có thể nhận thêm: $\max(0,\, \lfloor 4,1840 - 7,5915 \rfloor) = \max(0,\, -4) = 0\text{ đơn}$.

**Giải thích đầu ra:** Đêm 15/10/2016 là thứ Bảy giữa tháng 10, `otb_7 = 217` đã vượt xa trung bình `143,24` phòng (`z = +1,2674`), riêng 3 đặc trưng `otb_7`, `otb_14`, `otb_21` đã đóng góp `+63,51` phòng vào dự báo `220,82`. Dù còn trống lý thuyết `4,18` phòng dưới sức chứa `225`, mức trống này nhỏ hơn sai số trung bình `7,59` phòng của mô hình nên hệ thống khuyến nghị **nhận thêm `0` đơn** để tránh rủi ro quá tải phòng.

---

### 3.3.5. Xử lý văn bản: TF-IDF, Logistic (2 epoch), Softmax (1 epoch) và Lasso (1 epoch)

Ví dụ này dùng **4 đánh giá ngắn tự đặt** (chỉ phục vụ minh họa phép tính tay, không thuộc dữ liệu 20.491 review thật) để trình bày trọn vẹn cách biểu diễn TF-IDF và cơ chế cập nhật trọng số của ba mô hình phân loại/hồi quy văn bản.

#### Dữ liệu vào (4 đánh giá tự đặt và 1 đánh giá mới)

| Chỉ số | Nội dung văn bản | `Rating` | Nhãn `urgent` ($y_{\text{log}}$) | Nhãn `sentiment` |
|---:|---|---:|---:|---|
| 0 | `"dirty room"` | 2 | 1 (Khẩn) | Tiêu cực (lớp 0) |
| 1 | `"great staff"` | 5 | 0 (Không khẩn) | Tích cực (lớp 2) |
| 2 | `"dirty staff"` | 1 | 1 (Khẩn) | Tiêu cực (lớp 0) |
| 3 | `"ok room"` | 3 | 0 (Không khẩn) | Trung lập (lớp 1) |

Văn bản mới cần dự đoán thử sau khi cập nhật: `"dirty dirty room"`.

#### Bước 1: Tính tay ma trận TF-IDF

Từ vựng gồm $n = 5$ từ đơn xếp theo thứ tự bảng chữ cái: `['dirty', 'great', 'ok', 'room', 'staff']`. Theo cài đặt mặc định của `TfidfVectorizer` trong scikit-learn (`smooth_idf = True`, `norm = 'l2'`), trọng số nghịch đảo tần suất văn bản trên $m = 4$ tài liệu là:

$$\text{idf}(t) = \ln\left(\frac{1 + m}{1 + \text{df}(t)}\right) + 1$$

- Với `dirty`, `room`, `staff` ($\text{df} = 2$): $\text{idf} = \ln\left(\frac{1 + 4}{1 + 2}\right) + 1 = \ln(5/3) + 1 = 0,5108 + 1 = 1,5108$.
- Với `great`, `ok` ($\text{df} = 1$): $\text{idf} = \ln\left(\frac{1 + 4}{1 + 1}\right) + 1 = \ln(2,5) + 1 = 0,9163 + 1 = 1,9163$.

Vector TF-IDF của từng văn bản là $\text{tf}(t, d) \cdot \text{idf}(t)$ chia cho chuẩn $L_2$:
- Văn bản 0 (`"dirty room"`): vector thô `[1,5108; 0; 0; 1,5108; 0]`, chuẩn $L_2 = \sqrt{1,5108^2 + 1,5108^2} = 1,5108\sqrt{2} \Rightarrow x_0 = [1/\sqrt{2};\, 0;\, 0;\, 1/\sqrt{2};\, 0] = [0,7071;\; 0;\; 0;\; 0,7071;\; 0]$.
- Văn bản 1 (`"great staff"`): vector thô `[0; 1,9163; 0; 0; 1,5108]`, chuẩn $L_2 = \sqrt{1,9163^2 + 1,5108^2} = 2,4402 \Rightarrow x_1 = [0;\; 0,7853;\; 0;\; 0;\; 0,6191]$.
- Văn bản 2 (`"dirty staff"`): tương tự văn bản 0, $x_2 = [0,7071;\; 0;\; 0;\; 0;\; 0,7071]$.
- Văn bản 3 (`"ok room"`): đối xứng văn bản 1, $x_3 = [0;\; 0;\; 0,7853;\; 0,6191;\; 0]$.
- **Văn bản mới** (`"dirty dirty room"`, $\text{tf}(\text{dirty}) = 2,\, \text{tf}(\text{room}) = 1$): vector thô `[2×1,5108; 0; 0; 1×1,5108; 0]`, chuẩn $L_2 = 1,5108\sqrt{2^2 + 1^2} = 1,5108\sqrt{5} \Rightarrow x_{\text{mới}} = [2/\sqrt{5};\, 0;\; 0;\; 1/\sqrt{5};\, 0] = [0,8944;\; 0;\; 0;\; 0,4472;\; 0]$.

Ma trận TF-IDF $X$ ($4 \times 5$) thu được:

$$X = \begin{bmatrix} 0,7071 & 0 & 0 & 0,7071 & 0 \\ 0 & 0,7853 & 0 & 0 & 0,6191 \\ 0,7071 & 0 & 0 & 0 & 0,7071 \\ 0 & 0 & 0,7853 & 0,6191 & 0 \end{bmatrix}$$

#### Bước 2: Logistic Regression 2 epoch (`momentum = 0`, $\alpha = 0$, $\eta = 0,5$)

Nhãn mục tiêu $y = [1,\, 0,\, 1,\, 0]^\top$, khởi tạo $w^{(0)} = [0,\, 0,\, 0,\, 0,\, 0]^\top$, $b^{(0)} = 0$.

- **Epoch 1:**
  - $z = Xw^{(0)} + b^{(0)} = [0;\; 0;\; 0;\; 0] \Rightarrow p = \sigma(z) = [0,5;\; 0,5;\; 0,5;\; 0,5]$.
  - Hàm mất mát BCE: $J = -\frac{1}{4}\sum_{i=1}^4 \big[y_i \ln p_i + (1 - y_i)\ln(1 - p_i)\big] = -\ln(0,5) = 0,6931$.
  - Sai số $e = p - y = [-0,5;\; +0,5;\; -0,5;\; +0,5]$.
  - Đạo hàm $dw = \frac{1}{4} X^\top e$:
    - $dw_{\text{dirty}} = \frac{0,7071(-0,5) + 0,7071(-0,5)}{4} = -0,1768$
    - $dw_{\text{great}} = \frac{0,7853(+0,5)}{4} = +0,0982$
    - $dw_{\text{ok}} = \frac{0,7853(+0,5)}{4} = +0,0982$
    - $dw_{\text{room}} = \frac{0,7071(-0,5) + 0,6191(+0,5)}{4} = -0,0110$
    - $dw_{\text{staff}} = \frac{0,6191(+0,5) + 0,7071(-0,5)}{4} = -0,0110$
    - $db = \frac{-0,5 + 0,5 - 0,5 + 0,5}{4} = 0,0000$.
  - Cập nhật ($\eta = 0,5$, $w^{(1)} = w^{(0)} - 0,5\,dw$, $b^{(1)} = b^{(0)} - 0,5\,db$):
    $$w^{(1)} = [0,0884;\; -0,0491;\; -0,0491;\; 0,0055;\; 0,0055], \qquad b^{(1)} = 0,0000$$

- **Epoch 2:**
  - $z = Xw^{(1)} + b^{(1)}$:
    - $z_0 = 0,7071(0,0884) + 0,7071(0,0055) = 0,0664$, $\quad z_2 = 0,0664$
    - $z_1 = 0,7853(-0,0491) + 0,6191(0,0055) = -0,0351$, $\quad z_3 = -0,0351$
  - Xác suất: $p = \sigma(z) = [0,5166;\; 0,4912;\; 0,5166;\; 0,4912]$, mất mát giảm còn $J = 0,6681$.
  - Sai số $e = p - y = [-0,4834;\; 0,4912;\; -0,4834;\; 0,4912]$.
  - Đạo hàm: $dw = \frac{1}{4} X^\top e = [-0,1709;\; 0,0964;\; 0,0964;\; -0,0094;\; -0,0094]$, $db = \frac{2(-0,4834 + 0,4912)}{4} = 0,0039$.
  - Cập nhật:
    $$w^{(2)} = w^{(1)} - 0,5\,dw = [0,1738;\; -0,0973;\; -0,0973;\; 0,0102;\; 0,0102], \qquad b^{(2)} = 0 - 0,5(0,003904) = -0,0020\;(-0,001952)$$

- **Dự đoán văn bản mới `"dirty dirty room"`:**
  $$z_{\text{mới}} = x_{\text{mới}} \cdot w^{(2)} + b^{(2)} = 0,8944(0,1738) + 0,4472(0,0102) - 0,001952 = 0,1581$$
  $$p_{\text{mới}} = \frac{1}{1 + e^{-0,1581}} = 0,5394$$
  *(Ghi chú: tính với $b^{(2)} = -0,0020$ làm tròn 4 chữ số cho $z_{\text{mới}} = 0,1580$, vẫn cho $p_{\text{mới}} = 0,5394$).* Từ `dirty` có trọng số dương lớn nhất (`+0,1738`) nên đánh giá lặp lại `dirty` hai lần được đẩy lên xác suất khẩn `0,5394 > 0,5`.

#### Bước 3: Softmax Regression 1 epoch (`momentum = 0`, $\alpha = 0$, $\eta = 0,5$)

Mã hóa one-hot 3 lớp `[Tiêu cực (cột 0), Trung lập (cột 1), Tích cực (cột 2)]`:

$$Y = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}$$

- Khởi tạo $W^{(0)} = 0_{5\times 3}$, $b^{(0)} = [0,\, 0,\, 0] \Rightarrow Z = 0_{4\times 3}$, xác suất ban đầu $P_{ik} = \frac{e^0}{e^0 + e^0 + e^0} = \frac{1}{3} = 0,3333$ ở mọi ô, mất mát $J = -\frac{1}{4}\sum_{i=1}^4 \ln(1/3) = \ln 3 = 1,0986$.
- Hiệu số $E = P - Y$:
  $$E = \begin{bmatrix} -2/3 & 1/3 & 1/3 \\ 1/3 & 1/3 & -2/3 \\ -2/3 & 1/3 & 1/3 \\ 1/3 & -2/3 & 1/3 \end{bmatrix}$$
- Tính $dW = \frac{1}{4}X^\top E$ (ví dụ hàng `dirty`: $\frac{1}{4}[0,7071(-2/3) + 0,7071(-2/3);\; 0,7071(1/3) + 0,7071(1/3);\; 0,7071(1/3) + 0,7071(1/3)] = [-0,2357;\; 0,1179;\; 0,1179]$) và $db = \frac{1}{4}\sum_{i=1}^4 E_i = [-0,1667;\; 0,0833;\; 0,0833]$:

| Từ | $dW$ (Tiêu cực, Trung lập, Tích cực) | $W^{(1)} = -0,5\,dW$ |
|---|---|---|
| `dirty` | `[-0,2357;  0,1179;  0,1179]` | `[ 0,1179; -0,0589; -0,0589]` |
| `great` | `[ 0,0654;  0,0654; -0,1309]` | `[-0,0327; -0,0327;  0,0654]` |
| `ok` | `[ 0,0654; -0,1309;  0,0654]` | `[-0,0327;  0,0654; -0,0327]` |
| `room` | `[-0,0663; -0,0443;  0,1105]` | `[ 0,0331;  0,0221; -0,0553]` |
| `staff` | `[-0,0663;  0,1105; -0,0443]` | `[ 0,0331; -0,0553;  0,0221]` |

Và $b^{(1)} = -0,5\,db = [0,0833;\; -0,0417;\; -0,0417]$.

- **Dự đoán văn bản mới `"dirty dirty room"`:**
  $$z_{\text{mới}} = x_{\text{mới}} W^{(1)} + b^{(1)} = [0,2036;\; -0,0845;\; -0,1191]$$
  (Cụ thể: $z_{\text{Tiêu cực}} = 0,8944(0,1179) + 0,4472(0,0331) + 0,0833 = 0,2036$). Áp dụng hàm softmax:
  $$p_{\text{mới}} = \frac{[e^{0,2036},\; e^{-0,0845},\; e^{-0,1191}]}{e^{0,2036} + e^{-0,0845} + e^{-0,1191}} = [0,4042;\; 0,3031;\; 0,2927]$$
  Xác suất cao nhất thuộc về lớp **Tiêu cực** (`0,4042`), phù hợp với nội dung chứa `dirty` lặp lại hai lần.

#### Bước 4: Lasso Regression 1 epoch với ngưỡng mềm (`soft-threshold`)

Sử dụng nhãn số sao $y = [2,\, 5,\, 1,\, 3]^\top$, tham số $\alpha = 0,03$, $\eta = 0,5$, `momentum = 0`.

1. **Chuẩn hóa nhãn theo `src/train_lasso.py`:**
   $$\bar{y} = \frac{2 + 5 + 1 + 3}{4} = 2,75, \qquad s_y = \sqrt{\frac{(-0,75)^2 + 2,25^2 + (-1,75)^2 + 0,25^2}{4}} = 1,4790$$
   $$y' = \frac{y - 2,75}{1,479020} = [-0,5071;\; 1,5213;\; -1,1832;\; 0,1690]$$
2. **Đạo hàm phần MSE tại $w^{(0)} = 0, b^{(0)} = 0$ ($\hat{y} = 0 \Rightarrow e = -y'$):**
   $$dw = \frac{1}{4} X^\top (-y') = [0,2988;\; -0,2987;\; -0,0332;\; 0,0635;\; -0,0263], \qquad db = \frac{1}{4}\sum (-y'_i) = 0$$
3. **Bước cập nhật gradient và áp ngưỡng mềm (`soft-threshold`):** ngưỡng cắt L1 là $\eta \cdot \alpha = 0,5 \times 0,03 = 0,015$.
   $$w_{\text{trước}} = w^{(0)} - 0,5\,dw = [-0,1494;\; 0,1493;\; 0,0166;\; -0,0317;\; 0,0132]$$
   $$w_{\text{sau},\,j} = \text{sign}(w_{\text{trước},\,j})\,\max\big(|w_{\text{trước},\,j}| - 0,015,\; 0\big)$$

| Từ | $dw$ | $w_{\text{trước}} = -0,5\,dw$ | So với ngưỡng $0,015$ | $w_{\text{sau}}$ | Giải thích |
|---|---:|---:|---|---:|---|
| `dirty` | 0,2988 | -0,1494 | $\|-0,1494\| > 0,015$ | -0,1344 | Giữ âm (kéo sao xuống) |
| `great` | -0,2987 | 0,1493 | $\|0,1493\| > 0,015$ | 0,1343 | Giữ dương (kéo sao lên) |
| `ok` | -0,0332 | 0,0166 | $\|0,0166\| > 0,015$ | 0,0016 | Giữ dương rất nhỏ |
| `room` | 0,0635 | -0,0317 | $\|-0,0317\| > 0,015$ | -0,0167 | Giữ âm nhỏ |
| **`staff`** | **-0,0263** | **0,0132** | **$\|0,0132\| \le 0,015$** | **0,0000** | **Về đúng 0 vì xuất hiện ở cả 5 sao và 1 sao** |

4. **Đổi về đơn vị sao gốc và dự đoán `"dirty dirty room"`:**
   - Hệ số ở thang gốc: $\text{coef} = w_{\text{sau}} \cdot s_y$, $\text{intercept} = b \cdot s_y + \bar{y} = 0 + 2,75 = 2,75$.
   - Dự đoán văn bản mới:
     $$\hat{y}_{\text{mới}} = \big(x_{\text{mới}} \cdot w_{\text{sau}}\big) \cdot s_y + 2,75 = \big(0,8944(-0,1344) + 0,4472(-0,0167)\big) \times 1,479020 + 2,75 = -0,1889 + 2,75 = 2,5611\text{ sao}$$
   *(Ghi chú: kết quả `2,5611` tính từ các hệ số chưa làm tròn; nếu thay các số đã làm tròn 4 chữ số in ở trên thì ra `2,5612`, lệch `0,0001`).* Do từ `staff` xuất hiện đều ở cả review tốt lẫn review xấu, tín hiệu ròng của nó yếu hơn ngưỡng $\eta\alpha = 0,015$ nên bị `soft-threshold` triệt tiêu về đúng `0`, trong khi `dirty` kéo điểm từ trung bình `2,75` xuống còn `2,5611` sao.

---

### 3.3.6. Phân tích thành phần chính (PCA) 2 chiều trên dữ liệu TF-IDF thật

Ví dụ này minh họa đầy đủ 4 bước của thuật toán `PrincipalComponents` (`src/train_pca.py`) trong không gian 2 chiều để giải phương trình đặc trưng bằng tay.

#### Dữ liệu vào

Trích giá trị TF-IDF thật (bộ đặc trưng của `chu_de_phan_nan`) trên 2 từ `dirty` ($x_1$) và `room` ($x_2$) của 4 đánh giá 1–2 sao đầu tiên trong tập huấn luyện có chứa cả hai từ (chỉ số review `45, 88, 99, 176`):

| STT | Chỉ số review | TF-IDF `dirty` ($x_1$) | TF-IDF `room` ($x_2$) |
|---:|---:|---:|---:|
| 1 | 45 | 0,0502 | 0,0816 |
| 2 | 88 | 0,0670 | 0,2723 |
| 3 | 99 | 0,0802 | 0,1303 |
| 4 | 176 | 0,0678 | 0,2205 |

#### Bước 1: Tính trung bình cột và ma trận độ lệch

Vector trung bình từng cột $\mu = \frac{1}{4}\sum_{i=1}^4 x_i$:
$$\mu_1 = \frac{0,0502 + 0,0670 + 0,0802 + 0,0678}{4} = 0,0663, \qquad \mu_2 = \frac{0,0816 + 0,2723 + 0,1303 + 0,2205}{4} = 0,1762$$

Ma trận độ lệch $\bar{X} = X - \mu$:

$$\bar{X} = \begin{bmatrix} -0,0161 & -0,0946 \\ 0,0007 & 0,0961 \\ 0,0139 & -0,0458 \\ 0,0015 & 0,0443 \end{bmatrix}$$

#### Bước 2: Ma trận hiệp phương sai $C$

Theo công thức $C = \frac{1}{m - 1}\bar{X}^\top \bar{X} = \frac{1}{3}\bar{X}^\top \bar{X}$:

$$C = \begin{bmatrix} 0,00015155 & 0,00034035 \\ 0,00034035 & 0,00741438 \end{bmatrix}$$

*(Ghi chú: các giá trị $\bar{X}$ và $C$ ở trên được tính từ số thực chính xác trước khi làm tròn 4 chữ số của $X$; nếu tính trực tiếp từ bảng $X$ đã làm tròn 4 chữ số thì $\bar{X}_{32} = -0,0459$ và $C_{11} = 0,00015172$, $C_{12} = 0,00033959$, $C_{22} = 0,00741789$, sai lệch khoảng $3\times 10^{-6}$).*

#### Bước 3: Giải phương trình đặc trưng tìm trị riêng và vector riêng

Phương trình đặc trưng $\det(C - \lambda I) = 0$:

$$\det\begin{bmatrix} 0,00015155 - \lambda & 0,00034035 \\ 0,00034035 & 0,00741438 - \lambda \end{bmatrix} = 0 \iff \lambda^2 - \text{tr}(C)\,\lambda + \det(C) = 0$$

Thay số:
- $\text{tr}(C) = 0,00015155 + 0,00741438 = 0,00756593$
- $\det(C) = (0,00015155)(0,00741438) - (0,00034035)^2 = 1,12365 \times 10^{-6} - 1,15838 \times 10^{-7} = 1,00781 \times 10^{-6}$
- $\Delta = \text{tr}(C)^2 - 4\det(C) = 5,72433 \times 10^{-5} - 4,03124 \times 10^{-6} = 5,32121 \times 10^{-5} \Rightarrow \sqrt{\Delta} = 0,00729466$

Hai trị riêng thu được:
$$\lambda_1 = \frac{0,00756593 + 0,00729466}{2} = 0,00743029 \quad \left(\text{tỷ lệ } \frac{\lambda_1}{\lambda_1 + \lambda_2} = 0,9821 \text{ hay } 98,21\%\right)$$
$$\lambda_2 = \frac{0,00756593 - 0,00729466}{2} = 0,00013564 \quad \left(\text{tỷ lệ } \frac{\lambda_2}{\lambda_1 + \lambda_2} = 0,0179 \text{ hay } 1,79\%\right)$$

Tìm vector riêng từ $(C - \lambda_k I) v_k = 0$ và chuẩn hóa $\|v_k\|_2 = 1$ (quy ước dấu của `src/train_pca.py`: phần tử có trị tuyệt đối lớn nhất mang dấu dương):
- Với $\lambda_1 = 0,00743029$: $(0,00015155 - 0,00743029)v_{11} + 0,00034035\,v_{12} = 0 \Rightarrow v_{11} = \frac{0,00034035}{0,00727874}v_{12} = 0,04676\,v_{12}$. Chuẩn hóa độ dài 1 (và chọn $v_{12} > 0$):
  $$v_1 = [0,0467;\; 0,9989]^\top$$
- Với $\lambda_2 = 0,00013564$: trực giao với $v_1$ (và chọn $v_{21} > 0$):
  $$v_2 = [0,9989;\; -0,0467]^\top$$

Ma trận thành phần chính $W$ ($2 \times 2$, mỗi hàng là một vector riêng):

$$W = \begin{bmatrix} 0,0467 & 0,9989 \\ 0,9989 & -0,0467 \end{bmatrix}$$

#### Bước 4: Chiếu dữ liệu sang không gian thành phần chính $Z = \bar{X} W^\top$

Ví dụ cho dòng đầu tiên (review 45):
$$z_{11} = (-0,0161)(0,0467) + (-0,0946)(0,9989) = -0,00075 - 0,09450 = -0,0952$$
$$z_{12} = (-0,0161)(0,9989) + (-0,0946)(-0,0467) = -0,01608 + 0,00442 = -0,0117$$

| Chỉ số review | Độ lệch $(\bar{x}_1,\; \bar{x}_2)$ | Tọa độ chiếu $PC1$ ($z_1$) | Tọa độ chiếu $PC2$ ($z_2$) |
|---:|---|---:|---:|
| 45 | `(-0,0161; -0,0946)` | -0,0952 | -0,0117 |
| 88 | `( 0,0007;  0,0961)` | 0,0960 | -0,0038 |
| 99 | `( 0,0139; -0,0458)` | -0,0451 | 0,0160 |
| 176 | `( 0,0015;  0,0443)` | 0,0443 | -0,0006 |

*(Ghi chú: tọa độ trong bảng tính từ số chưa làm tròn; nhân lại bằng $\bar{X}$ và $W$ làm tròn 4 chữ số có thể lệch ở chữ số cuối).*

**Giải thích đầu ra:** Trong 4 đánh giá này, TF-IDF của `room` biến thiên mạnh hơn rất nhiều so với `dirty` (phương sai `0,007414` so với `0,000152`). Vì vậy trục chính thứ nhất $PC1 = [0,0467;\; 0,9989]$ bám gần như sát hướng của từ `room` và giữ tới **98,21%** tổng phương sai của hai cột, còn $PC2$ nắm phần biến thiên còn lại (`1,79%`) chủ yếu theo hướng `dirty`.

---

### 3.3.7. Một đánh giá thật của tập validation qua toàn bộ Chức năng 2

Ví dụ này theo dõi một đánh giá thật thuộc tập `val` đi qua toàn bộ 5 mô hình đã chốt của Chức năng 2: `review_khan`, `cam_xuc`, `so_sao`, `chu_de_phan_nan` và `luat_chu_de`.

#### Dữ liệu vào và bước làm sạch văn bản (`normalize_text`)

- **Dữ liệu gốc:** review dòng `1783` trong tập `val`, nhãn thật **`Rating = 1`** $\Rightarrow$ `urgent = 1` (cần phản hồi gấp), `sentiment = Tieu_cuc`.
- **Nội dung gốc:** `"not worth budget stayed hotel 4 boys week summer, parking aweful, n't mind keeping shoes time hotel, dirty bad town,"`
- **Làm sạch (`src/clean.py`):** quy tắc chuẩn hóa phủ định `(r"n't\b", " not")` chuyển cụm `"n't mind"` thành `"not mind"` (nếu không chuẩn hóa, bộ tách từ mặc định sẽ bỏ mất token `"n't"` và làm mất dấu hiệu phủ định). Văn bản sau chuẩn hóa (gồm 20 từ, giữ nguyên lỗi chính tả `"aweful"` của người viết):
  `"not worth budget stayed hotel 4 boys week summer, parking aweful, not mind keeping shoes time hotel, dirty bad town,"`

```mermaid
flowchart LR
    R["Review dòng 1783 (Rating = 1) | 'n't mind' -> 'not mind'"]
    M7["review_khan (Logistic): z = 1,8488 -> p = 0,8640 > 0,5211 -> Cờ: Khẩn"]
    M8["cam_xuc (Softmax): z = [-0,9163; 1,1331; -0,2168] -> Tiêu cực (0,7204)"]
    M9["so_sao (Lasso + Clip): TF-IDF + 4 biến khen-chê -> 1,60 sao"]
    M10["chu_de_phan_nan (PCA 8 trục): Lớn nhất PC5 (+0,0964)"]
    M11["luat_chu_de (Logistic trên 8 PC): z = 1,2659 -> p = 0,7800 (ảnh hưởng PC5 = 0)"]
    R --> M7
    R --> M8
    R --> M9
    R --> M10 --> M11
```

#### Bài 7: Cờ cần phản hồi gấp (`review_khan` — Logistic Regression)

Sau `TfidfVectorizer` (10.000 đặc trưng unigram + bigram, `sublinear_tf = True`), văn bản này có **20** đặc trưng khác 0. Bảng dưới liệt kê 12 đặc trưng có đóng góp $|w_j x_j|$ lớn nhất:

| Đặc trưng | Giá trị TF-IDF ($x$) | Hệ số ($w$) | Tích ($w \times x$) |
|---|---:|---:|---:|
| `dirty` | 0,2350 | 3,9896 | +0,9374 |
| `not` | 0,1147 | 6,1818 | +0,7093 |
| `bad` | 0,1679 | 3,2944 | +0,5531 |
| `not worth` | 0,2552 | 2,0832 | +0,5317 |
| `worth` | 0,1705 | -0,9503 | -0,1621 |
| `summer` | 0,2700 | -0,5768 | -0,1557 |
| `shoes` | 0,3029 | 0,4928 | +0,1493 |
| `mind` | 0,2191 | -0,6697 | -0,1467 |
| `town` | 0,2105 | -0,5331 | -0,1122 |
| `time` | 0,1144 | -0,8641 | -0,0989 |
| `not mind` | 0,2719 | -0,2334 | -0,0634 |
| `boys` | 0,3119 | -0,1886 | -0,0588 |

Tổng 12 tích đầu bằng `+2,0830`, cộng thêm 8 đặc trưng nhỏ còn lại (`-0,1393`) cho $\sum_{j=1}^{20} w_j x_j = 1,9437$ (`1,943681`). Cộng hệ số chặn $b = -0,0949$ (`-0,094856`):
$$z = 1,943681 - 0,094856 = 1,848825 \approx 1,8488$$
$$p = \sigma(1,848825) = \frac{1}{1 + e^{-1,848825}} = 0,863989 \approx 0,8640$$

Vì $p = 0,8640 > 0,5211$ (ngưỡng chọn trên validation), mô hình gắn cờ **Khẩn** (`urgent = 1`), khớp nhãn thật (`Rating = 1`). Các từ khóa tiêu cực `dirty`, `not`, `bad`, `not worth` đóng góp tổng cộng `+2,7315`, áp đảo phần còn lại.

#### Bài 8: Phân loại cảm xúc 3 mức (`cam_xuc` — Softmax Regression)

Tương tự qua `TfidfVectorizer` (10.000 đặc trưng) rồi nhân ma trận trọng số $W$ và cộng bias $b = [0,1448;\; 0,1293;\; -0,2741]$ theo thứ tự lớp `[Tích cực, Tiêu cực, Trung lập]`:
$$z = [-0,9163;\; 1,1331;\; -0,2168]$$

Chuẩn hóa ổn định số học bằng cách trừ $\max(z) = 1,1331$ rồi lấy hàm mũ $\exp(z_k - 1,1331)$:
- Tích cực: $e^{-0,9163 - 1,1331} = e^{-2,0494} = 0,1288$
- Tiêu cực: $e^{1,1331 - 1,1331} = e^{0} = 1,0000$
- Trung lập: $e^{-0,2168 - 1,1331} = e^{-1,3499} = 0,2593$

Tổng $= 0,1288 + 1,0000 + 0,2593 = 1,3881$. Chia từng số cho tổng:
$$p = \left[\frac{0,1288}{1,3881},\; \frac{1,0000}{1,3881},\; \frac{0,2593}{1,3881}\right] = [0,0928;\; 0,7204;\; 0,1868]$$

Lớp có xác suất cao nhất là **Tiêu cực** (`0,7204`), khớp hoàn toàn với nhãn thật.

#### Bài 9: Dự đoán số sao (`so_sao` — Lasso Regression + cắt `[1, 5]`)

Bộ đặc trưng `TextFeatures` ghép 10.000 cột TF-IDF (`sublinear_tf = False`) với 4 chỉ số nhóm `them_khen_che` tính từ từ điển Hu & Liu trên 20 từ của review (`worth` thuộc từ điển khen; `aweful`, `dirty`, `bad` thuộc từ điển chê):
- `ty_le_khen` $= 1/20 = 0,05$, chia chuẩn `0,3500` $\Rightarrow x = 0,1429$.
- `ty_le_che` $= 3/20 = 0,15$, chia chuẩn `0,1513` $\Rightarrow x = 0,9916$.
- `lan_lon_khen_che` $= \min(1, 3)/20 = 0,05$, chia chuẩn `0,1041` $\Rightarrow x = 0,4805$.
- `can_bang_khen_che` $= (1 - 3)/(1 + 3) = -0,5000$, chia chuẩn `1,0000` $\Rightarrow x = -0,5000$.

*(Ghi chú: các số chia chuẩn ở trên đã làm tròn 4 chữ số, còn $x$ tính từ số chưa làm tròn; chia lại bằng số in ra có thể lệch ở chữ số thứ tư).*

Tổng cộng có **24** đặc trưng khác 0. Bảng 12 đặc trưng có $|w_j x_j|$ lớn nhất:

| Đặc trưng | Giá trị $x$ | Hệ số $w$ | Tích ($w \times x$) |
|---|---:|---:|---:|
| `can_bang_khen_che` | -0,5000 | 1,2099 | -0,6050 |
| `not worth` | 0,2540 | -1,8981 | -0,4821 |
| `dirty` | 0,2338 | -1,3495 | -0,3155 |
| `not` | 0,1349 | -2,0450 | -0,2758 |
| `ty_le_che` | 0,9916 | 0,2072 | +0,2055 |
| `lan_lon_khen_che` | 0,4805 | 0,2488 | +0,1196 |
| `time hotel` | 0,2957 | -0,3675 | -0,1087 |
| `summer` | 0,2686 | 0,3637 | +0,0977 |
| `mind` | 0,2181 | 0,4411 | +0,0962 |
| `bad` | 0,1671 | -0,4906 | -0,0820 |
| `time` | 0,1139 | 0,5855 | +0,0667 |
| `boys` | 0,3104 | 0,1832 | +0,0569 |

Tổng 12 tích đầu là `-1,2265`, cộng 12 đặc trưng còn lại (`+0,1096`) cho $\sum w_j x_j = -1,1169$ (`-1,116948`). Cộng hệ số chặn $b = 2,7195$ (`2,719483`):
$$\hat{y} = -1,116948 + 2,719483 = 1,602535$$
Cắt về khoảng hợp lệ `[1, 5]` qua `ClipRegressor` vẫn là `1,6025` $\approx \mathbf{1,60}$ sao (sát với `Rating = 1` thực tế).

#### Bài 10 và Bài 11: Chủ đề phàn nàn (`chu_de_phan_nan`) và Luật chủ đề (`luat_chu_de`)

1. **Biểu diễn TF-IDF cho PCA (`theme_vectorizer`):** bỏ các từ dừng tiếng Anh (như `not`), giữ tối đa 1.000 từ (`min_df = 5`), thu được 11 từ khác 0 trong từ điển của mô hình:
   `bad` (`0,2263`), `budget` (`0,4298`), `dirty` (`0,2806`), `hotel` (`0,2268`), `mind` (`0,3652`), `parking` (`0,3364`), `stayed` (`0,1777`), `time` (`0,1891`), `town` (`0,3908`), `week` (`0,2833`), `worth` (`0,2951`).
2. **Chiếu lên 8 thành phần chính (`chu_de_phan_nan`):** điểm PCA thu được (không chuẩn hóa):

| Thành phần | Điểm PCA ($z_j$) | Hệ số `luat_chu_de` ($w_j$) | Tích ($w_j \times z_j$) | Mức ảnh hưởng trong ứng dụng |
|---|---:|---:|---:|---:|
| PC1 | -0,1020 | -0,366 | +0,0373 | 0,000 |
| PC2 | -0,1377 | 7,372 | -1,0153 | 0,387 |
| PC3 | -0,1162 | -3,124 | +0,3630 | 0,000 |
| PC4 | -0,0584 | -6,658 | +0,3887 | 0,000 |
| **PC5** | **+0,0964** | **-1,496** | **-0,1441** | **0,000** |
| PC6 | +0,0424 | 10,754 | +0,4558 | 0,431 |
| PC7 | +0,0881 | 2,896 | +0,2552 | 0,111 |
| PC8 | +0,0643 | 1,892 | +0,1217 | 0,071 |

3. **Dự đoán xác suất khẩn từ 8 chủ đề (`luat_chu_de` — Logistic Regression):**
   - Cộng 8 tích $w_j z_j$ trên:
     $$\sum_{j=1}^8 w_j z_j = 0,0373 - 1,0153 + 0,3630 + 0,3887 - 0,1441 + 0,4558 + 0,2552 + 0,1217 = 0,4623$$
   - Cộng hệ số chặn $b = 0,8036$ (`0,803631`):
     $$z = 0,462298 + 0,803631 = 1,265929 \approx 1,2659 \implies p = \frac{1}{1 + e^{-1,265929}} = 0,780045 \approx 0,7800$$
   *(Ghi chú: nếu nhân trực tiếp cột điểm PCA làm tròn 4 chữ số với hệ số làm tròn 3 chữ số trong bảng, tổng tích bằng `0,4626`, cộng $b = 0,8036$ cho $z = 1,2662$ và $p = 0,7801$, lệch `0,0001` ở bước làm tròn).*

4. **Giải thích đầu ra và lưu ý về PC5:**
   - Khi phân nhóm chủ đề phàn nàn trong ứng dụng (`ReviewPage.show_themes`), mỗi đánh giá tiêu cực được gán vào chủ đề có điểm PCA lớn nhất: ở đây **PC5** lớn nhất (`+0,0964`) nên đánh giá 1783 được xếp vào **Chủ đề 5 (PC5)** (đầu dương của PC5 tập trung vào cảm nhận chung về khách sạn/địa điểm/đêm nghỉ như `hotel, place, nice, night, stay`).
   - Tuy nhiên, mức ảnh hưởng của từng chủ đề trong ứng dụng được tính từ `luat_chu_de` bằng $\max(w_j\sqrt{\lambda_j},\, 0)$ rồi chuẩn hóa tổng bằng `1`. Vì hệ số của `PC5` trong `luat_chu_de` mang dấu âm (`-1,496`, không đẩy xác suất khẩn tăng lên so với các chủ đề phàn nàn trực tiếp về vệ sinh, thái độ hay phòng bẩn như `PC6` và `PC2`), **PC5 có mức ảnh hưởng bằng `0`** (chỉ 4 chủ đề `PC6: 0,431`, `PC2: 0,387`, `PC7: 0,111`, `PC8: 0,071` có mức ảnh hưởng dương). Mức ảnh hưởng này là con số chung của mô hình, khác với đóng góp $w_j \times z_j$ của riêng review 1783: ở đây `PC2` đóng góp $-1,0153$ và `PC5` đóng góp $-0,1441$ nên kéo xác suất khẩn xuống, còn sáu thành phần kia đóng góp dương. Tổng tám tích ($0,4623$) cộng hệ số chặn $b = 0,8036$ cho `luat_chu_de` dự đoán xác suất khẩn $p = 0,7800$.
