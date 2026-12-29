### Phân loại thời điểm hủy với Random Forest

#### Mô tả dữ liệu đầu vào

Bài toán phân loại một đơn đã hủy (`is_canceled = 1`) sẽ hủy ở thời điểm nào: `Sat_ngay` (sát ngày), `Vua` (vừa) hay `Som` (sớm). Dữ liệu chạy tay là 9 đơn thật lấy từ tập train của bảng đã tiền xử lý `bookings_clean`: rút ngẫu nhiên 2 đơn `Sat_ngay`, 4 đơn `Som`, 3 đơn `Vua` (`random_state = 0`). Hạt giống lấy mẫu 0 và `random_state` 20 của rừng được chọn bằng cách duyệt `HAT_MAU` từ 0, với mỗi giá trị duyệt `random_state` từ 0, lấy cặp đầu tiên thỏa: mỗi mẫu bootstrap có đủ 3 lớp, mỗi cây có ít nhất 2 nút chia, cả 7 đặc trưng đều được rút ở ít nhất một nút, và cây sâu nhất đạt `max_depth` = 3.

Nhãn `cancel_timing` do `src/labels.py` tạo từ `cancel_gap` = số ngày từ ngày hủy đến ngày đến dự kiến. Với đơn `is_canceled = 1`, đặt $gap = \text{ngày đến} - \text{ngày hủy}$ (ngày); trường hợp `reservation_status` là `No-Show` được xếp `Sat_ngay`:

$$y = \begin{cases} \text{Sát ngày} & \text{nếu } gap \le 7 \text{ hoặc No-Show} \\ \text{Vừa} & \text{nếu } 8 \le gap \le 30 \\ \text{Sớm} & \text{nếu } gap > 30 \end{cases}$$

Hai mốc lấy từ `src/config.py`: `LATE_DAYS` = 7 và `EARLY_DAYS` = 30. Trong `bookings_clean`, `cancel_gap` đã tính sẵn; `reservation_status_date` bị bỏ vì là cột rò rỉ. Bảng @bang-rf-du-lieu ghi chỉ số dòng và nhãn của 9 đơn. Cả 9 đơn đều theo nhánh `cancel_gap` (không đơn nào là No-Show). Thứ tự ba lớp theo `classes_` của mô hình là `Sat_ngay`, `Som`, `Vua` (xếp theo bảng chữ cái), mọi vector trong tài liệu ghi theo thứ tự này.

Bảng: 9 đơn train và nhãn thời điểm hủy {#bang-rf-du-lieu cot=1,1.8,2,2.6,3.4}
| Đơn | Dòng trong bảng | `cancel_gap` | `cancel_timing` | `deposit_type` |
|---|---:|---|---:|---|
| D1 | 8365 | 128 | Som | No Deposit |
| D2 | 10108 | 134 | Som | No Deposit |
| D3 | 12887 | 61 | Som | No Deposit |
| D4 | 52177 | 26 | Vua | No Deposit |
| D5 | 60131 | 5 | Sat_ngay | No Deposit |
| D6 | 63085 | 14 | Vua | No Deposit |
| D7 | 65932 | 75 | Som | No Deposit |
| D8 | 68173 | 0 | Sat_ngay | No Deposit |
| D9 | 71093 | 21 | Vua | No Deposit |

Các đơn đi qua đúng bước `prep` của mô hình chốt: cột số giữ nguyên (cây không cần chuẩn hóa), `country` được điền `Unknown` nếu thiếu rồi One-hot Encoding cùng 8 cột phân loại còn lại. Sau biến đổi có 69 đặc trưng; bản chạy tay giữ bảy đặc trưng gồm sáu đặc trưng đứng đầu theo `feature_importances_` của mô hình chốt và `total_guests`: $x_1$ `lead_time`, $x_2$ `adr`, $x_3$ `total_nights`, $x_4$ `distribution_channel_TA/TO`, $x_5$ `total_of_special_requests`, $x_6$ `market_segment_Online TA`, $x_7$ `total_guests`. Với One-hot Encoding:

$$x_4 = \begin{cases} 1 & \text{nếu kênh phân phối là TA/TO} \\ 0 & \text{nếu khác} \end{cases} \qquad x_6 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}$$

Bảng: 9 đơn train và bảy đặc trưng sau tiền xử lý {#bang-rf-dac-trung cot=0.9,1.9,1.3,1.4,1.2,1.35,1.45,1.5,1.8}
| Đơn | $x_1$ lead_time | $x_2$ adr | $x_3$ số đêm | $x_4$ TA/TO | $x_5$ yêu cầu | $x_6$ Online TA | $x_7$ số khách | $y$ |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| D1 | 289 | 64 | 3 | 1 | 0 | 0 | 2 | Som |
| D2 | 134 | 26 | 14 | 1 | 0 | 0 | 2 | Som |
| D3 | 151 | 151 | 7 | 1 | 0 | 0 | 2 | Som |
| D4 | 77 | 116,1 | 3 | 1 | 0 | 1 | 2 | Vua |
| D5 | 28 | 148,91 | 10 | 1 | 1 | 1 | 1 | Sat_ngay |
| D6 | 19 | 88 | 2 | 1 | 1 | 1 | 2 | Vua |
| D7 | 77 | 101,25 | 4 | 0 | 1 | 0 | 2 | Som |
| D8 | 68 | 110 | 3 | 0 | 0 | 0 | 1 | Sat_ngay |
| D9 | 170 | 117 | 2 | 1 | 0 | 1 | 2 | Vua |

Bảng: Tham số của mô hình đã chốt và của bản chạy tay {#bang-rf-tham-so cot=4.8,2.3,2.1,6.8}
| Tham số | Mô hình đã chốt | Chạy tay | Ghi chú |
|---|---|---|---|
| `n_estimators` | 100 | 3 | Giảm còn 3 cây để chạy tay |
| `max_depth` | 12 | 3 | Giảm vì chỉ có 9 đơn |
| `max_features` | 0,33 | 0,33 | Giữ; $m = \text{floor}(0{,}33 \times 69) = 22$ ở mô hình chốt, $m = \text{floor}(0{,}33 \times 7) = 2$ ở bản chạy tay |
| `criterion` | gini | gini | Giữ nguyên (Gini Gain) |
| `min_samples_split` | 2 | 2 | Giữ nguyên |
| `min_samples_leaf` | 2 | 2 | Giữ nguyên |
| `min_impurity_decrease` | 0,0 | 0,0 | Giữ nguyên |
| `class_weight` | balanced | balanced | Giữ nguyên; trọng số tính trên mẫu bootstrap từng cây |
| `voting` | soft | soft | Giữ nguyên; Hard Voting của tài liệu nêu ở Bước 3 để so sánh |
| `random_state` | 42 | 20 | Chọn để 3 cây chia được và mỗi bootstrap đủ 3 lớp |

Mọi phép tính dùng số chưa làm tròn, kết quả viết ra làm tròn 4 chữ số thập phân. Nếu nhân lại từ các số đã làm tròn, chữ số cuối có thể lệch 1 đơn vị.

#### Bước 1: Tạo mẫu Bootstrap

Với mỗi cây thứ $b$, mã nguồn lấy mẫu Bootstrap bằng cách rút ngẫu nhiên có hoàn lại đúng $N = 9$ dòng từ $N$ dòng train: lần rút thứ $r$ chọn dòng $i_r^{(b)}$ độc lập, mỗi dòng có xác suất $1/N$:

$$i_r^{(b)} \sim \text{Uniform}\{1, \ldots, N\}, \qquad r = 1, \ldots, N, \quad \text{rút có hoàn lại}$$

Vì lấy có hoàn lại, một đơn có thể xuất hiện nhiều lần, đơn khác không xuất hiện lần nào và bị bỏ khỏi cây đó. Mã nguồn `RandomForest.fit` tạo $B = 3$ bộ sinh số bằng `SeedSequence(20).spawn(3)`; với mỗi cây, `default_rng(seed)` lần lượt gọi `integers(0, 9, size=9)` để có chỉ số dòng 0..8 (tương ứng D1..D9), rồi gọi `integers(2**31)` để lấy `random_state` cho cây. Bảng @bang-rf-bootstrap ghi đủ 9 lần rút, các đơn xuất hiện và các đơn bị bỏ.

Bảng: Ba mẫu Bootstrap của ba cây {#bang-rf-bootstrap cot=1.0,2.4,4.1,3.1,1.85,1.8}
| Cây | `random_state` cây | 9 lần rút | Đơn xuất hiện (số lần) | Đơn bị bỏ | Tỷ lệ đơn khác nhau |
|:---:|---|---|---|---|---|
| 1 | 2077350636 | D7, D2, D6, D2, D5, D9, D5, D2, D5 | D2×3, D5×3, D6, D7, D9 | D1, D3, D4, D8 | 5/9 = 0,5556 |
| 2 | 610234345 | D7, D5, D7, D6, D8, D1, D7, D3, D2 | D1, D2, D3, D5, D6, D7×3, D8 | D4, D9 | 7/9 = 0,7778 |
| 3 | 296773877 | D1, D8, D4, D6, D2, D1, D3, D9, D4 | D1×2, D2, D3, D4×2, D6, D8, D9 | D5, D7 | 7/9 = 0,7778 |

#### Bước 2: Dựng ba cây độc lập

**Trọng số lớp.** Mô hình chốt dùng `class_weight = balanced` — đây là phần mở rộng của mã nguồn so với tài liệu (bài phân loại của tài liệu dùng trọng số 1 cho mọi mẫu). Với mẫu bootstrap của cây $b$, gọi $m = 9$ là số dòng bootstrap, $K = 3$ là số lớp, $m_c$ là số dòng lớp $c$ trong mẫu bootstrap của cây đó:

$$w_c = \frac{m}{K \cdot m_c}$$

Mỗi dòng lớp $c$ có trọng số $w_c$; tổng trọng số của lớp $c$ trong cả cây là $m_c \cdot w_c = m/K = 3$, nên tổng trọng số các lớp bằng nhau và tổng trọng số cả cây $W_\text{gốc} = m = 9$. Trong một nút $S$, gọi $W_c(S)$ là tổng trọng số các dòng lớp $c$ trong $S$ và $W(S)$ là tổng trọng số của nút; tỷ lệ lớp dùng trong Gini là:

$$p_c(S) = \frac{W_c(S)}{W(S)}, \qquad Gini(S) = 1 - \sum_{c=1}^{3} p_c(S)^2$$

Thuộc tính liên tục (và cột One-hot 0/1) được chia nhị phân thành $x_j \le t$ (nhánh trái) và $x_j > t$ (nhánh phải). Với thuộc tính $j$ tại nút $S$, sắp các dòng theo $x_j$ tăng dần; chỉ xét điểm cắt làm mỗi nhánh có ít nhất `min_samples_leaf` = 2 dòng và hai giá trị liền kề khác nhau $a < b$, đặt $t = (a+b)/2$:

$$t = \frac{a + b}{2}, \qquad GG(S;\ j, t) = Gini(S) - \frac{W(S_\text{trái})}{W(S)}\,Gini(S_\text{trái}) - \frac{W(S_\text{phải})}{W(S)}\,Gini(S_\text{phải})$$

Hai tỷ số $W(S_v)/W(S)$ là trọng số theo tổng trọng số của nhánh, nên nhánh thuần nhưng ít trọng số không lấn át nhánh còn lại. Tài liệu (buổi 13) chọn ngẫu nhiên $m$ trong $n$ đặc trưng ở mỗi nút, với bài phân loại thường dùng $m \approx \sqrt{n}$; mô hình chốt dùng `max_features = 0,33`, tức $m = \text{floor}(0{,}33 \cdot 7) = 2$ đặc trưng ở bản chạy tay và $m = 22$ ở mô hình chốt (69 đặc trưng). Mã nguồn tạo một rng cho mỗi cây từ `random_state` của cây và gọi `rng.choice(7, 2, replace=False)` tại mỗi nút khi nút được xử lý theo chiều sâu, nhánh trái trước. Mỗi nút dừng thành lá khi: $Gini(S) \le 10^{-12}$ (thuần khiết); độ sâu $\ge$ `max_depth` = 3; số dòng $n <$ `min_samples_split` = 2; hoặc $n < 2 \times$ `min_samples_leaf` = 4; sau khi xét ngưỡng, nút cũng dừng nếu không có ứng viên nào cho $GG > 10^{-12}$ (vì `min_impurity_decrease` = 0). Thuộc tính được rút nhưng không có trong bảng ứng viên là thuộc tính không có ngưỡng hợp lệ tại nút đó (mọi giá trị bằng nhau hoặc điểm cắt duy nhất vi phạm `min_samples_leaf`).

Bảng: Trọng số lớp của ba cây {#bang-rf-trong-so cot=0.8,2.6,2.8,2.6}
| Cây | $m_\text{Sat}, m_\text{Som}, m_\text{Vua}$ | $w_\text{Sat}, w_\text{Som}, w_\text{Vua}$ | Tổng trọng số mỗi lớp |
|:---:|---|:---:|:---:|
| 1 | 3 / 4 / 2 | 1 / 0,75 / 1,5 | 3 / 3 / 3 |
| 2 | 2 / 6 / 1 | 1,5 / 0,5 / 3 | 3 / 3 / 3 |
| 3 | 1 / 4 / 4 | 3 / 0,75 / 0,75 | 3 / 3 / 3 |

**Cây 1.** Ở Bước 1, cây 1 rút D7, D2, D6, D2, D5, D9, D5, D2, D5; trọng số lớp là $w_\text{Sat} = 1$, $w_\text{Som} = 0,75$, $w_\text{Vua} = 1,5$. Dưới đây thay số từng nút theo đúng thứ tự duyệt của mã nguồn.

**Nút 0** (độ sâu 0, $n = 9$ dòng bootstrap, tổng trọng số $W = 9$, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (3 / 3 / 3)$). Theo công thức $p_c = W_c/W$ và Gini ba lớp có trọng số:

$$Gini(S_{1,0}) = 1 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 = 0{,}6667$$

Rng của cây 1 (hạt giống cây 2077350636) rút được $m = 2$ đặc trưng: $x_6$ Online TA và $x_2$ adr. Mọi ngưỡng hợp lệ của các thuộc tính này được tính theo công thức $GG$ ở trên và ghi ở @bang-rf-cay1-nut0.

Bảng: Cây 1, nút 0: mọi ngưỡng hợp lệ {#bang-rf-cay1-nut0 cot=2.9,1.9,1.7,2.4,1.3,2.4,1.3,1.4}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_6$ Online TA | **0 và 1** | **0,5** | 0 / 3 / 0 | 0,0000 | 3 / 0 / 3 | 0,5000 | **0,3333** |
| $x_2$ adr | 26 và 88 | 57 | 0 / 2,25 / 0 | 0,0000 | 3 / 0,75 / 3 | 0,5926 | 0,2222 |
| $x_2$ adr | 88 và 101,25 | 94,625 | 0 / 2,25 / 1,5 | 0,4800 | 3 / 0,75 / 1,5 | 0,5714 | 0,1333 |
| $x_2$ adr | 101,25 và 117 | 109,125 | 0 / 3 / 1,5 | 0,4444 | 3 / 0 / 1,5 | 0,4444 | 0,2222 |
| $x_2$ adr | 117 và 148,91 | 132,955 | 0 / 3 / 3 | 0,5000 | 3 / 0 / 0 | 0,0000 | 0,3333 |

Phép chia được chọn là $x_6$ Online TA $\le 0{,}5$ vì có $GG$ lớn nhất (0,3333). $x_6$ Online TA là cột One-hot chỉ nhận giá trị 0 và 1 nên chỉ có một ngưỡng 0,5. Hai nhánh có tổng trọng số $W_\text{trái} = 3$ và $W_\text{phải} = 6$; Gini từng nhánh:

$$Gini(S_\text{trái}) = 1 - \left(\frac{0}{3}\right)^2 - \left(\frac{3}{3}\right)^2 - \left(\frac{0}{3}\right)^2 = 0{,}0000$$

$$Gini(S_\text{phải}) = 1 - \left(\frac{3}{6}\right)^2 - \left(\frac{0}{6}\right)^2 - \left(\frac{3}{6}\right)^2 = 0{,}5000$$

$$GG(S_{1,0};\ x_6 \le 0{,}5) = 0{,}6667 - \frac{3}{9} \times 0{,}0000 - \frac{6}{9} \times 0{,}5000 = 0{,}3333$$

Ứng viên $x_2 \le 132{,}955$ có cùng $GG$ lớn nhất; mã nguồn chỉ cập nhật phép chia khi Gain lớn hơn hẳn 1e-12 nên giữ ứng viên được xét trước (trong cùng một thuộc tính, `np.argmax` lấy ngưỡng đứng trước).

Nút 0 chia thành nút 1 ($x_6 \le 0{,}5$) và nút 2 ($x_6 > 0{,}5$).

**Nút 1** là lá: $n = 4$ dòng, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (0 / 3 / 0)$, $Gini = 0,0000$, xác suất ba lớp $p = [0{,}0000;\; 1{,}0000;\; 0{,}0000]$. Dừng vì Gini = 0, nút đã thuần khiết.

**Nút 2** (độ sâu 1, $n = 5$ dòng bootstrap, tổng trọng số $W = 6$, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (3 / 0 / 3)$). Theo công thức $p_c = W_c/W$ và Gini ba lớp có trọng số:

$$Gini(S_{1,2}) = 1 - \left(\frac{3}{6}\right)^2 - \left(\frac{0}{6}\right)^2 - \left(\frac{3}{6}\right)^2 = 0{,}5000$$

Rng của cây 1 (hạt giống cây 2077350636) rút được $m = 2$ đặc trưng: $x_2$ adr và $x_3$ total_nights. Mọi ngưỡng hợp lệ của các thuộc tính này được tính theo công thức $GG$ ở trên và ghi ở @bang-rf-cay1-nut2.

Bảng: Cây 1, nút 2: mọi ngưỡng hợp lệ {#bang-rf-cay1-nut2 cot=2.9,1.9,1.7,2.4,1.3,2.4,1.3,1.4}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_2$ adr | **117 và 148,91** | **132,955** | 0 / 0 / 3 | 0,0000 | 3 / 0 / 0 | 0,0000 | **0,5000** |
| $x_3$ total_nights | 2 và 10 | 6 | 0 / 0 / 3 | 0,0000 | 3 / 0 / 0 | 0,0000 | 0,5000 |

Phép chia được chọn là $x_2$ adr $\le 132{,}955$ vì có $GG$ lớn nhất (0,5000). Hai nhánh có tổng trọng số $W_\text{trái} = 3$ và $W_\text{phải} = 3$; Gini từng nhánh:

$$Gini(S_\text{trái}) = 1 - \left(\frac{0}{3}\right)^2 - \left(\frac{0}{3}\right)^2 - \left(\frac{3}{3}\right)^2 = 0{,}0000$$

$$Gini(S_\text{phải}) = 1 - \left(\frac{3}{3}\right)^2 - \left(\frac{0}{3}\right)^2 - \left(\frac{0}{3}\right)^2 = 0{,}0000$$

$$GG(S_{1,2};\ x_2 \le 132{,}955) = 0{,}5000 - \frac{3}{6} \times 0{,}0000 - \frac{3}{6} \times 0{,}0000 = 0{,}5000$$

Ứng viên $x_3 \le 6$ có cùng $GG$ lớn nhất; mã nguồn chỉ cập nhật phép chia khi Gain lớn hơn hẳn 1e-12 nên giữ ứng viên được xét trước (trong cùng một thuộc tính, `np.argmax` lấy ngưỡng đứng trước).

Nút 2 chia thành nút 3 ($x_2 \le 132{,}955$) và nút 4 ($x_2 > 132{,}955$).

**Nút 3** là lá: $n = 2$ dòng, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (0 / 0 / 3)$, $Gini = 0,0000$, xác suất ba lớp $p = [0{,}0000;\; 0{,}0000;\; 1{,}0000]$. Dừng vì Gini = 0, nút đã thuần khiết.

**Nút 4** là lá: $n = 3$ dòng, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (3 / 0 / 0)$, $Gini = 0,0000$, xác suất ba lớp $p = [1{,}0000;\; 0{,}0000;\; 0{,}0000]$. Dừng vì Gini = 0, nút đã thuần khiết.

**Cây 2.** Mẫu bootstrap ở Bước 1 gồm D1, D2, D3, D5, D6, D7×3, D8; trọng số lớp $w_\text{Sat} = 1,5$, $w_\text{Som} = 0,5$, $w_\text{Vua} = 3$. Nút gốc của cây 2 có cùng phân bố trọng số $(3, 3, 3)$ như cây 1 nên $Gini = 2/3$; cách tính các ứng viên và $GG$ giống cây 1, bảng @bang-rf-cay2-nut0 ghi đủ mọi ứng viên tại nút gốc.

**Nút 0 (gốc, độ sâu 0, $n = 9$)**: $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (3 / 3 / 3)$.

$$Gini(S_{2,0}) = 1 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 = 0{,}6667$$

Rng của cây 2 (hạt giống cây 610234345) rút được $m = 2$ đặc trưng: $x_5$ yêu cầu và $x_7$ total_guests; các ứng viên và kết quả ở @bang-rf-cay2-nut0.

Bảng: Cây 2, nút 0: mọi ngưỡng hợp lệ {#bang-rf-cay2-nut0 cot=2.9,1.9,1.7,2.4,1.3,2.4,1.3,1.4}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_5$ yêu cầu | 0 và 1 | 0,5 | 1,5 / 1,5 / 0 | 0,5000 | 1,5 / 1,5 / 3 | 0,6250 | 0,0833 |
| $x_7$ total_guests | **1 và 2** | **1,5** | 3 / 0 / 0 | 0,0000 | 0 / 3 / 3 | 0,5000 | **0,3333** |

Phép chia được chọn là $x_7$ total_guests $\le 1{,}5$ có $GG$ lớn nhất:

$$GG(S_{2,0};\ x_7 \le 1{,}5) = 0{,}6667 - \frac{3}{9} \times 0{,}0000 - \frac{6}{9} \times 0{,}5000 = 0{,}3333$$

Nút 0 chia thành nút 1 ($x_7 \le 1{,}5$) và nút 2 ($x_7 > 1{,}5$).

**Nút 1** là lá: $n = 2$ dòng, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (3 / 0 / 0)$, $Gini = 0,0000$, xác suất ba lớp $p = [1{,}0000;\; 0{,}0000;\; 0{,}0000]$. Dừng vì Gini = 0, nút đã thuần khiết.

**Nút 2** (độ sâu 1, $n = 7$ dòng, tổng trọng số $W = 6$, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (0 / 3 / 3)$, $Gini = 0,5000$).

Rng của cây 2 (hạt giống cây 610234345) rút được $m = 2$ đặc trưng: $x_7$ total_guests và $x_4$ TA/TO; các ứng viên và kết quả ở @bang-rf-cay2-nut2.

Bảng: Cây 2, nút 2: mọi ngưỡng hợp lệ {#bang-rf-cay2-nut2 cot=2.9,1.9,1.7,2.4,1.3,2.4,1.3,1.4}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_4$ TA/TO | **0 và 1** | **0,5** | 0 / 1,5 / 0 | 0,0000 | 0 / 1,5 / 3 | 0,4444 | **0,1667** |

Phép chia được chọn là $x_4$ TA/TO $\le 0{,}5$ có $GG$ lớn nhất:

$$GG(S_{2,2};\ x_4 \le 0{,}5) = 0{,}5000 - \frac{1{,}5}{6} \times 0{,}0000 - \frac{4{,}5}{6} \times 0{,}4444 = 0{,}1667$$

Nút 2 chia thành nút 3 ($x_4 \le 0{,}5$) và nút 4 ($x_4 > 0{,}5$).

**Nút 3** là lá: $n = 3$ dòng, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (0 / 1,5 / 0)$, $Gini = 0,0000$, xác suất ba lớp $p = [0{,}0000;\; 1{,}0000;\; 0{,}0000]$. Dừng vì Gini = 0, nút đã thuần khiết.

**Nút 4** là lá: $n = 4$ dòng, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (0 / 1,5 / 3)$, $Gini = 0,4444$, xác suất ba lớp $p = [0{,}0000;\; 0{,}3333;\; 0{,}6667]$. Dừng vì không có ngưỡng hợp lệ.

**Cây 3.** Mẫu bootstrap ở Bước 1 gồm D1×2, D2, D3, D4×2, D6, D8, D9; trọng số lớp $w_\text{Sat} = 3$, $w_\text{Som} = 0,75$, $w_\text{Vua} = 0,75$. Nút gốc của cây 3 có cùng phân bố trọng số $(3, 3, 3)$ như cây 1 nên $Gini = 2/3$; cách tính các ứng viên và $GG$ giống cây 1, bảng @bang-rf-cay3-nut0 ghi đủ mọi ứng viên tại nút gốc.

**Nút 0 (gốc, độ sâu 0, $n = 9$)**: $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (3 / 3 / 3)$.

$$Gini(S_{3,0}) = 1 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 - \left(\frac{3}{9}\right)^2 = 0{,}6667$$

Rng của cây 3 (hạt giống cây 296773877) rút được $m = 2$ đặc trưng: $x_5$ yêu cầu và $x_1$ lead_time; các ứng viên và kết quả ở @bang-rf-cay3-nut0.

Bảng: Cây 3, nút 0: mọi ngưỡng hợp lệ {#bang-rf-cay3-nut0 cot=2.9,1.9,1.7,2.4,1.3,2.4,1.3,1.4}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_1$ lead_time | **68 và 77** | **72,5** | 3 / 0 / 0,75 | 0,3200 | 0 / 3 / 2,25 | 0,4898 | **0,2476** |
| $x_1$ lead_time | 77 và 134 | 105,5 | 3 / 0 / 2,25 | 0,4898 | 0 / 3 / 0,75 | 0,3200 | 0,2476 |
| $x_1$ lead_time | 134 và 151 | 142,5 | 3 / 0,75 / 2,25 | 0,5938 | 0 / 2,25 / 0,75 | 0,3750 | 0,1458 |
| $x_1$ lead_time | 151 và 170 | 160,5 | 3 / 1,5 / 2,25 | 0,6420 | 0 / 1,5 / 0,75 | 0,4444 | 0,0741 |
| $x_1$ lead_time | 170 và 289 | 229,5 | 3 / 1,5 / 3 | 0,6400 | 0 / 1,5 / 0 | 0,0000 | 0,1333 |

Phép chia được chọn là $x_1$ lead_time $\le 72{,}5$ có $GG$ lớn nhất:

$$GG(S_{3,0};\ x_1 \le 72{,}5) = 0{,}6667 - \frac{3{,}75}{9} \times 0{,}3200 - \frac{5{,}25}{9} \times 0{,}4898 = 0{,}2476$$

Ứng viên $x_1 \le 105{,}5$ có cùng $GG$ lớn nhất; mã nguồn chỉ cập nhật phép chia khi Gain lớn hơn hẳn 1e-12 nên giữ ứng viên được xét trước (trong cùng một thuộc tính, `np.argmax` lấy ngưỡng đứng trước).

Nút 0 chia thành nút 1 ($x_1 \le 72{,}5$) và nút 2 ($x_1 > 72{,}5$).

**Nút 1** là lá: $n = 2$ dòng, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (3 / 0 / 0,75)$, $Gini = 0,3200$, xác suất ba lớp $p = [0{,}8000;\; 0{,}0000;\; 0{,}2000]$. Dừng vì 2 < 2 × `min_samples_leaf` = 4.

**Nút 2** (độ sâu 1, $n = 7$ dòng, tổng trọng số $W = 5{,}25$, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (0 / 3 / 2,25)$, $Gini = 0,4898$).

Rng của cây 3 (hạt giống cây 296773877) rút được $m = 2$ đặc trưng: $x_2$ adr và $x_3$ total_nights; các ứng viên và kết quả ở @bang-rf-cay3-nut2.

Bảng: Cây 3, nút 2: mọi ngưỡng hợp lệ {#bang-rf-cay3-nut2 cot=2.9,1.9,1.7,2.4,1.3,2.4,1.3,1.4}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_2$ adr | **64 và 116,1** | **90,05** | 0 / 2,25 / 0 | 0,0000 | 0 / 0,75 / 2,25 | 0,3750 | **0,2755** |
| $x_2$ adr | 116,1 và 117 | 116,55 | 0 / 2,25 / 1,5 | 0,4800 | 0 / 0,75 / 0,75 | 0,5000 | 0,0041 |
| $x_3$ total_nights | 3 và 7 | 5 | 0 / 1,5 / 2,25 | 0,4800 | 0 / 1,5 / 0 | 0,0000 | 0,1469 |

Phép chia được chọn là $x_2$ adr $\le 90{,}05$ có $GG$ lớn nhất:

$$GG(S_{3,2};\ x_2 \le 90{,}05) = 0{,}4898 - \frac{2{,}25}{5{,}25} \times 0{,}0000 - \frac{3}{5{,}25} \times 0{,}3750 = 0{,}2755$$

Nút 2 chia thành nút 3 ($x_2 \le 90{,}05$) và nút 4 ($x_2 > 90{,}05$).

**Nút 3** là lá: $n = 3$ dòng, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (0 / 2,25 / 0)$, $Gini = 0,0000$, xác suất ba lớp $p = [0{,}0000;\; 1{,}0000;\; 0{,}0000]$. Dừng vì Gini = 0, nút đã thuần khiết.

**Nút 4** (độ sâu 2, $n = 4$ dòng, tổng trọng số $W = 3$, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (0 / 0,75 / 2,25)$, $Gini = 0,3750$).

Rng của cây 3 (hạt giống cây 296773877) rút được $m = 2$ đặc trưng: $x_5$ yêu cầu và $x_1$ lead_time; các ứng viên và kết quả ở @bang-rf-cay3-nut4.

Bảng: Cây 3, nút 4: mọi ngưỡng hợp lệ {#bang-rf-cay3-nut4 cot=2.9,1.9,1.7,2.4,1.3,2.4,1.3,1.4}
| Thuộc tính | Hai giá trị liền kề | $t$ | Trái: Sat / Som / Vua | $Gini_\text{trái}$ | Phải: Sat / Som / Vua | $Gini_\text{phải}$ | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| $x_1$ lead_time | **77 và 151** | **114** | 0 / 0 / 1,5 | 0,0000 | 0 / 0,75 / 0,75 | 0,5000 | **0,1250** |

Phép chia được chọn là $x_1$ lead_time $\le 114$ có $GG$ lớn nhất:

$$GG(S_{3,4};\ x_1 \le 114) = 0{,}3750 - \frac{1{,}5}{3} \times 0{,}0000 - \frac{1{,}5}{3} \times 0{,}5000 = 0{,}1250$$

Nút 4 chia thành nút 5 ($x_1 \le 114$) và nút 6 ($x_1 > 114$).

**Nút 5** là lá: $n = 2$ dòng, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (0 / 0 / 1,5)$, $Gini = 0,0000$, xác suất ba lớp $p = [0{,}0000;\; 0{,}0000;\; 1{,}0000]$. Dừng vì Gini = 0, nút đã thuần khiết.

**Nút 6** là lá: $n = 2$ dòng, $(W_\text{Sat}, W_\text{Som}, W_\text{Vua}) = (0 / 0,75 / 0,75)$, $Gini = 0,5000$, xác suất ba lớp $p = [0{,}0000;\; 0{,}5000;\; 0{,}5000]$. Dừng vì đã ở độ sâu 3 = `max_depth`.

#### Bước 3: Tổng hợp ba cây theo Soft Voting

Xác suất ba lớp tại một lá là tổng trọng số của từng lớp trong lá chia cho tổng trọng số của lá (cùng công thức $p_c = W_c/W$ ở Bước 2). Mỗi cây trả về một vector xác suất 3 lớp; Soft Voting là trung bình cộng của ba vector:

$$p_c(\text{lá}) = \frac{W_c(\text{lá})}{W(\text{lá})}, \qquad p^{(b)} = [p_\text{Sat}^{(b)};\ p_\text{Som}^{(b)};\ p_\text{Vua}^{(b)}], \qquad P_\text{soft} = \frac{1}{B}\sum_{b=1}^{B} p^{(b)}$$

Nhãn dự đoán của rừng là lớp có $P_\text{soft}$ lớn nhất. Tài liệu (buổi 13) mô tả Hard Voting: mỗi cây chọn một lớp (lớp có xác suất lá lớn nhất), xác suất của lớp bằng số cây chọn lớp đó chia cho số cây. Mã nguồn mặc định `voting = "hard"`, còn mô hình chốt dùng `voting = "soft"` — đây là phần mở rộng của mã nguồn; so sánh hai cách ở Bảng @bang-rf-la và đơn validation bên dưới:

$$\hat{y}^{(b)} = \text{argmax}_c\ p_c^{(b)}, \qquad P_\text{hard}(c) = \frac{\text{số cây dự đoán lớp } c}{B}$$

Bảng: Xác suất ba lớp tại các lá của ba cây {#bang-rf-la cot=0.7,0.7,0.7,2.2,1.3,1.3,1.3,1.8}
| Cây | Lá | $n$ | $W$ Sat / Som / Vua | $p_\text{Sat}$ | $p_\text{Som}$ | $p_\text{Vua}$ | Lớp theo `argmax` |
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

Nếu hai lớp có xác suất bằng nhau, `argmax` lấy lớp đứng trước trong `classes_` (ví dụ lá 6 của cây 3 có 0,5 và 0,5, nhãn là `Som`).

#### Kết quả trung gian: ba cây và độ quan trọng thuộc tính

Ba cây có tổng cộng 17 nút: cây 1 có 5 nút, 3 lá, sâu 2; cây 2 có 5 nút, 3 lá, sâu 2; cây 3 có 7 nút, 4 lá, sâu 3.

Bảng: Các nút của cây 1 {#bang-rf-cay1 cot=1.0,4.0,0.7,2.3,1.2,4.6}
| Nút | Đường đi từ gốc | $n$ | Trọng số Sat / Som / Vua | Gini | Phép chia / dừng |
|:---:|---|:---:|---:|---:|---:|
| 0 | Gốc | 9 | 3 / 3 / 3 | 0,6667 | $x_6 \le 0{,}5$ (GG 0,3333) |
| 1 | $x_6 \le 0{,}5$ | 4 | 0 / 3 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 2 | $x_6 > 0{,}5$ | 5 | 3 / 0 / 3 | 0,5000 | $x_2 \le 132{,}955$ (GG 0,5000) |
| 3 | $x_6 > 0{,}5$; $x_2 \le 132{,}955$ | 2 | 0 / 0 / 3 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 4 | $x_6 > 0{,}5$; $x_2 > 132{,}955$ | 3 | 3 / 0 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |

Bảng: Các nút của cây 2 {#bang-rf-cay2 cot=1.0,4.0,0.7,2.3,1.2,4.6}
| Nút | Đường đi từ gốc | $n$ | Trọng số Sat / Som / Vua | Gini | Phép chia / dừng |
|:---:|---|:---:|---:|---:|---:|
| 0 | Gốc | 9 | 3 / 3 / 3 | 0,6667 | $x_7 \le 1{,}5$ (GG 0,3333) |
| 1 | $x_7 \le 1{,}5$ | 2 | 3 / 0 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 2 | $x_7 > 1{,}5$ | 7 | 0 / 3 / 3 | 0,5000 | $x_4 \le 0{,}5$ (GG 0,1667) |
| 3 | $x_7 > 1{,}5$; $x_4 \le 0{,}5$ | 3 | 0 / 1,5 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 4 | $x_7 > 1{,}5$; $x_4 > 0{,}5$ | 4 | 0 / 1,5 / 3 | 0,4444 | Lá: không có ngưỡng hợp lệ |

Bảng: Các nút của cây 3 {#bang-rf-cay3 cot=1.0,4.0,0.7,2.3,1.2,4.6}
| Nút | Đường đi từ gốc | $n$ | Trọng số Sat / Som / Vua | Gini | Phép chia / dừng |
|:---:|---|:---:|---:|---:|---:|
| 0 | Gốc | 9 | 3 / 3 / 3 | 0,6667 | $x_1 \le 72{,}5$ (GG 0,2476) |
| 1 | $x_1 \le 72{,}5$ | 2 | 3 / 0 / 0,75 | 0,3200 | Lá: 2 < 2 × `min_samples_leaf` = 4 |
| 2 | $x_1 > 72{,}5$ | 7 | 0 / 3 / 2,25 | 0,4898 | $x_2 \le 90{,}05$ (GG 0,2755) |
| 3 | $x_1 > 72{,}5$; $x_2 \le 90{,}05$ | 3 | 0 / 2,25 / 0 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 4 | $x_1 > 72{,}5$; $x_2 > 90{,}05$ | 4 | 0 / 0,75 / 2,25 | 0,3750 | $x_1 \le 114$ (GG 0,1250) |
| 5 | $x_1 > 72{,}5$; $x_2 > 90{,}05$; $x_1 \le 114$ | 2 | 0 / 0 / 1,5 | 0,0000 | Lá: Gini = 0, nút đã thuần khiết |
| 6 | $x_1 > 72{,}5$; $x_2 > 90{,}05$; $x_1 > 114$ | 2 | 0 / 0,75 / 0,75 | 0,5000 | Lá: đã ở độ sâu 3 = `max_depth` |

**Độ quan trọng của thuộc tính.** Mã nguồn cộng dồn Gain có trọng số ở các nút chia theo thuộc tính $j$ (đúng bằng `weighted_gain` = $(W(S)/W_\text{gốc}) \times GG(S)$ đã dùng khi chia), chuẩn hóa từng cây rồi lấy trung bình các cây:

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

Thuộc tính không được dùng để chia trong cả ba cây có độ quan trọng bằng 0.

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Lấy một đơn hủy thật của tập validation: dòng 69 của bảng `bookings_clean` (đơn hủy đầu tiên theo thứ tự bảng mà nhãn `argmax` của xác suất hiệu chỉnh của mô hình chốt khác nhãn `argmax` của xác suất thô, dùng để minh họa việc nhãn vẫn lấy từ xác suất thô). Đơn có `lead_time` = 63, `adr` = 82, `total_nights` = 2, `total_guests` = 2, `cancel_gap` = 15, `deposit_type` = No Deposit; kênh phân phối là TA/TO, phân khúc là Online TA và có 2 yêu cầu đặc biệt. Sau tiền xử lý, $x = [63;\; 82;\; 2;\; 1;\; 2;\; 1;\; 2]$. Đơn đi từ gốc qua ba cây:

- Cây 1: Nút 0: $x_6 = 1 > 0{,}5$ nên sang nhánh phải, tới nút 2. Nút 2: $x_2 = 82 \le 132{,}955$ nên sang nhánh trái, tới nút 3. Lá 3 có $W$ = (0 / 0 / 3), nên $p^{(1)} = [0{,}0000;\; 0{,}0000;\; 1{,}0000]$.

- Cây 2: Nút 0: $x_7 = 2 > 1{,}5$ nên sang nhánh phải, tới nút 2. Nút 2: $x_4 = 1 > 0{,}5$ nên sang nhánh phải, tới nút 4. Lá 4 có $W$ = (0 / 1,5 / 3), nên $p^{(2)} = [0{,}0000;\; 0{,}3333;\; 0{,}6667]$.

- Cây 3: Nút 0: $x_1 = 63 \le 72{,}5$ nên sang nhánh trái, tới nút 1. Lá 1 có $W$ = (3 / 0 / 0,75), nên $p^{(3)} = [0{,}8000;\; 0{,}0000;\; 0{,}2000]$.

Lấy trung bình ba vector xác suất theo Soft Voting, sau đó chọn lớp có xác suất lớn nhất:

$$\bar P = \frac{1}{3}\left([0{,}0000;\; 0{,}0000;\; 1{,}0000] + [0{,}0000;\; 0{,}3333;\; 0{,}6667] + [0{,}8000;\; 0{,}0000;\; 0{,}2000]\right) = [0{,}2667;\; 0{,}1111;\; 0{,}6222]$$

Nhãn dự đoán của rừng nhỏ là `Vua` (lớp có $P_\text{soft}$ lớn nhất); nhãn thật của đơn là `Vua`. Rừng nhỏ dự đoán đúng; đây là rừng 3 cây học từ 9 đơn chỉ để minh họa cách tính, không dùng để đánh giá mô hình. Với Hard Voting (tài liệu), ba cây dự đoán lần lượt là `Vua`, `Vua`, `Sat_ngay`, nên $P_\text{hard} = [0{,}3333;\; 0{,}0000;\; 0{,}6667]$ và nhãn Hard Voting là `Vua`; Soft Voting cho phân bố mịn hơn thay vì chỉ ba mức rời rạc.

**Hậu xử lý lúc chốt: Sigmoid Calibration và nhãn từ xác suất thô.** Mô hình chốt là `CalibratedKeepLabel` bọc `FrozenEstimator(Pipeline)` gồm `prep` và `RandomForest` 100 cây; hệ số hiệu chỉnh Sigmoid được học trên validation cho mô hình 100 cây này, nên không áp $a_c, b_c$ vào rừng nhỏ 3 cây ở trên.

Với đúng đơn validation này, lấy xác suất thô của rừng đã chốt (100 cây) theo thứ tự `Sat_ngay`, `Som`, `Vua`: $p = [0{,}0953;\; 0{,}4129;\; 0{,}4918]$.

Kiểm tra mã `sklearn` 1.10: `_CalibratedClassifier.predict_proba` gọi `_get_calibration_logits`; với đầu vào `predict_proba` và `method="sigmoid"`, `_ensure_logits` cắt xác suất vào $[\epsilon, 1-\epsilon]$ rồi đổi sang logit $T = \ln(p/(1-p))$.

Sau đó `_SigmoidCalibration.predict(T)` tính $\text{expit}(-(aT+b))$. Vì vậy tính tay phải đi qua bước logit này:

$$\tilde p_c = \text{clip}(p_c;\ \epsilon,\ 1-\epsilon), \qquad T_c = \ln\frac{\tilde p_c}{1-\tilde p_c}$$

$$q_c = \frac{1}{1 + e^{a_c T_c + b_c}}, \qquad P^\text{cal}_c = \frac{q_c}{\sum_{c'} q_{c'}}$$

với $\epsilon = 2{,}22 \times 10^{-16}$ là epsilon của số thực 64 bit; ở đơn này mọi $p_c$ nằm trong khoảng $(\epsilon, 1-\epsilon)$ nên không bị cắt. Bảng @bang-rf-hieu-chinh ghi $a_c, b_c$ lưu trong mô hình (theo thứ tự `classes_` = `Sat_ngay`, `Som`, `Vua`), các giá trị trung gian và kết quả; phép chia cho tổng đưa tổng xác suất về 1.

Bảng: Sigmoid Calibration cho đơn validation dòng 69 {#bang-rf-hieu-chinh cot=1.6,1.7,1.7,1.9,1.9,1.7,2.2}
| Lớp | $a_c$ | $b_c$ | $p_c$ thô | $T_c$ | $q_c$ | $P^\text{cal}_c$ |
|---|---:|---:|---:|---:|---:|---:|
| Sat_ngay | −1,2657 | 0,2778 | 0,0953 | −2,2504 | 0,0420 | 0,0391 |
| Som | −1,2713 | −0,6084 | 0,4129 | −0,3520 | 0,5401 | 0,5023 |
| Vua | −1,3390 | −0,0162 | 0,4918 | −0,0328 | 0,4931 | 0,4586 |

Kết quả tính tay $P^\text{cal} = [0{,}0391;\; 0{,}5023;\; 0{,}4586]$ trùng xác suất `predict_proba` của mô hình chốt.

Nhãn `argmax` của xác suất thô là `Vua`, của xác suất hiệu chỉnh là `Som`; `CalibratedKeepLabel.predict` trả về `Vua` (nhãn của mô hình gốc, tức lấy từ xác suất thô), đúng thiết kế.

**Tiền có thể mất.** Theo `src/revenue.py` (`money_at_risk`), giá trị danh nghĩa của đơn là $adr \times$ số đêm; tiền có thể mất là 0 nếu đơn đặt cọc `Non Refund` (cọc đã thu), còn lại là xác suất hủy nhân xác suất sát ngày khi hủy nhân giá trị đơn:

$$\text{giá trị đơn} = adr \times \text{số đêm}, \qquad \text{tiền có thể mất} = \begin{cases} 0 & \text{nếu loại cọc là Non Refund} \\ P(\text{hủy}) \cdot P(\text{Sát ngày} \mid \text{hủy}) \cdot adr \cdot \text{số đêm} & \text{nếu khác} \end{cases}$$

Ở đây $P(\text{hủy}) = 0,5605$ lấy từ cột lớp 1 của `predict_proba` ở mô hình xác suất hủy đã chốt (`mo_hinh_chot` với tên `xac_suat_huy__random_forest`); $P(\text{Sát ngày} \mid \text{hủy}) = 0,0391$ là xác suất hiệu chỉnh của lớp `Sat_ngay` từ mô hình thời điểm hủy đã chốt (đúng như `revenue.score_bookings` dùng `predict_proba` của mô hình chốt). Đơn này có `adr` = 82, số đêm = 2, nên giá trị đơn = 82 $\times$ 2 = 164,00 và `deposit_type` = No Deposit nên không phải trường hợp bằng 0:

$$\text{tiền có thể mất} = 0{,}5605 \times 0{,}0391 \times 82{,}00 \times 2 = 3{,}5940$$

Giá trị này trùng kết quả của `revenue.money_at_risk`. Với đơn `Non Refund`, công thức cho 0 dù xác suất hủy cao, vì toàn bộ giá trị đơn đã được giữ bằng cọc.

Khi chạy mã nguồn `train_random_forest.py` trên cùng dữ liệu và tham số, số cây, chỉ số Bootstrap, hạt giống từng cây, số nút, đặc trưng chia, ngưỡng chia, phân bố trọng số các lớp ở từng nút, Gini, số đơn mỗi nút, độ sâu, con trái/phải, xác suất lá, xác suất Soft Voting và độ quan trọng thuộc tính đều trùng với kết quả tính tay; xác suất Sigmoid Calibration tính tay trùng `predict_proba` của mô hình chốt và tiền có thể mất trùng `money_at_risk`. Mô hình chốt được tổng hợp từ 100 cây và học từ 61.051 đơn train, 69 đặc trưng, theo đúng ba bước trên.
