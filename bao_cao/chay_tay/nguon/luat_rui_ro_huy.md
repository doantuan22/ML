### Xây dựng luật rủi ro hủy với Decision Tree

#### Mô tả dữ liệu đầu vào

Cây luật dự đoán một đơn đặt phòng có bị hủy hay không (`is_canceled`: 1 là hủy, 0 là không hủy), rồi gắn cho mỗi lá một hành động. Dữ liệu chạy tay là 10 đơn thật lấy từ tập train của bảng đã tiền xử lý `bookings_clean`, rút ngẫu nhiên 5 đơn không hủy và 5 đơn hủy (`random_state = 75`). Hạt giống được chọn để 10 đơn đủ cho cây chia hết hai tầng.

Các đơn đi qua đúng phép biến đổi của mô hình đã chốt: cột số giữ nguyên, cột phân loại đổi sang One-hot Encoding. Từ 96 đặc trưng sau biến đổi, bản chạy tay giữ bốn đặc trưng có độ quan trọng cao nhất trong mô hình đã chốt. Với One-hot Encoding:

$$x_3 = \begin{cases} 1 & \text{nếu quốc gia là PRT} \\ 0 & \text{nếu khác} \end{cases} \qquad x_4 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}$$

Bảng: 10 đơn train và bốn đặc trưng sau tiền xử lý {#bang-ct-dt-du-lieu cot=1.1,1.7,1.7,2.6,1.9,2,1.2,1.6,0.9}
| Đơn | Dòng trong bảng | Quốc gia | Phân khúc | $x_1$ số ngày đặt trước | $x_2$ số yêu cầu đặc biệt | $x_3$ PRT | $x_4$ Online TA | $y$ |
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

Bảng: Tham số của mô hình đã chốt và của bản chạy tay {#bang-ct-dt-tham-so cot=4,3.4,2.6,6}
| Tham số | Mô hình đã chốt | Chạy tay | Ghi chú |
|---|---|---|---|
| `criterion` | gini | gini | Giữ nguyên |
| `class_weight` | None | None | Mỗi đơn có trọng số 1 |
| `min_samples_split` | 2 | 2 | Giữ nguyên |
| `max_depth` | 6 | 2 | Giảm vì chỉ có 10 đơn |
| `min_samples_leaf` | 200 | 2 | Giảm vì chỉ có 10 đơn |

Mọi phép tính dùng số chưa làm tròn, kết quả viết ra làm tròn 4 chữ số thập phân. Nếu nhân lại từ các số đã làm tròn, chữ số cuối có thể lệch 1 đơn vị.

#### Bước 1: Tính độ hỗn loạn Gini của nút gốc

Gini đo mức lẫn lộn của nhãn trong một nút $S$. Gọi $p_c$ là tỷ lệ đơn có nhãn $c$ trong $S$:

$$Gini(S) = 1 - \sum_{c} p_c^2, \qquad p_c = \frac{\text{số đơn nhãn } c \text{ trong } S}{|S|}$$

Nút chỉ có một loại nhãn thì Gini bằng 0; hai nhãn chia đôi thì Gini đạt lớn nhất là 0,5. Nút gốc (nút 0) chứa cả 10 đơn, gồm 5 đơn không hủy và 5 đơn hủy:

$$Gini(S_0) = 1 - \left(\frac{5}{10}\right)^2 - \left(\frac{5}{10}\right)^2 = 0{,}5000$$

#### Bước 2: Tính Gini Gain cho từng thuộc tính tại nút gốc

Với mỗi thuộc tính $A$, thuật toán sắp các đơn theo giá trị tăng dần rồi thử chia đôi tại điểm giữa hai giá trị liền kề khác nhau $a < b$. Đơn có $x_A \le t$ sang nhánh trái, còn lại sang nhánh phải:

$$t = \frac{a + b}{2}$$

$$GG(S, A) = Gini(S) - \frac{|S_\text{trái}|}{|S|}\,Gini(S_\text{trái}) - \frac{|S_\text{phải}|}{|S|}\,Gini(S_\text{phải})$$

Hai tỷ số $|S_v|/|S|$ là trọng số theo kích thước nhánh, nên một nhánh rất thuần nhưng ít đơn không lấn át nhánh còn lại. $GG$ càng lớn thì phép chia càng làm nhãn bớt lẫn lộn.

Ví dụ với `lead_time`. Thứ tự tăng dần là: D10 (2), D8 (4), D1 (6), D9 (13), D3 (14), D5 (98), D6 (147), D4 (186), D2 (245), D7 (297). Vì `min_samples_leaf = 2`, hai điểm cắt ngoài cùng (chỉ để lại 1 đơn ở một nhánh) bị bỏ. Xét điểm cắt giữa 14 và 98:

$$t = \frac{14 + 98}{2} = 56{,}0$$

Nhánh trái có 5 đơn (4 không hủy, 1 hủy), nhánh phải có 5 đơn (1 không hủy, 4 hủy):

$$Gini(S_\text{trái}) = 1 - \left(\frac{4}{5}\right)^2 - \left(\frac{1}{5}\right)^2 = 0{,}3200$$

$$Gini(S_\text{phải}) = 1 - \left(\frac{1}{5}\right)^2 - \left(\frac{4}{5}\right)^2 = 0{,}3200$$

$$GG(S_0;\ x_1 \le 56{,}0) = 0{,}5000 - \frac{5}{10} \times 0{,}3200 - \frac{5}{10} \times 0{,}3200 = 0{,}1800$$

Làm tương tự cho mọi điểm cắt còn lại của cả bốn thuộc tính được @bang-ct-dt-nut0. Cột One-hot chỉ có hai giá trị 0 và 1 nên chỉ có một ngưỡng là 0,5.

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

Gain lớn nhất ở nút gốc là 0,1800, thuộc về `lead_time` với ngưỡng 56,0. Nút gốc được chia thành:

- Nút 1 ($x_1 \le 56{,}0$): D1, D3, D8, D9, D10.
- Nút 2 ($x_1 > 56{,}0$): D2, D4, D5, D6, D7.

**Nút 1** có 4 đơn không hủy và 1 đơn hủy. Lặp lại bước 1:

$$Gini(S_1) = 1 - \left(\frac{4}{5}\right)^2 - \left(\frac{1}{5}\right)^2 = 0{,}3200$$

Lặp lại bước 2 trên 5 đơn của nút, được @bang-ct-dt-nut1. Thuộc tính không có trong bảng là thuộc tính không còn ngưỡng nào để mỗi nhánh đủ 2 đơn.

Bảng: Mọi ngưỡng hợp lệ tại nút 1 {#bang-ct-dt-nut1 cot=4.6,2.2,1.6,1.5,1.4,1.5,1.4,1.6}
| Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: 0 / 1 | Gini trái | Phải: 0 / 1 | Gini phải | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| `lead_time` | **4 và 6** | **5,0** | 2 / 0 | 0,0000 | 2 / 1 | 0,4444 | **0,0533** |
| `lead_time` | 6 và 13 | 9,5 | 2 / 1 | 0,4444 | 2 / 0 | 0,0000 | 0,0533 |

Gain lớn nhất thuộc về `lead_time` với ngưỡng 5,0 (ứng viên cùng Gain đứng sau không thay thế ứng viên đứng trước):

$$GG(S_1;\ x_1 \le 5{,}0) = 0{,}3200 - \frac{2}{5} \times 0{,}0000 - \frac{3}{5} \times 0{,}4444 = 0{,}0533$$

Nút 1 chia thành nút 3 (D8, D10) và nút 4 (D1, D3, D9).

**Nút 2** có 1 đơn không hủy và 4 đơn hủy. Lặp lại bước 1:

$$Gini(S_2) = 1 - \left(\frac{1}{5}\right)^2 - \left(\frac{4}{5}\right)^2 = 0{,}3200$$

Lặp lại bước 2 trên 5 đơn của nút, được @bang-ct-dt-nut2. Thuộc tính không có trong bảng là thuộc tính không còn ngưỡng nào để mỗi nhánh đủ 2 đơn.

Bảng: Mọi ngưỡng hợp lệ tại nút 2 {#bang-ct-dt-nut2 cot=4.6,2.2,1.6,1.5,1.4,1.5,1.4,1.6}
| Thuộc tính | Hai giá trị liền kề | Ngưỡng $t$ | Trái: 0 / 1 | Gini trái | Phải: 0 / 1 | Gini phải | $GG$ |
|---|:---:|---:|:---:|---:|:---:|---:|---:|
| `lead_time` | 147 và 186 | 166,5 | 0 / 2 | 0,0000 | 1 / 2 | 0,4444 | 0,0533 |
| `lead_time` | 186 và 245 | 215,5 | 1 / 2 | 0,4444 | 0 / 2 | 0,0000 | 0,0533 |
| `total_of_special_requests` | 0 và 1 | 0,5 | 1 / 2 | 0,4444 | 0 / 2 | 0,0000 | 0,0533 |
| `country_PRT` | **0 và 1** | **0,5** | 0 / 3 | 0,0000 | 1 / 1 | 0,5000 | **0,1200** |
| `market_segment_Online TA` | 0 và 1 | 0,5 | 1 / 1 | 0,5000 | 0 / 3 | 0,0000 | 0,1200 |

Gain lớn nhất thuộc về `country_PRT` với ngưỡng 0,5 (ứng viên cùng Gain đứng sau không thay thế ứng viên đứng trước):

$$GG(S_2;\ x_3 \le 0{,}5) = 0{,}3200 - \frac{3}{5} \times 0{,}0000 - \frac{2}{5} \times 0{,}5000 = 0{,}1200$$

Nút 2 chia thành nút 5 (D2, D5, D6) và nút 6 (D4, D7).

Bốn nút mới đều dừng và trở thành lá, theo các điều kiện dừng của mã nguồn: nút 3 vì Gini = 0, nút đã thuần khiết; nút 4 vì đã ở độ sâu 2 = `max_depth`; nút 5 vì Gini = 0, nút đã thuần khiết; nút 6 vì đã ở độ sâu 2 = `max_depth`.

#### Kết quả trung gian: cây thu được

Bảng: Các nút của cây chạy tay {#bang-ct-dt-cay cot=1,5,4.4,2.2,1.5,1.9}
| Nút | Điều kiện từ gốc | Đơn | Không hủy / hủy | Gini | $GG$ khi chia |
|:---:|---|---|:---:|---:|---:|
| 0 | Gốc | Cả 10 đơn | 5 / 5 | 0,5000 | 0,1800 |
| 1 | $x_1 \le 56{,}0$ | D1, D3, D8, D9, D10 | 4 / 1 | 0,3200 | 0,0533 |
| 2 | $x_1 > 56{,}0$ | D2, D4, D5, D6, D7 | 1 / 4 | 0,3200 | 0,1200 |
| 3 | $x_1 \le 56{,}0$; $x_1 \le 5{,}0$ | D8, D10 | 2 / 0 | 0,0000 | Lá |
| 4 | $x_1 \le 56{,}0$; $x_1 > 5{,}0$ | D1, D3, D9 | 2 / 1 | 0,4444 | Lá |
| 5 | $x_1 > 56{,}0$; $x_3 \le 0{,}5$ | D2, D5, D6 | 0 / 3 | 0,0000 | Lá |
| 6 | $x_1 > 56{,}0$; $x_3 > 0{,}5$ | D4, D7 | 1 / 1 | 0,5000 | Lá |

**Độ quan trọng của thuộc tính.** Mã nguồn cộng dồn Gain tại các nút dùng thuộc tính $j$, mỗi nút nhân với tỷ trọng số đơn của nút, rồi chia cho tổng để các độ quan trọng cộng lại bằng 1:

$$I_j = \sum_{S \text{ chia theo } j} \frac{|S|}{N}\,GG(S), \qquad \tilde{I}_j = \frac{I_j}{\sum_k I_k}$$

$$I_{1} = \frac{10}{10} \times 0{,}1800 + \frac{5}{10} \times 0{,}0533 = 0{,}2067$$

$$I_{3} = \frac{5}{10} \times 0{,}1200 = 0{,}0600$$

$$\tilde{I}_{1} = \frac{0{,}2067}{0{,}2667} = 0{,}7750,\qquad \tilde{I}_{3} = \frac{0{,}0600}{0{,}2667} = 0{,}2250$$

Thuộc tính không được dùng để chia có độ quan trọng bằng 0.

#### Bước 4: Dự đoán tại lá và gắn hành động

Xác suất của mỗi lớp tại lá là tỷ lệ đơn train của lớp đó trong lá, nhãn dự đoán là lớp có tỷ lệ lớn nhất:

$$P(y = 1 \mid \text{lá}) = \frac{\text{số đơn hủy trong lá}}{\text{số đơn trong lá}}$$

Sau khi dựng cây, mã nguồn so tỷ lệ hủy của lá với hai mốc: từ 80% là mức Cao, không quá 7% là mức Thấp, còn lại là Trung bình. Với lá mức Cao, hành động còn tùy tỷ lệ đơn đi theo nhóm và tỷ lệ đơn không đặt cọc trong lá.

Bảng: Tỷ lệ hủy, mức rủi ro và hành động của bốn lá {#bang-ct-dt-la cot=0.9,2.7,1.2,1.9,1.9,2,5.4}
| Lá | Tỷ lệ hủy | Nhãn | Tỷ lệ đi theo nhóm | Tỷ lệ không cọc | Rủi ro | Hành động |
|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 3 | $\frac{0}{2} = 0{,}0000$ | 0 | 0,00 | 1,00 | Thấp | Không cần hành động |
| 4 | $\frac{1}{3} = 0{,}3333$ | 0 | 0,00 | 1,00 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 5 | $\frac{3}{3} = 1{,}0000$ | 1 | 0,00 | 1,00 | Cao | Đề nghị yêu cầu đặt cọc |
| 6 | $\frac{1}{2} = 0{,}5000$ | 0 | 0,50 | 0,50 | Trung bình | Gửi email / SMS nhắc xác nhận |

Khi hai lớp bằng nhau, hàm `argmax` lấy lớp đứng trước, nên nhãn là 0.

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Lấy một đơn chưa dùng để dựng cây, dòng 29586 của tập validation: `lead_time` = 123, số yêu cầu đặc biệt = 1, `country` = NLD, `market_segment` = Online TA. Sau tiền xử lý, $x = [123;\; 1;\; 0;\; 1]$. Đơn đi từ gốc:

- Nút 0: $x_1 = 123 > 56{,}0$ nên sang nhánh phải, tới nút 2.
- Nút 2: $x_3 = 0 \le 0{,}5$ nên sang nhánh trái, tới nút 5.

Lá 5 có 3 trong 3 đơn train bị hủy, nên xác suất hủy là 1,0000, nhãn dự đoán là 1 (hủy), mức rủi ro Cao và hành động đề xuất là “Đề nghị yêu cầu đặt cọc”. Nhãn thật của đơn này là 0 (không hủy). Cây dự đoán sai: cây học từ 10 đơn chỉ để minh họa cách tính, không dùng để đánh giá mô hình.

Mỗi đường đi từ gốc đến lá đọc được thành một luật, ví dụ với lá 5: nếu $x_1 > 56{,}0$ và $x_3 \le 0{,}5$ thì tỷ lệ hủy là 100%. Đây là lý do dự án dùng Decision Tree cho bài toán này. Cây đã chốt được dựng bằng đúng các bước trên, chỉ khác là học từ 61.051 đơn train và 96 đặc trưng.

Khi chạy mã nguồn huấn luyện của dự án (`train_decision_tree.py`) trên cùng dữ liệu và tham số, số đơn, Gini, cột chia, ngưỡng, độ quan trọng và lá của từng đơn đều trùng với kết quả tính tay.
