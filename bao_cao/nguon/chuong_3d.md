## Minh họa hoạt động của mô hình {#muc-minh-hoa}

Nhóm chủ đích chọn ba trường hợp từ tập validation để minh họa những tình huống các mô hình đưa ra kết quả khác nhau hoặc dự đoán sai. Hai trường hợp đầu cùng khách sạn và ngày đến, nhưng đơn đã hủy có còn được tính vào dự báo đêm hay không lại phụ thuộc vào ngày hủy. Trường hợp cuối là một nhận xét vừa khen vừa chê. Ba ví dụ này không đại diện cho chất lượng chung của mô hình. @muc-ket-qua trình bày kết quả trên toàn tập validation.

Sau khi lọc lấy tập validation của từng bảng, nhóm đánh số dòng từ 0. Trong các ví dụ dưới đây, nhóm tính tổng trước khi làm tròn. Khi cộng lại các số hạng đã in, kết quả có thể lệch vài đơn vị ở chữ số thập phân cuối.

Ba ví dụ đi qua cả chín mô hình: trường hợp đơn đặt phòng dùng cây luật rủi ro và hai mô hình Random Forest; trường hợp đêm lưu trú dùng ba mô hình ở các mốc 7, 14 và 30 ngày; trường hợp nhận xét dùng Logistic Regression, Softmax Regression và Lasso Regression.

Mục “Chạy tay từng bước huấn luyện chín mô hình” dưới đây không train lại. Nhóm mở đúng nhật ký của chín run nguồn ghi trong `source_run` ở `models/final/*.json` để đi qua từng bước học của sáu thuật toán, với các số trung gian do `src/log_run/*.py` ghi ra. Số nào không có sẵn trong log thì được tính lại bằng Python từ mô hình chốt `models/final/*.pkl` và dữ liệu gốc, và được ghi rõ ở từng mục; tên tệp log và mã run cũng được ghi ở đầu mỗi mục. Các đại lượng tính lại ở phần ví dụ suy luận cũng được tính bằng Python từ mô hình final và bảng validation tương ứng. Quy ước cột của bảng mini-batch: B2 là dự đoán trung bình của batch, B3 là loss trước cập nhật, B4 là đạo hàm (chuẩn L2 của `dw`, `dW` hoặc giá trị `db`), B5 là chuẩn L2 của bước cập nhật, còn các cột sau là giá trị sau cập nhật. Các số lấy từ log được ghi theo độ chính xác của log (phần lớn là sáu chữ số có nghĩa); số tính lại giữ đủ chữ số và nguồn tính lại được ghi ở từng mục.

### Chạy tay từng bước huấn luyện chín mô hình

#### Huấn luyện Decision Tree: cây luật rủi ro

Nguồn train và validation là `models/logs/luat_rui_ro_huy/train__decision_tree__20261227-134345.log` (PHẦN 1 và PHẦN 2, run `decision_tree_20261227-134345-953861`); nguồn chốt là `finalize__decision_tree__20261228-110019.log`.

**Đầu vào và tiền xử lý.** Tập train gồm 61.051 đơn × 32 cột. Nhãn `is_canceled` có 44.259 đơn không hủy (72,50%) và 16.792 đơn hủy (27,50%). Bước `prep` (ColumnTransformer) giữ nguyên các cột số vì mô hình cây chỉ so sánh ngưỡng; tám cột phân loại và `country` được One-hot Encoding, trong đó `country` giữ 10 nhóm phổ biến nhất và gộp các nhóm còn lại thành cột `infrequent` (tổng 11 cột). Ma trận ra có 61.051 dòng × 69 đặc trưng, 887.185 phần tử khác 0 (mật độ 21,0607%). Trong 69 cột có `lead_time`, `adr`, `total_nights`, …, cùng các cột dùng ở ví dụ bên dưới là `market_segment_Online TA` (#31), `total_of_special_requests` (#5) và `country_PRT` (#20).

**Khởi tạo và điều kiện dừng.** Cây dùng `criterion = gini`, tức $Gini(S)=1-\sum_c p_c^2$, và chọn phép chia có Gain lớn nhất trong số cả 69 thuộc tính ở mỗi nút. Cây dừng khi nút thuần khiết, đạt độ sâu `max_depth = 4`, có ít hơn `min_samples_split = 2` mẫu hoặc ít hơn `2 × min_samples_leaf = 400` mẫu, hoặc mức giảm nhỏ hơn `min_impurity_decrease = 0`. `class_weight = None`, `random_state = 42`.

**Ba bước tại mỗi nút.** Log ghi lần lượt: (1) Gini của nút; (2) với từng thuộc tính, thử mọi ngưỡng giữa hai giá trị liên tiếp để lấy ngưỡng có Gain tốt nhất; (3) chọn thuộc tính và ngưỡng có Gain lớn nhất, hoặc giữ nút làm lá. @bang-dt-nut trích bốn nút trên đường từ gốc tới lá 30; lớp 0 là không hủy, lớp 1 là hủy.

Bảng: Các bước tiêu biểu khi dựng cây luật rủi ro {#bang-dt-nut cot=1.4,2.6,1.5,5.8,4.7}
| Nút (độ sâu) | Mẫu; phân bố lớp [0; 1] | Gini | Ứng viên Gain cao nhất (số ngưỡng đã thử) | Phép chia được chọn → hai nút con |
|---|---|---|---|---|
| #0 (0) | 61.051; [44.259; 16.792] | 0,398794 | `lead_time` ≤ 14,5: 0,020117; `market_segment_Online TA` ≤ 0,5: 0,017743; `deposit_type_Non Refund` ≤ 0,5: 0,010859; `deposit_type_No Deposit` ≤ 0,5: 0,009867; `distribution_channel_TA/TO` ≤ 0,5: 0,009082 (7.767) | `lead_time` ≤ 14,5 (Gain 0,020117) → #1: 17.021; #2: 44.030 |
| #2 (1) | 44.030; [29.174; 14.856] | 0,447127 | `market_segment_Online TA`: 0,021794; `country_PRT`: 0,021233; `customer_type_Transient`: 0,014562; `market_segment_Offline TA/TO`: 0,013611; `total_of_special_requests`: 0,012936 (7.045) | `market_segment_Online TA` ≤ 0,5 (Gain 0,021794; (n_nút/n)·Gain 0,015718) → #17: 16.111; #18: 27.919 |
| #18 (2) | 27.919; [16.285; 11.634] | 0,486124 | `total_of_special_requests`: 0,049179; `country_PRT`: 0,011183; `customer_type_Transient-Party`: 0,010536; `customer_type_Transient`: 0,010119; `previous_cancellations`: 0,006557 (5.360) | `total_of_special_requests` ≤ 0,5 (Gain 0,049179; (n_nút/n)·Gain 0,022490) → #25: 10.084; #26: 17.835 |
| #26 (3) | 17.835; [12.506; 5.329] | 0,419033 | `country_PRT`: 0,018410; `previous_cancellations`: 0,010366; `customer_type_Transient-Party`: 0,006455; `lead_time`: 0,005791; `customer_type_Transient`: 0,004530 (4.109) | `country_PRT` ≤ 0,5 (Gain 0,018410; (n_nút/n)·Gain 0,005378) → #29: 14.531; #30: 3.304 |

Bảng: Ba lá tiêu biểu của cây luật rủi ro {#bang-dt-la cot=1.2,1.4,3.2,1.7,2.3,1.8,4.4}
| Lá | Mẫu | Phân bố lớp [0; 1] | Gini | Nhãn lá (xác suất) | Mức rủi ro | Hành động |
|---|---|---|---|---|---|---|
| 24 | 662 | [15; 647] | 0,044290 | 1 (0,9773) | Cao | Liên hệ trưởng đoàn / đại lý xác nhận danh sách |
| 21 | 7.537 | [7.482; 55] | 0,014488 | 0 (0,9927) | Thấp | Không cần hành động |
| 30 | 3.304 | [1.652; 1.652] | 0,500000 | 0 (0,5000) | Trung bình | Gửi email / SMS nhắc xác nhận |

**Cây cuối.** Kết thúc dựng cây, log ghi 31 nút, 16 lá, độ sâu 4; các mảng `feature_`, `threshold_`, `value_` của mô hình final đều có 31 phần tử, khớp cấu trúc này. Chín đặc trưng có độ quan trọng dương theo log: `country_PRT` 0,2708; `total_of_special_requests` 0,2299; `lead_time` 0,2186; `market_segment_Online TA` 0,1675; `deposit_type_Non Refund` 0,0642; `customer_type_Transient` 0,0301; `market_segment_Direct` 0,0148; `previous_bookings_not_canceled` 0,0029; `meal_SC` 0,0011. Tại lá 30, hai lớp bằng nhau nên cây chọn lớp đứng trước là 0; bảng hành động lại xếp lá này vào mức Trung bình.

**Điểm validation.** Trên 13.090 đơn ở PHẦN 2: F1 0,558456; F1 macro 0,706683; precision 0,628870; recall 0,502222; accuracy 0,781589; ROC-AUC 0,803246; PR-AUC 0,566996; log loss 0,457165; ma trận nhầm lẫn (hàng thật 0/1) [[8.423, 1.067], [1.792, 1.808]]. Log chốt giữ nguyên các điểm này và gán lá → hành động theo ngưỡng Thấp ≤ 0,07, Cao ≥ 0,80.

**Áp dụng lên mẫu.** Đơn ở vị trí 885 của tập validation đi theo #0 → #2 → #18 → #26 và rơi vào lá 30; các phép so sánh và số tiền tính tiếp ở mục “Đường đi trong cây luật rủi ro” và “Ba khoản tiền từ cùng một đơn” dưới đây.

#### Huấn luyện Random Forest: mô hình xác suất hủy

Nguồn train và validation là `models/logs/xac_suat_huy/train__random_forest__20261227-133716.log` (PHẦN 1 và PHẦN 2, run `random_forest_20261227-133716-830283`); nguồn chốt là `finalize__random_forest__20261228-110011.log`.

**Đầu vào và tiền xử lý.** Tập train gồm 61.051 đơn × 32 cột; nhãn có 44.259 đơn không hủy (72,50%) và 16.792 đơn hủy (27,50%). Bước `prep` không chuẩn hóa vì là mô hình cây, nhưng bật thêm `them_dai_ly = True` và `them_lich = True`: thêm mã đại lý (One-hot Encoding 21 nhóm) và bốn cột thời gian `arrival_dow`, `booking_dow`, `arrival_date_week_number`, `stays_in_weekend_nights`. Ma trận ra thưa 61.051 × 94, có 1.146.967 phần tử khác 0 (mật độ 19,9862%). Các cột đầu tiên là `lead_time`, `adr`, `total_nights`, `previous_cancellations`, `previous_bookings_not_canceled`, `total_of_special_requests`, …, rồi đến các cột One-hot và bốn cột thời gian.

**Khởi tạo và tham số.** `n_estimators = 100` cây độc lập; mỗi cây nhận một mẫu Bootstrap lấy có hoàn lại 61.051 dòng từ tập train. Mỗi nút chọn ngẫu nhiên $m=\max(1,\lfloor 0{,}33\times94\rfloor)=31$ trong 94 đặc trưng. Cấu hình: `criterion = gini`, `max_depth = None`, `min_samples_split = 2`, `min_samples_leaf = 5`, `min_impurity_decrease = 0`, `class_weight = balanced` (tính lại trên từng mẫu Bootstrap), `voting = hard`, `random_state = 42`.

**Bootstrap, chọn cột và dựng cây.** @bang-rf1-cay trích ba dòng trong log, mỗi dòng ứng với một cây sau khi dựng xong.

Bảng: Ba cây tiêu biểu của mô hình xác suất hủy {#bang-rf1-cay cot=1.5,3.8,2.4,2.4,2.4}
| Cây | Dòng khác nhau trong mẫu Bootstrap | Số nút | Số lá | Độ sâu |
|---:|---:|---:|---:|---:|
| 1 | 63,4% | 9.155 | 4.578 | 38 |
| 50 | 63,2% | 9.119 | 4.560 | 38 |
| 100 | 63,4% | 9.161 | 4.581 | 34 |

Chạy hết 100 cây được 909.566 nút, 454.833 lá, độ sâu lớn nhất 51; tỷ lệ dòng khác nhau của các mẫu Bootstrap nằm trong khoảng 62,9%–63,5%, quanh mức lý thuyết $1-e^{-1}\approx63{,}2\%$. Độ quan trọng trung bình theo log: `lead_time` 0,1729; `country_PRT` 0,1128; `adr` 0,0832; `total_of_special_requests` 0,0702; `arrival_date_week_number` 0,0580; các đặc trưng còn lại ở @bang-imp-rf-xac-suat.

**Gộp phiếu.** Với Hard Voting, mỗi cây bỏ một phiếu cho lớp có xác suất cao nhất tại lá của mẫu; xác suất thô của lớp bằng số phiếu chia cho 100. Với đơn ở vị trí 885, tính lại từ 100 cây trong `models/final/xac_suat_huy__random_forest.pkl` được 15 cây phiếu 0 và 85 cây phiếu 1, nên xác suất thô là 0,15 và 0,85.

**Hiệu chỉnh khi chốt.** Log chốt ghi trên 13.090 đơn validation: P(hủy) trung bình trước hiệu chỉnh 0,3515, sau hiệu chỉnh 0,2750 (tỷ lệ hủy thật 0,2750). Hai hệ số Sigmoid Calibration đọc từ mô hình final là $a=-0{,}8786622910$, $b=0{,}6384653208$; hai ngưỡng rủi ro trong log chốt là 0,2556669644 (Thấp) và 0,6537590508 (Cao).

**Điểm validation.** Trên 13.090 đơn ở PHẦN 2: F1 0,702910; precision 0,650142; recall 0,765000; specificity 0,843836; accuracy 0,822154; balanced accuracy 0,804418; ROC-AUC 0,890383; PR-AUC 0,755151; Brier 0,125349; log loss 0,394708; ma trận nhầm lẫn [[8.008, 1.482], [846, 2.754]]. Các chỉ số này là của run nguồn trước khi hiệu chỉnh, được ghi trong log validation và `models/final/xac_suat_huy__random_forest.json`; bước chốt chỉ áp hai ngưỡng lên xác suất đã hiệu chỉnh.

**Áp dụng lên mẫu.** Với đơn ở vị trí 885, xác suất thô 0,15 và 0,85 qua Sigmoid Calibration thành $p=0{,}7079944026$; phần “Từ phiếu của từng cây đến mức rủi ro của đơn” dưới đây đi tiếp tới mức rủi ro Cao.

#### Huấn luyện Random Forest: mô hình thời điểm hủy

Nguồn train và validation là `models/logs/thoi_diem_huy/train__random_forest__20261227-143500.log` (PHẦN 1 và PHẦN 2, run `random_forest_20261227-143500-938150`); nguồn chốt là `finalize__random_forest__20261228-110016.log`.

**Đầu vào và tiền xử lý.** Tập train chỉ gồm các đơn đã hủy: 16.792 dòng × 32 cột. Nhãn `cancel_timing` có Sát ngày 3.314 (19,74%), Sớm 8.985 (53,51%) và Vừa 4.493 (26,76%). Bước `prep` không chuẩn hóa, không bật thêm nhóm đặc trưng (`them_dai_ly = False`, `them_lich = False`), One-hot Encoding tám cột phân loại và `country` (`country` giữ 10 nhóm phổ biến nhất cùng một cột `infrequent`); đầu ra thưa 16.792 × 69, 243.963 phần tử khác 0 (mật độ 21,0558%).

**Khởi tạo và tham số.** `n_estimators = 100`; mỗi cây Bootstrap 16.792 dòng; mỗi nút xét ngẫu nhiên $m=\max(1,\lfloor 0{,}33\times69\rfloor)=22$ trong 69 đặc trưng. Cấu hình: `criterion = gini`, `max_depth = 12`, `min_samples_split = 2`, `min_samples_leaf = 2`, `min_impurity_decrease = 0`, `class_weight = balanced`, `voting = soft`, `random_state = 42`.

**Bootstrap, chọn cột và dựng cây.** @bang-rf2-cay trích ba cây; mọi cây đều dừng ở độ sâu 12 bằng `max_depth`.

Bảng: Ba cây tiêu biểu của mô hình thời điểm hủy {#bang-rf2-cay cot=1.5,3.8,2.4,2.4,2.4}
| Cây | Dòng khác nhau trong mẫu Bootstrap | Số nút | Số lá | Độ sâu |
|---:|---:|---:|---:|---:|
| 1 | 63,1% | 1.371 | 686 | 12 |
| 50 | 63,3% | 1.315 | 658 | 12 |
| 100 | 63,4% | 1.005 | 503 | 12 |

Chạy hết 100 cây được 131.556 nút và 65.828 lá. Độ quan trọng trung bình theo log: `lead_time` 0,5224; `adr` 0,0684; `total_nights` 0,0562; `distribution_channel_TA/TO` 0,0280; `total_of_special_requests` 0,0245; các đặc trưng còn lại ở @bang-imp-rf-thoi-diem.

**Gộp phiếu.** Với Soft Voting, mỗi cây giữ cả ba xác suất tại lá; điểm của lớp là trung bình cộng 100 cây, theo thứ tự lớp `Sat_ngay`, `Som`, `Vua`. Với đơn ở vị trí 885, tính lại từ mô hình final được tổng xác suất 100 cây cho ba lớp Sát ngày, Sớm, Vừa lần lượt là 9,1421023145; 41,1628892307; 49,6950084549, nên trung bình là 0,0914210231; 0,4116288923; 0,4969500845.

**Hiệu chỉnh khi chốt.** Log chốt ghi trên 3.600 đơn hủy của validation, xác suất trung bình trước → sau theo lớp: Sớm 0,4435 → 0,5257 (tỷ lệ thật 0,5342); Vừa 0,2999 → 0,2701 (0,2669); Sát ngày 0,2566 → 0,2041 (0,1989). Nhãn vẫn lấy từ xác suất thô; ba cặp hệ số Sigmoid Calibration đọc từ mô hình final nằm trong @bang-tho-thoi-diem.

**Điểm validation.** Trên 3.600 đơn ở PHẦN 2: macro-F1 0,698525; accuracy 0,746389; log loss 0,650686; F1 từng lớp Sớm 0,838445, Vừa 0,588367, Sát ngày 0,668765; ma trận nhầm lẫn (hàng Sớm, Vừa, Sát ngày) [[1.736, 152, 35], [340, 526, 95], [142, 149, 425]]. Log loss ghi trong log/JSON tính trên xác suất thô trước hiệu chỉnh; mô hình final trả xác suất đã hiệu chỉnh nhưng vẫn giữ nhãn lấy từ xác suất thô.

**Áp dụng lên mẫu.** Đơn ở vị trí 885 có nhãn thô là Vừa; phần “Phân biệt nhãn thời điểm với xác suất dùng để tính tiền” dưới đây đi qua hiệu chỉnh và chuẩn hóa ba xác suất.

#### Huấn luyện Ridge Regression: ba mô hình mốc 7, 14 và 30 ngày

Nguồn train và validation: mốc 7 ngày `models/logs/du_bao_phong_k7/train__ridge__20261227-134354.log` (run `ridge_20261227-134354-967554`); mốc 14 ngày `models/logs/du_bao_phong_k14/train__ridge__20261227-134355.log` (run `ridge_20261227-134355-701752`); mốc 30 ngày `models/logs/du_bao_phong_k30/train__ridge__20261227-134356.log` (run `ridge_20261227-134356-403390`). Nguồn chốt tương ứng: `finalize__ridge__20261228-110022.log`, `finalize__ridge__20261228-110031.log`, `finalize__ridge__20261228-110033.log` trong cùng thư mục log.

**Đầu vào và tiền xử lý.** Cả ba mô hình dùng bảng theo đêm: tập train 807 dòng × 22 cột; nhãn `occupied_rooms` có min 21, max 226, trung bình 153,5, độ lệch chuẩn 52,67. Mỗi mô hình lấy 9 cột: bốn cột số theo mốc (`otb_k`, `otb_(k+7)`, `otb_(k+14)`, `exp_cancel_k`), `is_weekend`, `year`, cùng ba cột phân loại `hotel`, `day_of_week`, `month`. Bước `prep` chuẩn hóa 6 cột số bằng trung bình và độ lệch chuẩn của tập train rồi One-hot Encoding ba cột phân loại (2 + 7 + 12 = 21 cột chỉ báo), ra ma trận đặc 807 × 27 cho cả ba mô hình. Danh sách đặc trưng của mốc 7 ngày bắt đầu bằng `otb_7`, `otb_14`, `otb_21`, `exp_cancel_7`, `is_weekend`, `year`, rồi `hotel_City Hotel`, `hotel_Resort Hotel`, bảy cột `day_of_week_*` và mười hai cột `month_*`; mốc 14 và 30 thay `otb_*`, `exp_cancel_*` đúng theo mốc.

**Khởi tạo và tham số.** Mỗi mô hình có 27 hệ số và một hệ số chặn; nhãn được chuẩn hóa thành $y'=(y-153{,}514)/52{,}6666$, rồi đổi lại đơn vị phòng khi kết thúc. Khởi tạo $w=0$ (27 phần tử), $b=0$, vận tốc Momentum $v_w=v_b=0$. Tham số: $\eta=0{,}01$ với lịch `constant`, `epochs` tối đa 1.000, `batch_size = 256`, mỗi epoch 4 mini-batch (256, 256, 256, 39 dòng), `momentum = 0,9`, $\alpha=0{,}03$ cho mốc 7 và 14, $\alpha=0{,}1$ cho mốc 30, `early_stopping = False`, `tol = 10⁻⁵`, `n_iter_no_change = 5`.

**Bước học ở mini-batch.** Với mỗi batch, log ghi dự đoán trung bình B2, loss MSE trước cập nhật B3, chuẩn đạo hàm `dw` và giá trị `db` ở B4, chuẩn bước cập nhật `Δw` ở B5, rồi sau cập nhật $\|w\|$ và $b$. Cập nhật theo Momentum: $v_w'=0{,}9v_w-\eta\nabla_w$, $w'=w+v_w'$ (và tương tự cho $b$); hàm mục tiêu cuối epoch là $J=\frac{1}{2}\mathrm{MSE}+\frac{\alpha}{2}\|w\|_2^2$. @bang-ridge-batch chép mini-batch đầu tiên của epoch 1 cho cả ba mô hình.

Bảng: Mini-batch đầu tiên của epoch 1 ở ba mô hình Ridge Regression {#bang-ridge-batch cot=1.6,1.2,1.6,1.8,1.8,1.7,1.9,1.5,1.4}
| Mốc | m_b | B2 ŷ tb | B3 loss | B4 ‖dw‖ | B4 db | B5 ‖Δw‖ | ‖w‖ | b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 ngày | 256 | 0,0000 | 0,935823 | 1,673 | −0,0468 | 0,01673 | 0,0167 | +0,0005 |
| 14 ngày | 256 | 0,0000 | 0,935823 | 1,653 | −0,0468 | 0,01653 | 0,0165 | +0,0005 |
| 30 ngày | 256 | 0,0000 | 0,935823 | 1,556 | −0,0468 | 0,01556 | 0,0156 | +0,0005 |

Ba dòng của @bang-ridge-batch có cùng B2 và B3 vì khởi tạo bằng 0, cùng thứ tự xáo trộn và cùng nhãn; chúng khác nhau ở chuẩn đạo hàm do 27 đặc trưng khác nhau. Kết thúc epoch 1: loss_train lần lượt 0,525709; 0,539939; 0,593286; hàm mục tiêu 0,263209; 0,270313; 0,297650; $\|w\|$ 0,1538; 0,1515; 0,1419; cả 27/27 trọng số khác 0.

Bảng: Epoch tiêu biểu của ba mô hình Ridge Regression {#bang-ridge-epoch cot=1.9,1.2,2.6,2.6,7.5}
| Mốc | Epoch | loss_train (MSE) | Hàm mục tiêu | Diễn biến |
|---|---:|---:|---:|---|
| 7 ngày | 1 | 0,525709 | 0,263209 | khởi đầu |
| 7 ngày | 2 | 0,118483 | 0,061857 | |
| 7 ngày | 11 | 0,066634 | 0,038182 | |
| 7 ngày | 88 | 0,045987 | 0,030990 | epoch tốt nhất |
| 7 ngày | 93 | 0,045938 | 0,030997 | 5 epoch 89–93 không cải thiện; dừng, dùng bộ epoch 93 |
| 14 ngày | 1 | 0,539939 | 0,270313 | khởi đầu |
| 14 ngày | 2 | 0,148841 | 0,076950 | |
| 14 ngày | 11 | 0,099754 | 0,054540 | |
| 14 ngày | 88 | 0,071596 | 0,044868 | epoch tốt nhất |
| 14 ngày | 93 | 0,071489 | 0,044897 | 5 epoch 89–93 không cải thiện; dừng, dùng bộ epoch 93 |
| 30 ngày | 1 | 0,593286 | 0,297650 | khởi đầu |
| 30 ngày | 2 | 0,229095 | 0,122010 | |
| 30 ngày | 11 | 0,159790 | 0,095234 | |
| 30 ngày | 38 | 0,143607 | 0,091246 | epoch tốt nhất |
| 30 ngày | 43 | 0,143445 | 0,091304 | 5 epoch 39–43 không cải thiện; dừng, dùng bộ epoch 43 |

Hai mốc 7 và 14 ngày dừng ở epoch 93, mốc 30 ngày dừng ở epoch 43; cả ba đều báo hội tụ và không phân kỳ. Vì `early_stopping = False`, mô hình giữ bộ $(w,b)$ của epoch cuối (93, 93, 43), không phải epoch tốt nhất được log ghi nhận (88, 88, 38).

**Hệ số cuối.** Log ghi `n_coef = 27`, `n_coef_nonzero = 27` cho cả ba; `coef_abs_max` lần lượt 31,7003; 32,6364; 21,3881 và `coef_l2_norm` 38,5290; 41,1391; 32,9589. @bang-ridge-cuoi liệt kê chín đặc trưng tiêu biểu, tính lại từ `models/final/du_bao_phong_k*.pkl`; bảng đầy đủ 27 hệ số của ba mô hình ở @bang-he-so-ridge.

Bảng: Hệ số tiêu biểu của ba mô hình Ridge Regression, tính bằng phòng {#bang-ridge-cuoi cot=7,3.2,3.2,3.2}
| Đặc trưng | Mốc 7 ngày | Mốc 14 ngày | Mốc 30 ngày |
|---|---:|---:|---:|
| Số phòng đang giữ tại mốc $k$ | 31,700311 | 32,636427 | 21,388105 |
| Số phòng đang giữ tại mốc $k+7$ | 14,527590 | 11,919075 | 14,843704 |
| Số phòng đang giữ tại mốc $k+14$ | 2,946740 | 2,300283 | 7,534124 |
| Số hủy dự kiến tại mốc $k$ | −1,846511 | −1,179486 | −0,099729 |
| Cuối tuần | −1,242606 | −1,645987 | −1,611126 |
| Năm | 0,850987 | 0,764783 | 1,380183 |
| Resort Hotel | −0,946494 | −2,922679 | −4,538342 |
| Thứ Năm | −0,422983 | −0,189443 | −0,058315 |
| Tháng 9 | 5,092134 | 7,071168 | 5,438931 |
| Hệ số chặn | 153,142670 | 153,121824 | 153,508394 |

**Điểm validation.** @bang-ridge-val là các chỉ số ở PHẦN 2 của log train (và cũng là `val` trong JSON final), trên 362 đêm validation.

Bảng: Điểm validation của ba mô hình Ridge Regression {#bang-ridge-val cot=2.4,2.7,2.7,2.2,2.7,2.7}
| Mốc | MAE | RMSE | R² | Sai số lớn nhất | bias |
|---|---:|---:|---:|---:|---:|
| 7 ngày | 7,591453 | 9,951512 | 0,955019 | 42,682873 | −2,710730 |
| 14 ngày | 9,917121 | 12,610285 | 0,927773 | 51,548643 | −3,262802 |
| 30 ngày | 14,392637 | 18,386878 | 0,846445 | 67,806252 | −4,291747 |

Log chốt ghi thêm sức chứa ước tính (phân vị 99% số phòng có khách trên train): City Hotel 225, Resort Hotel 184; số đêm đoán thiếu trên 362 lần lượt 206, 205, 192; biên an toàn 18,7796; 23,6652; 35,9356 phòng.

**Áp dụng lên mẫu.** Đêm ở vị trí 15 của bảng theo đêm validation được tính ở mục “Dự báo trước 7 ngày” và “Đối chiếu ba mốc và quyết định nhận thêm” dưới đây.

#### Huấn luyện Logistic Regression: mô hình đánh giá khẩn

Nguồn train và validation là `models/logs/review_khan/train__logistic__20261227-135226.log` (PHẦN 1 và PHẦN 2, run `logistic_20261227-135226-301162`); nguồn chốt là `finalize__logistic__20261227-135447.log`.

**Đầu vào và tiền xử lý.** Tập train có 105.000 đánh giá (văn bản đã chuẩn hóa chữ thường và phủ định trước khi chia tập), độ dài trung bình 840 ký tự. Nhãn `urgent` gồm 90.924 đánh giá không khẩn (86,59%) và 14.076 đánh giá khẩn (13,41%). Bước `vec` là `TfidfVectorizer` với `min_df = 2`, `max_features = 10.000`, `ngram_range = (1, 2)`, `sublinear_tf = True`, không bỏ từ dừng; từ điển có 10.000 từ/cụm từ. Ma trận ra thưa 105.000 × 10.000, 16.283.455 phần tử khác 0 (mật độ 1,5508%).

**Khởi tạo và tham số.** Nhãn lớp 0 → 0, lớp 1 → 1; tỷ lệ lớp 1 trong train là 0,1341. Trọng số mẫu bằng 1 cho mọi mẫu. Khởi tạo $w=0$ (10.000 phần tử), $b=0$, vận tốc Momentum $v_w=v_b=0$. Tham số: $\eta=0{,}5$ với lịch `adaptive`, `epochs` tối đa 200, `batch_size = 256`, mỗi epoch 411 mini-batch (batch cuối 40 mẫu), `momentum = 0{,}9`, $\alpha=10^{-5}$ (Regularization L2), `l1_ratio = 0`, `early_stopping = False`, `tol = 10⁻⁴`, `n_iter_no_change = 5`.

**Bước học ở mini-batch.** Cùng quy ước cột như bảng Ridge; ở đây B2 là xác suất khẩn trung bình, B3 là Cross-entropy nhị phân của batch trước cập nhật, B4 là chuẩn đạo hàm `dw` và giá trị `db`, B5 là chuẩn bước cập nhật; hàm mục tiêu cuối epoch là Cross-entropy cộng $\frac{\alpha}{2}\|w\|_2^2$. @bang-logistic-batch trích batch 1, batch 2 và batch cuối của epoch 1.

Bảng: Mini-batch tiêu biểu của mô hình đánh giá khẩn {#bang-logistic-batch cot=2.4,1.2,1.6,1.9,1.8,1.6,1.9,1.5,1.5}
| Epoch, batch | m_b | B2 ŷ tb | B3 loss | B4 ‖dw‖ | B4 db | B5 ‖Δw‖ | ‖w‖ | b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1, 1 | 256 | 0,5000 | 0,693147 | 0,09663 | +0,371 | 0,04832 | 0,0483 | −0,1855 |
| 1, 2 | 256 | 0,4510 | 0,624228 | 0,08352 | +0,326 | 0,08302 | 0,1306 | −0,5155 |
| 1, 411 | 40 | 0,0941 | 0,245242 | 0,04173 | −0,00591 | 0,03721 | 17,1685 | −2,1665 |

Batch đầu có xác suất trung bình đúng 0,5000 và loss $\ln 2=0{,}693147$ vì $w=0$, $b=0$. Kết thúc epoch 1: loss_train (Cross-entropy) 0,237112; hàm mục tiêu 0,238586; $\|w\|$ 17,1685; 10.000/10.000 trọng số khác 0.

Bảng: Epoch tiêu biểu của mô hình đánh giá khẩn {#bang-logistic-epoch cot=1.5,1.8,2.4,2.4,7.5}
| Epoch | η | loss_train (BCE) | Hàm mục tiêu | Diễn biến |
|---:|---:|---:|---:|---|
| 1 | 0,5 | 0,237112 | 0,238586 | khởi đầu |
| 2 | 0,5 | 0,197855 | 0,201085 | |
| 13 | 0,5 | 0,141175 | 0,154238 | |
| 61 | 0,5 | 0,124943 | 0,147362 | 5 epoch 57–61 không cải thiện; từ epoch 62 η = 0,1 |
| 63 | 0,1 | 0,124451 | 0,146899 | epoch tốt nhất |
| 68 | 0,1 | 0,124366 | 0,146880 | 5 epoch không cải thiện; từ epoch 69 η = 0,02 |
| 93 | 3,2×10⁻⁵ | 0,124333 | 0,146864 | lần giảm tiếp theo có hiệu lực từ epoch 94 |
| 98 | 6,4×10⁻⁶ | 0,124333 | 0,146864 | từ epoch 99 η = 1,28×10⁻⁶ |
| 103 | 1,28×10⁻⁶ | 0,124333 | 0,146864 | 5 epoch 99–103 không cải thiện; dừng |

Lịch `adaptive` giảm $\eta$ còn 0,1; 0,02; 0,004; 0,0008; 0,00016; 3,2×10⁻⁵; 6,4×10⁻⁶; 1,28×10⁻⁶, có hiệu lực lần lượt từ các epoch 62, 69, 74, 79, 84, 89, 94, 99. Đến hết epoch 103, 5 epoch liên tiếp không cải thiện và $\eta/5=2{,}56\times10^{-7}\le10^{-6}$ nên quá trình dừng. `best_epoch` trong log là 63, nhưng `early_stopping = False` nên mô hình giữ bộ tham số của epoch cuối 103.

**Mô hình cuối.** Có 10.000 hệ số, cả 10.000 khác 0; giá trị tuyệt đối của hệ số lớn nhất là 8,804244 (`great`, âm); chuẩn L2 của hệ số 67,1278; hệ số chặn −1,93036202 (tính lại từ mô hình final). Mười trọng số có giá trị tuyệt đối lớn nhất theo log: `great` −8,804244; `not` +6,609945; `comfortable` −6,403203; `dirty` +6,382838; `excellent` −5,983444; `rude` +5,839805; `no` +5,536593; `terrible` +5,395030; `worst` +5,345720; `not stay` +5,246284. Bảng hai phía đầy đủ ở @bang-tu-khoa-logistic.

**Điểm validation.** Trên 22.500 đánh giá ở PHẦN 2: F1 0,767630; precision 0,836527; recall 0,709218; accuracy 0,942444; balanced accuracy 0,843882; ROC-AUC 0,974646; PR-AUC 0,869822; Brier 0,0414125; log loss 0,139514; ma trận nhầm lẫn [[19.066, 418], [877, 2.139]]. Log chốt chọn ngưỡng khẩn 0,201584 trên validation; tại ngưỡng này recall 0,9002, precision 0,6722 và 17,95% đánh giá được gắn cờ.

**Áp dụng lên mẫu.** Đánh giá ở vị trí 5.455 của tập validation được tính ở mục “Đặc trưng văn bản và mức khẩn” dưới đây: tổng đóng góp 13 từ/cụm −3,45808094, cộng hệ số chặn −1,93036202 được −5,38844296, qua Sigmoid ra xác suất 0,00454830, dưới ngưỡng 0,20158450.

#### Huấn luyện Softmax Regression: mô hình cảm xúc

Nguồn train và validation là `models/logs/cam_xuc/train__softmax__20261227-140326.log` (PHẦN 1 và PHẦN 2, run `softmax_20261227-140326-220731`); nguồn chốt là `finalize__softmax__20261227-141048.log`.

**Đầu vào và tiền xử lý.** Tập train có 105.000 đánh giá; nhãn `sentiment` gồm Tích cực 76.763 (73,11%), Tiêu cực 14.076 (13,41%) và Trung lập 14.161 (13,49%). Bước `vec` là `TfidfVectorizer` giống mô hình đánh giá khẩn (`min_df = 2`, `max_features = 10.000`, `ngram_range = (1, 2)`, `sublinear_tf = True`), ma trận ra thưa 105.000 × 10.000, 16.283.455 phần tử khác 0 (mật độ 1,5508%), từ điển 10.000 từ/cụm từ.

**Khởi tạo và tham số.** Nhãn được mã hóa One-hot theo thứ tự cột `Tich_cuc` → cột 0, `Tieu_cuc` → cột 1, `Trung_lap` → cột 2; tỷ lệ ba lớp trong train là [0,7311, 0,1341, 0,1349]. Trọng số mẫu cân bằng lớp $w_i=m/(K\cdot m_\text{lớp})$: Tích cực 0,4559; Tiêu cực 2,4865; Trung lập 2,4716. Khởi tạo $W=0$ (10.000 × 3), $b=0$ (3 phần tử), vận tốc Momentum $v_W=v_b=0$. Tham số: $\eta=0{,}5$ lịch `adaptive`, `epochs` tối đa 200, `batch_size = 256`, 411 mini-batch mỗi epoch (batch cuối 40), `momentum = 0{,}9`, $\alpha=10^{-5}$, `l1_ratio = 0`, `class_weight = balanced`, `early_stopping = False`, `tol = 10⁻⁴`, `n_iter_no_change = 5`.

**Bước học ở mini-batch.** B2 là trung bình của xác suất lớn nhất trong từng mẫu của batch; B3 là Cross-entropy có trọng số của batch trước cập nhật; B4 là chuẩn đạo hàm `dW` và `db`; B5 là chuẩn bước cập nhật; hàm mục tiêu cuối epoch cộng thêm $\frac{\alpha}{2}\|W\|_F^2$. @bang-softmax-batch trích ba dòng của epoch 1.

Bảng: Mini-batch tiêu biểu của mô hình cảm xúc {#bang-softmax-batch cot=2.4,1.2,1.8,1.9,1.8,1.8,1.9,1.6,1.5}
| Epoch, batch | m_b | B2 max ŷ tb | B3 loss | B4 ‖dW‖ | B4 ‖db‖ | B5 ‖ΔW‖ | ‖W‖ | ‖b‖ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1, 1 | 256 | 0,3333 | 1,098612 | 0,07399 | 0,03137 | 0,03700 | 0,0370 | 0,0157 |
| 1, 2 | 256 | 0,3372 | 1,096829 | 0,07586 | 0,07363 | 0,05550 | 0,0866 | 0,0665 |
| 1, 411 | 40 | 0,6541 | 0,769542 | 0,1572 | 0,05277 | 0,1011 | 27,4543 | 0,5735 |

Batch đầu có xác suất lớn nhất trung bình 0,3333 và loss $\ln 3=1{,}098612$ do $W=0$, $b=0$. Kết thúc epoch 1: loss_train (Cross-entropy) 0,639808; hàm mục tiêu 0,643577; $\|W\|$ 27,4543; 30.000/30.000 trọng số khác 0.

Bảng: Epoch tiêu biểu của mô hình cảm xúc {#bang-softmax-epoch cot=1.5,1.8,2.4,2.4,7.5}
| Epoch | η | loss_train (CE) | Hàm mục tiêu | Diễn biến |
|---:|---:|---:|---:|---|
| 1 | 0,5 | 0,639808 | 0,643577 | khởi đầu |
| 2 | 0,5 | 0,569105 | 0,576334 | |
| 20 | 0,5 | 0,429257 | 0,465338 | |
| 41 | 0,5 | 0,407148 | 0,457975 | 5 epoch 37–41 không cải thiện; từ epoch 42 η = 0,1 |
| 43 | 0,1 | 0,403470 | 0,454490 | |
| 54 | 0,02 | 0,402246 | 0,454125 | epoch tốt nhất |
| 64 | 0,004 | 0,402088 | 0,454064 | 5 epoch không cải thiện; từ epoch 65 η = 0,0008 |
| 69 | 0,0008 | 0,402078 | 0,454057 | 5 epoch không cải thiện; từ epoch 70 η = 0,00016 |
| 89 | 1,28×10⁻⁶ | 0,402078 | 0,454057 | 5 epoch 85–89 không cải thiện; dừng |

Lịch `adaptive` giảm $\eta$ còn 0,1; 0,02; 0,004; 0,0008; 0,00016; 3,2×10⁻⁵; 6,4×10⁻⁶; 1,28×10⁻⁶, với các giá trị mới có hiệu lực từ epoch 42, 54, 60, 65, 70, 75, 80 và 85. Đến hết epoch 89, 5 epoch không cải thiện và $\eta/5=2{,}56\times10^{-7}\le10^{-6}$ nên dừng. `best_epoch` là 54, nhưng `early_stopping = False` nên mô hình giữ bộ $(W,b)$ của epoch cuối 89.

**Mô hình cuối.** Có 30.000 hệ số (10.000 × 3 lớp), cả 30.000 khác 0; giá trị tuyệt đối của hệ số lớn nhất là 7,10599; $\|W\|_F$ = 101,9604; hệ số chặn theo thứ tự lớp `Tich_cuc`, `Tieu_cuc`, `Trung_lap` là 0,286148; −0,232974; −0,0531736 (tính lại từ mô hình final). Vài trọng số tiêu biểu trong log (`Tich_cuc`; `Tieu_cuc`; `Trung_lap`): `great` (+7,1060; −6,4094; −0,6966), `excellent` (+5,7176; −4,4903; −1,2273), `average` (−3,2588; −2,0005; +5,2593), `not` (−5,0694; +4,2053; +0,8640), `poor` (−4,9992; +4,0749; +0,9243). Hai bảng 10 từ mỗi phía ở @bang-tu-khoa-softmax-duong và @bang-tu-khoa-softmax-am.

**Điểm validation.** Trên 22.500 đánh giá ở PHẦN 2: macro-F1 0,732497; F1 weighted 0,838857; accuracy 0,825511; balanced accuracy 0,767181; log loss 0,422174; F1 từng lớp Tiêu cực 0,769872, Trung lập 0,516695, Tích cực 0,910924; ma trận nhầm lẫn (hàng Tiêu cực, Trung lập, Tích cực) [[2.402, 562, 52], [581, 1.942, 511], [241, 1.979, 14.230]].

**Áp dụng lên mẫu.** Đánh giá ở vị trí 5.455 được tính ở mục “Vì sao Softmax chọn Tích cực?” dưới đây: điểm $z$ ba lớp 1,49056248; −2,91564394; 1,42508145, qua softmax ra xác suất Tích cực 0,51313150, Tiêu cực 0,00626091, Trung lập 0,48060759.

#### Huấn luyện Lasso Regression: mô hình số sao

Nguồn train là `models/logs/so_sao/train__lasso__20261228-122019.log`, PHẦN 2 (dòng 30.219–45.827, run `lasso_20261228-122152-009276`); nguồn validation là `models/logs/so_sao/validation__20261228-123203.log`, PHẦN 3 (dòng 194–291); nguồn chốt là `finalize__lasso__20261228-131942.log`.

**Đầu vào và tiền xử lý.** Tập train có 105.000 đánh giá; nhãn `Rating` là số sao nguyên từ 1 đến 5, trung bình 3,942, độ lệch chuẩn 1,184. Bước `vec` là `TextFeatures`: TF-IDF với `min_df = 2`, `max_features = 10.000`, `ngram_range = (1, 2)`, `sublinear_tf = False` (tần suất trực tiếp), ghép thêm bốn thống kê từ điển ở bốn cột cuối: `ty_le_khen`, `ty_le_che`, `lan_lon_khen_che`, `can_bang_khen_che` (bật `them_khen_che = True`). Ma trận ra thưa 105.000 × 10.004, 16.639.134 phần tử khác 0 (mật độ 1,5840%), từ điển 10.000 từ/cụm từ.

**Khởi tạo và tham số.** Nhãn được chuẩn hóa thành $y'=(y-3{,}94214)/1{,}1837$, rồi đổi lại đơn vị sao khi kết thúc. Khởi tạo $w=0$ (10.004 phần tử), $b=0$, vận tốc Momentum $v_w=v_b=0$. Tham số: $\eta=0{,}1$ lịch `constant`, `epochs` tối đa 200, `batch_size = 256`, 411 mini-batch mỗi epoch (batch cuối 40), `momentum = 0{,}9`, $\alpha=10^{-6}$, `early_stopping = False`, `tol = 10⁻³`, `n_iter_no_change = 5`. Sau mỗi lần cập nhật có bước Soft-thresholding kéo từng hệ số về phía 0 một lượng $\tau=\eta\alpha=0{,}1\times10^{-6}=10^{-7}$ (hệ số nào có độ lớn không vượt quá $\tau$ về đúng 0).

**Bước học ở mini-batch.** B2 là dự đoán trung bình; B3 là loss MSE của batch trước cập nhật; B4 là đạo hàm phần MSE (`dw`, `db`); B5 là chuẩn bước cập nhật sau cả Momentum và Soft-thresholding. Hàm mục tiêu cuối epoch là $J=\frac{1}{2}\mathrm{MSE}+\alpha\|w\|_1$. @bang-lasso-batch trích ba dòng của epoch 1.

Bảng: Mini-batch tiêu biểu của mô hình số sao {#bang-lasso-batch cot=2.4,1.2,1.6,1.9,1.8,1.6,1.9,1.5,1.5}
| Epoch, batch | m_b | B2 ŷ tb | B3 loss | B4 ‖dw‖ | B4 db | B5 ‖Δw‖ | ‖w‖ | b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1, 1 | 256 | 0,0000 | 0,994112 | 0,2965 | −0,0126 | 0,02965 | 0,0296 | +0,0013 |
| 1, 2 | 256 | 0,0150 | 0,906636 | 0,3122 | −0,0603 | 0,05730 | 0,0867 | +0,0084 |
| 1, 411 | 40 | 0,0780 | 0,483875 | 0,1183 | −0,0765 | 0,01772 | 5,4258 | −1,0953 |

Kết thúc epoch 1: loss_train (MSE) 0,414383; hàm mục tiêu 0,207480; $\|w\|$ 5,4258; 10.004/10.004 trọng số khác 0.

Bảng: Epoch tiêu biểu của mô hình số sao {#bang-lasso-epoch cot=1.4,2.6,2.6,8.4}
| Epoch | loss_train (MSE) | Hàm mục tiêu | Diễn biến |
|---:|---:|---:|---|
| 1 | 0,414383 | 0,207480 | khởi đầu |
| 2 | 0,369744 | 0,185331 | |
| 10 | 0,298496 | 0,150289 | |
| 19 | 0,281289 | 0,142000 | |
| 28 | 0,273872 | 0,138512 | |
| 32 | 0,271307 | 0,137310 | cải thiện; epoch tốt nhất |
| 33 | 0,270791 | 0,137071 | giảm 0,000239 < tol 0,001 nên tính không cải thiện (1/5) |
| 37 | 0,269283 | 0,136387 | giảm 0,000923 < tol 0,001; 5/5 không cải thiện; dừng |

Vì `tol = 10⁻³`, các epoch 33–37 tuy có lúc hạ hàm mục tiêu so với 0,137310 nhưng mức giảm chưa vượt ngưỡng nên bộ đếm 5 epoch không cải thiện chạy liên tục; log dừng ở epoch 37 và báo hội tụ. `early_stopping = False` nên mô hình giữ bộ tham số của epoch cuối 37, không phải epoch 32.

**Mô hình cuối.** Có 10.004 hệ số, cả 10.004 khác 0; giá trị tuyệt đối của hệ số lớn nhất là 2,787728 (`refund`, âm); chuẩn L2 của hệ số 30,3744; hệ số chặn 3,24754841 (tính lại từ mô hình final). Mười lăm trọng số có giá trị tuyệt đối lớn nhất theo log: `refund` −2,787728; `worst` −2,605859; `not recommend` −2,562590; `rude` −2,372942; `not` −2,330691; `only good` −2,120635; `not work` −2,065091; `not worth` −2,064329; `not disappointed` +2,025549; `terrible` −2,018225; `not stay` −2,006574; `will never` −1,968551; `no` −1,936327; `horrible` −1,934150; `dirty` −1,908564. Đầy đủ ở @bang-tu-khoa-lasso.

**Điểm validation.** Trên 22.500 đánh giá ở PHẦN 3 của log validation (và `val` trong JSON final): MAE 0,480464; RMSE 0,63594; R² 0,711356; median AE 0,402261; sai số lớn nhất 3,65898; bias 0,0219803.

**Áp dụng lên mẫu.** Đánh giá ở vị trí 5.455 được tính ở mục “Bốn số hạng bổ sung khi dự đoán số sao” dưới đây: cộng 13 số hạng TF-IDF với bốn đóng góp từ điển được 0,86975180, cộng hệ số chặn 3,24754841 được 4,11730021 sao.

### Từ một đơn đặt phòng đến số tiền có thể mất

Đơn ở vị trí 885 của bảng đơn đặt phòng có ngày đến dự kiến là 08/09/2016 tại Resort Hotel. Khách đặt trước 50 ngày, ở 3 đêm, giá trung bình mỗi đêm là 219, không đặt cọc (No Deposit). Trước hết, nhóm dùng thông tin lúc đặt để tính dự đoán, sau đó mới đối chiếu với ngày hủy thực tế.

#### Đường đi trong cây luật rủi ro

Ở mỗi nút trong @bang-duong-di-don, nếu giá trị không vượt ngưỡng thì đi sang trái, ngược lại đi sang phải. Hai điều kiện về phân khúc và quốc gia sử dụng cột chỉ báo sau One-hot Encoding. Giá trị 1 có nghĩa là đơn thuộc đúng nhóm ghi ở dòng đó.

Bảng: Bốn phép so sánh từ nút gốc đến lá của Decision Tree {#bang-duong-di-don cot=2,7,3,2}
| Nút | Đặc trưng | So sánh | Tới nút |
|---|---|---|---|
| 0 | Số ngày đặt trước | 50 > 14,5 | 2 |
| 2 | Phân khúc Online TA | 1 > 0,5 | 18 |
| 18 | Số yêu cầu đặc biệt | 1 > 0,5 | 26 |
| 26 | Mã quốc gia PRT | 1 > 0,5 | 30 |

Lá 30 chứa 1.652 đơn không hủy và 1.652 đơn hủy trên tập train. Tỷ lệ hủy là 1.652/3.304 = 50%. Khi hai lớp bằng nhau, Decision Tree chọn lớp đứng trước, tức lớp 0 (không hủy). Nếu chỉ đọc nhãn này, người dùng sẽ bỏ qua việc có tới một nửa số đơn ở lá đã hủy. Bảng hành động dùng tỷ lệ tại lá, xếp lá vào mức Trung bình và đề xuất gửi email hoặc SMS nhắc xác nhận.

#### Từ phiếu của từng cây đến mức rủi ro của đơn

Random Forest dự đoán xác suất hủy dùng Hard Voting. Trong 100 cây, 15 cây chọn không hủy và 85 cây chọn hủy. Như vậy xác suất thô của hai lớp lần lượt là 0,15 và 0,85. Mỗi cây chỉ đóng góp một phiếu, dù hai lớp trong lá của cây đó chênh lệch nhiều hay ít.

Với xác suất thô $r$, đặt $z=\ln(r/(1-r))$ và $u=1/(1+\exp(az+b))$. Mô hình đã học được hai hệ số $a=-0{,}8786622910$ và $b=0{,}6384653208$. Thay $r=0{,}85$ vào hai công thức, nhóm thu được:

$$z=1{,}7346010554, \qquad p=u=0{,}7079944026$$

Ở đây $p$ là xác suất hủy sau Sigmoid Calibration. Xác suất không hủy bằng $1-p=0{,}2920055974$.

Hai ngưỡng của mô hình xác suất hủy là 0,2556669644 và 0,6537590508. Xác suất sau hiệu chỉnh vượt ngưỡng trên nên ứng dụng hiển thị mức Cao. Mức này và đề xuất nhắc xác nhận có nguồn khác nhau: một bên dựa trên xác suất của cả Random Forest, bên kia tra theo lá 30 của cây luật.

#### Phân biệt nhãn thời điểm với xác suất dùng để tính tiền

Nếu khách hủy thì khả năng hủy sát ngày là bao nhiêu? Random Forest thứ hai dùng Soft Voting. Nhóm cộng các xác suất tại lá của 100 cây theo từng lớp rồi chia cho 100. Chẳng hạn, tổng ở cột Sát ngày là 9,1421023145. Đây là tổng xác suất nên có thể nhận giá trị không nguyên.

Bảng: Xác suất thô và các tham số hiệu chỉnh thời điểm hủy {#bang-tho-thoi-diem cot=3,4,4,4,4}
| Lớp | Tổng từ 100 cây | $r$ | $a$ | $b$ |
|---|---|---|---|---|
| Sát ngày | 9,1421023145 | 0,0914210231 | −1,2657357530 | 0,2777900802 |
| Sớm | 41,1628892307 | 0,4116288923 | −1,2712826702 | −0,6084083712 |
| Vừa | 49,6950084549 | 0,4969500845 | −1,3389574228 | −0,0161849411 |

Áp dụng cùng công thức tính $z$ và $u$ cho từng dòng của @bang-tho-thoi-diem. Ba giá trị $u$ có tổng 1,0782071218. Chia từng giá trị cho tổng này để thu được phân phối thời điểm với điều kiện đơn bị hủy.

Bảng: Các bước hiệu chỉnh xác suất khi biết đơn bị hủy {#bang-hieu-chinh-don}
| Lớp | $z$ | $u$ | Sau chuẩn hóa |
|---|---|---|---|
| Sát ngày | −2,2964063506 | 0,0397557306 | 0,0368720720 |
| Sớm | −0,3572356877 | 0,5384889135 | 0,4994299357 |
| Vừa | −0,0121998131 | 0,4999624777 | 0,4636979923 |

Trước hiệu chỉnh, lớp Vừa đứng đầu. Sau hiệu chỉnh, lớp Sớm vượt lên vì mỗi lớp có một cặp hệ số riêng. Mô hình giữ nhãn từ xác suất thô nên vẫn dự đoán Vừa. Thực tế, khách đã hủy trước ngày đến 50 ngày, thuộc lớp Sớm. Nếu lấy lớp lớn nhất ở cột cuối của @bang-hieu-chinh-don thì kết quả trùng với thực tế, nhưng đó không phải cách mô hình đã chốt trả nhãn.

#### Ba khoản tiền từ cùng một đơn

Xác suất hủy sát ngày khi đã biết đơn bị hủy là $q=0{,}0368720720$. Để tính trên toàn bộ khả năng xảy ra với đơn lúc đặt, cần nhân thêm xác suất hủy. Tích $pq=0{,}0261052206$ mới là xác suất đồng thời khách hủy và hủy sát ngày.

Bảng: Giá trị đơn, doanh thu kỳ vọng và tiền có thể mất theo đơn vị của giá phòng {#bang-tien-don cot=5,8,4}
| Khoản tiền | Phép tính | Kết quả |
|---|---|---|
| Giá trị đơn | 219 × 3 | 657 |
| Doanh thu kỳ vọng | (1 − 0,7079944026) × 657 | 191,8477 |
| Tiền có thể mất | 0,0261052206 × 657 | 17,1511 |

Doanh thu kỳ vọng ở đây chỉ xét khoản thu từ chính đơn không đặt cọc này. Khi tính tiền có thể mất, nhóm giả định khách sạn bán lại được phòng nếu khách hủy Sớm hoặc Vừa. Vì vậy, lấy giá trị đơn trừ doanh thu kỳ vọng sẽ tính cả những trường hợp còn bán lại được phòng. Số tiền ở dòng cuối là ước tính lúc đặt, không cho biết khách sạn thực sự mất bao nhiêu khi khách hủy.

### Dự báo số phòng có khách trong đêm 08/09/2016

Dòng ở vị trí 15 của bảng đêm trên tập validation ghi nhận 182 phòng có khách tại Resort Hotel. Đêm này rơi vào thứ Năm. Nhóm lần lượt lùi về các mốc dự báo trước đêm đó 7, 14 và 30 ngày. Ở mỗi mốc, mô hình còn dùng số đơn giữ phòng trước mốc đó một tuần và hai tuần.

Mốc xa nhất cần tra là 30 + 14 = 44 ngày trước đêm lưu trú. Đơn vừa xét đã hủy trước ngày đến 50 ngày, tức là đã hủy ngay cả ở mốc xa nhất. Do đó, đơn không góp vào số đơn còn giữ phòng hay tổng xác suất hủy ở bất kỳ mốc nào trong ví dụ. Các số liệu dưới đây lấy từ bảng đêm dựng theo lịch sử đặt và hủy của khách sạn, không phải từ việc cộng riêng các đơn thuộc tập validation.

#### Dự báo trước 7 ngày

Tại mốc 7 ngày, có 181 đơn còn giữ phòng cho đêm này. Hai lần đếm trước đó cho kết quả 177 và 176. Tổng xác suất hủy của các đơn thỏa điều kiện tại mốc 7 ngày là 18,06986451. Đại lượng này đi vào Ridge như một đặc trưng riêng; không trừ trực tiếp nó khỏi 181.

Bảng: Các số hạng khác 0 của Ridge tại mốc 7 ngày {#bang-cong-ridge cot=6,4,4,3,4}
| Đặc trưng | Giá trị gốc | Sau biến đổi | Hệ số | Đóng góp |
|---|---|---|---|---|
| Số phòng đang giữ tại mốc 7 ngày | 181 | 0,648825023 | 31,700311 | 20,567955278 |
| Số phòng đang giữ tại mốc 14 ngày | 177 | 0,685200502 | 14,527590 | 9,954312181 |
| Số phòng đang giữ tại mốc 21 ngày | 176 | 0,742256922 | 2,946740 | 2,187237930 |
| Số hủy dự kiến tại mốc 7 ngày | 18,06986451 | −0,281906849 | −1,846511 | 0,520544061 |
| Cuối tuần | 0 | −0,631358470 | −1,242606 | 0,784529663 |
| Năm | 2016 | 0,808510065 | 0,850987 | 0,688031702 |
| Khách sạn | Resort Hotel | 1 | −0,946494 | −0,946494216 |
| Thứ | Thứ Năm | 1 | −0,422983 | −0,422982596 |
| Tháng | Tháng 9 | 1 | 5,092134 | 5,092133967 |

Mỗi số ở cột cuối của @bang-cong-ridge bằng giá trị sau biến đổi nhân với hệ số chưa làm tròn. Sáu dòng đầu dùng thang chuẩn hóa học trên tập train. Chẳng hạn, cờ cuối tuần ban đầu bằng 0 nhưng sau khi trừ trung bình và chia cho độ lệch chuẩn lại âm. Nhân với hệ số âm cho đóng góp dương. Ba dòng cuối là ba cột chỉ báo bằng 1; các cột chỉ báo còn lại đều bằng 0.

Cộng chín số hạng được 38,425267970 phòng. Cộng tiếp hệ số chặn 153,142669591 được 191,567937561 phòng. Dự báo cao hơn số phòng thực tế. Nhóm giữ phần thập phân để tính số đơn có thể nhận thêm.

#### Đối chiếu ba mốc và quyết định nhận thêm

Ở mốc 14 ngày, ba lần đếm tương ứng với 14, 21 và 28 ngày trước đêm lưu trú. Ở mốc 30 ngày, các lần đếm chuyển thành 30, 37 và 44 ngày. Dù hai mốc đều có 177 đơn ở lần đếm gần nhất, hai mô hình dùng thang chuẩn hóa và hệ số khác nhau.

Bảng: Phép cộng của hai mô hình dự báo xa hơn {#bang-ridge-xa cot=7,5,5}
| Đại lượng | 14 ngày | 30 ngày |
|---|---|---|
| Ba lần đếm từ gần đến xa | 177; 176; 178 | 177; 176; 176 |
| Tổng xác suất hủy tại mốc | 22,46905359 | 25,85779336 |
| Đóng góp lần đếm gần nhất | 22,362495903 | 17,917611327 |
| Trước đó một tuần | 8,847015899 | 13,157984824 |
| Trước đó hai tuần | 1,921817059 | 7,137318215 |
| Tổng xác suất hủy đóng góp | 0,149286338 | 0,002452283 |
| Cờ cuối tuần | 1,039207987 | 1,017197944 |
| Năm | 0,618334981 | 1,115891922 |
| Khách sạn | −2,922678965 | −4,538341716 |
| Thứ Năm | −0,189442778 | −0,058314694 |
| Tháng 9 | 7,071168057 | 5,438931303 |
| Tổng chín đóng góp | 38,897204480 | 41,190731407 |
| Hệ số chặn | 153,121823525 | 153,508394376 |
| Dự báo | 192,019028005 | 194,699125783 |

Sức chứa ước tính của Resort Hotel là 184 phòng, lấy từ phân vị 99% số phòng có khách trên tập train. Lấy sức chứa trừ dự báo để tính số phòng còn lại. Sau đó trừ biên an toàn của đúng mốc, làm tròn xuống và lấy giá trị lớn hơn giữa kết quả đó và 0.

Bảng: Số phòng còn lại theo dự báo và số đơn có thể nhận thêm {#bang-nhan-them}
| Mốc (ngày) | Dự báo | Còn lại | Biên an toàn | Nhận thêm |
|---|---|---|---|---|
| 7 | 191,567938 | −7,567938 | 18,779615 | 0 |
| 14 | 192,019028 | −8,019028 | 23,665204 | 0 |
| 30 | 194,699126 | −10,699126 | 35,935595 | 0 |

Ở cả ba mốc, số phòng còn lại đã âm trước khi trừ biên. Ridge có thể dự báo vượt sức chứa ước tính vì mô hình không áp trần này. Kết quả nhận thêm bằng 0 là khuyến nghị tại thời điểm dự báo. Khi đêm đó qua đi, số phòng có khách thực tế vẫn thấp hơn 184.

### Từ lời nhận xét của khách đến ba dự đoán

Đánh giá ở vị trí 5.455 trên tập validation có nội dung: “room was nice, large but extremely noisy. great location”. Khách khen phòng rộng và vị trí tốt, đồng thời phàn nàn phòng rất ồn. Khách chấm 3 sao. Nhãn trong dữ liệu là Trung lập và không khẩn.

#### Đặc trưng văn bản và mức khẩn

Trong từ vựng đã học có chín từ đơn và bốn cụm hai từ xuất hiện trong câu. Mỗi mục xuất hiện đúng một lần nên cả cách đếm trực tiếp lẫn cách dùng $1+\ln(1)$ đều cho TF bằng 1. Do đó, riêng với câu này, ba mô hình có cùng các giá trị TF-IDF khác 0.

Bảng: Trọng số TF-IDF và đóng góp vào điểm Logistic, Lasso {#bang-tu-danh-gia cot=4,4,4,4,4}
| Từ hoặc cụm | IDF | TF-IDF | Logistic | Lasso |
|---|---|---|---|---|
| but | 1,54303044 | 0,13288511 | −0,20934344 | 0,05848930 |
| extremely | 3,67919464 | 0,31685064 | 0,12130692 | 0,06884884 |
| great | 1,82198624 | 0,15690866 | −1,38146216 | 0,21887510 |
| great location | 3,62279988 | 0,31199395 | −0,20419308 | −0,10494416 |
| large | 3,15548910 | 0,27174935 | −0,64715440 | 0,13940474 |
| large but | 6,63746936 | 0,57161597 | 0,09611860 | 0,01863689 |
| location | 1,88977425 | 0,16274654 | −0,42399841 | −0,01811315 |
| nice | 2,12916939 | 0,18336314 | −0,81101589 | 0,01651322 |
| noisy | 4,19396047 | 0,36118205 | 0,63982584 | 0,03088423 |
| room | 1,41149270 | 0,12155714 | 0,19469589 | −0,07212826 |
| room was | 2,22515733 | 0,19162958 | −0,25697629 | 0,02331951 |
| was | 1,21062474 | 0,10425848 | 0,01814935 | −0,01483499 |
| was nice | 3,78880506 | 0,32629024 | −0,59403388 | −0,04557247 |

Lấy căn bậc hai của tổng bình phương 13 giá trị IDF được 11,61176327. Chia từng IDF cho số này để tính cột TF-IDF. Hai cột cuối là tích với hệ số của từng mô hình. Ví dụ, với từ “great”, Logistic nhân 0,15690866 với −8,80424406, còn Lasso nhân cùng trọng số đó với 1,39492041.

Trong cột Logistic, “noisy” làm điểm tăng, nhưng riêng “great” đã kéo điểm xuống nhiều hơn mức tăng đó. Tổng cột bằng −3,45808094. Cộng hệ số chặn −1,93036202 được −5,38844296. Qua Sigmoid, xác suất khẩn bằng 0,00454830, thấp hơn ngưỡng 0,20158450. Ứng dụng không đưa đánh giá này vào danh sách cần phản hồi gấp, phù hợp với nhãn thật.

#### Vì sao Softmax chọn Tích cực?

Mỗi trọng số TF-IDF ở @bang-tu-danh-gia được nhân lần lượt với hệ số của ba lớp. Phải cộng theo cột vì mỗi cột biểu diễn một điểm riêng cho cả câu.

Bảng: Đóng góp từng đặc trưng và xác suất cảm xúc {#bang-cong-cam-xuc cot=5,4,4,4}
| Thành phần | Tích cực | Tiêu cực | Trung lập |
|---|---|---|---|
| but | −0,17870378 | −0,18414042 | 0,36284420 |
| extremely | 0,25669230 | 0,16263032 | −0,41932262 |
| great | 1,11499161 | −1,00568875 | −0,10930286 |
| great location | −0,07567837 | −0,18570155 | 0,26137992 |
| large | 0,58669336 | −0,45607835 | −0,13061501 |
| large but | 0,03902156 | 0,02879193 | −0,06781349 |
| location | −0,05143195 | −0,33100921 | 0,38244116 |
| nice | 0,61828215 | −0,61280031 | −0,00548184 |
| noisy | −0,82694399 | 0,56015980 | 0,26678419 |
| room | −0,20083544 | 0,07615779 | 0,12467765 |
| room was | 0,13842979 | −0,15164353 | 0,01321374 |
| was | −0,19111839 | −0,01424015 | 0,20535854 |
| was nice | −0,02498443 | −0,56910703 | 0,59409147 |
| Tổng đóng góp | 1,20441443 | −2,68266948 | 1,47825505 |
| Hệ số chặn | 0,28614805 | −0,23297445 | −0,05317360 |
| Điểm $z$ | 1,49056248 | −2,91564394 | 1,42508145 |
| Xác suất | 0,51313150 | 0,00626091 | 0,48060759 |

Nếu chỉ cộng các dòng từ và cụm từ, Trung lập có tổng cao nhất. Chính bước cộng hệ số chặn làm Tích cực vượt Trung lập. Lấy $e^z$ của mỗi lớp chia cho tổng ba giá trị $e^z$ cho ra dòng cuối. Mô hình chọn Tích cực dù xác suất của Trung lập khá gần. Đây là dự đoán sai so với nhãn của khách chấm 3 sao.

#### Bốn số hạng bổ sung khi dự đoán số sao

Ngoài cột Lasso ở @bang-tu-danh-gia, mô hình dùng các thống kê từ điển [3], [4]. Trong chín từ có hai lượt khen và một lượt chê. Tỷ lệ lẫn lộn lấy số nhỏ hơn giữa hai lượt đếm chia cho chín. Độ cân bằng lấy hiệu chia cho tổng số lượt khen và chê. Mỗi giá trị được chia cho thang tương ứng trên tập train rồi giới hạn trong đoạn từ −1 đến 1.

Bảng: Phần đóng góp của từ điển vào dự đoán số sao {#bang-cong-tu-dien cot=5,2,4,3,4}
| Thống kê | Gốc | Thang chia | Sau xử lý | Đóng góp |
|---|---|---|---|---|
| Tỷ lệ khen | 2/9 | 0,22222222 | 1 | 0,02116073 |
| Tỷ lệ chê | 1/9 | 0,07894737 | 1 | 0,02969037 |
| Lẫn lộn khen chê | 1/9 | 0,05714286 | 1 | 0,22813646 |
| Cân bằng khen chê | 1/3 | 1 | 1/3 | 0,27138543 |

Cộng 13 số hạng trong cột Lasso với bốn đóng góp ở @bang-cong-tu-dien được 0,86975180. Thêm hệ số chặn 3,24754841 được 4,11730021. Kết quả nằm trong đoạn từ 1 đến 5 nên bước giới hạn số sao giữ nguyên giá trị. Ứng dụng hiển thị 4,1 sao, cao hơn mức 3 sao khách đã cho. Như vậy, trên cùng một câu, mô hình nhận diện đúng mức khẩn nhưng hai mô hình còn lại đều đánh giá cảm nhận của khách tích cực hơn điểm khách chấm.
