# Tóm tắt EDA (sinh tự động, không sửa tay)

<!-- BEGIN booking -->
## 1. Hotel Booking Demand
### 1.1. Kích thước và bỏ trùng
- Dữ liệu gốc: **119,390 dòng × 32 cột**
- Dòng trùng hoàn toàn (so trên đủ 32 cột, gồm agent, company): **31,994** (26.8%); còn **87,396** dòng
- Bỏ thêm bản ghi phi lý (tổng khách = 0 hoặc adr > 1000): **167** dòng; bảng đơn cuối cùng **87,229** dòng
- Nếu bỏ trùng SAU khi xóa agent, company thì còn 87,370 dòng (gộp nhầm các đơn chỉ khác đại lý/công ty) -> phải bỏ trùng trước.

### 1.2. Tỷ lệ thiếu từng cột (chỉ liệt kê cột có thiếu; các cột khác 0%)
| muc | thieu_tho | ty_le_tho | thieu_sau_bo_trung | ty_le_sau_bo_trung |
|---|---|---|---|---|
| company | 112593 | 0.9431 | 82137 | 0.9398 |
| agent | 16340 | 0.1369 | 12193 | 0.1395 |
| country | 488 | 0.0041 | 452 | 0.0052 |
| children | 4 | 0.0000 | 4 | 0.0000 |
- agent, company: thiếu nghĩa là không qua đại lý / công ty -> chuyển thành has_agent, has_company rồi xóa cột.
- country: điền bằng SimpleImputer(most_frequent) trong pipeline (fit trên train).
- children: chỉ dùng qua total_guests, has_children; 4 dòng thiếu điền 0 (= trung vị) bằng quy tắc.

### 1.3. Bản ghi bất thường (trên dữ liệu đã bỏ trùng)
| muc | so_dong |
|---|---|
| tong_khach = 0 | 166 |
| adr > 1000 | 1 |
| adr < 0 | 1 |
| adr = 0 | 1778 |
| total_nights = 0 | 651 |
| bị xóa (tổng khách = 0 hoặc adr > 1000) | 167 |
- adr = 0 (phần lớn Complementary) và total_nights = 0 (khách nghỉ trong ngày) vẫn giữ cho xac_suat_huy, thoi_diem_huy; đơn total_nights = 0 không tạo dòng nào trong bảng theo đêm.

### 2.1. Phân bố is_canceled (bảng đơn sạch)
| is_canceled | so_don | ty_le |
|---|---|---|
| 0 | 63221 | 0.7248 |
| 1 | 24008 | 0.2752 |
- Tỷ lệ hủy 27.5% -> lệch vừa; dùng F1 lớp Hủy, PR-AUC, không dùng accuracy.

**reservation_status (bảng đơn sạch, trước khi xóa cột)**
| reservation_status | so_don |
|---|---|
| Check-Out | 63221 |
| Canceled | 22995 |
| No-Show | 1013 |

### 2.2. gap = ngày đến − reservation_status_date của đơn hủy (24,008 đơn, trong đó 1,013 No-Show)
**gap của đơn Canceled (không gồm No-Show)**
| muc | gap (ngày) |
|---|---|
| count | 22995.0 |
| mean | 66.1 |
| std | 72.6 |
| min | 0.0 |
| 5% | 1.0 |
| 10% | 4.0 |
| 25% | 13.0 |
| 50% | 38.0 |
| 75% | 97.0 |
| 90% | 171.0 |
| 95% | 219.0 |
| max | 526.0 |
- gap < 0 (ngày hủy sau ngày đến): 0 đơn
- gap = 0 (hủy ngay ngày đến): 752 đơn
- gap > lead_time (vô lý, hủy trước khi đặt): 0 đơn -> lead_time đúng là chặn trên của gap.
- gap của No-Show: trung vị 0, min 0, max 111

**3 lớp thời điểm hủy (ngưỡng Sát ngày ≤ 7, Sớm > 30)**
| cancel_timing | so_don | ty_le |
|---|---|---|
| Som | 12846 | 0.5351 |
| Vua | 6417 | 0.2673 |
| Sat_ngay | 4745 | 0.1976 |

**Độ nhạy tỷ lệ 3 lớp theo ngưỡng (late, early)**
| late | early | Som | Vua | Sat_ngay |
|---|---|---|---|---|
| 3 | 21 | 0.615 | 0.257 | 0.128 |
| 3 | 30 | 0.535 | 0.337 | 0.128 |
| 3 | 60 | 0.360 | 0.511 | 0.128 |
| 7 | 21 | 0.615 | 0.188 | 0.198 |
| 7 | 30 | 0.535 | 0.267 | 0.198 |
| 7 | 60 | 0.360 | 0.442 | 0.198 |
| 14 | 21 | 0.615 | 0.082 | 0.304 |
| 14 | 30 | 0.535 | 0.161 | 0.304 |
| 14 | 60 | 0.360 | 0.336 | 0.304 |

**Tỷ lệ 3 lớp theo hotel**
| hotel | Som | Vua | Sat_ngay |
|---|---|---|---|
| City Hotel | 0.515 | 0.267 | 0.218 |
| Resort Hotel | 0.575 | 0.269 | 0.156 |

**Tỷ lệ 3 lớp theo deposit_type**
| deposit_type | Som | Vua | Sat_ngay |
|---|---|---|---|
| No Deposit | 0.524 | 0.273 | 0.203 |
| Non Refund | 0.795 | 0.140 | 0.065 |
| Refundable | 0.192 | 0.038 | 0.769 |

**lead_time trung vị theo lớp thời điểm hủy**
| cancel_timing | lead_time_trung_vi |
|---|---|
| Som | 130 |
| Vua | 36 |
| Sat_ngay | 17 |

### 3. Ngoại lệ theo IQR (k = 1.5, tính trên train xac_suat_huy: 61,059 dòng)
| muc | Q1 | Q3 | IQR | nguong_duoi | nguong_tren | min | max | so_duoi | so_tren | ty_le_bi_cat | ty_le_khac_0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lead_time | 11.00 | 125.00 | 114.00 | -160.00 | 296.00 | 0.00 | 737.00 | 0.00 | 1640.00 | 0.03 | 0.93 |
| adr | 72.25 | 134.00 | 61.75 | -20.38 | 226.62 | -6.38 | 510.00 | 0.00 | 1770.00 | 0.03 | 0.98 |
| total_nights | 2.00 | 5.00 | 3.00 | -2.50 | 9.50 | 0.00 | 69.00 | 0.00 | 2063.00 | 0.03 | 0.99 |
| days_in_waiting_list | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 391.00 | 0.00 | 593.00 | 0.01 | 0.01 |
- Tỷ lệ hủy của nhóm bị cắt (trên ngưỡng trên):
  - lead_time > 296.0: 1,640 đơn, tỷ lệ hủy 46.0% (phần còn lại 27.0%)
  - adr > 226.6: 1,770 đơn, tỷ lệ hủy 38.9% (phần còn lại 27.2%)
  - total_nights > 9.5: 2,063 đơn, tỷ lệ hủy 32.4% (phần còn lại 27.4%)
  - days_in_waiting_list > 0.0: 593 đơn, tỷ lệ hủy 33.6% (phần còn lại 27.5%)

### 4. Tỷ lệ hủy theo nhóm (bảng đơn sạch)

**deposit_type**
| deposit_type | so_don | ty_le_huy |
|---|---|---|
| Non Refund | 1037 | 0.9470 |
| No Deposit | 86085 | 0.2672 |
| Refundable | 107 | 0.2430 |

**market_segment**
| market_segment | so_don | ty_le_huy |
|---|---|---|
| Undefined | 2 | 1.0000 |
| Online TA | 51553 | 0.3538 |
| Groups | 4922 | 0.2706 |
| Aviation | 226 | 0.1991 |
| Offline TA/TO | 13854 | 0.1484 |
| Direct | 11780 | 0.1475 |
| Complementary | 692 | 0.1228 |
| Corporate | 4200 | 0.1212 |

**lead_bin**
| lead_bin | so_don | ty_le_huy |
|---|---|---|
| 0-7 | 18203 | 0.0842 |
| 8-30 | 16326 | 0.2539 |
| 31-90 | 22719 | 0.3204 |
| 91-180 | 18224 | 0.3501 |
| 181-365 | 11193 | 0.3969 |
| >365 | 564 | 0.4078 |

**arrival_date_month**
| arrival_date_month | so_don | ty_le_huy |
|---|---|---|
| January | 4685 | 0.2213 |
| February | 6083 | 0.2321 |
| March | 7488 | 0.2441 |
| April | 7900 | 0.3046 |
| May | 8344 | 0.2927 |
| June | 7756 | 0.3034 |
| July | 10043 | 0.3182 |
| August | 11242 | 0.3222 |
| September | 6682 | 0.2456 |
| October | 6921 | 0.2372 |
| November | 4973 | 0.2115 |
| December | 5112 | 0.2694 |

**hotel**
| hotel | so_don | ty_le_huy |
|---|---|---|
| City Hotel | 53273 | 0.3010 |
| Resort Hotel | 33956 | 0.2348 |

**customer_type**
| customer_type | so_don | ty_le_huy |
|---|---|---|
| Transient | 71861 | 0.3014 |
| Contract | 3135 | 0.1633 |
| Transient-Party | 11692 | 0.1525 |
| Group | 541 | 0.0980 |

**distribution_channel**
| distribution_channel | so_don | ty_le_huy |
|---|---|---|
| Undefined | 5 | 0.8000 |
| TA/TO | 69027 | 0.3100 |
| GDS | 181 | 0.1989 |
| Direct | 12954 | 0.1484 |
| Corporate | 5062 | 0.1276 |

**is_repeated_guest**
| is_repeated_guest | so_don | ty_le_huy |
|---|---|---|
| 0 | 83865 | 0.2832 |
| 1 | 3364 | 0.0773 |

**previous_cancellations > 0**
| prev_cancel_gt0 | so_don | ty_le_huy |
|---|---|---|
| 1 | 1681 | 0.6800 |
| 0 | 85548 | 0.2673 |

**total_of_special_requests (3 = từ 3 trở lên)**
| special_req | so_don | ty_le_huy |
|---|---|---|
| 0 | 43788 | 0.3325 |
| 1 | 28976 | 0.2244 |
| 2 | 11795 | 0.2132 |
| 3 | 2670 | 0.1618 |

**required_car_parking_spaces > 0**
| parking | so_don | ty_le_huy |
|---|---|---|
| 0 | 79923 | 0.3004 |
| 1 | 7306 | 0.0000 |

### 5. Nhóm Non Refund (1,037 đơn = 1.2% bảng đơn sạch)
| muc | Non Refund | No Deposit |
|---|---|---|
| so_don | 1037.000 | 86085.000 |
| ty_le_huy | 0.947 | 0.267 |
| lead_time_trung_vi | 189.000 | 48.000 |
| ty_le_qua_dai_ly | 0.815 | 0.862 |
| ty_le_PRT | 0.947 | 0.306 |
| ty_le_khach_quen | 0.011 | 0.039 |
| yeu_cau_dac_biet_tb | 0.016 | 0.708 |

**market_segment trong Non Refund**
| market_segment | ty_le |
|---|---|
| Groups | 0.635 |
| Offline TA/TO | 0.276 |
| Corporate | 0.062 |
| Online TA | 0.017 |
| Direct | 0.010 |

**Top 5 country trong Non Refund**
| country | ty_le |
|---|---|
| PRT | 0.948 |
| GBR | 0.014 |
| DEU | 0.013 |
| ESP | 0.009 |
| FRA | 0.004 |

**customer_type trong Non Refund**
| customer_type | ty_le |
|---|---|
| Transient | 0.827 |
| Transient-Party | 0.146 |
| Contract | 0.027 |

- Non Refund trước khi bỏ trùng: 14,587 dòng -> sau bỏ trùng còn 1,038 (92.9% là dòng trùng: dấu hiệu đặt theo lô).

### 6. Cột ghi ở trạng thái cuối của đơn (booking_changes, days_in_waiting_list, required_car_parking_spaces)

**booking_changes**
| booking_changes | so_don | ty_le_huy |
|---|---|---|
| 0 | 71425 | 0.3018 |
| 2 | 3483 | 0.2021 |
| 3 | 1454 | 0.1664 |
| 1 | 10867 | 0.1387 |

**days_in_waiting_list**
| days_in_waiting_list | so_don | ty_le_huy |
|---|---|---|
| 1-30 | 198 | 0.4394 |
| >30 | 657 | 0.3151 |
| 0 | 86374 | 0.2746 |

**required_car_parking_spaces**
| required_car_parking_spaces | so_don | ty_le_huy |
|---|---|---|
| 0 | 79923 | 0.3004 |
| >=1 | 7306 | 0.0000 |
- booking_changes > 0 có tỷ lệ hủy thấp hơn hẳn: một phần vì đơn càng tồn tại lâu càng có cơ hội được sửa -> nghi rò rỉ thời gian; chạy hai bản có/không có và ghi chênh lệch (mục 3.3).
- required_car_parking_spaces >= 1 gần như không bao giờ hủy: dấu hiệu cột được ghi khi khách đã đến -> bỏ khỏi bản chính, chỉ dùng ở bản _alt.

### 7. Bảng theo đêm (từ dữ liệu chưa bỏ trùng)
- Số dòng: **1,558** (= 2 khách sạn × 779 đêm, 2015-07-15 đến 2017-08-31)
- Chia theo thời gian: train (trước 2016-09-01) 828 dòng; validation (2016-09-01 đến trước 2017-03-01) 362 dòng; test (từ 2017-03-01) 368 dòng. Chưa bỏ các đêm bất thường.

**occupied_rooms theo khách sạn**
| hotel | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| City Hotel | 779.0 | 172.7 | 56.8 | 6.0 | 135.5 | 197.0 | 217.0 | 226.0 |
| Resort Hotel | 779.0 | 150.8 | 40.8 | 29.0 | 131.5 | 172.0 | 180.0 | 187.0 |

**Nếu dựng từ dữ liệu đã bỏ trùng: occupied trung bình chỉ bằng**
| hotel | ty_le_so_voi_chua_bo_trung |
|---|---|
| City Hotel | 0.829 |
| Resort Hotel | 0.909 |

**Tương quan Pearson otb_k với occupied_rooms**
| muc | otb_7 | otb_14 | otb_21 | otb_28 | otb_30 | otb_37 | otb_44 |
|---|---|---|---|---|---|---|---|
| Cả hai | 0.976 | 0.954 | 0.930 | 0.911 | 0.904 | 0.883 | 0.853 |
| City Hotel | 0.975 | 0.949 | 0.918 | 0.893 | 0.885 | 0.861 | 0.830 |
| Resort Hotel | 0.981 | 0.961 | 0.950 | 0.940 | 0.937 | 0.923 | 0.892 |

**Tương quan giữa các cột otb (cả hai khách sạn) -> đa cộng tuyến, lý do dùng Ridge/Lasso**
| muc | otb_7 | otb_14 | otb_21 | otb_28 | otb_30 | otb_37 | otb_44 |
|---|---|---|---|---|---|---|---|
| otb_7 | 1.000 | 0.985 | 0.966 | 0.949 | 0.944 | 0.922 | 0.892 |
| otb_14 | 0.985 | 1.000 | 0.985 | 0.972 | 0.968 | 0.948 | 0.918 |
| otb_21 | 0.966 | 0.985 | 1.000 | 0.988 | 0.985 | 0.966 | 0.936 |
| otb_28 | 0.949 | 0.972 | 0.988 | 1.000 | 0.996 | 0.977 | 0.948 |
| otb_30 | 0.944 | 0.968 | 0.985 | 0.996 | 1.000 | 0.980 | 0.952 |
| otb_37 | 0.922 | 0.948 | 0.966 | 0.977 | 0.980 | 1.000 | 0.976 |
| otb_44 | 0.892 | 0.918 | 0.936 | 0.948 | 0.952 | 0.976 | 1.000 |

- Tỷ lệ ở thực tế / otb_7 trên train (mốc nghiệp vụ occupied = otb_7 × tỷ lệ): **1.068**; theo khách sạn: City Hotel 1.047, Resort Hotel 1.091

**occupied_rooms trung bình theo thứ trong tuần**
| day_of_week | City Hotel | Resort Hotel |
|---|---|---|
| Monday | 170.7 | 146.0 |
| Tuesday | 171.8 | 149.0 |
| Wednesday | 172.5 | 150.7 |
| Thursday | 173.2 | 152.0 |
| Friday | 178.4 | 153.8 |
| Saturday | 180.7 | 161.2 |
| Sunday | 161.6 | 142.8 |

**occupied_rooms trung bình theo tháng**
| month | City Hotel | Resort Hotel |
|---|---|---|
| January | 106.0 | 84.6 |
| February | 150.5 | 117.6 |
| March | 195.3 | 150.9 |
| April | 204.7 | 159.8 |
| May | 207.1 | 172.7 |
| June | 202.6 | 177.0 |
| July | 177.6 | 178.9 |
| August | 183.0 | 180.4 |
| September | 201.3 | 180.7 |
| October | 194.8 | 165.0 |
| November | 133.6 | 122.5 |
| December | 109.4 | 95.3 |

**Khoảng đêm bất thường (occupied < 50% trung vị trượt 29 ngày)**
| hotel | tu | den | so_dem | occupied_tb | trung_vi_quanh |
|---|---|---|---|---|---|
| City Hotel | 2015-07-24 | 2015-07-24 | 1 | 6.0 | 38.5 |
| City Hotel | 2015-07-29 | 2015-08-01 | 4 | 23.0 | 56.5 |
| City Hotel | 2015-08-30 | 2015-08-30 | 1 | 63.0 | 129.0 |
| City Hotel | 2015-10-01 | 2015-10-01 | 1 | 92.0 | 197.0 |
| City Hotel | 2015-11-30 | 2015-12-02 | 3 | 35.7 | 91.0 |
| City Hotel | 2015-12-15 | 2015-12-15 | 1 | 21.0 | 51.0 |
| City Hotel | 2016-01-11 | 2016-01-11 | 1 | 36.0 | 77.0 |
| City Hotel | 2016-02-02 | 2016-02-02 | 1 | 49.0 | 99.0 |
| Resort Hotel | 2015-11-15 | 2015-11-15 | 1 | 54.0 | 109.0 |
| Resort Hotel | 2015-11-29 | 2015-11-29 | 1 | 35.0 | 73.0 |

**Sức chứa ước tính C (phân vị 99 occupied_rooms trên train)**
| hotel | suc_chua_p99_train | max_train | max_toan_bo | so_dem_test_vuot_p99 |
|---|---|---|---|---|
| City Hotel | 225.0 | 226 | 226 | 1 |
| Resort Hotel | 184.0 | 187 | 187 | 2 |
<!-- END booking -->

<!-- BEGIN reviews -->
## 2. TripAdvisor Hotel Reviews
### 1. Kích thước
- Kích thước: **20,491 dòng × 2 cột** (Review, Rating)
- Giá trị thiếu: 0; review rỗng: 0; review trùng nội dung: 0
- Review có chữ hoa trong dữ liệu gốc: 0.0% (vẫn gọi lower() cho chắc)
- Review có ký tự ngoài a-z, 0-9, khoảng trắng, dấu phẩy: 83.0%; phần lớn là dấu chấm, gạch nối, nháy đơn, gạch dưới và ký tự lỗi mã hóa (Ç, é, ...). Tokenizer mặc định của sklearn tự bỏ các ký tự này nên không cần xử lý riêng.
- Chia cứng: train 14,343 / validation 3,074 / test 3,074 (70/15/15, phân tầng theo Rating, random_state=42)

### 2. Phân bố Rating
| Rating | so_review | ty_le |
|---|---|---|
| 1 | 1421 | 0.0693 |
| 2 | 1793 | 0.0875 |
| 3 | 2184 | 0.1066 |
| 4 | 6039 | 0.2947 |
| 5 | 9054 | 0.4419 |
- Rating trung bình 3.952, trung vị 4, độ lệch chuẩn 1.233 (mốc DummyRegressor(mean) cho so_sao có MAE ≈ 0.954 sao).

**review_khan urgent (Rating ≤ 2)**
| urgent | so_review | ty_le |
|---|---|---|
| 0 | 17277 | 0.8432 |
| 1 | 3214 | 0.1568 |

**cam_xuc sentiment 3 mức**
| sentiment | so_review | ty_le |
|---|---|---|
| Tieu_cuc | 3214 | 0.1568 |
| Trung_lap | 2184 | 0.1066 |
| Tich_cuc | 15093 | 0.7366 |
- Lớp khẩn chiếm 15.7% -> lệch; chọn mô hình review_khan theo PR-AUC, cam_xuc theo macro-F1. Mốc Dummy luôn đoán lớp đông: accuracy cam_xuc ≈ 0.737 nhưng macro-F1 thấp.

### 3. Số từ mỗi review theo Rating
| Rating | count | mean | 50% | 95% | min | max |
|---|---|---|---|---|---|---|
| 1 | 1421.0 | 112.4 | 82.0 | 287.0 | 12.0 | 955.0 |
| 2 | 1793.0 | 126.6 | 95.0 | 338.8 | 10.0 | 1109.0 |
| 3 | 2184.0 | 114.7 | 86.0 | 295.8 | 9.0 | 1931.0 |
| 4 | 6039.0 | 107.8 | 78.0 | 287.0 | 9.0 | 1458.0 |
| 5 | 9054.0 | 94.0 | 69.0 | 242.0 | 7.0 | 1755.0 |
- Tương quan Spearman số từ với Rating: -0.132 (review tiêu cực dài hơn một chút; độ dài không đủ để phân loại).

### 4. Từ phủ định (lý do không dùng stop_words='english' cho review_khan, cam_xuc, so_sao)
| muc | ty_le_review_co_tu | ty_le_khan_khi_co | ty_le_khan_khi_khong | trong_stop_words_english |
|---|---|---|---|---|
| not | 0.593 | 0.219 | 0.066 | True |
| no | 0.337 | 0.255 | 0.107 | True |
| never | 0.001 | 0.423 | 0.157 | True |
| nothing | 0.096 | 0.258 | 0.146 | True |
| n't | 0.409 | 0.192 | 0.132 | False |
| without | 0.001 | 0.214 | 0.157 | True |
- Tính trên văn bản gốc (chữ thường), trước khi thay n't.
- Bộ dữ liệu tách rời 'n't' thành token riêng (18,984 lần, ví dụ 'did n't'). Tokenizer mặc định: "i did n't like it" -> ['did', 'like', 'it'] -> mất phủ định. Quyết định: khi làm sạch thay n't -> ' not' (src/clean.py: normalize_text).

### 5. Top từ mỗi nhóm sao

**Từ xuất hiện trong nhiều review nhất (bỏ stop word chỉ để dễ đọc; % = tỷ lệ review chứa từ)**
- 1 sao: hotel (79%), room (75%), stay (52%), did (47%), staff (41%), night (39%), rooms (38%), just (35%), stayed (33%), service (33%), day (33%), like (32%), time (32%), place (30%), good (28%)
- 2 sao: room (78%), hotel (77%), did (49%), stay (48%), good (48%), staff (48%), rooms (48%), night (42%), stayed (41%), just (40%), nice (37%), service (36%), time (35%), like (35%), day (34%)
- 3 sao: hotel (79%), room (77%), good (58%), staff (50%), great (47%), rooms (47%), nice (46%), location (45%), stay (44%), clean (43%), did (43%), stayed (41%), just (41%), night (39%), breakfast (36%)
- 4 sao: hotel (80%), room (71%), great (62%), staff (58%), good (57%), stay (49%), clean (47%), location (46%), nice (45%), rooms (43%), stayed (42%), breakfast (41%), just (39%), did (38%), night (33%)
- 5 sao: hotel (81%), room (64%), staff (64%), great (61%), stay (51%), stayed (43%), location (43%), rooms (39%), good (38%), breakfast (37%), just (37%), clean (36%), friendly (33%), nice (31%), service (31%)

**Từ đặc trưng của nhóm so với phần còn lại (log-odds, min_df=20, giữ stop word)**
- 1-2 sao: incompetent, vomiting, reeked, unhelpful, filthy, rotten, arguing, appalling, sewer, stunk, disgusting, demanded, dump, refund, admitted, disgusted, substandard, urine, mould, crawling
- 3 sao: neutral, kiosk, insane, horns, drilling, invest, shouting, heater, versus, elsewhere, edges, hammering, lugging, carribbean, packaged, frills, loading, accounts, thin, 30s
- 4-5 sao: botanical, bose, boulevard, gem, germain, hesitation, antiche, 33rd, angela, subways, westminster, orsay, vaporetto, daniel, recommending, exceeded, roses, flame, invaluable, seine

### 6. Từ vựng trên train (14,343 review)
- Unigram min_df=1: 43,900 từ; min_df=2: **21,476 từ**
- Unigram + bigram min_df=2: 175,818 cụm
- Tỷ lệ lượt từ (token) được phủ bởi N từ phổ biến nhất (unigram, min_df=2):
| N | ty_le_token_duoc_phu |
|---|---|
| 1000 | 0.724 |
| 2000 | 0.831 |
| 5000 | 0.932 |
| 10000 | 0.975 |
| 20000 | 0.998 |
- max_features=10,000 giữ 47% từ vựng min_df=2 nhưng phủ 97.5% lượt từ; phần bị bỏ là từ rất hiếm. Với unigram + bigram chỉ giữ 5.7% số cụm (các cụm phổ biến nhất).

### 7. Review 1-2 sao trong train (dữ liệu cho PCA chu_de_phan_nan)
- Số review 1-2 sao trong train: **2,250** (1 sao: 995, 2 sao: 1,255); validation: 482; test: 482
- Từ vựng TF-IDF chủ đề (min_df=5, stop_words='english') trên tập này: 4,813 từ -> max_features=2,000; ma trận đặc 2,250 × 2,000 ≈ 36 MB (float64), chạy PCA được trên CPU.
- Số mẫu / số chiều = 1.12; PCA tối đa 2000 thành phần, ta chỉ giữ 6-10.
<!-- END reviews -->
