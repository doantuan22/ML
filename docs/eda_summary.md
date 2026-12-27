# Tóm tắt EDA (sinh tự động, không sửa tay)

<!-- BEGIN booking -->
## 1. Hotel Booking Demand
### 1.1. Kích thước và bỏ trùng
- Dữ liệu gốc: **119,390 dòng × 32 cột**
- Dòng trùng hoàn toàn (so trên đủ 32 cột, gồm agent, company): **31,994** (26.8%); còn **87,396** dòng
- Bỏ thêm bản ghi phi lý (mục 1.3): **185** dòng; bảng đơn cuối cùng **87,211** dòng
- Nếu bỏ trùng SAU khi xóa agent, company thì còn 87,370 dòng (gộp nhầm các đơn chỉ khác đại lý/công ty) -> phải bỏ trùng trước.

### 1.2. Giá trị thiếu (chỉ liệt kê cột có thiếu; các cột khác 0%)
| muc | thieu_tho | ty_le_tho | thieu_sau_bo_trung | ty_le_sau_bo_trung |
|---|---|---|---|---|
| company | 112593 | 0.9431 | 82137 | 0.9398 |
| agent | 16340 | 0.1369 | 12193 | 0.1395 |
| country | 488 | 0.0041 | 452 | 0.0052 |
| children | 4 | 0.0000 | 4 | 0.0000 |
- agent, company: thiếu nghĩa là không qua đại lý / công ty -> chuyển thành has_agent, has_company rồi xóa cột.
- children: chỉ dùng qua total_guests, has_children; 4 dòng thiếu điền 0 (= trung vị) bằng quy tắc.

**country thiếu so với PRT (giá trị phổ biến nhất), trên train**
| nhom | so_don | ty_le_huy |
|---|---|---|
| PRT | 19111 | 0.3558 |
| nước khác | 41632 | 0.2395 |
| (thiếu) | 308 | 0.0714 |
- Đơn thiếu country hủy ít hơn hẳn đơn PRT -> điền PRT là gán sai đặc điểm; thay bằng nhãn riêng `Unknown`.

### 1.3. Bản ghi bất thường (trên dữ liệu đã bỏ trùng)
| muc | so_dong |
|---|---|
| tổng khách = 0 | 166 |
| tổng khách > 5 | 17 |
| adr > 1000 | 1 |
| adr < 0 | 1 |
| BỊ XÓA (một trong bốn dòng trên) | 185 |
| giữ: adr = 0 | 1778 |
| giữ: total_nights = 0 | 651 |
| giữ: adults = 0 nhưng có trẻ em | 219 |

**Phân bố tổng số khách mỗi đơn**
| tong_khach | so_don |
|---|---|
| 0 | 166 |
| 1 | 16072 |
| 2 | 57057 |
| 3 | 10078 |
| 4 | 3870 |
| 5 | 136 |
| 6 | 1 |
| 10 | 2 |
| 12 | 2 |
| 20 | 2 |
| 26 | 5 |
| 27 | 2 |
| 40 | 1 |
| 50 | 1 |
| 55 | 1 |
- Một đơn là một phòng. Số khách liền mạch đến 5 rồi nhảy vọt; 17 đơn trên 5 khách: 14 đơn có giá 0 (đơn giữ chỗ cho đoàn), còn lại ghi 9-10 trẻ em/em bé trong một phòng (gõ nhầm) -> xóa.
- adr = 0 (phần lớn Complementary) và total_nights = 0 (khách nghỉ trong ngày) là tình huống có thật -> giữ; đơn total_nights = 0 không tạo dòng nào trong bảng theo đêm.

### 1.4. Mã phân loại trùng nghĩa: meal (trên train)
| hotel | meal | so_don | ty_le_huy |
|---|---|---|---|
| City Hotel | BB | 28870 | 0.2892 |
| City Hotel | FB | 9 | 0.2222 |
| City Hotel | HB | 1943 | 0.3011 |
| City Hotel | SC | 6515 | 0.3629 |
| Resort Hotel | BB | 18685 | 0.2291 |
| Resort Hotel | FB | 238 | 0.2731 |
| Resort Hotel | HB | 4397 | 0.2502 |
| Resort Hotel | SC | 54 | 0.0000 |
| Resort Hotel | Undefined | 340 | 0.1353 |
- Tài liệu của bộ dữ liệu ghi Undefined và SC cùng nghĩa 'không kèm bữa ăn' -> gộp Undefined vào SC. Mức hủy khác nhau giữa hai khách sạn vẫn giữ được nhờ cột hotel.

### 1.5. Đơn khác nhau nhưng giống hệt ở mọi đặc trưng của mô hình
- 5,650 đơn (6.5%) thuộc 2,452 nhóm giống hệt nhau (nhóm lớn nhất 18 đơn).
- Nếu chia ngẫu nhiên từng đơn, một phần nhóm sẽ nằm ở cả train lẫn validation/test: mô hình được chấm trên đơn nó đã thấy -> khi chia, cả nhóm đi cùng một tập (src/clean.py: split_bookings).

### 2.1. Phân bố is_canceled (toàn bảng đơn sạch, chỉ đếm)
| is_canceled | so_don | ty_le |
|---|---|---|
| 0 | 63218 | 0.7249 |
| 1 | 23993 | 0.2751 |
- Tỷ lệ hủy 27.5% -> lệch vừa; dùng F1 lớp Hủy, PR-AUC, không dùng accuracy.

**reservation_status (trước khi xóa cột)**
| reservation_status | so_don |
|---|---|
| Check-Out | 63218 |
| Canceled | 22981 |
| No-Show | 1012 |

**3 lớp thời điểm hủy (toàn bộ đơn hủy)** (ngưỡng Sát ngày ≤ 7, Sớm > 30)
| cancel_timing | so_don | ty_le |
|---|---|---|
| Som | 12832 | 0.5348 |
| Vua | 6417 | 0.2675 |
| Sat_ngay | 4744 | 0.1977 |

### 2.2. gap = ngày đến − ngày hủy, trên 16,792 đơn hủy của train (689 No-Show)
**gap của đơn Canceled (không gồm No-Show)**
| muc | gap (ngày) |
|---|---|
| count | 16103.0 |
| mean | 65.6 |
| std | 72.3 |
| min | 0.0 |
| 5% | 1.0 |
| 10% | 4.0 |
| 25% | 13.0 |
| 50% | 38.0 |
| 75% | 97.0 |
| 90% | 170.0 |
| 95% | 216.0 |
| max | 519.0 |
- gap < 0 (ngày hủy sau ngày đến): 0 đơn; gap = 0 (hủy ngay ngày đến): 518 đơn
- gap > lead_time (vô lý, hủy trước khi đặt): 0 đơn -> lead_time đúng là chặn trên của gap.
- gap của No-Show: trung vị 0, min 0, max 111

**Độ nhạy tỷ lệ 3 lớp theo ngưỡng (late, early)**
| late | early | Som | Vua | Sat_ngay |
|---|---|---|---|---|
| 3 | 21 | 0.614 | 0.258 | 0.127 |
| 3 | 30 | 0.535 | 0.338 | 0.127 |
| 3 | 60 | 0.357 | 0.515 | 0.127 |
| 7 | 21 | 0.614 | 0.188 | 0.197 |
| 7 | 30 | 0.535 | 0.268 | 0.197 |
| 7 | 60 | 0.357 | 0.445 | 0.197 |
| 14 | 21 | 0.614 | 0.081 | 0.305 |
| 14 | 30 | 0.535 | 0.160 | 0.305 |
| 14 | 60 | 0.357 | 0.338 | 0.305 |

**Tỷ lệ 3 lớp theo hotel**
| hotel | Som | Vua | Sat_ngay |
|---|---|---|---|
| City Hotel | 0.513 | 0.267 | 0.220 |
| Resort Hotel | 0.580 | 0.269 | 0.151 |

**Tỷ lệ 3 lớp theo deposit_type**
| deposit_type | Som | Vua | Sat_ngay |
|---|---|---|---|
| No Deposit | 0.524 | 0.273 | 0.203 |
| Non Refund | 0.796 | 0.142 | 0.062 |
| Refundable | 0.118 | 0.059 | 0.824 |

**lead_time trung vị theo lớp thời điểm hủy**
| cancel_timing | lead_time_trung_vi |
|---|---|
| Som | 130 |
| Vua | 35 |
| Sat_ngay | 18 |

### 3. Ngoại lệ theo IQR (k = 1.5, trên train: 61,051 dòng)
| muc | Q1 | Q3 | IQR | nguong_duoi | nguong_tren | min | max | so_duoi | so_tren | ty_le_bi_cat | ty_le_khac_0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lead_time | 12.00 | 126.00 | 114.00 | -159.00 | 297.00 | 0.00 | 737.00 | 0.00 | 1638.00 | 0.03 | 0.93 |
| adr | 72.25 | 134.00 | 61.75 | -20.38 | 226.62 | 0.00 | 450.00 | 0.00 | 1722.00 | 0.03 | 0.98 |
| total_nights | 2.00 | 5.00 | 3.00 | -2.50 | 9.50 | 0.00 | 69.00 | 0.00 | 2065.00 | 0.03 | 0.99 |
| days_in_waiting_list | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 391.00 | 0.00 | 611.00 | 0.01 | 0.01 |
- Tỷ lệ hủy của nhóm bị cắt (trên ngưỡng trên):
  - lead_time > 297.0: 1,638 đơn, tỷ lệ hủy 46.8% (phần còn lại 27.0%)
  - adr > 226.6: 1,722 đơn, tỷ lệ hủy 38.3% (phần còn lại 27.2%)
  - total_nights > 9.5: 2,065 đơn, tỷ lệ hủy 31.8% (phần còn lại 27.4%)
  - days_in_waiting_list > 0.0: 611 đơn, tỷ lệ hủy 33.1% (phần còn lại 27.4%)
- days_in_waiting_list có Q1 = Q3 = 0 nên cắt IQR sẽ biến cả cột thành 0 -> không cắt cột này.

### 4. Tỷ lệ hủy theo nhóm (train)

**deposit_type**
| deposit_type | so_don | ty_le_huy |
|---|---|---|
| Non Refund | 742 | 0.9394 |
| No Deposit | 60240 | 0.2669 |
| Refundable | 69 | 0.2464 |

**market_segment**
| market_segment | so_don | ty_le_huy |
|---|---|---|
| Undefined | 1 | 1.0000 |
| Online TA | 36127 | 0.3533 |
| Groups | 3447 | 0.2689 |
| Aviation | 163 | 0.1656 |
| Offline TA/TO | 9712 | 0.1490 |
| Direct | 8207 | 0.1489 |
| Corporate | 2920 | 0.1209 |
| Complementary | 474 | 0.1097 |

**lead_bin** (ngày đặt trước)
| lead_bin | so_don | ty_le_huy |
|---|---|---|
| 0-7 | 12644 | 0.0823 |
| 8-30 | 11523 | 0.2586 |
| 31-90 | 15856 | 0.3194 |
| 91-180 | 12771 | 0.3490 |
| 181-365 | 7835 | 0.3922 |
| >365 | 422 | 0.4194 |

**arrival_date_month**
| arrival_date_month | so_don | ty_le_huy |
|---|---|---|
| January | 3293 | 0.2202 |
| February | 4189 | 0.2244 |
| March | 5282 | 0.2446 |
| April | 5520 | 0.3049 |
| May | 5875 | 0.2950 |
| June | 5433 | 0.3079 |
| July | 6994 | 0.3138 |
| August | 7842 | 0.3224 |
| September | 4709 | 0.2465 |
| October | 4804 | 0.2386 |
| November | 3538 | 0.2111 |
| December | 3572 | 0.2713 |

**hotel**
| hotel | so_don | ty_le_huy |
|---|---|---|
| City Hotel | 37337 | 0.3026 |
| Resort Hotel | 23714 | 0.2316 |

**customer_type**
| customer_type | so_don | ty_le_huy |
|---|---|---|
| Transient | 50218 | 0.3023 |
| Contract | 2195 | 0.1636 |
| Transient-Party | 8270 | 0.1479 |
| Group | 368 | 0.0761 |

**distribution_channel**
| distribution_channel | so_don | ty_le_huy |
|---|---|---|
| Undefined | 4 | 0.7500 |
| TA/TO | 48445 | 0.3094 |
| GDS | 115 | 0.2087 |
| Direct | 8972 | 0.1485 |
| Corporate | 3515 | 0.1260 |

**meal**
| meal | so_don | ty_le_huy |
|---|---|---|
| SC | 6909 | 0.3488 |
| FB | 247 | 0.2713 |
| HB | 6340 | 0.2658 |
| BB | 47555 | 0.2656 |

**is_repeated_guest**
| is_repeated_guest | so_don | ty_le_huy |
|---|---|---|
| 0 | 58713 | 0.2830 |
| 1 | 2338 | 0.0761 |

**prev_cancel_gt0** (từng hủy trước đây)
| prev_cancel_gt0 | so_don | ty_le_huy |
|---|---|---|
| 1 | 1183 | 0.6881 |
| 0 | 59868 | 0.2669 |

**special_req** (3 = từ 3 yêu cầu trở lên)
| special_req | so_don | ty_le_huy |
|---|---|---|
| 0 | 30682 | 0.3336 |
| 1 | 20208 | 0.2223 |
| 2 | 8259 | 0.2124 |
| 3 | 1902 | 0.1630 |

### 5. Nhóm Non Refund (742 đơn = 1.2% của train)
| muc | No Deposit | Non Refund |
|---|---|---|
| so_don | 60240.000 | 742.000 |
| ty_le_huy | 0.267 | 0.939 |
| lead_time_trung_vi | 48.000 | 192.000 |
| ty_le_qua_dai_ly | 0.865 | 0.811 |
| ty_le_PRT | 0.305 | 0.951 |
| ty_le_khach_quen | 0.039 | 0.011 |
| yeu_cau_dac_biet_tb | 0.708 | 0.016 |

**market_segment trong Non Refund**
| market_segment | ty_le |
|---|---|
| Groups | 0.635 |
| Offline TA/TO | 0.274 |
| Corporate | 0.063 |
| Online TA | 0.019 |
| Direct | 0.009 |

**country trong Non Refund** (top 5)
| country | ty_le |
|---|---|
| PRT | 0.951 |
| DEU | 0.015 |
| GBR | 0.013 |
| ESP | 0.004 |
| FRA | 0.004 |

**customer_type trong Non Refund**
| customer_type | ty_le |
|---|---|
| Transient | 0.823 |
| Transient-Party | 0.158 |
| Contract | 0.019 |

- Non Refund trước khi bỏ trùng: 14,587 dòng -> sau bỏ trùng còn 1,038 (92.9% là dòng trùng: dấu hiệu đặt theo lô).

### 6. Cột ghi ở trạng thái cuối của đơn (booking_changes, days_in_waiting_list, required_car_parking_spaces), trên train

**booking_changes**
| booking_changes | so_don | ty_le_huy |
|---|---|---|
| 0 | 50018 | 0.3018 |
| 2 | 2418 | 0.1985 |
| 3 | 1050 | 0.1676 |
| 1 | 7565 | 0.1376 |

**days_in_waiting_list**
| days_in_waiting_list | so_don | ty_le_huy |
|---|---|---|
| 1-30 | 136 | 0.4338 |
| >30 | 475 | 0.3011 |
| 0 | 60440 | 0.2745 |

**required_car_parking_spaces**
| required_car_parking_spaces | so_don | ty_le_huy |
|---|---|---|
| 0 | 55918 | 0.3003 |
| >=1 | 5133 | 0.0000 |
- booking_changes > 0 có tỷ lệ hủy thấp hơn hẳn: một phần vì đơn càng tồn tại lâu càng có cơ hội được sửa -> nghi rò rỉ thời gian; chạy hai bản có/không có và ghi chênh lệch (mục 3.3).
- required_car_parking_spaces >= 1 gần như không bao giờ hủy: dấu hiệu cột được ghi khi khách đã đến -> bỏ khỏi bản chính, chỉ dùng ở bản _alt.

### 7. Bảng theo đêm (từ dữ liệu chưa bỏ trùng; chỉ mô tả train + validation)
- **1,190** dòng = 2 khách sạn × 595 đêm, 2015-07-15 đến 2017-02-28: train (trước 2016-09-01) 828 dòng, validation 362 dòng. Test (từ 2017-03-01) không xem. Chưa bỏ các đêm bất thường.

**occupied_rooms theo khách sạn**
| hotel | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| City Hotel | 595.0 | 160.2 | 59.3 | 6.0 | 118.0 | 180.0 | 211.0 | 226.0 |
| Resort Hotel | 595.0 | 144.1 | 44.1 | 29.0 | 106.0 | 166.0 | 180.0 | 187.0 |

**Nếu dựng từ dữ liệu đã bỏ trùng: occupied trung bình chỉ bằng**
| hotel | ty_le_so_voi_chua_bo_trung |
|---|---|
| City Hotel | 0.820 |
| Resort Hotel | 0.906 |

**Tương quan Pearson otb_k với occupied_rooms**
| muc | otb_7 | otb_14 | otb_21 | otb_28 | otb_30 | otb_37 | otb_44 |
|---|---|---|---|---|---|---|---|
| Cả hai | 0.974 | 0.952 | 0.925 | 0.904 | 0.898 | 0.876 | 0.841 |
| City Hotel | 0.971 | 0.942 | 0.907 | 0.881 | 0.873 | 0.849 | 0.813 |
| Resort Hotel | 0.981 | 0.969 | 0.958 | 0.947 | 0.944 | 0.929 | 0.894 |

**Tương quan giữa các cột otb (cả hai khách sạn) -> đa cộng tuyến, lý do dùng Ridge/Lasso**
| muc | otb_7 | otb_14 | otb_21 | otb_28 | otb_30 | otb_37 | otb_44 |
|---|---|---|---|---|---|---|---|
| otb_7 | 1.000 | 0.987 | 0.966 | 0.949 | 0.944 | 0.921 | 0.887 |
| otb_14 | 0.987 | 1.000 | 0.984 | 0.970 | 0.967 | 0.946 | 0.911 |
| otb_21 | 0.966 | 0.984 | 1.000 | 0.988 | 0.985 | 0.964 | 0.930 |
| otb_28 | 0.949 | 0.970 | 0.988 | 1.000 | 0.998 | 0.975 | 0.941 |
| otb_30 | 0.944 | 0.967 | 0.985 | 0.998 | 1.000 | 0.979 | 0.946 |
| otb_37 | 0.921 | 0.946 | 0.964 | 0.975 | 0.979 | 1.000 | 0.972 |
| otb_44 | 0.887 | 0.911 | 0.930 | 0.941 | 0.946 | 0.972 | 1.000 |

- Tỷ lệ ở thực tế / otb_7 trên train (mốc nghiệp vụ occupied = otb_7 × tỷ lệ): **1.068**; theo khách sạn: City Hotel 1.047, Resort Hotel 1.091

**occupied_rooms trung bình theo thứ trong tuần**
| day_of_week | City Hotel | Resort Hotel |
|---|---|---|
| Monday | 158.1 | 139.0 |
| Tuesday | 159.1 | 141.6 |
| Wednesday | 159.6 | 143.6 |
| Thursday | 159.5 | 144.9 |
| Friday | 166.4 | 147.3 |
| Saturday | 169.7 | 156.7 |
| Sunday | 148.9 | 135.3 |

**occupied_rooms trung bình theo tháng**
| month | City Hotel | Resort Hotel |
|---|---|---|
| January | 106.0 | 84.6 |
| February | 150.5 | 117.6 |
| March | 185.4 | 139.3 |
| April | 194.3 | 155.1 |
| May | 201.9 | 171.8 |
| June | 194.4 | 179.2 |
| July | 151.7 | 179.1 |
| August | 165.3 | 180.2 |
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
| hotel | suc_chua_p99_train | max_train | max_train_val |
|---|---|---|---|
| City Hotel | 225.0 | 226 | 226 |
| Resort Hotel | 184.0 | 187 | 187 |
<!-- END booking -->

<!-- BEGIN reviews -->
## 2. TripAdvisor Hotel Reviews
### 1. Kích thước và chất lượng
- Kích thước: **150,000 dòng × 2 cột** (Review, Rating)
- Giá trị thiếu: 0; review rỗng: 0; review trùng nội dung: 0, trùng sau khi làm sạch: 0
- Review có ký tự ngoài a-z, 0-9, khoảng trắng, dấu phẩy: 99.7%; phần lớn là dấu chấm, gạch nối, nháy đơn: tokenizer của sklearn tự bỏ.
- Riêng lỗi mã hóa `__ç…` (dấu nháy cong bị hỏng, ví dụ didn__ç_é_ = didn't): 0 review trước khi làm sạch, còn 0 sau khi làm sạch. Gạch dưới được tokenizer coi là chữ nên lỗi này tạo ra từ rác nếu không xử lý.
- Chia cứng: train 105,000 / validation 22,500 / test 22,500 (70/15/15, phân tầng theo Rating, random_state=42)

### 2. Phân bố Rating và nhãn (toàn bộ, chỉ đếm)
| Rating | so_review | ty_le |
|---|---|---|
| 1 | 9707 | 0.0647 |
| 2 | 10401 | 0.0693 |
| 3 | 20229 | 0.1349 |
| 4 | 48186 | 0.3212 |
| 5 | 61477 | 0.4098 |
- Rating trung bình 3.942, trung vị 4, độ lệch chuẩn 1.184 (mốc DummyRegressor(mean) cho so_sao có MAE ≈ 0.904 sao).

**review_khan urgent (Rating ≤ 2)**
| urgent | so_review | ty_le |
|---|---|---|
| 0 | 129892 | 0.8659 |
| 1 | 20108 | 0.1341 |

**cam_xuc sentiment 3 mức**
| sentiment | so_review | ty_le |
|---|---|---|
| Tieu_cuc | 20108 | 0.1341 |
| Trung_lap | 20229 | 0.1349 |
| Tich_cuc | 109663 | 0.7311 |
- Lớp khẩn chiếm 13.4% -> lệch; chọn mô hình review_khan theo PR-AUC, cam_xuc theo macro-F1. Mốc Dummy luôn đoán lớp đông: accuracy cam_xuc ≈ 0.731 nhưng macro-F1 thấp.

### 3. Số từ mỗi review theo Rating (train)
| Rating | count | mean | 50% | 95% | min | max |
|---|---|---|---|---|---|---|
| 1 | 6795.0 | 198.9 | 154.0 | 501.0 | 10.0 | 1834.0 |
| 2 | 7281.0 | 202.5 | 162.0 | 504.0 | 7.0 | 2220.0 |
| 3 | 14161.0 | 182.2 | 143.0 | 456.0 | 2.0 | 1949.0 |
| 4 | 33730.0 | 152.3 | 120.0 | 379.0 | 6.0 | 1669.0 |
| 5 | 43033.0 | 134.8 | 105.0 | 342.0 | 2.0 | 2353.0 |
- Tương quan Spearman số từ với Rating: -0.192 (review tiêu cực dài hơn một chút; độ dài không đủ để phân loại).

### 4. Từ phủ định (train)

**Các cách viết phủ định trong dữ liệu gốc**
| muc | so_lan | so_review |
|---|---|---|
| not (đúng chuẩn) | 100409 | 50276 |
| did n't (tách rời) | 69273 | 37249 |
| didnt (thiếu dấu nháy) | 5819 | 3629 |
| didn__ç_é_ (lỗi mã hóa) | 0 | 0 |
- Tokenizer mặc định: "i did n't like it" -> ['did', 'like', 'it']: mất hẳn phủ định. "didnt", "didn__ç_é_" thì thành từ lạ, mô hình không biết chúng cùng nghĩa với "not".
- 3,629 review (3.5%) có ít nhất một phủ định viết dính hoặc lỗi mã hóa.
- Quyết định: khi làm sạch đưa mọi dạng về ' not' (ca n't -> can not, wo n't -> will not; src/clean.py: normalize_text).

**Sau khi làm sạch: từ phủ định và tỷ lệ review khẩn**
| muc | ty_le_review_co_tu | ty_le_khan_khi_co | ty_le_khan_khi_khong | trong_stop_words_english |
|---|---|---|---|---|
| not | 0.649 | 0.182 | 0.046 | True |
| no | 0.264 | 0.240 | 0.096 | True |
| never | 0.107 | 0.308 | 0.113 | True |
| nothing | 0.066 | 0.243 | 0.126 | True |
| without | 0.056 | 0.174 | 0.132 | True |
- Review có từ phủ định khẩn cao hơn rõ rệt, mà các từ này đều nằm trong stop_words='english' -> không dùng danh sách đó cho review_khan, cam_xuc, so_sao.

### 5. Top từ mỗi nhóm sao (train)

**Từ xuất hiện trong nhiều review nhất (bỏ stop word chỉ để dễ đọc; % = tỷ lệ review chứa từ)**
- 1 sao: hotel (76%), room (75%), stay (52%), did (45%), night (41%), rooms (35%), desk (33%), stayed (32%), like (31%), staff (30%), just (29%), place (27%), bed (27%), told (26%), time (26%)
- 2 sao: room (79%), hotel (77%), stay (47%), did (45%), rooms (42%), night (41%), staff (37%), stayed (35%), just (33%), desk (33%), location (32%), good (32%), like (30%), time (29%), service (28%)
- 3 sao: hotel (78%), room (76%), location (47%), stay (44%), good (43%), rooms (43%), staff (43%), did (39%), clean (38%), stayed (37%), nice (36%), night (36%), great (35%), just (33%), breakfast (29%)
- 4 sao: hotel (76%), room (68%), staff (50%), great (48%), stay (47%), location (47%), clean (43%), good (41%), rooms (40%), nice (39%), stayed (38%), breakfast (31%), did (30%), friendly (29%), comfortable (28%)
- 5 sao: hotel (74%), room (58%), staff (58%), great (52%), stay (50%), location (40%), stayed (36%), clean (35%), rooms (35%), friendly (31%), service (30%), nice (29%), breakfast (28%), comfortable (27%), good (26%)

**Từ đặc trưng của nhóm so với phần còn lại (log-odds, min_df=20, giữ stop word)**
- 1-2 sao: enemy, condemned, pubic, marijuana, filth, disgrace, unsanitary, filthy, dirtiest, disgusted, authorization, liar, incompetence, fraud, vomit, straw, filed, feces, abysmal, audacity
- 3 sao: woefully, swinging, relayed, towells, soulless, chintzy, burst, slams, uninspired, objective, undesirable, veneer, roar, cheated, nondescript, fluorescent, impractical, underwhelmed, perfunctory, brusque
- 4-5 sao: pleasently, royalty, reccomended, foodies, unforgettable, susan, sangria, donatello, sable, liz, mandy, unparalleled, delightfully, villita, eden, mermaid, mormon, rival, delicous, gaby

### 6. Từ vựng trên train (105,000 review)
- Unigram min_df=1: 76,588 từ; min_df=2: **39,330 từ**
- Unigram + bigram min_df=2: 629,282 cụm
- Tỷ lệ lượt từ (token) được phủ bởi N từ phổ biến nhất (unigram, min_df=2):
| N | ty_le_token_duoc_phu |
|---|---|
| 1000 | 0.858 |
| 2000 | 0.919 |
| 5000 | 0.968 |
| 10000 | 0.987 |
| 20000 | 0.996 |
- max_features=10,000 giữ 25% từ vựng min_df=2 nhưng phủ 98.7% lượt từ; phần bị bỏ là từ rất hiếm. Với unigram + bigram chỉ giữ 1.6% số cụm (các cụm phổ biến nhất).

### 7. Review 1-2 sao trong train (dữ liệu cho PCA chu_de_phan_nan)
- Số review 1-2 sao trong train: **14,076** (1 sao: 6,795, 2 sao: 7,281); validation: 3,016; test: 3,016
- Từ vựng TF-IDF chủ đề (min_df=5, stop_words='english') trên tập này: 10,274 từ -> max_features=2,000; ma trận đặc 14,076 × 2,000 ≈ 225 MB (float64), chạy PCA được trên CPU.
- Số mẫu / số chiều = 7.04; PCA tối đa 2000 thành phần, ta chỉ giữ 6-10.
<!-- END reviews -->
