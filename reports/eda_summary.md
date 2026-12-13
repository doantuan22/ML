

<!-- BEGIN booking -->
## 1. Hotel Booking Demand
- Dữ liệu gốc: **119,390 dòng × 32 cột**
- Dòng trùng hoàn toàn: **31,994** (26.8%); còn lại **87,396 dòng**
- Các số liệu bên dưới tính trên dữ liệu đã bỏ trùng.

### Giá trị thiếu
| muc | so_dong_thieu | ty_le |
|---|---|---|
| company | 82137 | .2f |
| agent | 12193 | .2f |
| country | 452 | .2f |
| children | 4 | .2f |

### Dòng bất thường
| muc | so_dong |
|---|---|
| tong_khach = 0 | 166 |
| adr > 1000 | 1 |
| adr < 0 | 1 |
| adr = 0 | 1778 |
| total_nights = 0 | 651 |

### A1: is_canceled
| is_canceled | ty_le |
|---|---|
| 0 | .2f |
| 1 | .2f |

### A3: customer_type
| customer_type | so_dong | ty_le |
|---|---|---|
| Transient | 71986 | .2f |
| Transient-Party | 11727 | .2f |
| Contract | 3139 | .2f |
| Group | 544 | .2f |

### A2: adr (lọc adr > 0, total_nights > 0, adr <= 1000: 85,616 dòng)
| muc | adr |
|---|---|
| count | .2f |
| mean | .2f |
| std | .2f |
| min | .2f |
| 25% | .2f |
| 50% | .2f |
| 75% | .2f |
| 99% | .2f |
| max | .2f |
- Độ lệch (skew) adr: 1.04; log1p(adr): -0.75

### Năm đến (arrival_date_year)
| arrival_date_year | so_dong |
|---|---|
| 2015 | 13313 |
| 2016 | 42391 |
| 2017 | 31692 |

### Tỷ lệ hủy theo nhóm

**deposit_type**
| deposit_type | so_dong | ty_le_huy |
|---|---|---|
| Non Refund | 1038 | .2f |
| No Deposit | 86251 | .2f |
| Refundable | 107 | .2f |

**market_segment**
| market_segment | so_dong | ty_le_huy |
|---|---|---|
| Undefined | 2 | .2f |
| Online TA | 51618 | .2f |
| Groups | 4942 | .2f |
| Aviation | 227 | .2f |
| Offline TA/TO | 13889 | .2f |
| Direct | 11804 | .2f |
| Complementary | 702 | .2f |
| Corporate | 4212 | .2f |

**hotel**
| hotel | so_dong | ty_le_huy |
|---|---|---|
| City Hotel | 53428 | .2f |
| Resort Hotel | 33968 | .2f |

**customer_type**
| customer_type | so_dong | ty_le_huy |
|---|---|---|
| Transient | 71986 | .2f |
| Contract | 3139 | .2f |
| Transient-Party | 11727 | .2f |
| Group | 544 | .2f |

**lead_time (ngày)**
| lead_time | so_dong | ty_le_huy |
|---|---|---|
| 0-7 | 18304 | .2f |
| 8-30 | 16340 | .2f |
| 31-90 | 22744 | .2f |
| 91-180 | 18243 | .2f |
| 181-365 | 11200 | .2f |
| >365 | 565 | .2f |

**arrival_date_month**
| arrival_date_month | ty_le_huy |
|---|---|
| January | .2f |
| February | .2f |
| March | .2f |
| April | .2f |
| May | .2f |
| June | .2f |
| July | .2f |
| August | .2f |
| September | .2f |
| October | .2f |
| November | .2f |
| December | .2f |

### Nhóm Non Refund (1,038 dòng, tỷ lệ hủy 94.7%)
- lead_time trung vị: 188 ngày (toàn bộ: 49)

**market_segment**
| market_segment | ty_le |
|---|---|
| Groups | .2f |
| Offline TA/TO | .2f |
| Corporate | .2f |
| Online TA | .2f |
| Direct | .2f |

**Top 5 country**
| country | ty_le |
|---|---|
| PRT | .2f |
| GBR | .2f |
| DEU | .2f |
| ESP | .2f |
| FRA | .2f |

### Crosstab customer_type × market_segment (số dòng)
| customer_type | Aviation | Complementary | Corporate | Direct | Groups | Offline TA/TO | Online TA | Undefined |
|---|---|---|---|---|---|---|---|---|
| Contract | 0 | 2 | 18 | 14 | 63 | 1714 | 1328 | 0 |
| Group | 2 | 6 | 28 | 130 | 13 | 192 | 173 | 0 |
| Transient | 209 | 665 | 3134 | 10803 | 918 | 8904 | 47353 | 0 |
| Transient-Party | 16 | 29 | 1032 | 857 | 3948 | 3079 | 2764 | 2 |

### Crosstab customer_type × market_segment (tỷ lệ theo hàng)
| customer_type | Aviation | Complementary | Corporate | Direct | Groups | Offline TA/TO | Online TA | Undefined |
|---|---|---|---|---|---|---|---|---|
| Contract | 0.00 | 0.00 | 0.01 | 0.00 | 0.02 | 0.55 | 0.42 | 0.00 |
| Group | 0.00 | 0.01 | 0.05 | 0.24 | 0.02 | 0.35 | 0.32 | 0.00 |
| Transient | 0.00 | 0.01 | 0.04 | 0.15 | 0.01 | 0.12 | 0.66 | 0.00 |
| Transient-Party | 0.00 | 0.00 | 0.09 | 0.07 | 0.34 | 0.26 | 0.24 | 0.00 |

### adr trung bình theo hotel × tháng (EUR)
| arrival_date_month | City Hotel | Resort Hotel |
|---|---|---|
| January | 87.0 | 50.7 |
| February | 91.2 | 55.3 |
| March | 95.3 | 58.9 |
| April | 118.7 | 80.9 |
| May | 129.8 | 82.3 |
| June | 125.7 | 113.9 |
| July | 122.1 | 158.3 |
| August | 127.0 | 189.4 |
| September | 121.7 | 102.5 |
| October | 110.5 | 65.8 |
| November | 92.1 | 50.3 |
| December | 95.8 | 68.3 |
<!-- END booking -->

<!-- BEGIN reviews -->
## 2. TripAdvisor Hotel Reviews
- Kích thước: **20,491 dòng × 2 cột** (Review, Rating)
- Review rỗng: 0
- Review trùng nội dung: 0
- Giá trị thiếu: 0

### Rating
| Rating | so_dong | ty_le |
|---|---|---|
| 1 | 1421 | .2f |
| 2 | 1793 | .2f |
| 3 | 2184 | .2f |
| 4 | 6039 | .2f |
| 5 | 9054 | .2f |

### B1a nhị phân (bỏ 3 sao, còn 18,307 dòng)
| Rating | ty_le |
|---|---|
| Tích cực | .2f |
| Tiêu cực | .2f |

### B1b 3 mức
| Rating | ty_le |
|---|---|
| Tích cực | .2f |
| Tiêu cực | .2f |
| Trung lập | .2f |

### Số từ mỗi review theo Rating
| Rating | mean | 50% | min | max |
|---|---|---|---|---|
| 1 | 112.4 | 82.0 | 12.0 | 954.0 |
| 2 | 126.6 | 95.0 | 10.0 | 1109.0 |
| 3 | 114.7 | 86.0 | 9.0 | 1931.0 |
| 4 | 107.8 | 78.0 | 9.0 | 1458.0 |
| 5 | 94.0 | 69.0 | 7.0 | 1755.0 |

### Từ phủ định
| muc | ty_le_review_co_tu | ty_le_tieu_cuc_khi_co |
|---|---|---|
| not | .2f | .2f |
| no | .2f | .2f |
| never | .2f | .2f |
| nothing | .2f | .2f |
| n't | .2f | .2f |

### Từ đặc trưng (min_df=20, từ vựng 6,126 từ)
- Tích cực: champs, gem, heartbeat, germain, galleries, bakeries, adds, prado, seine, plush, impeccably, teas, brandenburg, whisked, mamajuana, immaculate, wonderfully, dame, tapas, exceeded
- Tiêu cực: incompetent, vomiting, unhelpful, filthy, rotten, reeked, peeling, substandard, arguing, appalling, disgusting, crawling, urine, demanded, unprofessional, stunk, sleepless, sewer, mould, disgusted
<!-- END reviews -->
