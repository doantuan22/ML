# Số liệu chuẩn: 2 chức năng, 5 task, 4 mô hình

Nguồn: `models/final/*.json`, lần chạy `source_run` tương ứng trong `models/runs/`, `docs/eda_summary.md`; các số ghi (V) được tính trực tiếp từ mô hình đã chốt trên tập validation. Làm tròn 4 chữ số.

## Dữ liệu

- Đơn: 119.390 dòng, 32 cột; bỏ 31.994 dòng trùng (26,8%), còn 87.396; bỏ 185 dòng phi lý (tổng khách bằng 0 hoặc trên 5, giá âm hoặc trên 1.000), còn 87.211; hủy 23.993 (27,5%), gồm 22.981 Canceled và 1.012 No-Show. Ngày đến 01/07/2015 đến 31/08/2017 (V); City Hotel và Resort Hotel.
- Thời điểm hủy (số ngày từ lúc hủy đến ngày đến): Sớm trên 30; Vừa 8 đến 30; Sát ngày từ 7 trở xuống hoặc No-Show. Toàn bộ đơn hủy: 12.832 (53,5%) / 6.417 (26,7%) / 4.744 (19,8%).
- Đánh giá: 150.000 dòng, hai cột `Review`, `Rating`, tiếng Anh, không thiếu, không trùng. Số sao 1 đến 5: 9.707 (6,5%); 10.401 (6,9%); 20.229 (13,5%); 48.186 (32,1%); 61.477 (41,0%). Trung bình 3,942.
- Cảm xúc: Tiêu cực (1, 2 sao) 20.108 (13,4%); Trung lập (3 sao) 20.229 (13,5%); Tích cực (4, 5 sao) 109.663 (73,1%). Khẩn (CHỈ 1 sao): 9.707 (6,5%).
- Nguồn đánh giá: bộ Hotel Reviews trên Kaggle (https://www.kaggle.com/datasets/joebeachcapital/hotel-reviews, 878.561 đánh giá TripAdvisor), trang gốc https://www.cs.cmu.edu/~jiweil/html/hotel-review.html của Jiwei Li và cộng sự. Lọc còn 765.959 dòng rồi lấy mẫu phân tầng theo `Rating` 150.000 dòng, `random_state` 42. Lưu ở `tripadvisor_hotel_reviews.csv`.
- Chia tập 70/15/15, `random_state` 42. Đơn (phân tầng theo Không hủy, Sớm, Vừa, Sát ngày; các đơn giống nhau ở mọi đặc trưng cơ bản nằm cùng một tập): 61.051 / 13.090 / 13.070. Đánh giá (phân tầng theo số sao): 105.000 / 22.500 / 22.500.

| Nhãn | Lớp | Train | Validation |
|---|---|---:|---:|
| `is_canceled` | Không hủy / Hủy | 44.259 / 16.792 | 9.490 / 3.600 |
| `cancel_timing` | Sớm / Vừa / Sát ngày | 8.985 / 4.493 / 3.314 | 1.923 / 961 / 716 |
| `Rating` | 1 / 2 / 3 / 4 / 5 | 6.795 / 7.281 / 14.161 / 33.730 / 43.033 | 1.456 / 1.560 / 3.034 / 7.228 / 9.222 |
| `sentiment` | Tiêu cực / Trung lập / Tích cực | 14.076 / 14.161 / 76.763 | 3.016 / 3.034 / 16.450 |
| `urgent` | Không / Có | 98.205 / 6.795 | 21.044 / 1.456 |

Đơn đã hủy dùng cho Task 2: 16.792 / 3.600 / 3.601.

EDA trên train: tỷ lệ hủy theo số ngày đặt trước tăng từ 8,2% (0 đến 7 ngày) lên 41,9% (trên 365 ngày); Non Refund 742 đơn, hủy 93,9%; đơn thiếu quốc gia hủy 7,1%, đơn PRT hủy 35,6%; đơn có yêu cầu chỗ đỗ xe hủy 0%; 5.650 đơn (6,5%) giống hệt đơn khác ở mọi đặc trưng; trung vị `lead_time` của Sớm / Vừa / Sát ngày: 130 / 35 / 18. Đánh giá có "not" khẩn 8,7%, không có "not" khẩn 2,3%; 3,5% đánh giá có phủ định viết dính. Trung vị số từ theo 1 đến 5 sao: 154 / 162 / 143 / 120 / 105.

## Cấu hình

| | Task 1 | Task 2 |
|---|---|---|
| Mô hình | Random Forest | Random Forest |
| Số đặc trưng sau biến đổi | 144 | 69 |
| Số cây; độ đo | 100; Entropy | 100; Gini |
| Độ sâu tối đa | không giới hạn (sâu nhất 55) | 12 |
| Mẫu tối thiểu mỗi lá | 7 | 2 |
| Đặc trưng xét mỗi nút | 33%, tức 47 | 33%, tức 22 |
| Cân bằng lớp; gộp kết quả | có; Soft Voting | có; Soft Voting |
| Số nhóm quốc gia; đại lý | 31; 51 | 11; không dùng |
| Nhóm đặc trưng thêm | đại lý, lịch | không |
| Tổng số lá; thời gian train | 366.624; 130 s | 65.828; 12 s |

| | Task 3 | Task 4 | Task 5 |
|---|---|---|---|
| Mô hình | Lasso | Softmax | Logistic |
| TF-IDF (từ đơn và cụm hai từ) | 10.000, `min_df` 2, tf thường | 20.000, `min_df` 3, 1 + ln tf | 20.000, `min_df` 3, 1 + ln tf |
| Đặc trưng thêm | 4 (khen chê) | 7 (khen chê, phủ định, độ dài) | 0 |
| Tổng đặc trưng | 10.004 | 20.007 | 20.000 |
| Phạt | L1, α = 0,000001 | L2, α = 0,00002 | L2, α = 0,00001 |
| Learning rate | 0,1 cố định | 0,5 thích ứng | 0,5 thích ứng |
| Batch; Momentum; epoch tối đa | 256; 0,9; 200 | 256; 0,9; 200 | 256; 0,9; 200 |
| Ngưỡng cải thiện `tol`; epoch chờ | 0,001; 5 | 0,0001; 5 | 0,0001; 5 |
| Cân bằng lớp | không áp dụng | có | không |
| Epoch đã chạy; epoch có J tốt nhất | 37; 32 | 84; 54 | 104; 69 |
| Thời gian train | 60 s | 222 s | 97 s |

Trọng số được giữ là của epoch CUỐI (chỉ khôi phục epoch tốt nhất khi phân kỳ). Lasso: 10.004/10.004 hệ số khác 0, nghĩa là với α này Lasso KHÔNG loại đặc trưng nào. Dự đoán số sao cắt về [1, 5]. Chuẩn hóa z-score chỉ áp dụng cho nhãn số sao khi train, KHÔNG dùng cho đặc trưng nào; không cắt ngoại lệ.

Đặc trưng đơn: 11 cột số (`lead_time`, `adr`, `previous_cancellations`, `previous_bookings_not_canceled`, `total_of_special_requests`, `total_nights`, `total_guests`, `has_children`, `has_agent`, `has_company`, `is_repeated_guest`), 8 cột phân loại (`deposit_type`, `market_segment`, `distribution_channel`, `customer_type`, `hotel`, `arrival_date_month`, `meal`, `reserved_room_type`) và `country`. Nhóm lịch của Task 1: thứ của ngày đến, thứ của ngày đặt, tuần trong năm, số đêm cuối tuần. Không dùng: `reservation_status`, `reservation_status_date`, `assigned_room_type` (lộ đáp án); `booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces` (ghi ở trạng thái cuối).

## Điểm chính (lúc chọn cấu hình: xác suất thô, ngưỡng 0,5)

| Task | Chỉ số | Train | Validation | Baseline (validation) | Accuracy / R² validation | Accuracy baseline |
|---|---|---:|---:|---:|---:|---:|
| 1. Có hủy không | F1 | 0,8598 | 0,7014 | 0,0000 | 0,8255 | 0,7250 |
| 2. Thời điểm hủy | macro-F1 | 0,7915 | 0,6985 | 0,2321 | 0,7464 | 0,5342 |
| 3. Số sao | MAE | 0,4579 | 0,4805 | 0,9043 | R² 0,7114 | R² 0,0000 |
| 4. Cảm xúc | macro-F1 | 0,7982 | 0,7393 | 0,2816 | 0,8286 | 0,7311 |
| 5. Cần phản hồi gấp | PR-AUC | 0,8515 | 0,7847 | 0,0647 | 0,9619 | 0,9353 |

Chi tiết validation:
- Task 1: precision 0,6625; recall 0,7450; ROC-AUC 0,8923; PR-AUC 0,7660; ma trận 8.124 / 1.366 / 918 / 2.682 (TN / FP / FN / TP); Brier 0,1222; log loss 0,3786.
- Task 2 (P / R / F1): Sớm 0,7827 / 0,9028 / 0,8384; Vừa 0,6360 / 0,5473 / 0,5884; Sát ngày 0,7658 / 0,5936 / 0,6688. Vừa bị xếp sang Sớm 340/961. Log loss 0,6507.
- Task 3: RMSE 0,6359; bias 0,0220; sai số lớn nhất 3,6590; trung vị sai số 0,4023. (V) MAE theo số sao thật 1 đến 5: 0,8886; 0,6590; 0,5688; 0,4360; 0,3917. Trung bình dự đoán: 1,89; 2,51; 3,27; 4,17; 4,61.
- Task 4 (P / R / F1): Tiêu cực 0,7532 / 0,8097 / 0,7804; Trung lập 0,4397 / 0,6546 / 0,5260; Tích cực 0,9644 / 0,8642 / 0,9115. 2.000 đánh giá Tích cực bị xếp vào Trung lập. Log loss 0,4230.
- Task 5 ở ngưỡng 0,5: precision 0,8078; recall 0,5398; F1 0,6472; ROC-AUC 0,9789; ma trận 20.857 / 187 / 670 / 786; Brier 0,0269; log loss 0,0916.

## Điểm khi ứng dụng kết luận (validation)

- Task 1, xác suất đã hiệu chỉnh, "có hủy" từ 0,5: F1 0,6701; precision 0,7332; recall 0,6169; accuracy 0,8329; ma trận 8.682 / 808 / 1.379 / 2.221; Brier 0,1156; log loss 0,3605.
- Task 2, ứng dụng lấy lớp có xác suất ĐÃ HIỆU CHỈNH cao nhất: macro-F1 0,6879; accuracy 0,7464; log loss 0,6157; F1 Sớm 0,8404, Vừa 0,5697, Sát ngày 0,6535.
- Task 5, ngưỡng 0,1366 (xác suất lớn nhất vẫn đạt recall từ 90%): recall 0,9004; precision 0,5219; F1 0,6608; accuracy 0,9402; gắn cờ 11,16%; ma trận 19.843 / 1.201 / 145 / 1.311. (V) Trong 2.512 đánh giá bị gắn cờ: 1.311 là 1 sao, 761 là 2 sao, 312 là 3 sao, 70 là 4 sao, 58 là 5 sao.

## Hậu xử lý

- Sigmoid Calibration Task 1: xác suất trung bình 0,3419 xuống 0,2750 (tỷ lệ hủy thật 0,2750). Task 2 (V), Sớm / Vừa / Sát ngày: 0,4435 / 0,2999 / 0,2566 thành 0,5257 / 0,2701 / 0,2041 (thật 0,5342 / 0,2669 / 0,1989).
- Ngưỡng rủi ro: Thấp từ 0,2648 trở xuống (tỷ lệ hủy không quá 7%), Cao từ 0,6457 trở lên (ít nhất 80%).
- (V) Nhóm rủi ro: Thấp 7.924 đơn (60,5%), hủy 6,99%, chứa 15,4% đơn hủy; Trung bình 3.106 (23,7%), hủy 45,0%, chứa 38,8%; Cao 2.060 (15,7%), hủy 80,0%, chứa 45,8%.
- (V) Khả năng hủy sát ngày trung bình 0,0541, tỷ lệ thật 0,0547. 10% đơn có khả năng hủy sát ngày cao nhất chứa 42,5% số đơn hủy sát ngày.
- (V) Việc nên làm: Không cần hành động 7.924; Gửi email / SMS nhắc xác nhận 3.106; Gọi điện xác nhận sớm, đề nghị đặt cọc 1.871; Gọi điện xác nhận, chuẩn bị bán lại phòng 141; Đề nghị đặt cọc, gọi điện xác nhận trước ngày đến 48.
- (V) Đối chiếu ba kết quả đánh giá: 97/22.500 mâu thuẫn (0,43%): 75 số sao cao nhưng cảm xúc tiêu cực, 22 khẩn nhưng cảm xúc tích cực, 0 số sao thấp nhưng cảm xúc tích cực. MAE số sao 1,1340 ở nhóm mâu thuẫn, 0,4776 ở phần còn lại; accuracy cảm xúc 0,3505 so với 0,8307.

## Ghép kết quả (quy tắc của ứng dụng)

- Hủy phòng: khả năng hủy sát ngày = P(hủy) × P(Sát ngày | hủy); tiền nguy cơ mất = khả năng hủy sát ngày × giá mỗi đêm × số đêm, bằng 0 nếu cọc Non Refund. Rủi ro xếp theo hai ngưỡng trên. Việc nên làm: Thấp: không cần hành động; Trung bình: email/SMS nhắc xác nhận; Cao và Non Refund: gọi điện xác nhận, chuẩn bị bán lại phòng; Cao và lớp dự đoán là Sát ngày: đề nghị đặt cọc, gọi điện trước ngày đến; Cao còn lại: gọi điện xác nhận sớm, đề nghị đặt cọc.
- Đánh giá: mâu thuẫn khi (1) Tiêu cực mà từ 3,5 sao; (2) Tích cực mà dưới 2,5 sao; (3) khẩn mà Tích cực. Lấy lý do đầu tiên khớp; không sửa kết quả của mô hình.
- Màn hình: Kiểm tra một đơn; Danh sách đơn sắp đến (CSV, xếp theo tiền nguy cơ mất giảm dần, chỉ đơn đến sau ngày chọn, xuất CSV); Kiểm tra một đánh giá (kèm tối đa 10 từ khóa hoặc đặc điểm ảnh hưởng nhất đến số sao); Tổng hợp đánh giá (CSV, xếp theo mức khẩn giảm dần, lọc riêng đánh giá khẩn); Thông tin mô hình. Đánh giá không có từ nào trong từ vựng thì báo không phân tích được.

## Các cặp cấu hình chỉ khác một siêu tham số (train / validation)

| Task | Siêu tham số | Giá trị: train / validation |
|---|---|---|
| 1 (F1) | Mẫu tối thiểu mỗi lá | 2: 0,9608 / 0,6941; 5: 0,8778 / 0,7029; 10: 0,8113 / 0,6965 |
| 1 (F1) | Tỷ lệ đặc trưng mỗi nút | 20%: 0,8474 / 0,6981; 33%: 0,8778 / 0,7029 |
| 2 (macro-F1) | Độ sâu tối đa | không giới hạn: 0,9786 / 0,6963; 12: 0,7915 / 0,6985 |
| 2 (macro-F1) | Cân bằng lớp (không giới hạn sâu) | không: 0,9534 / 0,6941; có: 0,9786 / 0,6963 |
| 3 (MAE) | α (learning rate thích ứng, tol 0,0001) | 0,00003: 0,4768 / 0,4906; 0,00001: 0,4600 / 0,4844; 0,000001: 0,4533 / 0,4851 |
| 4 (macro-F1) | Cân bằng lớp (10.000 từ, α 0,00001) | không: 0,7915 / 0,7280; có: 0,8001 / 0,7325 |
| 4 (macro-F1) | α (10.000 từ, cân bằng) | 0,0001: 0,7520 / 0,7252; 0,00001: 0,8001 / 0,7325 |
| 5 (PR-AUC) | α (10.000 từ) | 0,00003: 0,8008 / 0,7681; 0,00001: 0,8344 / 0,7817 |

Khác nhiều yếu tố so với cấu hình chốt:
- Task 1: cấu hình 5 mẫu mỗi lá (11 nhóm quốc gia, 21 nhóm đại lý, Gini, Hard Voting) có F1 0,7029 nhưng accuracy 0,8222, PR-AUC 0,7552, chênh train và validation 0,1749. Cấu hình chốt: 0,7014; 0,8255; 0,7660; 0,1584.
- Task 2: thêm mã đại lý (31 nhóm) macro-F1 0,6999 so với 0,6985; giữ cấu hình ít đặc trưng hơn (69 so với 100).
- Task 3: thêm phủ định, độ dài và 1 + ln tf: MAE 0,4762 so với 0,4805 (chốt).
- Task 4: từ cấu hình cân bằng 10.000 từ lên cấu hình chốt: 0,7325 lên 0,7393.
- Task 5: từ 10.000 từ, `min_df` 2 lên 20.000 từ, `min_df` 3: 0,7817 lên 0,7847.

## Căn cứ giải thích

- Độ quan trọng Task 1: `lead_time` 0,1625; quốc gia PRT 0,1026; `adr` 0,0835; `total_of_special_requests` 0,0661; tuần đến 0,0607. Task 2: `lead_time` 0,5224; `adr` 0,0684; `total_nights` 0,0562.
- Lasso: tăng "not disappointed" 2,03, "minor" 1,67, "excellent" 1,58; giảm "refund" −2,79, "worst" −2,61, "not recommend" −2,56.
- Softmax: Tiêu cực "not stay" 3,59, "better" 3,02, "dirty" 2,85; Trung lập "average" 4,63, "however" 2,76, "but" 2,50; Tích cực "great" 3,77, "excellent" 3,48, "perfect" 3,00.
- Logistic: dương "dirty" 7,06, "worst" 6,32, "rude" 6,01, "never" 5,42; âm "great" −8,10, "nice" −5,74, "comfortable" −5,02, "clean" −4,99.

## Môi trường

AMD Ryzen 7 7735HS (8 nhân, 16 luồng), 16 GB RAM, Windows 11, huấn luyện trên CPU; riêng Task 3 huấn luyện trên một máy Windows 11 khác cùng phiên bản NumPy. Python 3.14; NumPy 2.5.5; pandas 3.1.2; SciPy 1.18.1; scikit-learn 1.10.0; joblib 1.6.0; PyArrow 26.0.1; Matplotlib 3.11.2; giao diện Tkinter. Phần huấn luyện của bốn mô hình (kể cả cây thành phần) tự cài bằng NumPy; scikit-learn dùng cho chia tập, biến đổi đặc trưng, pipeline, chỉ số, hiệu chỉnh.

## Hạn chế của đánh giá

Các mô hình chưa được chấm trên tập test. Validation được dùng để chọn cấu hình, hiệu chỉnh và chọn ngưỡng. `country` có thể được cập nhật khi khách nhận phòng, dữ liệu không cho cách kiểm chứng. Hai bộ dữ liệu không có khóa chung.

## Bổ sung khi soát lại (31/12)

- Task 2, validation: 2.761 trong 3.600 đơn hủy có `lead_time` > 30, trong đó lớp Sớm 1.923 (69,6%). Cả 340 đơn Vừa bị xếp sang Sớm (nhãn từ xác suất thô) đều có `lead_time` > 30.
- Task 4, validation: 3.856 đánh giá sai cảm xúc; 63 nằm trong 97 đánh giá mâu thuẫn, 3.793 nằm ngoài.
