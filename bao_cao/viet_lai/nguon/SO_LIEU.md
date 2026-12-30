# Số liệu chuẩn của 9 mô hình đã chốt

Nguồn: `models/final/*.json`, lần chạy `source_run` tương ứng trong `models/runs/`, nhật ký chốt trong `models/logs/`. Làm tròn 4 chữ số (MAE phòng 2 chữ số khi viết trong câu).

## Dữ liệu

- Đơn: 119.390 dòng, 32 cột gốc; bỏ 31.994 dòng trùng, còn 87.396; bỏ 185 dòng phi lý (số khách bằng 0 hoặc trên 5, giá âm hoặc trên 1.000), còn 87.211; hủy 23.993 (27,5%), gồm 22.981 Canceled và 1.012 No-Show. Ngày đến 01/07/2015 đến 31/08/2017, hai khách sạn City Hotel, Resort Hotel.
- Thời điểm hủy: Sớm trên 30 ngày trước ngày đến, Vừa 8 đến 30, Sát ngày từ 7 trở xuống và No-Show. Train: 8.985 / 4.493 / 3.314. Validation: 1.923 / 961 / 716.
- Đánh giá: 150.000 dòng, hai cột `Review`, `Rating`; tiếng Anh; tệp `tripadvisor_hotel_reviews.csv`; đường dẫn nguồn `[cần bổ sung]`. Tiêu cực (1, 2 sao, cũng là "khẩn") 20.108 (13,4%); Trung lập (3 sao) 20.229; Tích cực (4, 5 sao) 109.663.
- Bảng theo đêm (khách sạn × đêm): 1.558 dòng, loại 21 đêm bất thường của City Hotel (15/07 đến 04/08/2015), còn 1.537. Dựng từ dữ liệu chưa bỏ trùng vì các dòng giống nhau có thể là nhiều phòng của một đoàn.
- Chia tập: đơn 61.051 / 13.090 / 13.070 (70/15/15, các đơn trùng đặc trưng cơ bản ở cùng một tập, phân tầng theo nhãn); đơn đã hủy train 16.792, validation 3.600; theo đêm 807 / 362 / 368 (theo thời gian: trước 01/09/2016, đến 28/02/2017, từ 01/03/2017); đánh giá 105.000 / 22.500 / 22.500 (phân tầng theo số sao).

## Cấu hình

| Mô hình | Thuật toán | Số đặc trưng | Siêu tham số chính |
|---|---|---|---|
| Xác suất hủy | Random Forest | 144 | 100 cây, Entropy, không giới hạn độ sâu (sâu nhất 55), ít nhất 7 mẫu mỗi lá, xét 33% đặc trưng mỗi nút, cân bằng lớp, Soft Voting; 366.624 lá |
| Thời điểm hủy | Random Forest | 69 | 100 cây, Gini, sâu tối đa 12, ít nhất 2 mẫu mỗi lá, 33% đặc trưng, cân bằng lớp, Soft Voting; 65.828 lá |
| Cây luật rủi ro | Decision Tree | 96 | Gini, sâu tối đa 6, ít nhất 200 mẫu mỗi lá, không cân bằng lớp; 93 nút, 47 lá (4 lá Cao, 29 Trung bình, 14 Thấp) |
| Phòng 7 ngày | Ridge | 33 | alpha 0,05; learning rate 0,01 cố định; batch 128; Momentum 0,5; tol 1e-6; 166/1.000 epoch |
| Phòng 14 ngày | Ridge | 33 | như trên; 170/1.000 epoch |
| Phòng 30 ngày | Ridge | 33 | alpha 0,3; còn lại như trên; 66/1.000 epoch |
| Đánh giá khẩn | Logistic | 10.000 | TF-IDF 1-2 từ, min_df 2; alpha 1e-5; learning rate 0,5 thích ứng; batch 256; Momentum 0,9; tol 1e-4; không cân bằng lớp; 103/200 epoch |
| Cảm xúc | Softmax | 20.007 | TF-IDF 1-2 từ, 20.000 từ và cụm từ, min_df 3, cộng 7 đặc trưng khen chê, phủ định, độ dài; alpha 2e-5; learning rate 0,5 thích ứng; batch 256; Momentum 0,9; tol 1e-4; cân bằng lớp; 84/200 epoch |
| Số sao | Lasso | 10.004 | TF-IDF 1-2 từ (không log tần suất), min_df 2, cộng 4 đặc trưng khen chê; alpha 1e-6; learning rate 0,1 cố định; batch 256; Momentum 0,9; tol 1e-3; 37/200 epoch; cắt dự đoán về [1, 5] |

Đặc trưng: đơn dùng 11 cột số, 8 cột phân loại và quốc gia (nhóm hiếm gộp lại: 11 nhóm, riêng xác suất hủy 31 nhóm). Xác suất hủy thêm đại lý (51 nhóm) và 4 cột lịch. Cây luật thêm đại lý (21 nhóm), 4 cột lịch, 2 cột lịch sử đặt phòng. Bảng theo đêm: phòng đang giữ tại mốc k, k+7, k+14; hủy dự kiến; năm; cuối tuần; 6 cột suy ra (phòng giữ của City Hotel, đặt thêm trong 7 và 14 ngày, tỷ lệ hủy kỳ vọng và bình phương, log phòng giữ); one-hot khách sạn, tháng, thứ.

## Điểm chính

| Mô hình | Chỉ số | Train | Validation | Dummy (validation) |
|---|---|---|---|---|
| Xác suất hủy | F1 | 0,8598 | 0,7014 | 0,0000 |
| Thời điểm hủy | macro-F1 | 0,7915 | 0,6985 | 0,2321 |
| Cây luật rủi ro | F1 | 0,5838 | 0,5743 | không có |
| Phòng 7 ngày | MAE | 6,5311 | 6,3983 | 40,4178 |
| Phòng 14 ngày | MAE | 8,5421 | 8,0841 | 40,4178 |
| Phòng 30 ngày | MAE | 12,5914 | 12,7974 | 40,4178 |
| Đánh giá khẩn | PR-AUC | 0,9033 | 0,8698 | 0,1340 |
| Cảm xúc | macro-F1 | 0,7982 | 0,7393 | 0,2816 |
| Số sao | MAE | 0,4579 | 0,4805 | 0,9043 |

Accuracy validation: xác suất hủy 0,8255; cây luật 0,7963; thời điểm hủy 0,7464; đánh giá khẩn 0,9424; cảm xúc 0,8286. Dummy accuracy: hủy 0,7250; thời điểm 0,5342; khẩn 0,8660; cảm xúc 0,7311.
Các chỉ số khác (precision, recall, ROC-AUC, RMSE, R², bias, ma trận nhầm lẫn, theo lớp): trường `val` trong `models/final/<bài>__*.json`.

## Hậu xử lý (tính trên validation, trừ sức chứa)

- Sigmoid Calibration xác suất hủy: trung bình 0,3419 xuống 0,2750 (tỷ lệ hủy thật 0,2750). Hai ngưỡng 0,2648 và 0,6457.
- Nhóm rủi ro trên validation: Thấp 7.924 đơn (60,5%), tỷ lệ hủy 6,99%; Trung bình 3.106 đơn (23,7%), tỷ lệ hủy 45,0%; Cao 2.060 đơn (15,7%), tỷ lệ hủy 80,0%, chứa 45,8% số đơn hủy. Ngưỡng được chọn trên chính tập này.
- Ngưỡng khẩn 0,2016: recall 0,9002; precision 0,6722; gắn cờ 17,95% đánh giá. Ở ngưỡng 0,5: precision 0,8365; recall 0,7092.
- Sức chứa (phân vị 99% số phòng có khách trên train): City Hotel 225, Resort Hotel 184.
- Biên an toàn (phân vị 90% của phần dự báo thiếu): 15,96; 19,36; 33,76 phòng ở mốc 7, 14, 30.
- Số đơn nhận thêm: max(0, floor(sức chứa − dự báo − biên)). Tiền có thể mất: P(hủy) × P(Sát ngày | hủy) × giá × số đêm; bằng 0 với đơn Non Refund.
- Hành động theo lá: Cao (từ 80%): liên hệ trưởng đoàn hoặc đại lý (đa số là khách đoàn) hoặc yêu cầu đặt cọc; Trung bình: gửi email hoặc SMS nhắc xác nhận; Thấp (đến 7%): không cần hành động.

## Căn cứ giải thích

- Độ quan trọng, xác suất hủy: `lead_time` 0,1625; quốc gia PRT 0,1026; `adr` 0,0835; số yêu cầu đặc biệt 0,0661; tuần đến 0,0607.
- Thời điểm hủy: `lead_time` 0,5224; `adr` 0,0684; số đêm 0,0562.
- Cây luật: quốc gia PRT 0,2451; số yêu cầu đặc biệt 0,2107; `lead_time` 0,1805; phân khúc Online TA 0,1292; Non Refund 0,0528.
- Ridge: hệ số lớn nhất là log phòng giữ và phòng giữ tại các mốc k, k+7, k+14. Tương quan phòng giữ với phòng có khách: 0,974; 0,952; 0,898 ở mốc 7, 14, 30 (EDA, train và validation).
- Đánh giá khẩn: dương lớn nhất "not" 6,61, "dirty" 6,38, "rude" 5,84; âm lớn nhất "great" −8,80, "comfortable" −6,40.

## Môi trường

AMD Ryzen 7 7735HS (8 nhân, 16 luồng), 16 GB RAM, Windows 11 Pro 10.0.26300, huấn luyện trên CPU. Python 3.14; NumPy 2.5.5; pandas 3.1.2; SciPy 1.18.1; scikit-learn 1.10.0; joblib 1.6.0; PyArrow 26.0.1; Matplotlib 3.11.2; giao diện Tkinter. Sáu thuật toán tự cài bằng NumPy; scikit-learn dùng cho chia tập, biến đổi đặc trưng, pipeline, chỉ số, hiệu chỉnh. random_state 42. Thời gian train: xác suất hủy 130 s, cảm xúc 222 s, số sao 60 s, đánh giá khẩn 48 s, thời điểm hủy 12 s, cây luật 4 s, mỗi Ridge dưới 1 s.
