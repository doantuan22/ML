# TÀI LIỆU THAM KHẢO

[1] N. Antonio, A. de Almeida, và L. Nunes, “Hotel booking demand datasets,” Data in Brief, tập 22, tr. 41–49, 2019. [Trực tuyến]. Truy cập tại: https://www.sciencedirect.com/science/article/pii/S2352340918315191.

[2] Kaggle, “Hotel Booking Demand,” không rõ năm. [Trực tuyến]. Truy cập tại: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand.

[3] M. Hu và B. Liu, “Mining and summarizing customer reviews,” Proceedings of the tenth ACM SIGKDD international conference on Knowledge discovery and data mining, tr. 168–177, ACM, 2004, doi: 10.1145/1014052.1014073.

[4] B. Liu, M. Hu, và J. Cheng, “Opinion observer: analyzing and comparing opinions on the web,” Proceedings of the 14th international conference on World Wide Web - WWW ’05, tr. 342–351, ACM Press, 2005, doi: 10.1145/1060745.1060797.

[5] A. E. Hoerl và R. W. Kennard, “Ridge Regression: Biased Estimation for Nonorthogonal Problems,” Technometrics, tập 12, số 1, tr. 55–67, 1970, doi: 10.1080/00401706.1970.10488634.

[6] R. Tibshirani, “Regression Shrinkage and Selection via the Lasso,” Journal of the Royal Statistical Society: Series B (Methodological), tập 58, số 1, tr. 267–288, 1996.

[7] T. Hastie, R. Tibshirani, và J. Friedman, “The Elements of Statistical Learning: Data Mining, Inference, and Prediction,” ấn bản lần 2, Springer, 2009.

[8] L. Breiman, J. Friedman, R. Olshen, và C. Stone, “Classification and Regression Trees,” Wadsworth, 1984.

[9] L. Breiman, “Random Forests,” Machine Learning, tập 45, số 1, tr. 5–32, Springer Science and Business Media LLC, 2001, doi: 10.1023/a:1010933404324.

# PHỤ LỤC A. SOURCE CODE

Cấu trúc thư mục chính của dự án như sau. @bang-vai-tro nêu vai trò của từng phần.

```
ML/
├── app/               Ứng dụng khách sạn và giao diện huấn luyện
├── data/raw/          Dữ liệu gốc
├── docs/              Tài liệu khảo sát, tiền xử lý, nhật ký huấn luyện
├── models/            final/ (đã chốt), runs/ (các lần chạy), logs/
├── reports/figures/   Biểu đồ khảo sát dữ liệu
├── src/               Xử lý dữ liệu, thuật toán, đánh giá
├── tests/             Kiểm thử chống rò rỉ dữ liệu
├── requirements.txt   Phiên bản thư viện
└── run_all.sh         Chạy toàn bộ quy trình
```

Bảng: Vai trò của các thành phần chính trong mã nguồn {#bang-vai-tro cot=7,9}
| Thành phần | Vai trò |
|---|---|
| `app/hotel_app.py` | Ứng dụng cho nhân viên khách sạn |
| `app/train_ui.py` | Giao diện chỉnh tham số, huấn luyện, xem kết quả và chốt mô hình |
| `src/clean.py`, `src/labels.py` | Làm sạch dữ liệu, tạo nhãn, chia tập |
| `src/features.py`, `src/nightly.py` | Tạo đặc trưng, dựng bảng theo đêm |
| `src/train_*.py` | Sáu thuật toán tự cài đặt và mô hình dummy |
| `src/validate.py`, `src/metrics.py` | Chấm mô hình trên tập validation |
| `src/finalize.py`, `src/calibrate.py` | Hiệu chỉnh xác suất, chọn ngưỡng, lưu mô hình cuối |
| `src/revenue.py`, `src/actions.py` | Tính tiền có thể mất, số đơn nhận thêm, hành động theo lá |

# PHỤ LỤC B. LINK GITHUB

Mã nguồn của dự án: https://github.com/doantuan22/ML

# PHỤ LỤC C. HƯỚNG DẪN CÀI ĐẶT VÀ THỰC THI

**Bước 1.** Tải mã nguồn, tạo môi trường Python 3.14 và cài thư viện. Cần giữ đúng phiên bản trong `requirements.txt` để nạp được các mô hình đã lưu.

```
git clone https://github.com/doantuan22/ML.git
cd ML
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

**Bước 2.** Chép tệp `tripadvisor_hotel_reviews.csv` vào `data/raw/`. Tệp này vượt giới hạn dung lượng của GitHub nên không có trong kho mã. Tệp `hotel_bookings.csv` đã có sẵn.

**Bước 3.** Làm sạch dữ liệu, chia tập, chạy kiểm thử và tạo dữ liệu minh họa cho ứng dụng.

```
python -m src.clean
python -m pytest -q tests
python -m src.make_demo
```

**Bước 4.** Mở ứng dụng khách sạn hoặc giao diện huấn luyện.

```
python app/hotel_app.py
python app/train_ui.py
```

**Bước 5 (tùy chọn).** Huấn luyện lại một mô hình đúng cấu hình đã chốt. Các tham số nằm trong `models/final/`. Ví dụ với dự báo phòng ở mốc 7 ngày, trong đó `<mã lần chạy>` là tên được in ra sau khi huấn luyện:

```
python -m src.train_ridge --task du_bao_phong_k7 --alpha 0.05 ^
    --learning_rate 0.01 --epochs 1000 --batch_size 128 ^
    --momentum 0.5 --tol 1e-06
python -m src.validate --task du_bao_phong_k7
python -m src.finalize --task du_bao_phong_k7 --run <mã lần chạy>
```

Lệnh `bash run_all.sh` chạy lại toàn bộ quy trình trên lưới tham số mặc định. Lưới này không chứa đủ các giá trị đã chốt và lệnh sẽ ghi đè `models/final/`, nên cần sao lưu thư mục này trước. Có thể chạy thử với `bash run_all.sh --smoke`; chế độ này ghi vào thư mục tạm.

# PHỤ LỤC D. KẾT QUẢ THỰC NGHIỆM BỔ SUNG

Phần này bổ sung các chỉ số chưa nêu ở Chương 4. @bang-phu-phan-loai và @bang-phu-hoi-quy ghi các chỉ số phụ trên tập validation.

Bảng: Chỉ số phụ trên tập validation của các mô hình phân loại {#bang-phu-phan-loai cot=24,14,15,15,14,18}
| Mô hình | Accuracy | ROC-AUC | PR-AUC | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| Xác suất hủy | 0,8255 | 0,8923 | 0,7660 | 0,1222 | 0,3786 |
| Thời điểm hủy | 0,7464 | – | – | – | 0,6507 |
| Cây luật rủi ro | 0,7963 | 0,8300 | 0,6116 | 0,1418 | 0,4310 |
| Đánh giá khẩn | 0,9424 | 0,9746 | 0,8698 | 0,0414 | 0,1395 |
| Cảm xúc | 0,8286 | – | – | – | 0,4230 |

Bảng: Chỉ số sai số bổ sung trên tập validation của các mô hình hồi quy {#bang-phu-hoi-quy cot=26,14,13,16,17,14}
| Mô hình | RMSE | R² | Trung vị sai số | Sai số lớn nhất | Bias |
|---|---:|---:|---:|---:|---:|
| Phòng 7 ngày | 8,1772 | 0,9696 | 5,2670 | 27,9411 | −0,8916 |
| Phòng 14 ngày | 10,2831 | 0,9520 | 6,4769 | 30,5633 | −0,8757 |
| Phòng 30 ngày | 16,6906 | 0,8735 | 9,7369 | 52,3120 | −1,7115 |
| Số sao | 0,6359 | 0,7114 | 0,4023 | 3,6590 | 0,0220 |

@bang-top-dac-trung liệt kê các đặc trưng có độ quan trọng hoặc hệ số lớn nhất của từng mô hình.

Bảng: Ba đặc trưng quan trọng nhất hoặc từ có hệ số lớn nhất {#bang-top-dac-trung cot=22,20,58}
| Mô hình | Căn cứ | Ba đặc trưng / từ nổi bật nhất |
|---|---|---|
| Xác suất hủy | Độ quan trọng | `lead_time` (0,1625), `country_PRT` (0,1026), `adr` (0,0835) |
| Thời điểm hủy | Độ quan trọng | `lead_time` (0,5224), `adr` (0,0684), `total_nights` (0,0562) |
| Cây luật rủi ro | Độ quan trọng | `country_PRT` (0,2451), `total_of_special_requests` (0,2107), `lead_time` (0,1805) |
| Phòng 7 / 14 / 30 ngày | Hệ số chuẩn hóa | `log_otb` (12,66 / 15,16 / 13,98), `otb_k` (12,18 / 10,09 / 8,89), `otb_(k+7)` (11,42 / 9,55 / 8,64) |
| Đánh giá khẩn | Hệ số (dương / âm) | Dương: “not” (6,61), “dirty” (6,38), “rude” (5,84); Âm: “great” (−8,80), “comfortable” (−6,40), “excellent” (−5,98) |
| Cảm xúc | Hệ số theo lớp | Tích cực: “great” (3,77), “excellent” (3,48), “perfect” (3,00); Tiêu cực: “not stay” (3,59), “better” (3,02), “dirty” (2,85); Trung lập: “average” (4,63), “however” (2,76), “but” (2,50) |
| Số sao | Hệ số (tăng / giảm) | Tăng: “not disappointed” (2,03), “minor” (1,67), “excellent” (1,58); Giảm: “refund” (−2,79), “worst” (−2,61), “not recommend” (−2,56) |

@bang-thoi-gian-epoch ghi thời gian train, số epoch và cấu trúc của 9 mô hình.

Bảng: Thời gian train, số epoch và cấu trúc của 9 mô hình {#bang-thoi-gian-epoch cot=24,18,16,18,24}
| Mô hình | Thuật toán | Thời gian train | Epoch chạy / tối đa | Cấu trúc / hội tụ |
|---|---|---:|---:|---|
| Xác suất hủy | Random Forest | 130,00 s | – | 100 cây, sâu 55, 366.624 lá |
| Thời điểm hủy | Random Forest | 11,89 s | – | 100 cây, sâu 12, 65.828 lá |
| Cây luật rủi ro | Decision Tree | 3,93 s | – | 1 cây, sâu 6, 47 lá, 93 nút |
| Phòng 7 / 14 / 30 ngày | Ridge | 0,14 / 0,23 / 0,10 s | 166 / 170 / 66 trên 1.000 | Hội tụ (tốt nhất: 161 / 165 / 61) |
| Đánh giá khẩn | Logistic | 47,67 s | 103 / 200 | Hội tụ (tốt nhất: 63) |
| Cảm xúc | Softmax | 221,85 s | 84 / 200 | Hội tụ (tốt nhất: 54) |
| Số sao | Lasso | 59,62 s | 37 / 200 | Hội tụ (tốt nhất: 32) |
