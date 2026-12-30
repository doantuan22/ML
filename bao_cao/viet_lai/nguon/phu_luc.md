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

Mã nguồn tách riêng giao diện (`app/`), mô-đun thuật toán (`src/`), mô hình (`models/`) và kiểm thử (`tests/`). Cây thư mục rút gọn và @bang-vai-tro tóm tắt các thành phần chính.

```
.
├── app/               (hotel_app.py, train_ui.py, ui_common.py)
├── bao_cao/           (tài liệu báo cáo và công cụ dựng Word)
├── data/raw/          (hotel_bookings.csv; file đánh giá ngoài Git)
├── docs/              (tài liệu EDA, tiền xử lý, nhật ký train, validation)
├── models/            (final/, runs/, logs/ cho 9 tác vụ)
├── reports/figures/   (biểu đồ EDA)
├── src/               (lexicon/, log_run/, các mô-đun xử lý và mô hình)
├── tests/             (test_no_leakage.py)
├── requirements.txt
└── run_all.sh
```

Bảng: Vai trò của các thành phần chính trong mã nguồn {#bang-vai-tro cot=34,66}
| Thành phần | Vai trò |
|---|---|
| `app/` (`hotel_app.py`, `train_ui.py`, `ui_common.py`) | Giao diện vận hành 6 màn hình và giao diện train/validation/chốt mô hình bằng Tkinter. |
| `src/` (dữ liệu: `config.py`, `clean.py`, `labels.py`, `features.py`, `nightly.py`, `tasks.py`) | Tham số và ngưỡng; làm sạch, gán nhãn, chia 70/15/15; tạo đặc trưng trên train; dựng bảng theo đêm. |
| `src/` (huấn luyện: `train_*.py`, `fit.py`, `runs.py`, `do_cau_hinh.py`) | Tự cài đặt 6 thuật toán và baseline bằng NumPy; giao diện dòng lệnh, dò cấu hình, lưu từng lần chạy. |
| `src/` (đánh giá: `validate.py`, `finalize.py`, `calibrate.py`, `metrics.py`, `actions.py`, `interpret.py`, `test.py`) | Chấm validation, hiệu chỉnh xác suất, chọn ngưỡng và biên, gán hành động lá cây, diễn giải, chạy tập test. |
| `src/` (tiện ích: `eda_*.py`, `revenue.py`, `make_demo.py`, `report_utils.py`, `lexicon/`, `log_run/`) | Thống kê EDA; tính tiền mất và đơn nhận thêm; tạo dữ liệu mẫu; từ điển Hu & Liu và ghi nhật ký. |
| `models/` (`final/`, `runs/`, `logs/`) | Lưu mô hình chốt, hồ sơ các lần chạy và nhật ký chi tiết. |
| `tests/`, `run_all.sh`, `requirements.txt`, `docs/` | Kiểm thử chống rò rỉ (`test_no_leakage.py`), kịch bản chạy toàn bộ, thư viện ghim phiên bản, tài liệu. |

# PHỤ LỤC B. LINK GITHUB

Kho mã nguồn của dự án được lưu trữ tại: https://github.com/doantuan22/ML

Kho lưu trữ gồm mã nguồn (`app/`, `src/`, `tests/`), kịch bản `run_all.sh`, `requirements.txt`, các mô hình và nhật ký trong `models/`, tài liệu `docs/` và `data/raw/hotel_bookings.csv`. Tệp `tripadvisor_hotel_reviews.csv` (~127 MB, vượt giới hạn 100 MB của GitHub) không có trên Git và cần đặt vào `data/raw/` trước khi chạy quy trình làm sạch.

# PHỤ LỤC C. HƯỚNG DẪN CÀI ĐẶT VÀ THỰC THI

Hệ thống dùng Python 3.14; các tệp `.pkl` yêu cầu đúng phiên bản thư viện trong `requirements.txt` (như `scikit-learn==1.10.0`).

**Bước 1. Tải mã nguồn:** Chạy `git clone https://github.com/doantuan22/ML.git` và `cd ML`.

**Bước 2. Tạo môi trường Python 3.14 và cài thư viện** (Linux/macOS thay dòng kích hoạt bằng `source .venv/bin/activate`):

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

**Bước 3. Đặt dữ liệu vào `data/raw/`:** Kiểm tra `hotel_bookings.csv` (có sẵn trên Git) và chép thêm `tripadvisor_hotel_reviews.csv` vào `data/raw/`.

**Bước 4. Làm sạch dữ liệu, chia tập và kiểm thử:** Chạy `python -m src.clean` và `python -m pytest -q tests` (tạo EDA tùy chọn bằng `python -m src.eda_booking` và `python -m src.eda_reviews`).

**Bước 5. Chạy ứng dụng và giao diện huấn luyện:** Chạy `python app/hotel_app.py` (nạp `models/final/` và `data/demo/`, tạo mẫu bằng `python -m src.make_demo`) và `python app/train_ui.py` (không có nút chạy test).

**Bước 6. Chạy lại toàn bộ và tái tạo cấu hình chốt:** Dùng Git Bash/WSL chạy `bash run_all.sh` (hoặc `--smoke` ghi vào `HOTEL_ML_MODEL_DIR`; không chạy `src.test`). Vì lưới `src/config.py` chưa gồm một số tham số chốt (`criterion=entropy`, `max_features=0.33`, `voting=soft`, `max_depth=12`, `batch_size=128`, `alpha=0.05/0.3`, `max_features=20000`, `learning_rate=0.5`), `run_all.sh` sinh cấu hình khác mô hình chốt. Để train lại đúng cấu hình (`docs/train_29122026.md` mục 5.2), truyền trực tiếp tham số từ `models/final/*.json` (xem cờ bằng `--help`), rồi chạy `validate` và `finalize --best` (ví dụ `du_bao_phong_k7`):

```
bash run_all.sh                      # chạy thử: bash run_all.sh --smoke
python -m src.train_ridge --task du_bao_phong_k7 --learning_rate 0.01 --lr_schedule constant --power_t 0.5 --epochs 1000 --batch_size 128 --momentum 0.5 --early_stopping False --validation_fraction 0.1 --n_iter_no_change 5 --tol 1e-06 --fit_intercept True --shuffle True --random_state 42 --alpha 0.05
python -m src.validate --task du_bao_phong_k7
python -m src.finalize --best --task du_bao_phong_k7
```

# PHỤ LỤC D. KẾT QUẢ THỰC NGHIỆM BỔ SUNG

Các bảng dưới đây trích từ `models/final/*.json` và `models/runs/**`, bổ sung cho các bảng đã có ở Chương 4. @bang-phu-phan-loai và @bang-phu-hoi-quy ghi các chỉ số phụ trên tập validation.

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

@bang-top-dac-trung tổng hợp ba đặc trưng quan trọng nhất hoặc từ có hệ số lớn nhất của 9 mô hình.

Bảng: Ba đặc trưng quan trọng nhất hoặc từ có hệ số lớn nhất {#bang-top-dac-trung cot=22,20,58}
| Mô hình | Căn cứ | Ba đặc trưng / từ nổi bật nhất |
|---|---|---|
| Xác suất hủy | Độ quan trọng | `lead_time` (0,1625), `country_PRT` (0,1026), `adr` (0,0835) |
| Thời điểm hủy | Độ quan trọng | `lead_time` (0,5224), `adr` (0,0684), `total_nights` (0,0562) |
| Cây luật rủi ro | Độ quan trọng | `country_PRT` (0,2451), `total_of_special_requests` (0,2107), `lead_time` (0,1805) |
| Phòng 7 / 14 / 30 ngày | Hệ số chuẩn hóa | `log_otb` (12,6594 / 15,1641 / 13,9823), `otb_k` (12,1819 / 10,0857 / 8,8944), `otb_(k+7)` (11,4233 / 9,5509 / 8,6353) |
| Đánh giá khẩn | Hệ số (dương / âm) | Dương: `"not"` (6,61), `"dirty"` (6,38), `"rude"` (5,84); Âm: `"great"` (−8,80), `"comfortable"` (−6,40), `"excellent"` (−5,98) |
| Cảm xúc | Hệ số theo lớp | Tích cực: `"great"` (3,77), `"excellent"` (3,48), `"perfect"` (3,00); Tiêu cực: `"not stay"` (3,59), `"better"` (3,02), `"dirty"` (2,85); Trung lập: `"average"` (4,63), `"however"` (2,76), `"but"` (2,50) |
| Số sao | Hệ số (tăng / giảm) | Tăng: `"not disappointed"` (2,03), `"minor"` (1,67), `"excellent"` (1,58); Giảm: `"refund"` (−2,79), `"worst"` (−2,61), `"not recommend"` (−2,56) |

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
