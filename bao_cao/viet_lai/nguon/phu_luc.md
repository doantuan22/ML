# TÀI LIỆU THAM KHẢO

[1] N. Antonio, A. de Almeida và L. Nunes, “Hotel booking demand datasets,” Data in Brief, tập 22, tr. 41 đến 49, 2019. [Trực tuyến]. Truy cập tại: https://www.sciencedirect.com/science/article/pii/S2352340918315191.

[2] Kaggle, “Hotel Booking Demand,” không rõ năm. [Trực tuyến]. Truy cập tại: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand.

[3] M. Hu và B. Liu, “Mining and summarizing customer reviews,” Proceedings of the tenth ACM SIGKDD international conference on Knowledge discovery and data mining, tr. 168 đến 177, ACM, 2004, doi: 10.1145/1014052.1014073.

[4] B. Liu, M. Hu và J. Cheng, “Opinion observer: analyzing and comparing opinions on the web,” Proceedings of the 14th international conference on World Wide Web - WWW ’05, tr. 342 đến 351, ACM Press, 2005, doi: 10.1145/1060745.1060797.

[5] Kaggle, “Hotel Reviews” (joebeachcapital). [Trực tuyến]. Truy cập tại: https://www.kaggle.com/datasets/joebeachcapital/hotel-reviews. Dữ liệu gốc của Jiwei Li và cộng sự: https://www.cs.cmu.edu/~jiweil/html/hotel-review.html.

[6] R. Tibshirani, “Regression Shrinkage and Selection via the Lasso,” Journal of the Royal Statistical Society: Series B (Methodological), tập 58, số 1, tr. 267 đến 288, 1996.

[7] T. Hastie, R. Tibshirani và J. Friedman, “The Elements of Statistical Learning: Data Mining, Inference, and Prediction,” ấn bản lần 2, Springer, 2009.

[8] L. Breiman, J. Friedman, R. Olshen và C. Stone, “Classification and Regression Trees,” Wadsworth, 1984.

[9] L. Breiman, “Random Forests,” Machine Learning, tập 45, số 1, tr. 5 đến 32, Springer Science and Business Media LLC, 2001, doi: 10.1023/a:1010933404324.

# PHỤ LỤC A. SOURCE CODE

Cây thư mục dưới đây trình bày các thành phần chính của dự án. @bang-vai-tro mô tả nhiệm vụ của các mô-đun từ khâu chuẩn bị dữ liệu đến khi ứng dụng trả kết quả.

```
ML/
├── app/               Ứng dụng khách sạn và giao diện huấn luyện
├── bao_cao/           Báo cáo và tài liệu biên soạn
├── data/raw/          Dữ liệu đầu vào
├── docs/              Khảo sát, tiền xử lý và kết quả validation
├── models/
│   ├── final/         Tệp .pkl và .json của từng task
│   ├── runs/          Kết quả từng lần huấn luyện
│   └── logs/          Nhật ký thực nghiệm
├── reports/figures/   Biểu đồ khảo sát dữ liệu
├── src/               Xử lý dữ liệu, huấn luyện và dự đoán
├── tests/             Kiểm thử chức năng và rò rỉ dữ liệu
├── README.md          Mô tả hệ thống và cách chạy
├── requirements.txt   Phiên bản thư viện
└── run_all.sh         Chạy quy trình thực nghiệm bằng Bash
```

Bảng: Vai trò của các thành phần chính trong mã nguồn {#bang-vai-tro cot=7,9}
| Thành phần | Vai trò |
|---|---|
| `app/hotel_app.py`, `app/trang_*.py` | Hiển thị hai chức năng dự đoán hủy phòng và phân tích đánh giá, cùng trang thông tin mô hình |
| `app/mo_hinh.py` | Nạp mô hình và thông tin cấu hình từ `models/final/` |
| `app/train_ui.py` | Cung cấp giao diện cấu hình, huấn luyện, đánh giá và chốt mô hình |
| `src/config.py`, `src/tasks.py` | Khai báo đường dẫn, lưới tham số, nhãn và chỉ số chính của từng task |
| `src/clean.py`, `src/labels.py` | Làm sạch dữ liệu, tạo nhãn và chia tập |
| `src/features.py` | Biến đổi đặc trưng đơn đặt phòng và văn bản đánh giá |
| `src/train_*.py`, `src/fit.py` | Cài đặt thuật toán và huấn luyện pipeline cho từng task |
| `src/runs.py`, `src/log_run/` | Quản lý kết quả và ghi nhật ký từng lần huấn luyện |
| `src/validate.py`, `src/metrics.py` | Tính chỉ số trên tập validation |
| `src/finalize.py`, `src/calibrate.py` | Hiệu chỉnh xác suất, chọn ngưỡng và lưu mô hình theo yêu cầu của từng task |
| `src/huy_phong.py` | Kết hợp xác suất hủy và thời điểm hủy để ước tính tiền nguy cơ mất và đề xuất hành động |
| `src/danh_gia.py` | Đối chiếu số sao, cảm xúc và cờ khẩn để phát hiện kết quả mâu thuẫn |

# PHỤ LỤC B. LINK GITHUB

Mã nguồn của dự án: https://github.com/doantuan22/ML

# PHỤ LỤC C. HƯỚNG DẪN CÀI ĐẶT VÀ THỰC THI

**Bước 1.** Mở Command Prompt trên Windows có cài Git và Python 3.14. Tải mã nguồn, tạo môi trường ảo và cài đúng phiên bản thư viện trong `requirements.txt` để nạp các tệp `.pkl`.

```
git clone https://github.com/doantuan22/ML.git
cd ML
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

**Bước 2.** Chuẩn bị dữ liệu cho bước 3 và bước 5. Kho mã đã có `data/raw/hotel_bookings.csv`. Chép tệp `tripadvisor_hotel_reviews.csv` vào `data/raw/`. Tệp này gồm hai cột `Review` và `Rating`, chứa 150.000 đánh giá lấy mẫu phân tầng theo `Rating` từ bộ Hotel Reviews [5].

**Bước 3.** Làm sạch dữ liệu, chia tập và lưu kết quả vào `data/processed/`. Chạy kiểm thử rồi tạo dữ liệu minh họa trong `data/demo/`.

```
python -m src.clean
python -m pytest -q tests
python -m src.make_demo
```

Tệp `upcoming_bookings.csv` chứa các đơn mô phỏng với ngày tham chiếu ghi trong `demo_today.txt`. Tệp `reviews_batch.csv` chỉ chứa nội dung đánh giá.

**Bước 4.** Chạy lệnh thứ nhất để mở ứng dụng khách sạn hoặc lệnh thứ hai để mở giao diện huấn luyện. Ứng dụng nạp trực tiếp các tệp trong `models/final/`.

```
python app/hotel_app.py
python app/train_ui.py
```

**Bước 5 (tùy chọn).** Huấn luyện lại Logistic Regression cho Task 5 (Cần phản hồi gấp) theo trường `params` trong `models/final/review_khan__logistic.json`. Sao lưu `models/final/` trước khi chốt vì lệnh `src.finalize` ghi đè các tệp cùng tên.

```
python -m src.train_logistic --task review_khan ^
    --max_features 20000 --min_df 3 --ngram_max 2 --sublinear_tf True ^
    --them_khen_che False --them_phu_dinh False --them_do_dai False ^
    --learning_rate 0.5 --lr_schedule adaptive --power_t 0.5 ^
    --epochs 200 --batch_size 256 --momentum 0.9 ^
    --early_stopping False --validation_fraction 0.1 ^
    --n_iter_no_change 5 --tol 0.0001 --fit_intercept True ^
    --shuffle True --random_state 42 --alpha 0.00001 ^
    --l1_ratio 0.0 --class_weight None
```

Trên dòng kết quả bắt đầu bằng `review_khan`, sao chép chuỗi đứng ngay sau tên task. Thay `RUN_ID` trong cả hai lệnh dưới đây bằng chuỗi đó để đánh giá trên tập validation rồi chốt đúng kết quả vừa huấn luyện.

```
python -m src.validate --task review_khan --run RUN_ID
python -m src.finalize --task review_khan --run RUN_ID
```

Trong Bash, lệnh `bash run_all.sh` chạy khảo sát dữ liệu, làm sạch, chia tập, kiểm thử, huấn luyện theo lưới, đánh giá trên tập validation, chốt kết quả và tạo dữ liệu minh họa. Lệnh có thể ghi đè các tệp trong `models/final/`. Lưới mặc định không chứa toàn bộ cấu hình đã chốt. Chẳng hạn, learning rate 0,5 của Task 5 nằm ngoài lưới của Logistic Regression.

Sau bước 3, có thể chạy `bash run_all.sh --smoke` trên dữ liệu rút gọn. Chế độ này bỏ qua khảo sát, làm sạch, kiểm thử và tạo dữ liệu minh họa. Nếu chưa đặt biến `HOTEL_ML_MODEL_DIR`, chương trình ghi mô hình vào thư mục tạm.

# PHỤ LỤC D. KẾT QUẢ THỰC NGHIỆM BỔ SUNG

@bang-phu-phan-loai trình bày Brier và log loss trên tập validation. Khi so sánh các dự đoán trên cùng một task, giá trị thấp hơn biểu thị sai số nhỏ hơn. Hệ thống chỉ tính Brier cho phân loại nhị phân.

Bảng: Chất lượng xác suất dự đoán trên tập validation {#bang-phu-phan-loai cot=6,4,3,3}
| Task | Xác suất | Brier | Log loss |
|---|---|---:|---:|
| Task 1. Có hủy không | Thô | 0,1222 | 0,3786 |
| Task 1. Có hủy không | Đã hiệu chỉnh | 0,1156 | 0,3605 |
| Task 2. Thời điểm hủy | Thô | Không tính | 0,6507 |
| Task 2. Thời điểm hủy | Đã hiệu chỉnh | Không tính | 0,6157 |
| Task 4. Cảm xúc | Thô | Không tính | 0,4230 |
| Task 5. Cần phản hồi gấp | Thô | 0,0269 | 0,0916 |

Log loss giảm sau hiệu chỉnh ở cả Task 1 và Task 2. Kết quả này được đo trên chính tập validation dùng để học phép hiệu chỉnh. Với Task 3 (Số sao), đầu ra là giá trị liên tục. Trung vị sai số tuyệt đối trên tập validation là 0,4023 sao.

@bang-top-dac-trung trình bày độ quan trọng của đặc trưng trong Random Forest và hệ số của từ hoặc cụm từ trong ba mô hình xử lý văn bản. Với Softmax Regression, mỗi lớp cảm xúc có một bộ hệ số riêng.

Bảng: Đặc trưng nổi bật theo từng task {#bang-top-dac-trung cot=2,4,10}
| Task | Căn cứ | Đặc trưng và giá trị |
|---|---|---|
| 1 | Độ quan trọng | `lead_time` (0,1625), quốc gia PRT (0,1026), `adr` (0,0835) |
| 2 | Độ quan trọng | `lead_time` (0,5224), `adr` (0,0684), `total_nights` (0,0562) |
| 3 | Hệ số dương | “not disappointed” (2,03), “minor” (1,67), “excellent” (1,58) |
| 3 | Hệ số âm | “refund” (−2,79), “worst” (−2,61), “not recommend” (−2,56) |
| 4 | Tiêu cực | “not stay” (3,59), “better” (3,02), “dirty” (2,85) |
| 4 | Trung lập | “average” (4,63), “however” (2,76), “but” (2,50) |
| 4 | Tích cực | “great” (3,77), “excellent” (3,48), “perfect” (3,00) |
| 5 | Hệ số dương | “dirty” (7,06), “worst” (6,32), “rude” (6,01) |
| 5 | Hệ số âm | “great” (−8,10), “nice” (−5,74), “comfortable” (−5,02) |

@bang-thoi-gian-epoch ghi thời gian train và cấu trúc ứng với từng task. Task 3 chạy trên một máy Windows 11 khác với bốn task còn lại.

Bảng: Thời gian train, số epoch và cấu trúc theo task {#bang-thoi-gian-epoch cot=10,25,15,18,32}
| Task | Mô hình | Thời gian train | Epoch chạy / tối đa | Cấu trúc |
|---|---|---:|---:|---|
| 1 | Random Forest | 130 s | Không áp dụng | 144 đặc trưng, 100 cây, 366.624 lá |
| 2 | Random Forest | 12 s | Không áp dụng | 69 đặc trưng, 100 cây, 65.828 lá |
| 3 | Lasso Regression | 60 s | 37 / 200 | 10.004 đặc trưng, phạt L1 |
| 4 | Softmax Regression | 222 s | 84 / 200 | 20.007 đặc trưng, 3 lớp, phạt L2 |
| 5 | Logistic Regression | 97 s | 104 / 200 | 20.000 đặc trưng, 2 lớp, phạt L2 |

Cây sâu nhất của Task 1 có độ sâu 55. Task 2 giới hạn độ sâu ở 12. Với Task 3, Task 4 và Task 5, hàm mục tiêu đạt giá trị thấp nhất lần lượt tại epoch 32, 54 và 69. Cả ba lần huấn luyện đều giữ trọng số ở epoch cuối.
