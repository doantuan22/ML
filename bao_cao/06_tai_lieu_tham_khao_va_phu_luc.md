# Tài liệu tham khảo và phụ lục

## Tài liệu tham khảo

### Dữ liệu

1. Hotel Booking Demand, Kaggle `jessemostipak/hotel-booking-demand`. Tệp `data/raw/hotel_bookings.csv`: 119.390 dòng × 32 cột, hai khách sạn City Hotel và Resort Hotel, ngày đến từ 1/7/2015 đến 31/8/2017.
2. TripAdvisor Hotel Reviews, Kaggle `andrewmvd/trip-advisor-hotel-reviews`. Tệp `data/raw/tripadvisor_hotel_reviews.csv`: 20.491 review tiếng Anh × 2 cột (`Review`, `Rating` từ 1 đến 5).

### Từ điển cảm xúc

Từ điển Hu & Liu lưu tại `src/lexicon/positive.txt` (2.006 từ khen) và `src/lexicon/negative.txt` (4.783 từ chê). Đầu hai tệp ghi hai bài báo sau và địa chỉ phân phối từ điển:

1. Minqing Hu and Bing Liu. "Mining and Summarizing Customer Reviews." Proceedings of the ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD-2004), Aug 22-25, 2004, Seattle, Washington, USA.
2. Bing Liu, Minqing Hu and Junsheng Cheng. "Opinion Observer: Analyzing and Comparing Opinions on the Web." Proceedings of the 14th International World Wide Web conference (WWW-2005), May 10-14, 2005, Chiba, Japan.
3. Nguồn phân phối từ điển: http://www.cs.uic.edu/~liub/FBS/sentiment-analysis.html

### Thư viện và phiên bản

Theo `requirements.txt` (Python 3.14; các phiên bản được ghim vì tệp `.pkl` chỉ nạp được với cùng phiên bản scikit-learn):

| Thư viện | Phiên bản |
|---|---|
| `pandas` | 3.1.2 |
| `numpy` | 2.5.5 |
| `scikit-learn` | 1.10.0 |
| `scipy` | 1.18.1 |
| `matplotlib` | 3.11.2 |
| `joblib` | 1.6.0 |
| `pyarrow` | 26.0.1 |
| `kaggle` | 2.2.5 |
| `pytest` | 9.2.0 |
| `pillow` | 13.0.0 |

Giao diện desktop dùng Tkinter (thư viện chuẩn của Python).

### Tài liệu bài giảng môn học

Các docstring trong mã nguồn nhắc tới các buổi học sau (buổi 2, 3, 4, 6, 7, 8, 12):

| Buổi | Nội dung được nhắc | Tệp nhắc tới |
|---|---|---|
| Buổi 2 | Quy tắc ngoại lệ theo tứ phân vị IQR | `src/features.py` (`IQRClipper`) |
| Buổi 3 | PCA (chuẩn hóa, ma trận hiệp phương sai, trị riêng và vector riêng, chiếu dữ liệu) | `src/train_pca.py` |
| Buổi 4 | Linear Regression (cơ sở cho Ridge và Lasso) | `src/train_ridge.py`, `src/train_lasso.py` |
| Buổi 6 | Ridge thay bước 3–4; Lasso thay bước 3–5 | `src/train_ridge.py`, `src/train_lasso.py` |
| Buổi 7 | Phân loại 2 lớp, Logistic Regression | `src/train_logistic.py` |
| Buổi 8 | Logistic Regression (bước 6: early stopping trên holdout); Softmax Regression | `src/train_logistic.py`, `src/train_softmax.py` |
| Buổi 12 | Decision Tree | `src/train_decision_tree.py` |

---

## Phụ lục A. Source code

### Cây thư mục

```text
.
├── app/
│   ├── hotel_app.py
│   ├── train_ui.py
│   └── ui_common.py
├── backup/
├── bao_cao/
├── data/
│   └── raw/
│       ├── hotel_bookings.csv
│       └── tripadvisor_hotel_reviews.csv
├── docs/
│   ├── eda_summary.md
│   ├── ghi_chu_bao_cao.md
│   ├── ly_do_chon_mo_hinh.md
│   ├── tien_xu_ly.md
│   └── train_12262026.md
├── models/
│   ├── final/            (11 mô hình .pkl và 11 tệp .json đi kèm)
│   ├── logs/
│   └── runs/
├── reports/
│   └── figures/          (9 hình .png của EDA)
├── src/
│   ├── __init__.py
│   ├── actions.py
│   ├── clean.py
│   ├── config.py
│   ├── eda_booking.py
│   ├── eda_reviews.py
│   ├── features.py
│   ├── finalize.py
│   ├── fit.py
│   ├── interpret.py
│   ├── labels.py
│   ├── lexicon/
│   │   ├── negative.txt
│   │   └── positive.txt
│   ├── make_demo.py
│   ├── metrics.py
│   ├── nightly.py
│   ├── report_utils.py
│   ├── revenue.py
│   ├── run_log.py
│   ├── runs.py
│   ├── tasks.py
│   ├── test.py
│   ├── train_decision_tree.py
│   ├── train_dummy.py
│   ├── train_lasso.py
│   ├── train_logistic.py
│   ├── train_pca.py
│   ├── train_random_forest.py
│   ├── train_ridge.py
│   ├── train_softmax.py
│   └── validate.py
├── tests/
│   └── test_no_leakage.py
├── .gitignore
├── README.md
├── requirements.txt
└── run_all.sh
```

### Vai trò từng tệp trong `src/`

| Tệp | Vai trò |
|---|---|
| `src/__init__.py` | Cấu hình in tiếng Việt khi đầu ra bị chuyển hướng trên Windows (cp1252). |
| `src/actions.py` | Bảng lá → hành động của `luat_rui_ro_huy`: thống kê từng lá rồi áp quy tắc cố định `LEAF_ACTION_RULES`. |
| `src/clean.py` | Làm sạch theo quy tắc và chia cứng train/validation/test; ghi `data/processed/bookings_clean` và `reviews_clean` (mỗi bảng `.parquet` và `.csv`). |
| `src/config.py` | Cấu hình chung: đường dẫn, cột, ngưỡng, lưới siêu tham số, bảng lá → hành động. |
| `src/eda_booking.py` | EDA bộ Hotel Booking Demand; ghi phần `booking` trong `docs/eda_summary.md` và hình `booking_*.png`. |
| `src/eda_reviews.py` | EDA bộ TripAdvisor Hotel Reviews; ghi phần `reviews` trong `docs/eda_summary.md` và hình `reviews_*.png`. |
| `src/features.py` | Biến đổi học thống kê đặt trong Pipeline, chỉ fit trên train (`IQRClipper`, `TextFeatures`, `ClipRegressor`, `ColumnSigner`, ...). |
| `src/finalize.py` | Chốt run thành mô hình cuối `models/final/<bài>__<tên>.pkl`; với mô hình chính hiệu chỉnh xác suất và ngưỡng trên validation. |
| `src/fit.py` | Fit một mô hình trên train, ghi thông số đầu ra và chỉ số train, lưu thành run. |
| `src/interpret.py` | Diễn giải mô hình ra markdown: hệ số, odds ratio, từ đặc trưng, luật cây, top từ của PCA. |
| `src/labels.py` | Tạo nhãn bằng quy tắc cố định (`cancel_timing`, `urgent`, `sentiment`). |
| `src/make_demo.py` | Tạo tệp demo cho ứng dụng: `data/demo/upcoming_bookings.csv`, `data/demo/demo_today.txt`, `data/demo/reviews_batch.csv`. |
| `src/metrics.py` | Chỉ số đánh giá dùng chung cho validation và test. |
| `src/nightly.py` | Bảng theo đêm cho `du_bao_phong`: mỗi dòng là một cặp (khách sạn, đêm), dựng từ dữ liệu chưa bỏ trùng. |
| `src/report_utils.py` | Tiện ích ghi báo cáo: bảng markdown, ghi từng phần vào `eda_summary.md`, lưu biểu đồ. |
| `src/revenue.py` | Tầng doanh thu và overbooking; dùng chung cho ứng dụng và báo cáo. |
| `src/run_log.py` | Nhật ký chi tiết của mỗi lần train, validation, chốt, test. |
| `src/runs.py` | Lưu trữ mô hình: mỗi lần train là một run trong `models/runs/<bài>/`; mô hình đã chốt ở `models/final/`; dòng lệnh chung của các tệp train. |
| `src/tasks.py` | Định nghĩa các bài toán: dữ liệu X, y của từng tập, nhãn, chỉ số chính, thuật toán, Pipeline; `TASKS` có 11 khóa ứng với 11 bài. |
| `src/test.py` | Chạy một lần các mô hình đã chốt trên tập test: chỉ số, biểu đồ, diễn giải, đánh giá cả chuỗi; có `--force`. |
| `src/train_decision_tree.py` | Decision Tree tự viết theo lý thuyết buổi 12, dùng cho `xac_suat_huy`, `thoi_diem_huy`, `luat_rui_ro_huy`. |
| `src/train_dummy.py` | Mô hình mốc phân loại và hồi quy; mốc nghiệp vụ `otb_k × tỷ lệ` cho `du_bao_phong`. |
| `src/train_lasso.py` | Lasso Regression tự viết (buổi 4 và buổi 6), dùng cho `so_sao`. |
| `src/train_logistic.py` | Logistic Regression tự viết (buổi 7–8), dùng cho `review_khan` và `luat_chu_de`. |
| `src/train_pca.py` | PCA tự viết (buổi 3), dùng cho `chu_de_phan_nan`. |
| `src/train_random_forest.py` | Random Forest tự viết (dùng lại `DecisionTree`), dùng cho `xac_suat_huy`, `thoi_diem_huy`. |
| `src/train_ridge.py` | Ridge Regression tự viết (buổi 4 và buổi 6), dùng cho `du_bao_phong_k7`, `du_bao_phong_k14`, `du_bao_phong_k30`. |
| `src/train_softmax.py` | Softmax Regression tự viết (buổi 8), dùng cho `cam_xuc`. |
| `src/validate.py` | Chấm các run đã train trên validation, ghi điểm vào run và tổng hợp `docs/validation_summary.md`. |
| `src/lexicon/positive.txt` | 2.006 từ khen tiếng Anh của từ điển Hu & Liu. |
| `src/lexicon/negative.txt` | 4.783 từ chê tiếng Anh của từ điển Hu & Liu. |

### Vai trò từng tệp trong `app/` và `tests/`

| Tệp | Vai trò |
|---|---|
| `app/hotel_app.py` | Ứng dụng desktop Tkinter "Hỗ trợ vận hành khách sạn" (Chức năng 1 và Chức năng 2), dùng các mô hình chính đã chốt trong `models/final/`. |
| `app/train_ui.py` | Giao diện desktop Tkinter để train, chấm validation và chốt mô hình; không có nút chạy tập test. |
| `app/ui_common.py` | Hàm dùng chung cho hai giao diện: bảng Treeview, đổi markdown thành chữ thường, bật DPI cho Windows. |
| `tests/test_no_leakage.py` | Bộ kiểm tra chống rò rỉ (cột rò rỉ, bỏ trùng trước khi chia, Pipeline chỉ fit trên train, chia theo thời gian, chia theo nhóm đơn giống hệt, quy tắc làm sạch, ...). |

---

## Phụ lục B. Link GitHub

Mã nguồn dự án: https://github.com/doantuan22/ML

---

## Phụ lục C. Hướng dẫn cài đặt và thực thi

### C.1. Tải mã nguồn và cài môi trường

Yêu cầu Python 3.14 (theo đầu `requirements.txt`). Hai tệp dữ liệu gốc nằm sẵn trong thư mục `data/raw/`.

```bash
git clone https://github.com/doantuan22/ML.git
cd ML
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

### C.2. Làm sạch dữ liệu, EDA và kiểm thử

```bash
python -m src.clean
python -m src.eda_booking
python -m src.eda_reviews
python -m pytest -q tests
```

- `python -m src.clean` sinh hai bảng sạch `data/processed/bookings_clean.parquet` (kèm `.csv` để xem) và `data/processed/reviews_clean.parquet` (kèm `.csv`), đồng thời xóa `data/cache/nightly.parquet` cũ nếu có. Các bước làm sạch là quy tắc cố định, chạy trước khi chia tập.
- `python -m src.eda_booking` ghi phần `booking` vào `docs/eda_summary.md` và 6 hình `booking_*.png` vào `reports/figures/`.
- `python -m src.eda_reviews` ghi phần `reviews` vào `docs/eda_summary.md` và 3 hình `reviews_*.png` vào `reports/figures/`.
- `python -m pytest -q tests` chạy bộ kiểm thử trong `tests/` (`tests/test_no_leakage.py`).

### C.3. Train, chấm validation và chốt mô hình

Có hai cách.

**Cách 1 — giao diện desktop:**

```bash
python app/train_ui.py
```

Giao diện cho chọn bài, thuật toán, chỉnh tham số rồi bấm "Train", "Train + Validation" hoặc "Chạy cả lưới + Validation"; sau đó "Chốt mô hình" hoặc "Chốt run tốt nhất của mỗi thuật toán". Giao diện không có nút chạy tập test.

**Cách 2 — dòng lệnh:**

```bash
python -m src.train_<thuật toán> --task <bài> [--grid] [--<tham số> <giá trị> ...]
python -m src.validate [--task <bài>] [--run <run_id>] [--redo]
python -m src.finalize --task <bài> --run <run_id> [--name <tên>]
python -m src.finalize --best [--task <bài>]
```

- `src/train_<thuật toán>.py` nhận `--task` (bắt buộc), `--grid` (train mọi tổ hợp của lưới trong `config.GRIDS` / `config.GRID_OVERRIDES`) và các tham số của bài cùng thuật toán đó. Xem danh sách tham số thật của từng lệnh bằng `--help`, ví dụ `python -m src.train_logistic --task review_khan --help`.
- Các tham số tiền xử lý theo bài: bảng đơn có `changeable`, `country_max_categories`, `agent_max_categories`, `iqr_k` (cho thuật toán tuyến tính) và các nhóm `them_dai_ly`, `them_lich`, `them_gia`, `them_lich_su`; văn bản có `max_features`, `min_df`, `ngram_max`, `sublinear_tf` và (với `cam_xuc`, `so_sao`) `them_khen_che`, `them_phu_dinh`, `them_do_dai`; `chu_de_phan_nan` có `max_features`, `min_df`.
- Thuật toán dùng cho từng bài (theo `src/tasks.py`):

| Bài | Thuật toán |
|---|---|
| `xac_suat_huy` | `dummy`, `random_forest` |
| `thoi_diem_huy` | `dummy`, `random_forest` |
| `luat_rui_ro_huy` | `decision_tree` |
| `du_bao_phong_k7`, `du_bao_phong_k14`, `du_bao_phong_k30` | `dummy`, `ridge` |
| `review_khan` | `dummy`, `logistic` |
| `cam_xuc` | `dummy`, `softmax` |
| `so_sao` | `dummy`, `lasso` |
| `chu_de_phan_nan` | `pca` |
| `luat_chu_de` | `dummy`, `logistic` |

Lưu ý: `src/train_logistic.py` không có tham số `--C` (`DEFAULTS` chỉ gồm `learning_rate`, `lr_schedule`, `power_t`, `epochs`, `batch_size`, `momentum`, `early_stopping`, `validation_fraction`, `n_iter_no_change`, `tol`, `fit_intercept`, `shuffle`, `random_state`, `alpha`, `l1_ratio`, `class_weight`) và `logistic` không dùng cho `xac_suat_huy`; lệnh sẽ báo lỗi lựa chọn `--task` nếu gọi `train_logistic` với `xac_suat_huy`.

Ví dụ dòng lệnh cho cấu hình đã chốt (tham số đúng theo `docs/train_12262026.md` và `models/final/*.json`):

```bash
python -m src.train_random_forest --task xac_suat_huy --n_estimators 100 --max_features 0.33 --min_samples_leaf 5 --class_weight balanced --them_dai_ly True --them_lich True
python -m src.train_random_forest --task thoi_diem_huy --n_estimators 100 --max_features 0.33 --min_samples_leaf 5 --voting soft --class_weight None
python -m src.train_decision_tree --task luat_rui_ro_huy --max_depth 4 --min_samples_leaf 200
python -m src.train_ridge --task du_bao_phong_k7 --learning_rate 0.01 --epochs 1000 --tol 1e-05 --alpha 0.03
python -m src.train_ridge --task du_bao_phong_k30 --learning_rate 0.01 --epochs 1000 --tol 1e-05 --alpha 0.1
python -m src.train_logistic --task review_khan --max_features 10000 --min_df 2 --ngram_max 2 --sublinear_tf True --learning_rate 0.5 --lr_schedule adaptive --tol 0.0001 --class_weight balanced
python -m src.train_softmax --task cam_xuc --max_features 10000 --min_df 2 --ngram_max 2 --sublinear_tf True --learning_rate 0.5 --lr_schedule adaptive --tol 0.0001 --alpha 0.0003 --class_weight balanced
python -m src.train_lasso --task so_sao --max_features 10000 --min_df 2 --ngram_max 2 --them_khen_che True --learning_rate 0.1 --lr_schedule adaptive --tol 0.0001 --alpha 3e-05
python -m src.train_pca --task chu_de_phan_nan --max_features 1000 --min_df 5 --n_components 8
python -m src.train_logistic --task luat_chu_de --learning_rate 0.5 --lr_schedule adaptive --tol 1e-05 --class_weight balanced

python -m src.validate --task xac_suat_huy
python -m src.finalize --task xac_suat_huy --run <run_id> --name random_forest
python -m src.finalize --best --task xac_suat_huy
```

- Mỗi lần train lưu một run trong `models/runs/<bài>/<run_id>.pkl` và `.json`; log ở `models/logs/<bài>/`.
- `src.validate` chấm các run chưa có điểm trên validation; `--run` chấm một run; muốn chấm lại cả các run đã có điểm validation thì dùng `--redo`; tóm tắt ghi vào `docs/validation_summary.md`.
- `src.finalize` chốt một run vào `models/final/<bài>__<tên>.pkl` (kèm `.json`); nếu bỏ `--name`, tên lấy theo thuật toán của run. Tên trùng `config.MAIN_ALGO` là mô hình chính, tên khác là mô hình đối chứng. `--best` chốt run tốt nhất của mỗi thuật toán (cho một bài nếu có `--task`, cho tất cả các bài nếu không có `--task`).

**Thứ tự phụ thuộc giữa các bài:** hai bài dưới đây phải được chốt trước khi chạy các bài phụ thuộc vào chúng:

```mermaid
flowchart LR
  X["xac_suat_huy (chốt trước)"] --> K7["du_bao_phong_k7"]
  X --> K14["du_bao_phong_k14"]
  X --> K30["du_bao_phong_k30"]
  T["chu_de_phan_nan (chốt trước)"] --> L["luat_chu_de"]
```

- `du_bao_phong_k7`, `du_bao_phong_k14`, `du_bao_phong_k30` cần mô hình `xac_suat_huy` đã chốt (để tính `exp_cancel_k` cho bảng theo đêm).
- `luat_chu_de` cần mô hình `chu_de_phan_nan` đã chốt (để lấy điểm 8 thành phần chủ đề làm đầu vào).
- Mỗi run lưu ở `models/runs/<bài>/`, bản chốt ở `models/final/`, log ở `models/logs/`.

### C.4. Tạo dữ liệu demo và chạy ứng dụng

```bash
python -m src.make_demo
python app/hotel_app.py
```

- `python -m src.make_demo` ghi vào `data/demo/`: `upcoming_bookings.csv` (đơn còn hiệu lực có đêm trong 30 ngày tới), `demo_today.txt` (ngày của bản demo) và `reviews_batch.csv` (300 review tập test, chỉ cột `Review`).
- `python app/hotel_app.py` mở ứng dụng desktop "Hỗ trợ vận hành khách sạn", dùng các mô hình chính trong `models/final/` và tệp demo trong `data/demo/`.

### C.5. Chạy toàn bộ bằng `run_all.sh`

```bash
bash run_all.sh
bash run_all.sh --smoke
```

- `bash run_all.sh`: chạy EDA hai bộ, `python -m src.clean`, `python -m pytest -q tests`, rồi train cả lưới của từng thuật toán cho từng bài theo đúng thứ tự phụ thuộc (chốt `xac_suat_huy` trước các bài `du_bao_phong_*`; chốt `chu_de_phan_nan` trước `luat_chu_de`), chấm validation và chốt run tốt nhất của mỗi thuật toán, cuối cùng chạy `python -m src.make_demo`. Kịch bản không tự chạy tập test mà in lời nhắc chạy `python -m src.test` sau khi đã chốt xong.
- `bash run_all.sh --smoke`: đặt `HOTEL_ML_SMOKE=1` và trỏ `HOTEL_ML_MODEL_DIR` sang một thư mục tạm (`mktemp -d`); bỏ qua khối EDA, `src.clean`, `pytest` và bỏ qua `make_demo`; huấn luyện trên dữ liệu rút gọn (`tasks._subsample`: 6.000 đơn, 4.000 review) và ghi kết quả mô hình vào thư mục tạm thay vì `models/`.

### C.6. Chạy tập test và các thư mục sinh ra khi chạy

`python -m src.test` là lệnh chạy tập test một lần cho các mô hình đã chốt trong `models/final/`; dùng `python -m src.test --force` để chạy lại. Kết quả của lệnh (theo docstring `src/test.py`) là `docs/results_summary.md`, `models/final/test_metrics.json` và các hình `reports/figures/test_*.png`.

| Thư mục | Nguồn sinh ra | Trong git? |
|---|---|---|
| `data/processed/` | `python -m src.clean` (`bookings_clean`, `reviews_clean` ở `.parquet` và `.csv`) | Không |
| `data/cache/` | `src/tasks.py` khi dựng bảng theo đêm (`nightly.parquet`, xóa khi chạy lại `src.clean` hoặc chốt lại mô hình chính `xac_suat_huy`) | Không |
| `data/demo/` | `python -m src.make_demo` | Không |
| `models/final/` | 11 mô hình đã chốt (`.pkl` và `.json` đi kèm) | Có sẵn trong git |

Hai tệp dữ liệu gốc trong `data/raw/` có sẵn trong git. `models/final/` có sẵn trong git; còn `data/processed/`, `data/cache/`, `data/demo/` được sinh ra khi chạy và không nằm trong git. Các run đã train nằm ở `models/runs/`, log ở `models/logs/` (đều có trong git của kho mã hiện tại).

---

## Phụ lục D. Kết quả bổ sung trên validation

Toàn bộ số trong phụ lục này được đọc trực tiếp bằng chương trình từ `models/final/*.json` (khối `val`) và `models/final/*.pkl` của 11 mô hình đã chốt. Mọi điểm là điểm trên tập **validation**; kho mã hiện không lưu kết quả trên tập test nên báo cáo chỉ trình bày điểm validation.

### D.1. Bảng chỉ số phụ đầy đủ của 11 mô hình

#### Phân loại nhị phân

| Bài | f1 (chính) | f1_macro | precision | recall | specificity | accuracy | balanced_accuracy | roc_auc | pr_auc | brier | log_loss | positive_rate | predicted_positive_rate | threshold | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `xac_suat_huy` | 0,7029 | 0,7880 | 0,6501 | 0,7650 | 0,8438 | 0,8222 | 0,8044 | 0,8904 | 0,7552 | 0,1253 | 0,3947 | 0,2750 | 0,3236 | 0,5 | 13.090 |
| `luat_rui_ro_huy` | 0,5585 | 0,7067 | 0,6289 | 0,5022 | 0,8876 | 0,7816 | 0,6949 | 0,8032 | 0,5670 | 0,1503 | 0,4572 | 0,2750 | 0,2196 | 0,5 | 13.090 |
| `review_khan` | 0,7956 | 0,8756 | 0,7101 | 0,9046 | 0,9313 | 0,9271 | 0,9179 | 0,9755 | 0,8902 | 0,0630 | 0,2338 | 0,1568 | 0,1997 | 0,5 | 3.074 |
| `luat_chu_de` | 0,5083 | 0,6787 | 0,3815 | 0,7614 | 0,7704 | 0,7690 | 0,7659 | 0,8378 | 0,5950 | 0,1598 | 0,4867 | 0,1568 | 0,3129 | 0,5 | 3.074 |

Ghi chú từ `models/final/*.json`: `xac_suat_huy` có `calibrated = true` và ngưỡng rủi ro `low = 0,3536`, `high = 0,6538`; `review_khan` có ngưỡng khẩn đã chọn `0,5211` (khác ngưỡng 0,5 dùng cho ma trận nhầm lẫn ở D.2).

#### Phân loại nhiều lớp

**`thoi_diem_huy`**

| f1_macro (chính) | f1_weighted | precision_macro | recall_macro | accuracy | balanced_accuracy | log_loss | n |
|---|---|---|---|---|---|---|---|
| 0,6923 | 0,7362 | 0,7574 | 0,6662 | 0,7539 | 0,6662 | 0,6097 | 3.600 |

| Lớp | precision | recall | f1 |
|---|---|---|---|
| `Som` | 0,7554 | 0,9652 | 0,8475 |
| `Vua` | 0,7058 | 0,4818 | 0,5727 |
| `Sat_ngay` | 0,8111 | 0,5517 | 0,6567 |

**`cam_xuc`**

| f1_macro (chính) | f1_weighted | precision_macro | recall_macro | accuracy | balanced_accuracy | log_loss | n |
|---|---|---|---|---|---|---|---|
| 0,7177 | 0,8394 | 0,6967 | 0,7563 | 0,8250 | 0,7563 | 0,5609 | 3.074 |

| Lớp | precision | recall | f1 |
|---|---|---|---|
| `Tieu_cuc` | 0,7700 | 0,8402 | 0,8036 |
| `Trung_lap` | 0,3652 | 0,5701 | 0,4452 |
| `Tich_cuc` | 0,9548 | 0,8587 | 0,9042 |

#### Hồi quy

| Bài | mae (chính) | rmse | r2 | median_ae | max_error | bias | n |
|---|---|---|---|---|---|---|---|
| `du_bao_phong_k7` | 7,5915 | 9,9515 | 0,9550 | 6,0402 | 42,6829 | -2,7107 | 362 |
| `du_bao_phong_k14` | 9,9171 | 12,6103 | 0,9278 | 8,4033 | 51,5486 | -3,2628 | 362 |
| `du_bao_phong_k30` | 14,3926 | 18,3869 | 0,8464 | 11,9662 | 67,8063 | -4,2917 | 362 |
| `so_sao` | 0,4942 | 0,6591 | 0,7142 | 0,3988 | 3,5102 | -0,0114 | 3.074 |

Ghi chú từ JSON: ba bài `du_bao_phong_*` đều có `mae_source = "val"`, với `capacity` là 225,0 phòng cho City Hotel và 184,0 phòng cho Resort Hotel (sức chứa C là phân vị 99 của `occupied_rooms` trên train).

#### PCA

| Bài | explained_variance (chính) | reconstruction_mse | n_components | n |
|---|---|---|---|---|
| `chu_de_phan_nan` | 0,0619 | 0,000856499 | 8 | 482 |

### D.2. Ma trận nhầm lẫn các bài phân loại

Các ma trận dưới đây lấy nguyên từ `val.confusion` trong `models/final/*.json` (ngưỡng 0,5 như ghi trong khóa `val.threshold`, trừ ghi chú riêng đã nêu ở D.1). Với bài nhị phân, nhãn `0` và `1` lần lượt là không hủy / hủy (`xac_suat_huy`, `luat_rui_ro_huy`) và không khẩn / khẩn (`review_khan`, `luat_chu_de`).

**`xac_suat_huy`** (hàng = thật, cột = đoán; n = 13.090)

| | đoán không hủy | đoán hủy |
|---|---|---|
| thật không hủy | 8.008 | 1.482 |
| thật hủy | 846 | 2.754 |

**`luat_rui_ro_huy`** (hàng = thật, cột = đoán; n = 13.090)

| | đoán không hủy | đoán hủy |
|---|---|---|
| thật không hủy | 8.423 | 1.067 |
| thật hủy | 1.792 | 1.808 |

**`review_khan`** (hàng = thật, cột = đoán; n = 3.074)

| | đoán không khẩn | đoán khẩn |
|---|---|---|
| thật không khẩn | 2.414 | 178 |
| thật khẩn | 46 | 436 |

**`luat_chu_de`** (hàng = thật, cột = đoán; n = 3.074)

| | đoán không khẩn | đoán khẩn |
|---|---|---|
| thật không khẩn | 1.997 | 595 |
| thật khẩn | 115 | 367 |

**`thoi_diem_huy`** (hàng = thật, cột = đoán; n = 3.600)

| | đoán `Som` | đoán `Vua` | đoán `Sat_ngay` |
|---|---|---|---|
| thật `Som` | 1.856 | 49 | 18 |
| thật `Vua` | 424 | 463 | 74 |
| thật `Sat_ngay` | 177 | 144 | 395 |

**`cam_xuc`** (hàng = thật, cột = đoán; n = 3.074)

| | đoán `Tieu_cuc` | đoán `Trung_lap` | đoán `Tich_cuc` |
|---|---|---|---|
| thật `Tieu_cuc` | 405 | 61 | 16 |
| thật `Trung_lap` | 65 | 187 | 76 |
| thật `Tich_cuc` | 56 | 264 | 1.944 |

### D.3. Luật cây `luat_rui_ro_huy` và bảng 16 lá

Mô hình chốt là Decision Tree độ sâu 4, 16 lá, 69 đặc trưng đầu vào, `criterion = gini`, `min_samples_leaf = 200`.

**Độ quan trọng đặc trưng (khác 0)**

| Đặc trưng | importance |
|---|---|
| `country_PRT` | 0,271 |
| `total_of_special_requests` | 0,230 |
| `lead_time` | 0,219 |
| `market_segment_Online TA` | 0,168 |
| `deposit_type_Non Refund` | 0,064 |
| `customer_type_Transient` | 0,030 |
| `market_segment_Direct` | 0,015 |
| `previous_bookings_not_canceled` | 0,003 |
| `meal_SC` | 0,001 |

**Luật cây (độ sâu 4, 16 lá)**

```text
|--- lead_time <= 14,500
|   |--- lead_time <= 7,500
|   |   |--- country_PRT <= 0,500
|   |   |   |--- lead_time <= 4,500
|   |   |   |   |--- class: 0 (n = 4.542, p = 0,960)
|   |   |   |--- lead_time > 4,500
|   |   |   |   |--- class: 0 (n = 1.557, p = 0,900)
|   |   |--- country_PRT > 0,500
|   |   |   |--- previous_bookings_not_canceled <= 0,500
|   |   |   |   |--- class: 0 (n = 5.173, p = 0,873)
|   |   |   |--- previous_bookings_not_canceled > 0,500
|   |   |   |   |--- class: 0 (n = 1.372, p = 0,964)
|   |--- lead_time > 7,500
|   |   |--- total_of_special_requests <= 0,500
|   |   |   |--- market_segment_Online TA <= 0,500
|   |   |   |   |--- class: 0 (n = 1.202, p = 0,837)
|   |   |   |--- market_segment_Online TA > 0,500
|   |   |   |   |--- class: 0 (n = 846, p = 0,586)
|   |   |--- total_of_special_requests > 0,500
|   |   |   |--- meal_SC <= 0,500
|   |   |   |   |--- class: 0 (n = 1.997, p = 0,865)
|   |   |   |--- meal_SC > 0,500
|   |   |   |   |--- class: 0 (n = 332, p = 0,759)
|--- lead_time > 14,500
|   |--- market_segment_Online TA <= 0,500
|   |   |--- country_PRT <= 0,500
|   |   |   |--- market_segment_Direct <= 0,500
|   |   |   |   |--- class: 0 (n = 7.537, p = 0,993)
|   |   |   |--- market_segment_Direct > 0,500
|   |   |   |   |--- class: 0 (n = 2.672, p = 0,841)
|   |   |--- country_PRT > 0,500
|   |   |   |--- deposit_type_Non Refund <= 0,500
|   |   |   |   |--- class: 0 (n = 5.240, p = 0,600)
|   |   |   |--- deposit_type_Non Refund > 0,500
|   |   |   |   |--- class: 1 (n = 662, p = 0,977)
|   |--- market_segment_Online TA > 0,500
|   |   |--- total_of_special_requests <= 0,500
|   |   |   |--- customer_type_Transient <= 0,500
|   |   |   |   |--- class: 0 (n = 579, p = 0,762)
|   |   |   |--- customer_type_Transient > 0,500
|   |   |   |   |--- class: 1 (n = 9.505, p = 0,649)
|   |   |--- total_of_special_requests > 0,500
|   |   |   |--- country_PRT <= 0,500
|   |   |   |   |--- class: 0 (n = 14.531, p = 0,747)
|   |   |   |--- country_PRT > 0,500
|   |   |   |   |--- class: 0 (n = 3.304, p = 0,500)
```

**Bảng 16 lá** (thống kê trên **train**, tính theo `src/actions.py`; tổng `n` = 61.051 đơn; các cột `late_rate`, `share_group`, `share_no_deposit`, `lead_time_median` lấy từ `leaf_actions` trong `models/final/luat_rui_ro_huy__decision_tree.json`)

| Nút | n | Tỷ lệ hủy | late_rate | share_group | share_no_deposit | lead_time_median | Mức rủi ro | Hành động |
|---|---|---|---|---|---|---|---|---|
| 24 | 662 | 97,7% | 2,1% | 0,713 | 0,000 | 205,5 | Cao | Liên hệ trưởng đoàn / đại lý xác nhận danh sách |
| 28 | 9.505 | 64,9% | 4,7% | 0,000 | 0,999 | 82,0 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 30 | 3.304 | 50,0% | 5,8% | 0,064 | 0,999 | 80,0 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 14 | 846 | 41,4% | 18,4% | 0,057 | 1,000 | 11,0 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 23 | 5.240 | 40,0% | 10,6% | 0,388 | 0,998 | 77,0 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 29 | 14.531 | 25,3% | 2,9% | 0,062 | 1,000 | 80,0 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 16 | 332 | 24,1% | 14,5% | 0,024 | 0,997 | 11,0 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 27 | 579 | 23,8% | 5,0% | 0,879 | 0,998 | 95,0 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 13 | 1.202 | 16,3% | 11,0% | 0,241 | 0,983 | 11,0 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 22 | 2.672 | 15,9% | 3,9% | 0,102 | 1,000 | 77,0 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 15 | 1.997 | 13,5% | 7,4% | 0,085 | 0,998 | 11,0 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 9 | 5.173 | 12,7% | 12,7% | 0,116 | 0,996 | 1,0 | Trung bình | Gửi email / SMS nhắc xác nhận |
| 8 | 1.557 | 10,0% | 10,0% | 0,127 | 0,999 | 6,0 | Thấp | Không cần hành động |
| 7 | 4.542 | 4,0% | 4,0% | 0,105 | 0,999 | 1,0 | Thấp | Không cần hành động |
| 10 | 1.372 | 3,6% | 3,6% | 0,112 | 0,998 | 2,0 | Thấp | Không cần hành động |
| 21 | 7.537 | 0,7% | 0,3% | 0,395 | 0,992 | 110,0 | Thấp | Không cần hành động |

Trong 16 lá có 1 lá mức Cao, 11 lá mức Trung bình và 4 lá mức Thấp. Cột `Nút` là khóa nút của lá trong `leaf_actions` của tệp JSON; `late_rate` là tỷ lệ đơn `Sat_ngay` trong lá; `share_group` là tỷ lệ đơn có `customer_type` thuộc {`Group`, `Transient-Party`} hoặc `market_segment = Groups`; `share_no_deposit` là tỷ lệ đơn có `deposit_type = No Deposit`; `lead_time_median` là trung vị `lead_time` của lá (theo `src/actions.py`).

### D.4. 10 đặc trưng quan trọng nhất của hai rừng

Mỗi rừng có 100 cây; không in luật vì dự đoán là phiếu bầu của mọi cây. Giá trị là mức quan trọng trung bình các cây, lấy từ mô hình chốt trong `models/final/*.pkl`.

**`xac_suat_huy`** (Random Forest, 100 cây, sâu nhất 51, tổng 454.833 lá, 94 đặc trưng đầu vào)

| Đặc trưng | importance |
|---|---|
| `lead_time` | 0,173 |
| `country_PRT` | 0,113 |
| `adr` | 0,083 |
| `total_of_special_requests` | 0,070 |
| `arrival_date_week_number` | 0,058 |
| `market_segment_Online TA` | 0,038 |
| `total_nights` | 0,036 |
| `agent_id_9` | 0,034 |
| `booking_dow` | 0,033 |
| `arrival_dow` | 0,031 |

**`thoi_diem_huy`** (Random Forest, 100 cây, sâu nhất 39, tổng 167.300 lá, 69 đặc trưng đầu vào)

| Đặc trưng | importance |
|---|---|
| `lead_time` | 0,538 |
| `adr` | 0,094 |
| `total_nights` | 0,059 |
| `total_of_special_requests` | 0,023 |
| `total_guests` | 0,018 |
| `distribution_channel_TA/TO` | 0,018 |
| `has_agent` | 0,013 |
| `market_segment_Online TA` | 0,012 |
| `country_PRT` | 0,011 |
| `reserved_room_type_A` | 0,009 |

### D.5. Từ khóa 8 thành phần PCA (`chu_de_phan_nan`)

8 thành phần chính `PC1`..`PC8` chưa được đặt tên (`THEME_NAMES` để trống). Tổng tỷ lệ phương sai giải thích trên train là 0,0684; ở validation, `explained_variance` là 0,0619. Mỗi thành phần liệt kê 10 từ ở dấu dương (+) và 10 từ ở dấu âm (−) theo thứ tự hệ số.

| Thành phần | Tỷ lệ phương sai (train) | Dấu dương (+) | Dấu âm (−) |
|---|---|---|---|
| `PC1` | 0,0184 | resort, beach, food, pool, people, water, day, vacation, cana, beautiful | hotel, room, location, small, stay, bathroom, street, bed, noise, floor |
| `PC2` | 0,0104 | room, told, did, desk, check, said, asked, day, called, went | star, location, rooms, food, place, dirty, terrible, beach, resort, great |
| `PC3` | 0,0090 | room, small, bathroom, bed, good, shower, location, floor, clean, like | hotel, service, manager, card, reservation, credit, customer, stay, told, charged |
| `PC4` | 0,0074 | hotel, star, service, staff, good, breakfast, location, restaurant, pool, food | place, dirty, stay, parking, inn, dump, bed, night, card, credit |
| `PC5` | 0,0063 | hotel, place, like, just, nice, did, really, night, stay, people | room, service, resort, smoking, poor, star, non, staff, food, breakfast |
| `PC6` | 0,0061 | star, hotel, room, resort, dirty, bed, worst, cana, punta, like | location, breakfast, great, good, parking, service, rooms, check, nice, street |
| `PC7` | 0,0055 | service, place, bad, dirty, star, breakfast, terrible, restaurant, food, worst | rooms, resort, air, booked, conditioning, noisy, smoking, booking, location, noise |
| `PC8` | 0,0053 | beach, parking, resort, pool, service, noise, san, hotel, juan, street | breakfast, location, good, card, reception, staff, got, credit, did, just |

### D.6. Hệ số `luat_chu_de`

Mô hình `luat_chu_de` là Logistic Regression trên 8 đặc trưng là điểm 8 thành phần PCA đã chốt của `chu_de_phan_nan` (đầu vào là điểm PCA không chuẩn hóa). Bảng dưới đây chỉ ghi hệ số, không ghi odds ratio.

| Đặc trưng | Hệ số |
|---|---|
| `PC1` | -0,3655 |
| `PC2` | 7,3724 |
| `PC3` | -3,1235 |
| `PC4` | -6,6584 |
| `PC5` | -1,4955 |
| `PC6` | 10,7538 |
| `PC7` | 2,8964 |
| `PC8` | 1,8920 |

Hệ số chặn (intercept) là 0,8036.

---

## Phụ lục E. Hình EDA

### E.1. Hotel Booking Demand

![Hình E.1. Số ngày từ lúc hủy đến ngày đến (train; gộp từ 400 ngày)](../reports/figures/booking_cancel_gap_hist.png)

*Hình E.1.* Biểu đồ histogram `gap` = ngày đến − ngày hủy của các đơn Canceled trong train (không gồm No-Show), giá trị được gộp vào 400 ngày cuối; hai đường nét đứt đỏ đánh dấu ngưỡng Sát ngày ≤ 7 và Sớm > 30 (nguồn: `src/eda_booking.py`, `docs/eda_summary.md` mục 2.2). Trên 16.103 đơn Canceled của train: gap trung bình 65,6 ngày, trung vị 38,0 ngày, phân vị 90% là 170,0 ngày, lớn nhất 519 ngày; 518 đơn hủy ngay ngày đến (gap = 0); không có đơn nào có gap > `lead_time`. No-Show có gap trung vị 0, lớn nhất 111 ngày.

![Hình E.2. 3 lớp thời điểm hủy (train)](../reports/figures/booking_cancel_timing.png)

*Hình E.2.* Số đơn theo 3 lớp `cancel_timing` trong train (`Som`, `Vua`, `Sat_ngay`); định nghĩa lớp: `Sat_ngay` là gap ≤ 7 ngày hoặc No-Show, `Vua` là gap 8–30 ngày, `Som` là gap > 30 ngày. Trên toàn bộ phần đơn đã hủy của bảng sạch (23.993 đơn): `Som` 12.832 đơn (53,5%), `Vua` 6.417 đơn (26,8%), `Sat_ngay` 4.744 đơn (19,8%).

![Hình E.3. Tỷ lệ hủy theo deposit_type, market_segment, lead_bin, arrival_date_month (train)](../reports/figures/booking_cancel_rates.png)

*Hình E.3.* Tỷ lệ hủy theo `deposit_type`, `market_segment`, `lead_bin` (ngày đặt trước) và `arrival_date_month` trên train; đường nét đứt xám là tỷ lệ hủy chung của train (27,5%). Các mức đáng chú ý trên train: `Non Refund` 93,9% (742 đơn), `No Deposit` 26,7%; `Online TA` 35,3% so với `Offline TA/TO` 14,9% và `Direct` 14,9%; `lead_bin` tăng dần từ 8,2% (`0-7`) lên 41,9% (`>365`); theo tháng cao nhất tháng 8 (32,2%), thấp nhất tháng 11 (21,1%).

![Hình E.4. Hộp biểu đồ 4 cột ứng viên cắt ngoại lệ theo IQR (train)](../reports/figures/booking_iqr_boxplots.png)

*Hình E.4.* Boxplot trên train của `lead_time`, `adr`, `total_nights` và `days_in_waiting_list`, kèm đường nét đứt đỏ là ngưỡng trên IQR (Q3 + 1,5·IQR). Ngưỡng trên lần lượt: `lead_time` 297 (max 737, 1.638 đơn trên ngưỡng), `adr` 226,6 (max 450, 1.722 đơn), `total_nights` 9,5 (max 69, 2.065 đơn); `days_in_waiting_list` có Q1 = Q3 = 0 nên IQR = 0 và không được đưa vào cắt (chỉ cột `lead_time`, `adr`, `total_nights` được cắt trong pipeline tuyến tính).

![Hình E.5. Số phòng có khách theo đêm của hai khách sạn (train + validation)](../reports/figures/booking_nightly_occupied.png)

*Hình E.5.* Hai khung (City Hotel và Resort Hotel) vẽ `occupied_rooms` và `otb_7` theo đêm trên train + validation (từ 15/7/2015 đến 28/2/2017; 1.190 dòng = 2 khách sạn × 595 đêm), gồm 828 dòng train và 362 dòng validation. Đường nét đứt đỏ là sức chứa ước tính C = phân vị 99 trên train (City Hotel 225, Resort Hotel 184); đường chấm dọc là mốc bắt đầu validation (1/9/2016); các dải tô cam là khoảng đêm bất thường có `occupied_rooms` < 50% trung vị trượt 29 ngày (bảng đêm dùng cho mô hình bỏ 21 đêm City Hotel từ 15/7/2015 đến 4/8/2015).

![Hình E.6. Đặt trước 7 ngày (`otb_7`) so với số phòng có khách thực tế (train + validation)](../reports/figures/booking_otb7_vs_occupied.png)

*Hình E.6.* Biểu đồ phân tán `otb_7` (phòng đã đặt trước 7 ngày) và `occupied_rooms` (phòng có khách) theo từng khách sạn, trên train + validation; đường nét đứt chéo là đường tham chiếu $y = x$. Tương quan Pearson `otb_7` với `occupied_rooms`: 0,974 (chung), City Hotel 0,971, Resort Hotel 0,981. Tỷ lệ thực tế / `otb_7` trên train là 1,068 (City Hotel 1,047; Resort Hotel 1,091).

### E.2. TripAdvisor Hotel Reviews

![Hình E.7. Số review theo Rating (đỏ = khẩn / tiêu cực, xám = trung lập)](../reports/figures/reviews_rating.png)

*Hình E.7.* Phân bố 20.491 review theo cột `Rating` (1–5 sao); màu đỏ cho 1–2 sao (khẩn / tiêu cực), màu xám cho 3 sao (trung lập), màu xanh cho 4–5 sao. Số review từng mức: 1 sao 1.421 (6,9%), 2 sao 1.793 (8,8%), 3 sao 2.184 (10,7%), 4 sao 6.039 (29,5%), 5 sao 9.054 (44,2%). Rating trung bình 3,952, trung vị 4, độ lệch chuẩn 1,233; nhãn khẩn (`Rating ≤ 2`) có 3.214 review (15,7%).

![Hình E.8. Số từ mỗi review theo Rating (train)](../reports/figures/reviews_length_by_rating.png)

*Hình E.8.* Hộp biểu đồ số từ mỗi review theo `Rating` trên train (ẩn các điểm ngoại lệ). Số từ trung bình theo Rating 1 đến 5 lần lượt: 113,2; 128,0; 112,4; 108,1; 93,8. Tương quan Spearman giữa số từ và `Rating` là -0,133.

![Hình E.9. Tỷ lệ token được phủ theo số từ giữ lại (train)](../reports/figures/reviews_vocab_coverage.png)

*Hình E.9.* Đường tích lũy tỷ lệ token được phủ khi giữ N từ phổ biến nhất (trục hoành log) tính trên train; đường nét đứt đỏ đánh dấu `max_features = 10.000`. Với unigram `min_df = 2` (21.294 từ), tỷ lệ token được phủ tại 1.000 / 2.000 / 5.000 / 10.000 / 20.000 từ lần lượt là 72,6% / 83,3% / 93,3% / 97,5% / 99,8%; giữ 10.000 từ chiếm 47% từ vựng `min_df = 2` nhưng phủ 97,5% lượt token.
