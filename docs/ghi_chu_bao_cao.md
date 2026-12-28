# Ghi chú viết báo cáo: thay đổi, tham số, phân tích EDA

Cập nhật 19/12/2026. File này viết tay, tổng hợp mọi quyết định và phân tích để viết báo cáo (chương 3, 4 và phần giới hạn).
Số liệu gốc nằm trong hai file sinh tự động, chạy lại là ra lại:

- `docs/eda_summary.md`: toàn bộ bảng số EDA (do `src/eda_booking.py`, `src/eda_reviews.py` sinh).
- `docs/validation_summary.md`: điểm validation của mọi run (do `src/validate.py` sinh).
- `docs/results_summary.md`, `models/final/test_metrics.json`: kết quả trên tập test (do `src/test.py` sinh, chạy một lần).
- Biểu đồ: `reports/figures/booking_*.png`, `reviews_*.png` (EDA); `test_<tên bài>_*.png` (sau khi chạy test).

Trạng thái (24/12/2026): đã train thử và chọn được mô hình cho 11 bài (`docs/ly_do_chon_mo_hinh.md`), các mô hình đó đã chuyển vào `backup/models_demo_20261224/`. Sau đó **EDA và tiền xử lý được làm lại** (`docs/tien_xu_ly.md`): dữ liệu mới, **chưa có mô hình nào train và chốt trên dữ liệu này, CHƯA chạy tập test.**

---

## 1. Thay đổi so với cấu trúc cũ

| Cũ | Mới (theo roadmap) |
|---|---|
| A1 hủy phòng, A2 dự đoán giá `adr`, A3 phân loại `customer_type`, B1 cảm xúc nhị phân (bỏ 3 sao) | xac_suat_huy đến luat_chu_de: hủy, thời điểm hủy, cây luật, dự báo theo đêm (Chức năng 1); cờ khẩn, cảm xúc 3 mức, số sao, chủ đề PCA, cây chủ đề (Chức năng 2) |
| EDA giá `adr` theo tháng, crosstab `customer_type` | EDA `gap` và 3 lớp thời điểm hủy, ngưỡng IQR, bảng theo đêm, từ vựng cho vector hóa, cỡ dữ liệu PCA |
| `train_a1_cancel.py`, `train_a2_adr.py`, `train_a3_customer.py`, `train_b1_sentiment.py` (file rỗng) | Đã xóa. Thay bằng một file cho mỗi thuật toán, tên `train_<thuật toán>.py` (xem mục 2b). Mỗi file chỉ train trên tập train; validation, chốt mô hình và test nằm ở file riêng |
| Chọn siêu tham số bằng cross-validation (GridSearchCV, StratifiedKFold / TimeSeriesSplit 5 fold) | Chia cứng train / validation / test = 70 / 15 / 15 (xem mục 2a) |
| `config.py`, `clean.py`, `features.py`, `trainer.py`, `revenue.py`, `evaluate.py`, test, app đều rỗng | Đã viết đủ; `trainer.py`, `evaluate.py` thay bằng `tasks.py`, `runs.py`, `validate.py`, `finalize.py`, `test.py`, `make_demo.py`; thêm giao diện `app/train_ui.py` |

Lỗi đã sửa trong code cũ:

- `report_utils.md_table`: tham số `float_fmt=".2f"` dùng với `.format()` nên mọi số thực in ra chữ `.2f` (bảng cũ trong eda_summary.md mất hết số). Đổi thành `"{:.4f}"`.
- `save_fig` lưu `dpi=1200` (mỗi ảnh 300-700 KB, rất chậm). Đổi thành 150.
- Ảnh EDA cũ (`booking_adr_*`, `booking_customer_type`) đã xóa vì không còn dùng.

---

## 2. Tham số và quyết định

Tất cả nằm trong `src/config.py`. Cột "Nguồn": **RM** = giữ đúng roadmap; **EDA** = chốt sau EDA; **Mới** = tôi thêm hoặc làm khác roadmap (cần bạn xác nhận).

| Tham số | Giá trị | Nguồn | Lý do |
|---|---|---|---|
| Ngưỡng Sát ngày / Sớm (`LATE_DAYS`, `EARLY_DAYS`) | 7 / 30 ngày | RM, EDA xác nhận | Tỷ lệ 3 lớp 53,5% / 26,7% / 19,8%: không lớp nào quá nhỏ. Trên train, đổi sang 3 ngày thì lớp Sát ngày chỉ còn 12,7%; 14 ngày thì lớp Vừa còn 16,0%. Trung vị gap 38 ngày nằm gần ngưỡng 30 |
| Cột cắt IQR (`IQR_COLS`) | lead_time, adr, total_nights | **EDA, khác RM** | Roadmap có cả `days_in_waiting_list`, nhưng trên train Q1 = Q3 = 0 nên IQR = 0, ngưỡng = [0, 0]: cắt sẽ biến cả cột thành 0 (99,0% đơn train bằng 0). Cột này chỉ dùng ở bản `_alt` và để nguyên, chỉ chuẩn hóa |
| Ngưỡng IQR (fit trên train xac_suat_huy) | lead_time ≤ 297; adr ≤ 226,6; total_nights ≤ 9,5 | EDA | Mỗi cột cắt khoảng 3% đơn. Nhóm bị cắt có tỷ lệ hủy cao hơn (lead_time > 297: 46,8% so với 27,0%) nhưng sau khi cắt vẫn nằm ở đầu trên, nên chiều quan hệ không mất |
| Đêm bỏ khỏi bảng theo đêm (`ANOMALY_NIGHTS`) | City Hotel 15/7/2015 đến 4/8/2015 (21 đêm) | EDA | Chỉ 6 đến 64 phòng/đêm giữa mùa cao điểm, trong khi cùng kỳ 2016 khoảng 200 và Resort cùng lúc gần kín: giai đoạn hệ thống City Hotel mới bắt đầu ghi. Các đêm thấp đơn lẻ mùa đông giữ lại vì otb_7 cũng thấp tương ứng (nhu cầu thật) |
| Sức chứa C (p99 occupied trên train du_bao_phong, trước 1/9/2016) | City 225, Resort 184 | RM, EDA | City chạm trần 226 nhiều lần (max train + validation = 226): có vẻ là sức chứa thật |
| Lag số phòng đang giữ (`OTB_LAGS`) | 7, 14, 21, 28, 30, 37, 44 | **Mới** | Roadmap ghi k = 7, 14, 21, 30 nhưng mô hình mốc k dùng otb_k, otb_(k+7), otb_(k+14) nên k = 14 cần otb_28, k = 30 cần otb_37, otb_44 |
| Bản ghi phi lý (`odd_mask`) | Xóa khi tổng khách = 0 hoặc > 5 (`MAX_GUESTS`), adr > 1000 hoặc adr < 0 | **EDA, mới** | 185 đơn (bản trước 167). Xem `docs/tien_xu_ly.md` |
| Mã phân loại | meal: Undefined gộp vào SC; country thiếu ghi `Unknown` | **EDA, mới** | Undefined và SC cùng nghĩa theo tài liệu bộ dữ liệu. Đơn thiếu country hủy 7,1%, đơn PRT 35,6%: điền PRT (most_frequent) là gán sai đặc điểm |
| Tiền xử lý review | Chữ thường; mọi dạng phủ định (`n't`, `didnt`, `didn__ç_é_`) đưa về `not`; bỏ ký tự lỗi mã hóa | **EDA, mới** | Trên train: 13.304 lần `n't` tách rời, 1.746 lần viết dính, 1.132 lần lỗi mã hóa. Tokenizer mặc định của sklearn chỉ giữ từ ≥ 2 ký tự chữ/số nên "i did n't like it" thành ['did', 'like', 'it']: mất phủ định ở 41% review. Đây là quy tắc cố định, không học gì, nên làm trước khi chia tập |
| Phân tầng khi chia bảng đơn | Theo nhãn gộp Khong_huy / Som / Vua / Sat_ngay | **Mới** | Roadmap ghi "stratify" theo is_canceled. Phân tầng theo nhãn gộp vẫn giữ tỷ lệ hủy cho xac_suat_huy và đồng thời giữ tỷ lệ 3 lớp cho thoi_diem_huy (xac_suat_huy, thoi_diem_huy, luat_rui_ro_huy dùng chung lần chia). Các đơn giống hệt nhau ở mọi đặc trưng đi cùng một tập. Train 61.051 / validation 13.090 / test 13.070 |
| Cột ghi ở trạng thái cuối của đơn (`CHANGEABLE_FEATURES`, `USE_CHANGEABLE = False`) | booking_changes, days_in_waiting_list, required_car_parking_spaces: bỏ khỏi bản chính | **Đã chốt** | Ba cột được ghi ở trạng thái cuối của đơn, lúc dự đoán cho đơn sắp đến chưa biết giá trị cuối. booking_changes = 0 hủy 30,2%, = 1 chỉ 13,8% (đơn tồn tại lâu mới có cơ hội được sửa). required_car_parking_spaces ≥ 1: 0,0% hủy trên 5.133 đơn train, dấu hiệu cột được ghi khi khách đã đến; giữ thì F1 đẹp nhưng không dùng được thật. Bản `_alt` (run có changeable=True) vẫn chạy để làm mốc; báo cáo ghi chênh lệch F1 giữa bản chính và `_alt` |
| children thiếu (4 dòng) | Điền 0 bằng quy tắc khi tính total_guests, has_children | **Mới** | Roadmap ghi SimpleImputer(median) trong pipeline, nhưng children không phải đặc trưng trực tiếp mà chỉ dùng để tạo cột trước khi chia; trung vị của children là 0 nên kết quả giống hệt |
| Đặc trưng xac_suat_huy | Danh sách roadmap mục 5, bỏ required_car_parking_spaces, thêm meal, reserved_room_type, has_company | **Đã chốt** | Ba cột thêm đều biết ngay lúc đặt. Dùng reserved_room_type, không dùng assigned_room_type (gán lúc nhận phòng, đã xóa vì rò rỉ). Trên train: has_company có ở 6,0% đơn, hủy 11,4% so với 28,6%; meal = SC hủy 35,9% so với BB 26,5%; reserved_room_type H hủy 40,7%, A 26,0%. Bản chính có 70 đặc trưng sau one-hot, bản `_alt` 73 |
| Hiệu chỉnh xác suất xac_suat_huy | Mô hình chính (nay là Decision Tree) dùng class_weight='balanced' thì hiệu chỉnh sigmoid trên validation (CalibratedClassifierCV(FrozenEstimator(mô hình))) | RM, cách làm khác | Roadmap dùng cv=5; nay hiệu chỉnh trên tập validation. Bảng test có thêm dòng `decision_tree_chua_hieu_chinh`, vì F1 validation đo trên bản chưa hiệu chỉnh; hiệu chỉnh xong thì F1 tại ngưỡng 0,5 thường giảm (xác suất bị kéo về tỷ lệ thật 27,5%) |
| Hiệu chỉnh xác suất thoi_diem_huy | Sigmoid trên validation; nhãn vẫn lấy từ xác suất thô (`src/calibrate.py`) | **Mới, 28/12/2026** | class_weight='balanced' đẩy P(Sát ngày \| hủy) trung bình lên 25,7% trong khi thật là 19,9%. Kiểm tra chéo 5 phần trên validation: log loss 0,651 → 0,617 (isotonic 0,652; temperature 0,626). Giữ nhãn thô vì nhãn theo xác suất đã sửa làm recall lớp Sát ngày giảm từ 0,594 xuống 0,556 |
| Ngưỡng rủi ro xac_suat_huy | Cao: precision ≥ 0,80; Thấp: tỷ lệ hủy thực ≤ 7% | RM, đổi 28/12/2026 | Chọn trên validation (roadmap: cross_val_predict trên train). Roadmap dùng 10%; trên validation nhóm Thấp khi đó có 9.000 đơn, lọt 899 đơn hủy. Với 7%: 7.866 đơn, lọt 544; với 5%: 6.806 đơn, lọt 338 |
| Biên an toàn khi nhận thêm đơn (`MARGIN_QUANTILE`) | Phân vị 90 của phần đoán thiếu, chỉ tính trên các đêm đoán thiếu ở validation: 18,8 / 23,7 / 35,9 phòng ở mốc 7 / 14 / 30 ngày | **Mới, 28/12/2026** | Trước đây dùng MAE (7,6 / 9,9 / 14,4), chỉ che khoảng 50% số đêm đoán thiếu. Validation chỉ gồm thu - đông nên mùa cao điểm có thể lệch nhiều hơn |
| Cây luật luat_rui_ro_huy | max_depth = 4, min_samples_leaf = 200, không class_weight | **Đã chốt** | Không cân bằng lớp để tỷ lệ hủy của lá là tỷ lệ thật; train có 61.051 đơn nên lá ≥ 200 đơn vẫn ổn định |
| Bảng lá → hành động | Lá Cao: tỷ lệ hủy ≥ 0,80; lá Thấp: tỷ lệ hủy ≤ 0,07 (đúng hai mục tiêu `HIGH_RISK_PRECISION`, `LOW_RISK_CANCEL_RATE` của ngưỡng rủi ro xac_suat_huy). Cao và ≥ 50% khách đoàn → liên hệ trưởng đoàn; Cao và ≥ 50% No Deposit → yêu cầu cọc; Cao → gọi điện; Trung bình → nhắc email/SMS; Thấp → không cần | **Đã chốt** | Roadmap chỉ cho ví dụ. Bỏ ngưỡng 60% / 30% của bản trước: tỷ lệ hủy chung là 27,5% nên 30% gần như chỉ là "bằng trung bình". Dùng chung thước đo để cây và Logistic xếp nhóm như nhau. Khác biệt cần nêu: với xac_suat_huy, hai mục tiêu được áp lên xác suất dự đoán (chọn ngưỡng trên validation); với luat_rui_ro_huy, áp lên tỷ lệ hủy thực của lá (thống kê trên train). Bảng lá có cột `risk` |
| review_khan ngưỡng khẩn | recall ≥ 0,90 trên validation | RM | Roadmap: cross_val_predict trên train |
| chu_de_phan_nan số chủ đề (`N_THEMES`) | 8 (tạm) | RM: chọn tay 6-10 | Chốt sau khi xem bảng phương sai và top từ ở lần train đầu; tên chủ đề và đổi dấu điền vào `THEME_NAMES`, `THEME_SIGN` |
| luat_chu_de lưới | criterion, max_depth ∈ {3, 4}, min_samples_leaf ∈ {20, 50, 200}; class_weight='balanced' cố định | RM | |
| File demo | 500 đơn mô phỏng, dựng ở mốc 31/8/2017 rồi chỉ dời ngày đến sang 28/12/2026 - 26/1/2027 (khuôn là đơn tập test, đổi ngày đến, xê dịch nhẹ giá và lead_time), "hôm nay" = 27/12/2026; chỉ gồm đơn sắp đến | **Khác RM** | Roadmap ghi đổi ngày về tương lai gần, nhưng `year` và `month` là đặc trưng của du_bao_phong: dời sang 2026-2027 thì mô hình ngoại suy theo năm; người làm đã chọn dời ngày để demo theo thời gian hiện tại, nên số dự báo phòng trên demo chỉ để minh họa. 500 đơn chỉ là một phần khách nên dự báo phòng thấp hơn thực tế; muốn đếm đủ phòng cần toàn bộ đơn và cả khách đang ở (ở file demo cũ, thiếu khách đang ở thì đêm 1/8 chỉ đếm được 53 thay vì 209 phòng ở City Hotel) |

---

## 2a. Cách chia tập và chọn mô hình (thay cho cross-validation)

| | Bảng đơn (xac_suat_huy, thoi_diem_huy, luat_rui_ro_huy) | Bảng review (review_khan, cam_xuc, so_sao, chu_de_phan_nan, luat_chu_de) | Bảng theo đêm (du_bao_phong) |
|---|---|---|---|
| Cách chia | Ngẫu nhiên theo nhóm đơn giống hệt nhau, phân tầng theo nhãn gộp Khong_huy/Som/Vua/Sat_ngay | Ngẫu nhiên, phân tầng theo Rating | Theo thời gian |
| Train | 61.051 đơn (70%) | 14.343 review (70%) | 15/7/2015 - 31/8/2016: 807 dòng |
| Validation | 13.090 đơn (15%) | 3.074 review (15%) | 1/9/2016 - 28/2/2017: 362 dòng |
| Test | 13.070 đơn (15%) | 3.074 review (15%) | 1/3/2017 - 31/8/2017: 368 dòng |

- Tập test tách trước, validation tách từ phần còn lại. Khi làm lại tiền xử lý (24/12/2026), tập test của bảng đơn **đổi** (vì đổi cách chia); chưa mô hình nào được chấm trên test nên không ảnh hưởng tính khách quan. Tập test của review và du_bao_phong giữ nguyên.
- Quy trình (mục 2b): mỗi lần train một bộ thông số là một *run*, chỉ fit trên train; `validate.py` chấm run trên validation; người làm so sánh, chỉnh thông số, train lại; khi hài lòng thì *chốt* run tốt nhất. **Mô hình cuối chỉ học trên train** (không fit lại trên train + validation) vì validation còn dùng để chọn ngưỡng và hiệu chỉnh xác suất. Test dùng một lần ở cuối.
- Dùng validation cho: chọn siêu tham số; hiệu chỉnh xác suất xac_suat_huy, thoi_diem_huy; biên an toàn du_bao_phong; ngưỡng rủi ro Thấp/Cao của xac_suat_huy; ngưỡng recall 90% của review_khan; chọn Linear/Ridge/Lasso cho du_bao_phong.
- Chỉ số chọn trên validation giữ như roadmap: F1 lớp Hủy (xac_suat_huy), macro-F1 (thoi_diem_huy, cam_xuc, luat_chu_de), MAE (du_bao_phong, so_sao), PR-AUC (review_khan).
- **exp_cancel_k (du_bao_phong):** roadmap lấy P(hủy) bằng cross_val_predict để mỗi đơn được dự đoán bởi mô hình chưa thấy nó. Khi bỏ cross-validation, dùng thẳng xac_suat_huy đã train cho mọi đơn. 70% đơn thuộc train của xac_suat_huy nên xác suất của chúng có thể lạc quan hơn một chút; Kiểm tra: log_loss của Decision Tree đã chọn (trước hiệu chỉnh) là 0,471 trên train và 0,525 trên validation. Bảng theo đêm được lưu đệm ở `data/cache/nightly.parquet` và tự xóa mỗi khi chốt lại xac_suat_huy chính hoặc chạy lại `src.clean`; run du_bao_phong nào train với xac_suat_huy cũ sẽ bị giao diện cảnh báo. Báo cáo cần nêu điểm này.
- **Đánh đổi để nêu trong báo cáo:** chia cứng đơn giản, nhanh (mỗi bộ tham số fit 1 lần thay vì 5) và dễ giải thích, nhưng điểm validation phụ thuộc vào một lần chia và train ít dữ liệu hơn (70% thay vì 85%). Với du_bao_phong, validation chỉ gồm mùa thu-đông (9/2016 - 2/2017) trong khi test là mùa xuân-hè; train của du_bao_phong chỉ còn khoảng 13,5 tháng.

---

## 2b. Cấu trúc code và quy trình train → validation → chốt → test

Mỗi file một vai trò:

| File | Vai trò | Dùng tập |
|---|---|---|
| `src/train_dummy.py`, `train_logistic.py`, `train_softmax.py`, `train_decision_tree.py`, `train_ridge.py`, `train_lasso.py`, `train_pca.py` | Train một thuật toán cho một bài, lưu thành run `models/runs/<bài>/<run_id>.pkl + .json` | chỉ train |
| `src/validate.py` | Chấm run trên validation, ghi điểm vào file .json của run, sinh `docs/validation_summary.md` | chỉ validation |
| `src/finalize.py` | Chốt run đã chọn vào `models/final/<bài>__<tên>.pkl`. Với mô hình chính: hiệu chỉnh xác suất xac_suat_huy và thoi_diem_huy, ngưỡng rủi ro xac_suat_huy, ngưỡng khẩn review_khan (đều trên validation); bảng lá luat_rui_ro_huy; sức chứa C, MAE và biên an toàn của du_bao_phong | validation (sức chứa C tính trên train) |
| `src/test.py` | Chạy **một lần** mọi mô hình đã chốt trên test: chỉ số, biểu đồ, diễn giải, đánh giá cả chuỗi; ghi `docs/results_summary.md`. Chạy lần hai bị chặn (cần `--force`) | chỉ test |
| `app/train_ui.py` | Giao diện desktop (Tkinter) chỉnh thông số, train, chấm validation, xem diễn giải, chốt mô hình. Không có nút test | train, validation |
| `src/tasks.py` | Định nghĩa 9 bài toán: dữ liệu X, y của từng tập, nhãn, chỉ số chính, thuật toán; tiền xử lý đặt trong Pipeline | |
| `src/runs.py` | Lưu/đọc run và mô hình đã chốt; dòng lệnh chung của các file train | |
| `src/metrics.py`, `src/interpret.py`, `src/actions.py` | Chỉ số đánh giá; diễn giải hệ số/cây/PCA; bảng lá → hành động của luat_rui_ro_huy | |
| `src/make_demo.py` | Sinh file demo cho `app/hotel_app.py` | |

Bài và thuật toán (mô hình chính in đậm, là mô hình ứng dụng dùng; chọn trong `config.MAIN_ALGO`). Các mô hình đã thử nhưng bị loại sau khi so sánh trên validation ghi ở cột cuối (Bernoulli NB, Multinomial NB, Linear Regression không còn bài nào dùng nên đã xóa khỏi code):

| Bài | Thuật toán | Đã thử và loại |
|---|---|---|
| xac_suat_huy xác suất hủy | dummy, **decision_tree** | logistic |
| thoi_diem_huy thời điểm hủy | dummy, **decision_tree** | softmax |
| luat_rui_ro_huy cây luật | **decision_tree** | |
| du_bao_phong_k7, du_bao_phong_k14, du_bao_phong_k30 dự báo theo đêm | dummy (tỷ lệ otb), **ridge** | linear_regression, lasso |
| review_khan cờ khẩn | dummy, **logistic** | bernoulli_nb |
| cam_xuc cảm xúc 3 mức | dummy, **softmax** | multinomial_nb |
| so_sao số sao | dummy, **lasso** | linear_regression, ridge |
| chu_de_phan_nan chủ đề | **pca** | |
| luat_chu_de luật chủ đề | dummy, **logistic** | decision_tree |

Thứ tự phụ thuộc: du_bao_phong cần xac_suat_huy chính đã chốt (exp_cancel_k), luat_chu_de cần chu_de_phan_nan chính đã chốt (điểm chủ đề). Mỗi run ghi lại nó được train với bản xac_suat_huy/chu_de_phan_nan nào; giao diện cảnh báo khi bản đó đã bị chốt lại.

Quy trình:

1. `python app/train_ui.py` (cửa sổ desktop Tkinter): chọn bài, thuật toán, chỉnh thông số (chọn trong danh sách hoặc gõ giá trị khác) → "Train + Validation"; hoặc "Chạy cả lưới" (lưới trong `config.GRIDS`). Bảng xếp hạng validation cập nhật ngay; xem diễn giải của từng run.
2. Lặp lại đến khi hài lòng, rồi "Chốt mô hình" (tên trùng `config.MAIN_ALGO` là mô hình chính; tên khác là mô hình đối chứng) hoặc "Chốt run tốt nhất của mỗi thuật toán".
3. Khi đủ mô hình chính của cả 11 bài: `python -m src.test` (một lần).

Tham số và kết quả của mỗi lần train:

- Mỗi file train khai báo **đủ tham số của thuật toán** (`DEFAULTS`, kèm giải thích trong `HELP`); tiền xử lý có tham số riêng theo bài (`tasks.prep_params`: changeable, country_max_categories, iqr_k cho bảng đơn; max_features, min_df, ngram_max, sublinear_tf cho văn bản). Tất cả chỉnh được trên giao diện và dòng lệnh (`python -m src.train_lasso --task so_sao --help`).
- **Train bằng mini-batch SGD:** Logistic, Softmax, Ridge, Lasso không dùng solver của sklearn (lbfgs, coordinate descent, nghiệm đóng) mà train bằng mini-batch SGD tự viết (mỗi mô hình viết trọn trong file `src/train_<thuật toán>.py`) để chỉnh được learning rate, số epoch và vẽ loss theo epoch. Logistic: sigmoid + cross-entropy; Softmax: softmax + cross-entropy nhiều lớp (softmax thật, không phải One-vs-Rest như SGDClassifier của sklearn); hồi quy: MSE trên nhãn đã chuẩn hóa (hệ số trả về theo đơn vị gốc); Ridge: + ½·α·‖w‖²; Lasso: + α·‖w‖₁ bằng bước proximal (soft-threshold) để hệ số về đúng 0. Siêu tham số: learning_rate η (mặc định 0,05), lr_schedule (constant / invscaling / adaptive), epochs (mặc định 200), batch_size (256), momentum (0,9), alpha, l1_ratio, class_weight, early_stopping (tách validation_fraction của tập train làm holdout, giữ trọng số epoch tốt nhất), n_iter_no_change, tol (1e-3, như sklearn). Dừng khi hàm mục tiêu (hoặc loss holdout) không giảm quá tol trong n_iter_no_change epoch liên tiếp; báo phân kỳ khi loss thành vô cùng. Decision Tree, PCA không học bằng gradient nên không có learning rate / epoch. Báo cáo cần nêu: đây là thay đổi so với roadmap (roadmap dùng solver mặc định); SGD cho nghiệm gần với nghiệm tối ưu khi hội tụ nhưng phụ thuộc learning rate, nên lưới có thêm learning_rate.
- **Decision Tree, PCA, mốc Dummy tự viết (không dùng mô hình của sklearn):** Mỗi mô hình viết trọn trong file train của nó. Decision Tree (`src/train_decision_tree.py`, buổi 12): chia nhị phân `x <= ngưỡng`, ngưỡng là điểm giữa hai giá trị liên tiếp; chọn thuộc tính + ngưỡng có Information Gain (entropy) hoặc Gini Gain lớn nhất; dừng khi nút thuần, chạm max_depth / min_samples_split / min_samples_leaf / min_impurity_decrease; độ quan trọng đặc trưng = tổng (tỷ trọng nút × Gain) chuẩn hóa về 1. PCA (`src/train_pca.py`, buổi 3): trừ trung bình, ma trận hiệp phương sai C = X̄ᵀX̄/(m−1), trị riêng / vector riêng của C (np.linalg.eigh vì C đối xứng), giữ k vector riêng ứng với trị riêng lớn nhất, chiếu Z = (X − μ)Wᵀ. Đã kiểm tra: PCA khớp sklearn tới sai số làm tròn (~1e-13); cây cùng số nút với sklearn, vài lá chênh nhẹ do thứ tự phá thế hòa khi hai điểm chia có Gain bằng nhau. Bỏ các tham số không có trong lý thuyết: `splitter`, `max_leaf_nodes`, `ccp_alpha`, `min_weight_fraction_leaf`, `svd_solver`. sklearn chỉ còn dùng cho giao diện Pipeline (BaseEstimator), tiền xử lý và tính chỉ số đánh giá.
- **Kết quả đầu ra của lần fit** (`src/fit.py`, lưu ở khóa `fit` của run): số vòng đã chạy `n_iter`, đã hội tụ hay chưa, số đặc trưng, cỡ từ vựng, số hệ số khác 0, độ lớn hệ số, độ sâu/số lá của cây, tỷ lệ phương sai của PCA; cảnh báo khi train (ví dụ ConvergenceWarning).
- **Chỉ số trên train và validation** được tính đầy đủ (F1, precision, recall, specificity, accuracy, balanced accuracy, ROC-AUC, PR-AUC, Brier, log loss, ma trận nhầm lẫn; với nhiều lớp thêm precision/recall/F1 từng lớp; hồi quy: MAE, RMSE, R², median AE, sai số lớn nhất, bias). Giao diện đặt train, validation và chênh lệch cạnh nhau để nhận ra overfit / underfit / chưa hội tụ.

Kết quả mỗi run có thêm lịch sử theo epoch (khóa `history`: loss train, loss holdout, hàm mục tiêu, learning rate); giao diện có tab "Biểu đồ loss theo epoch", `src/test.py` vẽ `test_sgd_loss_curves.png` cho các mô hình chính.

---

## 3. Phân tích EDA bộ Hotel Booking Demand (cho chương 3)

Từ 24/12/2026, các bảng nối đặc trưng với đáp án (mục 3.3 đến 3.7) tính trên **train**; bảng theo đêm (3.8) tính trên **train + validation**. Kích thước và phân bố nhãn tính trên toàn bộ.

### 3.1. Kích thước, bỏ trùng, giá trị thiếu
- Gốc 119.390 dòng × 32 cột. Dòng trùng hoàn toàn 31.994 (26,8%), còn 87.396. Bỏ thêm 185 bản ghi phi lý (166 đơn tổng khách = 0, 17 đơn trên 5 khách, 1 đơn adr = 5.400, 1 đơn adr âm) → **bảng đơn sạch 87.211 đơn**.
- Bỏ trùng phải chạy trước khi xóa agent, company: nếu xóa trước thì còn 87.370, tức 26 đơn chỉ khác đại lý/công ty bị gộp nhầm.
- Thiếu: company 94,0%, agent 14,0% (nghĩa là "không có", chuyển thành has_company, has_agent), country 0,5% (ghi nhãn riêng `Unknown`), children 4 dòng.
- Giữ lại: adr = 0 (1.778 đơn, phần lớn Complementary) và total_nights = 0 (651 đơn nghỉ trong ngày, không tạo dòng nào ở bảng theo đêm).

### 3.2. Nhãn is_canceled (xac_suat_huy)
- 23.993 đơn hủy / 87.211 = **27,5%** (22.981 Canceled + 1.012 No-Show). Lệch vừa → F1 lớp Hủy, PR-AUC; không dùng accuracy (mốc Dummy luôn đoán "không hủy" đạt 72,5%).
- Lưu ý cho báo cáo: trước bỏ trùng tỷ lệ hủy là 37,0%, sau bỏ trùng 27,5%. Phần lớn dòng trùng là đơn hủy theo lô (xem Non Refund).

### 3.3. gap và thời điểm hủy (thoi_diem_huy)
- gap = ngày đến − ngày hủy. Trên 16.103 đơn Canceled của train: trung vị 38 ngày, Q1 13, Q3 97, max 519; 518 đơn hủy ngay ngày đến (gap = 0); không đơn nào gap < 0.
- **Không đơn nào có gap > lead_time**: lead_time đúng là chặn trên của gap → lead_time là đặc trưng mạnh và hợp lệ cho thoi_diem_huy (không phải rò rỉ). lead_time trung vị theo lớp: Sớm 130, Vừa 35, Sát ngày 18.
- No-Show: gap trung vị 0 (ngày trạng thái = ngày đến), xếp vào Sát ngày.
- 3 lớp: Sớm 12.832 (53,5%), Vừa 6.417 (26,7%), Sát ngày 4.744 (19,8%), toàn bộ đơn hủy. Gần khớp số của roadmap (12.849 / 6.418 / 4.758, trước khi bỏ các đơn phi lý).
- City Hotel có tỷ lệ Sát ngày cao hơn Resort (22,0% so với 15,1%). Non Refund hủy chủ yếu Sớm (79,6%); Refundable hủy chủ yếu Sát ngày (82,4%, nhưng chỉ 17 đơn hủy).

### 3.4. Tỷ lệ hủy theo nhóm (giải thích hệ số Logistic)
- deposit_type: Non Refund **93,9%**, No Deposit 26,7%, Refundable 24,6%.
- market_segment: Online TA 35,3% cao nhất; Groups 26,9%; Direct 14,9%, Corporate 12,1%. (Undefined 1 đơn, bỏ qua.)
- lead_time tăng thì tỷ lệ hủy tăng đều: 0-7 ngày 8,2% → 8-30: 25,9% → 31-90: 31,9% → 91-180: 34,9% → 181-365: 39,2% → >365: 41,9%. Quan hệ đơn điệu, hợp với Logistic.
- Tháng: cao nhất tháng 7-8 (≈ 32%), thấp nhất tháng 1 và 11 (≈ 21-22%).
- City Hotel 30,3%, Resort 23,2%. Transient 30,2%, Group 7,6%. Khách quen 7,6% so với 28,3%.
- previous_cancellations > 0: 68,8% so với 26,7%. Yêu cầu đặc biệt càng nhiều càng ít hủy (0: 33,4% → ≥ 3: 16,3%).
- **required_car_parking_spaces > 0: 0,0% hủy trên 5.133 đơn train** (tách lớp hoàn hảo). Có lẽ chỗ đỗ xe chỉ được ghi khi khách đã đến: đây là một dạng rò rỉ của bộ dữ liệu, nên cột này được xếp vào nhóm cột ghi ở trạng thái cuối và bỏ khỏi bản chính (mục 3.6).

### 3.5. Hiện tượng Non Refund
- 742 đơn train (1,2%) nhưng tỷ lệ hủy 93,9%. So với No Deposit: lead_time trung vị 192 so với 48 ngày; 95,1% khách Bồ Đào Nha (No Deposit 30,5%); 63,5% thuộc Groups, 27,4% Offline TA/TO; gần như không có yêu cầu đặc biệt (0,016 so với 0,708); khách quen 1,1%.
- Trước bỏ trùng có 14.587 dòng Non Refund, sau bỏ trùng còn 1.038: **92,9% là dòng trùng**, tức nhiều phòng giống hệt nhau trong một lần đặt.
- Kết luận cho báo cáo: đây là đơn đặt theo lô (đoàn, đại lý offline, đặt rất sớm), không phải quan hệ nhân quả "thu cọc thì khách hủy nhiều". Hệ số dương lớn của Non Refund trong Logistic phải diễn giải là "dấu hiệu của đơn lô", và tầng doanh thu coi tiền có thể mất của đơn này bằng 0 vì khách sạn giữ cọc.

### 3.6. Cột ghi ở trạng thái cuối của đơn
- booking_changes: 0 lần 30,2%; 1 lần 13,8%; 2 lần 19,9%; ≥ 3 lần 16,8%.
- days_in_waiting_list > 0 chỉ 1% đơn, tỷ lệ hủy cao hơn (1-30 ngày 43,4%).
- required_car_parking_spaces ≥ 1: 5.133 đơn, 0,0% hủy; = 0: 30,0%.
- Bản chính bỏ cả ba cột; bản `_alt` giữ để làm mốc và ghi chênh lệch F1 (mục 3.3 roadmap).

### 3.7. Ngoại lệ IQR (fit trên train xac_suat_huy, 61.051 đơn)
| Cột | Q1 | Q3 | Ngưỡng trên | Số đơn bị cắt | Ghi chú |
|---|---|---|---|---|---|
| lead_time | 12 | 126 | 297 | 1.638 (2,7%) | max 737 |
| adr | 72,25 | 134 | 226,6 | 1.722 (2,8%) | max 450 |
| total_nights | 2 | 5 | 9,5 | 2.065 (3,4%) | max 69 |
| days_in_waiting_list | 0 | 0 | 0 | 611 (1,0%) | IQR = 0 → không cắt |

Ngưỡng dưới đều âm nên không cắt đầu dưới. Decision Tree không dùng IQRClipper (cây không nhạy với ngoại lệ).

### 3.8. Bảng theo đêm (du_bao_phong)
- 1.558 dòng = 2 khách sạn × 779 đêm (15/7/2015 đến 31/8/2017), khớp roadmap; bỏ 21 đêm bất thường của City Hotel → 1.537 dòng. Chia theo thời gian: train (15/7/2015 đến 31/8/2016) 807 dòng, validation (1/9/2016 đến 28/2/2017) 362 dòng, test (1/3/2017 đến 31/8/2017) 368 dòng.
- **Vì sao không bỏ trùng:** dựng từ dữ liệu đã bỏ trùng thì occupied trung bình chỉ còn 82,0% (City) và 90,6% (Resort) so với dữ liệu gốc: đếm thiếu phòng của các đoàn.
- occupied_rooms: City trung bình 160,2, max 226; Resort trung bình 144,1, max 187.
- Tương quan với occupied_rooms: otb_7 **0,974**, otb_14 0,952, otb_21 0,925, otb_30 0,898 (roadmap dự kiến 0,98). Mốc càng xa tương quan càng giảm → dự báo xa khó hơn.
- Đa cộng tuyến: các otb liền nhau tương quan 0,98 đến 0,99 (otb_7 với otb_14: 0,987) → lý do dùng Ridge (ổn định hệ số) và Lasso (chọn cột).
- Tỷ lệ occupied / otb_7 trên train = **1,068** (City 1,047, Resort 1,091): số phòng có khách cuối cùng lớn hơn số đang giữ 7 ngày trước, vì lượng đơn đặt sát ngày (lead_time ≤ 7 ngày: 20,9% đơn sau bỏ trùng) nhiều hơn lượng hủy trong 7 ngày cuối. Đây là hệ số của mốc nghiệp vụ.
- Mùa vụ: thấp nhất tháng 1 và 12 (City ≈ 106-109, Resort ≈ 85-95), cao nhất tháng 5 và 9 ở City (≈ 201), tháng 6-9 ở Resort (≈ 179-181). Theo thứ: tối thứ 7 cao nhất, tối Chủ nhật thấp nhất ở cả hai khách sạn → đưa day_of_week, month vào đặc trưng.

---

## 4. Phân tích EDA bộ TripAdvisor (cho chương 3)

- 20.491 review × 2 cột; không thiếu, không rỗng, không trùng. Văn bản đã là chữ thường; 83% review có ký tự ngoài a-z/số/dấu phẩy, phần lớn là dấu câu và tokenizer tự bỏ. Riêng lỗi mã hóa của dấu nháy cong (`didn__ç_é_` = didn't) có ở 724 review và tokenizer **không** bỏ được (gạch dưới được coi là chữ), nên phải xử lý khi làm sạch.
- Rating: 1 sao 6,9%, 2 sao 8,8%, 3 sao 10,7%, 4 sao 29,5%, 5 sao 44,2%. Trung bình 3,95; mốc Dummy(mean) cho so_sao có MAE ≈ 0,954 sao.
- Nhãn: urgent 15,7% (3.214 review); 3 mức Tiêu cực 15,7% / Trung lập 10,7% / Tích cực 73,7% (khớp roadmap 16 / 11 / 74%). Dummy đạt accuracy 73,7% ở cam_xuc nhưng macro-F1 thấp → chọn theo macro-F1; review_khan theo PR-AUC.
- Độ dài (train): review 2 sao dài nhất (trung vị 94 từ), 5 sao ngắn nhất (69 từ); Spearman với Rating −0,13: có xu hướng nhưng yếu.
- Phủ định (train, sau khi làm sạch): "not" có trong 74,5% review; tỷ lệ khẩn khi có "not" 19,6% so với 4,1% khi không có. "no": 25,2% so với 10,8%. Cả "not", "no", "never", "nothing" đều nằm trong `stop_words='english'` của sklearn → lý do không dùng danh sách này cho review_khan, cam_xuc, so_sao.
- Lỗi `n't` và cách sửa: xem mục 2.
- Từ đặc trưng 1-2 sao (train): unhelpful, filthy, appalling, arrogant, disgusting, refund, dump, mould... (vệ sinh, thái độ nhân viên, hoàn tiền). 4-5 sao: hesitation (trong "without hesitation"), impeccably, surpassed, exceeded, recommending, gem.
- Từ vựng trên train (14.343 review): unigram min_df=2 có 21.294 từ; max_features = 10.000 giữ 47% số từ nhưng phủ **97,5% lượt từ**. Unigram + bigram min_df=2 có 175.637 cụm, 10.000 cụm phổ biến nhất là 5,7%.
- Dữ liệu cho PCA (chu_de_phan_nan): **2.250 review 1-2 sao trong train** (roadmap dự kiến khoảng 2.700 với train 85%; nay train 70%); validation 482, test 482. Từ vựng chủ đề (min_df=5, bỏ stop word) 4.784 từ → giữ 2.000; ma trận đặc 2.250 × 2.000 ≈ 36 MB.
- Chia cứng: train 14.343 / validation 3.074 / test 3.074 (70/15/15), phân tầng theo Rating (chênh tỷ lệ mỗi mức sao giữa các tập < 1%).

---

## 5. Kiểm tra chống rò rỉ (`tests/test_no_leakage.py`, 27 test, đều qua)

Đủ 9 điểm của roadmap mục 3.3: cột rò rỉ không nằm trong đặc trưng nào và đã bị xóa khỏi bảng sạch; bỏ trùng trên dữ liệu thô đủ cột trước khi chia; không dòng validation/test nào trùng nguyên văn với dòng train; tỷ lệ chia đúng 70/15/15; mọi mô hình của mọi bài là Pipeline (tiền xử lý học thống kê nằm trong Pipeline, fit trên train); IQRClipper chỉ học trên dữ liệu fit; cây không có StandardScaler; có bản với và không với booking_changes, days_in_waiting_list; du_bao_phong chia theo thời gian (mọi đêm validation sau mọi đêm train, mọi đêm test sau mọi đêm validation); bảng theo đêm dựng từ dữ liệu chưa bỏ trùng; PCA chỉ fit trên review 1-2 sao của train; xac_suat_huy/thoi_diem_huy dùng chung lần chia và tỷ lệ lớp giữa train, validation, test chênh < 1%; mỗi file chỉ đọc đúng tập của nó (file train chỉ đọc train, `validate.py` chỉ đọc validation, `finalize.py` không đọc test, `test.py` chỉ đọc test); giao diện train không gọi `src.test`.

Điểm roadmap thay đổi do bỏ cross-validation: exp_cancel_k không còn lấy từ cross_val_predict (xem mục 2a).

Điểm nên nêu trong báo cáo: dù đã bỏ trùng trên đủ 32 cột, vẫn có các đơn khác nhau nhưng giống hệt ở mọi đặc trưng của mô hình (5.650 đơn, 2.452 nhóm). Bản tiền xử lý trước để 616 đơn test (4,7%) trùng đặc trưng với một đơn train; bản hiện tại cho cả nhóm đi cùng một tập nên con số này bằng 0.

---

## 6. Quyết định đã chốt trước khi train (19/12/2026)

1. Bỏ booking_changes, days_in_waiting_list khỏi xac_suat_huy chính (ghi ở trạng thái cuối của đơn). Vẫn chạy bản `_alt` làm mốc, ghi chênh lệch F1 vào báo cáo.
2. required_car_parking_spaces xếp vào nhóm cột ghi ở trạng thái cuối, bỏ khỏi bản chính.
3. Thêm meal, reserved_room_type, has_company vào đặc trưng xac_suat_huy, thoi_diem_huy, luat_rui_ro_huy (dùng reserved_room_type, không dùng assigned_room_type).
4. Lá luat_rui_ro_huy Cao / Thấp dùng đúng hai mục tiêu của ngưỡng rủi ro xac_suat_huy (tỷ lệ hủy ≥ 0,80 / ≤ 0,10; từ 28/12/2026 mức Thấp đổi thành ≤ 0,07); giữ min_samples_leaf = 200.

Còn lại các điểm làm khác roadmap ở mục 2 (không cắt IQR days_in_waiting_list, thay `n't`, phân tầng theo nhãn gộp, không dời ngày file demo) giữ như đã ghi.

Sau khi train lần đầu còn một việc tay: xem bảng phương sai và top từ của chu_de_phan_nan trong `docs/results_summary.md`, chọn `N_THEMES` (6-10), điền `THEME_NAMES`, `THEME_SIGN` trong `config.py`, rồi train lại PCA cho chu_de_phan_nan, chốt, sau đó train lại và chốt luat_chu_de (giao diện sẽ cảnh báo các run luat_chu_de cũ).

---

## 7. Cách chạy

```bash
python -m src.eda_booking          # EDA (đã chạy)
python -m src.eda_reviews
python -m src.clean                # data/processed/: 2 bảng, mỗi bảng .parquet + .csv (đã chạy)
python -m pytest -q tests          # 27 test chống rò rỉ và quy tắc làm sạch

# Train và validation (CHƯA chạy, chờ xác nhận)
python app/train_ui.py             # giao diện desktop: chỉnh thông số, train, validation, chốt

# hoặc dòng lệnh
python -m src.train_logistic --task xac_suat_huy --C 0.1 --class_weight balanced   # một run
python -m src.train_logistic --task xac_suat_huy --grid                            # cả lưới
python -m src.validate --task xac_suat_huy                                         # chấm validation các run chưa chấm
python -m src.finalize --task xac_suat_huy --run <run_id>                          # chốt một run
python -m src.finalize --best --task xac_suat_huy                                  # chốt run tốt nhất mỗi thuật toán
bash run_all.sh                    # toàn bộ bằng lưới mặc định (không chạy test)
bash run_all.sh --smoke            # chạy thử nhanh, không ghi vào models/

# Sau khi đã chốt xong mọi mô hình: chạy tập test MỘT LẦN
python -m src.test
python -m src.make_demo            # file demo
python app/hotel_app.py             # ứng dụng desktop dùng các mô hình đã chốt
```
