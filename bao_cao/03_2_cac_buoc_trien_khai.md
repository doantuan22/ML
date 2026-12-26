## 3.2. Các bước triển khai

Quy trình gồm tám bước. Với dữ liệu đơn, việc tạo nhãn diễn ra **bên trong** quá trình làm sạch, trước khi xóa các cột trạng thái. Với dữ liệu theo đêm, hệ thống chỉ có thể hoàn thành bảng đặc trưng sau khi đã chốt mô hình xác suất hủy.

```mermaid
flowchart TD
    A["1. Đọc CSV, chuẩn hóa và tạo cột suy ra"] --> B["2. Tạo nhãn, bỏ cột rò rỉ và hoàn tất lọc đơn"]
    B --> C["3. Gán tập cho đơn và review"]
    C --> D{"Bài cần mô hình đã chốt?"}
    D -->|"Không"| E["4. Chuẩn bị đặc trưng theo bài"]
    D -->|"Dự báo phòng"| F["Dùng xác suất hủy trên đơn gốc, dựng bảng đêm và chia theo ngày"]
    D -->|"Luật chủ đề"| G["Chiếu review bằng PCA đã chốt"]
    F --> E
    G --> E
    E --> H["5. Khớp Pipeline trên train và lưu lần chạy"]
    H --> I["6. Chấm validation và so sánh cấu hình"]
    I -->|"Thử cấu hình khác"| E
    I -->|"Chọn lần chạy"| J["7. Chốt mô hình và thông tin nghiệp vụ"]
    J -->|"Chuyển sang bài phụ thuộc"| D
    J --> K["8. Nạp vào ứng dụng và xử lý dữ liệu mới"]
```

### Bước 1. Chuẩn bị và làm sạch dữ liệu

**Mục đích:** thống nhất cách biểu diễn dữ liệu, loại những bản ghi không phù hợp với bài toán từng đơn và giữ được các thông tin cần để tạo nhãn. Các quy tắc cố định nằm trong `src/config.py` và `src/clean.py`.

| Thao tác trên `hotel_bookings.csv` | Số dòng còn lại | Cách thực hiện |
|---|---:|---|
| Đọc CSV | 119.390 | Giữ đủ 32 cột để so trùng |
| Bỏ 31.994 dòng trùng | 87.396 | `drop_duplicates` trước khi bỏ mã đại lý, công ty và thông tin trạng thái |
| Chuẩn hóa, tạo cột suy ra và nhãn | 87.396 | `add_derived`, `add_cancel_timing`, sau đó bỏ `DROP_AFTER_LABEL` |
| Lọc 185 đơn phi lý | 87.211 | 166 đơn không có khách, 17 đơn trên 5 khách, một đơn có `adr` trên 1.000 và một đơn có `adr` âm |

`normalize_categories` đổi `meal` từ `Undefined` thành `SC` vì hai mã cùng chỉ trường hợp không kèm bữa ăn. Quốc gia bị thiếu được gán `Unknown`. Theo `docs/tien_xu_ly.md`, trên train, nhóm thiếu quốc gia có tỷ lệ hủy 7,1%, trong khi nhóm `PRT` có tỷ lệ 35,6%; điền bằng mã phổ biến `PRT` sẽ làm mất khác biệt này.

`add_derived` ghép ngày đến, trừ `lead_time` để lấy ngày đặt, cộng số đêm trong tuần và cuối tuần để có `total_nights`. Số khách gồm người lớn, trẻ em và em bé; khi tính số khách và cờ có trẻ, `children` thiếu được tính là 0. Sau khi thêm cột chia tập, bảng đơn có 44 cột, gồm 53.271 đơn City Hotel và 33.940 đơn Resort Hotel.

Với `tripadvisor_hotel_reviews.csv`, `normalize_text` đưa văn bản về chữ thường, sửa các dạng phủ định theo danh sách cố định, loại ký tự lỗi và thu gọn khoảng trắng. Chẳng hạn, `did n't` và `didnt` cùng trở thành `did not`, còn `ca n't` trở thành `can not`. Cách này giữ từ phủ định cho bước tách từ. `clean_reviews` lọc chuỗi rỗng sau chuẩn hóa; dữ liệu thực tế giữ đủ 20.491 review.

### Bước 2. Tạo nhãn cho từng bài

**Mục đích:** xác định đúng đối tượng dự đoán và thời điểm thông tin được phép xuất hiện. `src/labels.py` tạo nhãn đơn và review; `src/nightly.py` đếm số phòng có khách; `src/tasks.py` chọn nhãn và tập con cho từng bài.

| Bài | Nhãn và quy tắc | Lý do |
|---|---|---|
| `xac_suat_huy`, `luat_rui_ro_huy` | `is_canceled` có sẵn; 23.993 trong 87.211 đơn bị hủy, khoảng 27,5% | Cùng dự đoán hủy, nhưng cây nhỏ còn dùng để lập luật |
| `thoi_diem_huy` | Chỉ với đơn hủy, `cancel_gap` bằng ngày đến trừ `reservation_status_date`. `No-Show` hoặc khoảng cách ≤ 7 ngày là `Sat_ngay`; 8–30 ngày là `Vua`; trên 30 ngày là `Som` nếu không thuộc `No-Show` | Ước lượng phân bố thời điểm với điều kiện đơn đã hủy |
| Ba bài `du_bao_phong_k*` | `occupied_rooms`: đếm dòng đơn–đêm có `is_canceled` bằng 0 theo khách sạn và đêm | Ba mốc cùng dự báo lượng phòng có khách thực tế |
| `review_khan`, `luat_chu_de` | `urgent` bằng 1 khi `Rating` ≤ 2, còn lại bằng 0 | Dùng đánh giá thấp làm quy ước cho trường hợp khẩn |
| `cam_xuc` | `sentiment`: `Tieu_cuc` cho 1–2 sao, `Trung_lap` cho 3 sao, `Tich_cuc` cho 4–5 sao | Phân biệt đánh giá trung lập với hai phía còn lại |
| `so_sao` | `Rating` gốc từ 1 đến 5 | Giữ độ chi tiết của thang sao |
| `chu_de_phan_nan` | Không có nhãn đích; chỉ lấy review 1–2 sao | Học các hướng biến thiên trong nhóm phàn nàn |

Đơn không hủy có `cancel_gap` và `cancel_timing` để trống. Sau khi tạo nhãn, bảng đơn loại `reservation_status`, `reservation_status_date`, `assigned_room_type`, `agent` và `company`. Thông tin đại lý, công ty cần dùng đã được chuyển thành cột suy ra. Bảng review sau khi chia có năm cột: `Review`, `Rating`, `urgent`, `sentiment`, `split`.

### Bước 3. Chia tập theo đơn vị quan sát

**Mục đích:** giữ phân bố nhãn khi chia đơn và review, đồng thời bảo đảm các đêm dùng để đánh giá nằm sau những đêm huấn luyện. `three_way_split` trong `src/clean.py` dùng `random_state` bằng 42, tách 15% cho test trước, sau đó lấy $15/85$ của phần còn lại cho validation. Tỷ lệ mục tiêu là 70% / 15% / 15%.

| Dữ liệu | Train | Validation | Test | Cách chia |
|---|---:|---:|---:|---|
| Đơn đặt phòng | 61.051 | 13.090 | 13.070 | Phân tầng theo nhóm đại diện |
| Đơn hủy | 16.792 | 3.600 | 3.601 | Lọc từ lần chia đơn |
| Review | 14.343 | 3.074 | 3.074 | Phân tầng theo `Rating` |
| Review 1–2 sao | 2.250 | 482 | 482 | Lọc từ lần chia review |
| Khách sạn – đêm | 807 | 362 | 368 | Chia theo ngày của đêm lưu trú |

`split_bookings` nhóm theo `NUM_FEATURES`, `CAT_FEATURES` và `country`, lấy dòng đầu của mỗi nhóm làm đại diện. Nhãn phân tầng là `Khong_huy`, `Som`, `Vua` hoặc `Sat_ngay`. Mọi dòng trong nhóm nhận cùng kết quả chia, tránh đưa hai đơn trùng bộ đặc trưng cơ sở sang hai tập. Số dòng mỗi tập vì vậy có thể lệch nhẹ so với tỷ lệ mục tiêu.

Với bảng đêm, `time_split` trong `src/tasks.py` dùng train đến hết 31/08/2016, validation từ 01/09/2016 đến 28/02/2017 và test từ 01/03/2017 đến 31/08/2017. Quy tắc này được áp dụng ngay sau khi dựng bảng đêm ở bước tiếp theo.

### Bước 4. Tạo đặc trưng

**Mục đích:** biến mỗi loại đầu vào thành các cột phù hợp với thuật toán. `src/features.py` định nghĩa phép biến đổi; `src/tasks.py` chọn phép biến đổi theo bài. Các đại lượng phải học từ mẫu được khớp trong bước huấn luyện.

**a) Đặc trưng đơn đặt phòng.** Bộ cơ sở có 11 biến số, tám biến phân loại và `country`. Các biến số mô tả thời gian đặt trước, giá đêm, lịch sử đặt và hủy, số yêu cầu, số đêm, số khách cùng các cờ về trẻ em, đại lý, công ty và khách quay lại. Cây và rừng giữ nguyên biến số. Các biến phân loại được mã hóa one-hot; `country` có tối đa 11 nhóm, kể cả nhóm ít gặp. Ba cột có thể thay đổi là `booking_changes`, `days_in_waiting_list` và `required_car_parking_spaces` bị loại khỏi cấu hình chốt.

`thoi_diem_huy` và `luat_rui_ro_huy` nhận 69 cột. Riêng `xac_suat_huy` thêm `agent_id` với tối đa 21 nhóm và bốn biến lịch `arrival_dow`, `booking_dow`, `arrival_date_week_number`, `stays_in_weekend_nights`, nâng tổng lên 94 cột. Trong thử nghiệm 50 cây ghi ở `docs/tien_xu_ly.md`, F1 validation tăng từ 0,676 lên 0,691 khi thêm đại lý, rồi lên 0,700 khi thêm lịch.

**b) Đặc trưng theo đêm.** `tasks.nightly` nạp `xac_suat_huy` đã chốt, tính xác suất hủy cho từng dòng CSV gốc và giữ chỉ số dòng để nối lại. `expand_nights` trong `src/nightly.py` chỉ lấy đơn có số đêm dương, tạo một dòng cho mỗi đêm từ ngày đến đến trước ngày trả phòng. Giữ nguyên dòng trùng ở đây vì các phòng của cùng một đoàn có thể có thông tin giống nhau.

Với đêm $d$ và mốc $k$ ngày, đặt $t=d-k$. Xét các đơn có đêm $d$ của cùng khách sạn:

- `otb_k` là số đơn có `booking_date` ≤ $t$, sau khi loại các đơn có trạng thái `Canceled` và `reservation_status_date` **trước** $t$. Đơn hủy đúng ngày $t$ vẫn được tính ở mốc này.
- `exp_cancel_k` là tổng xác suất hủy của các đơn trong `otb_k` có `arrival_date` > $t$. Điều kiện này loại những đơn đã đến khỏi phần hủy kỳ vọng.
- `calendar_features` lấy thứ, tháng, năm và cờ cuối tuần (thứ Bảy hoặc Chủ nhật) của đêm $d$.

Bảng bao phủ từ 15/07/2015 đến 31/08/2017, điền 0 cho các ô đếm hoặc tổng bị thiếu và loại 21 đêm bất thường của City Hotel từ 15/07 đến 04/08/2015. Kết quả có 1.537 dòng. Với mỗi $k$, `StandardScaler` chuẩn hóa sáu cột số: số phòng đang giữ ở $k$, $k+7$, $k+14$, tổng hủy kỳ vọng ở $k$, cờ cuối tuần và năm. Mã hóa hai khách sạn, bảy thứ và 12 tháng tạo 21 cột nữa, tổng cộng 27 cột.

**c) Đặc trưng văn bản.** Ba bài dự đoán trực tiếp từ review dùng TF-IDF từ đơn và cặp từ, yêu cầu xuất hiện trong ít nhất hai văn bản train, giới hạn 10.000 đặc trưng. Bộ này giữ các từ như `not`, `no`. Riêng `review_khan` và `cam_xuc` dùng tần suất $1+\log(tf)$ khi $tf>0$.

`so_sao` ghép thêm bốn cột từ từ điển Hu & Liu trong `src/lexicon/`. Với $p$ lượt từ khen, $q$ lượt từ chê và $n$ là số từ lấy tối thiểu bằng 1, bốn giá trị là $p/n$, $q/n$, $\min(p,q)/n$ và $(p-q)/\max(p+q,1)$. Mỗi cột chia cho phân vị 99% của trị tuyệt đối trên train (dùng 1 nếu phân vị bằng 0), rồi cắt về $[-1;1]$. Nhóm này giúp MAE validation giảm từ 0,504 xuống 0,494 trong thử nghiệm ở `docs/tien_xu_ly.md`.

`chu_de_phan_nan` dùng từ đơn, bỏ từ dừng tiếng Anh, yêu cầu tối thiểu năm văn bản train và lấy tối đa 1.000 từ. PCA chuyển ma trận này thành tám điểm `PC1`–`PC8`. `luat_chu_de` nhận trực tiếp tám điểm, không chuẩn hóa lại.

### Bước 5. Huấn luyện và lưu từng lần chạy

**Mục đích:** lưu đủ mô hình, phép biến đổi và tham số để có thể chấm lại đúng cấu hình. `app/train_ui.py` hỗ trợ chạy một cấu hình hoặc một lưới. Các mô-đun `src/train_*.py` tạo mô hình; `fit_and_save` trong `src/fit.py` nạp train, gọi `fit_logged`, tính chỉ số train và lưu lần chạy qua `src/runs.py`. Trong `Pipeline`, các bước trước bước cuối thực hiện `fit_transform`; bước cuối thực hiện `fit`. Với PCA, bước cuối là `ColumnSigner`.

**Bảng tham số chính của 11 bản chốt ngày 26/12/2026** (đối chiếu `models/final/*.json` và `docs/train_12262026.md`). Với các mô hình học theo lô, $\eta$ là tốc độ học ban đầu, $\alpha$ là hệ số điều chuẩn; cột cuối ghi số epoch thực chạy trên giới hạn cho phép.

| Bài | Mô hình | Tham số chính | Quy mô hoặc epoch |
|---|---|---|---|
| `xac_suat_huy` | Random Forest | `max_features` 0,33; `balanced`; `hard`; thêm đại lý và lịch | 100 cây |
| `thoi_diem_huy` | Random Forest | `max_features` 0,33; không cân bằng lớp; `soft` | 100 cây |
| `luat_rui_ro_huy` | Decision Tree | Gini; `max_depth` 4; `min_samples_leaf` 200; xét mọi cột | 16 lá |
| `du_bao_phong_k7` | Ridge | $\eta=0{,}01$ cố định; $\alpha=0{,}03$; `tol` $10^{-5}$ | 93/1.000 |
| `du_bao_phong_k14` | Ridge | $\eta=0{,}01$ cố định; $\alpha=0{,}03$; `tol` $10^{-5}$ | 93/1.000 |
| `du_bao_phong_k30` | Ridge | $\eta=0{,}01$ cố định; $\alpha=0{,}1$; `tol` $10^{-5}$ | 43/1.000 |
| `review_khan` | Logistic | $\eta=0{,}5$; `adaptive`; $\alpha=0{,}0001$; `tol` $10^{-4}$; `balanced` | 109/200 |
| `cam_xuc` | Softmax | $\eta=0{,}5$; `adaptive`; $\alpha=0{,}0003$; `tol` $10^{-4}$; `balanced` | 80/200 |
| `so_sao` | Lasso | $\eta=0{,}1$; `adaptive`; $\alpha=0{,}00003$; `tol` $10^{-4}$; thêm khen – chê | 115/200 |
| `chu_de_phan_nan` | PCA | `max_features` 1.000; `min_df` 5; `whiten=False` | 8 thành phần |
| `luat_chu_de` | Logistic | $\eta=0{,}5$; `adaptive`; $\alpha=0{,}0001$; `tol` $10^{-5}$; `balanced` | 63/200 |

Hai rừng dùng Gini, không giới hạn độ sâu, yêu cầu ít nhất 5 mẫu mỗi lá. Các mô hình học theo lô dùng `batch_size` 256, `momentum` 0,9, `n_iter_no_change` 5, xáo trộn dữ liệu, học hệ số chặn và đặt `early_stopping=False`. Vì vậy, tiêu chí dừng dựa vào hàm mục tiêu trên train. Logistic và Softmax dùng `l1_ratio` bằng 0.

### Bước 6. Chấm validation và chọn cấu hình

**Mục đích:** so sánh các lần chạy theo cùng dữ liệu và đúng chỉ số của từng bài. `src/validate.py` nạp mô hình đã lưu và dữ liệu validation, gọi `metrics.score`, sau đó cập nhật thông tin lần chạy. `src/train_dummy.py` cung cấp mốc so sánh, chẳng hạn dự đoán theo tỷ lệ lớp hoặc ước lượng số phòng bằng `otb_k` nhân với tỷ số tổng phòng có khách trên tổng phòng đang giữ của train.

| Chỉ số chính | Kết quả trên validation của lần chạy được chọn |
|---|---|
| F1, càng cao càng tốt | `xac_suat_huy` 0,7029 trước hiệu chỉnh; `luat_rui_ro_huy` 0,5585 |
| Macro-F1, càng cao càng tốt | `thoi_diem_huy` 0,6923; `cam_xuc` 0,7177; `luat_chu_de` 0,6787 |
| MAE, càng thấp càng tốt | Mốc 7, 14, 30 ngày lần lượt 7,5915; 9,9171; 14,3926 phòng. `so_sao` 0,4942 sao |
| PR-AUC, tính bằng `average_precision_score` | `review_khan` 0,8902 |
| Tỷ lệ phương sai giữ lại qua tái tạo | `chu_de_phan_nan` 0,0619 |

`best_runs` trong `src/finalize.py` chọn lần chạy tốt nhất **cho từng thuật toán** còn được phép của bài, tách riêng cấu hình dùng nhóm cột có thể thay đổi khác mặc định. `MAIN_ALGO` quy định thuật toán chính cho ứng dụng. Người dùng cũng có thể chọn một lần chạy cụ thể trên giao diện.

Việc chọn cấu hình còn gắn với cách dùng đầu ra. Chẳng hạn, rừng thời điểm hủy lấy trung bình xác suất tại lá và không cân bằng lớp vì xác suất Sát ngày được đưa vào phép tính tiền. Trên validation của các đơn hủy, xác suất Sát ngày trung bình là 0,205, so với tỷ lệ thực 0,199. Cùng tập validation được dùng để chọn cấu hình, hiệu chỉnh và đặt ngưỡng nên các chỉ số có thể lạc quan.

### Bước 7. Chốt mô hình và tham số nghiệp vụ

**Mục đích:** chuyển đầu ra mô hình thành các giá trị có thể dùng trực tiếp khi vận hành. `finalize` trong `src/finalize.py` đọc lại lần chạy được chọn, lưu `.pkl` và `.json` ở `models/final/`.

- **Xác suất hủy:** rừng dùng trọng số cân bằng lớp nên tỷ lệ phiếu hủy trung bình trên validation là 0,3515, cao hơn tỷ lệ hủy thực 0,2750. Hiệu chỉnh sigmoid trên validation đưa trung bình về 0,2750 và giảm Brier validation từ 0,1253 xuống 0,1165. Hai ngưỡng sau hiệu chỉnh lần lượt xấp xỉ 0,3536 (Thấp) và 0,6538 (Cao).
- **Review khẩn:** ngưỡng xấp xỉ 0,5211 cho recall 0,9004 và precision 0,7282 trên validation; 19,4% review validation được gắn cờ.
- **Cây luật:** `src/actions.py` đã lập bảng lá từ train khi huấn luyện. Bước chốt sao chép bảng này, gồm 1 lá Cao, 11 lá Trung bình và 4 lá Thấp. Lá Cao có 662 đơn, tỷ lệ hủy 97,7% trên train.
- **Dự báo phòng:** lấy phân vị 99% của `occupied_rooms` trên train theo khách sạn để ước lượng sức chứa: City Hotel 225, Resort Hotel 184. Mỗi bản chốt lưu MAE validation của mốc tương ứng với `mae_source` là `val` để làm biên an toàn.

### Bước 8. Áp dụng quy tắc nghiệp vụ và hiển thị

**Mục đích:** giúp người vận hành quyết định đơn nào cần kiểm tra trước, đêm nào còn có thể nhận thêm và đánh giá nào cần phản hồi. `app/hotel_app.py` nạp mô hình và siêu dữ liệu; `src/revenue.py` thực hiện các phép tính cho đơn và đêm.

1. **Theo đơn:** với giá trị $V$ bằng `adr` nhân số đêm, xác suất hủy $p$ và xác suất sát ngày nếu hủy $q$, doanh thu kỳ vọng là $(1-p)V$, tiền có thể mất là $pqV$. Phép tính giả định phòng hủy Sớm hoặc Vừa có thể bán lại. Với `Non Refund`, tiền cọc được coi bằng toàn bộ giá trị đơn nên kỳ vọng là $V$ và tiền có thể mất bằng 0. Danh sách sắp giảm dần theo tiền có thể mất.
2. **Theo đêm:** với dự báo $\hat y$, sức chứa ước tính $C$ và sai số MAE validation của mốc được chọn, số đơn nhận thêm là $\max(0,\lfloor C-\hat y-\mathrm{MAE}\rfloor)$. Hệ thống giới hạn dưới cho số đơn nhận thêm, nhưng không cắt dự báo theo sức chứa.
3. **Theo lô review:** ứng dụng hiển thị tỷ lệ ba mức cảm xúc, số sao dự đoán và danh sách khẩn. Trong nhóm dự đoán tiêu cực, mỗi review góp một lượt cho thành phần có điểm PCA lớn nhất. Bảng ưu tiên kết hợp số lượt với mức ảnh hưởng học từ `luat_chu_de`. Tám thành phần hiện dùng mã `PC1`–`PC8` và từ khóa minh họa.
