# CHƯƠNG 3. MÔ HÌNH TRIỂN KHAI / ĐỀ XUẤT

## 3.1. Kiến trúc tổng thể

Hệ thống hỗ trợ vận hành khách sạn xử lý hai nguồn dữ liệu độc lập: đơn đặt phòng và đánh giá của khách (review). Với đơn đặt phòng, hệ thống vừa ước lượng rủi ro của **từng đơn**, vừa dự báo số phòng có khách của **từng khách sạn trong từng đêm**. Với review, hệ thống xác định đánh giá cần phản hồi gấp và tổng hợp những chủ đề cần ưu tiên từ các đánh giá tiêu cực.

### 3.1.1. Từ dữ liệu gốc đến ứng dụng

```mermaid
flowchart TD
    B["hotel_bookings.csv"] --> D["Làm sạch đơn, tạo nhãn và chia tập"]
    R["tripadvisor_hotel_reviews.csv"] --> E["Chuẩn hóa review, tạo nhãn và chia tập"]
    D --> P["bookings_clean.parquet"]
    E --> Q["reviews_clean.parquet"]
    B --> N["Dựng bảng khách sạn – đêm từ đơn chưa bỏ trùng"]
    P --> T["Nạp dữ liệu và tạo Pipeline theo bài"]
    Q --> T
    N --> T
    U["Giao diện huấn luyện"] --> T
    T --> H["Huấn luyện trên train và lưu từng lần chạy"]
    H --> V["Chấm validation và chọn lần chạy"]
    V --> F["Chốt mô hình và thông tin nghiệp vụ"]
    F --> M["models/final: mô hình và siêu dữ liệu"]
    M -. "Xác suất hủy đã hiệu chỉnh" .-> N
    M -. "PCA đã chốt cho bài luật chủ đề" .-> T
    M --> A["Ứng dụng Hỗ trợ vận hành khách sạn"]
    X["CSV mới hoặc dữ liệu nhập trên biểu mẫu"] --> A
    A --> O["Rủi ro, tiền, hành động, dự báo phòng"]
    A --> S["Review khẩn, cảm xúc, số sao, ưu tiên chủ đề"]
```

Các đường nét đứt biểu diễn việc dùng lại một mô hình đã chốt để tạo đầu vào cho **bài khác**. Ví dụ, hệ thống phải tính được xác suất hủy của từng đơn trước khi cộng các xác suất đó theo đêm. Khi vận hành, ứng dụng nạp các mô hình đã lưu và áp dụng phép biến đổi đi kèm cho dữ liệu mới.

### 3.1.2. Chức năng 1: đơn đặt phòng và dự báo phòng

```mermaid
flowchart TD
    A["Đơn đặt phòng"] --> B["Cột suy ra và mã hóa theo từng Pipeline"]
    B --> C["Rừng xác suất hủy và hiệu chỉnh sigmoid"]
    B --> D["Rừng thời điểm hủy"]
    B --> E["Cây luật rủi ro"]
    C --> F["So với hai ngưỡng rủi ro"]
    C --> G["Doanh thu kỳ vọng và tiền có thể mất"]
    D -->|"Xác suất sát ngày nếu hủy"| G
    A -->|"Giá đêm, số đêm, loại cọc"| G
    E --> H["Mã lá và hành động"]
    F --> I["Danh sách đơn theo tiền có thể mất"]
    G --> I
    H --> I
    A --> J["Tách đơn theo đêm và đếm phòng đang giữ"]
    C --> K["Cộng xác suất hủy của đơn chưa đến"]
    J --> K
    J --> L["Đặc trưng theo đêm và lịch"]
    K --> L
    L --> M["Ridge ở mốc 7, 14 hoặc 30 ngày"]
    M --> N["Phòng có khách, phòng trống và số đơn có thể nhận thêm"]
    O["Sức chứa ước tính và MAE validation"] --> N
```

Ba mô hình cấp đơn trả lời ba câu hỏi khác nhau: đơn có thể hủy với xác suất bao nhiêu, nếu hủy thì vào thời điểm nào, và nhóm đơn tương tự trên cây luật cần xử lý ra sao. **Mức rủi ro hiển thị** lấy từ xác suất hủy sau hiệu chỉnh. **Việc nên làm** lấy từ thống kê của lá cây luật. Hai kết quả có thể khác mức vì một bên dựa trên hai ngưỡng của rừng, bên kia dựa trên tỷ lệ hủy của cả nhóm ở lá.

Đối với dự báo phòng, một đơn ở nhiều đêm góp vào nhiều dòng tổng hợp. Khi dựng dữ liệu lịch sử, hệ thống đọc lại CSV gốc để giữ số phòng có thể thuộc cùng một đoàn. Khi dự báo 30 đêm tới, ứng dụng dùng lô đơn còn hiệu lực và ngày tham chiếu do giao diện cung cấp.

### 3.1.3. Chức năng 2: phân tích đánh giá

```mermaid
flowchart TD
    R["Nội dung review tiếng Anh"] --> T["Chuẩn hóa văn bản"]
    T --> L["TF-IDF và Logistic"]
    T --> S["TF-IDF và Softmax"]
    T --> A["TF-IDF, thống kê khen – chê và Lasso"]
    L --> U["Lọc và sắp review khẩn theo xác suất"]
    S --> C["Tỷ lệ ba mức cảm xúc"]
    A --> D["Số sao dự đoán trong khoảng 1 đến 5"]
    S -->|"Chỉ review dự đoán tiêu cực"| P["Chiếu lên 8 thành phần PCA"]
    P --> N["Đếm theo thành phần có điểm lớn nhất"]
    H["Hệ số Logistic của luật chủ đề"] --> I["Mức ảnh hưởng từng thành phần"]
    V["Trị riêng PCA"] --> I
    N --> F["Xếp ưu tiên theo số review nhân mức ảnh hưởng"]
    I --> F
```

Trong huấn luyện, PCA học trên review 1–2 sao thuộc tập train. Sau khi chốt PCA, hệ thống chiếu **toàn bộ review của từng tập** để tạo đầu vào cho `luat_chu_de`. Nhờ có cả hai lớp khẩn và không khẩn, mô hình Logistic có thể học mối liên hệ giữa điểm thành phần và nhãn khẩn. Khi xử lý một lô mới, ứng dụng dùng nhãn cảm xúc dự đoán để chọn review đưa vào bảng chủ đề; danh sách cần phản hồi gấp được lọc riêng bằng `review_khan`.

### 3.1.4. Thành phần và luồng dữ liệu

| Thành phần | Vai trò | Đầu vào | Đầu ra |
|---|---|---|---|
| `src/config.py` | Định nghĩa cấu hình dùng chung | Quy tắc, mốc ngày, danh sách cột, thuật toán chính | Hằng số cho các bước xử lý và ứng dụng |
| `src/clean.py`, `src/labels.py` | Chuẩn hóa, tạo nhãn, chia tập | Hai CSV trong `data/raw/` | `bookings_clean` và `reviews_clean` trong `data/processed/`, dạng Parquet và CSV |
| `src/nightly.py`, `src/tasks.py` | Dựng và chia bảng theo đêm | Đơn gốc, xác suất hủy theo chỉ số dòng | `data/cache/nightly.parquet`, 1.537 dòng × 22 cột |
| `src/tasks.py`, `src/features.py` | Chọn dòng, nhãn, cột và phép biến đổi | Mã bài, tập dữ liệu, cấu hình | Dữ liệu đầu vào, nhãn nếu có và các bước của `Pipeline` |
| `src/train_*.py`, `src/fit.py` | Xây dựng và huấn luyện mô hình, tính chỉ số train | Cấu hình và dữ liệu train | Mô hình đã học, thông tin lần chạy, lịch sử học nếu có |
| `src/metrics.py`, `src/validate.py` | Chấm theo loại bài và xếp hạng | Mô hình đã lưu, dữ liệu validation | Chỉ số validation gắn với lần chạy |
| `src/actions.py`, `src/finalize.py` | Lập bảng lá khi huấn luyện; chốt mô hình, ngưỡng và tham số nghiệp vụ | Dữ liệu train, mô hình được chọn và dữ liệu validation tùy bài | Mô hình và thông tin chốt tương ứng |
| `src/runs.py`, `src/run_log.py` | Lưu, đọc và ghi nhật ký | Mô hình, tham số, chỉ số, thông tin từng bước | `models/runs/<bài>/`, `models/final/`, `models/logs/` |
| `app/train_ui.py` | Điều khiển huấn luyện, chấm và chốt | Bài, thuật toán, tham số hoặc lưới tham số | Danh sách lần chạy và bản được chọn |
| `src/revenue.py` | Tính tiền, xếp rủi ro và dự báo theo đêm | Đơn mới, mô hình, ngưỡng, bảng lá, sức chứa và MAE | Bảng đơn đã chấm và bảng dự báo |
| `app/hotel_app.py` | Nạp bản chốt, xử lý dữ liệu mới và hiển thị | Tệp `.pkl`, `.json`, CSV hoặc biểu mẫu | Kết quả cho từng đơn, từng đêm, từng review và cả lô |

### 3.1.5. Pipeline của 11 bài toán

Số cột dưới đây là số chiều **đi vào thuật toán sau tiền xử lý**, khác với số cột của bảng sạch. Các bước học từ dữ liệu như tạo từ vựng, gom nhóm hiếm và chuẩn hóa được khớp trên train. Khi chấm validation hoặc suy luận, hệ thống dùng lại các tham số đã học.

| Bài toán | Tiền xử lý của bản chốt | Số cột | Mô hình và đầu ra |
|---|---|---:|---|
| `xac_suat_huy` | `ColumnTransformer`: giữ biến số, one-hot biến phân loại; thêm đại lý và lịch | 94 | Random Forest bỏ phiếu cứng → tỷ lệ phiếu hủy → hiệu chỉnh sigmoid khi chốt |
| `thoi_diem_huy` | `ColumnTransformer` với bộ cột cơ sở | 69 | Random Forest bỏ phiếu mềm → phân bố Sớm, Vừa, Sát ngày nếu hủy |
| `luat_rui_ro_huy` | `ColumnTransformer` với bộ cột cơ sở | 69 | Decision Tree → mã lá để tra hành động |
| `du_bao_phong_k7` | Chuẩn hóa biến số với các mốc giữ phòng 7, 14, 21 ngày; one-hot khách sạn, thứ, tháng | 27 | Ridge → số phòng có khách |
| `du_bao_phong_k14` | Như trên, các mốc 14, 21, 28 ngày | 27 | Ridge → số phòng có khách |
| `du_bao_phong_k30` | Như trên, các mốc 30, 37, 44 ngày | 27 | Ridge → số phòng có khách |
| `review_khan` | TF-IDF từ đơn và cặp từ, tần suất dưới tuyến tính | 10.000 | Logistic → xác suất khẩn |
| `cam_xuc` | TF-IDF từ đơn và cặp từ, tần suất dưới tuyến tính | 10.000 | Softmax → một trong ba mức cảm xúc |
| `so_sao` | `TextFeatures`: TF-IDF và bốn thống kê khen – chê | 10.004 | Lasso trong `ClipRegressor` → số sao giới hạn trong $[1;5]$ |
| `chu_de_phan_nan` | TF-IDF từ đơn, bỏ từ dừng tiếng Anh, chuyển sang ma trận đặc | 1.000 | PCA → `ColumnSigner` → tám điểm thành phần |
| `luat_chu_de` | `theme_scores` dùng PCA đã chốt trước khi vào `Pipeline`; giữ nguyên thang điểm | 8 | Logistic → xác suất khẩn theo điểm thành phần; ứng dụng khai thác hệ số |

### 3.1.6. Thứ tự phụ thuộc giữa các bài

1. **Nhánh đơn:** chốt `xac_suat_huy` trước khi dựng `exp_cancel_k` cho ba bài `du_bao_phong_k7`, `du_bao_phong_k14`, `du_bao_phong_k30`. Khi chốt lại mô hình chính `xac_suat_huy`, `finalize` gọi `clear_nightly_cache` để lần nạp tiếp theo tính lại bảng đêm. Ba mô hình Ridge dùng chung bảng này và học riêng theo mốc.
2. **Nhánh review:** chốt `chu_de_phan_nan` trước khi `theme_scores` biến văn bản thành tám cột cho `luat_chu_de`. Từ vựng, trung bình cột và hướng chiếu của PCA quyết định ý nghĩa từng hệ số Logistic.
3. **Tầng vận hành:** `Models` trong `app/hotel_app.py` nạp mô hình chính theo `MAIN_ALGO` cùng thông tin đi kèm. Từng tệp `.json` cho biết lần chạy nguồn, tham số và các giá trị cần dùng khi suy luận. Ví dụ, một dự báo số phòng chỉ chuyển thành số đơn có thể nhận thêm sau khi kết hợp với sức chứa của khách sạn và MAE validation của đúng mốc.
