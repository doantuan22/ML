# CHƯƠNG 1. GIỚI THIỆU BÀI TOÁN

## 1.1. Bối cảnh và nhu cầu

Trong hoạt động vận hành hằng ngày của khách sạn, bộ phận đặt phòng và quản lý chất lượng dịch vụ phải đối mặt đồng thời với hai nguồn dữ liệu lớn nhưng rời rạc: dữ liệu đơn đặt phòng theo thời gian và dữ liệu phản hồi của khách hàng sau khi lưu trú. Qua khảo sát hai bộ dữ liệu gốc được sử dụng trong dự án, các vấn đề thực tiễn đặt ra nhu cầu xây dựng một hệ thống máy học hỗ trợ vận hành thể hiện rõ qua bốn khía cạnh sau:

Thứ nhất, tỷ lệ hủy phòng ở mức đáng kể và phân hóa mạnh theo phân khúc. Trong bộ dữ liệu đơn đặt phòng `data/raw/hotel_bookings.csv` của hai khách sạn `City Hotel` và `Resort Hotel` (giai đoạn `01/07/2015` đến `31/08/2017`), sau khi loại bỏ các dòng trùng lặp hoàn toàn và các bản ghi phi lý, tập dữ liệu sạch gồm `87.211` đơn ghi nhận tới `23.993` đơn bị hủy, tương ứng tỷ lệ `27,5%` (gồm `22.981` đơn ở trạng thái `Canceled` và `1.012` đơn ở trạng thái `No-Show`). Tỷ lệ hủy không đồng đều giữa các nhóm khách: trên tập train (`61.051` đơn), khách đặt qua kênh `Online TA` có tỷ lệ hủy `35,3%`, nhóm đặt trước trên `365` ngày hủy `41,9%`, khách từng hủy trước đó (`previous_cancellations > 0`) có tỷ lệ hủy `68,8%`, và nhóm `Non Refund` có tỷ lệ hủy tới `93,9%` (chủ yếu là các đơn đặt theo lô). Nếu chỉ đánh giá cảm tính mà không có công cụ ước lượng xác suất hủy cho từng đơn ngay tại thời điểm đặt, bộ phận vận hành khó phân loại đâu là đơn có nguy cơ cao để ưu tiên xác nhận sớm.

Thứ hai, tình trạng hủy phòng sát ngày đến gây áp lực trực tiếp lên doanh thu. Phân tích cột `cancel_timing` trên toàn bộ `23.993` đơn hủy cho thấy có `12.832` đơn (`53,5%`) hủy sớm (trước hơn `30` ngày), `6.417` đơn (`26,7%`) hủy ở mức vừa (`8–30` ngày) và `4.744` đơn (`19,8%`) rơi vào nhóm hủy sát ngày (`Sat_ngay`: hủy trong vòng $\le 7$ ngày trước ngày đến hoặc `No-Show`). Riêng ở `City Hotel`, tỷ lệ hủy sát ngày trong các đơn hủy là `21,8%` (so với `15,7%` ở `Resort Hotel`). Khi khách hủy sát ngày hoặc không đến, khách sạn khó kịp bán lại phòng trống, dẫn đến nguy cơ thất thu tương ứng với giá trị đơn hàng. Do đó, ngoài việc biết khả năng hủy, nhân viên vận hành cần biết xác suất đơn rơi vào nhóm hủy sát ngày, số tiền có thể mất và quy tắc hành động rõ ràng (gọi điện xác nhận, yêu cầu đặt cọc, liên hệ trưởng đoàn/đại lý hoặc gửi email/SMS nhắc lịch).

Thứ ba, số phòng đang giữ tại một thời điểm chưa phản ánh chính xác công suất thực tế sẽ lấp đầy. Khi dự báo công suất trước $7$, $14$ hay $30$ ngày, số phòng đang giữ trên sổ (`otb_k`) chịu hai tác động ngược chiều nhau: một phần đơn đang giữ sẽ bị hủy trước ngày đến, trong khi các đơn đặt sát ngày (trên dữ liệu sạch có `20,9%` đơn mang `lead_time` $\le 7$ ngày) lại bổ sung thêm lượng khách mới. Thực tế trên tập train cho thấy tỷ lệ số phòng có khách thực tế (`occupied_rooms`) trên `otb_7` đạt `1,068` (`City Hotel`: `1,047`; `Resort Hotel`: `1,091`), và mức độ biến động tăng dần khi nhìn xa hơn (tương quan Pearson với `occupied_rooms` giảm từ `0,974` ở `otb_7` xuống `0,898` ở `otb_30`). Vì vậy, khách sạn cần mô hình dự báo riêng cho từng chân trời thời gian để ước tính số phòng trống còn lại so với sức chứa và xác định số đơn an toàn có thể nhận thêm.

Thứ tư, khối lượng đánh giá dạng văn bản tự do lớn khiến việc phát hiện phản hồi khẩn và tổng hợp nguyên nhân phàn nàn thủ công tốn nhiều thời gian. Bộ dữ liệu `data/raw/tripadvisor_hotel_reviews.csv` chứa `20.491` đánh giá bằng tiếng Anh. Trong đó, nhóm đánh giá `1–2` sao (`urgent = 1`, cần phản hồi gấp) chiếm `15,7%` (`3.214` đánh giá), nhóm `3` sao (`Trung_lap`) chiếm `10,7%` (`2.184` đánh giá) và nhóm `4–5` sao (`Tich_cuc`) chiếm `73,7%` (`15.093` đánh giá). Khi tiếp nhận hàng loạt đánh giá mới, nhân viên quản lý cần một công cụ tự động lọc ngay các đánh giá tiêu cực khẩn cấp, ước tính cảm xúc và số sao, đồng thời gom nhóm các chủ đề phàn nàn chính và chỉ ra chủ đề nào đang kéo mức độ hài lòng xuống mạnh nhất để ưu tiên khắc phục.

## 1.2. Giới thiệu bài toán

Từ nhu cầu trên, dự án xây dựng hệ thống máy học gồm **hai chức năng chính**, tích hợp thành **11 bài toán con** và đóng gói vào ứng dụng desktop có tiêu đề cửa sổ `"Hỗ trợ vận hành khách sạn"` (`app/hotel_app.py`):

- **Chức năng 1 — Hỗ trợ quyết định đặt phòng và dự báo công suất phòng:** bao gồm 6 bài toán con (`xac_suat_huy`, `thoi_diem_huy`, `luat_rui_ro_huy` và 3 bài dự báo theo đêm `du_bao_phong_k7`, `du_bao_phong_k14`, `du_bao_phong_k30`). Chuỗi bài toán này ước lượng xác suất hủy phòng, thời điểm hủy dự kiến, chia nhóm luật hành động dễ đọc cho nhân viên, và dự báo số phòng có khách ở các mốc trước $7$, $14$, $30$ ngày. Kết quả mô hình đi qua tầng nghiệp vụ (`src/revenue.py`) để tính doanh thu kỳ vọng, tiền có thể mất, mức rủi ro, việc nên làm và số đơn nhận thêm được.
- **Chức năng 2 — Phân tích và phân loại đánh giá của khách hàng:** bao gồm 5 bài toán con (`review_khan`, `cam_xuc`, `so_sao`, `chu_de_phan_nan`, `luat_chu_de`). Chuỗi bài toán này tự động gắn cờ phản hồi gấp cho đánh giá tiêu cực, phân loại cảm xúc 3 mức, dự đoán số sao trên thang `[1, 5]`, rút trích 8 thành phần chủ đề phàn nàn bằng PCA từ các đánh giá `1–2` sao và đánh giá mức ảnh hưởng của từng chủ đề đến nguy cơ đánh giá rơi vào nhóm khẩn cấp.

Luồng liên kết dữ liệu và phụ thuộc giữa hai chức năng được minh họa trong sơ đồ dưới đây:

```mermaid
flowchart LR
    subgraph F1["Chức năng 1: Đơn đặt phòng và công suất phòng"]
        B1["Dữ liệu đơn đặt phòng<br/>(87.211 đơn sạch)"] --> M1["xac_suat_huy<br/>(Random Forest)"]
        B1 --> M2["thoi_diem_huy<br/>(Random Forest)"]
        B1 --> M3["luat_rui_ro_huy<br/>(Decision Tree)"]
        B2["Dữ liệu thô chưa bỏ trùng<br/>(bảng theo đêm 1.537 dòng)"] --> N1["Tổng hợp otb_k và exp_cancel_k"]
        M1 -->|"P(hủy) → exp_cancel_k"| N1
        N1 --> M4["du_bao_phong_k7 / k14 / k30<br/>(Ridge)"]
        M1 --> REV["Tầng nghiệp vụ (src/revenue.py)<br/>Tiền mất, mức rủi ro, nhận thêm phòng"]
        M2 --> REV
        M3 -->|"16 luật → việc nên làm"| REV
        M4 --> REV
    end

    subgraph F2["Chức năng 2: Đánh giá của khách"]
        R1["Dữ liệu đánh giá tiếng Anh<br/>(20.491 review)"] --> M5["review_khan<br/>(Logistic Regression)"]
        R1 --> M6["cam_xuc<br/>(Softmax Regression)"]
        R1 --> M7["so_sao<br/>(Lasso + Hu & Liu)"]
        R1 -->|"Lọc Rating 1–2 sao"| M8["chu_de_phan_nan<br/>(PCA: 8 thành phần)"]
        R1 -->|"Toàn bộ review, chiếu qua PCA đã chốt"| M9["luat_chu_de<br/>(Logistic Regression)"]
        M8 -->|"Phép chiếu 8 chủ đề"| M9
        M5 --> APP2["Hiển thị cờ khẩn, cảm xúc,<br/>số sao, chủ đề ưu tiên"]
        M6 --> APP2
        M7 --> APP2
        M9 --> APP2
    end
```

Bảng tổng hợp 11 bài toán con theo định nghĩa trong `src/tasks.py` và `src/config.py`:

| STT | Mã bài | Tên bài toán | Chức năng | Loại bài toán | Nhãn / Đầu vào chính | Mô hình chính | Chỉ số đánh giá chính |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| 1 | `xac_suat_huy` | Xác suất hủy | 1 | Phân loại nhị phân | Nhãn `is_canceled` (`0` / `1`) trên toàn bộ đơn sạch | Random Forest | `F1` (lớp Hủy) |
| 2 | `thoi_diem_huy` | Thời điểm hủy (đơn đã hủy) | 1 | Phân loại 3 lớp | Nhãn `cancel_timing` (`Som`, `Vua`, `Sat_ngay`) trên đơn có `is_canceled = 1` | Random Forest | `macro-F1` |
| 3 | `luat_rui_ro_huy` | Cây luật nhóm rủi ro | 1 | Phân loại nhị phân (rút luật) | Nhãn `is_canceled` (`0` / `1`) trên toàn bộ đơn sạch | Decision Tree | `F1` (lớp Hủy) |
| 4 | `du_bao_phong_k7` | Dự báo phòng có khách, mốc 7 ngày | 1 | Hồi quy | Nhãn `occupied_rooms`, lag `otb_7, 14, 21` và `exp_cancel_7` | Ridge | `MAE` |
| 5 | `du_bao_phong_k14` | Dự báo phòng có khách, mốc 14 ngày | 1 | Hồi quy | Nhãn `occupied_rooms`, lag `otb_14, 21, 28` và `exp_cancel_14` | Ridge | `MAE` |
| 6 | `du_bao_phong_k30` | Dự báo phòng có khách, mốc 30 ngày | 1 | Hồi quy | Nhãn `occupied_rooms`, lag `otb_30, 37, 44` và `exp_cancel_30` | Ridge | `MAE` |
| 7 | `review_khan` | Cờ cần phản hồi gấp | 2 | Phân loại nhị phân | Nhãn `urgent` (`1` nếu `Rating <= 2`) từ văn bản review | Logistic Regression | `PR-AUC` |
| 8 | `cam_xuc` | Cảm xúc 3 mức | 2 | Phân loại 3 lớp | Nhãn `sentiment` (`Tieu_cuc`, `Trung_lap`, `Tich_cuc`) từ văn bản review | Softmax Regression | `macro-F1` |
| 9 | `so_sao` | Dự đoán số sao | 2 | Hồi quy (cắt `[1, 5]`) | Nhãn `Rating` (`1–5`) từ TF-IDF và đặc trưng khen–chê | Lasso | `MAE` |
| 10 | `chu_de_phan_nan` | Chủ đề phàn nàn (PCA) | 2 | Giảm chiều không giám sát | Ma trận TF-IDF từ các review `Rating <= 2` (`urgent = 1`) | PCA | Tỷ lệ phương sai giải thích |
| 11 | `luat_chu_de` | Luật chủ đề kéo điểm xuống | 2 | Phân loại nhị phân | Nhãn `urgent` từ `8` điểm thành phần chính PCA (`PC1..PC8`) | Logistic Regression | `macro-F1` |

## 1.3. Dữ liệu đầu vào

### 1.3.1. Hai bộ dữ liệu gốc và nguồn từ điển bổ trợ

Hệ thống sử dụng hai tập dữ liệu lịch sử lưu tại `data/raw/` và một bộ từ điển cảm xúc cố định tại `src/lexicon/`:

1. **Bộ dữ liệu đơn đặt phòng (`data/raw/hotel_bookings.csv`):** lấy từ nguồn Kaggle `jessemostipak/hotel-booking-demand`, gồm `119.390` dòng $\times$ `32` cột, ghi nhận các đơn đặt phòng của hai khách sạn `City Hotel` và `Resort Hotel` có ngày đến (`arrival_date`) từ `01/07/2015` đến `31/08/2017`. Quy trình làm sạch (`src/clean.py`) thực hiện theo quy tắc cố định: trước hết loại `31.994` dòng trùng lặp hoàn toàn trên đủ `32` cột (còn `87.396` dòng); tiếp theo gộp giá trị `Undefined` của cột `meal` thành `SC` (cùng nghĩa không kèm bữa ăn), thay giá trị thiếu ở `country` bằng nhãn riêng `Unknown`, điền `0` cho `4` dòng thiếu `children`, tính các cột suy dẫn và nhãn rồi loại bỏ `185` bản ghi phi lý (`166` đơn có tổng số khách bằng `0`, `17` đơn có tổng số khách $> 5$, `1` đơn có `adr > 1000` và `1` đơn có `adr < 0`). Bảng đơn sạch cuối cùng đạt **`87.211` dòng $\times$ `44` cột** (gồm `53.271` đơn của `City Hotel` và `33.940` đơn của `Resort Hotel`; tỷ lệ hủy `27,5%`), được lưu thành `data/processed/bookings_clean.parquet` (cho mã nguồn đọc) và `.csv` (để quan sát).
2. **Bộ dữ liệu đánh giá khách sạn (`data/raw/tripadvisor_hotel_reviews.csv`):** lấy từ nguồn Kaggle `andrewmvd/trip-advisor-hotel-reviews`, gồm `20.491` dòng $\times$ `2` cột (`Review` chứa nội dung đánh giá bằng tiếng Anh và `Rating` từ `1` đến `5` sao). Dữ liệu không có giá trị thiếu, không có đánh giá rỗng hay trùng lặp nội dung. Bước tiền xử lý văn bản (`normalize_text` trong `src/clean.py`) chuyển chữ thường, hợp nhất các biến thể phủ định tách rời hoặc lỗi mã hóa (`did n't`, `didnt`, `didn__ç_é_`...) về dạng chuẩn `not` (`ca n't` $\rightarrow$ `can not`, `wo n't` $\rightarrow$ `will not`), loại bỏ phần lỗi mã hóa ký tự (`__ç_é_`) và gạch dưới thừa, đồng thời sinh các cột nhãn `urgent`, `sentiment` và cột `split`. Bảng review sạch có kích thước **`20.491` dòng $\times$ `5` cột**, lưu tại `data/processed/reviews_clean.parquet` và `.csv`.
3. **Từ điển cảm xúc Hu & Liu (`src/lexicon/`):** gồm `2.006` từ tích cực (`positive.txt`) và `4.783` từ tiêu cực (`negative.txt`) theo từ điển Hu và Liu (KDD 2004). Đây là nguồn từ điển cố định, không tinh chỉnh theo dữ liệu dự án, dùng để tính 4 đặc trưng bổ sung cho bài toán `so_sao`.

### 1.3.2. Các nhóm cột dùng làm đặc trưng cho mô hình

Toàn bộ các phép biến đổi có học thống kê từ dữ liệu đều đặt trong `Pipeline` của từng mô hình (`src/features.py`, `src/tasks.py`) và chỉ fit trên tập train.

**Nhóm đặc trưng của 3 bài toán đơn đặt phòng (`xac_suat_huy`, `thoi_diem_huy`, `luat_rui_ro_huy`):**

| Nhóm đặc trưng | Tên cột trong hệ thống | Vai trò và xử lý trong Pipeline | Số bài áp dụng |
| :--- | :--- | :--- | :--- |
| Biến số cơ bản (`NUM_FEATURES`, `11` cột) | `lead_time`, `adr`, `previous_cancellations`, `previous_bookings_not_canceled`, `total_of_special_requests`, `total_nights`, `total_guests`, `has_children`, `has_agent`, `has_company`, `is_repeated_guest` | Với mô hình cây/rừng (`TREE_ALGOS`), giữ nguyên giá trị gốc (`passthrough`). Không dùng `IQRClipper` hay `StandardScaler`. | Cả 3 bài đơn đặt phòng |
| Biến phân loại (`CAT_FEATURES`, `8` cột) | `deposit_type`, `market_segment`, `distribution_channel`, `customer_type`, `hotel`, `arrival_date_month`, `meal`, `reserved_room_type` | Mã hóa one-hot (`OneHotEncoder(handle_unknown="ignore")`). | Cả 3 bài đơn đặt phòng |
| Quốc gia (`COUNTRY_COL`, `1` cột) | `country` | Điền thiếu bằng `Unknown`, one-hot giữ `11` nhóm (`country_max_categories=11`, gồm 10 quốc gia phổ biến nhất trên train và nhóm gộp `country_infrequent_sklearn`). | Cả 3 bài đơn đặt phòng |
| Nhóm thêm `them_dai_ly` (`1` cột) | `agent_id` | One-hot giữ `21` nhóm (`agent_max_categories=21`, gồm 20 mã đại lý phổ biến nhất trên train hoặc `Khong_co` và nhóm gộp `agent_id_infrequent_sklearn`). | Chỉ bật mặc định ở `xac_suat_huy` |
| Nhóm thêm `them_lich` (`4` cột) | `arrival_dow`, `booking_dow`, `arrival_date_week_number`, `stays_in_weekend_nights` | Thứ trong tuần của ngày đến/ngày đặt, tuần trong năm và số đêm cuối tuần; giữ nguyên giá trị số. | Chỉ bật mặc định ở `xac_suat_huy` |

Sau khi mã hóa one-hot các cột phân loại trên tập train, số chiều đầu vào thực tế là **`94` cột đặc trưng** cho `xac_suat_huy` (có bật `them_dai_ly` và `them_lich`) và **`69` cột đặc trưng** cho `thoi_diem_huy` và `luat_rui_ro_huy` (không bật hai nhóm trên). Hai nhóm đặc trưng thử nghiệm khác là `them_gia` (`adr_per_guest`, `total_price`) và `them_lich_su` (`previous_bookings`, `previous_cancel_rate`) có mặt trong bảng sạch nhưng mặc định tắt vì không cải thiện điểm validation.

**Nhóm đặc trưng của 5 bài toán phân tích đánh giá (`review_khan`, `cam_xuc`, `so_sao`, `chu_de_phan_nan`, `luat_chu_de`):**

| Bài toán | Phương pháp biểu diễn đầu vào | Kích thước đặc trưng | Ghi chú xử lý |
| :--- | :--- | :---: | :--- |
| `review_khan` | `TfidfVectorizer` (`min_df=2`, `ngram_range=(1, 2)`, `sublinear_tf=True`) | `10.000` | Không loại stop words tiếng Anh để giữ từ phủ định (`not`, `no`, `never`). |
| `cam_xuc` | `TfidfVectorizer` (`min_df=2`, `ngram_range=(1, 2)`, `sublinear_tf=True`) | `10.000` | Không bật nhóm đặc trưng từ điển hay độ dài vì làm giảm `macro-F1` validation. |
| `so_sao` | `TfidfVectorizer` (`min_df=2`, `ngram_range=(1, 2)`, `sublinear_tf=False`) ghép `them_khen_che` (`ty_le_khen`, `ty_le_che`, `lan_lon_khen_che`, `can_bang_khen_che`) | `10.004` | `4` đặc trưng Hu & Liu được chia theo phân vị `99%` của trị tuyệt đối trên train rồi cắt về $[-1, 1]$ (`TextFeatures`). |
| `chu_de_phan_nan` | `TfidfVectorizer` (`min_df=5`, `stop_words="english"`) trên các review `Rating <= 2`, chuyển ma trận đặc | `1.000` | Loại stop words để các thành phần chính tập trung vào nội dung phàn nàn thay vì từ phổ biến. |
| `luat_chu_de` | Đầu ra biến đổi từ `chu_de_phan_nan` (`PC1..PC8`) | `8` | Đầu vào là điểm PCA không chuẩn hóa thêm. |

### 1.3.3. Bảng dữ liệu theo đêm (`du_bao_phong_k7`, `du_bao_phong_k14`, `du_bao_phong_k30`)

Khác với các bài toán ở mức từng đơn, bảng theo đêm (`src/nightly.py`) được dựng từ dữ liệu thô **chưa bỏ trùng** (`119.390` dòng), bởi nhiều dòng giống hệt nhau trong dữ liệu thô đại diện cho nhiều phòng của cùng một đoàn; nếu bỏ trùng sẽ khiến số phòng có khách trung bình bị thiếu hụt (chỉ còn `82,0%` ở `City Hotel` và `90,6%` ở `Resort Hotel`). Mỗi đơn có `total_nights > 0` được trải thành các dòng theo từng đêm lưu trú từ `15/07/2015` đến `31/08/2017` cho hai khách sạn (`1.558` dòng), sau đó loại bỏ `21` đêm bất thường của `City Hotel` trong giai đoạn `15/07/2015–04/08/2015` (giai đoạn hệ thống mới bắt đầu ghi nhận dữ liệu, chỉ `6–64` phòng/đêm giữa mùa cao điểm). Kết quả thu được **`1.537` dòng $\times$ `22` cột** (lưu đệm tại `data/cache/nightly.parquet`), gồm:

- Cột định danh và nhãn mục tiêu: `hotel`, `night`, `occupied_rooms` (số phòng của đơn có `is_canceled = 0` trong đêm đó), `split`.
- Cột lịch sử đặt phòng và hủy kỳ vọng theo các độ trễ $k \in \{7, 14, 21, 28, 30, 37, 44\}$: `otb_k` (số phòng đang được giữ tại thời điểm cách đêm $d$ đúng $k$ ngày, tức đặt trước/đúng $d - k$ và chưa hủy trước $d - k$) và `exp_cancel_k` (tổng xác suất hủy từ mô hình `xac_suat_huy` đã chốt của các đơn đang nằm trong `otb_k` nhưng chưa đến tính đến ngày $d - k$).
- Cột lịch: `day_of_week`, `is_weekend` (bằng `1` cho đêm thứ Bảy và Chủ nhật), `month`, `year`.

Tại mỗi chân trời $k \in \{7, 14, 30\}$, mô hình Ridge sử dụng đúng **`27` cột đặc trưng** sau chuẩn hóa và one-hot: `6` biến số (`otb_k`, `otb_{k+7}`, `otb_{k+14}`, `exp_cancel_k`, `is_weekend`, `year` qua `StandardScaler`) và `3` biến phân loại (`hotel`, `day_of_week`, `month` qua `OneHotEncoder`).

### 1.3.4. Dữ liệu người dùng nhập khi chạy ứng dụng

Khi vận hành thực tế trên ứng dụng desktop `app/hotel_app.py`, người dùng cung cấp dữ liệu đầu vào theo các màn hình tương ứng:

- **Màn hình `Đơn sắp đến` và `Dự báo phòng`:** người dùng mở một tệp CSV chứa danh sách đơn đặt phòng có cùng cấu trúc cột với `hotel_bookings.csv` (không bắt buộc có `reservation_status` hay `is_canceled`) và nhập ngày mốc `"Tính từ ngày (ngày/tháng/năm)"`. Hệ thống tự động suy dẫn các đặc trưng ngày đặt, tổng đêm, tổng khách và tính chuỗi `hold_0`, `hold_7`, `hold_14`, `exp_cancel` cho `30` đêm tiếp theo sau ngày mốc.
- **Màn hình `Kiểm tra một đơn`:** người dùng nhập trực tiếp thông tin của một đơn lẻ qua `21` ô nhập liệu/lựa chọn chia thành 3 nhóm: *Kỳ lưu trú* (`hotel`, ngày/tháng/năm đến, số đêm trong tuần, số đêm cuối tuần, loại phòng `reserved_room_type`, bữa ăn `meal`), *Khách* (`adults`, `children`, mã quốc gia 3 chữ cái `country`, loại khách `customer_type`, `previous_cancellations`, `total_of_special_requests`), và *Đặt phòng* (`lead_time`, `adr`, `deposit_type`, `market_segment`, `distribution_channel`, `agent`, `company`). Sáu cột ít thay đổi hoặc thuộc nhóm không sử dụng chính (`babies`, `previous_bookings_not_canceled`, `is_repeated_guest`, `booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`) được ứng dụng gán cố định bằng `0`.
- **Màn hình `Tổng hợp đánh giá`:** người dùng tải tệp CSV có chứa cột `Review` (nội dung đánh giá bằng tiếng Anh).
- **Màn hình `Kiểm tra một đánh giá`:** người dùng nhập trực tiếp nội dung một đoạn đánh giá bằng tiếng Anh vào khung văn bản để phân tích tức thời.

## 1.4. Kết quả đầu ra

Kết quả đầu ra của hệ thống được tổ chức ở hai tầng: đầu ra trực tiếp của từng mô hình học máy và đầu ra nghiệp vụ hiển thị trên giao diện `app/hotel_app.py`.

Ở tầng mô hình, với mỗi bài toán con, hệ thống xuất ra giá trị dự đoán tương ứng: xác suất hủy $P(\text{hủy})$ đã hiệu chỉnh Platt của `xac_suat_huy`; phân phối xác suất 3 thời điểm hủy $P(\text{Som}\mid\text{hủy})$, $P(\text{Vua}\mid\text{hủy})$, $P(\text{Sat\_ngay}\mid\text{hủy})$ của `thoi_diem_huy`; mã của một trong `16` lá (cây độ sâu `4`) từ `luat_rui_ro_huy`; số phòng có khách dự báo ở mốc $7, 14, 30$ ngày của `du_bao_phong_k*`; xác suất cần phản hồi gấp $P(\text{khẩn})$ từ `review_khan`; xác suất 3 mức cảm xúc từ `cam_xuc`; số sao ước tính bị cắt về đoạn $[1, 5]$ từ `so_sao`; điểm chiếu lên `8` thành phần chính (`PC1..PC8`) từ `chu_de_phan_nan`; và hệ số ảnh hưởng của từng chủ đề đến nhãn khẩn từ `luat_chu_de`.

Ở tầng nghiệp vụ (`src/revenue.py` và `app/hotel_app.py`), các đầu ra mô hình được chuyển đổi thành chỉ số quản trị và bảng biểu hành động:

- **Định lượng giá trị và rủi ro trên từng đơn đặt phòng:**
  - Giá trị danh nghĩa của đơn: $\text{value} = \text{adr} \times \text{total\_nights}$ (tính bằng EUR).
  - Doanh thu kỳ vọng và tiền có thể mất:
    $$\text{expected} = \begin{cases} \text{value}, & \text{nếu } \text{deposit\_type} = \text{Non Refund} \\ (1 - P(\text{hủy})) \cdot \text{value}, & \text{ngược lại} \end{cases}$$
    $$\text{at\_risk} = \begin{cases} 0, & \text{nếu } \text{deposit\_type} = \text{Non Refund} \\ P(\text{hủy}) \cdot P(\text{Sát ngày} \mid \text{hủy}) \cdot \text{value}, & \text{ngược lại} \end{cases}$$
  - Mức rủi ro theo xác suất hủy đã hiệu chỉnh: `Thấp` nếu $P \le 0,3536$; `Cao` nếu $P \ge 0,6538$; `Trung bình` nếu nằm giữa hai ngưỡng.
  - Việc nên làm lấy từ bảng lá của cây `luat_rui_ro_huy` theo bộ quy tắc `LEAF_ACTION_RULES` trong `src/config.py`: các nhóm hành động gồm *"Liên hệ trưởng đoàn / đại lý xác nhận danh sách"*, *"Đề nghị yêu cầu đặt cọc"*, *"Gọi điện xác nhận"*, *"Gửi email / SMS nhắc xác nhận"* và *"Không cần hành động"*. Cần lưu ý rằng mức rủi ro hiển thị lấy từ `xac_suat_huy` còn việc nên làm lấy từ lá của `luat_rui_ro_huy` nên ở một số đơn cụ thể, hai đầu ra này có thể không cùng mức phân loại.
- **Dự báo công suất và hạn mức nhận thêm phòng (`forecast_upcoming`):** với mỗi đêm trong `30` đêm tiếp theo (cách ngày mốc $h$ ngày), hệ thống chọn mô hình có mốc $k$ lớn nhất sao cho $k \le h$ (khi $h < 7$ thì xấp xỉ bằng mô hình $k = 7$), từ đó tính số phòng dự báo, số phòng còn trống ($C - \text{dự báo}$) và số đơn an toàn có thể nhận thêm:
  $$\text{can\_accept} = \max\left(0,\ \left\lfloor C - \text{dự báo} - \text{MAE} \right\rfloor\right)$$
  trong đó $C$ là sức chứa ước tính theo phân vị `99%` trên tập train (`City Hotel`: `225`, `Resort Hotel`: `184`) và $\text{MAE}$ lấy từ tập validation (`mae_source = val`). Kết quả hiển thị dưới dạng bảng chi tiết và biểu đồ đường `30` đêm tới cho cả hai khách sạn; danh sách đơn ở màn hình `Đơn sắp đến` cũng có thể xuất ra tệp CSV.
- **Tổng hợp và giải thích đánh giá khách hàng:** màn hình `Tổng hợp đánh giá` thống kê tỷ lệ 3 mức cảm xúc, lọc các đánh giá có $P(\text{khẩn}) \ge 0,5211$ sắp xếp theo mức khẩn giảm dần, đồng thời tổng hợp các đánh giá `Tieu_cuc` vào chủ đề có điểm PCA lớn nhất và sắp xếp thứ tự ưu tiên xử lý theo tích $\text{số review} \times \text{mức ảnh hưởng}$ (mức ảnh hưởng chuẩn hóa từ `luat_chu_de`: `PC6 = 0,431`, `PC2 = 0,387`, `PC7 = 0,111`, `PC8 = 0,071`, các thành phần khác bằng `0`). Màn hình `Kiểm tra một đánh giá` hiển thị cảm xúc dự đoán kèm phân bố xác suất, mức khẩn, số sao ước tính và bảng 10 từ khóa/đặc trưng có đóng góp lớn nhất đến số sao.

## 1.5. Mục tiêu cần đạt

Mục tiêu kỹ thuật của dự án được xác định cụ thể theo đặc thù từng bài toán, gắn liền với chỉ số đánh giá chính trên tập validation để tránh tình trạng chỉ số đánh lừa khi dữ liệu mất cân bằng:

1. **Đạt hiệu năng vượt các mốc cơ sở (`dummy`) bằng chỉ số phù hợp với bản chất dữ liệu:**
   - Với `xac_suat_huy` và `luat_rui_ro_huy`: dùng **`F1` lớp Hủy** làm chỉ số chính vì tỷ lệ hủy chỉ là `27,5%` (mô hình chỉ đoán *"không hủy"* đã đạt độ chính xác tổng thể `72,5%` nhưng không bắt được đơn hủy nào). Riêng `luat_rui_ro_huy` phải giữ được cấu trúc cây nông (`max_depth = 4`, mỗi lá $\ge 200$ đơn, tổng `16` lá) để nhân viên vận hành đọc hiểu được quy tắc.
   - Với `thoi_diem_huy`, `cam_xuc` và `luat_chu_de`: dùng **`macro-F1`** vì các lớp có kích thước chênh lệch đáng kể (ví dụ lớp `Trung_lap` chỉ chiếm `10,7%`, lớp `Tich_cuc` chiếm `73,7%`; lớp `Sat_ngay` chiếm `19,8%`, lớp `Som` chiếm `53,5%`; lớp `urgent` chiếm `15,7%`), `macro-F1` đánh trọng số ngang nhau cho mọi lớp để mô hình không bỏ rơi lớp thiểu số.
   - Với `review_khan`: dùng **`PR-AUC`** vì lớp khẩn chỉ chiếm `15,7%`; `PR-AUC` đo chất lượng xếp hạng các phản ánh tiêu cực khẩn ở phần đầu danh sách độc lập với ngưỡng cắt xác suất.
   - Với `du_bao_phong_k7`, `du_bao_phong_k14`, `du_bao_phong_k30` và `so_sao`: dùng **`MAE`** (sai số tuyệt đối trung bình) vì cùng đơn vị trực tiếp với đại lượng cần dự báo (`phòng` và `sao`), thuận tiện để làm biên an toàn trong công thức `can_accept`.
   - Với `chu_de_phan_nan`: dùng **tỷ lệ phương sai giải thích** (`explained_variance`) của `8` thành phần chính PCA trên ma trận TF-IDF `1.000` chiều.
2. **Đạt yêu cầu hiệu chỉnh và ngưỡng vận hành ở tầng sau mô hình:**
   - Hiệu chỉnh xác suất của `xac_suat_huy` (vì sử dụng `class_weight="balanced"`) sao cho xác suất dự đoán trung bình hội tụ về tỷ lệ hủy thực tế (`27,5%`) và giảm sai số Brier. Chọn được hai ngưỡng phân tầng rủi ro trên validation sao cho nhóm `Cao` đạt precision $\ge 0,80$ và nhóm `Thấp` có tỷ lệ hủy thực $\le 10\%$.
   - Xác định ngưỡng gắn cờ cho `review_khan` trên validation sao cho tỷ lệ bắt đúng đánh giá khẩn (`recall`) đạt ít nhất `90%`.
   - Đảm bảo tính nhất quán chống rò rỉ dữ liệu trong toàn bộ mã nguồn từ khâu làm sạch, trích xuất đặc trưng đến huấn luyện và kiểm định.

## 1.6. Điều kiện và giới hạn

Để kết quả phản ánh đúng khả năng áp dụng thực tế, dự án đặt ra các điều kiện ràng buộc và giới hạn rõ ràng ngay từ đầu:

- **Điều kiện chống rò rỉ dữ liệu và loại bỏ cột sau thời điểm dự đoán:**
  - Ba cột `reservation_status`, `reservation_status_date`, `assigned_room_type` (`LEAK_COLS`) chứa thông tin phát sinh sau khi đơn đặt phòng đã hoàn tất/nhận phòng hoặc đã hủy nên bị xóa khỏi bảng đơn sạch (chỉ dùng `reservation_status` và `reservation_status_date` để gán nhãn `cancel_timing` cho đơn lịch sử và xác định tình trạng giữ phòng tại thời điểm $d - k$ trong bảng theo đêm). Hai cột `agent` và `company` cũng bị xóa sau khi đã trích xuất `has_agent`, `has_company`, `agent_id`.
  - Ba cột thuộc nhóm ghi nhận ở trạng thái cuối của đơn (`CHANGEABLE_FEATURES`: `booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`) bị loại khỏi toàn bộ mô hình chính (`USE_CHANGEABLE = False`). Đặc biệt, phân tích trên tập train cho thấy `5.133` đơn có `required_car_parking_spaces >= 1` đều có tỷ lệ hủy `0,0%`, chứng tỏ cột này gần như chỉ được ghi nhận khi khách đã đến khách sạn.
  - Cột `country` được giữ lại nhưng dự án ghi nhận rõ giới hạn: cột này có khả năng được nhân viên cập nhật lại khi khách nhận phòng, tuy nhiên dữ liệu gốc không có thông tin để kiểm chứng thời điểm ghi nhận.
- **Quy tắc chia tập và nguyên tắc đánh giá:**
  - Hệ thống chia cứng một lần theo tỷ lệ `70% / 15% / 15%` (`random_state = 42`). Bảng đơn đặt phòng được chia theo **nhóm đơn giống hệt nhau ở mọi đặc trưng cơ sở** (11 biến số, 8 biến phân loại và `country`; `5.650` đơn thuộc `2.452` nhóm, chiếm `6,5%` tập sạch) để không một đơn nào ở tập validation hoặc test trùng toàn bộ đặc trưng cơ sở với đơn trong tập train, đồng thời phân tầng theo nhãn gộp `Khong_huy / Som / Vua / Sat_ngay` (`61.051` train / `13.090` validation / `13.070` test; riêng `thoi_diem_huy` lọc đơn hủy còn `16.792 / 3.600 / 3.601`). Bảng review phân tầng theo `Rating` (`14.343 / 3.074 / 3.074`; riêng PCA lọc 1–2 sao còn `2.250 / 482 / 482`). Bảng theo đêm chia theo trục thời gian (`train` đến `31/08/2016`: `807` dòng; `validation` `01/09/2016–28/02/2017`: `362` dòng; `test` `01/03/2017–31/08/2017`: `368` dòng).
  - Các tập được tách biệt nghiêm ngặt theo file mã nguồn: các mô hình chỉ học trên `train`; `validate.py` và `finalize.py` chỉ dùng `val` (riêng sức chứa $C$ tính trên `train`). **Kho mã hiện không lưu kết quả trên tập test nên báo cáo chỉ trình bày điểm validation.**
  - Do biến `exp_cancel_k` trong bảng theo đêm được tính từ mô hình `xac_suat_huy` đã chốt, xác suất hủy của những đơn đã nằm trong tập train được dự đoán bởi chính mô hình đã thấy chúng lúc huấn luyện.
- **Các giả định của tầng doanh thu và dự báo:**
  - Giả định mọi phòng hủy ở mức `Som` ($> 30$ ngày) hoặc `Vua` ($8–30$ ngày) đều có thể bán lại được nên không tính vào tiền có thể mất; chỉ các đơn hủy `Sat_ngay` ($\le 7$ ngày hoặc `No-Show`) mới gây thất thu.
  - Giả định khoản cọc của các đơn `Non Refund` giữ lại toàn bộ giá trị đơn, do đó đặt doanh thu kỳ vọng bằng giá trị đơn và tiền có thể mất bằng `0`.
  - Dự báo cho các đêm cách hiện tại $h < 7$ ngày sử dụng xấp xỉ mô hình mốc $k = 7$; trên danh sách đơn sắp đến do người dùng tải lên, hàm `upcoming_night_features` xấp xỉ các biến `hold` vì tệp CSV hiện hành chỉ gồm các đơn còn hiệu lực tại thời điểm chạy phần mềm.
- **Giới hạn về phạm vi dữ liệu và ngôn ngữ:**
  - Dữ liệu đặt phòng giới hạn trong giai đoạn `2015–2017` của hai khách sạn `City Hotel` và `Resort Hotel`. Vì mô hình dự báo phòng sử dụng đặc trưng `year` và `month`, hệ thống không tự động ngoại suy tin cậy sang các năm xa hơn hoặc các khách sạn có quy mô khác.
  - Toàn bộ chức năng phân tích đánh giá chỉ hỗ trợ **tiếng Anh**; ở màn hình `Kiểm tra một đánh giá`, khi văn bản nhập vào không chứa từ nào thuộc từ vựng TF-IDF của `cam_xuc`, ứng dụng từ chối phân tích để tránh trả về kết quả vô nghĩa. Quy tắc sửa lỗi phủ định thiếu dấu nháy (`didnt`, `cant`...) sử dụng danh sách động từ cố định nên không bao quát mọi lỗi chính tả tự do khác.
