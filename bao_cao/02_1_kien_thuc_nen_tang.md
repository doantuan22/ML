# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ MÔ HÌNH LIÊN QUAN

## 2.1. Kiến thức nền tảng

Chương này trình bày các khái niệm, phương pháp tiền xử lý, hàm mất mát, kỹ thuật tối ưu hóa và chỉ số đánh giá được cài đặt trực tiếp trong hệ thống máy học hỗ trợ vận hành khách sạn.

---

### 2.1.1. Học có giám sát và học không giám sát gắn với 11 bài toán của dự án

Hệ thống gồm **11 bài toán** chia thành hai nhóm chính theo bài toán học máy (`src/tasks.py`):

#### a) Học có giám sát (Supervised Learning)

Mô hình học ánh xạ từ ma trận đặc trưng đầu vào $X \in \mathbb{R}^{m \times n}$ sang nhãn mục tiêu $y$ đã biết trên tập huấn luyện ($m$ là số mẫu, $n$ là số đặc trưng):

- **Phân loại nhị phân (Binary Classification, $y \in \{0, 1\}$):** Dự đoán xác suất thuộc lớp dương $P(y = 1 \mid x)$ và phân lớp theo ngưỡng. Dự án có 4 bài:
  1. `xac_suat_huy`: Dự đoán xác suất đơn đặt phòng bị hủy (`is_canceled` $\in \{0, 1\}$) từ thông tin biết lúc đặt.
  2. `luat_rui_ro_huy`: Phân nhóm rủi ro hủy (`is_canceled` $\in \{0, 1\}$) thành các luật ngắn đọc được để gắn hành động vận hành.
  3. `review_khan`: Gắn cờ đánh giá (review) cần phản hồi gấp (`urgent` $= 1$ khi `Rating <= 2`, ngược lại $0$).
  4. `luat_chu_de`: Từ điểm 8 chủ đề phàn nàn, dự đoán xác suất review thuộc nhóm khẩn (`urgent` $\in \{0, 1\}$) nhằm lượng hóa chủ đề nào kéo điểm xuống.

- **Phân loại đa lớp (Multiclass Classification, $y \in \{c_1, \dots, c_K\}$, $K = 3$):** Dự đoán phân phối xác suất trên $K$ lớp rời rạc và chọn lớp có xác suất lớn nhất. Dự án có 2 bài:
  5. `thoi_diem_huy`: Trên tập đơn đã hủy (`is_canceled == 1`), phân loại thời điểm hủy theo khoảng cách từ ngày hủy đến ngày đến dự kiến (`cancel_timing`): `Som` ($> 30$ ngày), `Vua` ($8\text{–}30$ ngày), `Sat_ngay` ($\le 7$ ngày hoặc `No-Show`).
  6. `cam_xuc`: Phân loại cảm xúc review thành 3 mức (`sentiment`): `Tieu_cuc` (`Rating` $1\text{–}2$), `Trung_lap` (`Rating` $= 3$), `Tich_cuc` (`Rating` $4\text{–}5$).

- **Hồi quy (Regression, $y \in \mathbb{R}$):** Dự đoán giá trị số liên tục. Dự án có 4 bài:
  7. `du_bao_phong_k7`: Dự báo số phòng có khách (`occupied_rooms`) của từng khách sạn trước 7 ngày.
  8. `du_bao_phong_k14`: Dự báo số phòng có khách trước 14 ngày.
  9. `du_bao_phong_k30`: Dự báo số phòng có khách trước 30 ngày.
  10. `so_sao`: Dự đoán số sao (`Rating`, thực chất là bài hồi quy có cắt đầu ra về đoạn $[1, 5]$ qua `ClipRegressor` trong `src/features.py`).

#### b) Học không giám sát (Unsupervised Learning)

Dữ liệu đầu vào chỉ gồm đặc trưng $X$, không sử dụng nhãn mục tiêu ($y = \text{None}$) để tự khám phá cấu trúc tiềm ẩn:

11. `chu_de_phan_nan`: Giảm chiều ma trận TF-IDF của các review tiêu cực ($1\text{–}2$ sao) xuống $k = 8$ thành phần chính trực giao (`PC1` đến `PC8`) bằng PCA, phục vụ trích xuất nhóm chủ đề phàn nàn và làm đầu vào cho bài `luat_chu_de`.

---

### 2.1.2. Chia tập train / validation / test và phòng chống rò rỉ dữ liệu

#### a) Chiến lược chia tập dữ liệu

Hệ thống áp dụng cách chia cứng theo tỷ lệ **70% train / 15% validation / 15% test** (`RANDOM_STATE = 42` trong `src/config.py`, không dùng cross-validation). Cụ thể qua hàm `three_way_split` (`src/clean.py`), tập test ($15\%$) được tách trước, sau đó tập validation ($0,15 / (1 - 0,15)$ phần còn lại) được tách từ phần còn lại:

- **Bảng đơn đặt phòng (`bookings_clean`, 87.211 đơn $\times$ 44 cột):** Chia theo nhóm các đơn giống hệt nhau trên toàn bộ đặc trưng cơ sở (`NUM_FEATURES + CAT_FEATURES + [COUNTRY_COL]`) để cả nhóm đi cùng một tập, đồng thời phân tầng (`stratify`) theo nhãn gộp 4 giá trị `Khong_huy / Som / Vua / Sat_ngay` (`split_bookings`). Kết quả: **61.051 train / 13.090 validation / 13.070 test**. Riêng bài `thoi_diem_huy` lọc các đơn đã hủy (`is_canceled == 1`), giữ đúng phân chia tập tương ứng: **16.792 train / 3.600 validation / 3.601 test**.
- **Bảng review (`reviews_clean`, 20.491 dòng $\times$ 5 cột):** Phân tầng theo `Rating` ($1\text{–}5$), cho **14.343 train / 3.074 validation / 3.074 test** (`split_reviews`). Riêng bài `chu_de_phan_nan` lọc các review $1\text{–}2$ sao (`urgent == 1`): **2.250 train / 482 validation / 482 test**.
- **Bảng theo đêm (`nightly`, 1.537 dòng $\times$ 22 cột):** Dựng từ dữ liệu đơn **chưa bỏ trùng** (vì các dòng giống hệt nhau thường là nhiều phòng thuộc cùng một đoàn khách, cần tính đủ số phòng thực tế) và loại bỏ 21 đêm bất thường của City Hotel giai đoạn 15/7/2015–4/8/2015. Dữ liệu chuỗi thời gian được chia theo thứ tự thời gian (`time_split` trong `src/tasks.py`): **807 dòng train** (đến 31/8/2016), **362 dòng validation** (1/9/2016–28/2/2017) và **368 dòng test** (1/3/2017–31/8/2017).

#### b) Vai trò từng tập và cơ chế chống rò rỉ dữ liệu

- **Tập train:** Học tham số mô hình và fit mọi phép biến đổi thống kê (`StandardScaler`, `IQRClipper`, gộp nhóm hiếm `OneHotEncoder`, từ điển và IDF của `TfidfVectorizer`, ngưỡng chuẩn hóa `TextFeatures`, ma trận thành phần chính `PCA`, bảng lá–hành động và phân vị sức chứa $99\%$).
- **Tập validation:** Dùng để chọn siêu tham số, so sánh lựa chọn thuật toán, hiệu chỉnh xác suất bài `xac_suat_huy`, chọn ngưỡng rủi ro và ngưỡng khẩn (`src/finalize.py`), và lấy biên an toàn `MAE` tạm thời (`mae_source = val`).
- **Tập test:** Độc lập với quá trình huấn luyện và lựa chọn mô hình. Kho mã hiện không lưu kết quả trên tập test nên báo cáo chỉ trình bày điểm validation.

Hệ thống áp dụng nhiều lớp kiểm soát rò rỉ dữ liệu (được kiểm chứng tự động qua **32 kiểm thử đều qua** trong `tests/test_no_leakage.py`):
1. **Loại bỏ cột lộ đáp án và cột trạng thái cuối:** Xóa `reservation_status`, `reservation_status_date`, `assigned_room_type` (`LEAK_COLS`), cũng như `agent`, `company` sau khi tạo `has_agent`, `has_company`, `agent_id`. Ba cột ghi ở trạng thái cuối của đơn (`booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`) bị loại khỏi bản chính (`USE_CHANGEABLE = False`).
2. **Bỏ trùng trước khi chia và giữ nguyên nhóm trùng đặc trưng:** Bỏ 31.994 dòng trùng hoàn toàn trên 32 cột thô trước khi chia; đồng thời giữ 5.650 đơn (2.452 nhóm) trùng bộ đặc trưng cơ sở vào cùng một tập để tránh đánh giá mô hình trên những đơn nó đã thấy lúc train.
3. **Đóng gói toàn bộ biến đổi thống kê trong `Pipeline`:** Mọi tham số thống kê chỉ được ước lượng trên tập train rồi áp dụng nguyên vẹn lên tập validation/test.
4. **Chia theo thời gian cho dữ liệu chuỗi đêm:** Mọi đêm validation đều đứng sau train và mọi đêm test đều đứng sau validation, không dùng thông tin tương lai.
5. **Các lưu ý thực tế:** Cột `country` trong bộ dữ liệu gốc có thể được nhân viên cập nhật khi khách nhận phòng; ngoài ra trong bảng theo đêm, biến `exp_cancel_k` của các đơn train được tính bằng mô hình `xac_suat_huy` đã chốt (tức mô hình đã thấy đơn đó lúc train).

---

### 2.1.3. Các kỹ thuật tiền xử lý dữ liệu

#### a) Mã hóa One-Hot và gộp nhóm hiếm

Các thuộc tính phân loại danh định không có thứ tự được biểu diễn bằng vector nhị phân $0/1$ qua `OneHotEncoder` (`src/features.py`): mỗi giá trị rời rạc ứng với một cột, bằng $1$ nếu mẫu mang giá trị đó và $0$ ở các cột còn lại.

- Với các cột ít nhóm (`CAT_FEATURES` và `NIGHT_CAT`), dùng `OneHotEncoder(handle_unknown="ignore")`.
- Với các cột có nhiều giá trị như `country` (trước đó điền giá trị thiếu bằng `"Unknown"` qua `SimpleImputer`) và `agent_id` (khi bật `them_dai_ly=True`), cài đặt `OneHotEncoder(max_categories=..., handle_unknown="infrequent_if_exist")` với `COUNTRY_MAX_CATEGORIES = 11` và `AGENT_MAX_CATEGORIES = 21`. Cách này giữ lại tối đa $K - 1$ nhóm xuất hiện nhiều nhất trên tập train ($10$ quốc gia và $20$ đại lý), gộp toàn bộ các nhóm hiếm hoặc chưa từng gặp ở tập mới vào một cột chung (`infrequent_sklearn`), hạn chế bùng nổ chiều dữ liệu và overfit.

#### b) Chuẩn hóa StandardScaler

Với các đặc trưng số đầu vào của mô hình tuyến tính, `StandardScaler` đưa từng cột $j$ về trung bình $0$ và độ lệch chuẩn $1$:

$$x'_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

trong đó $\mu_j = \frac{1}{m}\sum_{i=1}^m x_{ij}$ và $\sigma_j = \sqrt{\frac{1}{m}\sum_{i=1}^m (x_{ij} - \mu_j)^2}$ được tính duy nhất trên tập train.

Trong dự án, `StandardScaler` được dùng trong `night_preprocessor` cho cả 3 bài `du_bao_phong_k7/k14/k30` và trong pipeline tuyến tính của bảng đơn (`booking_preprocessor(linear=True)`). Việc đưa các đặc trưng về cùng thang đo giúp thuật toán gradient descent hội tụ ổn định và giúp các hệ số điều chuẩn L1/L2 tác động công bằng lên mọi biến.

#### c) Cắt ngoại lệ theo tứ phân vị (IQRClipper)

Lớp `IQRClipper` (`src/features.py`) tính tứ phân vị $Q_1$ (phân vị 25%) và $Q_3$ (phân vị 75%) trên tập train, xác định khoảng tứ phân vị $\mathrm{IQR} = Q_3 - Q_1$ và hai ngưỡng với $k = 1,5$ (`IQR_K = 1.5`):

$$\text{lo}_j = Q_1 - k \cdot \mathrm{IQR}, \qquad \text{hi}_j = Q_3 + k \cdot \mathrm{IQR}$$

Mọi giá trị vượt ngoài đoạn $[\text{lo}_j, \text{hi}_j]$ được cắt (clip) về biên:

$$x'_{ij} = \min\!\left(\max(x_{ij},\, \text{lo}_j),\, \text{hi}_j\right)$$

**Phạm vi áp dụng trong dự án:** `IQRClipper` **chỉ được dùng trong pipeline tuyến tính của bảng đơn** (`booking_preprocessor(linear=True)`) cho 3 cột `IQR_COLS = ["lead_time", "adr", "total_nights"]` (cột `days_in_waiting_list` không cắt vì $Q_1 = Q_3 = 0 \Rightarrow \mathrm{IQR} = 0$). Đối với **các mô hình cây đã chốt (`xac_suat_huy` và `thoi_diem_huy` dùng Random Forest; `luat_rui_ro_huy` dùng Decision Tree), hệ thống KHÔNG dùng `IQRClipper` cũng như KHÔNG dùng `StandardScaler`** (`booking_preprocessor(linear=False)` giữ nguyên giá trị gốc qua `"passthrough"`), vì mô hình dựa trên cây chia theo ngưỡng thứ tự, không nhạy với thang đo và cần giữ nguyên các ngưỡng giá trị cao có tín hiệu hủy thực tế.

#### d) TF-IDF (công thức chuẩn scikit-learn) và n-gram

Trước khi trích xuất đặc trưng văn bản, `normalize_text` (`src/clean.py`) chuyển chữ thường, sửa các lỗi mã hóa dấu nháy và đưa mọi dạng phủ định rời/dính (`did n't`, `didnt`, `didn__ç_é_`, `ca n't`, `wo n't`) về dạng chuẩn (`did not`, `can not`, `will not`). Riêng 3 bài `review_khan`, `cam_xuc`, `so_sao` không loại danh sách `stop_words='english'` vì danh sách này xóa các từ phủ định quan trọng (`not`, `no`, `never`); ngược lại bài `chu_de_phan_nan` sử dụng `stop_words='english'` để các thành phần chính không bị từ phổ biến chi phối.

`TfidfVectorizer` của `scikit-learn` (`smooth_idf=True`, `norm='l2'`) chuyển văn bản $d$ thành vector số theo các bước sau:

1. **Tần suất từ (TF):** Đặt $\mathrm{tf}(t, d)$ là số lần từ/cụm từ $t$ xuất hiện trong văn bản $d$. Khi bật `sublinear_tf=True` (dùng cho `review_khan` và `cam_xuc`; tắt ở `so_sao` và `chu_de_phan_nan`), tần suất được nén logarit:
   $$\mathrm{tf}_{\text{sub}}(t, d) = \begin{cases} 1 + \ln\bigl(\mathrm{tf}(t, d)\bigr) & \text{nếu } \mathrm{tf}(t, d) > 0 \\ 0 & \text{nếu } \mathrm{tf}(t, d) = 0 \end{cases}$$

2. **Nghịch đảo tần suất văn bản (IDF):** Tính trên $m$ văn bản tập train, với $\mathrm{df}(t)$ là số văn bản chứa $t$:
   $$\mathrm{idf}(t) = \ln\!\left(\frac{1 + m}{1 + \mathrm{df}(t)}\right) + 1$$

3. **Trọng số và chuẩn hóa L2:** Tính $v_{d, t} = \mathrm{tf}(t, d) \cdot \mathrm{idf}(t)$ (hoặc dùng $\mathrm{tf}_{\text{sub}}$) rồi chuẩn hóa độ dài vector về chuẩn L2 bằng $1$:
   $$x_{d, t} = \frac{v_{d, t}}{\sqrt{\sum_{t'} v_{d, t'}^2}}$$

**n-gram:** Tham số `ngram_range=(1, 2)` (`ngram_max = 2` ở `review_khan`, `cam_xuc`, `so_sao`) trích xuất đồng thời từ đơn (unigram) và cụm 2 từ liên tiếp (bigram, chẳng hạn `"not stay"`, `"not recommend"`, `"great hotel"`), giúp mô hình tuyến tính nhận diện trực tiếp các cụm phủ định. Từ vựng được lọc với `min_df = 2` và giới hạn `max_features = 10.000` (riêng `chu_de_phan_nan` dùng unigram, `min_df = 5`, `max_features = 1.000`).

#### e) Từ điển khen–chê và đặc trưng thống kê review

Hệ thống tích hợp bộ từ điển cảm xúc Hu & Liu (`src/lexicon/positive.txt` gồm **2.006 từ khen**, `src/lexicon/negative.txt` gồm **4.783 từ chê**; cố định, không học từ dữ liệu dự án). Hàm `review_stats` (`src/features.py`) tách các từ trong một review thành dãy có $n = \max(\text{số từ}, 1)$ phần tử, đếm số từ khen ($\mathrm{pos}$) và số từ chê ($\mathrm{neg}$). Nhóm đặc trưng `them_khen_che` (được bật ở bài `so_sao`) gồm 4 chỉ số:

$$\text{ty\_le\_khen} = \frac{\mathrm{pos}}{n}, \qquad \text{ty\_le\_che} = \frac{\mathrm{neg}}{n}$$

$$\text{lan\_lon\_khen\_che} = \frac{\min(\mathrm{pos}, \mathrm{neg})}{n}, \qquad \text{can\_bang\_khen\_che} = \frac{\mathrm{pos} - \mathrm{neg}}{\max(\mathrm{pos} + \mathrm{neg}, 1)}$$

Lớp `TextFeatures` chia mỗi cột thống kê cho phân vị $99\%$ của trị tuyệt đối tính trên tập train rồi cắt về $[-1, 1]$ để đồng nhất thang đo với vector TF-IDF trước khi ghép ngang (nâng tổng chiều bài `so_sao` từ $10.000$ lên $10.004$). Hai nhóm thử nghiệm khác (`them_phu_dinh` với tập `NEGATIONS = {"not", "no", "never"}` và `them_do_dai` là $\ln(1 + \text{số từ})$) cũng được cài đặt nhưng không bật mặc định vì không cải thiện thêm kết quả validation.

---

### 2.1.4. Độ hỗn loạn Entropy / Gini và Gain trong cây quyết định

Trong `src/train_decision_tree.py`, tại một tập dữ liệu $S$ ở nút đang xét gồm $K$ lớp, gọi $p_c$ là tỷ lệ mẫu thuộc lớp $c$ trong $S$ (nếu `class_weight="balanced"`, $p_c$ được tính theo tỷ lệ tổng trọng số mẫu của lớp $c$). Hai độ đo độ hỗn loạn được cài đặt là:

$$\mathrm{Entropy}(S) = -\sum_{c=1}^K p_c \log_2(p_c) \qquad (\text{quy ước } 0\log_2 0 = 0)$$

$$\mathrm{Gini}(S) = 1 - \sum_{c=1}^K p_c^2$$

Khi chia tập $S$ theo thuộc tính $A$ tại ngưỡng $t$ thành hai tập con $S_{\text{trái}}$ ($x_A \le t$) và $S_{\text{phải}}$ ($x_A > t$) (tổng quát các tập con $S_v$), mức giảm độ hỗn loạn (Gain) được tính bằng:

- **Information Gain** (khi dùng Entropy):
  $$\mathrm{IG}(S, A) = \mathrm{Entropy}(S) - \sum_v \frac{|S_v|}{|S|} \mathrm{Entropy}(S_v)$$
- **Gini Gain** (khi dùng Gini):
  $$\mathrm{GG}(S, A) = \mathrm{Gini}(S) - \sum_v \frac{|S_v|}{|S|} \mathrm{Gini}(S_v)$$

(với $|S_v| / |S|$ là tỷ lệ số mẫu, hoặc tỷ lệ tổng trọng số nếu dùng `class_weight="balanced"`). Thuật toán chọn thuộc tính và ngưỡng cho Gain lớn nhất; độ quan trọng đặc trưng (`feature_importances_`) là tổng $\frac{w_{\text{nút}}}{w_{\text{gốc}}} \cdot \mathrm{Gain}$ tại các nút chia theo đặc trưng đó, chuẩn hóa để tổng bằng $1$.

---

### 2.1.5. Các hàm mất mát (MSE, BCE, Cross-Entropy)

Trong các mô hình tối ưu bằng gradient descent tự viết (`src/train_ridge.py`, `src/train_lasso.py`, `src/train_logistic.py`, `src/train_softmax.py`):

1. **MSE (Mean Squared Error — Sai số bình phương trung bình):** Dùng cho bài toán hồi quy với $\hat{y}_i = X_i \cdot w + b$:
   $$\mathrm{MSE} = \frac{1}{m}\sum_{i=1}^m (\hat{y}_i - y_i)^2$$
   Trong hàm mục tiêu tối ưu $J$ của `RidgeRegressionGD` và `LassoRegressionGD`, phần mất mát lấy $\frac{1}{2}\mathrm{MSE} = \frac{1}{2m}\sum_{i=1}^m (\hat{y}_i - y_i)^2$ để đạo hàm gọn hệ số $2$ (nhãn $y$ được chuẩn hóa nội bộ trong lúc train và quy đổi hệ số về đơn vị gốc khi hoàn tất).

2. **BCE (Binary Cross-Entropy):** Dùng cho phân loại nhị phân (`LogisticRegressionGD`) với nhãn $y_i \in \{0, 1\}$, xác suất dự đoán $\hat{y}_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}$ ($z_i = X_i \cdot w + b$, cắt $z_i \in [-35, 35]$ và $\hat{y}_i \in [10^{-15}, 1 - 10^{-15}]$):
   $$L_{\text{BCE}} = -\frac{1}{m}\sum_{i=1}^m \left[ y_i \ln(\hat{y}_i) + (1 - y_i)\ln(1 - \hat{y}_i) \right]$$
   Khi có trọng số mẫu $sw_i$, mất mát là trung bình có trọng số:
   $$L_{\text{BCE}} = -\frac{\sum_{i=1}^m sw_i \left[ y_i \ln(\hat{y}_i) + (1 - y_i)\ln(1 - \hat{y}_i) \right]}{\sum_{i=1}^m sw_i}$$

3. **Cross-Entropy đa lớp:** Dùng cho phân loại $K$ lớp (`SoftmaxRegressionGD`), nhãn được mã hóa one-hot $Y \in \{0, 1\}^{m \times K}$, xác suất lớp $k$ là $\hat{y}_{ik} = \frac{e^{z_{ik}}}{\sum_{j=1}^K e^{z_{ij}}}$ (cắt $\hat{y}_{ik} \ge 10^{-15}$):
   $$L_{\text{CE}} = -\frac{\sum_{i=1}^m sw_i \sum_{k=1}^K y_{ik}\ln(\hat{y}_{ik})}{\sum_{i=1}^m sw_i}$$
   (với $sw_i = 1$ khi không cân bằng lớp).

---

### 2.1.6. Gradient descent mini-batch, momentum, lịch learning rate và điều kiện dừng

Bốn mô hình `RidgeRegressionGD`, `LassoRegressionGD`, `LogisticRegressionGD`, `SoftmaxRegressionGD` cùng sử dụng bộ khung tối ưu hóa lặp theo epoch:

- **Mini-batch Gradient Descent:** Đầu mỗi epoch, dữ liệu train được xáo trộn (`shuffle=True`) và chia thành các mini-batch kích thước `batch_size` (mặc định $256$). Trên từng mini-batch, mô hình tính giá trị dự đoán, tính gradient theo tham số và cập nhật ngay, giúp hội tụ nhanh hơn batch thuần và ổn định hơn SGD đơn lẻ.
- **Momentum:** Duy trì vector vận tốc $v_w, v_b$ tích lũy hướng dốc của các bước trước với hệ số quán tính $\beta = \text{momentum}$ (mặc định $0,9$):
  $$v_w \leftarrow \beta \cdot v_w - \eta \cdot dw, \qquad w \leftarrow w + v_w$$
  $$v_b \leftarrow \beta \cdot v_b - \eta \cdot db, \qquad b \leftarrow b + v_b$$
  (khi $\beta = 0$, công thức quy về gradient descent thường; khi `fit_intercept=True`, $b$ mới được cập nhật).
- **Lịch điều chỉnh tốc độ học (`lr_schedule`):**
  - `constant`: Giữ nguyên $\eta$ không đổi qua các epoch (dùng ở `du_bao_phong_k7/k14/k30`).
  - `invscaling`: Giảm dần theo chỉ số epoch $t = 0, 1, \dots$: $\eta_t = \frac{\eta_0}{(t + 1)^{\text{power\_t}}}$ (mặc định $\text{power\_t} = 0,5$).
  - `adaptive`: Giữ nguyên $\eta$ khi hàm theo dõi còn cải thiện; khi có `n_iter_no_change` epoch liên tiếp không cải thiện quá `tol` và $\eta / 5 > 10^{-6}$, hệ thống **chia $\eta$ cho 5** ($\eta \leftarrow \eta / 5$), đặt lại bộ đếm `no_improve = 0` và tiếp tục huấn luyện (dùng ở `review_khan`, `cam_xuc`, `so_sao`, `luat_chu_de`).
- **Điều kiện dừng:** Sau mỗi epoch, mô hình kiểm tra đại lượng theo dõi (`objective` trên train khi `early_stopping=False`, hoặc loss trên phần holdout tách từ train khi `early_stopping=True`; mọi mô hình gradient descent đã chốt đều đặt `early_stopping=False`). Một epoch được xem là tiến bộ nếu $\text{monitor} < \text{best} - \text{tol}$. Thuật toán dừng khi:
  1. Không cải thiện trong `n_iter_no_change` epoch liên tiếp (và không còn giảm được $\eta$ theo `adaptive`) $\to$ kết luận hội tụ (`converged_ = True`).
  2. Giá trị hàm mục tiêu không hữu hạn hoặc vượt $10^{12}$ $\to$ phân kỳ (`diverged_ = True`), phục hồi tham số của epoch tốt nhất trước đó.
  3. Đạt số `epochs` tối đa.

---

### 2.1.7. Điều chuẩn L1 và L2

Điều chuẩn bổ sung đại lượng phạt vào hàm mất mát nhằm tránh quá khớp (overfit):

- **Điều chuẩn L2:** Cộng $\frac{\alpha}{2}\sum_{j=1}^n w_j^2$ vào hàm mục tiêu (hoặc $\alpha \cdot \frac{1 - \text{l1\_ratio}}{2}\|W\|_2^2$ với $\text{l1\_ratio} = 0$ trong `LogisticRegressionGD`, `SoftmaxRegressionGD`), làm đạo hàm theo trọng số cộng thêm $\alpha w$ (hệ số chặn $b$ không bị điều chuẩn). Điều chuẩn L2 thu nhỏ đều các trọng số và phân chia trọng số ổn định giữa các đặc trưng có tương quan mạnh (đa cộng tuyến).
- **Điều chuẩn L1:** Cộng $\alpha \sum_{j=1}^n |w_j|$ vào hàm mục tiêu (`LassoRegressionGD`). Ở Bước 5 cập nhật, sau bước gradient + momentum, trọng số đi qua phép **soft-threshold**:
  $$w_j \leftarrow \operatorname{sign}(w_j) \cdot \max(|w_j| - \eta \cdot \alpha,\, 0)$$
  Về nguyên lý, các trọng số có $|w_j| \le \eta\cdot\alpha$ sẽ về đúng $0$. Tuy nhiên trong thực tế bài `so_sao`, vì mức $\alpha = 3\times 10^{-5}$ tốt nhất trên validation rất nhỏ, không có hệ số nào bị triệt tiêu ($10.004/10.004$ hệ số khác $0$).

---

### 2.1.8. Trọng số lớp cân bằng (`class_weight="balanced"`)

Khi dữ liệu mất cân bằng lớp (như tỷ lệ hủy $27,5\%$ ở `xac_suat_huy`, review khẩn $15,7\%$ ở `review_khan` và `luat_chu_de`, hoặc cảm xúc `Trung_lap` chỉ $10,7\%$ ở `cam_xuc`), tùy chọn `class_weight="balanced"` gán cho mỗi mẫu thuộc lớp $c$ trọng số tỷ lệ nghịch với tần suất lớp đó:

$$sw_i = \frac{m}{K \cdot m_c}$$

trong đó $m$ là số mẫu huấn luyện, $K$ là số lớp và $m_c$ là số mẫu thuộc lớp $c$. Trọng số $sw_i$ nhân trực tiếp vào đóng góp của từng mẫu trong `Entropy`/`Gini` của cây quyết định hoặc trong `BCE`/`Cross-Entropy` và đạo hàm của mô hình tuyến tính. Vì trọng số lớp ít tăng lên, mô hình chú ý nhận diện lớp ít tốt hơn nhưng xác suất dự đoán sẽ bị đẩy cao hơn tỷ lệ thực tế của lớp đó.

---

### 2.1.9. Hiệu chỉnh xác suất Sigmoid (Platt Scaling)

Do `xac_suat_huy` dùng `class_weight="balanced"`, xác suất thô (tỷ lệ phiếu bầu $f$ từ 100 cây trong Random Forest) bị lệch cao hơn xác suất hủy thực tế ($0,3515$ so với tỷ lệ thật $0,2750$ trên validation). Khi chốt mô hình (`src/finalize.py`), hệ thống bọc mô hình đã đóng băng trong `CalibratedClassifierCV(..., method="sigmoid")` và fit trên tập **validation** (tương thích `scikit-learn 1.10.0`):

$$P(y = 1 \mid f) = \frac{1}{1 + \exp\bigl(a \cdot \operatorname{logit}(f) + b\bigr)}, \qquad \operatorname{logit}(f) = \ln\!\left(\frac{f}{1 - f}\right)$$

Với các tham số fit được là $a = -0,878662$ và $b = 0,638465$, hiệu chỉnh sigmoid kéo trung bình $P(\text{hủy})$ trên validation về đúng $0,2750$ và giảm chỉ số Brier từ $0,1253$ xuống $0,1165$.

---

### 2.1.10. Các chỉ số đánh giá mô hình

Tất cả các chỉ số đánh giá trong hệ thống được cài đặt thống nhất tại `src/metrics.py`:

- **F1 (`f1`):** Trung bình điều hòa giữa Precision ($P = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}$) và Recall ($R = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}$) cho lớp dương (mặc định tại ngưỡng $0,5$):
  $$F_1 = \frac{2 \cdot P \cdot R}{P + R} = \frac{2\mathrm{TP}}{2\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}$$
  Dùng làm chỉ số chính cho `xac_suat_huy` và `luat_rui_ro_huy`.

- **macro-F1 (`f1_macro`):** Trung bình cộng không trọng số của $F_1$ trên tất cả $K$ lớp:
  $$\text{macro-}F_1 = \frac{1}{K}\sum_{k=1}^K F_{1, k}$$
  Đánh giá công bằng các lớp ít mẫu; dùng làm chỉ số chính cho `thoi_diem_huy`, `cam_xuc`, `luat_chu_de`.

- **PR-AUC (`pr_auc`):** Diện tích dưới đường cong Precision–Recall (`average_precision_score`) khi quét qua mọi ngưỡng xác suất, phản ánh khả năng xếp hạng đúng các mẫu dương trong bài toán mất cân bằng mạnh mà không phụ thuộc một ngưỡng cố định. Dùng làm chỉ số chính cho `review_khan`.

- **MAE (`mae` — Mean Absolute Error):** Trung bình trị tuyệt đối sai số dự đoán, giữ nguyên đơn vị của biến mục tiêu (số phòng hoặc số sao):
  $$\mathrm{MAE} = \frac{1}{m}\sum_{i=1}^m |\hat{y}_i - y_i|$$
  Dùng làm chỉ số chính cho `du_bao_phong_k7`, `du_bao_phong_k14`, `du_bao_phong_k30` và `so_sao`.

- **Phương sai giải thích (`explained_variance`):** Tỷ lệ tổng phương sai của ma trận TF-IDF đầu vào $T$ được bảo toàn sau khi chiếu xuống $k$ thành phần chính và khôi phục gần đúng thành $R = ZW + \mu$:
  $$\text{Explained Variance} = 1 - \frac{\sum_{i,j}(T_{ij} - R_{ij})^2}{\sum_{i,j}(T_{ij} - \mu_j)^2}$$
  trong đó $\mu$ là trung bình từng cột TF-IDF đã học trên tập train.
  Dùng làm chỉ số chính cho `chu_de_phan_nan`.
