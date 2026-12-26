## 2.2. Các mô hình liên quan

Hệ thống tự cài đặt 7 thuật toán máy học chính tại các module `src/train_*.py` (sử dụng `scikit-learn` cho giao diện `Pipeline`, bước tiền xử lý, hiệu chỉnh xác suất và tính chỉ số), cùng với các mô hình mốc cơ sở (`src/train_dummy.py`). Phần này trình bày chi tiết từng mô hình theo bốn khía cạnh: nguyên lý hoạt động, kiến trúc tổng quát, ưu điểm – hạn chế và khả năng áp dụng trong dự án.

---

### 2.2.1. Decision Tree (Cây quyết định)

#### a) Nguyên lý hoạt động

Lớp `DecisionTree` (`src/train_decision_tree.py`) xây dựng cây phân loại nhị phân đệ quy theo chiều sâu (ưu tiên nhánh trái trước):

- **Bước 1:** Tại nút đang xét với tập mẫu $S$, tính độ hỗn loạn theo `gini` ($1 - \sum_c p_c^2$) hoặc `entropy` ($-\sum_c p_c \log_2 p_c$), trong đó $p_c$ tính theo số mẫu hoặc tổng trọng số nếu `class_weight="balanced"`.
- **Bước 2:** Duyệt qua các đặc trưng (tất cả $d$ đặc trưng nếu `max_features=None`, hoặc chọn ngẫu nhiên $k$ đặc trưng nếu đặt `max_features`). Với mỗi thuộc tính liên tục hoặc cột one-hot $0/1$, sắp xếp giá trị tăng dần và thử các ngưỡng cắt $t$ là trung điểm giữa hai giá trị phân biệt liên tiếp (đảm bảo mỗi nhánh có ít nhất `min_samples_leaf` mẫu) để tách nhị phân $x_f \le t$ (trái) và $x_f > t$ (phải), giữ ngưỡng có `Gain` (Information Gain hoặc Gini Gain) lớn nhất.
- **Bước 3:** Chọn thuộc tính và ngưỡng có Gain cao nhất để chia nút. Dừng thành nút lá nếu nút thuần khiết (`impurity <= 1e-12`), đạt `max_depth`, số mẫu nhỏ hơn `min_samples_split` hoặc $2 \times \text{min\_samples\_leaf}$, không có phép chia giảm độ hỗn loạn, hoặc `(n_nút / n_gốc) * Gain < min_impurity_decrease`.
- **Bước 4 (Dự đoán):** Một mẫu mới đi từ nút gốc qua các điều kiện $x_f \le t$ đến nút lá. Xác suất dự đoán mỗi lớp là tỷ lệ mẫu (hoặc trọng số) của lớp đó trong tập train rơi vào lá; nhãn dự đoán là lớp có xác suất cao nhất.

#### b) Kiến trúc tổng quát

```mermaid
flowchart TD
    A["Đầu vào X (đã qua prep không chuẩn hóa)"] --> B["Nút gốc: Tính Gini hoặc Entropy"]
    B --> C{"Kiểm tra điều kiện dừng (thuần khiết, max_depth, min_samples_leaf)?"}
    C -- "Đạt" --> D["Tạo nút lá: Lưu phân bố lớp và lớp đa số"]
    C -- "Chưa đạt" --> E["Duyệt các đặc trưng và ngưỡng t: Chọn Gain lớn nhất"]
    E --> F["Chia 2 nhánh: x_f <= t (trái) và x_f > t (phải)"]
    F --> C
    D --> G["Dự đoán mẫu mới: Đi từ gốc tới lá, trả về xác suất và nhãn"]
```

#### c) Ưu điểm và hạn chế

- **Ưu điểm:** Tạo ra các luật phân chia dạng `"nếu ... thì ..."` dễ đọc và giải thích trực tiếp cho nhân viên vận hành; tự động nắm bắt quan hệ phi tuyến theo ngưỡng và tương tác giữa nhiều biến; không yêu cầu chuẩn hóa thang đo hay cắt ngoại lệ.
- **Hạn chế:** Một cây đơn lẻ có phương sai cao, dễ quá khớp (overfit) khi cho phát triển sâu, hoặc ngược lại giảm độ chính xác dự đoán khi bị giới hạn độ sâu để giữ luật ngắn; xác suất ở lá phụ thuộc vào kích thước mẫu tại lá và phân tách dạng bậc thang.

#### d) Khả năng áp dụng vào bài toán

Decision Tree là mô hình được chốt cho bài **`luat_rui_ro_huy`** (`max_depth=4`, `min_samples_leaf=200`, `criterion="gini"`, `class_weight=None` trên 69 đặc trưng), tạo thành **16 luật** rõ ràng để gắn trực tiếp mức rủi ro và hành động cho nhân viên khách sạn (`src/actions.py`). Ngoài ra, `DecisionTree` còn đóng vai trò cây cơ sở cấu thành `RandomForest` trong hai bài `xac_suat_huy` và `thoi_diem_huy`.

---

### 2.2.2. Random Forest (Rừng ngẫu nhiên)

#### a) Nguyên lý hoạt động

Lớp `RandomForest` (`src/train_random_forest.py`) là mô hình học tập hợp (ensemble) gồm `n_estimators` cây `DecisionTree` xây dựng độc lập và song song trên nhiều nhân CPU (mỗi cây có hạt giống ngẫu nhiên riêng):

- **Bước 1 (Bootstrap):** Với mỗi cây trong số $T$ cây, lấy ngẫu nhiên **có hoàn lại** $M$ dòng từ tập train gồm $M$ dòng. Mỗi mẫu bootstrap chứa khoảng $63\%$ số dòng phân biệt của tập train, tạo sự đa dạng dữ liệu giữa các cây.
- **Bước 2 (Ngẫu nhiên đặc trưng tại từng nút):** Mỗi cây được huấn luyện bằng `DecisionTree` trong đó tại mỗi nút chỉ xét ngẫu nhiên $m$ trong tổng số $n$ đặc trưng (theo `max_features`, chẳng hạn $\lfloor\sqrt{n}\rfloor$ hoặc tỷ lệ `0,33 * n`) trước khi chọn ngưỡng chia tốt nhất. Cơ chế này làm giảm tương quan giữa các cây trong rừng.
- **Bước 3 (Tổng hợp dự đoán):**
  - Với `voting="hard"`: mỗi cây bỏ một phiếu cho lớp có xác suất cao nhất tại lá của nó; xác suất lớp bằng tỷ lệ số phiếu trên tổng số cây.
  - Với `voting="soft"`: lấy trung bình cộng xác suất ở lá của tất cả các cây, cho xác suất mượt hơn.

#### b) Kiến trúc tổng quát

```mermaid
flowchart LR
    A["Tập train (M dòng x n đặc trưng)"] --> B1["Bootstrap 1 (M dòng)"]
    A --> B2["Bootstrap 2 (M dòng)"]
    A --> BT["Bootstrap T (M dòng)"]
    B1 --> C1["Cây 1 (mỗi nút chọn m đặc trưng)"]
    B2 --> C2["Cây 2 (mỗi nút chọn m đặc trưng)"]
    BT --> CT["Cây T (mỗi nút chọn m đặc trưng)"]
    C1 --> D["Tổng hợp phiếu hard hoặc trung bình xác suất soft"]
    C2 --> D
    CT --> D
    D --> E["Xác suất dự đoán và nhãn lớp"]
```

#### c) Ưu điểm và hạn chế

- **Ưu điểm:** Giảm mạnh phương sai và độ nhạy cảm theo lần chia dữ liệu so với một cây đơn lẻ nhờ kết hợp bootstrap và chọn ngẫu nhiên đặc trưng; xử lý tốt tương tác phi tuyến phức tạp trên dữ liệu dạng bảng (như `lead_time`, `country_PRT`, `adr`, `agent_id`) mà không cần chuẩn hóa hay cắt ngoại lệ.
- **Hạn chế:** Không xuất được tập luật đơn giản để con người đọc trực tiếp (mô hình hộp đen tương đối, chỉ trích xuất được độ quan trọng trung bình của đặc trưng); khi tăng số lượng cây và độ sâu, kích thước mô hình lớn (ví dụ rừng `xac_suat_huy` có tổng $454.833$ lá); cần nhiều bộ nhớ và thời gian suy luận hơn cây đơn.

#### d) Khả năng áp dụng vào bài toán

Random Forest được chọn làm mô hình chính cho **2 bài toán bảng đơn đặt phòng**:
- **`xac_suat_huy`** (`n_estimators=100`, `max_features=0.33`, `min_samples_leaf=5`, `class_weight="balanced"`, `voting="hard"`, 94 đặc trưng gồm thêm `them_dai_ly` và `them_lich`), kết hợp hiệu chỉnh xác suất sigmoid khi chốt.
- **`thoi_diem_huy`** (`n_estimators=100`, `max_features=0.33`, `min_samples_leaf=5`, `class_weight=None`, `voting="soft"`, 69 đặc trưng), chọn `voting="soft"` và không cân bằng lớp để giữ xác suất $P(\text{Sát ngày} \mid \text{hủy})$ sát thực tế cho bài toán tính tiền có thể mất.

---

### 2.2.3. Ridge Regression (Hồi quy tuyến tính điều chuẩn L2)

#### a) Nguyên lý hoạt động

Lớp `RidgeRegressionGD` (`src/train_ridge.py`) giải bài toán hồi quy tuyến tính kèm phạt chuẩn L2 trên trọng số bằng mini-batch gradient descent có momentum. Trong lúc huấn luyện, nhãn $y$ được chuẩn hóa nội bộ $y' = (y - \mu_y) / \sigma_y$ rồi đổi hệ số về đơn vị gốc khi kết thúc (`coef_ = w * y_scale_`, `intercept_ = b * y_scale_ + y_mean_`):

- **Bước 1:** Khởi tạo $w = 0 \in \mathbb{R}^n$, $b = 0$, vận tốc momentum $v_w = 0$, $v_b = 0$.
- **Bước 2:** Tính giá trị dự đoán $\hat{y} = X \cdot w + b$.
- **Bước 3:** Sai số $e = \hat{y} - y$ và hàm mục tiêu $J = \frac{1}{2m}\sum_{i=1}^m e_i^2 + \frac{\alpha}{2}\sum_{j=1}^n w_j^2$.
- **Bước 4:** Đạo hàm theo mini-batch kích thước $m_b$:
  $$dw = \frac{1}{m_b} X^\top e + \alpha \cdot w, \qquad db = \frac{1}{m_b}\sum_{i=1}^{m_b} e_i$$
- **Bước 5:** Cập nhật với momentum $\beta$ và tốc độ học $\eta$: $v_w \leftarrow \beta v_w - \eta \, dw$, $w \leftarrow w + v_w$ (tương tự cho $b$ nếu `fit_intercept=True`).
- **Bước 6:** Sau mỗi epoch, kiểm tra hàm mục tiêu (hoặc loss holdout nếu `early_stopping=True`) để cập nhật lịch $\eta$ hoặc dừng khi hội tụ / phân kỳ / hết `epochs`.

#### b) Kiến trúc tổng quát

```mermaid
flowchart TD
    A["Đầu vào X (StandardScaler + OneHot) và nhãn y chuẩn hóa"] --> B["Khởi tạo w = 0, b = 0, vw = 0, vb = 0"]
    B --> C["Xáo trộn dữ liệu và chia mini-batch"]
    C --> D["Tính y_hat = X*w + b, sai số e = y_hat - y"]
    D --> E["Tính gradient dw = X^T*e/m + alpha*w và db"]
    E --> F["Cập nhật momentum và trọng số w, b"]
    F --> G{"Hết epoch và kiểm tra điều kiện dừng / lr_schedule?"}
    G -- "Tiếp tục" --> C
    G -- "Dừng" --> H["Quy đổi coef_ và intercept_ về đơn vị gốc của y"]
```

#### c) Ưu điểm và hạn chế

- **Ưu điểm:** Điều chuẩn L2 thu nhỏ đều các trọng số và phân chia trọng số ổn định giữa các đặc trưng có tương quan tuyến tính rất cao (đa cộng tuyến), giúp nghiệm không bị dao động; công thức tuyến tính cho phép đọc trực tiếp chiều và độ lớn tác động của từng đặc trưng chuẩn hóa.
- **Hạn chế:** Không tự động đưa trọng số về $0$ để chọn lọc đặc trưng; chỉ mô hình hóa được quan hệ tuyến tính giữa các biến đầu vào và đầu ra (chẳng hạn khó tự nắm bắt các tương tác phi tuyến phức tạp nếu không tạo đặc trưng phù hợp); cần chuẩn hóa đặc trưng đầu vào bằng `StandardScaler`.

#### d) Khả năng áp dụng vào bài toán

Ridge Regression phù hợp trực tiếp với nhóm bài toán **dự báo số phòng có khách** (**`du_bao_phong_k7`**, **`du_bao_phong_k14`**, **`du_bao_phong_k30`**), với 27 đặc trưng sau tiền xử lý. Trong dữ liệu theo đêm, các cột số phòng đang giữ tại các mốc thời gian liền kề (`otb_7`, `otb_14`, `otb_21`, `otb_28`, `otb_30`, `otb_37`, `otb_44`) có tương quan Pearson với nhau từ $0,887$ đến $0,998$; riêng ba cột cùng vào một mô hình có tương quan từng cặp từ $0,946$ đến $0,988$ (`docs/eda_summary.md`, tính trên train và validation khi chưa bỏ các đêm bất thường). Đây là đa cộng tuyến mạnh. Điều chuẩn L2 (`alpha=0,03` cho k7/k14 và `alpha=0,1` cho k30) phân phối trọng số ổn định giữa các mốc OTB, kết hợp với `exp_cancel_k` và đặc trưng lịch (`day_of_week`, `month`, `is_weekend`, `year`).

---

### 2.2.4. Lasso Regression (Hồi quy tuyến tính điều chuẩn L1)

#### a) Nguyên lý hoạt động

Lớp `LassoRegressionGD` (`src/train_lasso.py`) tối ưu hàm mục tiêu hồi quy tuyến tính kèm phạt chuẩn L1 bằng mini-batch gradient descent có momentum và phép chiếu soft-threshold. Giống `RidgeRegressionGD`, nhãn $y$ được chuẩn hóa nội bộ trong khi train và quy đổi về đơn vị gốc khi kết thúc:

- **Bước 1–3:** Khởi tạo $w = 0, b = 0$; dự đoán $\hat{y} = X \cdot w + b$; sai số $e = \hat{y} - y$; hàm mục tiêu $J = \frac{1}{2m}\sum_{i=1}^m e_i^2 + \alpha \sum_{j=1}^n |w_j|$.
- **Bước 4:** Tính đạo hàm phần MSE trên mini-batch: $dw = \frac{1}{m_b} X^\top e$, $db = \frac{1}{m_b}\sum e_i$.
- **Bước 5:** Cập nhật phần mượt bằng momentum ($v_w \leftarrow \beta v_w - \eta \, dw$, $w \leftarrow w + v_w$, tương tự cho $b$), sau đó áp dụng phép **soft-threshold** cho phần L1:
  $$w_j \leftarrow \operatorname{sign}(w_j) \cdot \max(|w_j| - \eta \cdot \alpha,\, 0)$$
  Phép biến đổi này giúp các trọng số nhỏ hơn $\eta \cdot \alpha$ rơi về đúng $0$ thay vì dao động quanh $0$.
- **Bước 6:** Kiểm tra hội tụ sau mỗi epoch theo `monitor`, cập nhật lịch `lr_schedule` hoặc dừng.

#### b) Kiến trúc tổng quát

```mermaid
flowchart TD
    A["Đầu vào X (TF-IDF + review_stats) và nhãn y chuẩn hóa"] --> B["Khởi tạo w = 0, b = 0, vw = 0, vb = 0"]
    B --> C["Chia mini-batch và tính sai số e = X*w + b - y"]
    C --> D["Tính gradient MSE dw = X^T*e/m và db"]
    D --> E["Cập nhật momentum cho w, b"]
    E --> F["Áp dụng soft-threshold: w_j = sign(w_j)*max(|w_j| - lr*alpha, 0)"]
    F --> G{"Kiểm tra điều kiện dừng hoặc adaptive lr?"}
    G -- "Tiếp tục" --> C
    G -- "Dừng" --> H["Quy đổi hệ số về thang gốc, bọc ClipRegressor [1, 5]"]
```

#### c) Ưu điểm và hạn chế

- **Ưu điểm:** Hoạt động hiệu quả trên không gian đặc trưng thưa, nhiều chiều (như ma trận TF-IDF $10.000$ cột); khi $\alpha$ đủ lớn có khả năng tạo mô hình thưa (đưa trọng số về $0$); cho biết trực tiếp từ/cụm từ nào kéo điểm dự đoán tăng hoặc giảm.
- **Hạn chế:** Khi $\alpha$ tối ưu rất nhỏ (để tối thiểu hóa sai số dự đoán), hiệu ứng triệt tiêu trọng số không xảy ra; nhạy cảm với hiện tượng đa cộng tuyến mạnh hơn Ridge; chỉ biểu diễn được quan hệ cộng tuyến tính nên cần bổ sung các đặc trưng tổ hợp nếu có hiệu ứng phi tuyến.

#### d) Khả năng áp dụng vào bài toán

Lasso Regression được chọn cho bài toán **`so_sao`** (bọc trong `ClipRegressor(lo=1.0, hi=5.0)` để chặn kết quả dự đoán trong thang $1\text{–}5$ sao), sử dụng **10.004 đặc trưng** ($10.000$ TF-IDF unigram+bigram và $4$ đặc trưng nhóm `them_khen_che`). Với cấu hình chốt (`learning_rate=0,1`, `lr_schedule="adaptive"`, `alpha=3e-5`), Lasso đạt MAE validation thấp nhất ($0,4942$) và giữ lại đủ $10.004 / 10.004$ hệ số khác $0$.

---

### 2.2.5. Logistic Regression (Hồi quy Logistic)

#### a) Nguyên lý hoạt động

Lớp `LogisticRegressionGD` (`src/train_logistic.py`) giải bài toán phân loại nhị phân ($y \in \{0, 1\}$) bằng cách mô hình hóa xác suất thuộc lớp dương qua hàm sigmoid:

- **Bước 1:** Mã hóa lớp đầu tiên thành $0$, lớp thứ hai thành $1$; gán trọng số mẫu $sw_i = \frac{m}{2 m_{y_i}}$ nếu `class_weight="balanced"` hoặc $1$ nếu không; khởi tạo $w = 0 \in \mathbb{R}^n$, $b = 0$.
- **Bước 2:** Tính tổ hợp tuyến tính $z = X \cdot w + b$ (cắt về $[-35, 35]$) và xác suất dự đoán $\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$.
- **Bước 3:** Tính mất mát BCE có trọng số mẫu cộng điều chuẩn Elastic-Net (trong dự án dùng `l1_ratio=0.0`, tức điều chuẩn L2 thuần $\frac{\alpha}{2}\|w\|_2^2$).
- **Bước 4:** Đạo hàm theo mini-batch (có trọng số mẫu $sw$):
  $$e = (\hat{y} - y) \odot sw, \qquad dw = \frac{1}{\sum sw_i} X^\top e + \alpha (1 - l_1) w, \qquad db = \frac{\sum e_i}{\sum sw_i}$$
- **Bước 5–6:** Cập nhật bằng mini-batch gradient descent + momentum (và soft-threshold nếu `l1_ratio > 0`), theo dõi tiến độ từng epoch theo lịch `lr_schedule` cho đến khi hội tụ hoặc dừng. Khi dự đoán, `predict_proba` trả về $[1 - \hat{y}, \hat{y}]$.

#### b) Kiến trúc tổng quát

```mermaid
flowchart LR
    A["Đầu vào X (TF-IDF hoặc 8 điểm PCA)"] --> B["Tuyến tính z = X*w + b"]
    B --> C["Hàm Sigmoid: P(y=1|x) = 1 / (1 + e^-z)"]
    C --> D["Mất mát BCE có trọng số sw_i + điều chuẩn L2"]
    D --> E["Cập nhật mini-batch GD + momentum + adaptive lr"]
    E -.->|"Lặp qua các epoch"| B
    C --> F["So ngưỡng phân lớp (0,5 hoặc ngưỡng chọn trên validation)"]
```

#### c) Ưu điểm và hạn chế

- **Ưu điểm:** Xử lý nhanh và ổn định trên dữ liệu văn bản thưa hàng chục nghìn chiều (TF-IDF); đầu ra là xác suất có thể xếp hạng tốt (PR-AUC cao) và chọn ngưỡng linh hoạt theo yêu cầu nghiệp vụ; các trọng số cho biết trực tiếp cả độ lớn lẫn **chiều ảnh hưởng** (dương hay âm) của từng từ hoặc chủ đề.
- **Hạn chế:** Chỉ tạo được ranh giới phân tách tuyến tính trong không gian đặc trưng đầu vào, kém hơn mô hình cây trên dữ liệu bảng có nhiều tương tác ngưỡng phi tuyến; khi bật `class_weight="balanced"`, xác suất đầu ra bị đẩy cao hơn tỷ lệ thực tế của lớp dương.

#### d) Khả năng áp dụng vào bài toán

Logistic Regression được chọn làm mô hình chính cho **2 bài toán phân loại nhị phân**:
- **`review_khan`:** Trên $10.000$ đặc trưng TF-IDF (`sublinear_tf=True`, `ngram_max=2`, `class_weight="balanced"`, `lr_schedule="adaptive"`), kết hợp chọn ngưỡng $0,5211$ trên validation để đạt recall $\ge 90\%$ đối với review $1\text{–}2$ sao.
- **`luat_chu_de`:** Trên đầu vào gồm $8$ điểm thành phần chính từ `chu_de_phan_nan` (`class_weight="balanced"`, `lr_schedule="adaptive"`), vừa phân loại khẩn vừa cung cấp hệ số có dấu để xác định chủ đề nào kéo điểm đánh giá xuống.

---

### 2.2.6. Softmax Regression (Hồi quy Softmax / Logistic đa lớp)

#### a) Nguyên lý hoạt động

Lớp `SoftmaxRegressionGD` (`src/train_softmax.py`) mở rộng Logistic Regression cho bài toán $K$ lớp ($K \ge 2$):

- **Bước 1:** Mã hóa nhãn thành ma trận one-hot $Y \in \{0, 1\}^{m \times K}$; tính trọng số mẫu $sw_i = \frac{m}{K m_c}$ nếu `class_weight="balanced"`; khởi tạo ma trận trọng số $W = 0 \in \mathbb{R}^{n \times K}$ và vector bias $b = 0 \in \mathbb{R}^K$.
- **Bước 2:** Tính $Z = X \cdot W + b$ và chuẩn hóa từng dòng qua hàm softmax (trừ $\max_j Z_{ij}$ mỗi dòng để tránh tràn số mũ):
  $$\hat{y}_{ik} = \frac{e^{z_{ik}}}{\sum_{j=1}^K e^{z_{ij}}}$$
- **Bước 3:** Tính hàm mất mát Cross-Entropy đa lớp có trọng số mẫu cộng điều chuẩn $\alpha\left[\frac{1 - l_1}{2}\|W\|_2^2 + l_1\|W\|_1\right]$ (trong dự án `l1_ratio=0.0`).
- **Bước 4:** Đạo hàm theo mini-batch với $E = (\hat{Y} - Y) \odot sw$:
  $$dW = \frac{1}{\sum sw_i} X^\top E + \alpha(1 - l_1) W, \qquad db = \frac{1}{\sum sw_i}\sum_i E_i$$
- **Bước 5–6:** Cập nhật ma trận $W, b$ bằng momentum, theo dõi hội tụ và điều chỉnh tốc độ học qua các epoch. Dự đoán trả về xác suất trên $K$ lớp và nhãn có xác suất lớn nhất.

#### b) Kiến trúc tổng quát

```mermaid
flowchart LR
    A["Đầu vào X (10.000 đặc trưng TF-IDF)"] --> B["Ma trận điểm Z = X*W + b (m x K)"]
    B --> C["Hàm Softmax theo từng dòng -> Xác suất K lớp"]
    C --> D["Mất mát Cross-Entropy + điều chuẩn L2"]
    D --> E["Mini-batch GD + momentum + adaptive lr"]
    E -.->|"Lặp qua các epoch"| B
    C --> F["Chọn lớp có xác suất cao nhất (argmax)"]
```

#### c) Ưu điểm và hạn chế

- **Ưu điểm:** Mở rộng tự nhiên sang nhiều lớp trong một mô hình tuyến tính thống nhất; cho phân phối xác suất đáng tin cậy hơn Naive Bayes (không giả định độc lập có điều kiện giữa các từ); cho phép quan sát hệ số riêng của từng từ đối với từng mức cảm xúc (`Tieu_cuc`, `Trung_lap`, `Tich_cuc`).
- **Hạn chế:** Số tham số tăng tỷ lệ thuận với $n \times K$ nên dễ quá khớp khi không gian từ vựng lớn ($10.000$ chiều) mà một lớp có ít mẫu (như lớp `Trung_lap`); chỉ biểu diễn được biên phân tách tuyến tính giữa các lớp.

#### d) Khả năng áp dụng vào bài toán

Softmax Regression là mô hình chốt cho bài **`cam_xuc`** ($K = 3$ lớp: `Tieu_cuc`, `Trung_lap`, `Tich_cuc`) trên $10.000$ đặc trưng TF-IDF (`sublinear_tf=True`, `ngram_max=2`, `alpha=0,0003`, `class_weight="balanced"`, `lr_schedule="adaptive"`). Trọng số cân bằng và tốc độ học giảm thích nghi giúp mô hình nhận diện được cả lớp `Trung_lap` ít mẫu (chỉ chiếm $10,7\%$).

---

### 2.2.7. PCA (Principal Component Analysis — Phân tích thành phần chính)

#### a) Nguyên lý hoạt động

Lớp `PrincipalComponents` (`src/train_pca.py`) thực hiện giảm chiều không giám sát bằng cách phân rã trị riêng ma trận hiệp phương sai (không lặp theo epoch):

- **Bước 1 (Định tâm dữ liệu):** Chuyển ma trận đầu vào $X \in \mathbb{R}^{m \times n}$ (TF-IDF đã chuẩn hóa L2) về dạng đặc, tính trung bình từng cột $\mu_j = \frac{1}{m}\sum_{i=1}^m x_{ij}$ và trừ trung bình để thu được ma trận độ lệch:
  $$\bar{X} = X - \mu$$
- **Bước 2 (Ma trận hiệp phương sai):** Tính ma trận hiệp phương sai đối xứng kích thước $n \times n$:
  $$C = \frac{1}{m - 1}\bar{X}^\top \bar{X}$$
- **Bước 3 (Trị riêng và vector riêng):** Giải bài toán $C v = \lambda v$ bằng `np.linalg.eigh(C)`, sắp xếp các trị riêng $\lambda_j$ giảm dần (cắt các giá trị âm rất nhỏ do sai số làm tròn về $0$) và giữ lại $k$ vector riêng đầu tiên làm các hàng của ma trận chiếu $W \in \mathbb{R}^{k \times n}$. Dấu của mỗi vector riêng được cố định sao cho phần tử có trị tuyệt đối lớn nhất mang dấu dương, sau đó có thể điều chỉnh thêm qua `ColumnSigner` (`src/features.py`). Tỷ lệ phương sai giải thích của thành phần thứ $j$ là $\lambda_j / \sum_t \lambda_t$.
- **Bước 4 (Chiếu và khôi phục):** Chiếu dữ liệu sang không gian $k$ chiều bằng $Z = (X - \mu) W^\top$ (nếu `whiten=True`, chia thêm cho $\sqrt{\lambda_j}$ để phương sai bằng $1$; dự án giữ `whiten=False`). Khôi phục gần đúng bằng $\hat{X} = Z W + \mu$ để tính phương sai giữ lại.

#### b) Kiến trúc tổng quát

```mermaid
flowchart LR
    A["TF-IDF unigram review 1-2 sao (1.000 từ, bỏ stop_words)"] --> B["Chuyển ma trận đặc và trừ trung bình: X_bar = X - mu"]
    B --> C["Tính ma trận hiệp phương sai C = X_bar^T * X_bar / (m - 1)"]
    C --> D["Phân rã trị riêng eigh(C), giữ k = 8 vector riêng đầu"]
    D --> E["Chiếu Z = (X - mu) * W^T và cố định dấu (ColumnSigner)"]
    E --> F["8 điểm chủ đề PC1..PC8 (đầu vào cho luat_chu_de)"]
```

#### c) Ưu điểm và hạn chế

- **Ưu điểm:** Không cần nhãn để khám phá các chiều đồng xuất hiện của từ vựng; tạo ra các thành phần chính trực giao nhau, có điểm chiếu không tương quan với nhau trên chính tập dùng để học PCA; tìm nghiệm giải tích chính xác bằng đại số tuyến tính.
- **Hạn chế:** Phải chuyển ma trận TF-IDF thưa thành ma trận đặc $m \times n$ và tính ma trận hiệp phương sai $n \times n$ nên bị giới hạn số từ (chọn $1.000$ từ); trên dữ liệu văn bản nhiều chiều và thưa, $k$ thành phần đầu chỉ giữ được tỷ lệ nhỏ tổng phương sai; các trục thành phần là tổ hợp tuyến tính hai đầu dương/âm nên có thể pha trộn nhiều ý và cần con người đọc từ khóa để diễn giải.

#### d) Khả năng áp dụng vào bài toán

PCA được áp dụng cho bài toán **`chu_de_phan_nan`** (`max_features=1000`, `min_df=5`, `n_components=8`, `whiten=False`) trên $2.250$ review $1\text{–}2$ sao của tập train, rút ra $8$ thành phần (`PC1` đến `PC8`, hiện chưa đặt tên thủ công). Kết quả chiếu $8$ chiều này đồng thời làm ma trận đầu vào trực tiếp cho bài **`luat_chu_de`**.

---

### 2.2.8. Mô hình mốc cơ sở (Dummy) và các mô hình đã thử rồi loại

#### a) Các mô hình mốc cơ sở (`src/train_dummy.py`)

Mô hình mốc không học từ đặc trưng đầu vào (hoặc chỉ dùng một phép nhân tỷ lệ nghiệp vụ), đóng vai trò điểm sàn để kiểm chứng mô hình chính thực sự học được quy luật hữu ích:

- **`BaselineClassifier`:** Dùng cho bài phân loại nhị phân và đa lớp với 4 chiến lược: `prior` (dự đoán xác suất bằng tỷ lệ lớp trên train, nhãn là lớp đông nhất), `most_frequent` (luôn gán xác suất $1$ cho lớp đông nhất), `stratified` (rút ngẫu nhiên nhãn theo đúng phân phối lớp trên train), `uniform` (rút ngẫu nhiên đều giữa các lớp).
- **`BaselineRegressor`:** Dùng cho bài hồi quy (`so_sao`), luôn trả về một hằng số tính trên tập train theo `mean` (trung bình), `median` (trung vị) hoặc `quantile`.
- **`RatioBaseline` (`src/features.py`):** Mốc nghiệp vụ riêng cho nhóm bài `du_bao_phong_k7/k14/k30`, tính hệ số tỷ lệ $\text{ratio} = \frac{\sum y_{\text{train}}}{\sum \text{otb}_{k, \text{train}}}$ và dự đoán $\hat{y} = \text{ratio} \cdot \text{otb}_k$.

#### b) Các mô hình đã thử rồi loại

Trong quá trình thử nghiệm so sánh trước đó (`docs/ly_do_chon_mo_hinh.md`, mọi số liệu đối chứng dưới đây đều **đo trên bản tiền xử lý trước**; sau khi chốt lựa chọn, các thuật toán thua đã được xóa khỏi mã nguồn):

- **Bernoulli Naive Bayes:** Đã thử cho bài `review_khan`. Thuật toán chỉ xét sự có mặt hay vắng mặt của từ (nhị phân) và giả định các từ xuất hiện độc lập có điều kiện với nhau. Vì giả định này không đúng với văn bản, xác suất dự đoán quá tự tin (log loss $0,976$ gấp hơn $4$ lần Logistic), dễ overfit hơn (chênh train – validation $0,112$ so với $0,049$ của Logistic) và đạt PR-AUC validation thấp hơn rõ rệt ($0,799$ so với $0,890$, đo trên bản tiền xử lý trước).
- **Multinomial Naive Bayes:** Đã thử cho bài `cam_xuc`. Tương tự Bernoulli NB, giả định độc lập giữa các từ khiến xác suất dự đoán quá tự tin (log loss $1,628$ so với $0,420$ của Softmax) và macro-F1 trên validation thấp hơn Softmax ($0,692$ so với $0,718$, đo trên bản tiền xử lý trước).
- **Linear Regression (hồi quy tuyến tính không điều chuẩn):** Đã thử cho 3 bài `du_bao_phong_k7/k14/k30` và bài `so_sao`. Do không có thành phần điều chuẩn L1/L2 để kiểm soát đa cộng tuyến ở các cột `otb_*` hay không gian TF-IDF nhiều chiều, mô hình cho sai số validation kém nhất trong cả ba thuật toán hồi quy ở cả 4 bài: MAE validation là $8,03 / 10,75 / 15,56$ ở dự báo phòng và $0,518$ ở `so_sao` (đều đo trên bản tiền xử lý trước).
