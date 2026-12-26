## 3.4. Thuật toán

### 3.4.1. Luồng huấn luyện

Với mỗi bài, `tasks.load` xác định đầu vào $X$ và nhãn $y$ nếu có. `fit_logged` khớp từng bước của `Pipeline` theo thứ tự. Các mô hình cây, rừng, hồi quy và PCA được cài đặt trong các tệp `src/train_*.py`. Sau khi huấn luyện, `validate` dùng lại mô hình đã lưu để chấm validation.

```mermaid
flowchart TD
    A["Nạp train và cấu hình"] --> B["Khớp các phép biến đổi đầu vào"]
    B --> C{"Thuật toán chính"}
    C -->|"Decision Tree"| D["Tìm phép chia và dựng các nhánh"]
    C -->|"Random Forest"| E["Lấy mẫu có hoàn lại, dựng cây với tập cột ngẫu nhiên ở mỗi nút"]
    C -->|"Logistic, Softmax, Ridge, Lasso"| F["Tính gradient và cập nhật từng lô"]
    C -->|"PCA"| G["Tính hiệp phương sai, phân rã trị riêng và chiếu"]
    F --> H{"Tiếp tục học?"}
    H -->|"Có, giữ hoặc giảm tốc độ học"| F
    H -->|"Không"| I["Chọn bộ hệ số trả về"]
    D --> J["Tính bảng lá cho bài luật rủi ro"]
    J --> K["Lưu lần chạy"]
    E --> K
    G --> K
    I --> K
    K --> L["Chấm validation và chọn lần chạy"]
    L --> M["Chốt mô hình, ngưỡng và thông tin nghiệp vụ theo bài"]
```

### 3.4.2. Decision Tree: chọn phép chia tại từng nút

Trong `src/train_decision_tree.py`, mỗi nút lưu tổng trọng số theo lớp. Gọi $W_S$ là tổng trọng số trong nút $S$ và $p_c$ là tỷ trọng của lớp $c$. Bản chốt dùng Gini $I(S)=1-\sum_c p_c^2$. Mã nguồn cũng hỗ trợ entropy $I(S)=-\sum_{c:p_c>0}p_c\log_2 p_c$. Với hai nhánh $L,R$, độ giảm hỗn loạn là:

$$
G=I(S)-\frac{W_L I(L)+W_R I(R)}{W_S}.
$$

```text
DỰNG_CÂY(X, y, tham_số):
    Chuyển X thành ma trận đặc; N, d ← kích thước X
    Mã hóa K lớp theo thứ tự của np.unique
    Với mỗi mẫu lớp c:
        trọng số ← N / (K × số mẫu lớp c) nếu balanced, ngược lại 1
    Yw ← nhãn one-hot nhân trọng số từng dòng
    m ← số cột cần xét theo max_features
    Khởi tạo gốc ở độ sâu 0, ngăn xếp chứa gốc và mọi chỉ số mẫu
    Đặt độ quan trọng của d cột bằng 0
    Trong khi ngăn xếp chưa rỗng:
        Lấy nút S và chỉ số mẫu ra; n ← số mẫu trong S
        Nếu I(S) ≤ 10⁻¹² hoặc đạt max_depth hoặc n < min_samples_split
           hoặc n < 2 × min_samples_leaf: giữ S là lá; tiếp tục
        F ← mọi cột nếu m = d, nếu không rút m cột không hoàn lại
        tốt_nhất ← chưa có phép chia; G_tốt ← 0
        Với mỗi cột f trong F:
            Sắp xếp ổn định các mẫu theo giá trị f tăng dần
            Chỉ xét chỗ hai giá trị kề nhau khác nhau
                và mỗi phía có ít nhất min_samples_leaf mẫu
            Nếu không có chỗ hợp lệ: bỏ qua f
            Tính tổng Yw tích lũy bên trái; bên phải bằng tổng nút trừ bên trái
            Chọn vị trí đầu tiên có G lớn nhất của cột f
            lo, hi ← hai giá trị kề tại vị trí đó; t ← (lo + hi) / 2
            Nếu không thỏa lo ≤ t < hi do làm tròn: t ← lo
            Nếu G > G_tốt + 10⁻¹²: lưu (f, t) và đặt G_tốt ← G
        g ← (W_S / W_gốc) × G_tốt
        Nếu chưa có phép chia hoặc g < min_impurity_decrease: giữ S là lá
        Ngược lại:
            Cộng g vào độ quan trọng của cột được chọn
            Tạo con trái cho x_f ≤ t, con phải cho x_f > t
            Lưu thống kê hai con; đẩy con phải rồi con trái vào ngăn xếp
    Chuẩn hóa độ quan trọng theo tổng nếu tổng dương; trả về cây
```

Điều kiện số mẫu tối thiểu dùng **số dòng**, còn độ lợi dùng **tổng trọng số**. Khi suy luận, `apply` đi từ gốc đến lá theo phép so sánh đã lưu. `predict_proba` chia tổng trọng số từng lớp tại lá cho tổng trọng số lá; `predict` chọn lớp có xác suất lớn nhất. Cây luật của dự án sâu 4, có 16 lá; mỗi đường từ gốc đến lá là một luật.

### 3.4.3. Random Forest: lấy mẫu và tổng hợp dự đoán

`src/train_random_forest.py` dùng lại `DecisionTree`. Hai nguồn ngẫu nhiên là mẫu dòng lấy có hoàn lại cho **mỗi cây** và tập cột lấy không hoàn lại tại **mỗi nút được xét chia**. Với tỷ lệ `max_features` bằng 0,33, số cột là $m=\max(1,\lfloor 0{,}33d\rfloor)$, tương ứng 31 trong 94 cột của `xac_suat_huy` và 22 trong 69 cột của `thoi_diem_huy`.

```text
DỰNG_RỪNG(X, y, T):
    Mã hóa nhãn thành chỉ số của K lớp chung; N ← số dòng
    Tạo T hạt giống con bằng SeedSequence(random_state).spawn(T)
    Với từng hạt giống, thực hiện độc lập bằng joblib:
        Rút N chỉ số từ 0 đến N−1 có hoàn lại
        Sinh hạt giống riêng cho việc chọn cột trong cây
        Dựng cây trên N dòng vừa rút; nếu balanced, tính trọng số trên mẫu này
        Lưu cây và tỷ lệ chỉ số khác nhau trong mẫu
    Độ quan trọng từng cột ← trung bình độ quan trọng của T cây
    Trả về danh sách cây và thứ tự lớp chung

XÁC_SUẤT_RỪNG(X_mới):
    Tổng ← ma trận 0 có K cột
    Với mỗi cây:
        P ← xác suất tại lá, đặt đúng cột lớp chung; lớp vắng mặt nhận 0
        Nếu voting = hard: Tổng ← Tổng + one_hot(argmax từng dòng của P)
        Nếu voting = soft: Tổng ← Tổng + P
    Trả về Tổng / T
```

Mỗi lần gọi dự đoán của một rừng đã chốt duyệt 100 cây. `xac_suat_huy` dùng `hard`, nên trước hiệu chỉnh, lớp hủy nhận tỷ lệ số cây bỏ phiếu hủy. `thoi_diem_huy` dùng `soft`, nên cả phân bố ba lớp tại từng lá đều góp vào kết quả. Khi bằng điểm, `argmax` lấy vị trí đầu tiên.

### 3.4.4. Hạ gradient theo lô nhỏ có quán tính

`src/train_logistic.py`, `src/train_softmax.py`, `src/train_ridge.py` và `src/train_lasso.py` cài đặt cùng một cấu trúc vòng lặp. Khác biệt nằm ở cách mã hóa nhãn, phép dự đoán, hàm mục tiêu và điều chuẩn. Ký hiệu $W$ dùng cho cả vectơ hệ số lẫn ma trận hệ số nhiều lớp, $b$ là hệ số chặn, $Z=XW+b$.

| Thuật toán | Dự đoán khi học | Hàm mục tiêu trên train của bản chốt |
|---|---|---|
| Logistic | Sigmoid sau khi cắt $Z$ về $[-35;35]$ | Entropy chéo nhị phân có trọng số cộng $\alpha\sum W^2/2$ |
| Softmax | Trừ giá trị lớn nhất mỗi dòng của $Z$, lấy hàm mũ rồi chia tổng theo dòng | Entropy chéo nhiều lớp có trọng số cộng $\alpha\sum W^2/2$ |
| Ridge | $Z$ trên thang nhãn chuẩn hóa | $\mathrm{MSE}/2+\alpha\sum W^2/2$ |
| Lasso | $Z$ trên thang nhãn chuẩn hóa | $\mathrm{MSE}/2+\alpha\sum\lvert W\rvert$ |

Trong hai bài phân loại theo kiểu Logistic và Softmax, mẫu lớp $c$ có trọng số $s_i=N/(K N_c)$ nếu bật `balanced`, với $N_c$ là số mẫu lớp đó. Khi không cân bằng và trong hồi quy, đặt $s_i=1$. Mã giả dùng hai hệ số $\lambda_2$ và $\lambda_1$ để tách phần điều chuẩn có đạo hàm và phần co hệ số sau cập nhật.

```text
HỌC_THEO_LÔ(X, y, thuật_toán):
    Nếu X thưa: dùng dạng CSR
    Logistic: mã hóa lớp thứ hai của np.unique thành 1, lớp đầu thành 0
    Softmax: mã hóa nhãn thành ma trận one-hot
    Ridge hoặc Lasso:
        μ ← trung bình y; σ ← độ lệch chuẩn y, thay 0 bằng 1
        y ← (y − μ) / σ
    Chuẩn bị trọng số mẫu s
    Logistic hoặc Softmax: λ₂ ← α × (1 − l1_ratio); λ₁ ← α × l1_ratio
    Ridge: λ₂ ← α; λ₁ ← 0
    Lasso: λ₂ ← 0; λ₁ ← α
    Nếu early_stopping: tách holdout từ train, phân tầng với bài phân loại
    W, b, vW, vb ← 0; lr ← learning_rate
    best ← +∞; bộ_tốt ← (W, b); chờ ← 0; phân_kỳ ← sai
    Với epoch e từ 1 đến epochs:
        Nếu lịch invscaling: lr ← learning_rate / e^power_t
        Nếu shuffle: xáo cùng thứ tự dòng của X, y, s
        Với mỗi lô B có tối đa batch_size dòng:
            P ← dự đoán theo bảng trên cho X_B
            E ← (P − y_B) nhân trọng số s_B theo từng dòng
            D ← tổng s_B
            dW ← X_Bᵀ E / D + λ₂ × W
            db ← tổng E theo chiều mẫu / D
            vW ← momentum × vW − lr × dW; W ← W + vW
            Nếu fit_intercept:
                vb ← momentum × vb − lr × db; b ← b + vb
            Nếu λ₁ > 0: W ← sign(W) × max(|W| − lr × λ₁, 0) theo phần tử
        Tính loss trên phần train đang học và J gồm cả điều chuẩn
        Ghi epoch, lr, loss và J
        Nếu J không hữu hạn hoặc J > 10¹²: phân_kỳ ← đúng; thoát vòng epoch
        monitor ← loss holdout nếu early_stopping, nếu không lấy J
        Nếu monitor < best − tol:
            best ← monitor; bộ_tốt ← bản sao (W, b); chờ ← 0
        Ngược lại: chờ ← chờ + 1
        Nếu chờ ≥ n_iter_no_change:
            Nếu lịch adaptive và lr / 5 > 10⁻⁶:
                lr ← lr / 5; chờ ← 0; tiếp tục epoch kế
            Ngược lại: đánh dấu hội tụ; thoát vòng epoch
    Nếu early_stopping hoặc phân_kỳ: (W, b) ← bộ_tốt
    Nếu Ridge hoặc Lasso: (W, b) ← (σ × W, σ × b + μ)
    Trả về hệ số, hệ số chặn và lịch sử học
```

Với `early_stopping=False`, các bản chốt vẫn dừng khi đủ số epoch không cải thiện và không còn bước giảm tốc độ học hợp lệ. Khi kết thúc bình thường, mô hình giữ hệ số **epoch cuối**. Lịch `adaptive` chỉ giảm tốc độ học và đặt lại bộ đếm; vận tốc quán tính vẫn được giữ. Với Ridge và Lasso, `loss_train` là MSE trên thang chuẩn hóa, còn tiêu chí theo dõi là nửa MSE cộng điều chuẩn.

Phép co mềm của Lasso tác động lên hệ số sau bước quán tính, không tác động lên hệ số chặn. Dù phép co có thể đưa hệ số nhỏ về 0, bản `so_sao` đã chốt vẫn có 10.004/10.004 hệ số khác 0. `ClipRegressor` giới hạn dự đoán trên thang sao gốc về $[1;5]$.

### 3.4.5. PCA cho chủ đề phàn nàn

`PrincipalComponents` trong `src/train_pca.py` học các hướng chiếu từ ma trận TF-IDF của 2.250 review train 1–2 sao. Ma trận đặc đầu vào có kích thước 2.250 × 1.000; ma trận hiệp phương sai có kích thước 1.000 × 1.000. PCA dùng phân rã trị riêng của ma trận đối xứng, không lặp qua các epoch.

```text
HỌC_PCA(X, n_components):
    N, d ← kích thước X; k ← min(n_components, d, N)
    μ ← trung bình từng cột; A ← X − μ
    C ← Aᵀ A / (N − 1)
    λ, V ← np.linalg.eigh(C)
    Sắp λ giảm dần và sắp các cột V tương ứng; chặn λ âm về 0
    W ← chuyển vị của k cột đầu của V
    Với mỗi hàng W_j:
        r ← vị trí đầu tiên có |W_jr| lớn nhất
        W_j ← W_j × sign(W_jr)
    Lưu μ, W, k trị riêng đầu và tỷ lệ từng trị riêng này trên tổng mọi trị riêng

CHIẾU(X_mới):
    Z ← (X_mới − μ) Wᵀ
    Nếu whiten: chia từng cột j cho căn bậc hai của max(λ_j, 10⁻¹²)
    Áp dụng dấu từng cột theo ColumnSigner; trả về Z sau đổi dấu
```

Bản chốt giữ tám thành phần, `whiten=False` và `THEME_SIGN` rỗng. Quy tắc đặt dấu trong `fit` làm cho hệ số có trị tuyệt đối lớn nhất của mỗi hướng mang dấu dương. Để chấm validation, `pca_metrics` trong `src/metrics.py` tái tạo $\hat X=ZW+\mu$ và tính $1-\sum(X-\hat X)^2/\sum(X-\mu)^2$ với trung bình đã học trên train. Tỷ lệ phương sai giữ lại trên validation là 0,0619.

### 3.4.6. Hiệu chỉnh xác suất và chọn ngưỡng

`finalize` trong `src/finalize.py` dùng `FrozenEstimator` để cố định mô hình gốc khi hiệu chỉnh `xac_suat_huy` có `class_weight` là `balanced`. Với `scikit-learn` 1.10.0, đầu vào của sigmoid là logit của tỷ lệ phiếu hủy $f$. Với $0<f<1$:

$$
p=\frac{1}{1+\exp(a\,\operatorname{logit}(f)+b)},\qquad
\operatorname{logit}(f)=\ln\frac{f}{1-f},\qquad
a\approx-0{,}878662,\quad b\approx0{,}638465.
$$

Mã nguồn gọi `CalibratedClassifierCV` để học và áp dụng phép hiệu chỉnh trên validation. Khi tìm ngưỡng, `_group_end` đánh dấu **phần tử cuối của từng nhóm điểm bằng nhau trong dãy đã sắp**, kể cả phần tử cuối dãy. Nếu cắt ở giữa nhóm, điều kiện so sánh có dấu bằng khi vận hành sẽ lấy thêm các mẫu cùng điểm, làm thay đổi tỷ lệ đã tính.

```text
CHỐT_XÁC_SUẤT_HỦY(mô_hình_chính, X_val, y_val):
    Nếu class_weight = balanced:
        Bọc mô hình bằng FrozenEstimator
        Khớp CalibratedClassifierCV với method sigmoid trên X_val, y_val
    p ← xác suất lớp hủy của mô hình sau bước trên
    low  ← NGƯỠNG_NHÓM(p, y_val, tăng dần, tỷ lệ ≤ 10%)
    high ← NGƯỠNG_NHÓM(p, y_val, giảm dần, tỷ lệ ≥ 80%)
    Lưu mô hình, low, high; xóa bảng đêm lưu đệm

NGƯỠNG_NHÓM(p, y, thứ_tự, điều_kiện):
    Sắp p theo thứ_tự và hoán vị y tương ứng; đánh số từ 1 tới N
    Với i từ 1 đến N:
        cuối_nhóm[i] ← (i = N) hoặc (p[i] khác p[i+1])
        tỷ_lệ[i] ← tổng y[1..i] / i
    H ← các i vừa là cuối nhóm vừa thỏa điều_kiện trên tỷ_lệ[i]
    Nếu H rỗng: trả về None
    Trả về p[max(H)]

CHỐT_NGƯỠNG_KHẨN(p, y):
    pos ← các p có y = 1 trên validation, sắp giảm dần
    k ← làm tròn lên (0,90 × số phần tử pos)
    Nếu k = 0: trả về 1
    Trả về phần tử thứ k của pos, tính từ 1
```

Hai lần gọi `NGƯỠNG_NHÓM` đều lấy đoạn đầu **dài nhất** đạt điều kiện. Do chiều sắp khác nhau, kết quả là ngưỡng Thấp lớn nhất và ngưỡng Cao nhỏ nhất trong các điểm hợp lệ. Hàm chọn ngưỡng khẩn chỉ sắp điểm của lớp dương; khi áp dụng, mọi review có điểm bằng ngưỡng cũng được gắn cờ.

| Quyết định | Điều kiện xấp xỉ khi làm tròn ngưỡng | Kết quả trên validation |
|---|---|---|
| Thấp | $p\leq 0{,}3536$, tối đa 51/100 phiếu | 9.000 đơn, tỷ lệ hủy 9,99% |
| Trung bình | Nằm giữa hai ngưỡng | 2.122 đơn, tỷ lệ hủy 52,7% |
| Cao | $p\geq 0{,}6538$, từ 81/100 phiếu | 1.968 đơn, tỷ lệ hủy 80,4% |
| Cần phản hồi gấp | Xác suất khẩn ≥ 0,5211 | Recall 0,9004, precision 0,7282 |

Ứng dụng so sánh với giá trị đầy đủ lưu trong `.json`. F1 validation 0,7029 của lần chạy `xac_suat_huy` được tính trước hiệu chỉnh. Sau hiệu chỉnh, F1 validation tại ngưỡng 0,5 là 0,6627. Hai ngưỡng nghiệp vụ ở bảng trên dùng để chia ba mức rủi ro.

### 3.4.7. Từ lá cây đến hành động

`leaf_table` trong `src/actions.py` đưa các đơn train qua bước `prep` và hàm `apply` của cây. Mỗi lá lưu số đơn, tỷ lệ hủy, tỷ lệ `Sat_ngay` trên toàn lá, tỷ lệ khách nhóm, tỷ lệ không đặt cọc và trung vị `lead_time`. Một đơn được tính vào nhóm nếu `customer_type` thuộc `Group`, `Transient-Party` hoặc `market_segment` bằng `Groups`.

```text
HÀNH_ĐỘNG_CỦA_LÁ(r, g, u):
    r ← tỷ lệ hủy; g ← tỷ lệ khách nhóm; u ← tỷ lệ No Deposit của lá
    Nếu r ≥ 80% và g ≥ 50%: trả về "Liên hệ trưởng đoàn / đại lý xác nhận danh sách"
    Nếu r ≥ 80% và u ≥ 50%: trả về "Đề nghị yêu cầu đặt cọc"
    Nếu r ≥ 80%: trả về "Gọi điện xác nhận"
    Nếu r > 10%: trả về "Gửi email / SMS nhắc xác nhận"
    Trả về "Không cần hành động"
```

`action_for` dùng điều kiện đúng đầu tiên trong `LEAF_ACTION_RULES`. Bảng đã tính trên train được sao chép vào thông tin chốt của `luat_rui_ro_huy`; khi có đơn mới chỉ cần tìm mã lá và tra bảng.

### 3.4.8. Luồng suy luận

```mermaid
flowchart TD
    A["Nạp mô hình chính và siêu dữ liệu"] --> B{"Đầu vào"}
    B -->|"Một đơn hoặc lô đơn"| C["Tạo cột suy ra, tính xác suất hủy và thời điểm hủy"]
    C --> D["Tính tiền, mức rủi ro và tra hành động theo lá"]
    D --> E["Hiển thị đơn theo tiền có thể mất"]
    D -->|"Lô đơn đã chấm"| F["Tổng hợp 30 đêm theo ngày tham chiếu"]
    F --> G["Chọn Ridge theo khoảng cách đến đêm"]
    G --> H["Trừ dự báo và MAE validation khỏi sức chứa để tính số đơn nhận thêm"]
    B -->|"Lô review"| I["Chuẩn hóa nội dung"]
    I --> J["Dự đoán xác suất khẩn, cảm xúc và số sao"]
    J --> K["Lọc theo ngưỡng khẩn và xếp giảm dần"]
    J -->|"Cảm xúc tiêu cực"| L["Chiếu PCA và đếm theo điểm lớn nhất"]
    L --> M["Nhân số lượt với mức ảnh hưởng và xếp ưu tiên"]
```

#### a) Suy luận cho một đơn mới hoặc một lô đơn

`OneBookingPage.predict` chuyển biểu mẫu thành bảng một dòng. `BookingPage.load` đọc CSV thành bảng nhiều dòng. Cả hai dùng `Models.score` và `score_bookings` trong `src/revenue.py`.

```text
CHẤM_ĐƠN(df):
    d ← add_derived(df); chuyển country sang kiểu object
    X ← booking_X(d, USE_CHANGEABLE)
    p ← xác suất lớp 1 từ xac_suat_huy đã hiệu chỉnh
    Q ← phân bố xác suất từ thoi_diem_huy
    q ← cột của Q ứng với Sat_ngay, tra theo classes_
    V ← adr × total_nights
    Nếu deposit_type = Non Refund: kỳ_vọng ← V; có_thể_mất ← 0
    Ngược lại: kỳ_vọng ← (1 − p) × V; có_thể_mất ← p × q × V
    Nếu p ≥ high: mức ← Cao
    Nếu không và p ≤ low: mức ← Thấp
    Còn lại: mức ← Trung bình
    lá ← áp dụng tiền xử lý và cây luat_rui_ro_huy cho X
    hành_động ← tra chuỗi mã lá trong leaf_actions, mặc định chuỗi rỗng
    Gắn vào d các kết quả trên, ba xác suất điều kiện và p_late = p × q
    Trả về bảng sắp theo có_thể_mất giảm dần
```

`p_late_given_cancel` là xác suất sát ngày **nếu hủy**, còn `p_late` là xác suất vừa hủy vừa sát ngày. Sự khác biệt này quyết định cách tính tiền có thể mất. Trên giao diện lô đơn, `BookingPage.update_view` chỉ hiển thị đơn có ngày đến sau ngày tham chiếu, nhưng chuyển **toàn bộ bảng đã chấm** cho trang dự báo.

#### b) Dự báo 30 đêm tới

`BookingPage.load` lấy ngày tham chiếu mặc định là ngày đến sớm nhất trừ một ngày, trừ trường hợp tệp mẫu `upcoming_bookings.csv` trong thư mục mẫu có `demo_today.txt` đi kèm. Người dùng có thể cập nhật ngày trên giao diện. `upcoming_night_features` và `forecast_upcoming` trong `src/revenue.py` thực hiện các bước sau:

```text
DỰ_BÁO_ĐÊM(bảng_đã_chấm, today):
    Lấy các đơn có total_nights > 0; tách thành từng đêm lưu trú
    Chỉ giữ đêm từ today + 1 đến today + 30
    Tạo đủ cặp (khách sạn trong bảng đã chấm, đêm trong khoảng trên)
    Với mỗi cặp:
        Với j thuộc {0, 7, 14}:
            hold_j ← đếm dòng của cặp có booking_date ≤ today − j ngày
        exp_cancel ← tổng p_cancel của dòng có booking_date ≤ today
                     và arrival_date > today trong cặp
        Điền 0 cho thống kê thiếu; thêm thứ, cờ cuối tuần, tháng và năm
        h ← số ngày từ today đến đêm
        k ← mốc lớn nhất trong {7, 14, 30} không vượt h; nếu không có lấy 7
    Với mỗi nhóm có cùng k:
        Gán otb_k, otb_(k+7), otb_(k+14) lần lượt từ hold_0, hold_7, hold_14
        Gán exp_cancel_k từ exp_cancel
        forecast ← dự đoán của Pipeline Ridge mốc k
        mae ← MAE validation trong thông tin chốt của mốc k
    C ← sức chứa theo khách sạn từ thông tin chốt của mốc nhỏ nhất
    free_rooms ← C − forecast
    can_accept ← max(0, floor(free_rooms − mae))
    Trả về bảng đêm
```

Với 30 đêm, mốc 7 xử lý ngày thứ 1–13, mốc 14 xử lý ngày thứ 14–29 và mốc 30 xử lý ngày thứ 30. Dùng mốc 7 cho sáu ngày đầu là phép gần đúng. Khác với bảng lịch sử, các biến `hold_0`, `hold_7`, `hold_14` lấy ngày tham chiếu làm gốc. Lô đơn còn hiệu lực hôm nay không chứa những đơn đã hủy từ mốc trước đến hôm nay, nên hai số đếm quá khứ cũng là xấp xỉ.

#### c) Suy luận cho lô review mới

Trong `app/hotel_app.py`, `Models.__init__` tính mức ảnh hưởng từ hệ số Logistic của `luat_chu_de` và trị riêng của PCA. `ReviewPage.load` phân tích lô, còn `ReviewPage.show_themes` xếp chủ đề. Việc nhân hệ số với căn trị riêng diễn ra khi tính **mức ảnh hưởng**, không phải khi chuẩn hóa đầu vào cho Logistic.

```text
PHÂN_TÍCH_REVIEW(CSV):
    Khi nạp mô hình:
        Với thành phần j: a_j ← max(hệ_số_Logistic_j × sqrt(λ_j), 0)
        ảnh_hưởng ← a / tổng(a), dùng mẫu số 1 nếu tổng bằng 0
    Đọc CSV; text ← normalize_text(cột Review)
    p ← xác suất lớp 1 từ review_khan(text)
    sent ← nhãn từ cam_xuc(text); sao ← dự đoán từ so_sao(text)
    Gắn p, tên cảm xúc và sao vào bảng review
    Danh sách khẩn ← các dòng có p ≥ ngưỡng đã lưu, sắp theo p giảm dần
    Hiển thị số review, tỷ lệ từng cảm xúc và số review khẩn
    Xóa các dòng chủ đề cũ; negative ← text có sent = Tieu_cuc
    Nếu negative rỗng: kết thúc với bảng chủ đề rỗng
    Z ← chu_de_phan_nan.transform(negative)
    Với mỗi dòng Z: cộng 1 cho thành phần có điểm lớn nhất
    Ghép số lượt với ảnh_hưởng theo tên thành phần; điền 0 cho số lượt thiếu
    ưu_tiên ← số_lượt × ảnh_hưởng
    Gắn từ khóa; sắp giảm dần theo ưu_tiên, rồi theo số_lượt
```

Các mức ảnh hưởng dương sau khi chuẩn hóa là `PC6` 0,431; `PC2` 0,387; `PC7` 0,111 và `PC8` 0,071. Bốn thành phần còn lại có mức ảnh hưởng bằng 0. Mỗi review tiêu cực chỉ được đếm một lần, theo điểm lớn nhất có dấu chứ không theo trị tuyệt đối. Vì vậy, bảng ưu tiên có thể thay đổi theo cơ cấu phàn nàn của từng lô dù hệ số mô hình được giữ cố định.
