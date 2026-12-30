## Cấu hình mô hình và môi trường thực nghiệm

### Tham số và siêu tham số

Tham số mô hình là các đại lượng được thuật toán tự học từ tập train trong quá trình huấn luyện. Với các mô hình tuyến tính (Logistic Regression, Softmax Regression, Ridge Regression [5], Lasso Regression [6]), tham số gồm vector hoặc ma trận trọng số $w$ gắn với từng đặc trưng và hệ số chặn $b$. Với Decision Tree [8] và Random Forest [9], tham số được học là cấu trúc cây gồm các cặp đặc trưng và ngưỡng chia tại mỗi nút trong, cùng phân bố lớp tại từng nút lá.

Siêu tham số là các giá trị cấu hình trước khi huấn luyện nhằm kiểm soát độ phức tạp, mức độ Regularization L1/L2 và quá trình tối ưu hóa. Với Random Forest và Decision Tree, siêu tham số gồm số lượng cây, tiêu chí chia nút (Gini hoặc Entropy), độ sâu tối đa (`max_depth`), số mẫu tối thiểu ở mỗi lá (`min_samples_leaf`), tỷ lệ đặc trưng xét tại mỗi nút (`max_features`), cân bằng trọng số lớp (`class_weight`) và cơ chế bỏ phiếu (Soft Voting). Với bốn mô hình tuyến tính tối ưu bằng Mini-batch Gradient Descent kèm Momentum, siêu tham số gồm hệ số phạt $\alpha$, learning rate, lịch điều chỉnh learning rate, kích thước batch, hệ số Momentum, ngưỡng dừng `tol`, số epoch tối đa, giới hạn từ vựng TF-IDF (`max_features`, `min_df`, $n$-gram) và các nhóm đặc trưng bổ sung.

Toàn bộ cấu hình đã chốt của chín mô hình chính, số đặc trưng sau biến đổi và số epoch chạy thực tế được liệt kê trong @bang-cau-hinh-9-mo-hinh.

Bảng: Siêu tham số chính của chín mô hình đã chốt {#bang-cau-hinh-9-mo-hinh cot=2.8,2.4,1.6,9.2}
| Mô hình | Thuật toán | Số cột | Siêu tham số chính |
|---|---|---:|---|
| Xác suất hủy | Random Forest | 144 | 100 cây, Entropy, không giới hạn `max_depth` (sâu nhất 55), `min_samples_leaf` 7, `max_features` 33%, `class_weight` balanced, Soft Voting; 366.624 lá |
| Thời điểm hủy | Random Forest | 69 | 100 cây, Gini, `max_depth` 12, `min_samples_leaf` 2, `max_features` 33%, `class_weight` balanced, Soft Voting; 65.828 lá |
| Cây luật rủi ro | Decision Tree | 96 | Gini, `max_depth` 6, `min_samples_leaf` 200, `class_weight` None; 93 nút, 47 lá |
| Phòng 7 ngày | Ridge | 33 | $\alpha = 0{,}05$; learning rate $0{,}01$ cố định; batch 128; Momentum $0{,}5$; `tol` $10^{-6}$; 166/1.000 epoch |
| Phòng 14 ngày | Ridge | 33 | $\alpha = 0{,}05$; các tham số tối ưu như mốc 7 ngày; 170/1.000 epoch |
| Phòng 30 ngày | Ridge | 33 | $\alpha = 0{,}3$; các tham số tối ưu như mốc 7 ngày; 66/1.000 epoch |
| Đánh giá khẩn | Logistic | 10.000 | TF-IDF 1–2 từ, `min_df` 2; $\alpha = 10^{-5}$; learning rate $0{,}5$ thích ứng; batch 256; Momentum $0{,}9$; `tol` $10^{-4}$; `class_weight` None; 103/200 epoch |
| Cảm xúc | Softmax | 20.007 | TF-IDF 1–2 từ, `min_df` 3, cộng 7 đặc trưng khen chê, phủ định, độ dài; $\alpha = 2\cdot 10^{-5}$; learning rate $0{,}5$ thích ứng; batch 256; Momentum $0{,}9$; `tol` $10^{-4}$; `class_weight` balanced; 84/200 epoch |
| Số sao | Lasso | 10.004 | TF-IDF 1–2 từ (không log tần suất), `min_df` 2, cộng 4 đặc trưng khen chê; $\alpha = 10^{-6}$; learning rate $0{,}1$ cố định; batch 256; Momentum $0{,}9$; `tol` $10^{-3}$; 37/200 epoch; cắt đầu ra về $[1; 5]$ |

Trong nhóm cây và rừng, mô hình xác suất hủy dùng 31 nhóm quốc gia và 51 nhóm đại lý phổ biến nhất, cây luật rủi ro dùng 11 nhóm quốc gia và 21 nhóm đại lý kèm thêm lịch sử đặt phòng, còn mô hình thời điểm hủy giữ 69 cột cơ bản. Với sáu mô hình tuyến tính, thuật toán không bật early stopping mà theo dõi hàm mục tiêu trên tập train và dừng khi mức giảm nhỏ hơn `tol` hoặc đạt số epoch tối đa.

### Cách lựa chọn tham số

Nhóm thử nghiệm nhiều tổ hợp siêu tham số và nhóm đặc trưng bổ sung trên tập train, sau đó chấm điểm trên tập validation theo chỉ số chính của từng bài toán: F1 lớp Hủy cho xác suất hủy và cây luật rủi ro, macro-F1 cho thời điểm hủy và cảm xúc, PR-AUC cho đánh giá khẩn, MAE cho dự báo số phòng và dự đoán số sao. Tập test hoàn toàn không tham gia vào quá trình dò và chọn cấu hình.

Bên cạnh điểm chính trên validation, nhóm xét thêm độ ổn định giữa train và validation nhằm hạn chế overfitting, cùng các chỉ số bổ trợ như accuracy, ROC-AUC, PR-AUC và log loss. Khi một cấu hình thử nghiệm chỉ cải thiện rất nhỏ chỉ số chính nhưng làm mô hình phức tạp hơn đáng kể hoặc nới rộng khoảng cách giữa train và validation, nhóm giữ phương án đơn giản và ổn định hơn. Hạt giống ngẫu nhiên `random_state` được cố định bằng 42 ở mọi bước chia tập và huấn luyện mô hình đã chốt.

Sau khi chọn xong cấu hình chính, tập validation được dùng tiếp cho bước hậu xử lý: hiệu chỉnh xác suất bằng Sigmoid Calibration (Platt Scaling) cho hai mô hình Random Forest do dùng `class_weight` balanced, xác định hai ngưỡng rủi ro hủy (0,2648 và 0,6457), chọn ngưỡng khẩn 0,2016 để đạt recall tối thiểu 0,90 và tính biên an toàn ở phân vị 90% phần dự báo thiếu cho từng mốc dự báo phòng. Riêng sức chứa ước tính (225 phòng cho City Hotel và 184 phòng cho Resort Hotel) được tính tại phân vị 99% của số phòng có khách trên tập train.

### Ngôn ngữ, công cụ và thư viện

Toàn bộ hệ thống tiền xử lý, huấn luyện và đánh giá được phát triển bằng ngôn ngữ Python. Phần lõi của sáu thuật toán học máy chính (Decision Tree, Random Forest, Logistic Regression, Softmax Regression, Ridge Regression, Lasso Regression) do nhóm tự cài đặt bằng thư viện NumPy nhằm kiểm soát trực tiếp quá trình phân nhánh, cập nhật gradient và ghi nhật ký từng epoch.

Thư viện scikit-learn được sử dụng cho các bước chia tập phân tầng, xây dựng pipeline biến đổi đặc trưng (`ColumnTransformer`, `OneHotEncoder`, `StandardScaler`, `TfidfVectorizer`), tính bộ chỉ số đánh giá và thực hiện Sigmoid Calibration. Dữ liệu dạng bảng được xử lý bằng pandas và lưu trữ ở định dạng Parquet qua PyArrow để bảo toàn kiểu dữ liệu. Thư viện SciPy hỗ trợ ma trận thưa cho văn bản, joblib dùng để tuần tự hóa mô hình, Matplotlib dùng để vẽ biểu đồ và Tkinter xây dựng giao diện ứng dụng.

### Cấu hình phần cứng và phần mềm

Quá trình huấn luyện, dò tham số và đánh giá mô hình được thực hiện trên CPU của máy tính cá nhân sử dụng bộ xử lý AMD Ryzen 7 7735HS (8 nhân, 16 luồng) và 16 GB RAM, chạy hệ điều hành Windows 11 Pro (bản 10.0.26300). Nhóm cố định các phiên bản thư viện gồm Python 3.14 (bản 3.14.10 trên máy chính), NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0, joblib 1.6.0, PyArrow 26.0.1 và Matplotlib 3.11.2. Riêng mô hình dự đoán số sao được huấn luyện trên môi trường Windows 11 bản 10.0.26100 với Python 3.14.6 và NumPy 2.5.5 trước khi nạp lại để chốt trên máy chính.

Thời gian huấn luyện một lần chạy cho từng cấu hình đã chốt dao động từ dưới 1 giây với mỗi mô hình Ridge, 4 giây với cây luật rủi ro, 12 giây với mô hình thời điểm hủy, 48 giây với mô hình đánh giá khẩn, 60 giây với mô hình số sao, 130 giây với mô hình xác suất hủy và lâu nhất là 222 giây với mô hình cảm xúc do phải xử lý 20.007 đặc trưng trên 105.000 văn bản.
