## Cấu hình mô hình và môi trường thực nghiệm

### Tham số và siêu tham số

Tham số là các giá trị mô hình học từ tập train. Với Random Forest, đó là đặc trưng và ngưỡng chia tại từng nút cùng phân bố lớp ở mỗi lá. Với Lasso Regression, Softmax Regression và Logistic Regression, đó là trọng số của từng đặc trưng và hệ số chặn.

Siêu tham số được đặt trước khi huấn luyện. Random Forest được huấn luyện riêng cho Task 1 (Có hủy không) và Task 2 (Thời điểm hủy) với hai cấu hình trong @bang-cau-hinh-cay. Ba mô hình còn lại có cấu hình trong @bang-cau-hinh-tuyen-tinh.

Bảng: Cấu hình Random Forest của Task 1 và Task 2 {#bang-cau-hinh-cay cot=6.4,4.8,4.8}
| Siêu tham số | Task 1. Có hủy không | Task 2. Thời điểm hủy |
|---|---|---|
| Số cây (`n_estimators`) | 100 | 100 |
| Độ đo chia nút (`criterion`) | Entropy | Gini |
| Độ sâu tối đa (`max_depth`) | Không giới hạn | 12 |
| Số mẫu tối thiểu mỗi lá (`min_samples_leaf`) | 7 | 2 |
| Số mẫu tối thiểu để chia nút (`min_samples_split`) | 2 | 2 |
| Đặc trưng xét mỗi nút (`max_features`) | 33%, tức 47 | 33%, tức 22 |
| Cân bằng lớp (`class_weight`) | Có | Có |
| Cách gộp kết quả (`voting`) | Soft Voting | Soft Voting |
| Số nhóm quốc gia | 31 | 11 |
| Số nhóm đại lý | 51 | Không dùng |
| Đặc trưng lịch | Có | Không |
| Số đặc trưng sau biến đổi | 144 | 69 |

Bảng: Cấu hình của ba mô hình dùng cho đánh giá {#bang-cau-hinh-tuyen-tinh cot=4.6,3.8,3.8,3.8}
| Siêu tham số | Task 3. Số sao | Task 4. Cảm xúc | Task 5. Cần phản hồi gấp |
|---|---|---|---|
| Mô hình | Lasso | Softmax | Logistic |
| Số từ và cụm từ TF-IDF | 10.000 | 20.000 | 20.000 |
| Số văn bản tối thiểu (`min_df`) | 2 | 3 | 3 |
| Cách tính tần suất | $\text{tf}$ | $1+\ln(\text{tf})$ | $1+\ln(\text{tf})$ |
| Đặc trưng thêm | 4 (khen chê) | 7 (khen chê, phủ định, độ dài) | Không |
| Loại phạt | L1 | L2 | L2 |
| Hệ số phạt $\alpha$ | 0,000001 | 0,00002 | 0,00001 |
| Learning rate | 0,1 cố định | 0,5 thích ứng | 0,5 thích ứng |
| Batch size | 256 | 256 | 256 |
| Momentum | 0,9 | 0,9 | 0,9 |
| Số epoch tối đa | 200 | 200 | 200 |
| Ngưỡng cải thiện (`tol`) | 0,001 | 0,0001 | 0,0001 |
| Số epoch chờ | 5 | 5 | 5 |
| Cân bằng lớp (`class_weight`) | Không áp dụng | Có | Không |

Ba mô hình này dùng Mini-batch Gradient Descent và theo dõi hàm mục tiêu $J$ trên tập train sau mỗi epoch. Khi $J$ không giảm thêm quá `tol` trong 5 epoch liên tiếp, Task 3 dừng huấn luyện, còn Task 4 và Task 5 chia learning rate cho 5 rồi chạy tiếp và chỉ dừng khi learning rate sau phép chia không còn lớn hơn $10^{-6}$. Ba lần huấn luyện dừng sau 37, 84 và 104 epoch, và mô hình giữ trọng số của epoch cuối.

### Cách lựa chọn tham số

Các cấu hình được huấn luyện trên tập train và so sánh trên tập validation theo chỉ số chính của từng task (mục 4.3). Khi hai cấu hình có chỉ số chính gần bằng nhau, thứ tự ưu tiên dựa trên các chỉ số phụ, mức chênh lệch giữa tập train và tập validation, và số đặc trưng. Tập test không tham gia chọn cấu hình.

Sau khi chọn cấu hình, tập validation được dùng tiếp cho ba bước hậu xử lý:

- Hiệu chỉnh xác suất của Task 1 và Task 2 bằng Sigmoid Calibration.
- Chọn hai ngưỡng chia nhóm rủi ro Thấp, Trung bình và Cao cho Task 1.
- Chọn ngưỡng gắn cờ khẩn cho Task 5: ngưỡng lớn nhất vẫn đạt recall ít nhất 90%.

Các bước có yếu tố ngẫu nhiên đều đặt `random_state` bằng 42.

### Ngôn ngữ, công cụ và thư viện

Hệ thống được viết bằng Python 3.14. Phần huấn luyện của bốn mô hình được tự cài đặt bằng NumPy. Các thư viện trong @bang-thu-vien phục vụ xử lý dữ liệu, biến đổi đặc trưng, đánh giá và giao diện.

Bảng: Thư viện và công cụ sử dụng {#bang-thu-vien cot=5.5,10.5}
| Thư viện | Vai trò |
|---|---|
| NumPy 2.5.5 | Cài đặt thuật toán huấn luyện, tính toán trên mảng |
| SciPy 1.18.1 | Lưu và tính toán ma trận thưa của văn bản |
| pandas 3.1.2, PyArrow 26.0.1 | Đọc, xử lý và lưu dữ liệu dạng bảng |
| scikit-learn 1.10.0 | Chia tập, biến đổi đặc trưng, pipeline, chỉ số đánh giá, hiệu chỉnh xác suất |
| joblib 1.6.0 | Huấn luyện song song các cây, lưu mô hình |
| Matplotlib 3.11.2, Tkinter | Vẽ biểu đồ, xây dựng giao diện |

### Cấu hình phần cứng và phần mềm

Các mô hình được huấn luyện trên CPU của máy tính cá nhân: AMD Ryzen 7 7735HS (8 nhân, 16 luồng), RAM 16 GB, Windows 11. Riêng Lasso của Task 3 được huấn luyện trên một máy Windows 11 khác với cùng phiên bản NumPy.

Thời gian huấn luyện từ Task 1 đến Task 5 lần lượt là 130, 12, 60, 222 và 97 giây. Thời gian của Task 3 không so sánh trực tiếp được với các task khác do khác máy.
