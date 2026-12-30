## Cấu hình mô hình và môi trường thực nghiệm

### Tham số và siêu tham số

Tham số là các giá trị mô hình học trực tiếp từ tập train. Với Random Forest (gồm các cây Decision Tree thành phần), tham số là đặc trưng và ngưỡng chia tại từng nút trong cùng phân bố lớp tại các nút lá. Với ba mô hình tuyến tính gồm Lasso Regression, Softmax Regression và Logistic Regression, tham số là các trọng số của đặc trưng và hệ số chặn.

Siêu tham số được thiết lập trước khi huấn luyện. Hệ thống gồm bốn mô hình, trong đó Random Forest được huấn luyện riêng cho Task 1 (Có hủy không) và Task 2 (Thời điểm hủy) với hai nhãn và hai bộ cấu hình khác nhau. @bang-cau-hinh-cay và @bang-cau-hinh-tuyen-tinh tổng hợp cấu hình đã chốt của năm task.

Bảng: Cấu hình của Random Forest cho Task 1 và Task 2 {#bang-cau-hinh-cay cot=5.6,5.2,5.2}
| Siêu tham số | Task 1 (Có hủy không) | Task 2 (Thời điểm hủy) |
|---|---|---|
| Số đặc trưng sau biến đổi | 144 | 69 |
| Số nhóm quốc gia; đại lý | 31; 51 | 11; không dùng |
| Nhóm đặc trưng thêm | Đại lý, lịch | Không |
| Số cây (`n_estimators`) | 100 | 100 |
| Độ đo chia nút (`criterion`) | Entropy | Gini |
| Độ sâu tối đa (`max_depth`) | Không giới hạn (tối đa 55) | 12 |
| Mẫu tối thiểu mỗi lá (`min_samples_leaf`) | 7 | 2 |
| Mẫu tối thiểu chia nút (`min_samples_split`) | 2 | 2 |
| Đặc trưng xét mỗi nút (`max_features`) | 33% (47 đặc trưng) | 33% (22 đặc trưng) |
| Cân bằng lớp (`class_weight`) | Có | Có |
| Gộp kết quả (`voting`) | Soft Voting | Soft Voting |
| Tổng số lá | 366.624 | 65.828 |

Bảng: Cấu hình của ba mô hình tuyến tính cho Task 3, Task 4 và Task 5 {#bang-cau-hinh-tuyen-tinh cot=5.5,3.5,3.5,3.5}
| Siêu tham số | Task 3 (Số sao) | Task 4 (Cảm xúc) | Task 5 (Cần phản hồi gấp) |
|---|---|---|---|
| Mô hình | Lasso | Softmax | Logistic |
| TF-IDF (từ đơn và cụm hai từ) | 10.000, `min_df` 2, tf thường | 20.000, `min_df` 3, $1 + \ln(\text{tf})$ | 20.000, `min_df` 3, $1 + \ln(\text{tf})$ |
| Đặc trưng thêm | 4 (khen chê) | 7 (khen chê, phủ định, độ dài) | 0 |
| Tổng số đặc trưng | 10.004 | 20.007 | 20.000 |
| Phạt và hệ số $\alpha$ | L1, $\alpha = 0{,}000001$ | L2, $\alpha = 0{,}00002$ | L2, $\alpha = 0{,}00001$ |
| Learning rate | 0,1 cố định | 0,5 thích ứng | 0,5 thích ứng |
| Batch; Momentum | 256; 0,9 | 256; 0,9 | 256; 0,9 |
| Epoch tối đa; đã chạy | 200; 37 | 200; 84 | 200; 104 |
| Epoch có hàm mục tiêu tốt nhất | 32 | 54 | 69 |
| Ngưỡng `tol`; số epoch chờ | 0,001; 5 | 0,0001; 5 | 0,0001; 5 |
| Cân bằng lớp (`class_weight`) | Không áp dụng | Có | Không |

Cả ba mô hình tuyến tính đều dùng thuật toán Mini-batch Gradient Descent với quán tính Momentum, theo dõi trực tiếp hàm mục tiêu $J$ trên tập train sau mỗi epoch và không tách tập holdout dừng sớm. Nếu sau 5 epoch liên tiếp giá trị $J$ không giảm thêm ít nhất bằng `tol` so với mức thấp nhất trước đó, mô hình có learning rate cố định (Task 3) sẽ dừng huấn luyện. Hai mô hình có learning rate thích ứng (Task 4 và Task 5) chia learning rate cho 5 rồi tiếp tục huấn luyện, chỉ dừng khi learning rate giảm xuống ngưỡng tối thiểu (khi giá trị chia 5 không vượt quá $10^{-6}$).

Do không bật cơ chế tách holdout dừng sớm và quá trình huấn luyện không xảy ra phân kỳ, bộ trọng số được giữ lại ở cả ba mô hình tuyến tính là trọng số của **epoch cuối cùng** (epoch 37 ở Task 3, epoch 84 ở Task 4 và epoch 104 ở Task 5), chứ không khôi phục về epoch có $J$ thấp nhất; trọng số ở epoch tốt nhất chỉ được khôi phục khi bật dừng sớm trên holdout hoặc khi hàm mục tiêu phân kỳ. Riêng ở Task 3, với $\alpha = 0{,}000001$, toàn bộ 10.004 trên 10.004 hệ số đều khác 0 nên Regularization L1 không loại bỏ đặc trưng nào; giá trị dự đoán số sao được cắt về đoạn $[1, 5]$, còn chuẩn hóa z-score chỉ áp dụng cho nhãn `Rating` trong lúc huấn luyện và không dùng cho đặc trưng đầu vào.

### Cách lựa chọn tham số

Nhiều cấu hình siêu tham số và nhóm đặc trưng bổ sung được huấn luyện trên tập train rồi đối chiếu trên tập validation theo chỉ số chính của từng task (nêu tại mục 4.3). Khi các cấu hình cho chỉ số chính gần tương đương, cấu hình được chọn cân nhắc thêm chỉ số phụ, mức chênh lệch giữa tập train và tập validation nhằm hạn chế overfitting và độ phức tạp của mô hình. Tập test không tham gia vào bất kỳ bước chọn cấu hình nào.

Sau khi chốt mô hình từ tập validation, tập dữ liệu này tiếp tục được dùng cho các bước hậu xử lý: hiệu chỉnh xác suất bằng Sigmoid Calibration (Platt Scaling) cho Task 1 và Task 2 (vì đều sử dụng cân bằng lớp), xác định hai ngưỡng rủi ro Thấp và Cao cho Task 1, và chọn ngưỡng phân loại khẩn cho Task 5 (ngưỡng xác suất lớn nhất vẫn đạt recall lớp khẩn từ 90% trở lên). Mọi bước có yếu tố ngẫu nhiên đều cố định `random_state` bằng 42.

### Ngôn ngữ, công cụ và thư viện

Dự án được phát triển bằng Python 3.14. Phần thuật toán huấn luyện của cả bốn mô hình (bao gồm cả cây Decision Tree thành phần trong Random Forest) được cài đặt trực tiếp bằng NumPy, còn các thư viện bên ngoài hỗ trợ xử lý dữ liệu, biến đổi đặc trưng, tính chỉ số và giao diện như liệt kê trong @bang-thu-vien.

Bảng: Các thư viện và công cụ sử dụng {#bang-thu-vien cot=5,11}
| Thư viện / công cụ | Vai trò |
|---|---|
| NumPy 2.5.5, SciPy 1.18.1 | Cài đặt thuật toán huấn luyện, tính toán mảng và ma trận thưa cho văn bản |
| pandas 3.1.2, PyArrow 26.0.1 | Đọc, xử lý và lưu trữ dữ liệu dạng bảng |
| scikit-learn 1.10.0 | Chia tập dữ liệu, biến đổi đặc trưng, pipeline, tính chỉ số và hiệu chỉnh xác suất |
| joblib 1.6.0 | Huấn luyện song song các cây trong Random Forest và lưu trữ mô hình |
| Matplotlib 3.11.2, Tkinter | Vẽ biểu đồ phân tích dữ liệu và xây dựng giao diện ứng dụng |

### Cấu hình phần cứng và phần mềm

Quá trình huấn luyện thực hiện trên CPU của máy tính cá nhân trang bị bộ xử lý AMD Ryzen 7 7735HS (8 nhân, 16 luồng), dung lượng RAM 16 GB, hệ điều hành Windows 11. Riêng mô hình Lasso cho Task 3 được huấn luyện trên một máy tính Windows 11 khác với cùng phiên bản NumPy.

Thời gian huấn luyện của cấu hình đã chốt lần lượt là 130 giây cho Task 1, 12 giây cho Task 2, 60 giây cho Task 3, 222 giây cho Task 4 và 97 giây cho Task 5.
