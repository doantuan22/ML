## Cấu hình mô hình và môi trường thực nghiệm

### Tham số và siêu tham số

Tham số là các giá trị mô hình tự học từ tập train. Với Decision Tree và Random Forest, đó là đặc trưng và ngưỡng chia tại mỗi nút cùng phân bố lớp tại lá. Với bốn mô hình tuyến tính, đó là các hệ số và hệ số chặn.

Siêu tham số được đặt trước khi huấn luyện. @bang-cau-hinh-cay và @bang-cau-hinh-tuyen-tinh ghi cấu hình đã chốt.

Bảng: Cấu hình của các mô hình dạng cây {#bang-cau-hinh-cay cot=5,3.7,3.7,3.6}
| Siêu tham số | Xác suất hủy | Thời điểm hủy | Cây luật rủi ro |
|---|---|---|---|
| Thuật toán | Random Forest | Random Forest | Decision Tree |
| Số đặc trưng | 144 | 69 | 96 |
| Số cây | 100 | 100 | 1 |
| Tiêu chí chia | Entropy | Gini | Gini |
| Độ sâu tối đa | Không giới hạn | 12 | 6 |
| Số mẫu tối thiểu mỗi lá | 7 | 2 | 200 |
| Tỷ lệ đặc trưng xét mỗi nút | 33% | 33% | 100% |
| Cân bằng lớp | Có | Có | Không |

Bảng: Cấu hình của các mô hình tuyến tính {#bang-cau-hinh-tuyen-tinh cot=4.4,3.4,2.8,2.8,2.6}
| Siêu tham số | Ridge, mốc 7 / 14 / 30 ngày | Logistic (đánh giá khẩn) | Softmax (cảm xúc) | Lasso (số sao) |
|---|---|---|---|---|
| Số đặc trưng | 33 | 10.000 | 20.007 | 10.004 |
| Hệ số phạt α | 0,05 / 0,05 / 0,3 | 0,00001 | 0,00002 | 0,000001 |
| Learning rate | 0,01 cố định | 0,5 giảm dần | 0,5 giảm dần | 0,1 cố định |
| Batch | 128 | 256 | 256 | 256 |
| Momentum | 0,5 | 0,9 | 0,9 | 0,9 |
| Ngưỡng dừng | 0,000001 | 0,0001 | 0,0001 | 0,001 |
| Epoch đã chạy | 166 / 170 / 66 | 103 | 84 | 37 |
| Cân bằng lớp | Không áp dụng | Không | Có | Không áp dụng |

Cả sáu mô hình tuyến tính đều theo dõi hàm mục tiêu trên tập train. Nếu sau 5 epoch liên tiếp giá trị này không giảm thêm ít nhất bằng ngưỡng dừng so với mức tốt nhất, mô hình dùng learning rate cố định sẽ dừng. Mô hình dùng learning rate giảm dần sẽ chia learning rate cho 5 rồi học tiếp, và chỉ dừng khi learning rate đã rất nhỏ.

### Cách lựa chọn tham số

Nhóm huấn luyện nhiều cấu hình trên tập train và so sánh trên tập validation theo chỉ số chính của từng bài toán (mục 4.3). Khi các cấu hình có chỉ số chính gần bằng nhau, nhóm xét thêm chỉ số phụ, mức chênh giữa train và validation và độ phức tạp của mô hình. Tập test không tham gia vào việc chọn cấu hình.

Sau khi chốt cấu hình, nhóm dùng tập validation để hiệu chỉnh xác suất, chọn ngưỡng rủi ro, chọn ngưỡng khẩn và tính biên an toàn. Mọi bước ngẫu nhiên đều dùng `random_state` bằng 42.

### Ngôn ngữ, công cụ và thư viện

Dự án viết bằng Python 3.14. Phần huấn luyện của sáu thuật toán do nhóm tự cài đặt bằng NumPy. Các thư viện còn lại đóng vai trò hỗ trợ, như trong @bang-thu-vien.

Bảng: Thư viện sử dụng {#bang-thu-vien cot=5,11}
| Thư viện | Mục đích |
|---|---|
| NumPy 2.5.5, SciPy 1.18.1 | Tính toán ma trận, ma trận thưa cho văn bản |
| pandas 3.1.2, PyArrow 26.0.1 | Xử lý và lưu dữ liệu dạng bảng |
| scikit-learn 1.10.0 | Chia tập, biến đổi đặc trưng, pipeline, tính chỉ số, hiệu chỉnh xác suất |
| joblib 1.6.0 | Lưu mô hình |
| Matplotlib 3.11.2, Tkinter | Vẽ biểu đồ, xây dựng giao diện |

### Cấu hình phần cứng và phần mềm

Nhóm huấn luyện trên CPU của máy tính cá nhân dùng AMD Ryzen 7 7735HS (8 nhân, 16 luồng), 16 GB RAM, hệ điều hành Windows 11. Riêng mô hình số sao được huấn luyện trên một máy Windows 11 khác với cùng phiên bản NumPy.

Mỗi mô hình Ridge huấn luyện trong chưa đến 1 giây. Hai mô hình lâu nhất là xác suất hủy (130 giây) và cảm xúc (222 giây).
