## Các bước triển khai

@hinh-vong-doi trình bày quy trình cho từng mô hình. Riêng với dự báo phòng, nhóm cần chốt mô hình xác suất hủy trước khi hoàn tất bộ đặc trưng theo đêm.

![Quy trình triển khai và thời điểm tạo đặc trưng cho Ridge](hinh/vong_doi.png){#hinh-vong-doi rong=16}

### Bước 1: Làm sạch dữ liệu và tạo nhãn

**Đơn đặt phòng.** Nhóm bỏ các dòng trùng trên toàn bộ cột gốc, tính ngày đến, ngày đặt và số đêm, rồi loại các đơn có số khách hoặc giá phòng bất hợp lý. Với đơn đã hủy, nhóm gán nhãn theo số ngày từ lúc hủy đến ngày đến: Sớm nếu trên 30 ngày, Vừa nếu từ 8 đến 30 ngày, Sát ngày nếu từ 7 ngày trở xuống hoặc khách không đến. Nhóm loại trạng thái cuối cùng và ngày cập nhật trạng thái khỏi đầu vào vì chúng tiết lộ kết quả của đơn.

**Đêm lưu trú.** Nhóm dùng dữ liệu trước khi bỏ trùng vì nhiều phòng của một đoàn có thể có thông tin giống nhau. Với mỗi khách sạn và mỗi đêm, số đơn không hủy có lưu trú trong đêm đó là nhãn số phòng có khách. Nhóm loại 21 đêm bất thường của City Hotel để các đêm này không ảnh hưởng đến dự báo.

**Đánh giá.** Nhóm chuyển văn bản về chữ thường, sửa ký tự lỗi, đưa các dạng phủ định về “not” và bỏ dòng trống. Đánh giá 1 hoặc 2 sao mang nhãn Tiêu cực và được coi là khẩn; 3 sao là Trung lập; 4 hoặc 5 sao là Tích cực. Số sao chỉ dùng làm nhãn, không đưa vào đặc trưng văn bản.

### Bước 2: Chia tập dữ liệu

Nhóm chia đơn và đánh giá theo tỷ lệ mục tiêu 70% train, 15% validation và 15% test. Các đơn trùng đặc trưng cơ bản được giữ trong cùng một tập để tránh lặp mẫu giữa các tập. Nhóm phân tầng theo nhãn của đơn đại diện, gồm Không hủy và ba thời điểm hủy. Với đánh giá, nhóm phân tầng theo số sao để duy trì tỷ lệ từng mức sao.

Với bảng theo đêm, nhóm dùng các đêm trước 01/09/2016 để huấn luyện, từ 01/09/2016 đến hết 28/02/2017 để chọn cấu hình và từ 01/03/2017 làm tập test. Cách chia theo thời gian này chỉ áp dụng cho bảng theo đêm, vì mô hình cung cấp xác suất hủy dùng cách chia theo nhóm đơn.

### Bước 3: Tạo đặc trưng cho từng mô hình

**Đơn đặt phòng.** Nhóm giữ nguyên các biến số cho mô hình dạng cây và dùng One-hot Encoding cho các biến phân loại. Việc gộp các quốc gia và đại lý ít gặp giúp hạn chế số cột. Mô hình xác suất hủy và cây luật dùng thêm thông tin lịch và đại lý; riêng cây luật còn dùng lịch sử đặt phòng.

**Đêm lưu trú.** Để dự báo đêm $d$ trước $k$ ngày, nhóm đặt mốc quan sát $t=d-k$. Tại mỗi mốc $t$, $t-7$ và $t-14$, nhóm chỉ đếm đơn đã đặt tính đến mốc đó và chưa bị hủy trước mốc. Chênh lệch giữa các lần đếm cho biết số phòng đang giữ thay đổi thế nào trong một và hai tuần. Nhóm bổ sung số hủy dự kiến tại $t$, đặc trưng lịch và khách sạn để tạo đầu vào cho Ridge.

**Văn bản.** Nhóm dùng TF-IDF cho từ đơn và cụm hai từ để giữ cả những cụm như “not clean”. Ngoài TF-IDF, mô hình cảm xúc dùng thêm bảy đặc trưng về khen, chê, phủ định và độ dài; mô hình số sao dùng thêm bốn đặc trưng về khen, chê.

Nhóm chỉ học danh mục mã hóa, tham số chuẩn hóa và từ vựng TF-IDF trên tập train. Các tập còn lại dùng lại đúng phép biến đổi đó để có cùng hệ đặc trưng mà không ảnh hưởng đến quá trình học.

### Bước 4: Huấn luyện

Nhóm ghép bộ biến đổi với thuật toán trong cùng một pipeline và huấn luyện riêng từng cấu hình trên tập train. Mô hình thời điểm hủy chỉ nhận đơn đã hủy vì các đơn còn lại không có nhãn thời điểm. Với Ridge, nhóm huấn luyện riêng theo từng mốc để mô hình học quan hệ giữa số phòng đang giữ và số phòng có khách ở khoảng dự báo tương ứng.

Sau mỗi lần huấn luyện, nhóm lưu pipeline, cấu hình và nhật ký để có thể đối chiếu các lần chạy. Với cây luật, nhóm còn lưu thống kê của các đơn train tại từng lá làm căn cứ gợi ý hành động.

### Bước 5: Đánh giá trên tập validation và chọn cấu hình

Nhóm so sánh các cấu hình của cùng thuật toán trên cùng tập validation. Mỗi bài toán có một chỉ số chính. Với xác suất hủy và cây luật, nhóm dùng F1 để cân đối precision và recall. Với thời điểm hủy và cảm xúc, nhóm dùng macro-F1 để mỗi lớp có vai trò ngang nhau. Với đánh giá khẩn, nhóm dùng PR-AUC vì lớp khẩn chiếm tỷ lệ nhỏ. Với số phòng và số sao, nhóm dùng MAE để đọc sai số theo đúng đơn vị của nhãn.

Khi hai cấu hình có chỉ số chính gần bằng nhau, nhóm xét thêm các chỉ số phụ và mức chênh giữa train và validation để hạn chế overfitting. Vì vậy, cấu hình được chốt không nhất thiết có chỉ số chính cao nhất.

### Bước 6: Hậu xử lý và chốt mô hình

Nhóm giữ cố định các mô hình đã chọn. Trên tập validation, nhóm dùng Sigmoid Calibration cho hai Random Forest để điều chỉnh độ lệch xác suất do cân bằng lớp. Nhóm xác định hai ngưỡng phân mức rủi ro và một ngưỡng gắn cờ khẩn theo thuật toán ở mục 3.4. Khi chốt lại mô hình xác suất hủy, nhóm tạo lại bảng theo đêm để Ridge nhận số hủy dự kiến từ đúng mô hình.

Để hạn chế nhận quá nhiều đơn, nhóm ước tính sức chứa từng khách sạn bằng phân vị 99% của số phòng có khách trên tập train. Với mỗi mốc dự báo, nhóm chỉ xét các đêm dự báo thiếu trên tập validation và lấy phân vị 90% của phần thiếu làm biên an toàn. Nhóm lưu các thông số này cùng pipeline để ứng dụng dùng khi dự báo.

### Bước 7: Đưa mô hình vào ứng dụng

Ứng dụng nạp các pipeline đã chốt cùng ngưỡng, bảng hành động theo lá và thông số dự báo phòng. Khi nhân viên nhập lô đơn còn hiệu lực, ứng dụng trả về danh sách đơn cần ưu tiên và số đơn có thể nhận thêm theo đêm. Khi nhân viên nhập lô đánh giá, ứng dụng hiển thị tỷ lệ từng nhóm cảm xúc và xếp các đánh giá khẩn theo mức ưu tiên phản hồi.
