# Mô hình triển khai / đề xuất

## Kiến trúc tổng thể

### Sơ đồ kiến trúc

Hệ thống xử lý dữ liệu ở ba cấp: đơn đặt phòng, đêm lưu trú của từng khách sạn và đánh giá của khách. Trong @hinh-kien-truc, số trong ngoặc sau tên mô hình là số đặc trưng đầu vào. Mũi tên ngang cho biết dữ liệu nào được chuyển từ cấp đơn sang cấp đêm.

![Ba luồng dữ liệu từ đầu vào đến quyết định của người dùng](hinh/kien_truc.png){#hinh-kien-truc rong=16}

### Các thành phần chính

Mỗi pipeline gồm bộ biến đổi đặc trưng và một mô hình. @bang-kien-truc phân biệt nhãn dùng khi huấn luyện với cách ứng dụng sử dụng dự đoán của chín mô hình.

Bảng: Đầu vào, nhãn và vai trò của từng mô hình {#bang-kien-truc cot=3,3,2,3,5}
| Mô hình | Thuật toán | Số đặc trưng | Nhãn | Công dụng của đầu ra |
|---|---|---|---|---|
| Xác suất hủy | Random Forest | 144 | Hủy hoặc không hủy | Phân mức rủi ro, tính số hủy dự kiến |
| Thời điểm hủy | Random Forest | 69 | Sớm, Vừa, Sát ngày | Ước tính nguy cơ hủy sát ngày |
| Cây luật rủi ro | Decision Tree | 96 | Hủy hoặc không hủy | Tra hành động theo lá |
| Phòng 7 ngày | Ridge Regression | 33 | Số phòng có khách | Tính số đơn nhận thêm ở mốc 7 ngày |
| Phòng 14 ngày | Ridge Regression | 33 | Số phòng có khách | Tính số đơn nhận thêm ở mốc 14 ngày |
| Phòng 30 ngày | Ridge Regression | 33 | Số phòng có khách | Tính số đơn nhận thêm ở mốc 30 ngày |
| Đánh giá khẩn | Logistic Regression | 10.000 | Khẩn hoặc không khẩn | Lập danh sách cần phản hồi gấp |
| Cảm xúc | Softmax Regression | 20.007 | Tiêu cực, Trung lập, Tích cực | Thống kê tỷ lệ từng nhóm cảm xúc |
| Số sao | Lasso Regression | 10.004 | Từ 1 đến 5 sao | Ước tính mức hài lòng từ lời nhận xét |

### Luồng dữ liệu

**Đơn đặt phòng.** Từ ngày đến, thời gian đặt trước và số đêm lưu trú, hệ thống xác định ngày đặt và các đêm khách dự kiến ở. Hai Random Forest nhận các đặc trưng của cùng một đơn. Cây luật xử lý đơn song song để xác định lá tương ứng.

**Bảng theo đêm.** Hệ thống tách mỗi đơn thành các đêm lưu trú, bắt đầu từ ngày đến và không tính ngày trả phòng. Sau khi gộp các đơn theo khách sạn và đêm, hệ thống chọn một trong ba mô hình Ridge theo số ngày còn lại trước đêm cần xét. Ứng dụng đối chiếu dự báo với sức chứa và biên an toàn để tính số đơn có thể nhận thêm.

**Đánh giá.** Ba mô hình nhận cùng nội dung đã chuẩn hóa nhưng dùng bộ đặc trưng riêng. Ứng dụng ghép kết quả theo dòng gốc để nhân viên đọc nhận xét cùng với mức khẩn, cảm xúc và số sao dự đoán.

### Mối quan hệ giữa các thành phần

**Từ xác suất hủy đến dự báo phòng.** Với mỗi đêm, hệ thống cộng xác suất hủy đã hiệu chỉnh của các đơn còn giữ phòng và có ngày đến sau thời điểm quan sát. Tổng này là số hủy dự kiến. Cả ba mô hình Ridge đều dùng đại lượng này, nhưng tập đơn được xác định lại ở từng mốc khi huấn luyện.

**Từ hai xác suất đến tiền có thể mất.** Mô hình thời điểm hủy chỉ học từ đơn đã hủy. Vì vậy, xác suất Sát ngày của mô hình này là xác suất có điều kiện. Gọi $p$ là xác suất hủy, $q$ là xác suất Sát ngày khi đã hủy và $V$ là giá mỗi đêm nhân số đêm. Với đơn có thể hoàn tiền, khoản có thể mất là $p q V$, vì hệ thống giả định phòng hủy sớm hơn có thể bán lại. Với đơn Non Refund, khoản này bằng 0 do giả định khách sạn đã thu đủ tiền.

**Từ dự đoán đến hành động.** Ứng dụng xếp đơn theo tiền có thể mất và phân mức rủi ro theo $p$. Hành động gợi ý lại phụ thuộc vào thống kê tại lá của cây luật. Chẳng hạn, nếu tỷ lệ hủy tại lá từ 80% và ít nhất một nửa số đơn là khách đoàn, ứng dụng gợi ý liên hệ trưởng đoàn hoặc đại lý.
