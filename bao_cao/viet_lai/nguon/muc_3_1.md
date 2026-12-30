# Mô hình triển khai / đề xuất

## Kiến trúc tổng thể

### Sơ đồ kiến trúc

Hệ thống nhận hai nguồn dữ liệu là đơn đặt phòng và đánh giá của khách. Từ hai nguồn này, chín mô hình đưa ra dự đoán để trả lời ba câu hỏi của khách sạn: cần liên hệ khách nào trước, còn nhận thêm được bao nhiêu đơn và cần phản hồi đánh giá nào gấp. @hinh-kien-truc trình bày kiến trúc của hệ thống khi các mô hình đã huấn luyện xong. Quy trình huấn luyện được trình bày ở mục 3.2.

Sơ đồ đọc từ trên xuống. Mỗi hàng là một tầng xử lý, mỗi cột là một luồng ứng với một câu hỏi. Mũi tên nét liền là đường đi của dữ liệu trong từng luồng. Đường nét đứt cho biết xác suất hủy của từng đơn được dùng để tính một đặc trưng trong bảng theo đêm.

![Kiến trúc hệ thống gồm sáu tầng và ba luồng xử lý](hinh/kien_truc.png){#hinh-kien-truc rong=15.5}

### Các thành phần chính

@bang-thanh-phan mô tả nhiệm vụ của sáu tầng trong sơ đồ.

Bảng: Nhiệm vụ của từng tầng trong hệ thống {#bang-thanh-phan cot=3.2,6.6,6.2}
| Tầng | Nhiệm vụ | Kết quả chuyển sang tầng sau |
|---|---|---|
| Dữ liệu gốc | Cung cấp đơn đặt phòng và đánh giá | Hai bảng dữ liệu chưa xử lý |
| Tiền xử lý | Làm sạch và tạo đặc trưng | Bảng đơn, bảng theo đêm, bảng đánh giá |
| Biến đổi đặc trưng | Đổi danh mục và văn bản thành số, đưa biến số về cùng thang khi mô hình cần | Ma trận đặc trưng cho mô hình |
| Mô hình | Tính xác suất, nhãn hoặc giá trị số từ ma trận đặc trưng | Dự đoán theo đơn, đêm, đánh giá |
| Hậu xử lý | Kết hợp dự đoán với ngưỡng, giá phòng, sức chứa và biên an toàn | Mức rủi ro, tiền có thể mất, số đơn nhận thêm, danh sách khẩn |
| Ứng dụng | Hiển thị kết quả theo thứ tự ưu tiên | Căn cứ để nhân viên quyết định |

Tầng biến đổi đặc trưng và tầng mô hình được lưu chung thành một pipeline cho mỗi bài toán. Nhờ vậy, dữ liệu mới luôn được biến đổi giống hệt lúc huấn luyện. @bang-kien-truc liệt kê chín pipeline và kết quả mà mỗi pipeline trả về. Với ba mô hình phòng, cột cuối ghi khoảng cách từ hôm nay đến đêm được dự báo.

Bảng: Chín mô hình của hệ thống {#bang-kien-truc cot=2.75,3.45,1.6,3.5,4.7}
| Mô hình | Thuật toán | Số đặc trưng | Kết quả dự đoán | Dùng để |
|---|---|---|---|---|
| Xác suất hủy | Random Forest | 144 | Xác suất đơn bị hủy | Xếp mức rủi ro, tính tiền có thể mất và số hủy dự kiến |
| Thời điểm hủy | Random Forest | 69 | Xác suất ba thời điểm | Tính tiền có thể mất |
| Cây luật rủi ro | Decision Tree | 96 | Lá mà đơn rơi vào | Chọn hành động gợi ý |
| Phòng 7 ngày | Ridge Regression | 33 | Số phòng có khách | Đêm cách dưới 14 ngày |
| Phòng 14 ngày | Ridge Regression | 33 | Số phòng có khách | Đêm cách 14 đến 29 ngày |
| Phòng 30 ngày | Ridge Regression | 33 | Số phòng có khách | Đêm cách 30 ngày |
| Đánh giá khẩn | Logistic Regression | 10.000 | Xác suất khẩn | Lọc và xếp đánh giá khẩn |
| Cảm xúc | Softmax Regression | 20.007 | Nhóm cảm xúc | Thống kê tỷ lệ từng nhóm |
| Số sao | Lasso Regression | 10.004 | Số sao từ 1 đến 5 | Ước tính mức hài lòng |

### Luồng dữ liệu

**Luồng đơn đặt phòng.** Kết quả là danh sách khách cần liên hệ trước.

1. Hệ thống tính thêm các đặc trưng của đơn như tổng số đêm, tổng số khách và ngày đặt. Riêng khi huấn luyện, dữ liệu còn được bỏ dòng trùng và đơn bất hợp lý.
2. Mỗi đơn đi qua ba mô hình độc lập: xác suất hủy, thời điểm hủy và cây luật rủi ro.
3. Từ các dự đoán, hệ thống tính tiền có thể mất, xếp mức rủi ro và chọn hành động gợi ý cho đơn.
4. Ứng dụng xếp các đơn chưa đến theo tiền có thể mất, từ cao xuống thấp.

**Luồng dự báo phòng.** Kết quả là số đơn còn nhận thêm được cho mỗi đêm.

1. Hệ thống tách mỗi đơn thành các đêm lưu trú. Ví dụ, đơn đến ngày 10 và ở 3 đêm được tính cho các đêm 10, 11 và 12.
2. Với mỗi khách sạn và mỗi đêm, hệ thống đếm số phòng đang giữ, cộng số hủy dự kiến và thêm thông tin lịch.
3. Mô hình Ridge ứng với khoảng cách từ hôm nay đến đêm đó dự báo số phòng có khách. Với các đêm cách dưới 7 ngày, hệ thống dùng mô hình 7 ngày nên dự báo chỉ là gần đúng.
4. Hệ thống lấy sức chứa trừ dự báo và biên an toàn, làm tròn xuống. Kết quả âm được đưa về 0. Đây là số đơn có thể nhận thêm mà ứng dụng hiển thị.

**Luồng đánh giá.** Kết quả là danh sách nhận xét cần phản hồi gấp.

1. Hệ thống chuyển nhận xét về chữ thường, sửa ký tự lỗi và thống nhất cách viết phủ định.
2. Ba mô hình nhận cùng một nhận xét, nhưng mỗi mô hình có bộ đặc trưng riêng. Cả ba đều dùng TF-IDF, còn mô hình cảm xúc và số sao dùng thêm thống kê từ khen, từ chê.
3. Nhận xét có xác suất khẩn từ ngưỡng trở lên được đưa vào danh sách cần phản hồi gấp.
4. Ứng dụng xếp danh sách này theo xác suất khẩn giảm dần, kèm cảm xúc và số sao ước tính, đồng thời thống kê tỷ lệ cảm xúc của cả lô.

### Mối quan hệ giữa các thành phần

Luồng đánh giá hoạt động riêng vì hai nguồn dữ liệu không có khóa chung. Các mô hình còn lại liên hệ với nhau ở ba điểm sau.

**Xác suất hủy là đầu vào của dự báo phòng.** Với mỗi đêm, hệ thống cộng xác suất hủy đã hiệu chỉnh của các đơn đang giữ phòng mà khách chưa đến. Tổng này là số hủy dự kiến, một đặc trưng của ba mô hình Ridge. Ví dụ, ba đơn có xác suất hủy 0,2; 0,5 và 0,8 cho số hủy dự kiến là 1,5 phòng. Vì phụ thuộc này, mô hình xác suất hủy phải được chốt trước khi huấn luyện ba mô hình Ridge.

**Xác suất hủy và thời điểm hủy cùng quyết định tiền có thể mất.** Nhóm giả định phòng bị hủy trước ngày đến hơn 7 ngày vẫn bán lại được, nên chỉ tính thiệt hại khi khách hủy Sát ngày, tức hủy trong vòng 7 ngày trước ngày đến hoặc không đến nhận phòng. Tiền có thể mất của một đơn là:

$$L = p \times q \times V$$

Trong đó, $p$ là xác suất đơn bị hủy, $q$ là xác suất hủy Sát ngày nếu đơn bị hủy, còn $V$ là giá mỗi đêm nhân với số đêm. Ví dụ, đơn trị giá 300 EUR có $p = 0{,}6$ và $q = 0{,}5$ thì tiền có thể mất là 90 EUR. Với đơn Non Refund, $L = 0$ vì nhóm giả định tiền cọc bằng toàn bộ giá trị đơn.

**Mức rủi ro và hành động gợi ý đến từ hai mô hình khác nhau.** Mức Thấp, Trung bình, Cao của một đơn được xác định bằng cách so $p$ với hai ngưỡng. Hành động gợi ý lại lấy theo lá của cây luật, dựa trên tỷ lệ hủy và đặc điểm của các đơn train trong lá đó. Ví dụ, lá có tỷ lệ hủy từ 80% trở lên và ít nhất một nửa là khách đoàn được gán hành động liên hệ trưởng đoàn hoặc đại lý. Cách này giúp nhân viên đọc được điều kiện dẫn đến gợi ý, nhưng mức rủi ro và hành động của một đơn có thể không hoàn toàn khớp nhau.
