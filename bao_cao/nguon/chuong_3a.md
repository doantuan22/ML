# Mô hình triển khai

Chương này trình bày cách nhóm triển khai chín mô hình cho bảy bài toán. @muc-kien-truc cho biết các thành phần của hệ thống nối với nhau ra sao, @muc-cac-buoc đi qua từng bước từ dữ liệu thô đến mô hình đưa vào ứng dụng. Phần chính của chương nằm ở @muc-trien-khai, nơi từng mô hình được trình bày từ đặc trưng, cấu trúc, quá trình học đến cách dùng kết quả. @muc-minh-hoa tính tay trên các trường hợp cụ thể và @muc-thuat-toan ghi lại các thuật toán dưới dạng lưu đồ và giả mã.

## Kiến trúc tổng thể {#muc-kien-truc}

### Các thành phần của hệ thống

Hệ thống dự đoán cho ba loại đối tượng: một đơn đặt phòng, một đêm tại một khách sạn và một đánh giá của khách. Mỗi loại có bảng dữ liệu, đặc trưng và nhãn riêng nhưng đi qua các giai đoạn giống nhau. Trong @hinh-kien-truc, ba hàng tương ứng với ba đối tượng dự đoán, còn bốn cột thể hiện các giai đoạn xử lý.

![Ba luồng xử lý từ dữ liệu, đặc trưng, mô hình đến ứng dụng](hinh/kien_truc.png){#hinh-kien-truc rong=16}

Đọc theo hàng, luồng thứ nhất đưa 87.211 đơn đặt phòng qua hai mô hình Random Forest và cây luật rủi ro. Luồng thứ hai dùng bảng theo đêm gồm 1.537 dòng để dự báo số phòng có khách bằng ba mô hình Ridge Regression. Luồng thứ ba đưa 150.000 đánh giá qua Logistic Regression, Softmax Regression và Lasso Regression.

Mũi tên nét đứt là chỗ duy nhất một mô hình cần kết quả của mô hình khác để huấn luyện: bảng theo đêm dùng xác suất hủy của từng đơn để tính số hủy dự kiến. Vì vậy, nhóm phải chốt mô hình xác suất hủy trước ba mô hình Ridge.

Đầu ra của mô hình chưa phải là thông tin nhân viên cần. Giữa mô hình và ứng dụng còn bước hậu xử lý: hiệu chỉnh xác suất, đặt ngưỡng, gắn hành động cho từng lá, tính sức chứa và biên an toàn. Các giá trị này được lưu cùng mô hình để ứng dụng dùng lại mà không phải tính lại.

### Quan hệ giữa các mô hình

Có thể đối chiếu đầu ra của từng mô hình với chức năng sử dụng đầu ra đó trong @hinh-phu-thuoc.

![Đầu ra của từng mô hình và nơi sử dụng](hinh/phu_thuoc.png){#hinh-phu-thuoc rong=16}

Xác suất hủy được dùng ở ba chỗ. Thứ nhất, ứng dụng so xác suất này với hai ngưỡng để xếp đơn vào mức Thấp, Trung bình hoặc Cao. Thứ hai, xác suất hủy nhân với xác suất hủy sát ngày của mô hình thời điểm hủy và với giá trị đơn cho ra tiền có thể mất. Thứ ba, tổng xác suất hủy của các đơn đang giữ phòng trong một đêm là số hủy dự kiến, một đặc trưng của ba mô hình Ridge.

Cây luật rủi ro hoạt động độc lập với hai mô hình Random Forest. Mỗi đơn đi tới một lá và nhận hành động gắn sẵn với lá đó. Ba mô hình văn bản cũng không phụ thuộc nhau: chúng cùng đọc một đánh giá, sau đó ứng dụng ghép ba kết quả vào một dòng.

@bang-mo-hinh và @bang-dau-ra-mo-hinh tóm tắt chín mô hình. Bảng đầu cho biết mô hình học từ gì, bảng sau cho biết mô hình trả về gì.

Bảng: Thuật toán, đầu vào và nhãn của chín mô hình {#bang-mo-hinh cot=3.6,2.8,5.2,4.4}
| Mô hình | Thuật toán | Đầu vào | Nhãn để học |
|---|---|---|---|
| Xác suất hủy | Random Forest | 25 cột của đơn, thành 94 đặc trưng | Đơn có bị hủy hay không |
| Thời điểm hủy | Random Forest | 20 cột của đơn đã hủy, thành 69 đặc trưng | Sớm, Vừa hoặc Sát ngày |
| Cây luật rủi ro | Decision Tree | 20 cột của đơn, thành 69 đặc trưng | Đơn có bị hủy hay không |
| Phòng có khách, mốc 7, 14 và 30 ngày | Ridge Regression | 9 cột của bảng theo đêm, thành 27 đặc trưng | Số phòng thực tế có khách |
| Đánh giá khẩn | Logistic Regression | 10.000 đặc trưng TF-IDF | Đánh giá từ 2 sao trở xuống |
| Cảm xúc | Softmax Regression | 10.000 đặc trưng TF-IDF | Tiêu cực, Trung lập hoặc Tích cực |
| Số sao | Lasso Regression | 10.000 đặc trưng TF-IDF và 4 đặc trưng từ điển | Số sao từ 1 đến 5 |

Bảng: Đầu ra và cách sử dụng của chín mô hình {#bang-dau-ra-mo-hinh cot=3.6,5.6,6.8}
| Mô hình | Đầu ra sau hậu xử lý | Dùng để |
|---|---|---|
| Xác suất hủy | Xác suất hủy đã hiệu chỉnh, mức rủi ro | Tính tiền có thể mất, số hủy dự kiến theo đêm |
| Thời điểm hủy | Nhãn thời điểm, xác suất hủy sát ngày nếu đơn bị hủy | Tính tiền có thể mất |
| Cây luật rủi ro | Lá của đơn | Tra hành động đề xuất |
| Phòng có khách, mốc 7 ngày | Số phòng dự báo có khách | Tính số đơn có thể nhận thêm cho đêm cách hôm nay 1 đến 13 ngày |
| Phòng có khách, mốc 14 ngày | Số phòng dự báo có khách | Như trên, cho đêm cách 14 đến 29 ngày |
| Phòng có khách, mốc 30 ngày | Số phòng dự báo có khách | Như trên, cho đêm cách 30 ngày |
| Đánh giá khẩn | Xác suất khẩn, cờ khẩn | Lập và sắp xếp danh sách cần phản hồi gấp |
| Cảm xúc | Xác suất ba lớp, nhãn cảm xúc | Tính tỷ lệ cảm xúc của cả lô |
| Số sao | Số sao ước tính từ 1 đến 5 | Hiển thị bên cạnh từng đánh giá |

## Các bước triển khai {#muc-cac-buoc}

Nhóm thực hiện mười bước, chia thành ba giai đoạn: chuẩn bị dữ liệu, huấn luyện và chọn cấu hình, chốt mô hình. Bảng đơn đặt phòng và bảng đánh giá được xử lý song song. Bảng theo đêm được dựng sau vì cần xác suất hủy.

### Chuẩn bị dữ liệu

**Bước 1. Làm sạch đơn đặt phòng.** Nhóm bỏ các dòng trùng nhau trên đủ 32 cột gốc, sau đó tạo 14 cột dẫn xuất như ngày đến, ngày đặt, tổng số đêm, tổng số khách và lịch sử hủy. Nhãn thời điểm hủy được tính từ khoảng cách giữa ngày hủy và ngày đến. Chỉ khi đã có nhãn, nhóm mới bỏ năm cột: trạng thái cuối, ngày cập nhật trạng thái, loại phòng được giao, mã đại lý và mã công ty. Ba cột đầu tiết lộ kết quả của đơn, hai cột sau đã được thay bằng cột dẫn xuất. Cuối cùng, nhóm loại các đơn có số khách hoặc giá phòng phi lý.

**Bước 2. Chia tập đơn đặt phòng.** Hai đơn giống hệt nhau nằm ở hai tập khác nhau sẽ khiến mô hình được chấm trên đơn nó đã học. Để tránh điều này, nhóm gom các đơn có cùng giá trị ở 20 cột cơ bản thành một nhóm và giữ cả nhóm trong một tập. Các nhóm được chia theo tỷ lệ mục tiêu 70/15/15, phân tầng theo nhãn thời điểm hủy, trong đó đơn không hủy là một tầng riêng.

**Bước 3. Làm sạch đánh giá.** Nhóm chuyển văn bản về chữ thường, sửa dấu nháy và lỗi mã hóa, đưa các cách viết phủ định về từ “not”, bỏ ký tự rác và gộp khoảng trắng. Số sao được đổi thành nhãn khẩn và nhãn cảm xúc theo quy tắc cố định.

**Bước 4. Chia tập đánh giá.** Nhóm dùng cùng tỷ lệ 70/15/15, phân tầng theo số sao. Ba mô hình văn bản dùng chung một lần chia. Tỷ lệ đánh giá khẩn là 13,41% trên train và 13,40% trên validation.

**Bước 5. Dựng bảng theo đêm.** Mô hình xác suất hủy đã chốt tính xác suất cho từng đơn trong dữ liệu gốc. Nhóm tách mỗi đơn thành từng đêm lưu trú rồi gộp theo khách sạn và đêm. Với hai khách sạn và 779 đêm, bảng có 1.558 dòng; sau khi loại 21 đêm bất thường của City Hotel còn 1.537 dòng. Nhóm chia bảng này theo thời gian thay vì ngẫu nhiên, để validation luôn nằm sau train như khi dự báo thật. Quy tắc đếm đơn tại từng mốc được trình bày ở @muc-ridge.

### Huấn luyện và chọn cấu hình

@hinh-vong-doi tóm tắt vòng lặp mà mọi mô hình đều đi qua, từ lúc huấn luyện một cấu hình đến lúc đưa mô hình vào ứng dụng.

![Vòng đời của một mô hình từ huấn luyện đến ứng dụng](hinh/vong_doi.png){#hinh-vong-doi rong=16}

Hàng trên của hình là vòng lặp thử cấu hình. Hàng dưới chỉ chạy một lần cho mỗi mô hình, sau khi đã chọn xong. Tập test không tham gia vào bước nào trong hình.

**Bước 6. Biến đổi đặc trưng.** Phép biến đổi và mô hình nằm chung trong một pipeline. Danh mục One-hot Encoding, trung bình và độ lệch chuẩn, từ vựng và trọng số IDF đều được học trên tập train. Validation chỉ được biến đổi theo các giá trị đã học. Pipeline được lưu nguyên vẹn, nên đơn mới trong ứng dụng cũng đi qua đúng các phép biến đổi đó.

**Bước 7. Huấn luyện.** Mỗi tổ hợp siêu tham số được huấn luyện thành một lần chạy và lưu lại cùng tham số, điểm train và lịch sử hàm mục tiêu. Nhóm đã chạy 58 lần với 55 cấu hình khác nhau, thêm 8 lần chạy mô hình dummy để làm mốc so sánh. Riêng cây luật rủi ro không có mô hình dummy.

**Bước 8. Chấm trên validation.** Nhóm nạp từng mô hình đã huấn luyện và tính chỉ số trên toàn bộ tập validation, trước mọi bước hậu xử lý. Nếu điểm train tốt hơn điểm validation quá 0,05, hoặc quá 20% với MAE, nhật ký ghi cảnh báo overfitting để nhóm xem lại cấu hình.

**Bước 9. Chọn cấu hình.** Với mỗi mô hình, nhóm lấy lần chạy có chỉ số chính tốt nhất trên validation: F1 cho xác suất hủy và cây luật, macro-F1 cho thời điểm hủy và cảm xúc, PR-AUC cho đánh giá khẩn, MAE cho số phòng và số sao. Kết quả là cấu hình tốt nhất trong các cấu hình đã thử, chưa phải tốt nhất trong mọi cấu hình có thể.

### Hậu xử lý và lưu mô hình

**Bước 10. Hậu xử lý và lưu mô hình.** Nhóm không huấn luyện lại ở bước này. Tùy từng mô hình, nhóm gắn thêm phần hậu xử lý rồi lưu thành mô hình cuối:

- **Xác suất hủy:** học Sigmoid Calibration và chọn hai ngưỡng rủi ro.
- **Thời điểm hủy:** học Sigmoid Calibration cho ba lớp. Nhãn vẫn lấy theo xác suất thô, chỉ phép tính tiền dùng xác suất đã hiệu chỉnh.
- **Cây luật rủi ro:** gắn mức rủi ro và hành động cho 16 lá.
- **Phòng có khách:** tính sức chứa của từng khách sạn và biên an toàn của từng mốc.
- **Đánh giá khẩn:** chọn ngưỡng để recall trên validation đạt ít nhất 90%.
- **Số sao:** giới hạn đầu ra trong khoảng từ 1 đến 5.

Mỗi khi chốt lại mô hình xác suất hủy, bảng theo đêm đang lưu bị xóa để dựng lại từ xác suất mới. @bang-nguon-so cho biết từng giá trị được tính trên tập nào.

Bảng: Tập dữ liệu dùng để tính các giá trị của hệ thống {#bang-nguon-so cot=6.5,2.5,7}
| Giá trị | Tập dùng | Kết quả |
|---|---|---|
| Các phép biến đổi đặc trưng và tham số mô hình | train | Lưu trong pipeline |
| Số đơn và tỷ lệ hủy tại 16 lá | train | 1 lá Cao, 12 lá Trung bình, 3 lá Thấp |
| Sức chứa, phân vị 99% số phòng có khách | train | City Hotel 225 phòng, Resort Hotel 184 phòng |
| Sigmoid Calibration của hai mô hình Random Forest | validation | Xác suất hủy trung bình từ 0,3515 xuống 0,2750 |
| Hai ngưỡng rủi ro hủy | validation | 0,2557 và 0,6538 |
| Ngưỡng đánh giá khẩn | validation | 0,2016 |
| Biên an toàn, phân vị 90% phần dự báo thiếu | validation | 18,78; 23,67 và 35,94 phòng ở mốc 7, 14 và 30 ngày |

Cùng một tập validation được dùng để chọn cấu hình, học hiệu chỉnh, chọn ngưỡng và tính biên. Các con số đo lại trên chính tập này sau hậu xử lý vì thế nghiêng về phía lạc quan. Chẳng hạn, recall của đánh giá khẩn đạt mức 90% vì ngưỡng đã được chọn để đạt mức đó. Hạn chế này được bàn thêm ở @muc-thao-luan.

### Ngăn rò rỉ thông tin

Rò rỉ xảy ra khi mô hình học được thông tin mà lúc dự đoán thật sẽ không có. Nhóm chặn bốn đường rò rỉ:

- **Từ kết quả của đơn:** các cột trạng thái cuối bị bỏ trước khi chia tập. Số lần sửa đơn, số ngày chờ và số chỗ đỗ xe cũng không được dùng vì có thể thay đổi sau khi đặt.
- **Từ đơn trùng:** các đơn giống hệt nhau luôn nằm trong cùng một tập.
- **Từ thống kê của tập validation:** mọi phép biến đổi chỉ học trên train. Làm sạch và tạo nhãn chạy trước khi chia tập vì chỉ dùng quy tắc cố định, không ước lượng gì từ dữ liệu.
- **Từ tương lai:** bảng theo đêm được chia theo thời gian, và tại mỗi mốc chỉ đếm những đơn đã đặt tính đến mốc đó.

Còn một đường chưa chặn được hoàn toàn. Xác suất hủy dùng trong bảng theo đêm đến từ mô hình học trên các đơn chia ngẫu nhiên, trong đó 14.441 đơn train có ngày đến rơi vào giai đoạn validation của bảng theo đêm.
