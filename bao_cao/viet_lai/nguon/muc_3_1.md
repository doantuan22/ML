# Mô hình triển khai / đề xuất

## Kiến trúc tổng thể

### Sơ đồ kiến trúc

Hệ thống có hai chức năng: Dự đoán hủy phòng và Phân tích đánh giá. Hai nguồn dữ liệu không có khóa chung để ghép một nhận xét với một đơn đặt phòng cụ thể. Mỗi cột trong @hinh-kien-truc thể hiện một luồng xử lý độc lập, từ dữ liệu nhập vào đến kết quả hiển thị cho nhân viên khách sạn.

![Kiến trúc sáu tầng của hai chức năng khi dự đoán](hinh/kien_truc.png){#hinh-kien-truc rong=16}

### Các thành phần chính

Kiến trúc tách các phép biến đổi đã học khi huấn luyện khỏi các quy tắc nghiệp vụ. Trong @bang-thanh-phan, tầng biến đổi đặc trưng và tầng mô hình được lưu chung trong một pipeline riêng cho từng task. Tầng hậu xử lý nhận kết quả của các pipeline thuộc cùng chức năng.

Bảng: Đầu vào, nhiệm vụ và kết quả của từng tầng {#bang-thanh-phan cot=3.2,6.6,6.2}
| Tầng | Nhiệm vụ | Kết quả |
|---|---|---|
| Dữ liệu gốc | Nhận dữ liệu nhập trực tiếp hoặc đọc tệp CSV | Đơn đặt phòng hoặc nhận xét tiếng Anh |
| Tiền xử lý | Chuẩn hóa mã, tính đặc trưng của đơn hoặc chuẩn hóa văn bản | Các trường của đơn hoặc văn bản đã làm sạch |
| Biến đổi đặc trưng | Mã hóa biến phân loại, giữ nguyên biến số hoặc biểu diễn văn bản bằng TF-IDF và thống kê văn bản | Ma trận đặc trưng của từng task |
| Mô hình | Ước tính xác suất các lớp hoặc hồi quy số sao | Xác suất hoặc số sao dự đoán |
| Hậu xử lý | Hiệu chỉnh xác suất của Task 1 và Task 2, áp dụng ngưỡng và đối chiếu dự đoán | Thời điểm hủy, khả năng hủy sát ngày, mức rủi ro, tiền nguy cơ mất, việc nên làm hoặc cờ khẩn và cảnh báo mâu thuẫn |
| Ứng dụng | Hiển thị từng kết quả hoặc sắp xếp danh sách | Chi tiết một mẫu hoặc danh sách theo thứ tự ưu tiên |

Bốn mô hình đảm nhiệm năm task trong @bang-kien-truc. Random Forest được huấn luyện riêng cho Task 1 (Có hủy không) và Task 2 (Thời điểm hủy) với hai nhãn và hai cấu hình khác nhau. Task 1 học trên cả đơn hủy và đơn không hủy. Task 2 chỉ học trên đơn đã hủy.

Bảng: Nhãn, mô hình và đầu ra của từng task {#bang-kien-truc cot=3.5,3.6,3.6,1.7,3.6}
| Task | Nhãn | Mô hình | Số đặc trưng | Đầu ra |
|---|---|---|---|---|
| Task 1: Có hủy không | `is_canceled` | Random Forest | 144 | Xác suất hủy |
| Task 2: Thời điểm hủy | `cancel_timing` | Random Forest | 69 | Xác suất Sớm, Vừa, Sát ngày nếu hủy |
| Task 3: Số sao | `Rating` | Lasso Regression | 10.004 | Số thực từ 1 đến 5 |
| Task 4: Cảm xúc | `sentiment` | Softmax Regression | 20.007 | Xác suất Tiêu cực, Trung lập, Tích cực |
| Task 5: Cần phản hồi gấp | `urgent` | Logistic Regression | 20.000 | Xác suất cần phản hồi gấp |

### Luồng dữ liệu

**Luồng đơn đặt phòng.**

1. Hệ thống chuẩn hóa mã bữa ăn và quốc gia, tính tổng số đêm, tổng số khách, các thông tin lịch và các cờ trẻ em, đại lý, công ty.
2. Hai pipeline cùng nhận dữ liệu của đơn. Mỗi pipeline chọn và mã hóa các trường theo cấu hình riêng.
3. Ứng dụng dự đoán có hủy khi xác suất hủy đã hiệu chỉnh từ 0,5 trở lên. Thời điểm hủy là lớp có xác suất đã hiệu chỉnh cao nhất trong ba lớp của Task 2. Kết quả này luôn được hiểu theo điều kiện khách hủy đơn.
4. Khi xử lý tệp CSV, ứng dụng chỉ hiển thị các đơn có ngày đến sau ngày được chọn và xếp theo tiền nguy cơ mất giảm dần. Nhân viên có thể xuất danh sách ra tệp CSV.

**Luồng đánh giá.**

1. Hệ thống chuyển nhận xét về chữ thường, sửa ký tự lỗi và thống nhất cách viết phủ định. Khi kiểm tra một đánh giá, ứng dụng báo không phân tích được nếu không nhận ra từ nào trong bộ từ vựng của Task 4.
2. Ba pipeline nhận cùng văn bản đã chuẩn hóa. Task 3 và Task 4 bổ sung thống kê văn bản vào biểu diễn TF-IDF. Task 5 chỉ dùng TF-IDF.
3. Ứng dụng giới hạn số sao dự đoán trong đoạn từ 1 đến 5, lấy cảm xúc có xác suất cao nhất và gắn cờ khẩn khi xác suất của Task 5 đạt ngưỡng 0,1366.
4. Với một nhận xét, ứng dụng hiển thị tối đa 10 từ khóa hoặc đặc điểm có đóng góp lớn nhất theo giá trị tuyệt đối vào số sao. Với tệp CSV, ứng dụng xếp nhận xét theo mức khẩn giảm dần và cho phép lọc riêng các đánh giá cần phản hồi gấp.

### Mối quan hệ giữa các thành phần

**Khả năng hủy sát ngày và tiền nguy cơ mất.** Task 1 ước tính xác suất hủy $p$. Task 2 ước tính xác suất $q$ để đơn thuộc lớp Sát ngày với điều kiện khách hủy đơn. Từ hai xác suất đã hiệu chỉnh, hệ thống tính khả năng hủy sát ngày:

$$p_{s} = p \times q$$

Phép tính dùng $q$ ngay cả khi lớp có xác suất cao nhất là Sớm hoặc Vừa. Quy tắc ước tính doanh thu giả định phòng hủy Sớm hoặc Vừa vẫn bán lại được. Với giá mỗi đêm $a$ và số đêm lưu trú $n$, tiền nguy cơ mất của đơn không thuộc loại cọc `Non Refund` là:

$$L = p_{s} \times a \times n$$

Với loại cọc `Non Refund`, ứng dụng đặt $L = 0$. Đơn này vẫn được xếp mức rủi ro theo $p$.

**Mức rủi ro và việc nên làm.** Ứng dụng xếp mức Thấp khi $p \leq 0{,}2648$, mức Cao khi $p \geq 0{,}6457$ và mức Trung bình khi $p$ nằm giữa hai ngưỡng. Với mức Cao, quy tắc về loại cọc được xét trước quy tắc về thời điểm hủy, như trong @bang-hanh-dong.

Bảng: Việc nên làm theo mức rủi ro của đơn {#bang-hanh-dong cot=2.6,5.5,7.9}
| Rủi ro | Điều kiện bổ sung | Việc nên làm |
|---|---|---|
| Thấp | Mọi trường hợp | Không cần hành động |
| Trung bình | Mọi trường hợp | Gửi email hoặc SMS nhắc xác nhận |
| Cao | Cọc `Non Refund` | Gọi điện xác nhận, chuẩn bị bán lại phòng |
| Cao | Cọc khác, dự đoán Sát ngày | Đề nghị đặt cọc, gọi điện xác nhận trước ngày đến |
| Cao | Cọc khác, dự đoán Sớm hoặc Vừa | Gọi điện xác nhận sớm, đề nghị đặt cọc |

**Đối chiếu kết quả phân tích đánh giá.** Ba pipeline dự đoán độc lập. Ứng dụng kiểm tra lần lượt ba điều kiện mâu thuẫn:

1. Cảm xúc Tiêu cực nhưng số sao dự đoán từ 3,5 trở lên.
2. Cảm xúc Tích cực nhưng số sao dự đoán dưới 2,5.
3. Đánh giá cần phản hồi gấp nhưng cảm xúc Tích cực.

Ứng dụng hiển thị lý do đầu tiên thỏa điều kiện để nhân viên đọc lại nhận xét và giữ nguyên cả ba kết quả dự đoán.
