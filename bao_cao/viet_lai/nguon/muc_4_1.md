# Thực nghiệm và đánh giá

## Dữ liệu thực nghiệm

### Nguồn dữ liệu

- **Đơn đặt phòng:** bộ Hotel Booking Demand của Antonio, de Almeida và Nunes [1], tải từ Kaggle [2]. Bộ dữ liệu ghi các đơn của City Hotel và Resort Hotel có ngày đến từ 01/07/2015 đến 31/08/2017, dùng cho Task 1 (Có hủy không) và Task 2 (Thời điểm hủy).
- **Đánh giá của khách:** bộ Hotel Reviews trên Kaggle [5], gồm 878.561 đánh giá TripAdvisor do Jiwei Li và cộng sự công bố. Dữ liệu sau khi lọc còn 765.959 dòng, từ đó lấy mẫu phân tầng theo `Rating` được 150.000 dòng với `random_state` bằng 42. Phần này dùng cho Task 3 (Số sao), Task 4 (Cảm xúc) và Task 5 (Cần phản hồi gấp).

Hai bộ dữ liệu không có khóa chung, nên không thể liên hệ một đánh giá với một đơn đặt phòng cụ thể.

### Mô tả dữ liệu

Bộ đơn đặt phòng có 119.390 dòng và 32 cột, mỗi dòng là một đơn. Các cột ghi kỳ lưu trú, thông tin khách, điều kiện đặt phòng và trạng thái cuối của đơn. Bộ đánh giá có 150.000 dòng và hai cột: nội dung nhận xét bằng tiếng Anh (`Review`) và số sao nguyên từ 1 đến 5 (`Rating`). @bang-nhan-task trình bày cách tạo nhãn của năm task.

Bảng: Nhãn của năm task {#bang-nhan-task cot=4.2,3,8.8}
| Task | Nhãn | Cách xác định |
|---|---|---|
| 1. Có hủy không | `is_canceled` | Có sẵn trong dữ liệu: Hủy hoặc Không hủy |
| 2. Thời điểm hủy | `cancel_timing` | Số ngày từ lúc hủy đến ngày đến: Sớm trên 30, Vừa từ 8 đến 30, Sát ngày từ 7 trở xuống hoặc `No-Show` |
| 3. Số sao | `Rating` | Có sẵn trong dữ liệu: từ 1 đến 5 |
| 4. Cảm xúc | `sentiment` | Tiêu cực là 1 và 2 sao, Trung lập là 3 sao, Tích cực là 4 và 5 sao |
| 5. Cần phản hồi gấp | `urgent` | Có là 1 sao, Không là các mức còn lại |

Task 1 dùng toàn bộ đơn hợp lệ. Task 2 chỉ dùng các đơn đã hủy.

### Đặc điểm và quy mô dữ liệu

**Đơn đặt phòng.** Sau khi làm sạch, dữ liệu còn 87.211 đơn, trong đó 23.993 đơn bị hủy (27,5%), gồm 22.981 đơn `Canceled` và 1.012 đơn `No-Show`. Tỷ lệ hủy thay đổi theo điều kiện đặt phòng (@hinh-eda-ty-le-huy).

![Tỷ lệ hủy trên tập train theo loại cọc, phân khúc thị trường, số ngày đặt trước và tháng đến](../../../reports/figures/booking_cancel_rates.png){#hinh-eda-ty-le-huy rong=15}

Trên tập train, tỷ lệ hủy tăng từ 8,2% ở các đơn đặt trước không quá 7 ngày lên 41,9% ở các đơn đặt trước trên 365 ngày. Đơn có cọc `Non Refund` bị hủy tới 93,9%, nhưng loại này chỉ có 742 đơn. Trong toàn bộ dữ liệu đã làm sạch, 5.650 đơn (6,5%) giống hệt ít nhất một đơn khác ở mọi đặc trưng cơ bản.

**Thời điểm hủy.** Các đơn đã hủy gồm 12.832 đơn Sớm (53,5%), 6.417 đơn Vừa (26,7%) và 4.744 đơn Sát ngày (19,8%). @hinh-eda-thoi-diem-huy thể hiện phân bố này trên tập train. Trung vị số ngày đặt trước của ba lớp lần lượt là 130, 35 và 18 ngày.

![Phân bố ba lớp Sớm, Vừa và Sát ngày trên tập train](../../../reports/figures/booking_cancel_timing.png){#hinh-eda-thoi-diem-huy rong=9}

**Đánh giá của khách.** Dữ liệu không có giá trị thiếu và không có dòng trùng. Số sao lệch về phía điểm cao, trung bình 3,942 (@hinh-eda-so-sao): đánh giá 5 sao chiếm 41,0%, còn đánh giá 1 sao chỉ chiếm 6,5%.

![Phân bố số sao của 150.000 đánh giá](../../../reports/figures/reviews_rating.png){#hinh-eda-so-sao rong=9}

Phân bố số sao làm hai nhãn phân loại mất cân bằng. Lớp Tích cực chiếm 73,1%, lớp Tiêu cực 13,4% và lớp Trung lập 13,5%. Lớp Có của Task 5 chiếm 6,5%. Trên tập train, 8,7% đánh giá chứa từ “not” thuộc lớp khẩn, so với 2,3% ở các đánh giá không chứa từ này.

### Tiền xử lý dữ liệu

**Làm sạch đơn đặt phòng:**

- Bỏ 31.994 dòng trùng ở cả 32 cột (26,8%), còn 87.396 dòng.
- Bỏ 185 đơn có tổng số khách bằng 0 hoặc trên 5, giá phòng âm hoặc trên 1.000, còn 87.211 đơn.
- Điền 0 cho 4 giá trị thiếu của `children`, gán `Unknown` cho đơn thiếu quốc gia, gộp `Undefined` vào `SC` ở cột `meal`.
- Tạo các cột suy ra như tổng số đêm, tổng số khách, có trẻ em, có đại lý và có công ty.
- Loại khỏi đầu vào các cột tiết lộ kết quả (`reservation_status`, `reservation_status_date`, `assigned_room_type`) và ba cột được ghi ở trạng thái cuối của đơn (`booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`).

**Làm sạch đánh giá:** văn bản được chuyển về chữ thường, sửa lỗi mã hóa ký tự và chuẩn hóa dấu nháy. Các dạng phủ định tách rời hoặc viết dính như “did n't” và “didnt” được đưa về dạng đầy đủ có từ “not”.

**Biến đổi đặc trưng:** các phép biến đổi chỉ học trên tập train, sau đó áp dụng nguyên trạng cho hai tập còn lại.

- Với đơn đặt phòng, cột phân loại, quốc gia và mã đại lý được mã hóa bằng One-hot Encoding. Cột số giữ nguyên thang đo vì cây chỉ so sánh giá trị với ngưỡng chia.
- Với đánh giá, văn bản được biểu diễn bằng TF-IDF trên từ đơn và cụm hai từ. Stop words được giữ lại vì danh sách mặc định chứa các từ phủ định như “not” và “never”.
- Các đặc trưng thống kê văn bản, gồm bốn đặc trưng khen chê ở Task 3 và bảy đặc trưng khen chê, phủ định, độ dài ở Task 4, được đưa về đoạn $[-1, 1]$ để cùng cỡ với giá trị TF-IDF.
- Chuẩn hóa z-score chỉ áp dụng cho nhãn `Rating` khi huấn luyện Task 3.

### Phương pháp chia tập dữ liệu

Mỗi bộ dữ liệu được chia một lần thành tập train, validation và test theo tỷ lệ 70/15/15 với `random_state` bằng 42, không dùng cross-validation.

- **Đơn đặt phòng:** chia phân tầng theo bốn nhóm Không hủy, Sớm, Vừa và Sát ngày, nên giữ được tỷ lệ lớp của cả Task 1 và Task 2. Các đơn giống hệt nhau ở mọi đặc trưng cơ bản luôn nằm trong cùng một tập, tránh việc mẫu dùng để đánh giá đã xuất hiện khi huấn luyện.
- **Đánh giá:** chia phân tầng theo số sao, dùng chung cho Task 3, Task 4 và Task 5.

@bang-so-mau ghi số mẫu của từng tập, @bang-so-mau-lop ghi số mẫu theo lớp. Các kết quả trong chương này được tính trên tập train và tập validation.

Bảng: Số mẫu theo từng tập của năm task {#bang-so-mau cot=4.5,5,2.2,2.3,2}
| Dữ liệu | Sử dụng cho | Train | Validation | Test |
|---|---|---:|---:|---:|
| Toàn bộ đơn | Task 1 | 61.051 | 13.090 | 13.070 |
| Đơn đã hủy | Task 2 | 16.792 | 3.600 | 3.601 |
| Đánh giá | Task 3, Task 4, Task 5 | 105.000 | 22.500 | 22.500 |

Bảng: Số mẫu theo từng lớp trên tập train và tập validation {#bang-so-mau-lop cot=1.6,4.2,5.4,4.8}
| Task | Lớp | Train | Validation |
|---|---|---:|---:|
| 1 | Không hủy / Hủy | 44.259 / 16.792 | 9.490 / 3.600 |
| 2 | Sớm / Vừa / Sát ngày | 8.985 / 4.493 / 3.314 | 1.923 / 961 / 716 |
| 3 | 1 / 2 / 3 / 4 / 5 sao | 6.795 / 7.281 / 14.161 / 33.730 / 43.033 | 1.456 / 1.560 / 3.034 / 7.228 / 9.222 |
| 4 | Tiêu cực / Trung lập / Tích cực | 14.076 / 14.161 / 76.763 | 3.016 / 3.034 / 16.450 |
| 5 | Không / Có | 98.205 / 6.795 | 21.044 / 1.456 |
