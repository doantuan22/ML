# Thực nghiệm và đánh giá

## Dữ liệu thực nghiệm

### Nguồn dữ liệu

Nhóm dùng hai bộ dữ liệu độc lập:

- **Đơn đặt phòng:** bộ Hotel Booking Demand của Antonio, de Almeida và Nunes [1], tải từ Kaggle [2]. Dữ liệu ghi nhận đơn của City Hotel và Resort Hotel có ngày đến từ 01/07/2015 đến 31/08/2017.
- **Đánh giá của khách:** bộ nhận xét khách sạn bằng tiếng Anh, lưu trong tệp `tripadvisor_hotel_reviews.csv`. Nguồn tải: [cần bổ sung].

### Mô tả dữ liệu

Bộ đơn đặt phòng có 119.390 dòng và 32 cột. Mỗi dòng là một đơn, gồm thông tin lúc đặt như số ngày đặt trước (`lead_time`), giá phòng mỗi đêm (`adr`), loại cọc, phân khúc thị trường, quốc gia và kết quả của đơn. Từ bộ này, nhóm lập hai bảng: bảng đơn dùng cho ba bài toán về hủy đơn, bảng theo đêm dùng để dự báo số phòng có khách.

Bộ đánh giá có 150.000 dòng và hai cột: nội dung nhận xét (`Review`) và số sao từ 1 đến 5 (`Rating`). Nhóm dùng nội dung làm đầu vào và dùng số sao để tạo nhãn cho ba bài toán văn bản.

### Đặc điểm và quy mô dữ liệu

**Đơn đặt phòng.** Sau khi làm sạch còn 87.211 đơn, trong đó 23.993 đơn bị hủy (27,5%). Trong các đơn hủy, lớp Sớm chiếm 53,5%, lớp Vừa 26,7% và lớp Sát ngày 19,8%. Cả hai bài toán đều lệch lớp. @hinh-eda-ty-le-huy cho thấy tỷ lệ hủy thay đổi rõ theo điều kiện đặt phòng.

![Tỷ lệ hủy trên tập train theo loại cọc, phân khúc thị trường, số ngày đặt trước và tháng đến](../../../reports/figures/booking_cancel_rates.png){#hinh-eda-ty-le-huy rong=15}

Đơn đặt càng sớm càng dễ bị hủy: tỷ lệ hủy tăng từ 8,2% ở nhóm đặt trước không quá 7 ngày lên 41,9% ở nhóm trên 365 ngày. Nhóm Non Refund có tỷ lệ hủy 93,9% nhưng chỉ gồm 742 đơn train, nên một mình đặc trưng này không đủ để phát hiện phần lớn đơn hủy.

**Bảng theo đêm.** Bảng có 1.537 dòng, mỗi dòng là một khách sạn trong một đêm. Số phòng có khách thay đổi theo mùa và đi sát số phòng đang giữ trước đó 7 ngày, như trong @hinh-eda-theo-dem. Hệ số tương quan giữa hai đại lượng là 0,974 ở mốc 7 ngày, giảm còn 0,952 ở mốc 14 ngày và 0,898 ở mốc 30 ngày.

![Số phòng có khách và số phòng đang giữ trước 7 ngày trên tập train và validation, trước khi loại các đêm bất thường](../../../reports/figures/booking_nightly_occupied.png){#hinh-eda-theo-dem rong=15}

**Đánh giá.** Phân bố số sao lệch mạnh về phía điểm cao (@hinh-eda-so-sao). Lớp Tích cực chiếm 73,1%, lớp Trung lập 13,5% và lớp Tiêu cực, cũng là nhóm khẩn, chiếm 13,4%.

![Phân bố số sao của 150.000 đánh giá](../../../reports/figures/reviews_rating.png){#hinh-eda-so-sao rong=11}

### Tiền xử lý dữ liệu

- **Đơn đặt phòng:** bỏ 31.994 dòng trùng trên đủ 32 cột; loại 185 đơn có số khách bằng 0 hoặc trên 5, giá âm hoặc trên 1.000; gán nhãn `Unknown` cho đơn thiếu quốc gia. Các cột cho biết kết quả của đơn bị xóa sau khi tạo nhãn.
- **Bảng theo đêm:** dựng từ dữ liệu chưa bỏ trùng, vì nhiều phòng của một đoàn có thể có thông tin giống hệt nhau. Nhóm loại 21 đêm đầu của City Hotel (15/07 đến 04/08/2015) do số phòng có khách thấp bất thường.
- **Đánh giá:** chuyển về chữ thường, sửa ký tự lỗi và đưa các dạng phủ định như “didn't”, “didnt” về “not”.

One-hot Encoding, chuẩn hóa z-score và TF-IDF chỉ được học trên tập train, sau đó áp dụng nguyên trạng cho các tập còn lại.

### Phương pháp chia tập dữ liệu

Đơn đặt phòng và đánh giá được chia theo tỷ lệ 70/15/15. Với đơn đặt phòng, các đơn trùng đặc trưng cơ bản luôn nằm trong cùng một tập và việc chia được phân tầng theo nhãn. Với đánh giá, nhóm phân tầng theo số sao.

Bảng theo đêm được chia theo thời gian: train gồm các đêm trước 01/09/2016, validation từ 01/09/2016 đến 28/02/2017 và test từ 01/03/2017. @bang-so-mau ghi số mẫu của từng tập. Các mục sau chỉ dùng kết quả trên tập train và tập validation.

Bảng: Số mẫu theo từng tập {#bang-so-mau cot=4.2,5.2,2.2,2.2,2.2}
| Dữ liệu | Dùng cho | Train | Validation | Test |
|---|---|---:|---:|---:|
| Toàn bộ đơn | Xác suất hủy, cây luật rủi ro | 61.051 | 13.090 | 13.070 |
| Đơn đã hủy | Thời điểm hủy | 16.792 | 3.600 | 3.601 |
| Bảng theo đêm | Dự báo số phòng có khách | 807 | 362 | 368 |
| Đánh giá | Đánh giá khẩn, cảm xúc, số sao | 105.000 | 22.500 | 22.500 |
