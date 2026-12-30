# Thực nghiệm và đánh giá

## Dữ liệu thực nghiệm

### Nguồn dữ liệu

Dự án sử dụng hai bộ dữ liệu độc lập về hoạt động khách sạn. Bộ thứ nhất là *Hotel Booking Demand* do Antonio, de Almeida và Nunes công bố [1], được nhóm tải từ Kaggle [2]. Bộ dữ liệu này ghi nhận các đơn đặt phòng của hai khách sạn tại Bồ Đào Nha (City Hotel và Resort Hotel) có ngày nhận phòng từ 01/07/2015 đến 31/08/2017.

Bộ thứ hai là bộ đánh giá khách sạn bằng tiếng Anh lưu trong tệp `tripadvisor_hotel_reviews.csv`. Nguồn gốc gốc của bộ dữ liệu đánh giá này: `[cần bổ sung]`.

### Mô tả dữ liệu

Từ bộ đơn đặt phòng gốc gồm 119.390 dòng và 32 cột, nhóm xây dựng hai bảng dữ liệu. Bảng đơn đặt phòng phục vụ dự đoán xác suất hủy đơn, phân loại thời điểm hủy và xây dựng luật rủi ro hủy; mỗi dòng là một đơn đặt phòng với các thông tin lúc đặt như `lead_time`, `adr`, `deposit_type`, `market_segment`, `country`, `agent` và kết quả hủy (`is_canceled`). Bảng theo đêm phục vụ dự báo số phòng có khách ở các mốc 7, 14 và 30 ngày; mỗi dòng là một cặp khách sạn và đêm lưu trú, mang số phòng đang giữ tại các mốc quan sát (`otb_k`, `otb_(k+7)`, `otb_(k+14)`), số phòng hủy dự kiến (`exp_cancel_k`), biến lịch và nhãn `occupied_rooms`.

Bộ dữ liệu đánh giá gồm 150.000 dòng và 2 cột gốc là nội dung nhận xét (`Review`) và điểm đánh giá (`Rating`, số nguyên từ 1 đến 5). Từ hai cột gốc, nhóm tạo nhãn nhị phân cho bài toán nhận diện đánh giá khẩn (`Rating` từ 1 đến 2 sao) và nhãn ba mức cho bài toán phân loại cảm xúc (Tiêu cực: 1–2 sao, Trung lập: 3 sao, Tích cực: 4–5 sao), đồng thời dùng trực tiếp `Rating` cho bài toán dự đoán số sao.

### Đặc điểm và quy mô dữ liệu

Ở bảng đơn đặt phòng sau làm sạch gồm 87.211 đơn, có 23.993 đơn bị hủy (27,5%), gồm 22.981 đơn `Canceled` và 1.012 đơn `No-Show`, cho thấy mất cân bằng lớp ở mức vừa. Phân bố thời điểm hủy trên các đơn hủy cũng lệch: nhóm Sớm (hủy trước ngày đến trên 30 ngày) chiếm 53,5%, nhóm Vừa (8 đến 30 ngày) chiếm 26,7% và nhóm Sát ngày (từ 7 ngày trở xuống, gồm cả `No-Show`) chiếm 19,8%. Trên tập train, tỷ lệ hủy biến động mạnh theo loại cọc, phân khúc thị trường và số ngày đặt trước, như minh họa trong @hinh-eda-ty-le-huy.

![Tỷ lệ hủy trên tập train theo loại tiền cọc, phân khúc thị trường, số ngày đặt trước và tháng đến](../../../reports/figures/booking_cancel_rates.png){#hinh-eda-ty-le-huy rong=15}

Từ @hinh-eda-ty-le-huy, nhóm `Non Refund` có tỷ lệ hủy tới 93,9% nhưng chỉ gồm 742 đơn trên tập train, còn nhóm `No Deposit` chiếm 60.240 đơn với tỷ lệ hủy 26,7%. Tỷ lệ hủy tăng dần theo `lead_time`, từ 8,2% ở nhóm đặt trước 0–7 ngày lên 41,9% ở nhóm trên 365 ngày.

Bảng theo đêm ban đầu có 1.558 dòng (779 đêm × 2 khách sạn). Nhóm dựng bảng này từ dữ liệu chưa loại dòng trùng vì các đơn giống hệt nhau có thể là nhiều phòng thuộc cùng một đoàn khách; nếu dựng trên dữ liệu đã bỏ trùng, số phòng có khách trung bình của City Hotel chỉ bằng 82,0% thực tế. Chuỗi số phòng có khách và số phòng đang giữ tại mốc 7 ngày trên tập train và validation được thể hiện ở @hinh-eda-theo-dem.

![Số phòng có khách và số phòng đang giữ tại mốc 7 ngày trên train và validation](../../../reports/figures/booking_nightly_occupied.png){#hinh-eda-theo-dem rong=15}

Trên @hinh-eda-theo-dem, chuỗi số phòng có khách biến động theo mùa vụ và tương quan chặt với số phòng đang giữ (`otb_k`), với hệ số tương quan Pearson lần lượt đạt 0,974 ở mốc 7 ngày, 0,952 ở mốc 14 ngày và 0,898 ở mốc 30 ngày. Tuy nhiên, giai đoạn từ 15/07/2015 đến 04/08/2015 tại City Hotel có số phòng có khách thấp bất thường giữa mùa cao điểm (các dải đánh dấu phía trái đồ thị), phản ánh giai đoạn đầu hệ thống ghi nhận chưa đủ dữ liệu.

Bộ đánh giá gồm 150.000 nhận xét hoàn toàn không thiếu giá trị, không rỗng và không trùng lặp, nhưng phân bố lệch mạnh về phía điểm cao như thể hiện ở @hinh-eda-so-sao.

![Phân bố số sao của 150.000 đánh giá](../../../reports/figures/reviews_rating.png){#hinh-eda-so-sao rong=11}

Theo @hinh-eda-so-sao, nhóm Tích cực (4–5 sao) có 109.663 đánh giá (73,1%), trong khi nhóm Tiêu cực hoặc khẩn (1–2 sao) có 20.108 đánh giá (13,4%) và nhóm Trung lập (3 sao) có 20.229 đánh giá (13,5%). Ngoài ra, dữ liệu văn bản thô chứa nhiều dạng viết phủ định tách rời hoặc lỗi mã hóa khiến bộ tách từ mặc định bỏ sót tín hiệu phủ định.

### Tiền xử lý dữ liệu

Mọi quy tắc làm sạch cố định chạy trước khi chia tập, còn các phép biến đổi học tham số thống kê nằm trong pipeline để chỉ khớp trên tập train:

- **Đơn đặt phòng:** Nhóm bỏ 31.994 dòng trùng trên đủ 32 cột gốc trước khi xóa `agent` và `company`, còn 87.396 dòng. Mã `Undefined` trong `meal` được gộp vào `SC`; 452 đơn thiếu `country` (tỷ lệ hủy 7,1%, khác mức 35,6% của `PRT` trên train) nhận nhãn riêng `Unknown`; 4 dòng thiếu `children` được điền 0. Sau khi tạo biến suy ra và gán nhãn, nhóm xóa 3 cột rò rỉ tương lai (`reservation_status`, `reservation_status_date`, `assigned_room_type`), bỏ `agent`, `company` và loại 185 đơn phi lý (166 đơn 0 khách, 17 đơn trên 5 khách, 1 đơn `adr` âm và 1 đơn `adr` trên 1.000), giữ lại 87.211 đơn sạch. Ba cột trạng thái cuối đơn (`booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`) không đưa vào mô hình chính.
- **Bảng theo đêm:** Nhóm loại 21 đêm bất thường của City Hotel (15/07/2015–04/08/2015), còn 1.537 dòng. Bộ biến đổi tính thêm 6 cột suy ra tại ngày quan sát (`otb_city`, `tang_7`, `tang_14`, `ty_le_huy_ky_vong`, bình phương của tỷ lệ này và `log_otb`) rồi chuẩn hóa bằng `StandardScaler`.
- **Đánh giá của khách:** Văn bản được đưa về chữ thường, chuẩn hóa mọi dạng phủ định tách rời hoặc lỗi mã hóa (`did n't`, `didnt`, `didn__ç_é_`) về `not`, đồng thời bỏ gạch dưới và ký tự lỗi mã hóa. TF-IDF giữ lại các từ phủ định (`not`, `no`, `never`). Các đặc trưng bổ sung (tỷ lệ khen/chê [3] [4], phủ định, logarit độ dài) được chia cho phân vị 99% trên train và cắt về $[-1; 1]$.

### Phương pháp chia tập dữ liệu

Nhóm chia cố định thành ba tập train, validation và test theo tỷ lệ 70% / 15% / 15%. Với đơn đặt phòng, 5.650 đơn (6,5%) thuộc 2.452 nhóm trùng đặc trưng trên 11 cột số, 8 cột phân loại và `country` được giữ cùng một tập và phân tầng theo bốn nhãn (`Khong_huy`, `Som`, `Vua`, `Sat_ngay`). Riêng các đơn đã hủy gồm 16.792 đơn train (Sớm / Vừa / Sát ngày: 8.985 / 4.493 / 3.314), 3.600 đơn validation (1.923 / 961 / 716) và 3.601 đơn test.

Bảng theo đêm chia theo thời gian: trước 01/09/2016 cho train, từ 01/09/2016 đến 28/02/2017 cho validation và từ 01/03/2017 cho test. Bộ đánh giá chia phân tầng theo `Rating`. Quy mô các tập được tóm tắt ở @bang-so-mau-theo-tap.

Bảng: Số lượng mẫu theo tập train, validation và test của các bộ dữ liệu {#bang-so-mau-theo-tap cot=4.0,5.4,2.2,2.2,2.2}
| Dữ liệu | Nhóm bài toán | Train | Validation | Test |
|---|---|---:|---:|---:|
| Toàn bộ đơn đặt phòng | Xác suất hủy, cây luật rủi ro | 61.051 | 13.090 | 13.070 |
| Đơn đặt phòng đã hủy | Thời điểm hủy | 16.792 | 3.600 | 3.601 |
| Bảng theo đêm | Dự báo số phòng có khách (k = 7, 14, 30) | 807 | 362 | 368 |
| Đánh giá khách sạn | Đánh giá khẩn, cảm xúc, số sao | 105.000 | 22.500 | 22.500 |
