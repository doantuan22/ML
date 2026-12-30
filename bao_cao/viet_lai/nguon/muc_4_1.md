# Thực nghiệm và đánh giá

## Dữ liệu thực nghiệm

### Nguồn dữ liệu

Hệ thống sử dụng hai bộ dữ liệu độc lập, không có khóa chung để liên kết giữa hai nguồn:

- **Đơn đặt phòng:** bộ Hotel Booking Demand của Antonio, de Almeida và Nunes [1], tải từ Kaggle [2]. Dữ liệu ghi nhận các đơn đặt phòng của hai khách sạn City Hotel và Resort Hotel có ngày đến từ 01/07/2015 đến 31/08/2017. Bộ dữ liệu này phục vụ chức năng Dự đoán hủy phòng gồm Task 1 (Có hủy không) và Task 2 (Thời điểm hủy).
- **Đánh giá của khách:** lấy từ bộ Hotel Reviews trên Kaggle (https://www.kaggle.com/datasets/joebeachcapital/hotel-reviews, gồm 878.561 đánh giá TripAdvisor) với trang gốc của Jiwei Li và cộng sự tại https://www.cs.cmu.edu/~jiweil/html/hotel-review.html. Dữ liệu gốc được lọc còn 765.959 dòng rồi lấy mẫu phân tầng theo `Rating` với `random_state` bằng 42 để thu được 150.000 dòng, lưu trong tệp `tripadvisor_hotel_reviews.csv`. Bộ dữ liệu này phục vụ chức năng Phân tích đánh giá gồm Task 3 (Số sao), Task 4 (Cảm xúc) và Task 5 (Cần phản hồi gấp).

### Mô tả dữ liệu

Bộ đơn đặt phòng có 119.390 dòng và 32 cột. Mỗi dòng biểu diễn một đơn đặt phòng, chứa thông tin tại thời điểm đặt như số ngày đặt trước (`lead_time`), giá phòng mỗi đêm (`adr`), loại tiền cọc (`deposit_type`), phân khúc thị trường (`market_segment`), quốc gia (`country`) cùng các cột phản ánh kết quả cuối cùng của đơn. Task 1 sử dụng nhãn nhị phân `is_canceled` (Không hủy hoặc Hủy) trên toàn bộ đơn hợp lệ. Task 2 chỉ sử dụng tập hợp các đơn đã hủy với nhãn ba lớp `cancel_timing` tính theo số ngày từ lúc hủy đến ngày đến dự kiến: Sớm (trên 30 ngày), Vừa (từ 8 đến 30 ngày) và Sát ngày (từ 7 ngày trở xuống hoặc trường hợp `No-Show`).

Bộ đánh giá có 150.000 dòng và 2 cột gồm nội dung nhận xét bằng tiếng Anh (`Review`) và số sao nguyên từ 1 đến 5 (`Rating`). Văn bản `Review` là đầu vào chung, còn `Rating` làm nhãn hồi quy cho Task 3 và làm căn cứ tạo nhãn phân loại cho Task 4 (`sentiment` chia ba mức Tiêu cực gồm 1 và 2 sao, Trung lập gồm 3 sao, Tích cực gồm 4 và 5 sao) và Task 5 (`urgent` gán lớp Có chỉ cho các đánh giá 1 sao).

### Đặc điểm và quy mô dữ liệu

**Đơn đặt phòng.** Sau khi làm sạch, bảng đơn còn 87.211 dòng, trong đó có 23.993 đơn bị hủy (chiếm 27,5%, gồm 22.981 đơn `Canceled` và 1.012 đơn `No-Show`) và 63.218 đơn không hủy (72,5%). Tỷ lệ hủy biến động rõ rệt theo các điều kiện đặt phòng trên tập train như minh họa ở @hinh-eda-ty-le-huy.

![Tỷ lệ hủy trên tập train theo loại cọc, phân khúc thị trường, số ngày đặt trước và tháng đến](../../../reports/figures/booking_cancel_rates.png){#hinh-eda-ty-le-huy rong=15}

Đơn đặt càng sớm có tỷ lệ hủy càng cao, tăng từ 8,2% ở nhóm đặt trước từ 0 đến 7 ngày lên 41,9% ở nhóm đặt trước trên 365 ngày. Nhóm đơn cọc `Non Refund` có tỷ lệ hủy 93,9% nhưng chỉ gồm 742 đơn trên tập train, còn đơn thiếu quốc gia có tỷ lệ hủy 7,1% so với 35,6% ở đơn mang mã `PRT`. Dữ liệu còn ghi nhận 5.650 đơn (6,5% bảng đơn sạch) trùng khớp hoàn toàn với ít nhất một đơn khác trên mọi đặc trưng cơ bản của mô hình.

**Thời điểm hủy.** Trong toàn bộ 23.993 đơn bị hủy, lớp Sớm chiếm 12.832 đơn (53,5%), lớp Vừa chiếm 6.417 đơn (26,7%) và lớp Sát ngày chiếm 4.744 đơn (19,8%). Phân bố ba lớp trên tập train được thể hiện ở @hinh-eda-thoi-diem-huy. Trung vị `lead_time` trên tập train giảm dần theo mức độ cận ngày của thời điểm hủy, lần lượt là 130 ngày ở lớp Sớm, 35 ngày ở lớp Vừa và 18 ngày ở lớp Sát ngày. Cả hai task về đơn đặt phòng đều có sự chênh lệch tỷ lệ giữa các lớp.

![Phân bố ba lớp thời điểm hủy trên tập train](../../../reports/figures/booking_cancel_timing.png){#hinh-eda-thoi-diem-huy rong=11}

**Đánh giá của khách.** Dữ liệu văn bản không có giá trị thiếu, không có nhận xét rỗng hoặc trùng lặp. Phân bố `Rating` từ 1 đến 5 sao lần lượt là 9.707 (6,5%), 10.401 (6,9%), 20.229 (13,5%), 48.186 (32,1%) và 61.477 (41,0%), đạt trung bình 3,942 sao và lệch mạnh về phía điểm cao (@hinh-eda-so-sao).

![Phân bố số sao của 150.000 đánh giá](../../../reports/figures/reviews_rating.png){#hinh-eda-so-sao rong=11}

Từ phân bố số sao trên, nhãn `sentiment` của Task 4 gồm 20.108 mẫu Tiêu cực (13,4%), 20.229 mẫu Trung lập (13,5%) và 109.663 mẫu Tích cực (73,1%), còn lớp Có của nhãn `urgent` trong Task 5 chỉ chiếm 9.707 mẫu (6,5%). Trên tập train, các đánh giá chứa từ “not” có tỷ lệ khẩn 8,7% so với 2,3% ở phần còn lại, đồng thời có 3,5% đánh giá xuất hiện dạng phủ định viết dính. Trung vị độ dài văn bản tăng ở các mức sao thấp, từ 105 từ ở mức 5 sao và 120 từ ở mức 4 sao lên 143 từ (3 sao), 162 từ (2 sao) và 154 từ (1 sao).

### Tiền xử lý dữ liệu

Quy trình tiền xử lý tách thành bước làm sạch theo quy tắc cố định trước khi chia tập và bước biến đổi học thống kê trong pipeline trên tập train.

- **Làm sạch bộ đơn đặt phòng:** Bỏ 31.994 dòng trùng trên đủ 32 cột (26,8%, còn 87.396 dòng) trước khi xóa `agent` và `company` để tránh gộp nhầm các đơn chỉ khác mã đại lý hoặc công ty. Tạo các cột suy dẫn cố định gồm `total_nights`, `total_guests` (điền 4 giá trị thiếu của `children` bằng 0), `has_children`, `has_agent`, `has_company`, ngày đặt phòng, mã đại lý `agent_id` và hai cột thứ trong tuần (`arrival_dow`, `booking_dow`) cho nhóm đặc trưng lịch của Task 1 (gồm thứ của ngày đến, thứ của ngày đặt, tuần trong năm và số đêm cuối tuần). Gộp giá trị `Undefined` vào `SC` ở cột `meal` và gán nhãn `Unknown` cho đơn thiếu `country`. Loại bỏ 185 đơn phi lý (tổng số khách bằng 0 hoặc trên 5, `adr` âm hoặc trên 1.000), còn 87.211 đơn. Sau khi tạo nhãn `cancel_timing`, loại bỏ các cột tiết lộ kết quả (`reservation_status`, `reservation_status_date`, `assigned_room_type`), `agent` và `company` gốc; đồng thời không đưa vào tập đặc trưng ba cột ghi nhận ở trạng thái cuối của đơn (`booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`, trong đó đơn có yêu cầu chỗ đỗ xe có tỷ lệ hủy 0% trên tập train).
- **Làm sạch bộ đánh giá:** Chuyển toàn bộ nội dung về chữ thường, chuẩn hóa dấu nháy cong, sửa lỗi mã hóa ký tự và chuyển các dạng phủ định tách rời hoặc viết dính (như “did n't”, “didnt”, “ca n't”, “wo n't”) về dạng đầy đủ có từ “not” để bộ tách từ không làm mất thông tin phủ định.
- **Biến đổi đặc trưng theo tập train:** Các phép biến đổi có học tham số đều nằm trong pipeline, chỉ học từ tập train rồi áp dụng cho tập validation và tập test. Bộ đơn đặt phòng gồm 11 cột số cơ bản (`lead_time`, `adr`, `previous_cancellations`, `previous_bookings_not_canceled`, `total_of_special_requests`, `total_nights`, `total_guests`, `has_children`, `has_agent`, `has_company`, `is_repeated_guest`), 8 cột phân loại (`deposit_type`, `market_segment`, `distribution_channel`, `customer_type`, `hotel`, `arrival_date_month`, `meal`, `reserved_room_type`) và `country`. Do Task 1 và Task 2 đều sử dụng Random Forest, các cột số được giữ nguyên thang đo, không cắt ngoại lệ và không chuẩn hóa z-score; các cột phân loại, `country` và `agent_id` được mã hóa bằng One-hot Encoding. Với bộ đánh giá, văn bản được biểu diễn bằng TF-IDF trên từ đơn và cụm hai từ mà không loại stop words tiếng Anh (do danh sách mặc định loại bỏ các từ phủ định như “not”, “no”, “never”). Các đặc trưng từ điển khen chê, phủ định và độ dài ở Task 3 và Task 4 được chia cho phân vị 99% của trị tuyệt đối trên tập train và cắt về đoạn $[-1, 1]$ để cùng thang đo với TF-IDF. Chuẩn hóa z-score chỉ áp dụng cho biến mục tiêu `Rating` của Task 3 khi huấn luyện và không dùng bước cắt ngoại lệ cho các mô hình văn bản.

### Phương pháp chia tập dữ liệu

Cả hai bộ dữ liệu được chia cố định theo tỷ lệ 70/15/15 cho ba tập train, validation và test với `random_state` bằng 42, không dùng kiểm thử chéo. Với bộ đơn đặt phòng, việc chia tập được phân tầng theo nhãn gộp bốn lớp (Không hủy, Sớm, Vừa, Sát ngày) để bảo toàn đồng thời tỷ lệ hủy cho Task 1 và phân bố ba lớp thời điểm hủy cho Task 2; đồng thời các đơn giống hệt nhau trên mọi đặc trưng cơ bản luôn đi cùng một tập để tập validation và tập test không chứa mẫu trùng nguyên văn với tập train. Với bộ đánh giá, dữ liệu được chia phân tầng theo `Rating` từ 1 đến 5 sao nhằm giữ nguyên phân bố lớp cho cả Task 3, Task 4 và Task 5.

@bang-so-mau tổng hợp số lượng mẫu trên từng tập của hai bộ dữ liệu và @bang-so-mau-lop ghi số lượng mẫu chi tiết theo từng lớp trên tập train và tập validation. Các mục đánh giá tiếp theo chỉ sử dụng kết quả trên tập train và tập validation.

Bảng: Số mẫu theo từng tập của năm task {#bang-so-mau cot=4.5,5,2.2,2.3,2}
| Dữ liệu | Sử dụng cho | Train | Validation | Test |
|---|---|---:|---:|---:|
| Toàn bộ đơn | Task 1 (Có hủy không) | 61.051 | 13.090 | 13.070 |
| Đơn đã hủy | Task 2 (Thời điểm hủy) | 16.792 | 3.600 | 3.601 |
| Đánh giá | Task 3, Task 4, Task 5 | 105.000 | 22.500 | 22.500 |

Bảng: Số mẫu theo từng lớp trên tập train và tập validation {#bang-so-mau-lop cot=4.4,5.4,3.1,3.1}
| Task và nhãn | Lớp | Train | Validation |
|---|---|---:|---:|
| Task 1 (`is_canceled`) | Không hủy / Hủy | 44.259 / 16.792 | 9.490 / 3.600 |
| Task 2 (`cancel_timing`) | Sớm / Vừa / Sát ngày | 8.985 / 4.493 / 3.314 | 1.923 / 961 / 716 |
| Task 3 (`Rating`) | 1 / 2 / 3 / 4 / 5 sao | 6.795 / 7.281 / 14.161 / 33.730 / 43.033 | 1.456 / 1.560 / 3.034 / 7.228 / 9.222 |
| Task 4 (`sentiment`) | Tiêu cực / Trung lập / Tích cực | 14.076 / 14.161 / 76.763 | 3.016 / 3.034 / 16.450 |
| Task 5 (`urgent`) | Không / Có | 98.205 / 6.795 | 21.044 / 1.456 |
