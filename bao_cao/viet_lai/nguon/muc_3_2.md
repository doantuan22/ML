## Các bước triển khai

Quy trình trong @hinh-vong-doi gồm mười bước. Năm bước đầu xử lý riêng đơn đặt phòng và đánh giá. Từ bước 6, mỗi task được huấn luyện và đánh giá theo cùng một quy trình. Khi cần thử cấu hình khác, quy trình quay từ bước 7 về bước 5 và giữ nguyên cách chia tập.

![Quy trình triển khai từ dữ liệu gốc đến đánh giá độc lập và ứng dụng](hinh/vong_doi.png){#hinh-vong-doi rong=16}

Hai nhánh sau bước 8 cùng sử dụng pipeline đã chốt. Nhánh đánh giá độc lập ở bước 9 chưa được thực hiện. Ứng dụng ở bước 10 nạp trực tiếp kết quả của bước 8.

### Bước 1: Thu thập dữ liệu và xác định bài toán

Bộ Hotel Booking Demand [1], [2] có 119.390 dòng và 32 cột. Mỗi dòng là một đơn của City Hotel hoặc Resort Hotel, với ngày đến từ 01/07/2015 đến 31/08/2017. Bộ Hotel Reviews gồm 150.000 đánh giá tiếng Anh trên TripAdvisor, lấy mẫu phân tầng theo số sao. Mỗi dòng có nội dung `Review` và số sao `Rating`.

Năm task thuộc ba loại bài toán:

- **Phân loại nhị phân:** Task 1 (Có hủy không) và Task 5 (Cần phản hồi gấp).
- **Phân loại ba lớp:** Task 2 (Thời điểm hủy) và Task 4 (Cảm xúc).
- **Hồi quy:** Task 3 (Số sao).

### Bước 2: Phân tích khám phá dữ liệu (EDA)

Kiểm tra dữ liệu gốc gồm đếm dòng, phát hiện giá trị thiếu và dòng trùng. Các thống kê về quan hệ giữa đặc trưng và nhãn chỉ tính trên phần dữ liệu thuộc tập train theo cách chia ở bước 4. @hinh-eda-thoi-diem cho thấy trong 16.792 đơn hủy của tập train, lớp Sớm có 8.985 đơn, lớp Vừa có 4.493 đơn và lớp Sát ngày có 3.314 đơn.

![Phân bố thời điểm hủy của các đơn đã hủy trong tập train](../../../reports/figures/booking_cancel_timing.png){#hinh-eda-thoi-diem rong=8}

Trung vị số ngày đặt trước của ba lớp Sớm, Vừa và Sát ngày lần lượt là 130, 35 và 18 ngày. Tỷ lệ hủy cũng thay đổi theo khoảng thời gian đặt trước (`lead_time`), như số liệu trong @bang-eda.

Bảng: Phát hiện từ EDA và cách xử lý dữ liệu {#bang-eda cot=2.3,7,6.7}
| Dữ liệu | Phát hiện | Cách xử lý |
|---|---|---|
| Đơn | 31.994 dòng trùng trên cả 32 cột (26,8%) | Bỏ dòng trùng trước khi loại cột |
| Đơn | 185 đơn vi phạm ít nhất một điều kiện: từ 1 đến 5 khách, giá mỗi đêm từ 0 đến 1.000 | Loại các đơn này khỏi dữ liệu huấn luyện và đánh giá |
| Đơn | 5.650 đơn giống đơn khác ở mọi đặc trưng cơ bản | Giữ các đơn có cùng đặc trưng cơ bản trong cùng một tập |
| Đơn | Tỷ lệ hủy là 7,1% khi thiếu quốc gia và 35,6% với mã `PRT` | Gán `Unknown` cho quốc gia bị thiếu, không thay bằng `PRT` |
| Đơn | Tỷ lệ hủy là 8,2% khi đặt trước từ 0 đến 7 ngày và 41,9% khi đặt trước trên 365 ngày | Giữ `lead_time` cho cả hai task |
| Đơn | Không có đơn nào yêu cầu chỗ đỗ xe bị hủy trên tập train | Loại trường này vì giá trị có thể thay đổi sau khi đặt |
| Đánh giá | Tỷ lệ khẩn là 8,7% khi có từ “not” và 2,3% khi không có từ này | Chuẩn hóa dạng phủ định và giữ “not” khi tách từ |
| Đánh giá | Chỉ 9.707 trong 150.000 đánh giá có 1 sao (6,5%) | Phân tầng theo số sao và đánh giá Task 5 bằng PR-AUC |

### Bước 3: Tiền xử lý dữ liệu

**Làm sạch.** Hệ thống loại dòng trùng trên bảng đơn gốc, gộp mã bữa ăn `Undefined` vào `SC` và điền `Unknown` cho quốc gia bị thiếu. Khi tính số khách, hệ thống coi số trẻ em bị thiếu là 0. Sau khi loại các đơn không hợp lệ, dữ liệu còn 87.211 đơn, trong đó có 23.993 đơn hủy.

Văn bản được chuyển về chữ thường, loại ký tự lỗi và chuẩn hóa khoảng trắng. Các dạng “didn't” và “didnt” cùng chuyển thành “did not”. Hệ thống loại nhận xét rỗng sau chuẩn hóa.

**Tạo nhãn.** Task 2 chỉ có nhãn khi đơn đã hủy. Với đánh giá, cùng một số sao gốc xác định cả ba nhãn theo @bang-nhan. Đánh giá 2 sao có cảm xúc Tiêu cực nhưng không mang nhãn khẩn.

Bảng: Quy tắc tạo nhãn {#bang-nhan cot=4.5,11.5}
| Task | Quy tắc |
|---|---|
| 1. Có hủy không | `is_canceled` bằng 1 nếu hủy, kể cả khách không đến; bằng 0 nếu không hủy |
| 2. Thời điểm hủy | `cancel_timing` tính theo số ngày từ lúc hủy đến ngày đến. Sớm: trên 30 ngày; Vừa: 8 đến 30 ngày; Sát ngày: từ 7 ngày trở xuống hoặc khách không đến |
| 3. Số sao | `Rating` nhận giá trị từ 1 đến 5 |
| 4. Cảm xúc | `sentiment`: 1 hoặc 2 sao là Tiêu cực, 3 sao là Trung lập, 4 hoặc 5 sao là Tích cực |
| 5. Cần phản hồi gấp | `urgent` bằng 1 nếu đánh giá có 1 sao, bằng 0 trong các trường hợp còn lại |

**Tạo đặc trưng.** Các quy tắc trong @bang-dac-trung chỉ cần dữ liệu của từng mẫu và từ điển cố định. Hệ thống tạo các cột suy ra của đơn trước khi chia tập. Với đánh giá, pipeline tính các thống kê trên từng nhận xét đã chuẩn hóa để dùng cùng quy tắc khi huấn luyện và dự đoán.

Bảng: Đặc trưng tính theo quy tắc cố định {#bang-dac-trung cot=2.4,3.6,10}
| Dữ liệu | Đặc trưng | Cách tính |
|---|---|---|
| Đơn | Lưu trú và khách | Cộng số đêm trong tuần và cuối tuần; cộng số người lớn, trẻ em và trẻ sơ sinh; ghi nhận có trẻ em hoặc trẻ sơ sinh |
| Đơn | Kênh đặt | Kiểm tra sự hiện diện của mã đại lý và mã công ty; chuyển mã đại lý thành biến phân loại |
| Đơn | Lịch | Tính ngày đặt bằng ngày đến trừ `lead_time`; xác định thứ của ngày đặt và ngày đến |
| Đánh giá | Khen và chê | Tính tỷ lệ từ khen, tỷ lệ từ chê, mức lẫn lộn và độ cân bằng giữa lời khen và lời chê theo từ điển [3], [4] |
| Đánh giá | Phủ định và độ dài | Tính tỷ lệ từ phủ định, tỷ lệ từ phủ định có từ khen trong hai từ tiếp theo và $\ln(1+n)$ với $n$ là số từ |

Task 1 dùng thêm mã đại lý và các đặc trưng lịch gồm thứ của ngày đặt, thứ của ngày đến, tuần đến trong năm và số đêm cuối tuần. Task 2 chỉ dùng các đặc trưng cơ bản. Task 3 dùng bốn thống kê khen và chê. Task 4 dùng cả bảy thống kê văn bản. Task 5 không dùng thống kê bổ sung.

**Loại cột rò rỉ.** Các trường `reservation_status`, `reservation_status_date` và `assigned_room_type` có thể tiết lộ kết quả của đơn. Các trường `booking_changes`, `days_in_waiting_list` và `required_car_parking_spaces` phản ánh trạng thái cuối của đơn. Cả sáu trường đều nằm ngoài tập đặc trưng dự đoán. Với đánh giá, đầu vào của ba task chỉ có nội dung nhận xét, không có `Rating`.

### Bước 4: Chia tập train, validation và test

Tỷ lệ chia dự kiến là 70% cho tập train, 15% cho tập validation và 15% cho tập test, với `random_state` bằng 42. Các task trên cùng nguồn dữ liệu dùng chung một lần chia.

- **Đơn đặt phòng:** các đơn giống nhau ở mọi đặc trưng cơ bản có cùng một dòng đại diện. Hệ thống phân tầng các dòng đại diện theo bốn lớp Không hủy, Sớm, Vừa và Sát ngày, rồi gán từng đơn vào cùng tập với dòng đại diện. Ba tập lần lượt có 61.051, 13.090 và 13.070 đơn. Task 2 chỉ lấy 16.792, 3.600 và 3.601 đơn đã hủy tương ứng.
- **Đánh giá:** hệ thống phân tầng theo `Rating`. Ba tập lần lượt có 105.000, 22.500 và 22.500 đánh giá.

### Bước 5: Biến đổi đặc trưng

Mỗi pipeline chỉ học các tham số biến đổi trong @bang-bien-doi trên tập train của task tương ứng. Khi xử lý tập validation, tập test hoặc dữ liệu mới, pipeline dùng lại các tham số này.

Bảng: Các phép biến đổi học trên tập train {#bang-bien-doi cot=3.3,7.5,5.2}
| Task | Phép biến đổi | Phần học từ tập train |
|---|---|---|
| 1 và 2 | One-hot Encoding cho biến phân loại; gộp mã quốc gia ít gặp ở cả hai task và mã đại lý ít gặp ở Task 1 | Danh mục và các mã được giữ riêng |
| 3, 4 và 5 | TF-IDF cho từ đơn và cụm hai từ | Từ vựng và trọng số IDF |
| 3 và 4 | Chia từng thống kê văn bản cho hệ số riêng, giới hạn kết quả trong đoạn từ −1 đến 1 | Phân vị 99% của giá trị tuyệt đối từng cột; dùng 1 nếu phân vị bằng 0 |

Hai Random Forest giữ nguyên các biến số. Với quốc gia và đại lý, mã mới được gộp vào danh mục ít gặp nếu danh mục này tồn tại. Nếu không, các cột mã hóa của biến đó đều bằng 0. Các biến phân loại còn lại cũng nhận dãy số 0 khi gặp mã mới.

Task 3 dùng tần suất từ gốc. Task 4 và Task 5 thay tần suất dương $f$ bằng $1 + \ln f$ trước khi nhân với IDF. Chuẩn hóa z-score chỉ áp dụng cho nhãn số sao khi huấn luyện Task 3. Sau huấn luyện, hệ số hồi quy được chuyển về thang đo số sao ban đầu.

### Bước 6: Huấn luyện mô hình

Mỗi lần huấn luyện sử dụng một cấu hình xác định của bộ biến đổi và mô hình. Trình tự thực hiện gồm:

1. Huấn luyện Dummy trên tập train để tạo baseline cho từng task.
2. Với Task 1 và Task 2, dựng từng cây trên một mẫu Bootstrap. Mỗi nút xét một tập con đặc trưng chọn ngẫu nhiên. Random Forest tổng hợp xác suất của các cây bằng Soft Voting.
3. Với Task 3, Task 4 và Task 5, cập nhật trọng số bằng Mini-batch Gradient Descent kết hợp Momentum. Lasso Regression dùng phạt L1. Softmax Regression và Logistic Regression dùng phạt L2.
4. Tính các chỉ số trên tập train để đối chiếu với tập validation.
5. Lưu pipeline, cấu hình, chỉ số và nhật ký của lần huấn luyện.

Task 1, Task 2 và Task 4 dùng trọng số lớp để xử lý mất cân bằng. Với ba mô hình văn bản, cấu hình đã chốt giữ trọng số của epoch cuối khi dừng bình thường. Chỉ khi hàm mục tiêu phân kỳ, thuật toán mới khôi phục bộ trọng số tốt nhất đã lưu.

### Bước 7: Đánh giá trên tập validation và tinh chỉnh

Các cấu hình của cùng một task được so sánh trên cùng tập validation theo @bang-chi-so. Bước này sử dụng xác suất chưa hiệu chỉnh. Các chỉ số cần nhãn nhị phân dùng ngưỡng 0,5.

Bảng: Chỉ số chính dùng để so sánh cấu hình {#bang-chi-so cot=5,3,8}
| Task | Chỉ số chính | Ý nghĩa |
|---|---|---|
| 1. Có hủy không | F1 | Cân bằng precision và recall của lớp Hủy |
| 2. Thời điểm hủy và 4. Cảm xúc | macro-F1 | Tính trung bình F1 của ba lớp với trọng số bằng nhau |
| 3. Số sao | MAE | Đo sai số tuyệt đối trung bình theo đơn vị sao |
| 5. Cần phản hồi gấp | PR-AUC | Đánh giá quan hệ giữa precision và recall của lớp khẩn qua nhiều ngưỡng |

Kết quả trên tập validation được đối chiếu với baseline và với kết quả trên tập train. Các cấu hình thử nghiệm thay đổi số mẫu tối thiểu mỗi lá, độ sâu của cây, kích thước từ vựng hoặc hệ số phạt. Khi thay đổi cấu hình, quy trình lặp lại từ bước 5. Ngoài chỉ số chính, việc so sánh còn xét các chỉ số phụ, số đặc trưng và chênh lệch giữa tập train và tập validation.

### Bước 8: Hậu xử lý và chốt mô hình

Hệ thống giữ nguyên pipeline đã huấn luyện trên tập train. Tập validation cung cấp dữ liệu để hiệu chỉnh xác suất và chọn ngưỡng:

- **Task 1:** Sigmoid Calibration hiệu chỉnh xác suất hủy. Ngưỡng Thấp là giá trị lớn nhất sao cho tỷ lệ hủy của các đơn từ ngưỡng này trở xuống không quá 7%. Ngưỡng Cao là giá trị nhỏ nhất sao cho tỷ lệ hủy của các đơn từ ngưỡng này trở lên đạt ít nhất 80%.
- **Task 2:** Sigmoid Calibration hiệu chỉnh xác suất từng lớp trên các đơn đã hủy. Ứng dụng chọn lớp có xác suất sau hiệu chỉnh cao nhất.
- **Task 5:** ngưỡng khẩn là giá trị lớn nhất vẫn bảo đảm recall của lớp khẩn đạt ít nhất 90% trên tập validation.

Các pipeline đã chốt cùng thông số hậu xử lý được lưu theo từng task. Tập validation không được gộp vào tập train để huấn luyện lại mô hình.

### Bước 9: Đánh giá độc lập trên tập test

Tập test được dành cho lần đánh giá độc lập sau khi cố định cấu hình, phép hiệu chỉnh và ngưỡng quyết định. Kết quả của bước này không dùng để tinh chỉnh mô hình. Chương 4 chỉ trình bày kết quả trên tập train và tập validation.

### Bước 10: Đưa mô hình vào ứng dụng

Ứng dụng nạp các pipeline và ngưỡng đã lưu ở bước 8. Mỗi mẫu mới được chuẩn hóa theo các quy tắc đầu vào ở bước 3 rồi đi qua bộ biến đổi đã học ở bước 5.

- **Dự đoán hủy phòng:** nhân viên kiểm tra một đơn hoặc tải tệp CSV để xem danh sách đơn sắp đến, mức rủi ro, tiền nguy cơ mất và việc nên làm.
- **Phân tích đánh giá:** nhân viên kiểm tra một nhận xét hoặc tải tệp CSV để tổng hợp cảm xúc, lọc đánh giá khẩn và xem các trường hợp có kết quả mâu thuẫn.
