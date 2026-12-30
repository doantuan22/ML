## Các bước triển khai

Nhóm triển khai chín mô hình theo cùng một quy trình mười bước, như trong @hinh-vong-doi. Năm bước đầu xử lý riêng ba loại dữ liệu, từ bước 6 các mô hình dùng chung một cách làm.

![Quy trình triển khai từ dữ liệu gốc đến ứng dụng](hinh/vong_doi.png){#hinh-vong-doi rong=15.5}

Quy trình có hai vòng quay lại. Khi kết quả trên tập validation chưa đạt, nhóm đổi cấu hình rồi huấn luyện lại. Khi đã chốt mô hình xác suất hủy, nhóm dùng xác suất của mô hình này để tính số hủy dự kiến trong bảng theo đêm, sau đó mới huấn luyện ba mô hình Ridge.

### Bước 1: Thu thập dữ liệu và xác định bài toán

Nhóm dùng hai bộ dữ liệu. Bộ đơn đặt phòng [1], [2] có 119.390 dòng và 32 cột, mỗi dòng là một đơn. Bộ đánh giá có 150.000 dòng và hai cột: nội dung nhận xét và số sao. Hai bộ không có khóa chung nên được xử lý thành các luồng riêng.

Từ nhu cầu của khách sạn, nhóm xác định loại bài toán và nhãn cho từng mô hình:

- **Phân loại nhị phân:** xác suất hủy, cây luật rủi ro và đánh giá khẩn.
- **Phân loại ba lớp:** thời điểm hủy và cảm xúc.
- **Hồi quy:** số phòng có khách ở ba mốc 7, 14, 30 ngày và số sao.

### Bước 2: Phân tích khám phá dữ liệu (EDA)

Nhóm làm EDA trước để biết dữ liệu có lỗi gì và đặc trưng nào đáng tạo. Kích thước, giá trị thiếu, dòng trùng và phân bố nhãn được xem trên toàn bộ dữ liệu. Các thống kê nối đặc trưng với nhãn chỉ tính trên các dòng thuộc tập train, còn bảng theo đêm được mô tả trên train và validation. Cách này tránh để tập test ảnh hưởng đến quyết định xử lý. @hinh-eda-phong-giu là một ví dụ: số phòng đang giữ trước 7 ngày đi sát số phòng có khách thực tế. @bang-eda ghi các phát hiện chính và quyết định đi kèm.

![Số phòng đang giữ trước 7 ngày và số phòng có khách thực tế](../../../reports/figures/booking_otb7_vs_occupied.png){#hinh-eda-phong-giu rong=7.2}

Bảng: Phát hiện từ EDA và quyết định xử lý {#bang-eda cot=2.3,7,6.7}
| Dữ liệu | Phát hiện | Quyết định |
|---|---|---|
| Đơn | 31.994 dòng trùng trên đủ 32 cột (26,8%) | Bỏ dòng trùng trước mọi bước khác |
| Đơn | 185 đơn có số khách bằng 0 hoặc trên 5, giá âm hoặc trên 1.000 | Xóa vì không phải lượt đặt phòng bình thường |
| Đơn | Đơn thiếu quốc gia hủy 7,1%, đơn từ Bồ Đào Nha (PRT) hủy 35,6% | Gán nhãn `Unknown`, không điền giá trị phổ biến nhất |
| Đơn | `Undefined` và `SC` đều là không kèm bữa ăn | Gộp thành `SC` |
| Đơn | 5.650 đơn giống hệt đơn khác ở mọi đặc trưng cơ bản | Giữ cả nhóm trong cùng một tập khi chia |
| Đơn | Tỷ lệ hủy tăng từ 8,2% khi đặt trước 0 đến 7 ngày lên 41,9% khi trên 365 ngày | Giữ `lead_time` làm đặc trưng |
| Đơn | Không đơn train nào có yêu cầu chỗ đỗ xe bị hủy | Loại cột này vì nhiều khả năng được ghi khi khách đã đến |
| Đêm | City Hotel có số phòng thấp bất thường từ 15/07 đến 04/08/2015 | Loại 21 đêm này |
| Đêm | Số phòng đang giữ trước 7 ngày tương quan 0,974 với số phòng có khách; các mốc cũng tương quan mạnh với nhau | Dùng làm đặc trưng chính và chọn Ridge |
| Đánh giá | Đánh giá có “not” có tỷ lệ khẩn 18,2%, không có là 4,6% | Đưa các dạng phủ định về “not”, không bỏ stop word |
| Đánh giá | Nhóm 1, 2 sao chỉ chiếm 13,4% | Phân tầng khi chia tập, dùng PR-AUC và macro-F1 |

### Bước 3: Tiền xử lý dữ liệu

Bước này gồm làm sạch, tạo nhãn, tạo đặc trưng và loại cột rò rỉ. Mọi phép tính ở đây là quy tắc cố định trên từng đơn, từng đêm hoặc từng đánh giá. Chúng không học trung bình, danh mục hay từ vựng từ dữ liệu, nên có thể làm trước khi chia tập mà không gây rò rỉ.

**Làm sạch.** Với đơn đặt phòng, nhóm bỏ dòng trùng, thống nhất mã bữa ăn, ghi rõ quốc gia thiếu, coi 4 ô thiếu số trẻ em là 0 và xóa đơn bất hợp lý. Dữ liệu còn 87.211 đơn. Với đánh giá, nhóm chuyển văn bản về chữ thường, sửa ký tự lỗi, đưa “didn't”, “didnt” về “did not” và bỏ dòng trống. Riêng bảng theo đêm được dựng từ dữ liệu chưa bỏ trùng, vì các dòng giống nhau có thể là nhiều phòng của một đoàn.

**Tạo nhãn.** @bang-nhan ghi cách tạo nhãn cho từng bài toán.

Bảng: Quy tắc tạo nhãn {#bang-nhan cot=4.5,11.5}
| Bài toán | Quy tắc |
|---|---|
| Xác suất hủy, cây luật rủi ro | Dùng cột `is_canceled`: 1 là hủy, 0 là không hủy |
| Thời điểm hủy | Tính số ngày từ lúc hủy đến ngày đến. Sớm: trên 30; Vừa: 8 đến 30; Sát ngày: từ 7 trở xuống hoặc khách không đến |
| Số phòng có khách | Đếm số đơn không hủy có lưu trú trong đêm, theo từng khách sạn |
| Đánh giá khẩn | 1 hoặc 2 sao là khẩn |
| Cảm xúc | 1, 2 sao: Tiêu cực; 3 sao: Trung lập; 4, 5 sao: Tích cực |
| Số sao | Dùng trực tiếp số sao từ 1 đến 5 |

**Tạo đặc trưng.** Từ các cột gốc, nhóm tính thêm các đặc trưng trong @bang-dac-trung. Với bảng theo đêm, nhóm chỉ dùng thông tin đã biết tại mốc quan sát, tức $k$ ngày trước đêm $d$. Một đơn được tính là đang giữ phòng nếu đã đặt tính đến mốc đó và chưa bị hủy trước mốc.

Bảng: Các đặc trưng được tạo trong tiền xử lý {#bang-dac-trung cot=2.4,3.6,10}
| Dữ liệu | Nhóm đặc trưng | Cách tính |
|---|---|---|
| Đơn | Lưu trú và khách | Tổng số đêm; tổng số khách; có trẻ em hay không |
| Đơn | Kênh đặt | Có qua đại lý, có qua công ty hay không; mã đại lý |
| Đơn | Lịch | Ngày đặt bằng ngày đến trừ `lead_time`; thứ của ngày đến và ngày đặt |
| Đơn | Lịch sử | Số lần đặt trước đây; tỷ lệ đã hủy trong các lần đó |
| Đêm | Phòng đang giữ | Số đơn đang giữ phòng tại các mốc $k$, $k+7$ và $k+14$ ngày trước đêm $d$ |
| Đêm | Số hủy dự kiến | Tổng xác suất hủy của các đơn đang giữ mà khách chưa đến |
| Đêm | Biến động | Số phòng tăng thêm trong 7 và 14 ngày; logarit số phòng đang giữ; tỷ lệ hủy dự kiến và bình phương; số phòng đang giữ của riêng City Hotel |
| Đêm | Lịch | Thứ, tháng, năm, cuối tuần |
| Đánh giá | Khen, chê | Tỷ lệ từ khen, từ chê; mức lẫn lộn; cân bằng khen và chê, theo từ điển [3], [4] |
| Đánh giá | Phủ định, độ dài | Tỷ lệ từ phủ định; tỷ lệ phủ định đứng trước từ khen; logarit số từ |

Không phải mô hình nào cũng dùng mọi nhóm. Mô hình xác suất hủy dùng thêm mã đại lý và lịch. Cây luật dùng cả hai nhóm này và lịch sử đặt phòng. Mô hình thời điểm hủy chỉ dùng các đặc trưng cơ bản. Với văn bản, mô hình cảm xúc dùng cả bảy đặc trưng ở hai dòng cuối bảng, mô hình số sao dùng bốn đặc trưng khen, chê, còn mô hình đánh giá khẩn không dùng thêm. Các đặc trưng biến động của đêm và thống kê văn bản được tính bên trong pipeline để ứng dụng tính giống hệt lúc huấn luyện.

**Loại cột rò rỉ.** Trạng thái cuối và ngày cập nhật trạng thái chỉ dùng để tạo nhãn và dựng bảng theo đêm, không làm đặc trưng. Nhóm cũng loại phòng được xếp thực tế, số lần sửa đơn, số ngày chờ và yêu cầu chỗ đỗ xe, vì giá trị của chúng có thể thay đổi sau lúc đặt. Số sao không được đưa vào đầu vào của ba mô hình văn bản.

### Bước 4: Chia tập train, validation và test

Nhóm chia dữ liệu một lần và cố định `random_state` bằng 42. Các mô hình dùng cùng một bảng sẽ dùng chung cách chia.

- **Đơn đặt phòng:** chia 70/15/15, phân tầng theo bốn nhóm Không hủy, Sớm, Vừa, Sát ngày. Các đơn giống nhau ở mọi đặc trưng cơ bản nằm trong cùng một tập. Mô hình thời điểm hủy chỉ lấy các đơn đã hủy trong từng tập.
- **Đánh giá:** chia 70/15/15, phân tầng theo số sao.
- **Bảng theo đêm:** chia theo thời gian. Train gồm các đêm trước 01/09/2016, validation từ 01/09/2016 đến 28/02/2017, test từ 01/03/2017. Chia ngẫu nhiên sẽ để mô hình học từ các đêm nằm sau đêm cần dự báo. Riêng xác suất hủy dùng để tính số hủy dự kiến vẫn đến từ mô hình được chia theo nhóm đơn.

Ba tập có vai trò khác nhau: train để học, validation để chọn cấu hình và ngưỡng, test để dành cho lần đánh giá cuối.

### Bước 5: Biến đổi đặc trưng

Khác với bước 3, các phép biến đổi ở bước này phải học từ dữ liệu. Vì vậy, nhóm chỉ học chúng trên tập train rồi áp dụng nguyên trạng cho validation, test và dữ liệu mới. @bang-bien-doi ghi phép biến đổi của từng nhóm mô hình.

Bảng: Các phép biến đổi học trên tập train {#bang-bien-doi cot=4,7.2,4.8}
| Mô hình | Phép biến đổi | Phần học từ tập train |
|---|---|---|
| Random Forest, Decision Tree | One-hot Encoding cho biến phân loại; gộp quốc gia và đại lý ít gặp; giữ nguyên biến số | Danh mục, các nhóm được giữ riêng |
| Ridge | Chuẩn hóa z-score cho biến số; One-hot Encoding cho khách sạn, thứ, tháng | Trung bình, độ lệch chuẩn, danh mục |
| Logistic, Softmax, Lasso | TF-IDF cho từ đơn và cụm hai từ | Từ vựng và trọng số IDF |
| Softmax, Lasso | Chia đặc trưng thống kê cho phân vị 99%, cắt về đoạn từ −1 đến 1 | Phân vị 99% |

Mô hình dạng cây chia nút theo thứ tự giá trị nên không cần chuẩn hóa hay cắt ngoại lệ. Ridge cần chuẩn hóa để Gradient Descent hội tụ ổn định và để mức phạt tác động đều lên các hệ số. Khi gặp danh mục chưa có trong train, bộ mã hóa đưa vào nhóm ít gặp hoặc gán toàn bộ cột One-hot bằng 0, nên ứng dụng không bị lỗi.

### Bước 6: Huấn luyện mô hình

Nhóm ghép bộ biến đổi và thuật toán thành một pipeline, sau đó huấn luyện pipeline trên tập train. Trình tự gồm:

1. Huấn luyện mô hình Dummy làm mốc so sánh cho các bài toán, trừ cây luật.
2. Huấn luyện mô hình chính với cấu hình ban đầu. Random Forest và Decision Tree dựng cây theo thuật toán 1, 2; bốn mô hình tuyến tính dùng Mini-batch Gradient Descent theo thuật toán 3 (mục 3.4).
3. Xử lý lệch lớp bằng trọng số lớp cho hai Random Forest và Softmax.
4. Tính chỉ số trên chính tập train để đối chiếu với validation ở bước sau.
5. Lưu pipeline, cấu hình, chỉ số và nhật ký của lần chạy.

Ba mô hình Ridge được huấn luyện sau cùng trong nhóm dữ liệu đơn, vì đặc trưng số hủy dự kiến cần mô hình xác suất hủy đã chốt ở bước 8.

### Bước 7: Đánh giá trên tập validation và tinh chỉnh

Nhóm chấm mọi cấu hình trên cùng tập validation theo chỉ số chính ở @bang-chi-so, rồi so với Dummy và với kết quả trên train.

Bảng: Chỉ số chính dùng để chọn cấu hình {#bang-chi-so cot=5,3,8}
| Bài toán | Chỉ số chính | Lý do |
|---|---|---|
| Xác suất hủy, cây luật rủi ro | F1 | Cân đối giữa bỏ sót đơn hủy và báo nhầm |
| Thời điểm hủy, cảm xúc | macro-F1 | Mỗi lớp có vai trò ngang nhau dù số mẫu lệch |
| Đánh giá khẩn | PR-AUC | Lớp khẩn ít, ngưỡng được chọn riêng ở bước 8 |
| Số phòng có khách, số sao | MAE | Sai số đọc được theo số phòng, số sao |

Nếu điểm trên cả hai tập đều thấp, nhóm tăng độ phức tạp của mô hình hoặc bật thêm nhóm đặc trưng. Nếu điểm train cao hơn validation nhiều, nhóm giới hạn cây, tăng số mẫu mỗi lá hoặc tăng hệ số phạt. Sau mỗi thay đổi, nhóm lặp lại từ bước 5. Khi các cấu hình có điểm gần nhau, nhóm xét thêm chỉ số phụ và mức chênh giữa train và validation, nên cấu hình được chọn không nhất thiết có chỉ số chính cao nhất.

### Bước 8: Hậu xử lý và chốt mô hình

Nhóm giữ nguyên mô hình đã chọn, không huấn luyện lại trên phần gộp train và validation. Các thông số phục vụ ra quyết định được tính như sau:

- **Xác suất hủy:** hiệu chỉnh bằng Sigmoid Calibration trên validation, vì trọng số lớp làm xác suất lệch khỏi tỷ lệ hủy thật. Sau đó chọn ngưỡng Thấp và Cao sao cho tỷ lệ hủy của hai nhóm lần lượt không quá 7% và ít nhất 80%.
- **Thời điểm hủy:** hiệu chỉnh xác suất từng lớp trên validation. Nhãn dự đoán vẫn lấy từ xác suất thô.
- **Cây luật rủi ro:** dùng tỷ lệ hủy và đặc điểm của các đơn train tại từng lá để gán hành động.
- **Số phòng có khách:** ước tính sức chứa bằng phân vị 99% số phòng có khách trên train. Biên an toàn là phân vị 90% của phần dự báo thiếu trên validation.
- **Đánh giá khẩn:** chọn ngưỡng lớn nhất vẫn phát hiện ít nhất 90% đánh giá khẩn trên validation.

Nhóm lưu pipeline cùng các thông số này. Mỗi lần chốt lại mô hình xác suất hủy, bảng theo đêm phải được tính lại và ba mô hình Ridge phải được huấn luyện lại.

### Bước 9: Đánh giá độc lập trên tập test

Tập test chỉ được dùng khi cấu hình, ngưỡng và biên an toàn đã cố định, và kết quả không được dùng để quay lại chỉnh mô hình. Các mô hình chốt trong báo cáo chưa được chấm ở bước này, nên Chương 4 chỉ trình bày kết quả trên train và validation. Chương 5 nêu hạn chế này và hướng xử lý.

### Bước 10: Đưa mô hình vào ứng dụng

Ứng dụng nạp các pipeline đã chốt ở bước 8 cùng ngưỡng, bảng hành động và thông số dự báo phòng. Dữ liệu mới đi qua đúng các quy tắc ở bước 3 và phép biến đổi đã học ở bước 5, không học lại.

- **Lô đơn còn hiệu lực:** ứng dụng trả về danh sách đơn cần ưu tiên, hành động gợi ý và số đơn có thể nhận thêm theo đêm.
- **Lô đánh giá:** ứng dụng hiển thị tỷ lệ từng nhóm cảm xúc và xếp các đánh giá khẩn theo mức ưu tiên phản hồi.
