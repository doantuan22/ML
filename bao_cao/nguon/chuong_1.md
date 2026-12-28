# Giới thiệu bài toán

## Bối cảnh và nhu cầu giải quyết bài toán {#muc-boi-canh}

Trong danh sách khách sắp đến, nhân viên đặt phòng nên liên hệ với ai trước? Nếu chỉ dựa vào xác suất hủy, nhân viên có thể ưu tiên một đơn đã thanh toán đủ và không được hoàn tiền. Trong khi đó, một đơn có xác suất hủy thấp hơn vẫn có thể khiến khách sạn mất nhiều tiền hơn nếu khách đặt nhiều đêm rồi hủy sát ngày đến.

Để lập kế hoạch phòng, người phụ trách kinh doanh cần biết khách sạn có thể nhận thêm bao nhiêu đơn cho từng đêm. Mỗi đơn chỉ xuất hiện một lần trong danh sách nhưng có thể giữ phòng trong nhiều đêm. Ngược lại, phòng đã được đặt cho một đêm cụ thể chưa chắc sẽ có khách lưu trú trong đêm đó.

Sau kỳ lưu trú, bộ phận chăm sóc khách hàng tiếp nhận đánh giá của khách. Nhân viên cần xác định đánh giá nào nên được ưu tiên phản hồi, kể cả khi khách chỉ viết nhận xét mà không chấm sao.

## Giới thiệu bài toán

Hệ thống hỗ trợ hai chức năng chính trong vận hành khách sạn:

**Quản lý đơn đặt phòng.** Nhân viên xem rủi ro hủy, tiền có thể mất và đề xuất hành động cho từng đơn. Người phụ trách kinh doanh xem dự báo số phòng có khách và số đơn có thể nhận thêm theo khách sạn và theo đêm.

**Phân tích đánh giá của khách.** Nhân viên chăm sóc khách hàng dùng danh sách đánh giá khẩn để chọn thứ tự phản hồi. Người quản lý xem phân bố cảm xúc của cả lô. Cả hai có thể nhập riêng một nhận xét để xem mô hình ước tính số sao dựa vào những chi tiết nào trong văn bản.

### Dữ liệu đầu vào {#muc-du-lieu-dau-vao}

#### Đơn đặt phòng

Bộ dữ liệu Hotel Booking Demand của Antonio và cộng sự [1], được phân phối trên Kaggle [2], gồm 119.390 dòng và 32 cột. Dữ liệu ghi nhận các đơn có ngày đến từ 01/07/2015 đến 31/08/2017 tại hai khách sạn, City Hotel và Resort Hotel.

Để phân tích từng đơn, nhóm đối chiếu toàn bộ các cột gốc và loại 31.994 dòng trùng hoàn toàn. Nhóm loại tiếp 185 dòng có tổng số khách bằng 0 hoặc lớn hơn 5, hoặc có giá phòng trung bình mỗi đêm âm hoặc vượt 1.000. Bảng còn 87.211 đơn, trong đó có 22.981 đơn khách đã hủy và 1.012 trường hợp khách không đến. Nhóm gộp hai trường hợp này vào lớp hủy, tổng cộng 23.993 đơn, chiếm 27,5%.

Chỉ những đơn thuộc lớp hủy mới có nhãn thời điểm hủy. Nhóm tính khoảng cách từ ngày hủy đến ngày đến dự kiến. Hủy trước hơn 30 ngày thuộc lớp Sớm, từ 8 đến 30 ngày thuộc lớp Vừa và từ 7 ngày trở xuống thuộc lớp Sát ngày. Khách không đến cũng thuộc lớp Sát ngày.

Các mô hình xử lý từng đơn dùng chung những nhóm thông tin sau:

- **Kỳ lưu trú:** khách sạn, tháng đến, thời gian từ lúc đặt đến lúc nhận phòng, tổng số đêm, loại phòng đã đặt và chế độ ăn.
- **Khách lưu trú:** tổng số khách, có trẻ em hay không, quốc gia, loại khách, số yêu cầu đặc biệt và tình trạng khách quay lại.
- **Điều kiện đặt phòng:** giá trung bình mỗi đêm, hình thức đặt cọc, phân khúc thị trường, kênh phân phối và việc đặt qua đại lý hay công ty.
- **Lịch sử đặt phòng:** số lần khách từng hủy và số lần đặt trước đây mà khách không hủy.

Riêng mô hình xác suất hủy dùng thêm nhóm đại lý, thứ trong tuần của ngày đặt và ngày đến, tuần đến trong năm và số đêm cuối tuần. Các thông tin bổ sung này không tham gia vào việc chia nhóm đơn.

#### Đánh giá của khách

Bộ dữ liệu gồm 150.000 đánh giá. Nguồn gốc bộ dữ liệu: [cần bổ sung]. Mỗi dòng có nội dung nhận xét của khách ở cột `Review` và số sao khách chấm ở cột `Rating`. Dữ liệu không có nhận xét rỗng hay trùng nội dung. Nhóm chuyển văn bản về chữ thường, xử lý một số ký tự lỗi và đưa các cách viết phủ định thông dụng trong tiếng Anh về cùng dạng.

Khi huấn luyện, nhóm dùng số sao để xác định nhãn. Đánh giá 1 hoặc 2 sao thuộc lớp Tiêu cực và được coi là cần phản hồi gấp. Đánh giá 3 sao thuộc lớp Trung lập, còn 4 hoặc 5 sao thuộc lớp Tích cực. Theo quy ước này, có 20.108 đánh giá khẩn, chiếm 13,4% toàn bộ dữ liệu. Số sao khách chấm là giá trị cần dự đoán ở bài toán còn lại, không phải thông tin đầu vào của các mô hình văn bản.

#### Bảng dữ liệu theo đêm

Các dòng đặt phòng giống nhau có thể đại diện cho nhiều phòng của cùng một đoàn. Nếu chỉ giữ một dòng như khi phân tích từng đơn, nhóm có thể đếm thiếu phòng. Vì vậy, nhóm lập bảng theo đêm từ dữ liệu gốc chưa bỏ trùng. Mỗi đơn có thời gian lưu trú dương được tách thành từng đêm, bắt đầu từ ngày đến và không tính đêm của ngày trả phòng.

Mỗi dòng trong bảng ứng với một khách sạn và một đêm. Số phòng thực tế có khách là số đơn không hủy có kỳ lưu trú bao gồm đêm đó. Để dự báo trước $k$ ngày, nhóm xác định những thông tin đã có tại ngày cách đêm cần dự báo $k$ ngày:

- **Số phòng đang giữ tại mốc k ngày** là số đơn đặt cho đêm đó từ trước hoặc đúng ngày xét, sau khi loại những đơn có trạng thái đã hủy (không loại trường hợp khách không đến) với ngày hủy trước ngày xét. Đơn hủy đúng ngày xét vẫn được tính.
- **Số hủy dự kiến tại mốc k ngày** là tổng xác suất hủy của các đơn đang giữ phòng mà ngày đến còn ở phía sau ngày xét. Một đơn có khách đã đến vẫn có thể giữ phòng cho đêm đang xét nhưng không góp vào tổng này.

Nhóm lập bảng từ 15/07/2015 đến 31/08/2017 và loại 21 đêm có số phòng có khách thấp bất thường tại City Hotel từ 15/07 đến hết 04/08/2015. Bảng còn 1.537 dòng.

#### Cách chia tập

Tỷ lệ mục tiêu cho train, validation và test là 70%, 15% và 15%. Các đơn giống nhau trên bộ đặc trưng chung luôn thuộc cùng một tập. Nhóm phân tầng theo nhãn của đơn đại diện (không hủy hoặc lớp thời điểm hủy) nên tỷ lệ theo số dòng có thể lệch nhẹ so với mục tiêu. Đánh giá được phân tầng theo số sao.

Với bảng theo đêm, nhóm dùng các đêm trước 01/09/2016 cho train, từ 01/09/2016 đến 28/02/2017 cho validation và từ 01/03/2017 cho test. @bang-chia-tap ghi số mẫu của từng tập.

Bảng: Số mẫu theo nguồn dữ liệu và theo tập {#bang-chia-tap cot=55,25,29,23,26}
| Đơn vị quan sát | Train | Validation | Test | Tổng |
|---|---|---|---|---|
| Đơn đặt phòng | 61.051 | 13.090 | 13.070 | 87.211 |
| Khách sạn và đêm | 807 | 362 | 368 | 1.537 |
| Đánh giá | 105.000 | 22.500 | 22.500 | 150.000 |

#### Dữ liệu người dùng nhập khi vận hành

Nhân viên tải tệp CSV chứa các đơn còn hiệu lực và chọn ngày làm mốc. Danh sách đơn sắp đến chỉ lọc các đơn có ngày đến sau ngày này, kể cả khi khách còn hơn 30 ngày nữa mới đến; còn phần dự báo phòng dùng toàn bộ lô trong tệp (kể cả đơn của khách đang ở nếu tệp có), nhưng chỉ cộng xác suất hủy của những đơn có ngày đến sau ngày xét (và ngày đặt không muộn hơn ngày xét). Khi kiểm tra riêng một đơn, nhân viên điền thông tin vào biểu mẫu. Ứng dụng cố định bằng 0 cho sáu trường không hiện trên biểu mẫu: số trẻ sơ sinh, số lần đặt trước không hủy, tình trạng khách quay lại, số lần sửa đơn, số ngày chờ và số chỗ đỗ xe yêu cầu.

Với một lô đánh giá, tệp CSV chỉ cần cột `Review`. Nhân viên cũng có thể nhập trực tiếp một nhận xét bằng tiếng Anh. Cả hai cách đều cho phép phân tích khi chưa biết khách chấm bao nhiêu sao.

### Kết quả đầu ra {#muc-ra-quyet-dinh}

#### Đầu ra của bảy bài toán

Trong bảy bài toán ở @bang-bai-toan, riêng dự báo số phòng có khách dùng ba mô hình, tương ứng với các mốc 7, 14 và 30 ngày trước đêm cần dự báo. Tổng cộng, nhóm sử dụng chín mô hình với sáu thuật toán.

Bảng: Đầu vào, đầu ra và chỉ số chính của từng bài toán {#bang-bai-toan cot=36,29,37,30,22}
| Bài toán | Đầu vào | Đầu ra | Thuật toán | Chỉ số |
|---|---|---|---|---|
| Dự đoán xác suất hủy đơn | Thông tin đặt phòng | Xác suất hủy | Random Forest | F1 lớp hủy |
| Phân loại thời điểm hủy | Thông tin đặt phòng | Sớm, Vừa hoặc Sát ngày nếu hủy | Random Forest | macro-F1 |
| Xây dựng luật rủi ro hủy | Thông tin đặt phòng | Luật và tỷ lệ hủy tại lá | Decision Tree | F1 lớp hủy |
| Dự báo số phòng có khách | Lịch, số phòng giữ và số hủy dự kiến | Số phòng có khách mỗi đêm | Ridge Regression | MAE |
| Nhận diện đánh giá khẩn | Nội dung đánh giá | Xác suất cần phản hồi gấp | Logistic Regression | PR-AUC |
| Phân loại cảm xúc | Nội dung đánh giá | Tiêu cực, Trung lập hoặc Tích cực | Softmax Regression | macro-F1 |
| Dự đoán số sao | Nội dung đánh giá | Số sao ước tính | Lasso Regression | MAE |

Kết quả cụ thể của từng bài toán như sau:

- **Dự đoán xác suất hủy đơn:** trả về xác suất đơn bị hủy trong khoảng $[0, 1]$ sau Sigmoid Calibration trên tập validation để phân tầng rủi ro, tính doanh thu kỳ vọng, tiền có thể mất và ước tính số lượt hủy theo đêm.
- **Phân loại thời điểm hủy:** với các đơn thuộc lớp hủy, trả về phân bố xác suất đã hiệu chỉnh bằng Sigmoid Calibration và nhãn dự đoán theo xác suất thô cho ba lớp Sớm, Vừa hoặc Sát ngày; xác suất lớp Sát ngày với điều kiện đơn bị hủy dùng để tính tiền có thể mất.
- **Xây dựng luật rủi ro hủy:** đưa mỗi đơn qua cây luật gồm 16 lá để xác định lá tương ứng, kèm tỷ lệ hủy quan sát được trên tập train tại lá, mức rủi ro và đề xuất hành động.
- **Dự báo số phòng có khách:** trả về số phòng dự báo có khách cho từng cặp khách sạn và đêm ở ba mốc 7, 14 và 30 ngày để tính số đơn có thể nhận thêm.
- **Nhận diện đánh giá khẩn:** trả về xác suất cần phản hồi gấp (tương ứng nhóm 1 hoặc 2 sao) và gắn cờ khẩn khi xác suất đạt từ ngưỡng triển khai trở lên.
- **Phân loại cảm xúc:** trả về xác suất của ba lớp Tiêu cực, Trung lập, Tích cực và nhãn cảm xúc có xác suất cao nhất cho từng nhận xét.
- **Dự đoán số sao:** trả về số sao ước tính dưới dạng số thực bị cắt trong khoảng $[1, 5]$, kèm tối đa 10 đặc trưng có đóng góp khác 0 lớn nhất theo trị tuyệt đối khi kiểm tra từng đánh giá.

@hinh-tong-quan cho thấy người dùng dựa vào những kết quả nào để ra quyết định ở mỗi chức năng.

Ở nhánh đặt phòng, xác suất hủy vừa dùng để tính tiền có thể mất của từng đơn, vừa dùng để ước tính số lượt hủy theo đêm. Ở nhánh đánh giá, cả ba mô hình cùng đọc một văn bản nhưng chỉ mức khẩn quyết định thứ tự phản hồi.

![Từ đơn đặt phòng và đánh giá của khách đến quyết định của người sử dụng](hinh/tong_quan.png){#hinh-tong-quan rong=16}

#### Từ kết quả dự đoán đến quyết định

**Giá trị đơn đặt phòng, doanh thu kỳ vọng và số tiền có thể mất.** Gọi $a$ là giá phòng trung bình mỗi đêm, $n$ là số đêm và $p$ là xác suất hủy đơn. Nếu đơn bị hủy, gọi $q$ là xác suất thuộc lớp Sát ngày. Khi đó, xác suất đơn vừa bị hủy vừa thuộc lớp Sát ngày là $pq$.

**Doanh thu danh nghĩa** là giá trị đặt phòng $V=an$. Trừ trường hợp đặt cọc không hoàn tiền, **doanh thu kỳ vọng** là $E=(1-p)V$ và **tiền có thể mất** là $L=pqV$.

Doanh thu kỳ vọng chỉ tính phần thu từ khách đã đặt. Khi tính tiền có thể mất, nhóm giả định khách sạn bán lại được phòng nếu khách hủy ở mức Sớm hoặc Vừa. Do đó, chỉ trường hợp Sát ngày mới gây thất thu.

Với đơn không hoàn tiền, nhóm giả định khách sạn giữ được toàn bộ giá trị đơn dù khách hủy. Khi đó, doanh thu kỳ vọng bằng doanh thu danh nghĩa và tiền có thể mất bằng 0. Ứng dụng xếp các đơn theo tiền có thể mất từ cao xuống thấp.

**Mức rủi ro và hành động đề xuất.** Ứng dụng hiển thị mức Thấp nếu xác suất hủy nhỏ hơn hoặc bằng ngưỡng dưới, mức Cao nếu xác suất lớn hơn hoặc bằng ngưỡng trên và mức Trung bình nếu nằm giữa hai ngưỡng.

Đề xuất hành động đến từ cây luật rủi ro. Mỗi đơn đi theo các điều kiện của cây đến một lá. Dựa vào tỷ lệ hủy và đặc điểm các đơn tại lá, nhóm gán cho lá một hành động. Cây có 16 lá nhưng chỉ có ba đề xuất khác nhau: liên hệ trưởng đoàn hoặc đại lý để xác nhận danh sách, gửi email hoặc SMS nhắc xác nhận, hoặc không cần hành động. Vì mức rủi ro hiển thị và hành động đến từ hai mô hình khác nhau, các đơn cùng mức rủi ro có thể nhận đề xuất khác nhau.

**Số đơn có thể nhận thêm.** Ứng dụng dự báo cho 30 đêm kể từ ngày kế tiếp, chọn mốc dài nhất không vượt quá số ngày còn lại. Nếu còn dưới 7 ngày, ứng dụng dùng mô hình mốc 7 ngày để xấp xỉ.

Gọi $C$ là sức chứa ước tính của khách sạn, $\hat y$ là số phòng dự báo có khách và $B$ là biên an toàn. Số đơn có thể nhận thêm trong đêm đó là:

$$A=\max(0,\lfloor C-\hat y-B\rfloor)$$

Nhóm ước tính $C$ bằng phân vị thứ 99 của số phòng thực tế có khách trên tập train của từng khách sạn. Để tính $B$ cho từng mốc dự báo, nhóm chỉ xét những đêm trên tập validation mà số phòng thực tế cao hơn dự báo. Biên an toàn là phân vị thứ 90 của phần chênh lệch dương này, hoặc bằng 0 nếu không có đêm nào dự báo thiếu.

Ứng dụng làm tròn xuống và không trả về số âm. Với đơn đặt nhiều đêm, nhân viên cần kiểm tra từng đêm trong kỳ lưu trú.

**Thứ tự trả lời đánh giá.** Ứng dụng gắn cờ khẩn khi xác suất cần phản hồi gấp lớn hơn hoặc bằng ngưỡng. Danh sách chỉ gồm những đánh giá có cờ khẩn, xếp theo xác suất này từ cao xuống thấp. Khi chọn một dòng, nhân viên đọc được nguyên văn nhận xét. Tỷ lệ cảm xúc trên màn hình tổng hợp được tính trên cả lô, kể cả những đánh giá không có cờ khẩn.

Khi kiểm tra một đánh giá, nhân viên xem được xác suất của từng lớp cảm xúc, mức khẩn và số sao ước tính. Ứng dụng chọn tối đa 10 đặc trưng có đóng góp khác 0 lớn nhất về trị tuyệt đối và cho biết đặc trưng nào làm tăng hoặc giảm số sao. Ngoài từ và cụm từ, danh sách có thể gồm cả thống kê dựa trên từ điển khen, chê [3] [4].

### Mục tiêu cần đạt được {#muc-muc-tieu}

1. **Hoàn thiện hai chức năng trên ứng dụng máy tính.** Nhân viên phải kiểm tra được từng đơn, từng đánh giá và xử lý được cả lô. Kết quả cần hỗ trợ việc xác nhận đơn, nhận thêm đặt phòng và chọn thứ tự trả lời khách như mô tả tại @muc-ra-quyet-dinh.
2. **Vượt baseline trên tập validation.** Với mỗi bài toán có mô hình dummy, nhóm so sánh theo chỉ số chính trong @bang-bai-toan. Khi các lớp chênh lệch về số mẫu, nhóm không dùng tỷ lệ dự đoán đúng chung để chọn mô hình.
3. **Ước lượng và phân tầng rủi ro hủy.** Nhóm dùng F1 lớp hủy và đặt mục tiêu để xác suất trung bình sau hiệu chỉnh gần với tỷ lệ hủy thực tế. Trên tập validation, nhóm Cao cần đạt precision ít nhất 0,80 và nhóm Thấp cần có tỷ lệ hủy không quá 7%. Đây là yêu cầu đối với cả nhóm đơn, không phải ngưỡng xác suất của từng đơn.
4. **Phân loại thời điểm hủy.** Nhóm dùng macro-F1 để mỗi lớp thời điểm có vai trò ngang nhau. Mô hình còn phải cung cấp xác suất hủy sát ngày với điều kiện đơn bị hủy để tính tiền có thể mất.
5. **Xây dựng luật dễ áp dụng.** Nhóm giới hạn độ sâu của cây ở mức 4 và yêu cầu mỗi lá có ít nhất 200 đơn. Nhóm không cân bằng lại các lớp để giữ tỷ lệ hủy quan sát được tại lá và chấp nhận đánh đổi F1 lớp hủy lấy khả năng đọc luật.
6. **Dự báo số phòng có khách và xác định biên an toàn.** Nhóm dùng MAE tính bằng phòng để đánh giá từng mốc dự báo. Biên an toàn được tính riêng từ các trường hợp dự báo thiếu trên tập validation.
7. **Nhận diện đánh giá khẩn.** Nhóm dùng PR-AUC để so sánh các mô hình và chọn ngưỡng sao cho recall của lớp khẩn đạt ít nhất 90% trên tập validation.
8. **Phân loại cảm xúc và dự đoán số sao.** Nhóm dùng macro-F1 cho ba lớp cảm xúc và tính MAE theo đơn vị sao sau khi giới hạn dự đoán trong khoảng từ 1 đến 5.
9. **Kiểm soát rò rỉ dữ liệu.** Nhóm kiểm tra thông tin được phép dùng từ bước làm sạch, tạo đặc trưng đến huấn luyện và đánh giá. Chương 3 trình bày cách triển khai. Chương 4 dùng kết quả trên tập validation để đánh giá các mô hình.

### Điều kiện và giới hạn {#muc-gia-dinh}

**Phạm vi dữ liệu và điều kiện áp dụng.** Dữ liệu đặt phòng chỉ ghi nhận các đơn tại hai khách sạn (City Hotel và Resort Hotel) trong giai đoạn từ 01/07/2015 đến 31/08/2017. Các mô hình văn bản chỉ xử lý nhận xét tiếng Anh và kết quả đánh giá trong báo cáo chỉ sử dụng tập train và tập validation; bộ mô hình đã chốt chưa được đánh giá trên tập test.

**Thời điểm ghi nhận thông tin.** Các mô hình không dùng trạng thái cuối của đơn, ngày cập nhật trạng thái hay loại phòng thực tế được giao làm đặc trưng. Nhóm cũng loại số lần sửa đơn, số ngày chờ và số chỗ đỗ xe yêu cầu vì các giá trị này có thể thay đổi sau khi đặt. Với quốc gia của khách, dữ liệu không cho biết thông tin đã có lúc đặt hay được bổ sung khi nhận phòng.

**Lịch sử giữ phòng.** Khi huấn luyện, nhóm biết ngày hủy nên có thể xác định một đơn đã giữ phòng ở mốc nào trước khi hủy. Khi vận hành, ứng dụng chỉ có lô đơn còn hiệu lực trong tệp CSV (chủ yếu là đơn sắp đến, có thể kèm đơn của khách đang ở nếu tệp có). Để ước tính số phòng đã giữ cách đây 7 và 14 ngày, ứng dụng đếm các đơn trong lô có ngày đặt không muộn hơn từng mốc. Những đơn từng giữ phòng nhưng đã hủy trước khi tải tệp không còn trong lô. Vì vậy, cách đếm này có thể cho kết quả thấp hơn số phòng thực sự được giữ khi đó.

**Phạm vi dự báo.** Nhóm dùng một lần chia tập cố định. Dù bảng theo đêm được chia theo thời gian, xác suất hủy dùng trong bảng lại đến từ mô hình học trên các nhóm đơn chia ngẫu nhiên. Vì thế, kết quả chưa phản ánh việc kiểm tra toàn bộ quy trình theo thứ tự thời gian. Sức chứa suy ra từ số phòng từng có khách cũng không thay thế số phòng thực tế khách sạn có thể bán.

**Ý nghĩa của nhãn đánh giá.** Mức khẩn phản ánh quy ước dựa trên số sao, không cho biết khách thực sự cần được trả lời trong bao lâu. Khi kiểm tra một đánh giá, ứng dụng từ chối phân tích nếu nội dung trống hoặc không nhận ra từ nào trong vốn từ của mô hình cảm xúc. Khi nhập theo lô, ứng dụng vẫn dự đoán cho những dòng này. Hai nguồn dữ liệu không có mã khách hay mã đơn chung để liên kết một nhận xét với một lần đặt phòng cụ thể.
