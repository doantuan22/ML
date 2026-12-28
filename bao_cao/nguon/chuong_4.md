# Thực nghiệm và đánh giá

## Dữ liệu thực nghiệm

### Đơn đặt phòng

Nhóm sử dụng bộ Hotel Booking Demand của Antonio, de Almeida và Nunes [1], tải từ Kaggle [2]. Bộ dữ liệu gồm 119.390 dòng, 32 cột, ghi nhận các đơn của City Hotel và Resort Hotel trong giai đoạn 2015–2017. Từ cùng nguồn này, nhóm lập hai bảng. Bảng thứ nhất dùng để đánh giá rủi ro của từng đơn. Bảng thứ hai dùng để đếm số phòng có khách tại từng khách sạn trong từng đêm.

Hai cách sử dụng dẫn đến hai cách xử lý dòng trùng. Khi xét từng đơn, nhóm so sánh đủ 32 cột trước khi bỏ mã đại lý và công ty. Sau khi loại 31.994 dòng giống hệt nhau, còn 87.396 dòng. Riêng nhóm có loại cọc không hoàn lại (Non Refund) giảm từ 14.587 xuống 1.038 dòng. Đây có thể là dấu hiệu đặt nhiều phòng cùng lúc, nhưng dữ liệu chưa đủ để xác nhận từng trường hợp. Khi đếm phòng, nhóm giữ các dòng gốc để tránh gộp nhiều phòng có thông tin đặt giống nhau thành một phòng.

Trong bảng đơn, các thông tin chính là số ngày đặt trước, giá phòng trung bình mỗi đêm, phân khúc thị trường và kết quả hủy. Nhóm dùng ngày đến và ngày ghi nhận trạng thái để xác định thời điểm hủy. Các cột trạng thái cuối đơn và ngày ghi nhận trạng thái không đi vào mô hình dự đoán.

Nhóm loại 185 đơn có số khách bằng 0 hoặc trên 5, giá âm hoặc trên 1.000. Sau lọc còn 87.211 đơn, trong đó có 1.629 đơn giá bằng 0 và 591 đơn có tổng số đêm bằng 0. Riêng hai giá trị bằng 0 này không phải điều kiện loại đơn. Khi tính giá mỗi khách và tỷ lệ hủy trong lịch sử, nhóm chặn mẫu số ở mức tối thiểu là 1. Bảng có 43 cột sau khi bỏ 5 cột, thêm 14 cột dẫn xuất và hai cột về khoảng cách, thời điểm hủy; thêm cột chia tập thì có 44 cột.

Trong bảng sạch, 23.993 đơn được ghi nhận là hủy, kể cả trường hợp khách không đến (No-Show). Để xem tỷ lệ hủy thay đổi thế nào theo thông tin có khi đặt phòng, nhóm đối chiếu từng nhóm đơn với tỷ lệ chung trên tập train ở @hinh-eda-ty-le-huy.

![Tỷ lệ hủy trên tập train theo loại tiền cọc, phân khúc thị trường, số ngày đặt trước và tháng đến](../../reports/figures/booking_cancel_rates.png){#hinh-eda-ty-le-huy rong=16}

Đường ngang màu xám nét đứt là tỷ lệ hủy chung 27,50%. Trong 12.644 đơn đặt trước từ 0 đến 7 ngày, tỷ lệ hủy là 8,23%; với các đơn đặt trước trên 365 ngày, tỷ lệ này lên tới 41,94%. Nhóm Non Refund có tỷ lệ hủy 93,94% nhưng chỉ gồm 742 đơn train, trong khi nhóm No Deposit có 60.240 đơn và tỷ lệ hủy 26,69%. Do chênh lệch về quy mô, một tỷ lệ cao ở nhóm nhỏ chưa cho biết có thể phát hiện bao nhiêu đơn hủy trong toàn bộ danh sách.

Nhóm giữ thời gian đặt trước dưới dạng số để mô hình có thể phân chia các đơn ngay trong cùng một khoảng trên biểu đồ. Biến này cũng giúp diễn giải nhãn thời điểm hủy. @hinh-eda-khoang-huy biểu diễn khoảng cách từ ngày ghi nhận hủy đến ngày đến dự kiến của 16.103 đơn có trạng thái Canceled trên tập train.

![Số ngày từ lúc hủy đến ngày đến trên tập train, không gồm No-Show; các giá trị từ 400 ngày được gộp ở cuối](../../reports/figures/booking_cancel_gap_hist.png){#hinh-eda-khoang-huy rong=16}

Hai vạch đỏ nét đứt đánh dấu 7 và 30 ngày. Khoảng cách không quá 7 ngày ứng với lớp Sát ngày, từ 8 đến 30 ngày ứng với lớp Vừa, trên 30 ngày ứng với lớp Sớm. Khi gán nhãn, nhóm đưa cả 689 đơn No-Show của tập train vào lớp Sát ngày. Vì vậy, tổng số đơn dùng để học thời điểm hủy lớn hơn số đơn trên biểu đồ.

Trong 16.792 đơn hủy của tập train có 8.985 đơn Sớm, 4.493 đơn Vừa và 3.314 đơn Sát ngày. Trung vị số ngày đặt trước tương ứng là 130, 35 và 18 ngày. Một đơn đặt trước rất ít ngày có ít thời gian để hủy trước ngày đến. Chiều ngược lại không nhất thiết đúng: đặt từ lâu vẫn có thể hủy ngay sát ngày. Khi đánh giá, nhóm xem riêng số đơn Sát ngày bị gán sang Sớm vì hai nhãn này hàm ý thời gian tìm khách thay thế rất khác nhau.

### Số phòng có khách theo đêm

Với mỗi đơn có số đêm dương, nhóm tạo một dòng cho từng đêm lưu trú rồi đếm các đơn không hủy để có số phòng có khách. Để dự báo trước một số ngày nhất định, nhóm cần biết có bao nhiêu đơn đang giữ phòng cho đêm đó tại mốc quan sát. Chẳng hạn, số phòng đang giữ tại mốc 7 ngày gồm các đơn đã đặt muộn nhất là 7 ngày trước đêm lưu trú, sau khi trừ các đơn có trạng thái Canceled được ghi nhận trước mốc này. Đơn hủy đúng ngày quan sát vẫn được tính; điều kiện loại trên không áp dụng cho No-Show.

@hinh-eda-theo-dem đối chiếu hai chuỗi trên 1.190 dòng train và validation trước khi loại đêm bất thường. Mỗi khách sạn có 595 đêm, từ 15/07/2015 đến 28/02/2017.

![Số phòng có khách và số phòng đang giữ tại mốc 7 ngày theo khách sạn trên train và validation, trước khi loại đêm bất thường](../../reports/figures/booking_nightly_occupied.png){#hinh-eda-theo-dem rong=16}

Đường xanh là số phòng có khách (nhãn occupied_rooms trên hình), đường cam là số phòng đang giữ tại mốc 7 ngày (nhãn otb_7). Vạch dọc xám đánh dấu ngày bắt đầu validation, 01/09/2016. Đường ngang đỏ nét đứt là phân vị 99% số phòng có khách trên train, tương ứng 225 phòng tại City Hotel và 184 phòng tại Resort Hotel. Đây là sức chứa ước tính từ số phòng từng có khách, không phải số phòng khách sạn xác nhận có thể bán.

Các dải cam nhạt đánh dấu những khoảng có số phòng thực tế dưới 50% trung vị trượt của cửa sổ 29 ngày. Nhóm dùng các dải này để rà soát chuỗi. Danh sách loại chỉ gồm 21 đêm tại City Hotel từ 15/07 đến 04/08/2015. Trên cùng dữ liệu trước khi loại, @hinh-eda-dat-truoc cho thấy nếu lấy thẳng lượng đặt trước 7 ngày làm dự báo thì sai lệch có thể xảy ra theo cả hai chiều.

![Số phòng đang giữ tại mốc 7 ngày và số phòng thực tế có khách trên train và validation trước khi loại 21 đêm](../../reports/figures/booking_otb7_vs_occupied.png){#hinh-eda-dat-truoc rong=12}

Mỗi điểm xanh ứng với một đêm tại City Hotel, mỗi điểm cam ứng với một đêm tại Resort Hotel. Phía trên đường chéo đen nét đứt, số phòng có khách vượt số đơn đã ghi nhận tại mốc quan sát. Phía dưới đường chéo, lượng đặt trước cao hơn số phòng thực tế có khách. Tương quan Pearson giữa hai đại lượng là 0,974 ở mốc 7 ngày, giảm còn 0,952 ở mốc 14 ngày và 0,898 ở mốc 30 ngày.

Vì số phòng đang giữ chưa phản ánh hết số phòng sẽ có khách, nhóm dùng thêm lượng đặt ở các mốc trước đó, đặc trưng lịch và số hủy dự kiến tại từng mốc. Khi tính số hủy dự kiến, nhóm chỉ cộng xác suất hủy của những đơn còn giữ phòng và có ngày đến sau mốc quan sát. Bảng có đủ các cột này gồm 1.558 dòng và 21 cột trước khi loại đêm bất thường và chia tập. Sau hai bước đó, bảng còn 1.537 dòng và có 22 cột.

### Đánh giá của khách

Bộ dữ liệu đánh giá có 150.000 dòng với hai cột gốc: một cột chứa nội dung nhận xét, một cột ghi số sao từ 1 đến 5. Nguồn của bộ 150.000 đánh giá: [cần bổ sung]. Nhóm dùng văn bản để dự đoán, còn số sao dùng làm đích trực tiếp hoặc để tạo nhãn. @hinh-eda-so-sao cho thấy số mẫu ở từng mức trước khi chia tập.

![Phân bố toàn bộ 150.000 đánh giá theo số sao; đỏ: 1–2 sao, xám: 3 sao, xanh: 4–5 sao](../../reports/figures/reviews_rating.png){#hinh-eda-so-sao rong=14}

Hai cột đỏ gồm 20.108 đánh giá khẩn, chiếm 13,41% toàn bộ dữ liệu. Tỷ lệ này tính từ số dòng vì các nhãn phần trăm trên hình đã làm tròn đến số nguyên. Khi phân loại cảm xúc, hai cột đỏ cùng thuộc lớp Tiêu cực, cột xám là 20.229 đánh giá Trung lập, hai cột xanh là 109.663 đánh giá Tích cực. Cách gán nhãn này cho phép đối chiếu hai mô hình trên cùng các nhận xét ít sao. Tuy nhiên, nhãn khẩn phản ánh số sao thấp, chưa cho biết khách thực sự cần được phản hồi trong bao lâu.

Trên 105.000 đánh giá train, nhóm ghi nhận phủ định có đuôi “n't”, chẳng hạn “did n't”, trong 37.249 nhận xét và dạng viết thiếu dấu nháy, chẳng hạn “didnt”, trong 3.629 nhận xét. Nhóm chuẩn hóa các cách viết phủ định và giữ từ “not” khi tạo đặc trưng. Trên train, tỷ lệ khẩn trong các nhận xét có “not” là 18,2%, so với 4,6% ở phần còn lại. Chỉ riêng sự có mặt của từ này vẫn chưa đủ để kết luận một nhận xét cần ưu tiên.

Để xem việc giới hạn từ vựng ảnh hưởng đến bao nhiêu lượt từ, nhóm đếm các từ đơn xuất hiện trong ít nhất hai nhận xét train rồi xếp theo tần suất giảm dần. @hinh-eda-tu-vung biểu diễn tỷ lệ tích lũy trên tổng số lượt của những từ đủ điều kiện.

![Độ phủ tích lũy của từ đơn trên tập train, chỉ xét từ có trong ít nhất 2 nhận xét; vạch đỏ nét đứt đánh dấu 10.000 từ](../../reports/figures/reviews_vocab_coverage.png){#hinh-eda-tu-vung rong=14}

Trên trục hoành theo thang logarit, 1.000 từ đầu phủ 85,8% số lượt từ, 5.000 từ phủ 96,8% và 10.000 từ phủ 98,7%. Nhóm giới hạn TF-IDF ở 10.000 đặc trưng. Tập ứng viên thực tế gồm cả từ đơn và cặp từ, nên không thể dùng 98,7% làm độ phủ của ma trận đầu vào. Sau làm sạch, tạo nhãn và chia tập, bảng đánh giá có 150.000 dòng và 5 cột.

### Cách chia dữ liệu

Với đơn đặt phòng và đánh giá, nhóm chia theo tỷ lệ dự kiến 70% cho train, 15% cho validation và dành riêng 15% còn lại. Các đơn trùng nhau trên 11 biến số, 8 biến phân loại và quốc gia phải ở cùng tập. Nhóm phân tầng theo nhãn thời điểm hủy hoặc Không hủy của đơn đại diện cho mỗi nhóm. Vì mỗi nhóm có thể gồm nhiều đơn, tỷ lệ theo số dòng không nhất thiết trùng tỷ lệ theo số nhóm. Ba mô hình văn bản dùng chung một lần chia phân tầng theo số sao.

Với bảng theo đêm, nhóm dùng các đêm trước 01/09/2016 cho train và các đêm từ 01/09/2016 đến hết 28/02/2017 cho validation. @bang-mau-danh-gia ghi số quan sát thực tế. Dòng đơn đã hủy là một phần của dòng toàn bộ đơn. Ba mốc dự báo phòng cùng được chấm trên một tập các cặp khách sạn và đêm.

Bảng: Số quan sát dùng để huấn luyện và đánh giá {#bang-mau-danh-gia cot=5,6,2,3}
| Phạm vi | Mô hình | Tập train | Tập validation |
|---|---|---|---|
| Toàn bộ đơn | Xác suất hủy, cây luật rủi ro | 61.051 | 13.090 |
| Đơn đã hủy | Thời điểm hủy | 16.792 | 3.600 |
| Cặp khách sạn và đêm | Dự báo số phòng có khách | 807 | 362 |
| Đánh giá | Đánh giá khẩn, cảm xúc, số sao | 105.000 | 22.500 |

## Cấu hình mô hình và môi trường thực nghiệm

### Máy và phần mềm

Máy chính chạy Windows 11 Pro, dùng CPU AMD Ryzen 7 7735HS với 8 nhân, 16 luồng và 16 GB RAM. Các thuật toán huấn luyện chạy trên CPU, không dùng hai GPU NVIDIA GeForce RTX 4060 Laptop và AMD Radeon. Nhật ký trên máy chính ghi Windows 11 bản 10.0.26300, Python 3.14.10 và NumPy 2.5.5.

Riêng lần huấn luyện tạo ra mô hình số sao được chọn ngày 28/12/2026 chạy trên Windows 11 bản 10.0.26100, Python 3.14.6 và NumPy 2.5.5. Nhóm chốt mô hình này trên máy chính. Cần phân biệt môi trường của lần huấn luyện với môi trường nạp lại mô hình để ghi kết quả cuối.

Nhóm tự cài đặt phần học của sáu thuật toán bằng NumPy. Dự án cố định phiên bản pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, joblib 1.6.0, PyArrow 26.0.1 và Matplotlib 3.11.2. Trong đó, scikit-learn hỗ trợ chia tập, biến đổi đặc trưng, ghép pipeline, tính chỉ số và hiệu chỉnh xác suất. Nhóm đặt hạt giống ngẫu nhiên bằng 42 cho các bước chia ngẫu nhiên và các mô hình đã chọn.

### Cấu hình của chín mô hình

Cách học từng mô hình nằm ở @muc-trien-khai. @bang-cau-hinh-cay đối chiếu ba cấu hình dùng trên bảng đơn. Hai mô hình Random Forest dùng Gini, xét 33% số đặc trưng tại mỗi nút và cân bằng trọng số lớp. Decision Tree dùng Gini, xét tất cả đặc trưng tại nút và không cân bằng trọng số lớp.

Bảng: Cấu hình trên bảng đơn và số đặc trưng sau biến đổi {#bang-cau-hinh-cay cot=4,2,2,3,2,3}
| Mô hình | Số cột | Số cây | Độ sâu tối đa | Mẫu tối thiểu mỗi lá | Cách gộp |
|---|---|---|---|---|---|
| Xác suất hủy | 94 | 100 | Không giới hạn | 5 | Hard Voting |
| Thời điểm hủy | 69 | 100 | 12 | 2 | Soft Voting |
| Cây luật rủi ro | 69 | 1 | 4 | 200 | — |

Độ sâu trong bảng là giới hạn đặt trước. Sau huấn luyện, cây sâu nhất của mô hình xác suất hủy có độ sâu 51. Mô hình thời điểm hủy đạt giới hạn 12. Cây luật rủi ro có 15 nút chia và 16 lá, nên có thể kiểm tra từng đường đi từ điều kiện đầu tiên đến nhóm đơn nhận cùng đề xuất.

Sáu mô hình ở @bang-cau-hinh-tuyen-tinh dùng Mini-batch Gradient Descent với batch 256 mẫu và Momentum 0,9. Cột cuối phân biệt số epoch đã chạy với giới hạn trong cấu hình. Ba mô hình Ridge Regression cùng dùng 27 đặc trưng; mỗi mốc có bộ hệ số riêng.

Bảng: Cấu hình và số epoch thực tế của các mô hình tuyến tính {#bang-cau-hinh-tuyen-tinh cot=4,2,3,2,3,3}
| Mô hình | Số cột | $\alpha$ | Learning rate | Lịch learning rate | Epoch chạy / giới hạn |
|---|---|---|---|---|---|
| Ridge 7 ngày | 27 | 0,03 | 0,01 | Cố định | 93 / 1.000 |
| Ridge 14 ngày | 27 | 0,03 | 0,01 | Cố định | 93 / 1.000 |
| Ridge 30 ngày | 27 | 0,1 | 0,01 | Cố định | 43 / 1.000 |
| Logistic Regression | 10.000 | 0,00001 | 0,5 | Thích ứng | 103 / 200 |
| Softmax Regression | 10.000 | 0,00001 | 0,5 | Thích ứng | 89 / 200 |
| Lasso Regression | 10.004 | 0,000001 | 0,1 | Cố định | 37 / 200 |

Logistic không đặt trọng số lớp, còn Softmax cân bằng trọng số ba lớp. Hai mô hình này dùng logarit của tần suất từ khi tính TF-IDF. Lasso không dùng phép logarit đó và ghép thêm bốn đặc trưng từ từ điển khen, chê [3] [4]. Vì vậy, Lasso có 10.004 cột dù giới hạn từ vựng giống hai mô hình kia.

Cả sáu cấu hình đều không dùng Early stopping. Nhóm theo dõi hàm mục tiêu trên train, không tách thêm một phần train để đánh giá sau mỗi epoch. Khi quá trình học không phân kỳ, mô hình giữ trọng số cuối. Do đó, epoch ghi nhận giá trị hàm mục tiêu tốt nhất và epoch tạo ra bộ trọng số lưu lại có thể khác nhau.

### Lựa chọn siêu tham số

#### Mô hình xác suất hủy

Trong sáu cấu hình ở @bang-cau-hinh-rf-xac-suat, nhóm giữ cố định 100 cây, Hard Voting, tiêu chí Gini, các nhóm đặc trưng và cách khởi tạo. Các cây đều không giới hạn độ sâu. Năm dòng cấu hình tiếp theo chỉ nêu một thay đổi so với dòng đầu. Nhóm tính các chỉ số trước khi hiệu chỉnh, với ngưỡng nhận diện đơn hủy là 0,5.

Bảng: Kết quả nhận diện đơn hủy của sáu cấu hình Random Forest và mô hình dummy {#bang-cau-hinh-rf-xac-suat cot=6.5,2,2.5,2.5,2.5}
| Cấu hình | F1 train | F1 validation | precision validation | recall validation |
|---|---:|---:|---:|---:|
| 31 cột mỗi nút, ít nhất 5 dòng mỗi lá, cân bằng lớp | 0,8778 | **0,7029** | 0,6501 | 0,7650 |
| Thử 20% số cột mỗi nút | 0,8474 | 0,6981 | 0,6292 | 0,7839 |
| Ít nhất 10 dòng mỗi lá | 0,8113 | 0,6965 | 0,6214 | 0,7922 |
| Ít nhất 2 dòng mỗi lá | 0,9608 | 0,6941 | 0,6774 | 0,7117 |
| Lấy phần nguyên căn bậc hai của số cột | 0,7649 | 0,6797 | 0,5809 | 0,8192 |
| Không cân bằng lớp | 0,8679 | 0,6633 | 0,7394 | 0,6014 |
| Mô hình dummy: luôn dự đoán không hủy | 0,0000 | 0,0000 | 0,0000 | 0,0000 |

Khi giảm số dòng tối thiểu mỗi lá từ 5 xuống 2, F1 train tăng từ 0,8778 lên 0,9608 nhưng F1 validation giảm từ 0,7029 xuống 0,6941. Đây là dấu hiệu overfitting. Khi tăng giới hạn lên 10 dòng, F1 giảm trên cả hai tập. Cả hai cách giảm số cột thử ở mỗi nút đều cho recall validation cao hơn nhưng precision thấp hơn so với khi thử 31 cột.

Nếu không cân bằng lớp, precision validation tăng từ 0,6501 lên 0,7394 nhưng recall giảm từ 0,7650 xuống 0,6014. Nhóm chọn cấu hình ở dòng đầu vì F1 validation cao nhất trong các cấu hình đã thử.

#### Mô hình thời điểm hủy

Nhóm chạy 10 lần với 9 cấu hình Random Forest khác nhau. Một cấu hình lặp lại cho cùng kết quả nên chỉ xuất hiện một lần trong @bang-cau-hinh-rf-thoi-diem. Nhóm giữ cố định 100 cây, Soft Voting và Gini. Cột số đặc trưng cho biết số cột thử ở mỗi nút, lần lượt lấy phần nguyên của 33%, 20% hoặc căn bậc hai của 69.

Bảng: Macro-F1 của các cấu hình phân loại thời điểm hủy {#bang-cau-hinh-rf-thoi-diem cot=3.2,2.6,2.6,2.6,2.3,2.7}
| Độ sâu tối đa | Số cột thử | Số dòng tối thiểu mỗi lá | Cân bằng lớp | Tập train | Tập validation |
|---|---:|---:|---|---:|---:|
| 12 | 22 | 2 | Có | 0,7915 | **0,6985** |
| Không giới hạn | 22 | 2 | Có | 0,9786 | 0,6963 |
| 50 | 22 | 2 | Có | 0,9786 | 0,6963 |
| Không giới hạn | 22 | 2 | Không | 0,9534 | 0,6941 |
| Không giới hạn | 22 | 5 | Không | 0,8186 | 0,6923 |
| 8 | 22 | 2 | Có | 0,7090 | 0,6838 |
| Không giới hạn | 13 | 5 | Không | 0,7855 | 0,6833 |
| Không giới hạn | 22 | 10 | Không | 0,7507 | 0,6818 |
| Không giới hạn | 8 | 5 | Không | 0,7473 | 0,6803 |
| Luôn chọn Sớm | — | — | — | 0,2324 | 0,2321 |

Ở bốn cấu hình cân bằng lớp, giới hạn độ sâu ở 50 và không giới hạn cho cùng điểm trên cả hai tập. Giảm độ sâu xuống 12 làm macro-F1 train giảm từ 0,9786 xuống 0,7915 nhưng macro-F1 validation tăng từ 0,6963 lên 0,6985. Giảm tiếp xuống 8 làm cả hai điểm thấp hơn. Nhóm chọn độ sâu 12 theo kết quả validation.

Khi không cân bằng lớp, không giới hạn độ sâu và giữ ít nhất 5 dòng mỗi lá, thử 22 cột cho macro-F1 validation là 0,6923, cao hơn khi thử 13 hoặc 8 cột. So sánh này chỉ áp dụng cho ba cấu hình có cùng các điều kiện trên.

#### Cây luật rủi ro

Nhóm chỉ thay đổi độ sâu tối đa giữa hai lần thử, giữ yêu cầu ít nhất 200 đơn mỗi lá. Trong @bang-cau-hinh-cay-luat, nhóm tính F1, precision và recall cho lớp hủy theo quy tắc: **tỷ lệ hủy trên tập train của lá từ 0,5 trở lên thì dự đoán hủy**. Vì vậy, ở cây sâu 4, các đơn rơi vào lá 30 với tỷ lệ đúng 50% được tính là dự đoán hủy.

Bảng: Kết quả của cây luật khi tính cả lá có tỷ lệ hủy đúng 50% vào lớp hủy {#bang-cau-hinh-cay-luat cot=3,2.5,3.5,3.5,3.5}
| Độ sâu tối đa | F1 train | F1 validation | precision validation | recall validation |
|---|---:|---:|---:|---:|
| 4 | 0,5595 | **0,5585** | 0,6289 | 0,5022 |
| 3 | 0,4692 | 0,4681 | 0,6227 | 0,3750 |

Khi tăng độ sâu từ 3 lên 4, recall validation tăng từ 0,3750 lên 0,5022, còn precision tăng từ 0,6227 lên 0,6289. Nhóm chọn độ sâu 4 vì F1 validation cao hơn trong hai lần thử. Ở độ sâu này, F1 train và validation chênh nhau 0,0010.

#### Ba mô hình Ridge Regression

Nhóm thử 6 cấu hình cho mỗi mốc 7 và 14 ngày, 5 cấu hình cho mốc 30 ngày, và chọn theo MAE validation. Mỗi dòng của @bang-cau-hinh-ridge chỉ đổi một tham số so với cấu hình được chọn. Mô hình dummy luôn dự đoán trung bình của tập train và có MAE validation 40,4178 phòng ở cả ba mốc.

Bảng: MAE của các cấu hình Ridge Regression đã thử, tính bằng phòng {#bang-cau-hinh-ridge cot=2,7,3.5,3.5}
| Mốc | Cấu hình | MAE train | MAE validation |
|---|---|---:|---:|
| 7 ngày | Được chọn: $\alpha=0{,}03$, learning rate 0,01 | 8,1548 | **7,5915** |
| 7 ngày | Đổi mức phạt $\alpha$ thành $0{,}0001$ | 7,4712 | 8,1302 |
| 7 ngày | Đổi mức phạt $\alpha$ thành $0{,}001$ | 7,4782 | 8,0862 |
| 7 ngày | Đổi mức phạt $\alpha$ thành $0{,}01$ | 7,8860 | 8,2871 |
| 7 ngày | Đổi mức phạt $\alpha$ thành $0{,}1$ | 9,0126 | 7,8941 |
| 7 ngày | Learning rate 0,001 | 8,4961 | 7,7520 |
| 14 ngày | Được chọn: $\alpha=0{,}03$, learning rate 0,01 | 10,1756 | **9,9171** |
| 14 ngày | Đổi mức phạt $\alpha$ thành $0{,}0001$ | 9,6998 | 11,0918 |
| 14 ngày | Đổi mức phạt $\alpha$ thành $0{,}001$ | 9,7071 | 11,0312 |
| 14 ngày | Đổi mức phạt $\alpha$ thành $0{,}01$ | 9,9399 | 10,8071 |
| 14 ngày | Đổi mức phạt $\alpha$ thành $0{,}1$ | 10,9326 | 10,1948 |
| 14 ngày | Learning rate 0,001 | 10,4628 | 9,9758 |
| 30 ngày | Được chọn: $\alpha=0{,}1$, learning rate 0,01 | 14,3954 | **14,3926** |
| 30 ngày | Đổi mức phạt $\alpha$ thành $0{,}0001$ | 13,2229 | 16,2651 |
| 30 ngày | Đổi mức phạt $\alpha$ thành $0{,}001$ | 13,2317 | 16,2079 |
| 30 ngày | Đổi mức phạt $\alpha$ thành $0{,}01$ | 13,3349 | 15,7276 |
| 30 ngày | Learning rate 0,001 | 14,6615 | 14,6762 |

Khi mức phạt gần bằng 0, MAE train thấp nhất nhưng MAE validation tăng ở cả ba mốc. Ở mốc 30 ngày, giảm $\alpha$ từ 0,1 xuống 0,0001 làm MAE train giảm 1,17 phòng và MAE validation tăng 1,87 phòng. Đây là dấu hiệu overfitting, và Regularization L2 giúp hạn chế nó. Tuy nhiên, phạt mạnh hơn không phải lúc nào cũng tốt: ở mốc 7 và 14 ngày, $\alpha=0{,}1$ cho kết quả kém hơn $\alpha=0{,}03$.

#### Mô hình đánh giá khẩn

Nhóm chạy 9 lần với 7 cấu hình khác nhau. Hai cấu hình được chạy lặp và cho cùng kết quả. @bang-cau-hinh-logistic so sánh ba yếu tố: cân bằng lớp, mức phạt và learning rate.

Bảng: PR-AUC của các cấu hình Logistic Regression đã thử {#bang-cau-hinh-logistic cot=3,3,3.5,3,3.5}
| Cân bằng lớp | $\alpha$ | Learning rate | Tập train | Tập validation |
|---|---:|---:|---:|---:|
| Không | 0,00001 | 0,5 | 0,9033 | **0,8698** |
| Có | 0,00001 | 0,5 | 0,9018 | 0,8674 |
| Có | 0,0001 | 0,5 | 0,8604 | 0,8478 |
| Có | 0,0001 | 0,1 | 0,8582 | 0,8465 |
| Có | 0,0001 | 0,01 | 0,8484 | 0,8393 |
| Có | 0,0001 | 0,001 | 0,7615 | 0,7589 |
| Có | 0,001 | 0,5 | 0,7874 | 0,7834 |
| Mô hình dummy | — | — | — | 0,1340 |

Khi cân bằng lớp và learning rate bằng 0,5, tăng $\alpha$ từ 0,00001 lên 0,001 làm PR-AUC validation giảm từ 0,8674 xuống 0,7834. PR-AUC train cũng giảm theo. Mức phạt lớn khiến mô hình underfitting: hệ số bị kéo về gần 0 đến mức không còn phân biệt tốt các từ. Learning rate 0,001 cho kết quả thấp nhất.

Ở cùng mức phạt và learning rate, không cân bằng lớp cho PR-AUC cao hơn một chút, 0,8698 so với 0,8674. Nhóm chọn cấu hình này. Việc thiếu cân bằng giữa hai lớp được xử lý ở bước chọn ngưỡng.

#### Mô hình cảm xúc

@bang-cau-hinh-softmax ghi 8 cấu hình đã thử. Ngoài mức phạt và learning rate, nhóm kiểm tra tác động của việc cân bằng lớp ở dòng thứ hai.

Bảng: Macro-F1 của các cấu hình Softmax Regression đã thử {#bang-cau-hinh-softmax cot=3,3,3.5,3,3.5}
| Cân bằng lớp | $\alpha$ | Learning rate | Tập train | Tập validation |
|---|---:|---:|---:|---:|
| Có | 0,00001 | 0,5 | 0,8001 | **0,7325** |
| Không | 0,00001 | 0,5 | 0,7915 | 0,7280 |
| Có | 0,0001 | 0,5 | 0,7520 | 0,7252 |
| Có | 0,0003 | 0,5 | 0,7251 | 0,7120 |
| Có | 0,0003 | 0,1 | 0,7234 | 0,7104 |
| Có | 0,0003 | 0,01 | 0,7196 | 0,7084 |
| Có | 0,0003 | 0,001 | 0,6781 | 0,6746 |
| Có | 0,001 | 0,5 | 0,6953 | 0,6882 |
| Mô hình dummy | — | — | — | 0,2816 |

Cân bằng lớp nâng macro-F1 validation từ 0,7280 lên 0,7325. Mức phạt nhỏ nhất cho điểm validation cao nhất, nhưng cũng có khoảng cách lớn nhất giữa hai tập: 0,8001 trên train so với 0,7325 trên validation. Với $\alpha=0{,}0001$, khoảng cách này thu hẹp còn 0,0268, đổi lại điểm validation giảm 0,0073. Nhóm chọn theo điểm validation và ghi nhận mức overfitting này ở @muc-thao-luan.

#### Mô hình số sao

Nhóm thử hai nhóm cấu hình, khác nhau ở lịch learning rate và ngưỡng dừng. Năm cấu hình dùng lịch thích ứng với ngưỡng dừng 0,0001. Các cấu hình còn lại dùng lịch cố định với ngưỡng dừng 0,001. @bang-cau-hinh-lasso ghi sáu lần chạy được lưu đầy đủ, dòng đầu là cấu hình được chọn.

Bảng: MAE của các cấu hình Lasso Regression được lưu đầy đủ, tính bằng sao {#bang-cau-hinh-lasso cot=3,2.6,2.8,2.8,2.2,2.6}
| Lịch learning rate | Ngưỡng dừng | Learning rate | $\alpha$ | Tập train | Tập validation |
|---|---:|---:|---:|---:|---:|
| Cố định | 0,001 | 0,1 | 0,000001 | 0,4579 | **0,4805** |
| Thích ứng | 0,0001 | 0,1 | 0,000001 | 0,4533 | 0,4851 |
| Thích ứng | 0,0001 | 0,1 | 0,00001 | 0,4600 | 0,4844 |
| Thích ứng | 0,0001 | 0,1 | 0,00003 | 0,4768 | 0,4906 |
| Thích ứng | 0,0001 | 0,01 | 0,00003 | 0,4892 | 0,4989 |
| Thích ứng | 0,0001 | 0,1 | 0,0001 | 0,4959 | 0,5032 |
| Mô hình dummy | — | — | — | — | 0,9043 |

Trong ngày 28/12, nhóm còn thử năm cấu hình khác cùng lịch cố định và ngưỡng dừng 0,001. Điểm của chúng chỉ còn trong nhật ký, không có tệp kết quả riêng, nên được tách ra ở @bang-cau-hinh-lasso-log.

Bảng: MAE của năm cấu hình Lasso Regression chỉ còn trong nhật ký, tính bằng sao {#bang-cau-hinh-lasso-log cot=4,4,4,4}
| Learning rate | $\alpha$ | Tập train | Tập validation |
|---:|---:|---:|---:|
| 0,1 | 0,00001 | 0,4744 | 0,4931 |
| 0,1 | 0,0001 | 0,4972 | 0,5040 |
| 0,01 | 0,000001 | 0,4960 | 0,5037 |
| 0,01 | 0,00001 | 0,5001 | 0,5079 |
| 0,01 | 0,0001 | 0,5391 | 0,5420 |

Cấu hình được chọn có MAE validation thấp nhất trong cả 11 cấu hình. Ở cùng learning rate và mức phạt, lịch thích ứng khớp train tốt hơn (0,4533 so với 0,4579) nhưng kém hơn trên validation (0,4851 so với 0,4805). Hai cấu hình này khác nhau cả ở lịch lẫn ngưỡng dừng, nên nhóm không thể tách riêng tác động của từng yếu tố.

## Phương pháp đánh giá

### Chỉ số và đơn vị so sánh

Mọi điểm số trong chương này đều được tính trên train hoặc validation. Nhóm dùng train để học tham số và đối chiếu mức độ khớp với dữ liệu đã học. Nhóm dùng validation để so sánh các cấu hình theo chỉ số chính của từng bài toán. Các thống kê mô tả toàn bộ dữ liệu ở phần đầu chương chỉ dùng để xác định quy mô và phân bố mẫu.

Với dự đoán xác suất hủy đơn và xây dựng luật rủi ro hủy, nhóm chọn F1 của lớp Hủy. Trên validation có 9.490 đơn không hủy và 3.600 đơn hủy. Nếu luôn báo Không hủy thì phần lớn dự đoán vẫn đúng, nhưng không phát hiện được đơn hủy nào. F1 xét đồng thời precision, tức tỷ lệ hủy thật trong số đơn bị đánh dấu, và recall, tức tỷ lệ đơn được phát hiện trong số đơn hủy thật.

Với phân loại thời điểm hủy và phân loại cảm xúc, nhóm lấy trung bình F1 của ba lớp với trọng số bằng nhau để tính macro-F1. Cách này dành cho lớp Vừa và lớp Trung lập trọng số ngang với lớp phổ biến nhất của từng bài toán. Riêng thời điểm hủy chỉ được chấm trên đơn thật sự hủy. Một dự đoán đúng thời điểm trên tập này không cho biết mô hình xác suất hủy có phát hiện được chính đơn đó hay không.

Với nhận diện đánh giá khẩn, nhóm cần xếp các nhận xét có khả năng khẩn lên trước khi quyết định độ dài danh sách. Chỉ số PR-AUC trong báo cáo được tính bằng average precision: lấy tổng precision ở các ngưỡng, với trọng số là phần recall tăng thêm. Chỉ số này đánh giá thứ tự ưu tiên qua nhiều ngưỡng. Khi chọn một ngưỡng để dùng, nhóm báo cáo riêng precision, recall và tỷ lệ nhận xét bị gắn cờ.

Với dự báo số phòng có khách và dự đoán số sao, nhóm chọn MAE để biểu diễn sai số tuyệt đối trung bình bằng phòng hoặc sao. RMSE nhấn mạnh các trường hợp sai lệch lớn. Để biết chiều sai lệch, nhóm tính bias bằng trung bình của dự đoán trừ thực tế. Bias âm nghĩa là dự báo thiếu về trung bình. Các lần dự báo thừa và thiếu có thể bù trừ trong bias nhưng đều làm tăng MAE.

### Mốc đối chứng và quy tắc chấm

Mô hình dummy cho phân loại gán cùng phân bố lớp của train cho mọi quan sát, nên khi chọn lớp có xác suất lớn nhất, mọi mẫu đều nhận nhãn phổ biến nhất. Với dự báo phòng và số sao, dummy luôn trả về trung bình của biến đích trên train. Nhóm đối chiếu từng mô hình với baseline trên đúng tập validation và theo cùng chỉ số chính. Riêng cây luật rủi ro không có lần chạy dummy riêng.

Các ma trận nhầm lẫn có hàng là nhãn thật, cột là nhãn dự đoán. Ở ba mô hình nhị phân, điểm từ 0,5 trở lên được tính là Hủy hoặc Khẩn. Điểm dùng để lập ma trận là xác suất thô của Random Forest, tỷ lệ hủy tại lá của Decision Tree hoặc xác suất khẩn của Logistic. Với ba lớp, nhóm chọn lớp có xác suất lớn nhất; riêng thời điểm hủy luôn lấy nhãn theo xác suất thô.

Các điểm của hai mô hình Random Forest trong bảng kết quả lấy từ lần chạy trước Sigmoid Calibration. Sau khi chọn cấu hình, nhóm dùng validation để hiệu chỉnh xác suất, xác định hai ngưỡng rủi ro hủy, chọn ngưỡng khẩn và tính biên an toàn cho từng mốc dự báo phòng. Các giá trị ngưỡng trình bày dưới đây đã làm tròn; ứng dụng so sánh với giá trị đầy đủ được lưu.

## Kết quả thực nghiệm {#muc-ket-qua}

@bang-diem-chinh tổng hợp kết quả của từng cấu hình được chọn. Nhóm tính chênh lệch bằng cách lấy điểm trên tập train trừ đi điểm trên tập validation trước khi làm tròn. Với F1, macro-F1 và PR-AUC, giá trị lớn hơn là tốt hơn. Với MAE, giá trị nhỏ hơn là tốt hơn.

Bảng: Chỉ số chính của chín mô hình và baseline trên validation {#bang-diem-chinh cot=4,3,2,2.5,2,2.5}
| Mô hình | Chỉ số | Tập train | Tập validation | Chênh lệch | Dummy trên validation |
|---|---|---|---|---|---|
| Xác suất hủy | F1 | 0,8778 | 0,7029 | 0,1749 | 0,0000 |
| Thời điểm hủy | macro-F1 | 0,7915 | 0,6985 | 0,0930 | 0,2321 |
| Cây luật rủi ro | F1 | 0,5595 | 0,5585 | 0,0010 | — |
| Phòng, 7 ngày | MAE (phòng) | 8,1548 | 7,5915 | 0,5633 | 40,4178 |
| Phòng, 14 ngày | MAE (phòng) | 10,1756 | 9,9171 | 0,2585 | 40,4178 |
| Phòng, 30 ngày | MAE (phòng) | 14,3954 | 14,3926 | 0,0028 | 40,4178 |
| Đánh giá khẩn | PR-AUC | 0,9033 | 0,8698 | 0,0334 | 0,1340 |
| Cảm xúc | macro-F1 | 0,8001 | 0,7325 | 0,0677 | 0,2816 |
| Số sao | MAE (sao) | 0,4579 | 0,4805 | −0,0226 | 0,9043 |

@hinh-train-val đặt hai kết quả của mỗi mô hình cạnh nhau. Nhóm tách MAE theo đơn vị để người đọc có thể đối chiếu sai số giữa các mốc dự báo phòng mà không lẫn với sai số theo sao.

![Chỉ số chính trên train và validation của chín mô hình](hinh/ket_qua_train_val.png){#hinh-train-val rong=16}

Ở phần trên của hình, cả năm thanh biểu diễn điểm validation đều ngắn hơn các thanh train tương ứng. Ở phần dưới, thanh validation ngắn hơn tại các mốc dự báo phòng lại biểu thị sai số nhỏ hơn. Vì các chỉ số khác nhau về đơn vị và chiều cải thiện, khi so sánh độ dài các thanh, cần đối chiếu cả tên chỉ số lẫn thang đo.

@hinh-so-dummy so sánh tám mô hình với mô hình đối chứng dự đoán hằng số (dummy). Mô hình đối chứng không sử dụng đặc trưng của từng quan sát. Trong mỗi cặp thanh, cả hai kết quả đều được tính trên tập xác thực.

![Kết quả trên validation của mô hình đã chọn và mô hình dummy theo từng bài toán có đối chứng](hinh/so_voi_dummy.png){#hinh-so-dummy rong=16}

### Dự đoán xác suất hủy đơn

@hinh-ma-tran-nhi-phan cho biết số trường hợp đúng và sai khi áp dụng ngưỡng 0,5. Hai ma trận phía trên dùng cùng danh sách đơn đặt phòng. Ma trận phía dưới dùng danh sách đánh giá của khách. Phần trăm trong từng ô tính theo tổng của hàng nhãn thật.

![Ma trận nhầm lẫn trên validation của ba mô hình nhị phân ở ngưỡng 0,5](hinh/ma_tran_nhi_phan.png){#hinh-ma-tran-nhi-phan rong=16}

Ở ma trận trên bên trái, Random Forest nhận diện đúng 2.754 trong 3.600 đơn hủy và bỏ sót 846 đơn. Đọc theo cột Hủy, có 4.236 đơn bị đánh dấu, trong đó 1.482 đơn thực tế không hủy. Như vậy, nhân viên kiểm tra toàn bộ danh sách này sẽ gặp cả những khách vẫn đến. Tỷ lệ 76,5% ở ô dưới bên phải là recall, còn precision phải tính trên toàn cột.

@bang-nhi-phan đối chiếu hai cách đánh dấu đơn hủy và kết quả nhận diện đánh giá khẩn. Ba dòng đầu phụ thuộc ngưỡng. ROC-AUC và PR-AUC đánh giá thứ tự xếp hạng; Brier đo sai số bình phương trung bình của xác suất so với nhãn nhị phân.

Bảng: Chỉ số nhị phân trên validation trước khi áp dụng ngưỡng nghiệp vụ {#bang-nhi-phan cot=4,4,4,4}
| Chỉ số | Xác suất hủy | Cây luật rủi ro | Đánh giá khẩn |
|---|---|---|---|
| precision | 0,6501 | 0,6289 | 0,8365 |
| recall | 0,7650 | 0,5022 | 0,7092 |
| F1 | 0,7029 | 0,5585 | 0,7676 |
| ROC-AUC | 0,8904 | 0,8032 | 0,9746 |
| PR-AUC | 0,7552 | 0,5670 | 0,8698 |
| Brier | 0,1253 | 0,1503 | 0,0414 |

Sau khi hiệu chỉnh theo quy trình ở @muc-rf-xac-suat, xác suất hủy trung bình trên tập validation giảm từ 0,3515 xuống 0,2750, bằng tỷ lệ hủy quan sát được khi làm tròn đến bốn chữ số thập phân. Sự trùng khớp ở mức trung bình chưa cho biết xác suất có sát tỷ lệ hủy trong từng nhóm nhỏ hay không.

Ứng dụng xếp đơn vào mức Thấp nếu xác suất đã hiệu chỉnh nhỏ hơn hoặc bằng ngưỡng dưới, xấp xỉ 0,2557; vào mức Cao nếu lớn hơn hoặc bằng ngưỡng trên, xấp xỉ 0,6538. Các đơn còn lại thuộc mức Trung bình. Trên validation, nhóm chọn hai ngưỡng để tỷ lệ hủy của nhóm Thấp không quá 7% và precision của nhóm Cao đạt ít nhất 80%. Vì vậy, 4.236 đơn ở cột Hủy không phải danh sách đơn mức Cao.

### Phân loại thời điểm hủy

@hinh-ma-tran-ba-lop đặt hai ma trận ba lớp cạnh nhau để đối chiếu cách đọc hàng và cột. Với thời điểm hủy, ma trận bên trái dùng xác suất thô theo @muc-rf-thoi-diem. Với cảm xúc, ma trận bên phải dùng xác suất do Softmax trả về.

![Ma trận nhầm lẫn trên validation của mô hình thời điểm hủy và mô hình cảm xúc](hinh/ma_tran_ba_lop.png){#hinh-ma-tran-ba-lop rong=16}

Trong 961 đơn hủy lớp Vừa, mô hình xếp đúng 526 đơn, xếp 340 đơn sang Sớm và 95 đơn sang Sát ngày. Theo chiều ngược lại, cột Vừa nhận thêm 152 đơn Sớm và 149 đơn Sát ngày. Hai chiều nhầm lẫn làm giảm lần lượt recall và precision của lớp Vừa như trong @bang-lop-thoi-diem.

Bảng: Kết quả theo thời điểm hủy trên các đơn hủy của tập validation {#bang-lop-thoi-diem cot=4,3,3,3,3}
| Lớp | Số đơn thật | precision | recall | F1 |
|---|---|---|---|---|
| Sớm | 1.923 | 0,7827 | 0,9028 | 0,8384 |
| Vừa | 961 | 0,6360 | 0,5473 | 0,5884 |
| Sát ngày | 716 | 0,7658 | 0,5936 | 0,6688 |

Sớm là lớp có recall cao nhất, với 1.736 đơn đúng. Trong khi đó, chỉ 425 trong 716 đơn Sát ngày được nhận diện đúng. Có 142 đơn Sát ngày bị dự đoán là Sớm. Nếu dựa hoàn toàn vào nhãn này để lập kế hoạch bán lại phòng, nhân viên có thể dự kiến thời gian tìm khách thay thế dài hơn thực tế.

### Xây dựng luật rủi ro hủy

Ở ma trận trên bên phải của @hinh-ma-tran-nhi-phan, cây luật nhận diện 1.808 đơn hủy, bỏ sót 1.792 đơn và báo sai 1.067 đơn. **F1 trên validation bằng 0,5585 khi tỷ lệ hủy của lá lớn hơn hoặc bằng 0,5 được tính là Hủy.** Lá số 30 có đúng 50% đơn train hủy và có 682 đơn validation đi tới lá này.

Trường hợp bằng ngưỡng có ảnh hưởng trực tiếp đến kết quả. Nếu lấy lớp đứng trước khi hai lớp bằng nhau như khi lấy nhãn trực tiếp từ cây, toàn bộ 682 đơn này sẽ nhận nhãn Không hủy. Khi đó, số đơn hủy nhận diện đúng giảm còn 1.457 và F1 validation là 0,5030. Nhóm dùng quy tắc tính từ xác suất ở @bang-nhi-phan để cả hai mô hình dự đoán hủy được chấm cùng cách. Trong ứng dụng, đề xuất hành động gắn với lá theo @muc-cay-luat, không phụ thuộc cách xử lý hòa khi chấm nhãn nhị phân.

### Dự báo số phòng có khách

@bang-sai-so-phong thống kê sai số trên 362 cặp khách sạn và đêm của validation. Mỗi cột ứng với một mô hình ở @muc-ridge. Các dòng trừ R² đều có đơn vị phòng.

Bảng: Sai số dự báo phòng trên validation theo khoảng cách đến đêm lưu trú {#bang-sai-so-phong cot=7,3,3,3}
| Chỉ số | 7 ngày | 14 ngày | 30 ngày |
|---|---|---|---|
| MAE | 7,5915 | 9,9171 | 14,3926 |
| RMSE | 9,9515 | 12,6103 | 18,3869 |
| Trung vị sai số tuyệt đối | 6,0402 | 8,4033 | 11,9662 |
| Sai số tuyệt đối lớn nhất | 42,6829 | 51,5486 | 67,8063 |
| Bias | −2,7107 | −3,2628 | −4,2917 |
| R² | 0,9550 | 0,9278 | 0,8464 |

Ở mốc 7 ngày, sai số tuyệt đối trung bình chưa đến 8 phòng, nhưng có trường hợp lệch hơn 42 phòng. Cả ba mốc đều có bias âm. Đối với quyết định nhận thêm đơn, sai lệch theo chiều này khiến số phòng trống dự kiến cao hơn số phòng thực sự còn trống.

Nhóm ghi nhận lần lượt 206, 205 và 192 trường hợp dự báo thiếu ở các mốc 7, 14 và 30 ngày. Chỉ xét những trường hợp thiếu tại từng mốc, phân vị 90% của phần thực tế vượt dự báo lần lượt là 18,7796; 23,6652 và 35,9356 phòng. Đây là các biên an toàn dùng khi tính số đơn có thể nhận thêm. Mốc 30 ngày có ít lần thiếu hơn mốc 7 ngày nhưng cần biên lớn hơn vì phân vị của lượng thiếu cao hơn.

### Nhận diện đánh giá khẩn

Trong 22.500 đánh giá validation có 3.016 đánh giá khẩn, chiếm 13,40%. Ở ngưỡng 0,5, Logistic phát hiện đúng 2.139 trường hợp, bỏ sót 877 và gắn cờ nhầm 418. Đây là kết quả ở ma trận phía dưới của @hinh-ma-tran-nhi-phan. Khi cần tìm được ít nhất 90% đánh giá khẩn trên validation, danh sách này còn thiếu nhiều trường hợp.

Theo @muc-logistic, nhóm lấy ngưỡng lớn nhất vẫn đạt yêu cầu recall trên validation. Ứng dụng gắn cờ khi xác suất khẩn lớn hơn hoặc bằng ngưỡng đó, xấp xỉ 0,2016. Khi ấy, recall đạt 0,9002, precision còn 0,6722 và 17,95% đánh giá validation được gắn cờ. Hạ ngưỡng giúp tìm thêm các đánh giá ít sao, đồng thời tăng khối lượng đọc vì trong danh sách có nhiều đánh giá không khẩn hơn. PR-AUC vẫn là 0,8698 vì thứ tự xếp hạng không đổi.

### Phân loại cảm xúc

@bang-lop-cam-xuc ghi kết quả của Softmax ở @muc-softmax. Trong tập validation, lớp Trung lập chiếm 13,48%. Nếu chỉ nhìn accuracy chung bằng 0,8255, người đọc khó nhận ra có bao nhiêu đánh giá được xếp vào lớp này nhưng thực tế thuộc lớp khác.

Bảng: Kết quả theo lớp cảm xúc trên tập validation {#bang-lop-cam-xuc cot=4,3,3,3,3}
| Lớp | Số mẫu thật | precision | recall | F1 |
|---|---|---|---|---|
| Tiêu cực | 3.016 | 0,7450 | 0,7964 | 0,7699 |
| Trung lập | 3.034 | 0,4332 | 0,6401 | 0,5167 |
| Tích cực | 16.450 | 0,9619 | 0,8650 | 0,9109 |

Trong ma trận bên phải của @hinh-ma-tran-ba-lop, mô hình nhận diện đúng 1.942 đánh giá Trung lập. Cột Trung lập còn có 562 đánh giá Tiêu cực và 1.979 đánh giá Tích cực. Riêng số đánh giá Tích cực bị xếp vào cột này đã lớn hơn số đánh giá Trung lập đúng. Theo chiều ngược lại, 511 đánh giá Trung lập bị xếp sang Tích cực. Vì hai chiều nhầm lẫn không cân nhau, đếm số nhãn dự đoán sẽ cho quy mô lớp Trung lập lớn hơn thực tế trên validation.

### Dự đoán số sao

Lasso ở @muc-lasso dự đoán số sao dưới dạng giá trị liên tục. Trên 22.500 đánh giá validation, MAE là 0,4805 sao, so với 0,9043 sao khi luôn lấy trung bình train. Trung vị sai số tuyệt đối là 0,4023 sao, RMSE là 0,6359 sao và R² đạt 0,7114.

Bias dương 0,0220 sao cho thấy dự đoán trung bình cao hơn số sao thật một lượng nhỏ. Tuy nhiên, sai số tuyệt đối lớn nhất lên tới 3,6590 sao. Vì vậy, mức lệch trung bình gần 0 không đủ để thay số sao khách đã chọn bằng giá trị dự đoán cho từng nhận xét.

## Phân tích và so sánh

### So với baseline

Cả tám mô hình đều tốt hơn dummy theo chỉ số chính tương ứng. Với xác suất hủy, dummy luôn báo Không hủy nên F1 lớp Hủy bằng 0. Với đánh giá khẩn, mọi nhận xét có cùng điểm dummy nên average precision bằng tỷ lệ khẩn trên validation. Ba mốc dự báo phòng có chung mốc đối chứng vì cùng dự báo một đại lượng cho cùng những đêm và cùng sử dụng giá trị trung bình trên tập train.

### Các cấu hình đã thử

@bang-pham-vi-thu tổng hợp 58 lần chạy mô hình chính trong các tệp JSON. Sau khi gộp một lần lặp của mô hình thời điểm hủy và hai lần lặp của mô hình đánh giá khẩn, còn 55 cấu hình khác nhau. Nhóm vẫn tính riêng các cấu hình khác tham số dù bằng điểm.

Bảng: Khoảng điểm validation của các cấu hình lưu trong tệp JSON {#bang-pham-vi-thu cot=4,2,2,2,6}
| Mô hình | Số cấu hình | Thấp nhất | Cao nhất | Điểm cần lưu ý |
|---|---|---|---|---|
| Xác suất hủy | 6 | 0,6633 | 0,7029 | Lá nhỏ hơn cho F1 train cao hơn |
| Thời điểm hủy | 9 | 0,6803 | 0,6985 | Hai giới hạn độ sâu cho cùng điểm |
| Cây luật rủi ro | 2 | 0,4681 | 0,5585 | Chỉ thay đổi độ sâu |
| Phòng, 7 ngày | 6 | 7,5915 | 8,2871 | MAE không giảm đều theo $\alpha$ |
| Phòng, 14 ngày | 6 | 9,9171 | 11,0918 | Cùng $\alpha$ với mốc gần nhất |
| Phòng, 30 ngày | 5 | 14,3926 | 16,2651 | Chọn $\alpha$ lớn nhất đã thử |
| Đánh giá khẩn | 7 | 0,7589 | 0,8698 | Chọn cấu hình không cân bằng lớp |
| Cảm xúc | 8 | 0,6746 | 0,7325 | Chọn cấu hình có cân bằng lớp |
| Số sao | 6 | 0,4805 | 0,5032 | Chưa tính các bản chỉ có nhật ký |

Trong @hinh-do-nhay, chấm cam là cấu hình được chọn. Trục điểm không bắt đầu từ 0, nên cần đọc số ghi cạnh chấm thay vì ước lượng chênh lệch bằng khoảng cách trên hình.

![Điểm validation theo cấu hình của bốn mô hình phân loại](hinh/do_nhay_cau_hinh.png){#hinh-do-nhay rong=16}

Với xác suất hủy, giảm số đơn tối thiểu mỗi lá từ 5 xuống 2 làm F1 train tăng từ 0,8778 lên 0,9608, nhưng F1 validation giảm từ 0,7029 xuống 0,6941. Với thời điểm hủy, không giới hạn độ sâu hoặc giới hạn ở 50 đều cho macro-F1 train 0,9786 và validation 0,6963. Giới hạn ở 12 cho macro-F1 train thấp hơn nhưng validation nhỉnh hơn, đạt 0,6985.

Khi giữ cùng $\alpha$ và learning rate của cấu hình được chọn, Logistic không cân bằng lớp cho PR-AUC validation 0,8698, so với 0,8674 khi cân bằng. Ở Softmax, chiều so sánh đảo lại: macro-F1 validation đạt 0,7325 khi cân bằng và 0,7280 khi không cân bằng. Hai kết quả gắn với hai cách tạo nhãn và hai chỉ số khác nhau, chưa đủ để dùng chung một quy tắc đặt trọng số cho mọi mô hình văn bản.

Với Decision Tree ở @muc-cay-luat, tăng độ sâu từ 3 lên 4 làm F1 validation tăng từ 0,4681 lên 0,5585. Chỉ có hai mức được thử. Với Lasso ở @muc-lasso, ngoài sáu cấu hình trong bảng còn năm cấu hình ngày 28/12/2026 chỉ có trong nhật ký. MAE validation lớn nhất của năm cấu hình này là 0,5420 sao. Ở cùng $\alpha$ bằng 0,000001 và learning rate bằng 0,1, lịch cố định với ngưỡng dừng 0,001 cho MAE 0,4805 sao, thấp hơn mức 0,4851 của lịch thích ứng với ngưỡng dừng 0,0001. Vì hai tham số thay đổi cùng lúc, chưa thể quy phần cải thiện cho riêng lịch học.

@hinh-alpha-ridge tách các lần chạy Ridge có learning rate bằng 0,01 thành đường liền. Hình thoi rỗng biểu diễn lần chạy với learning rate bằng 0,001; ngôi sao đánh dấu cấu hình được chọn ở mỗi mốc.

![MAE trên validation theo mức phạt của ba mô hình Ridge Regression](hinh/alpha_ridge.png){#hinh-alpha-ridge rong=16}

Trên các đường liền, MAE validation nhỏ nhất ở $\alpha$ bằng 0,03 cho mốc 7 và 14 ngày, bằng 0,1 cho mốc 30 ngày. Ở cả ba mốc, $\alpha$ bằng 0,0001 cho MAE train thấp hơn nhưng MAE validation cao hơn cấu hình được chọn. Đường nối chỉ giúp đối chiếu các điểm đã thử; chưa có kết quả cho mọi giá trị nằm giữa hai điểm.

### Chênh lệch giữa train và validation

Theo @bang-diem-chinh, F1 của mô hình xác suất hủy giảm 0,1749 từ train sang validation, trong khi cây luật chỉ giảm 0,0010. Cấu hình lá nhỏ của Random Forest cho thấy nguy cơ overfitting: khớp thêm nhiều đơn train nhưng lại nhận diện kém hơn theo F1 validation. Chênh lệch nhỏ ở cây luật cũng không đủ để chọn cây thay cho Random Forest, vì F1 của cây thấp hơn trên cả hai tập.

Macro-F1 giảm 0,0930 với thời điểm hủy và 0,0677 với cảm xúc. PR-AUC của đánh giá khẩn giảm 0,0334. Với số sao, MAE tăng 0,0226 sao. Các mức thay đổi này mô tả từng mô hình trên lần chia hiện tại. Nhóm không xếp hạng mức độ overfitting bằng cách so trực tiếp chênh lệch của các chỉ số khác nhau.

MAE validation thấp hơn MAE train lần lượt 0,5633; 0,2585 và 0,0028 phòng ở các mốc 7, 14 và 30 ngày. Hai tập bao phủ các giai đoạn khác nhau; validation chỉ kéo dài từ tháng 9 đến hết tháng 2. Không thể suy ra rằng những đêm ở giai đoạn tiếp theo cũng dễ dự báo hơn những đêm dùng để huấn luyện.

### So sánh ba mốc dự báo phòng

So với MAE của dummy trên validation, MAE giảm 81,22% ở mốc 7 ngày, 75,46% ở mốc 14 ngày và 64,39% ở mốc 30 ngày. Lợi thế so với dự đoán trung bình lớn nhất khi gần đêm lưu trú. Kết quả này cùng chiều với mức tương quan giữa lượng đặt trước và số phòng có khách ở phần khảo sát. Tuy nhiên, các hệ số tương quan tính trước khi loại đêm bất thường và không đo riêng đóng góp của từng đặc trưng vào dự báo.

Ở mốc xa nhất, cả MAE, RMSE và sai số tuyệt đối lớn nhất đều cao hơn hai mốc còn lại. Người quản lý có thể dùng dự báo xa để dự kiến nhu cầu rồi cập nhật khi gần ngày khách đến. Khi quyết định nhận thêm đơn, cần đọc cả bias và biên an toàn vì MAE không cho biết khách sạn có đang đánh giá quá cao số phòng trống hay không.

### So sánh hai cách đánh giá rủi ro hủy

Trên cùng 13.090 đơn validation ở ngưỡng 0,5, Random Forest phát hiện đúng nhiều hơn Decision Tree 946 đơn hủy, đồng thời báo sai nhiều hơn 415 đơn không hủy. Dù số báo sai lớn hơn, precision của Random Forest vẫn cao hơn vì số trường hợp đúng tăng nhiều hơn so với quy mô danh sách bị đánh dấu.

Hai mô hình còn khác nhau về đầu vào và mục đích sử dụng. Random Forest có thêm thông tin đại lý và lịch, còn Decision Tree giới hạn độ sâu để mỗi đề xuất gắn với một đường đi ngắn. So sánh trên đo kết quả của hai cấu hình hoàn chỉnh. Chưa thể tách riêng ảnh hưởng của số cây khỏi ảnh hưởng của số đặc trưng và các ràng buộc khi chia nút.

## Thảo luận {#muc-thao-luan}

### Mô hình hoạt động tốt đến mức nào

Theo @bang-diem-chinh, kết quả trên tập validation được đo bằng chỉ số riêng của từng bài toán, không có thước đo chung để xếp hạng giữa các bài. Ở nhóm hồi quy, dự báo số phòng tại mốc 7 ngày có MAE 7,5915 phòng và R² 0,9550 (mốc 14 ngày có MAE 9,9171 phòng và R² 0,9278; mốc 30 ngày có MAE 14,3926 phòng và R² 0,8464); dự đoán số sao có MAE 0,4805 sao và R² 0,7114. Ở nhóm phân loại nhị phân, mô hình xác suất hủy đạt F1 0,7029, cây luật rủi ro đạt F1 0,5585 và mô hình đánh giá khẩn đạt PR-AUC 0,8698. Ở nhóm phân loại ba lớp, macro-F1 của mô hình thời điểm hủy là 0,6985 và của mô hình cảm xúc là 0,7325. Các chỉ số này được đo trên tập validation đã dùng để chọn cấu hình, hiệu chỉnh và đặt ngưỡng.

### Ưu điểm và hạn chế

Về ưu điểm, mỗi mô hình đều có mốc đối chứng để so sánh, trừ cây luật rủi ro; chỉ số chính được chọn theo bài toán và có đơn vị rõ ràng. Phép biến đổi đặc trưng nằm trong pipeline lưu cùng mô hình; hệ thống đã hạn chế một số đường rò rỉ thông tin ở @muc-cac-buoc, dù việc tách theo thời gian chưa bao trùm mô hình xác suất hủy dùng cho bảng theo đêm. Hệ số của các mô hình tuyến tính và luật của cây có thể đọc trực tiếp; ba mô hình văn bản dùng chung một lần chia.

Về hạn chế, hai lớp Vừa và Trung lập có F1 thấp nhất trong từng bài toán ba lớp. Ma trận cho biết hướng nhầm, chưa cho biết nguyên nhân. Muốn lý giải các trường hợp này cần xem lại từng đơn và nội dung từng nhận xét. Tương tự, thay đổi ranh giới 7 và 30 ngày sẽ thay đổi phân bố nhãn thời điểm hủy, nhưng chưa có macro-F1 để so sánh các cách đặt ranh giới khác.

Nhóm dùng cùng tập validation để chọn cấu hình, hiệu chỉnh xác suất, chọn ngưỡng và tính biên an toàn rồi báo cáo kết quả. Các điểm số vì thế có thể lạc quan hơn khi áp dụng cho dữ liệu mới. Đặc biệt, các thống kê sau hiệu chỉnh không phải phép đánh giá độc lập vì chính các nhãn validation đã tham gia hiệu chỉnh. Cây luật thiếu baseline riêng, còn các cấu hình khác chỉ được đối chiếu trên một lần chia cố định.

Bảng theo đêm được chia theo thời gian, nhưng xác suất dùng để tính số hủy dự kiến đến từ mô hình học trên bảng đơn chia ngẫu nhiên theo nhóm. Vì vậy, việc tách theo thời gian chưa bao trùm toàn bộ quá trình tạo dự báo. Dữ liệu cũng chỉ gồm hai khách sạn, còn nguồn bộ đánh giá chưa được xác minh.

### Nguyên nhân của kết quả

Với mô hình thời điểm hủy, số ngày đặt trước chiếm hơn một nửa tổng độ quan trọng, với giá trị 0,5224. Đặc trưng này giới hạn trực tiếp khoảng thời gian có thể hủy: nếu khách đặt trước không quá 30 ngày thì không thể hủy trước ngày đến hơn 30 ngày. Trong 16.792 đơn hủy của tập train, trung vị số ngày đặt trước của lớp Sớm, Vừa và Sát ngày lần lượt là 130, 35 và 18 ngày. Phù hợp với các căn cứ đó, lớp Sớm đạt recall 0,9028 còn lớp Sát ngày đạt 0,5936.

Với các mô hình văn bản, từ “not” và “no” có hệ số dương lớn trong mô hình đánh giá khẩn, lần lượt 6,6099 và 5,5366, còn “great” có hệ số âm lớn nhất, −8,8042. Đóng góp của một từ vào điểm còn bằng hệ số nhân với giá trị TF-IDF của từ đó, nên tác động thực phụ thuộc độ hiếm của từ và độ dài đánh giá. Trong ví dụ ở @muc-minh-hoa, riêng “great” kéo điểm xuống nhiều hơn mức tăng của “noisy”, nên đánh giá vẫn có xác suất khẩn 0,00454830, dưới ngưỡng 0,20158450. Với mô hình cảm xúc, ngoài “average”, các từ dẫn đầu lớp Trung lập là từ nối và từ dè dặt như “however”, “but”, “probably” và “ok”, với hệ số nhỏ hơn. Những từ này cũng có thể xuất hiện trong lời khen hoặc lời chê; điều này có thể góp phần khiến lớp Trung lập khó nhận diện hơn hai lớp còn lại. Với mô hình số sao, cụm “not disappointed” kích hoạt cả từ “not” với hệ số −2,3307 lẫn cụm hai từ với hệ số 2,0255, nên phần dương của cụm bù lại phần âm của từ đơn.

Với ba mô hình Ridge Regression, số phòng đang giữ là tín hiệu mạnh nhất ở cả ba mốc. Tương quan Pearson giữa số phòng đang giữ và số phòng có khách là 0,974 ở mốc 7 ngày, 0,952 ở mốc 14 ngày và 0,898 ở mốc 30 ngày. Cùng chiều với mức tương quan giảm dần đó, MAE validation tăng từ 7,5915 lên 9,9171 rồi 14,3926 phòng. Ở mốc 30 ngày, giảm $\alpha$ từ 0,1 xuống 0,0001 làm MAE train giảm 1,17 phòng nhưng MAE validation tăng 1,87 phòng; đây là dấu hiệu overfitting, và Regularization L2 giúp hạn chế nó. Với mô hình xác suất hủy, giảm số dòng tối thiểu mỗi lá từ 5 xuống 2 làm F1 train tăng từ 0,8778 lên 0,9608 nhưng F1 validation giảm từ 0,7029 xuống 0,6941, cũng là dấu hiệu overfitting.

### Trường hợp tốt và chưa tốt

Ở nhóm mô hình nhị phân, mô hình xác suất hủy nhận diện đúng 2.754 trong 3.600 đơn hủy và bỏ sót 846 đơn; trong 4.236 đơn bị đánh dấu có 1.482 đơn thực tế không hủy. Ở ngưỡng đã lưu (xấp xỉ 0,2016), Logistic đạt recall 0,9002, precision 0,6722 và 17,95% đánh giá validation được gắn cờ.

Ở các mô hình ba lớp, lớp Sớm có recall 0,9028 và F1 0,8384, lớp Tích cực có precision 0,9619 và F1 0,9109. Ngược lại, lớp Vừa có F1 0,5884; lớp Sát ngày chỉ nhận diện đúng 425 trong 716 đơn và có 142 đơn bị dự đoán là Sớm. Lớp Trung lập có F1 0,5167; cột Trung lập nhận 562 đánh giá Tiêu cực và 1.979 đánh giá Tích cực, còn 511 đánh giá Trung lập bị xếp sang Tích cực. Với cây luật rủi ro, lá 24 có 647 trong 662 đơn train bị hủy và là lá duy nhất ở mức Cao; lá 30 có tỷ lệ hủy đúng 50% trên train nên hòa giữa hai nhãn.

Ở nhóm hồi quy, dự báo phòng tại mốc 7 ngày có MAE 7,5915 phòng và R² 0,9550. Mốc 30 ngày có MAE 14,3926 phòng, sai số tuyệt đối lớn nhất tới 67,8063 phòng và bias âm ở cả ba mốc. Mô hình số sao có sai số tuyệt đối lớn nhất 3,6590 sao, nên chưa thay được số sao khách đã chọn.

Ba ví dụ ở @muc-minh-hoa cho thấy những trường hợp chưa tốt cụ thể. Tại lá 30 của cây luật, nhãn lấy trực tiếp từ cây là không hủy dù một nửa số đơn trong lá đã hủy. Ở mô hình thời điểm hủy, nhãn theo xác suất thô là Vừa, trong khi khách đã hủy trước ngày đến 50 ngày thuộc lớp Sớm. Với cùng một nhận xét 3 sao, Softmax chọn Tích cực còn Lasso hiển thị 4,1 sao.

### Khả năng áp dụng thực tế

Với các đơn sắp đến ngày nhận phòng, nhân viên có thể xem mức rủi ro dựa trên xác suất hủy và kiểm tra các điều kiện dẫn đến nút lá tương ứng. Thứ tự ưu tiên liên hệ phụ thuộc vào số tiền có thể mất. Phép tính giả định khách sạn có thể bán lại phòng nếu khách hủy ở nhóm Sớm hoặc Vừa, còn tiền cọc Non Refund bù toàn bộ giá trị đơn. Vì vậy, đơn có xác suất hủy cao nhất chưa chắc được ưu tiên liên hệ trước. Các ma trận cũng chưa cho biết khách sạn thu hồi được bao nhiêu doanh thu nhờ liên hệ với khách.

Với kế hoạch phòng, dự báo thiếu có thể dẫn đến nhận quá số phòng còn bán được. Ứng dụng trừ cả dự báo lẫn biên an toàn khỏi sức chứa ước tính rồi làm tròn xuống và chặn ở 0. Khi dùng lô đơn còn hiệu lực hôm nay để dựng lại lượng đặt trước đây, các đơn đã hủy trong thời gian đó có thể vắng mặt. Số đơn có thể nhận thêm vì thế chỉ là gợi ý cần đối chiếu với tình trạng phòng thực tế.

Với phản hồi của khách, nhân viên có thể đọc danh sách khẩn trước rồi rà soát phần còn lại. Tỷ lệ gắn cờ 17,95% thuộc tập validation. Ứng dụng áp dụng ngưỡng cho từng tệp mới, nên số nhận xét cần đọc còn phụ thuộc vào phân bố điểm trong tệp. Mô hình cảm xúc giúp tổng hợp nhãn, nhưng tình trạng nhiều đánh giá Tích cực bị xếp thành Trung lập có thể làm sai lệch cách nhìn về chất lượng dịch vụ.

Trước khi dùng các ngưỡng và biên an toàn cho một cơ sở khác, cần đối chiếu trên dữ liệu độc lập của cơ sở đó, nhất là số đơn hủy bị bỏ sót, số lần dự báo thiếu và khối lượng phản hồi phải xử lý.
