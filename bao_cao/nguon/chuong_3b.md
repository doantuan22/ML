## Triển khai từng mô hình {#muc-trien-khai}

Với một đơn đặt phòng, nhóm cần trả lời ba câu hỏi: khả năng khách hủy đơn là bao nhiêu, nếu hủy thì khách sẽ hủy vào lúc nào và nhân viên nên làm gì với đơn đó? Hai mô hình Random Forest ước lượng các xác suất dùng để tính tiền có thể mất. Một Decision Tree riêng cho biết đơn thuộc nhóm nào và gợi ý cách xử lý. Cả ba mô hình cùng nhận thông tin đặt phòng, nhưng mỗi mô hình chọn đặc trưng và sử dụng kết quả theo cách khác nhau.

### Dự đoán xác suất hủy đơn với Random Forest {#muc-rf-xac-suat}

#### Bài toán và dữ liệu vào

Nhóm dùng trạng thái hủy của từng đơn làm nhãn: 0 là không hủy, 1 là hủy. Trong 61.051 đơn train có 44.259 đơn không hủy (72,50%) và 16.792 đơn hủy (27,50%). Tập validation có 3.600 đơn hủy trong tổng số 13.090 đơn, cũng chiếm 27,50% khi làm tròn. Nhóm dùng F1 của lớp hủy trên tập validation để chọn cấu hình.

Khi chia dữ liệu, nhóm giữ các đơn trùng nhau trên 11 biến số cơ bản, 8 biến phân loại và quốc gia trong cùng một tập. Ngoài 20 biến này, mô hình xác suất hủy còn dùng bốn biến về lịch và một biến mã đại lý. Cách chọn này giữ lại 25 trong số 32 cột mà nhóm chuẩn bị cho quá trình huấn luyện.

Bảy cột còn lại gồm số lần thay đổi đơn, số ngày trong danh sách chờ, số chỗ đỗ xe yêu cầu, giá mỗi khách mỗi đêm, tổng tiền đơn, tổng số lần đặt trước đây và tỷ lệ hủy trong những lần đặt đó. Ba thông tin đầu có thể thay đổi sau khi đặt. Bốn thông tin sau là các đại lượng tính thêm từ giá, số khách, số đêm và lịch sử đặt phòng.

#### Tiền xử lý đặc trưng

Nhóm dùng scikit-learn để xác định các mức của biến phân loại trên tập train, sau đó dùng lại cùng cách mã hóa cho đơn mới. Các biến số giữ nguyên đơn vị, không cắt giá trị ngoại lệ hay chuẩn hóa. Chẳng hạn, `lead_time` là số ngày từ lúc đặt đến ngày đến dự kiến, còn `adr` là giá phòng trung bình mỗi đêm. @bang-dac-trung-rf-xac-suat cho thấy vì sao 25 cột ban đầu tạo ra 94 đặc trưng.

Bảng: Các nhóm đặc trưng của mô hình xác suất hủy {#bang-dac-trung-rf-xac-suat cot=3,1.5,1.5,10}
| Nhóm | Cột vào | Cột ra | Nội dung sau biến đổi |
|---|---:|---:|---|
| Số cơ bản | 11 | 11 | Số ngày đặt trước, giá mỗi đêm, số đêm, số khách, số yêu cầu đặc biệt, số lần đặt trước đây đã hủy và không hủy; các dấu hiệu có trẻ em, có đại lý, có công ty và khách quay lại |
| Lịch | 4 | 4 | Thứ của ngày đến và ngày đặt, tuần đến trong năm, số đêm cuối tuần |
| Quốc gia | 1 | 11 | 10 quốc gia phổ biến nhất và một nhóm chung cho các giá trị còn lại |
| Phân loại | 8 | 47 | Loại cọc (3), phân khúc (8), kênh phân phối (5), loại khách (4), khách sạn (2), tháng đến (12), chế độ ăn (4), loại phòng đặt (9) |
| Đại lý | 1 | 21 | 20 nhóm phổ biến nhất, kể cả nhóm không có đại lý, và một nhóm chung cho các giá trị còn lại |
| Tổng | 25 | 94 | |

Với quốc gia, nhóm đánh dấu các giá trị thiếu là chưa xác định trước khi dùng One-hot Encoding. Mười nước có cột riêng là Bỉ, Brazil, Đức, Tây Ban Nha, Pháp, Anh, Ireland, Ý, Hà Lan và Bồ Đào Nha. Quốc gia hoặc mã đại lý chưa gặp khi huấn luyện được xếp vào nhóm ít gặp của biến tương ứng. Với tám biến phân loại còn lại, một mức mới cho giá trị 0 ở mọi cột của riêng biến đó. Khi làm sạch dữ liệu, nhóm đã gộp chế độ ăn chưa xác định vào nhóm không kèm bữa ăn.

Ma trận train có 61.051 hàng và 94 cột, trong đó 1.146.967 phần tử khác 0, chiếm 19,99%. Bộ mã hóa lưu ma trận ở dạng thưa. Trước khi dựng cây hoặc đưa đơn qua cây, nhóm chuyển dữ liệu sang mảng đặc 64 bit để có thể sắp xếp và so sánh trực tiếp các giá trị theo cột.

#### Cấu trúc mô hình

Nhóm tự cài đặt Random Forest [9] và các cây thành phần bằng NumPy. @hinh-rf-xac-suat cho thấy hai bước nằm giữa kết quả của 100 cây và mức rủi ro hiển thị cho nhân viên.

![Từ thông tin đặt phòng đến mức rủi ro hủy đơn](hinh/rf_xac_suat_huy.png){#hinh-rf-xac-suat rong=16}

Ở bước Hard Voting, mỗi cây chọn lớp có tỷ trọng lớn nhất tại lá và xác suất thô là tỷ lệ cây chọn lớp hủy. Với 100 cây, tỷ lệ này chỉ thay đổi theo bước 0,01. Như vậy, 100 cây cho tối đa 101 giá trị khác nhau. Ứng dụng hiệu chỉnh tỷ lệ phiếu trước khi so sánh với hai ngưỡng phân mức rủi ro.

#### Quá trình học

Từ giá trị khởi tạo 42, nhóm sinh một dãy số ngẫu nhiên riêng cho mỗi cây để có thể dựng 100 cây song song. Mỗi lần Bootstrap lấy có hoàn lại 61.051 dòng từ tập train. Số dòng phân biệt trong từng mẫu chiếm từ 62,9% đến 63,5% số dòng train. Một đơn xuất hiện nhiều lần sẽ đóng góp nhiều lần vào thống kê của cây đó.

Nhóm tính lại trọng số lớp **trên từng mẫu Bootstrap**. Nếu mẫu có $m_c$ dòng thuộc lớp $c$, mỗi dòng của lớp đó có trọng số $61\,051/(2m_c)$. Như vậy, hai lớp đóng góp tổng trọng số bằng nhau ở nút gốc dù số đơn hủy ít hơn. Cây dùng trọng số để tính Gini và tỷ trọng lớp tại lá, nhưng dùng số dòng chưa nhân trọng số để kiểm tra kích thước nút và lá.

Cây phát triển theo chiều sâu, xét nhánh trái trước. Ở cấu hình được chọn, nhóm không giới hạn độ sâu. Một nút phải có ít nhất 2 dòng mới được xét chia và mỗi lá phải có ít nhất 5 dòng. Vì thế, nút có dưới 10 dòng không thể tạo hai nhánh hợp lệ. Cây cũng dừng nếu Gini không quá $10^{-12}$ hoặc không tìm được phép chia làm giảm Gini đủ lớn.

Tại mỗi nút còn có thể chia, cây rút ngẫu nhiên 31 trong 94 đặc trưng, không hoàn lại. Con số 31 là phần nguyên của $0{,}33\times94$. Với mỗi cột đã chọn, nhóm sắp xếp ổn định các dòng theo giá trị tăng dần, rồi cộng dồn trọng số từng lớp. Nhờ đó, tại mỗi vị trí cắt, nhóm biết ngay phân bố lớp bên trái và lấy tổng của nút trừ đi phần bên trái để có phân bố bên phải.

Cây chỉ xét các cặp giá trị liên tiếp khác nhau và chừa đủ 5 dòng mỗi bên. Ngưỡng là trung điểm của cặp giá trị, hoặc giá trị nhỏ hơn nếu sai số làm tròn khiến trung điểm không còn tách được hai bên. Đơn có giá trị bằng hoặc thấp hơn ngưỡng đi sang trái. Trên cùng một cột, nếu nhiều ngưỡng cùng cho mức giảm Gini lớn nhất, cây lấy ngưỡng nhỏ nhất. Khi so giữa các cột, cây chỉ đổi phương án nếu phần cải thiện thêm lớn hơn $10^{-12}$.

Để tính độ quan trọng của đặc trưng, nhóm nhân mức giảm Gini tại nút với tỷ số giữa tổng trọng số của nút và tổng trọng số ở gốc. Ngưỡng tối thiểu cho đại lượng này được đặt bằng 0. Nhóm cộng các đóng góp của từng đặc trưng, chuẩn hóa để tổng độ quan trọng trong mỗi cây bằng 1 rồi lấy trung bình trên 100 cây. Giả mã dựng cây và tổng hợp kết quả được trình bày ở @muc-thuat-toan.

#### Lựa chọn siêu tham số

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

#### Mô hình thu được

Mô hình có 909.566 nút và 454.833 lá. Mỗi cây có từ 8.855 đến 9.407 nút, trung bình 9.095,66 nút, và từ 4.428 đến 4.704 lá, trung bình 4.548,33 lá. Độ sâu thực tế từ 32 đến 51, trung bình 39,50. @bang-imp-rf-xac-suat xếp hạng các đặc trưng theo đóng góp vào mức giảm Gini trên tập train.

Bảng: Mười đặc trưng có độ quan trọng Gini cao nhất khi dự đoán xác suất hủy {#bang-imp-rf-xac-suat cot=2,10,4}
| Hạng | Đặc trưng | Độ quan trọng |
|---:|---|---:|
| 1 | Số ngày đặt trước | 0,1729 |
| 2 | Khách từ Bồ Đào Nha (PRT) | 0,1128 |
| 3 | Giá phòng trung bình mỗi đêm | 0,0832 |
| 4 | Số yêu cầu đặc biệt | 0,0702 |
| 5 | Tuần đến trong năm | 0,0580 |
| 6 | Phân khúc đại lý trực tuyến (Online TA) | 0,0377 |
| 7 | Tổng số đêm | 0,0364 |
| 8 | Đơn qua đại lý có mã 9 | 0,0335 |
| 9 | Thứ của ngày đặt | 0,0330 |
| 10 | Thứ của ngày đến | 0,0315 |

Số ngày đặt trước đứng đầu bảng. Điểm 0,1729 phản ánh mức đóng góp vào các phép chia, không cho biết đặt trước thêm một ngày làm xác suất hủy tăng hay giảm. Một biến có nhiều ngưỡng để thử có nhiều cơ hội được chọn, còn các biến tương quan có thể chia sẻ mức đóng góp. Vì vậy, nhóm không dùng thứ hạng này để kết luận về quan hệ nhân quả.

#### Hậu xử lý và cách dùng kết quả

Trên 13.090 đơn validation, tỷ lệ phiếu hủy trung bình là 0,3515, trong khi tỷ lệ hủy thực tế chỉ là 0,2750. Nhóm giữ nguyên 100 cây và dùng chính tập validation để học Sigmoid Calibration. Theo quy ước ở Chương 2, scikit-learn 1.10.0 chặn xác suất thô ở hai đầu để lấy logit hữu hạn rồi áp dụng hàm sigmoid với hai hệ số $a=-0{,}878662$ và $b=0{,}638465$. Sau hiệu chỉnh, xác suất hủy trung bình là 0,2750 khi làm tròn đến bốn chữ số thập phân.

Để xác định hai ngưỡng trên tập validation, nhóm xếp các đơn theo xác suất đã hiệu chỉnh và chỉ xét điểm cuối mỗi nhóm đồng xác suất. Như vậy, các đơn có cùng số phiếu hủy luôn được xếp cùng mức.

- **Thấp:** xét từ xác suất nhỏ đến lớn, lấy nhóm lớn nhất có tỷ lệ hủy cộng dồn không quá 7%. Ngưỡng trên của nhóm là 0,255667.
- **Cao:** xét từ xác suất lớn đến nhỏ, lấy nhóm lớn nhất có precision ít nhất 80%. Ngưỡng dưới của nhóm là 0,653759.

Đơn nằm đúng ngưỡng thuộc nhóm tương ứng. Các đơn nằm giữa hai ngưỡng thuộc mức Trung bình. @hinh-hieu-chinh thể hiện hai ngưỡng trên trục xác suất sau hiệu chỉnh, với các giá trị hiển thị đã làm tròn.

![Quan hệ giữa tỷ lệ phiếu hủy và xác suất sau Sigmoid Calibration](hinh/hieu_chinh.png){#hinh-hieu-chinh rong=14}

Đường màu xanh nằm dưới đường chéo tại cả hai tỷ lệ phiếu 0,70 và 0,80. Chẳng hạn, với 70 phiếu hủy, logit xấp xỉ 0,8473 và $az+b$ xấp xỉ $-0{,}1060$, nên xác suất sau hiệu chỉnh là 0,5265. Ngay cả với 80 phiếu hủy, xác suất này mới đạt 0,6410, vẫn dưới ngưỡng Cao. Mục tiêu 80% áp dụng cho tỷ lệ đơn thực sự hủy **trong cả nhóm Cao** trên validation, không phải tỷ lệ phiếu của từng đơn.

Ngoài việc phân mức rủi ro, ứng dụng dùng xác suất hủy đã hiệu chỉnh để tính doanh thu kỳ vọng và tiền có thể mất. Khi lập bảng theo đêm, nhóm cộng xác suất của các đơn còn giữ phòng và chưa đến tại từng mốc để tính số hủy dự kiến tại mốc $k$ ngày.

### Phân loại thời điểm hủy với Random Forest {#muc-rf-thoi-diem}

#### Bài toán và dữ liệu vào

Nếu khách hủy, khách sạn còn bao nhiêu ngày để bán lại phòng? Để trả lời câu hỏi này, nhóm chỉ dùng các đơn đã hủy khi huấn luyện và đánh giá. Số ngày từ lúc hủy đến ngày đến dự kiến dùng để tạo nhãn, không phải đặc trưng đầu vào. Khách không đến nhận phòng được xếp vào lớp Sát ngày. Với các đơn hủy còn lại, nhóm áp dụng ba khoảng thời gian sau:

- **Sớm:** trên 30 ngày trước ngày đến.
- **Vừa:** từ 8 đến 30 ngày trước ngày đến.
- **Sát ngày:** không quá 7 ngày trước ngày đến.

Trong 16.792 đơn hủy trên tập train, có 8.985 đơn hủy Sớm (53,51%), 4.493 đơn hủy Vừa (26,76%) và 3.314 đơn hủy Sát ngày (19,74%). Trên 3.600 đơn hủy của tập validation, số đơn tương ứng là 1.923, 961 và 716. Nhóm dùng macro-F1 để mỗi lớp có cùng trọng số khi so sánh các cấu hình.

#### Tiền xử lý đặc trưng

Mô hình chỉ dùng 20 biến cơ bản trong @bang-dac-trung-rf-xac-suat, không thêm nhóm lịch và mã đại lý. Sau biến đổi, 11 cột số, 11 cột quốc gia và 47 cột phân loại tạo thành 69 đặc trưng. Vì nhóm xác định các quốc gia phổ biến trên riêng tập đơn hủy, Thụy Sĩ và Hoa Kỳ có cột riêng thay cho Bỉ và Hà Lan. Ma trận train có 16.792 hàng, với 243.963 phần tử khác 0 (21,06%) trước khi chuyển sang mảng đặc.

#### Cấu trúc mô hình và quá trình học

Nhóm dùng cùng cách khởi tạo và tìm ngưỡng chia theo Gini như ở @muc-rf-xac-suat. Mỗi cây lấy mẫu Bootstrap gồm 16.792 dòng và tính trọng số cho từng lớp theo số dòng của lớp đó trong mẫu. Với ba lớp, trọng số mỗi dòng thuộc lớp $c$ là $16\,792/(3m_c)$. Mỗi nút thử 22 trong 69 cột, là phần nguyên của $0{,}33\times69$. Cấu hình được chọn giới hạn độ sâu ở 12 và yêu cầu mỗi lá có ít nhất 2 dòng.

Với Soft Voting, nhóm lấy trung bình phân bố xác suất tại lá của 100 cây, nên mỗi cây có thể đóng góp cho cả ba lớp. Mô hình lưu các lớp theo thứ tự Sát ngày, Sớm, Vừa. Khi hiển thị theo thứ tự Sớm, Vừa, Sát ngày, ứng dụng tra cột theo tên lớp. @hinh-rf-thoi-diem chỉ ra cách sử dụng ba xác suất sau khi tổng hợp.

![Hai cách dùng kết quả của mô hình thời điểm hủy](hinh/rf_thoi_diem_huy.png){#hinh-rf-thoi-diem rong=16}

Tại điểm rẽ trên sơ đồ, ứng dụng đã có đủ thông tin để chọn nhãn: lớp có xác suất thô lớn nhất. Nhánh tính tiền còn phải hiệu chỉnh cả ba xác suất rồi lấy xác suất Sát ngày. Do đó, nếu thứ tự các lớp thay đổi sau hiệu chỉnh, nhãn dự đoán vẫn giữ nguyên.

#### Lựa chọn siêu tham số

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

#### Mô hình thu được

Cả 100 cây đều đạt độ sâu 12. Mỗi cây có từ 887 đến 1.681 nút, trung bình 1.315,56 nút, và từ 444 đến 841 lá, trung bình 658,28 lá. @bang-imp-rf-thoi-diem cho thấy mức đóng góp của số ngày đặt trước khác rõ rệt so với các đặc trưng còn lại.

Bảng: Mười đặc trưng có độ quan trọng Gini cao nhất khi phân loại thời điểm hủy {#bang-imp-rf-thoi-diem cot=2,10,4}
| Hạng | Đặc trưng | Độ quan trọng |
|---:|---|---:|
| 1 | Số ngày đặt trước | 0,5224 |
| 2 | Giá phòng trung bình mỗi đêm | 0,0684 |
| 3 | Tổng số đêm | 0,0562 |
| 4 | Kênh đại lý du lịch hoặc đơn vị tổ chức tour | 0,0280 |
| 5 | Số yêu cầu đặc biệt | 0,0245 |
| 6 | Phân khúc đại lý trực tuyến (Online TA) | 0,0235 |
| 7 | Có đại lý | 0,0192 |
| 8 | Tổng số khách | 0,0188 |
| 9 | Khách lẻ đi cùng nhóm (Transient-Party) | 0,0125 |
| 10 | Khách sạn thành phố (City Hotel) | 0,0121 |

Số ngày đặt trước chiếm hơn một nửa tổng độ quan trọng. Đặc trưng này giới hạn trực tiếp khoảng thời gian có thể hủy: nếu khách đặt trước không quá 30 ngày thì không thể hủy trước ngày đến hơn 30 ngày. Vì vậy, ngay cả khi chưa biết khách có hủy hay không, nhóm đã có thể loại trừ lớp Sớm trong trường hợp này.

@bang-so-sanh-rf đối chiếu hai mô hình sau huấn luyện. Cùng có 100 cây và cùng cân bằng lớp trên từng mẫu Bootstrap, hai mô hình khác nhau cả về số nút lẫn ý nghĩa của xác suất đầu ra.

Bảng: Đặc điểm của hai mô hình Random Forest {#bang-so-sanh-rf cot=4,6,6}
| Tiêu chí | Xác suất hủy | Thời điểm hủy |
|---|---|---|
| Tập train | 61.051 đơn, 2 lớp | 16.792 đơn hủy, 3 lớp |
| Số cột thử tại mỗi nút | 31 trong 94 | 22 trong 69 |
| Tổng hợp | Hard Voting | Soft Voting |
| Độ sâu | Không giới hạn, thực tế 32–51 | Giới hạn ở 12, thực tế 12 |
| Số dòng tối thiểu mỗi lá | 5 | 2 |
| Tổng số nút | 909.566 | 131.556 |
| Tổng số lá | 454.833 | 65.828 |
| Sau hiệu chỉnh | Xác suất hủy dùng để phân mức rủi ro | Xác suất hủy Sát ngày nếu đơn bị hủy, dùng để tính tiền |

#### Hậu xử lý và cách dùng kết quả

Nhóm giữ nguyên các cây và học riêng một cặp hệ số Sigmoid Calibration cho mỗi lớp so với hai lớp còn lại. Vì ba kết quả riêng rẽ có thể không cộng thành 1, nhóm chia mỗi kết quả cho tổng của cả ba. @bang-hieu-chinh-thoi-diem so sánh xác suất trung bình trước và sau bước này với tỷ lệ quan sát được trên 3.600 đơn hủy dùng để hiệu chỉnh.

Bảng: Hệ số hiệu chỉnh và xác suất trung bình trên tập validation theo thời điểm hủy {#bang-hieu-chinh-thoi-diem cot=3,2.5,2.5,2.5,2.5,3}
| Lớp | a | b | Trước | Sau | Tỷ lệ thực tế |
|---|---:|---:|---:|---:|---:|
| Sớm | −1,2713 | −0,6084 | 0,4435 | 0,5257 | 0,5342 |
| Vừa | −1,3390 | −0,0162 | 0,2999 | 0,2701 | 0,2669 |
| Sát ngày | −1,2657 | 0,2778 | 0,2566 | 0,2041 | 0,1989 |

Ở lớp Sát ngày, xác suất trung bình giảm từ 0,2566 xuống 0,2041, gần hơn với tỷ lệ thực tế 0,1989. Tuy nhiên, đây là xác suất **với điều kiện đơn bị hủy**. Để ước lượng khả năng một đơn bất kỳ bị hủy sát ngày, ứng dụng nhân xác suất có điều kiện này, ký hiệu $q'$, với xác suất hủy đã hiệu chỉnh $p'$ của mô hình trước.

Gọi $V$ là giá phòng trung bình mỗi đêm nhân với số đêm. Với đơn không thuộc diện cọc không hoàn lại, doanh thu kỳ vọng từ đơn là $(1-p')V$, còn tiền có thể mất là $p'q'V$. Chỉ đại lượng thứ hai dùng kết quả của mô hình thời điểm hủy, vì nhóm giả định phòng hủy Sớm hoặc Vừa có thể bán lại. Với đơn có cọc không hoàn lại, nhóm giả định tiền cọc bằng toàn bộ giá trị đơn nên doanh thu kỳ vọng bằng $V$ và tiền có thể mất bằng 0.

Ứng dụng xếp đơn theo tiền có thể mất từ cao xuống thấp để nhân viên ưu tiên xử lý. Đây là giá trị ước tính theo các giả định trên, không phải khoản lỗ đã xảy ra. Ví dụ ở @muc-minh-hoa cho thấy cách tính trên một đơn mà lớp có xác suất lớn nhất thay đổi sau hiệu chỉnh.

### Xây dựng luật rủi ro hủy với Decision Tree {#muc-cay-luat}

#### Bài toán và dữ liệu vào

Hai mô hình Random Forest cho biết đơn nào cần ưu tiên, nhưng nhân viên còn cần biết nên xác nhận với khách hay liên hệ đại lý. Nhóm dùng một Decision Tree có độ sâu nhỏ để gom các đơn có cùng điều kiện vào một lá và gắn một hành động cho cả nhóm. Cây học từ nhãn hủy của 61.051 đơn train và được đánh giá trên 13.090 đơn validation như mô hình xác suất hủy. Các hành động do nhóm quy định sau khi dựng cây.

#### Tiền xử lý đặc trưng

Cây luật dùng 20 cột cơ bản như mô hình thời điểm hủy. Tuy nhiên, do tập train gồm cả đơn không hủy nên mười quốc gia có cột riêng giống với mô hình xác suất hủy. Sau mã hóa, ma trận 61.051 hàng và 69 cột có 887.185 phần tử khác 0 (21,06%). Nhóm chuyển ma trận này sang mảng đặc trước khi dựng cây.

#### Cấu trúc mô hình và quá trình học

Nhóm dùng CART [8] với hai nhánh ở mỗi phép chia. Khác với từng cây trong Random Forest, cây luật dùng toàn bộ tập train một lần, xét cả 69 cột theo thứ tự cố định và cho mỗi đơn trọng số 1. Vì vậy, tỷ trọng lớp hủy tại lá chính là tỷ lệ đơn hủy quan sát được trong nhóm đó trên tập train. Mỗi lá phải có ít nhất 200 đơn, nên chỉ những nút có từ 400 đơn trở lên mới có thể chia tiếp.

**Phép chia đầu tiên.** Tại nút gốc, có 44.259 đơn không hủy và 16.792 đơn hủy. Thay các số đếm này vào công thức Gini ở Chương 2, nhóm thu được:

$$I_0=1-\left(\frac{44\,259}{61\,051}\right)^2-\left(\frac{16\,792}{61\,051}\right)^2\approx0{,}398793852$$

Trong 7.767 ngưỡng hợp lệ trên 69 cột, ngưỡng làm giảm Gini nhiều nhất là 14,5 ngày đặt trước. Vì số ngày là số nguyên, nút 1 nhận các đơn đặt trước không quá 14 ngày và nút 2 nhận các đơn đặt trước từ 15 ngày. Hai nhánh có phân bố như sau:

- Nút 1 có 17.021 đơn, gồm 15.085 đơn không hủy và 1.936 đơn hủy. Tỷ lệ hủy là 11,3742%, Gini xấp xỉ 0,201609280.
- Nút 2 có 44.030 đơn, gồm 29.174 đơn không hủy và 14.856 đơn hủy. Tỷ lệ hủy là 33,7406%, Gini xấp xỉ 0,447126586.

Nhóm lấy trung bình Gini của hai nhánh theo số đơn, rồi trừ kết quả này khỏi Gini ở gốc. Các phép tính dùng số chưa làm tròn.

$$\bar I=\frac{17\,021 I_1+44\,030 I_2}{61\,051}\approx0{,}378676437$$

$$\Delta I\approx0{,}398793852-0{,}378676437=0{,}020117415$$

Riêng nhánh đặt trước từ 15 ngày có Gini cao hơn ở gốc. Phép chia vẫn có ích vì Gini giảm ở nhánh còn lại đủ để kéo trung bình của cả hai nhánh xuống. Cây tiếp tục xét nhánh trái trước và dừng khi đạt giới hạn độ sâu hoặc không còn phép chia hợp lệ làm giảm Gini.

#### Lựa chọn siêu tham số

Nhóm chỉ thay đổi độ sâu tối đa giữa hai lần thử, giữ yêu cầu ít nhất 200 đơn mỗi lá. Trong @bang-cau-hinh-cay-luat, nhóm tính F1, precision và recall cho lớp hủy theo quy tắc: **tỷ lệ hủy trên tập train của lá từ 0,5 trở lên thì dự đoán hủy**. Vì vậy, ở cây sâu 4, các đơn rơi vào lá 30 với tỷ lệ đúng 50% được tính là dự đoán hủy.

Bảng: Kết quả của cây luật khi tính cả lá có tỷ lệ hủy đúng 50% vào lớp hủy {#bang-cau-hinh-cay-luat cot=3,2.5,3.5,3.5,3.5}
| Độ sâu tối đa | F1 train | F1 validation | precision validation | recall validation |
|---|---:|---:|---:|---:|
| 4 | 0,5595 | **0,5585** | 0,6289 | 0,5022 |
| 3 | 0,4692 | 0,4681 | 0,6227 | 0,3750 |

Khi tăng độ sâu từ 3 lên 4, recall validation tăng từ 0,3750 lên 0,5022, còn precision tăng từ 0,6227 lên 0,6289. Nhóm chọn độ sâu 4 vì F1 validation cao hơn trong hai lần thử. Ở độ sâu này, F1 train và validation chênh nhau 0,0010.

#### Mô hình thu được

Cây có 31 nút, gồm 15 nút chia và 16 lá. Chỉ 9 trong 69 đặc trưng xuất hiện trong các phép chia. @hinh-cay-luat cho thấy sau khi chia theo số ngày đặt trước, hai nhánh tiếp tục phân nhóm đơn theo những điều kiện khác nhau.

Với đơn đặt trước không quá 14 ngày, cây tiếp tục chia theo mốc 7 ngày. Với đơn đặt trước từ 15 ngày, điều kiện tiếp theo là đơn có thuộc phân khúc đại lý trực tuyến hay không. Trên nhánh này, cả lá có tỷ lệ hủy thấp nhất và lá có tỷ lệ hủy cao nhất đều nằm ngoài phân khúc đại lý trực tuyến. Muốn phân biệt hai lá, cần xét thêm quốc gia và điều kiện ở tầng cuối.

![Cấu trúc cây luật rủi ro hủy và tỷ lệ hủy tại 16 lá trên tập train](hinh/cay_luat.png){#hinh-cay-luat rong=14.5}

Xét trên toàn cây, dấu hiệu khách từ Bồ Đào Nha có độ quan trọng lớn nhất dù không phải điều kiện ở gốc. @bang-imp-cay-luat liệt kê mức đóng góp cộng dồn qua tất cả các nút sử dụng cùng đặc trưng.

Bảng: Chín đặc trưng được dùng để chia nút trong cây luật {#bang-imp-cay-luat cot=11,5}
| Đặc trưng | Độ quan trọng |
|---|---:|
| Khách từ Bồ Đào Nha (PRT) | 0,2708 |
| Số yêu cầu đặc biệt | 0,2299 |
| Số ngày đặt trước | 0,2186 |
| Phân khúc đại lý trực tuyến (Online TA) | 0,1675 |
| Cọc không hoàn lại (Non Refund) | 0,0642 |
| Khách lẻ độc lập (Transient) | 0,0301 |
| Phân khúc đặt trực tiếp (Direct) | 0,0148 |
| Số lần đặt trước đây không hủy | 0,0029 |
| Không kèm bữa ăn (SC) | 0,0011 |

#### Hậu xử lý và cách dùng kết quả

Tại mỗi lá, nhóm thống kê số đơn, tỷ lệ hủy, tỷ lệ hủy Sát ngày, tỷ lệ đơn đi theo nhóm, tỷ lệ đơn không đặt cọc (No Deposit) và trung vị số ngày đặt trước trên tập train. Đơn đi theo nhóm bao gồm khách đoàn, khách lẻ đi cùng nhóm hoặc đơn thuộc phân khúc đoàn. Nhóm so sánh trực tiếp tỷ lệ hủy của lá với hai mốc 7% và 80%, thay vì dùng hai ngưỡng xác suất của Random Forest.

- **Cao:** tỷ lệ hủy từ 80% trở lên. Nếu ít nhất một nửa số đơn đi theo nhóm, nhân viên liên hệ trưởng đoàn hoặc đại lý để xác nhận danh sách. Nếu điều kiện này không thỏa và ít nhất một nửa số đơn không đặt cọc, ứng dụng đề nghị yêu cầu đặt cọc. Các trường hợp còn lại ở mức Cao được gợi ý gọi điện xác nhận.
- **Trung bình:** tỷ lệ hủy trên 7% và dưới 80%. Nhân viên gửi email hoặc SMS nhắc xác nhận.
- **Thấp:** tỷ lệ hủy không quá 7%. Nhân viên không cần hành động.

@bang-16-la sắp các lá theo tỷ lệ hủy giảm dần. Khoảng ngày ở đầu mỗi dòng là số ngày đặt trước. Trong bảng, “yêu cầu” là yêu cầu đặc biệt, “đại lý trực tuyến” và “trực tiếp” chỉ phân khúc đặt phòng. “Khác Bồ Đào Nha” bao gồm cả trường hợp chưa xác định quốc gia. Cột cuối ghi ngắn gọn hành động đầu tiên thỏa điều kiện.

Bảng: Điều kiện, tỷ lệ hủy và hành động tại 16 lá trên 61.051 đơn train {#bang-16-la cot=1,6.7,1.8,1.8,2,2.7}
| Lá | Điều kiện từ gốc đến lá | Số đơn | Tỷ lệ hủy | Rủi ro | Hành động |
|---:|---|---:|---:|---|---|
| 24 | Từ 15 ngày; không qua đại lý trực tuyến; Bồ Đào Nha; cọc không hoàn lại | 662 | 97,73% | Cao | Liên hệ trưởng đoàn hoặc đại lý |
| 28 | Từ 15 ngày; đại lý trực tuyến; không có yêu cầu; khách lẻ độc lập | 9.505 | 64,88% | Trung bình | Nhắc xác nhận |
| 30 | Từ 15 ngày; đại lý trực tuyến; có yêu cầu; Bồ Đào Nha | 3.304 | 50,00% | Trung bình | Nhắc xác nhận |
| 14 | 8–14 ngày; không có yêu cầu; đại lý trực tuyến | 846 | 41,37% | Trung bình | Nhắc xác nhận |
| 23 | Từ 15 ngày; không qua đại lý trực tuyến; Bồ Đào Nha; không thuộc diện cọc không hoàn lại | 5.240 | 40,00% | Trung bình | Nhắc xác nhận |
| 29 | Từ 15 ngày; đại lý trực tuyến; có yêu cầu; khác Bồ Đào Nha | 14.531 | 25,30% | Trung bình | Nhắc xác nhận |
| 16 | 8–14 ngày; có yêu cầu; không kèm bữa ăn | 332 | 24,10% | Trung bình | Nhắc xác nhận |
| 27 | Từ 15 ngày; đại lý trực tuyến; không có yêu cầu; không phải khách lẻ độc lập | 579 | 23,83% | Trung bình | Nhắc xác nhận |
| 13 | 8–14 ngày; không có yêu cầu; không qua đại lý trực tuyến | 1.202 | 16,31% | Trung bình | Nhắc xác nhận |
| 22 | Từ 15 ngày; không qua đại lý trực tuyến; khác Bồ Đào Nha; đặt trực tiếp | 2.672 | 15,87% | Trung bình | Nhắc xác nhận |
| 15 | 8–14 ngày; có yêu cầu; có kèm bữa ăn | 1.997 | 13,47% | Trung bình | Nhắc xác nhận |
| 9 | Tối đa 7 ngày; Bồ Đào Nha; chưa có lần đặt nào không hủy trước đây | 5.173 | 12,68% | Trung bình | Nhắc xác nhận |
| 8 | 5–7 ngày; khác Bồ Đào Nha | 1.557 | 9,96% | Trung bình | Nhắc xác nhận |
| 7 | Tối đa 4 ngày; khác Bồ Đào Nha | 4.542 | 3,96% | Thấp | Không cần hành động |
| 10 | Tối đa 7 ngày; Bồ Đào Nha; từng đặt và không hủy | 1.372 | 3,64% | Thấp | Không cần hành động |
| 21 | Từ 15 ngày; không qua đại lý trực tuyến; khác Bồ Đào Nha; không đặt trực tiếp | 7.537 | 0,73% | Thấp | Không cần hành động |

Từ gốc qua các nút 2, 17 và 20 đến lá 24, có 647 trong 662 đơn train bị hủy. Đây là lá duy nhất ở mức Cao. Vì 71,30% số đơn tại đây đi theo nhóm, quy tắc đầu tiên được áp dụng: liên hệ trưởng đoàn hoặc đại lý xác nhận danh sách. Cũng đi qua nút 2 và 17 nhưng qua nút 19 đến lá 21, chỉ 55 trong 7.537 đơn bị hủy, nên nhân viên không cần hành động.

**Giới hạn khi diễn giải kết quả.** Lá 30 có 1.652 đơn hủy và 1.652 đơn không hủy trên tập train. Khi hai lớp bằng nhau, nếu lấy nhãn trực tiếp từ cây thì lớp đứng trước là không hủy. Với 682 đơn validation rơi vào lá này, cách xử lý trường hợp hòa làm F1 validation giảm từ 0,5585 theo quy tắc từ 50% trở lên ở @bang-cau-hinh-cay-luat xuống 0,5030. Cả hai cách tính đều không làm thay đổi gợi ý tại lá 30: mức Trung bình, nhắc xác nhận.

Trong 16 lá có 3 lá mức Thấp và 12 lá mức Trung bình. Riêng 12 lá mức Trung bình đã gồm 46.938 đơn, chiếm 76,88% tập train, cùng nhận một gợi ý dù tỷ lệ hủy khác nhau. Vì vậy, ứng dụng tra hành động theo lá, còn mức rủi ro hiển thị và thứ tự ưu tiên xử lý dựa trên kết quả của Random Forest. Kết quả đánh giá chi tiết trên tập train và tập validation được trình bày ở @muc-ket-qua.
