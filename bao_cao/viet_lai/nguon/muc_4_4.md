## Kết quả thực nghiệm

### Kết quả tổng hợp

@bang-ket-qua trình bày chỉ số chính của năm task khi chọn cấu hình, tính bằng xác suất thô và ngưỡng 0,5 với bài toán hai lớp. MAE càng thấp càng tốt, các chỉ số còn lại càng cao càng tốt.

Bảng: Chỉ số chính của năm task trên tập train và tập validation {#bang-ket-qua cot=3.9,3.6,2.5,1.8,2.1,2.6}
| Task | Mô hình | Chỉ số chính | Train | Validation | Chỉ số phụ (validation) |
|---|---|---|---:|---:|---|
| 1. Có hủy không | Random Forest | F1 | 0,8598 | 0,7014 | Accuracy 0,8255 |
| 2. Thời điểm hủy | Random Forest | macro-F1 | 0,7915 | 0,6985 | Accuracy 0,7464 |
| 3. Số sao | Lasso Regression | MAE (sao) | 0,4579 | 0,4805 | R² 0,7114 |
| 4. Cảm xúc | Softmax Regression | macro-F1 | 0,7982 | 0,7393 | Accuracy 0,8286 |
| 5. Cần phản hồi gấp | Logistic Regression | PR-AUC | 0,8515 | 0,7847 | Accuracy 0,9619 |

Hai task về đơn đặt phòng có chênh lệch lớn hơn giữa tập train và tập validation: F1 của Task 1 (Có hủy không) giảm 0,1584 và macro-F1 của Task 2 (Thời điểm hủy) giảm 0,0930. Ở nhóm đánh giá, macro-F1 của Task 4 (Cảm xúc) giảm 0,0589, PR-AUC của Task 5 (Cần phản hồi gấp) giảm 0,0668 và MAE của Task 3 (Số sao) tăng 0,0226 sao.

Task 1, Task 2 và Task 5 có thêm bước hậu xử lý trước khi ứng dụng kết luận. @bang-diem-ung-dung so sánh điểm của ba task này theo hai cách tính ở mục 4.3.

Bảng: Điểm khi chọn cấu hình và điểm khi ứng dụng kết luận trên tập validation {#bang-diem-ung-dung cot=4.6,4.2,3.6,3.6}
| Task | Chỉ số | Khi chọn cấu hình | Khi ứng dụng kết luận |
|---|---|---:|---:|
| 1. Có hủy không | F1 | 0,7014 | 0,6701 |
| 1. Có hủy không | Precision / recall | 0,6625 / 0,7450 | 0,7332 / 0,6169 |
| 1. Có hủy không | Accuracy | 0,8255 | 0,8329 |
| 2. Thời điểm hủy | macro-F1 | 0,6985 | 0,6879 |
| 2. Thời điểm hủy | Accuracy | 0,7464 | 0,7464 |
| 5. Cần phản hồi gấp | F1 | 0,6472 | 0,6608 |
| 5. Cần phản hồi gấp | Precision / recall | 0,8078 / 0,5398 | 0,5219 / 0,9004 |
| 5. Cần phản hồi gấp | Accuracy | 0,9619 | 0,9402 |

### Nhóm bài toán về đơn đặt phòng

**Task 1 (Có hủy không).** Ở ngưỡng 0,5 trên xác suất thô, mô hình phát hiện 2.682 trong 3.600 đơn hủy và báo nhầm 1.366 trong 9.490 đơn không hủy (@hinh-ma-tran-nhi-phan, bên trái). ROC-AUC đạt 0,8923 và PR-AUC đạt 0,7660.

![Ma trận nhầm lẫn của Task 1 và Task 5 trên tập validation ở ngưỡng 0,5](hinh/ma_tran_nhi_phan.png){#hinh-ma-tran-nhi-phan rong=15}

Trọng số cân bằng lớp làm xác suất hủy thô trung bình tăng lên 0,3419, trong khi tỷ lệ hủy thật là 0,2750. Sau Sigmoid Calibration, xác suất trung bình trở về 0,2750 và Brier giảm từ 0,1222 xuống 0,1156. Xác suất thấp hơn cũng làm số đơn được kết luận có hủy ít đi: precision tăng, còn recall và F1 giảm.

Ứng dụng chia đơn thành ba nhóm rủi ro theo xác suất đã hiệu chỉnh. Hai ngưỡng 0,2648 và 0,6457 được chọn trên tập validation, sao cho tỷ lệ hủy của nhóm Thấp không quá 7% và của nhóm Cao ít nhất 80%. Theo @bang-nhom-rui-ro, nhóm Cao chỉ chiếm 15,7% số đơn nhưng chứa 45,8% số đơn hủy.

Bảng: Ba nhóm rủi ro trên tập validation {#bang-nhom-rui-ro cot=4.4,2.6,2.8,3,3.2}
| Nhóm rủi ro | Số đơn | Tỷ lệ số đơn | Tỷ lệ hủy thật | Phần đơn hủy chứa trong nhóm |
|---|---:|---:|---:|---:|
| Thấp (từ 0,2648 trở xuống) | 7.924 | 60,5% | 6,99% | 15,4% |
| Trung bình | 3.106 | 23,7% | 45,0% | 38,8% |
| Cao (từ 0,6457 trở lên) | 2.060 | 15,7% | 80,0% | 45,8% |

**Task 2 (Thời điểm hủy).** Mô hình được đánh giá trên 3.600 đơn đã hủy. Lớp Sớm được nhận diện tốt nhất, lớp Vừa kém nhất (@bang-thoi-diem). Có 340 trong 961 đơn Vừa bị xếp sang lớp Sớm (@hinh-ma-tran-ba-lop, bên trái).

Bảng: Kết quả theo lớp của Task 2 trên tập validation {#bang-thoi-diem cot=4,3,3,3,3}
| Lớp | Số đơn | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Sớm | 1.923 | 0,7827 | 0,9028 | 0,8384 |
| Vừa | 961 | 0,6360 | 0,5473 | 0,5884 |
| Sát ngày | 716 | 0,7658 | 0,5936 | 0,6688 |

![Ma trận nhầm lẫn của Task 2 và Task 4 trên tập validation](hinh/ma_tran_ba_lop.png){#hinh-ma-tran-ba-lop rong=15}

Sigmoid Calibration làm log loss giảm từ 0,6507 xuống 0,6157 và đưa xác suất trung bình của ba lớp về gần tỷ lệ thật. Khi lấy lớp có xác suất đã hiệu chỉnh lớn nhất, accuracy giữ nguyên, còn F1 của lớp Vừa và lớp Sát ngày giảm xuống 0,5697 và 0,6535.

**Kết quả ghép.** Khả năng hủy sát ngày của một đơn là tích của xác suất hủy (Task 1) và xác suất Sát ngày khi đã hủy (Task 2). Trên tập validation, giá trị trung bình là 0,0541, gần với tỷ lệ thật 0,0547. Nhóm 10% đơn có giá trị cao nhất chứa 42,5% số đơn hủy sát ngày. @bang-viec-nen-lam ghi số đơn ứng với từng việc nên làm.

Bảng: Việc nên làm với 13.090 đơn của tập validation {#bang-viec-nen-lam cot=6,7.5,2.5}
| Trường hợp | Việc nên làm | Số đơn |
|---|---|---:|
| Rủi ro Thấp | Không cần hành động | 7.924 |
| Rủi ro Trung bình | Gửi email hoặc SMS nhắc xác nhận | 3.106 |
| Rủi ro Cao, cọc `Non Refund` | Gọi điện xác nhận, chuẩn bị bán lại phòng | 141 |
| Rủi ro Cao, dự đoán Sát ngày | Đề nghị đặt cọc, gọi điện xác nhận trước ngày đến | 48 |
| Rủi ro Cao còn lại | Gọi điện xác nhận sớm, đề nghị đặt cọc | 1.871 |

### Nhóm bài toán về đánh giá của khách

**Task 3 (Số sao).** Mô hình đạt MAE 0,4805 sao, RMSE 0,6359 sao và R² 0,7114. Bias bằng 0,0220 sao, nghĩa là dự đoán gần như không lệch về một phía khi tính chung. Theo từng mức sao, dự đoán bị kéo về giữa thang: đánh giá 1 sao được chấm trung bình 1,89 sao, còn đánh giá 5 sao được chấm 4,61 sao (@bang-so-sao).

Bảng: Kết quả của Task 3 theo số sao thật trên tập validation {#bang-so-sao cot=5,2.2,2.2,2.2,2.2,2.2}
| Số sao thật | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Số đánh giá | 1.456 | 1.560 | 3.034 | 7.228 | 9.222 |
| Dự đoán trung bình (sao) | 1,89 | 2,51 | 3,27 | 4,17 | 4,61 |
| MAE (sao) | 0,8886 | 0,6590 | 0,5688 | 0,4360 | 0,3917 |

**Task 4 (Cảm xúc).** Mô hình đạt macro-F1 0,7393 và accuracy 0,8286. Lớp Tích cực có F1 cao nhất, lớp Trung lập thấp nhất (@bang-cam-xuc). Có 2.000 trong 16.450 đánh giá Tích cực bị xếp vào lớp Trung lập, làm precision của lớp này chỉ còn 0,4397 (@hinh-ma-tran-ba-lop, bên phải).

Bảng: Kết quả theo lớp của Task 4 trên tập validation {#bang-cam-xuc cot=4,3,3,3,3}
| Lớp | Số đánh giá | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Tiêu cực | 3.016 | 0,7532 | 0,8097 | 0,7804 |
| Trung lập | 3.034 | 0,4397 | 0,6546 | 0,5260 |
| Tích cực | 16.450 | 0,9644 | 0,8642 | 0,9115 |

**Task 5 (Cần phản hồi gấp).** Mô hình đạt PR-AUC 0,7847 và ROC-AUC 0,9789. Ở ngưỡng 0,5, mô hình chỉ phát hiện 786 trong 1.456 đánh giá khẩn (@hinh-ma-tran-nhi-phan, bên phải). Ứng dụng dùng ngưỡng 0,1366, được chọn trên tập validation để đạt recall ít nhất 90%.

Ở ngưỡng này, mô hình phát hiện 1.311 đánh giá khẩn, bỏ sót 145 và gắn cờ tổng cộng 2.512 đánh giá, bằng 11,16% tập validation. Trong 1.201 đánh giá bị gắn cờ nhầm, 761 là đánh giá 2 sao, 312 là 3 sao, 70 là 4 sao và 58 là 5 sao.

**Kết quả ghép.** Ứng dụng đối chiếu kết quả của ba task và báo mâu thuẫn ở 97 trong 22.500 đánh giá (0,43%). Trong đó, 75 đánh giá có cảm xúc Tiêu cực nhưng được chấm từ 3,5 sao trở lên, 22 đánh giá bị gắn cờ khẩn nhưng có cảm xúc Tích cực. Ở nhóm mâu thuẫn, MAE của số sao là 1,1340 so với 0,4776 ở phần còn lại, accuracy của cảm xúc là 0,3505 so với 0,8307. Nhóm có cảnh báo mâu thuẫn có sai số cao hơn, nhưng cảnh báo không bao quát phần lớn lỗi: 3.793 trong 3.856 đánh giá bị dự đoán sai cảm xúc nằm ngoài nhóm này.
