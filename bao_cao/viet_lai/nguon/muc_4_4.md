## Kết quả thực nghiệm

### Kết quả tổng hợp

Hệ thống gồm hai chức năng với năm task và bốn mô hình đã chốt: Random Forest (huấn luyện riêng cho Task 1 (Có hủy không) và Task 2 (Thời điểm hủy) với hai nhãn và hai cấu hình), Lasso Regression cho Task 3 (Số sao), Softmax Regression cho Task 4 (Cảm xúc) và Logistic Regression cho Task 5 (Cần phản hồi gấp). @bang-ket-qua tổng hợp chỉ số chính của năm task ở thời điểm chọn cấu hình, tức dùng xác suất thô và ngưỡng phân lớp nhị phân mặc định $0{,}5$. Với F1, macro-F1 và PR-AUC, giá trị cao hơn cho kết quả tốt hơn; với MAE, giá trị thấp hơn cho kết quả tốt hơn.

Bảng: Chỉ số chính của năm task trên tập train và tập validation {#bang-ket-qua cot=4.8,3.2,2.4,2.6,3.0}
| Task | Chỉ số chính | Train | Validation | Chỉ số phụ (validation) |
|---|---|---:|---:|---|
| Task 1. Có hủy không (Random Forest) | F1 | 0,8598 | 0,7014 | accuracy 0,8255 |
| Task 2. Thời điểm hủy (Random Forest) | macro-F1 | 0,7915 | 0,6985 | accuracy 0,7464 |
| Task 3. Số sao (Lasso Regression) | MAE (sao) | 0,4579 | 0,4805 | R² 0,7114 |
| Task 4. Cảm xúc (Softmax Regression) | macro-F1 | 0,7982 | 0,7393 | accuracy 0,8286 |
| Task 5. Cần phản hồi gấp (Logistic Regression) | PR-AUC | 0,8515 | 0,7847 | accuracy 0,9619 |

Trên các bài toán văn bản, mức chênh lệch giữa tập train và tập validation ở mức vừa phải (MAE của Task 3 tăng 0,0226 sao, macro-F1 của Task 4 giảm 0,0589 và PR-AUC của Task 5 giảm 0,0668). Ngược lại, hai task dự đoán hủy phòng bằng Random Forest giảm điểm rõ hơn từ train sang validation, cụ thể F1 giảm 0,1584 ở Task 1 và macro-F1 giảm 0,0930 ở Task 2.

### Nhóm bài toán về đơn đặt phòng

**Task 1 (Có hủy không) và Task 5 (Cần phản hồi gấp) ở ngưỡng $0{,}5$.** @bang-nhi-phan đối chiếu chi tiết các chỉ số phân loại nhị phân trên tập validation của Task 1 (13.090 đơn đặt phòng, gồm 3.600 đơn hủy và 9.490 đơn không hủy) và Task 5 (22.500 đánh giá, gồm 1.456 đánh giá khẩn và 21.044 đánh giá không khẩn) tại ngưỡng $0{,}5$ với xác suất thô. @hinh-ma-tran-nhi-phan thể hiện số lượng và tỷ lệ dự đoán đúng, nhầm theo từng lớp thực tế.

Bảng: Chỉ số của hai bài toán phân loại nhị phân trên tập validation ở ngưỡng $0{,}5$ {#bang-nhi-phan cot=5.0,5.5,5.5}
| Chỉ số | Task 1 (Có hủy không) | Task 5 (Cần phản hồi gấp) |
|---|---:|---:|
| Precision | 0,6625 | 0,8078 |
| Recall | 0,7450 | 0,5398 |
| F1 | 0,7014 | 0,6472 |
| Accuracy | 0,8255 | 0,9619 |
| ROC-AUC | 0,8923 | 0,9789 |
| PR-AUC | 0,7660 | 0,7847 |
| Brier | 0,1222 | 0,0269 |
| Log loss | 0,3786 | 0,0916 |

![Ma trận nhầm lẫn của Task 1 và Task 5 trên tập validation ở ngưỡng 0,5](hinh/ma_tran_nhi_phan.png){#hinh-ma-tran-nhi-phan rong=16}

Ở ngưỡng $0{,}5$ trên xác suất thô, Random Forest của Task 1 phát hiện đúng 2.682 trong 3.600 đơn hủy (recall 0,7450) và báo nhầm 1.366 trong 9.490 đơn không hủy. Do cấu hình sử dụng `class_weight` bằng `balanced`, xác suất hủy thô bị đẩy lên trung bình 0,3419 so với tỷ lệ hủy thực tế 0,2750. Sau khi áp dụng Sigmoid Calibration trên tập validation, xác suất hủy trung bình trở về 0,2750, giúp Brier giảm từ 0,1222 xuống 0,1156 và log loss giảm từ 0,3786 xuống 0,3605. Khi ứng dụng kết luận có hủy tại xác suất đã hiệu chỉnh từ $0{,}5$ trở lên, ma trận nhầm lẫn thu được 8.682 dự đoán đúng Không hủy, 808 báo nhầm, 1.379 bỏ sót và 2.221 phát hiện đúng Hủy; precision tăng lên 0,7332 và accuracy đạt 0,8329, trong khi recall giảm xuống 0,6169 và F1 đạt 0,6701.

**Phân nhóm rủi ro từ Task 1.** Dựa trên xác suất đã hiệu chỉnh, ứng dụng chia đơn đặt phòng thành ba nhóm rủi ro bằng hai ngưỡng chọn trên tập validation: $0{,}2648$ (tỷ lệ hủy của nhóm dưới ngưỡng không vượt quá 7%) và $0{,}6457$ (precision của nhóm từ ngưỡng này trở lên đạt ít nhất 80%). @bang-nhom-rui-ro tổng hợp phân bố ba nhóm trên tập validation; tỷ lệ hủy thực tế 6,99% ở nhóm Thấp và 80,0% ở nhóm Cao phản ánh kết quả trên chính tập validation đã dùng để hiệu chỉnh xác suất và chọn hai ngưỡng. Nhóm Cao chỉ chiếm 15,7% tổng số đơn nhưng tập trung 45,8% tổng số đơn hủy thực tế, nhóm Trung bình chứa 38,8% và nhóm Thấp chứa 15,4%.

Bảng: Kết quả chia nhóm rủi ro trên tập validation bằng xác suất đã hiệu chỉnh {#bang-nhom-rui-ro cot=4.0,3.2,4.2,4.6}
| Nhóm rủi ro | Số đơn | Tỷ lệ trong tập | Tỷ lệ hủy thực tế |
|---|---:|---:|---:|
| Thấp ($\le 0{,}2648$) | 7.924 | 60,5% | 6,99% |
| Trung bình | 3.106 | 23,7% | 45,0% |
| Cao ($\ge 0{,}6457$) | 2.060 | 15,7% | 80,0% |

**Task 2 (Thời điểm hủy).** Mô hình được chấm trên 3.600 đơn đã hủy của tập validation, gồm 1.923 đơn lớp Sớm, 961 đơn lớp Vừa và 716 đơn lớp Sát ngày. @bang-thoi-diem trình bày kết quả theo từng lớp khi chọn cấu hình (lấy nhãn từ xác suất thô, log loss 0,6507). Mô hình nhận diện tốt nhất lớp Sớm (F1 0,8384) và kém nhất lớp Vừa (F1 0,5884); trong ma trận bên trái của @hinh-ma-tran-ba-lop, có 340 trong 961 đơn lớp Vừa bị xếp nhầm sang lớp Sớm.

Bảng: Kết quả theo lớp của Task 2 trên tập validation với xác suất thô {#bang-thoi-diem cot=4.0,3.0,3.0,3.0,3.0}
| Lớp | Số đơn | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Sớm | 1.923 | 0,7827 | 0,9028 | 0,8384 |
| Vừa | 961 | 0,6360 | 0,5473 | 0,5884 |
| Sát ngày | 716 | 0,7658 | 0,5936 | 0,6688 |

![Ma trận nhầm lẫn của Task 2 và Task 4 trên tập validation](hinh/ma_tran_ba_lop.png){#hinh-ma-tran-ba-lop rong=16}

Tương tự Task 1, việc bật `class_weight` bằng `balanced` làm xác suất thô trung bình của Task 2 cho ba lớp Sớm, Vừa và Sát ngày bị lệch thành 0,4435, 0,2999 và 0,2566 so với tỷ lệ thật 0,5342, 0,2669 và 0,1989. Sigmoid Calibration trên tập validation điều chỉnh xác suất trung bình về 0,5257, 0,2701 và 0,2041, kéo log loss giảm từ 0,6507 xuống 0,6157. Khi ứng dụng lấy lớp có xác suất đã hiệu chỉnh cao nhất để kết luận, accuracy giữ ở mức 0,7464 nhưng macro-F1 giảm nhẹ từ 0,6985 xuống 0,6879 (F1 ba lớp lần lượt là 0,8404, 0,5697 và 0,6535).

**Kết quả ghép của chức năng Dự đoán hủy phòng.** Ứng dụng nhân xác suất hủy đã hiệu chỉnh từ Task 1 với xác suất Sát ngày có điều kiện đã hiệu chỉnh từ Task 2 để tính khả năng hủy sát ngày cho từng đơn. Trên 13.090 đơn của tập validation, giá trị khả năng hủy sát ngày trung bình là 0,0541, tiệm cận tỷ lệ hủy sát ngày thực tế 0,0547 (716 đơn), và nhóm 10% đơn có chỉ số cao nhất chứa 42,5% tổng số đơn hủy sát ngày. Dựa trên nhóm rủi ro, hình thức đặt cọc và thời điểm hủy dự đoán, quy tắc ghép phân loại 13.090 đơn validation thành năm mức việc nên làm: 7.924 đơn không cần hành động; 3.106 đơn gửi email hoặc SMS nhắc xác nhận; 1.871 đơn rủi ro Cao còn lại gọi điện xác nhận sớm và đề nghị đặt cọc; 141 đơn rủi ro Cao có cọc `Non Refund` gọi điện xác nhận và chuẩn bị bán lại phòng; 48 đơn rủi ro Cao dự đoán Sát ngày đề nghị đặt cọc và gọi điện xác nhận trước ngày đến.

### Nhóm bài toán về đánh giá của khách

**Task 3 (Số sao).** Trên 22.500 đánh giá của tập validation, mô hình Lasso Regression đạt MAE 0,4805 sao, RMSE 0,6359 sao, R² 0,7114, trung vị sai số 0,4023 sao, bias 0,0220 sao và sai số lớn nhất 3,6590 sao. Xét theo số sao thật từ 1 đến 5 sao, MAE lần lượt là 0,8886; 0,6590; 0,5688; 0,4360 và 0,3917 sao, còn trung bình dự đoán tương ứng là 1,89; 2,51; 3,27; 4,17 và 4,61 sao. Sai số giảm dần ở các đánh giá tích cực nhiều mẫu và lớn nhất ở đánh giá 1 sao do xu hướng kéo dự đoán về phía trung bình.

**Task 4 (Cảm xúc).** Softmax Regression đạt macro-F1 0,7393, accuracy 0,8286 và log loss 0,4230 trên tập validation (@bang-cam-xuc). Lớp Tích cực đạt F1 cao nhất (0,9115), còn lớp Trung lập đạt thấp nhất (0,5260). Theo ma trận bên phải của @hinh-ma-tran-ba-lop, có 2.000 trong 16.450 đánh giá Tích cực bị xếp vào lớp Trung lập, làm precision của lớp Trung lập giảm xuống 0,4397.

Bảng: Kết quả theo lớp của Task 4 trên tập validation {#bang-cam-xuc cot=4.0,3.0,3.0,3.0,3.0}
| Lớp | Số đánh giá | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Tiêu cực | 3.016 | 0,7532 | 0,8097 | 0,7804 |
| Trung lập | 3.034 | 0,4397 | 0,6546 | 0,5260 |
| Tích cực | 16.450 | 0,9644 | 0,8642 | 0,9115 |

**Task 5 (Cần phản hồi gấp).** Tại ngưỡng mặc định $0{,}5$ (@bang-nhi-phan và hình bên phải của @hinh-ma-tran-nhi-phan), Logistic Regression đạt PR-AUC 0,7847 và ROC-AUC 0,9789 nhưng chỉ phát hiện được 786 trong 1.456 đánh giá 1 sao (recall 0,5398, bỏ sót 670 đánh giá khẩn). Để đạt recall tối thiểu 90%, ứng dụng hạ ngưỡng quyết định xuống 0,1366, tức xác suất lớn nhất vẫn đạt mục tiêu này trên tập validation. Tại ngưỡng 0,1366 trên chính tập validation đã dùng để chọn ngưỡng, recall đạt 0,9004 (phát hiện 1.311 và bỏ sót 145 đánh giá khẩn), precision đạt 0,5219 (1.201 báo nhầm trong 21.044 đánh giá không khẩn), F1 đạt 0,6608, accuracy đạt 0,9402 và tỷ lệ đánh giá bị gắn cờ là 11,16% (2.512 trong 22.500 đánh giá). Trong 2.512 đánh giá bị gắn cờ trên tập validation, phân bố theo số sao thật gồm 1.311 đánh giá 1 sao, 761 đánh giá 2 sao, 312 đánh giá 3 sao, 70 đánh giá 4 sao và 58 đánh giá 5 sao.

**Kết quả ghép của chức năng Phân tích đánh giá.** Khi đối chiếu kết quả của Task 3, Task 4 và Task 5 trên 22.500 đánh giá của tập validation theo ba quy tắc kiểm tra mâu thuẫn, hệ thống phát hiện 97 trường hợp mâu thuẫn, chiếm tỷ lệ 0,43%. Trong 97 trường hợp này có 75 đánh giá được dự đoán từ 3,5 sao trở lên nhưng cảm xúc Tiêu cực, 22 đánh giá bị gắn cờ khẩn nhưng cảm xúc Tích cực và 0 đánh giá dưới 2,5 sao nhưng cảm xúc Tích cực. Trên nhóm 97 đánh giá mâu thuẫn, MAE số sao tăng lên 1,1340 sao và accuracy cảm xúc giảm xuống 0,3505, so với mức 0,4776 sao và 0,8307 ở phần còn lại.
