## Phân tích và so sánh

### So sánh với mô hình cơ sở (Baseline)

Baseline của bài toán phân loại luôn dự đoán lớp phổ biến nhất trên tập train. Baseline của bài toán hồi quy luôn dự đoán giá trị trung bình trên tập train. @hinh-so-dummy so sánh tám mô hình với baseline tương ứng.

![Chỉ số chính của mô hình đã chốt và baseline trên tập validation](hinh/so_voi_dummy.png){#hinh-so-dummy rong=15}

Cả tám mô hình đều tốt hơn baseline. Mức cải thiện rõ nhất là ở dự báo phòng: MAE giảm 84% ở mốc 7 ngày, 80% ở mốc 14 ngày và 68% ở mốc 30 ngày. Với số sao, MAE giảm 47%.

Accuracy cho một cách nhìn khác. Baseline đã đạt accuracy 0,8660 với đánh giá khẩn và 0,7311 với cảm xúc, trong khi mô hình đạt 0,9424 và 0,8286. Khoảng cách nhỏ hơn nhiều so với PR-AUC và macro-F1, vì baseline được lợi từ lớp đa số.

Cây luật rủi ro không có lần chạy baseline riêng. Nếu luôn dự đoán Không hủy trên cùng tập đơn, F1 lớp Hủy cũng bằng 0.

### So sánh với phương pháp khác

Random Forest và Decision Tree cùng dự đoán đơn hủy trên cùng tập validation nên có thể so trực tiếp, như trong @bang-rf-dt.

Bảng: Random Forest và Decision Tree trên bài toán hủy đơn {#bang-rf-dt cot=7,4.5,4.5}
| Tiêu chí | Random Forest | Decision Tree |
|---|---:|---:|
| F1 trên tập validation | 0,7014 | 0,5743 |
| Recall | 0,7450 | 0,4997 |
| Precision | 0,6625 | 0,6750 |
| Chênh F1 giữa train và validation | 0,1584 | 0,0095 |
| Cách đọc kết quả | Xác suất từ 100 cây | Một luật cho mỗi đơn |

Random Forest phát hiện thêm 883 đơn hủy, trong khi precision chỉ thấp hơn 0,0125. Decision Tree gần như không overfitting và cho luật đọc được. Vì vậy, nhóm dùng Random Forest để tính xác suất và dùng Decision Tree để gợi ý hành động. Hai mô hình còn khác nhau về đặc trưng và giới hạn độ sâu, nên chênh lệch trên không chỉ do thuật toán.

### So sánh các cấu hình mô hình

@bang-cap-cau-hinh gồm các cặp cấu hình chỉ khác nhau một siêu tham số, nên có thể quy chênh lệch điểm cho siêu tham số đó.

Bảng: Ảnh hưởng của từng siêu tham số {#bang-cap-cau-hinh cot=3.4,6,2.2,2.6,1.8}
| Mô hình | Thay đổi | Train | Validation | Chỉ số |
|---|---|---:|---:|---|
| Xác suất hủy | Ít nhất 2 mẫu mỗi lá | 0,9608 | 0,6941 | F1 |
| Xác suất hủy | Ít nhất 5 mẫu mỗi lá | 0,8778 | 0,7029 | F1 |
| Xác suất hủy | Ít nhất 10 mẫu mỗi lá | 0,8113 | 0,6965 | F1 |
| Thời điểm hủy | Không giới hạn độ sâu | 0,9786 | 0,6963 | macro-F1 |
| Thời điểm hủy | Độ sâu tối đa 12 | 0,7915 | 0,6985 | macro-F1 |
| Cây luật rủi ro | Độ sâu tối đa 3 | 0,4692 | 0,4681 | F1 |
| Cây luật rủi ro | Độ sâu tối đa 4 | 0,5595 | 0,5585 | F1 |
| Phòng 30 ngày | Hệ số phạt α bằng 0,001 | 13,23 | 16,21 | MAE |
| Phòng 30 ngày | Hệ số phạt α bằng 0,1 | 14,40 | 14,39 | MAE |
| Đánh giá khẩn | Có cân bằng lớp | 0,9018 | 0,8674 | PR-AUC |
| Đánh giá khẩn | Không cân bằng lớp | 0,9033 | 0,8698 | PR-AUC |
| Cảm xúc | Không cân bằng lớp | 0,7915 | 0,7280 | macro-F1 |
| Cảm xúc | Có cân bằng lớp | 0,8001 | 0,7325 | macro-F1 |

- **Giới hạn độ phức tạp giúp giảm overfitting.** Khi lá quá nhỏ hoặc cây không giới hạn độ sâu, điểm train tăng mạnh nhưng điểm validation không tăng theo. Với Ridge ở mốc 30 ngày, tăng $\alpha$ làm MAE train tăng nhẹ nhưng MAE validation giảm 1,82 phòng.
- **Cây quá nông thì học chưa đủ.** Tăng độ sâu của cây luật từ 3 lên 4 làm điểm tăng trên cả hai tập.
- **Cân bằng lớp có tác dụng khác nhau.** Việc này có lợi cho macro-F1 của cảm xúc nhưng không cải thiện PR-AUC của đánh giá khẩn.

Từ các kết quả trên, nhóm bổ sung đặc trưng và điều chỉnh đồng thời nhiều siêu tham số để có cấu hình chốt. @bang-truoc-sau ghi các mô hình thay đổi ở bước này. Vì nhiều yếu tố đổi cùng lúc, bảng chỉ cho biết hiệu quả chung.

Bảng: Điểm trên tập validation trước và sau khi bổ sung đặc trưng {#bang-truoc-sau cot=4,5.5,2.2,2.2,2.1}
| Mô hình | Thay đổi chính | Trước | Sau | Chỉ số |
|---|---|---:|---:|---|
| Xác suất hủy | Tách nhiều nhóm quốc gia, đại lý hơn; thêm lịch; Entropy; Soft Voting | 0,7029 | 0,7014 | F1 |
| Cây luật rủi ro | Thêm đại lý, lịch, lịch sử đặt; độ sâu 6 | 0,5585 | 0,5743 | F1 |
| Phòng 7 ngày | Thêm 6 đặc trưng suy ra | 7,59 | 6,40 | MAE |
| Phòng 14 ngày | Thêm 6 đặc trưng suy ra | 9,92 | 8,08 | MAE |
| Phòng 30 ngày | Thêm 6 đặc trưng suy ra | 14,39 | 12,80 | MAE |
| Cảm xúc | Tăng từ vựng, thêm khen chê, phủ định, độ dài | 0,7325 | 0,7393 | macro-F1 |

Riêng mô hình xác suất hủy, F1 giảm 0,0015 nhưng nhóm vẫn chọn cấu hình sau. Cấu hình này có accuracy cao hơn (0,8255 so với 0,8222), PR-AUC cao hơn (0,7660 so với 0,7552) và chênh lệch F1 giữa train và validation thấp hơn (0,1584 so với 0,1749).

Với thời điểm hủy và số sao, việc thêm đặc trưng chỉ cải thiện rất ít: macro-F1 tăng từ 0,6985 lên 0,6999 và MAE giảm từ 0,4805 xuống 0,4762 sao. Nhóm giữ cấu hình đơn giản hơn.
