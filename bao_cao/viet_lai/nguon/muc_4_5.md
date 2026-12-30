## Phân tích và so sánh

### So sánh với mô hình cơ sở (Baseline)

Baseline của bài toán phân loại luôn chọn lớp đông nhất trên tập train và lấy tỷ lệ lớp làm xác suất. Baseline của bài toán hồi quy luôn dự đoán số sao trung bình của tập train. @hinh-so-dummy so sánh chỉ số chính trên tập validation.

![Chỉ số chính của mô hình đã chốt và baseline trên tập validation](hinh/so_voi_dummy.png){#hinh-so-dummy rong=15}

Cả năm task đều có chỉ số chính tốt hơn baseline. Với Task 3 (Số sao), MAE giảm từ 0,9043 xuống 0,4805 sao, tương ứng 46,9%.

Accuracy cho thấy khoảng cách nhỏ hơn ở hai task mất cân bằng nhiều. Ở Task 4 (Cảm xúc), accuracy tăng từ 0,7311 lên 0,8286. Ở Task 5 (Cần phản hồi gấp), accuracy tăng từ 0,9353 lên 0,9619, vì baseline đã đúng với toàn bộ đánh giá không khẩn. Macro-F1 và PR-AUC phản ánh khả năng nhận diện các lớp ít mẫu rõ hơn accuracy.

### So sánh với phương pháp khác

Các phương pháp như Gradient Boosting, SVM và mạng nơ-ron chưa được huấn luyện trên bộ dữ liệu này, nên báo cáo không có số liệu để so sánh. Phần đối chiếu dưới đây giới hạn ở hai cách gộp kết quả của Random Forest cho Task 1 (Có hủy không).

@bang-hard-soft so sánh cấu hình Hard Voting có F1 cao nhất với cấu hình Soft Voting đã chốt.

Bảng: Hai cấu hình Random Forest của Task 1 trên tập validation {#bang-hard-soft cot=6,5,5}
| Chỉ số | Hard Voting | Soft Voting (đã chốt) |
|---|---:|---:|
| F1 | 0,7029 | 0,7014 |
| Chênh lệch F1 giữa train và validation | 0,1749 | 0,1584 |
| Accuracy | 0,8222 | 0,8255 |
| PR-AUC | 0,7552 | 0,7660 |
| Brier | 0,1253 | 0,1222 |
| Log loss | 0,3947 | 0,3786 |

Cấu hình Hard Voting có F1 cao hơn 0,0015. Cấu hình Soft Voting tốt hơn ở năm chỉ số còn lại trong bảng, trong đó Brier và log loss liên quan trực tiếp đến xác suất dùng để chia nhóm rủi ro. Hai cấu hình còn khác nhau về độ đo chia nút, số mẫu tối thiểu mỗi lá, số nhóm quốc gia và số nhóm đại lý. Chênh lệch trong bảng là của cả cấu hình, chưa tách được phần do cách gộp kết quả.

### So sánh các cấu hình mô hình

@bang-cap-cau-hinh liệt kê các cấu hình chỉ khác nhau một siêu tham số trong từng nhóm so sánh.

Bảng: Ảnh hưởng của từng siêu tham số khi giữ nguyên các yếu tố còn lại {#bang-cap-cau-hinh cot=2.9,5.3,3.2,2.2,2.4}
| Task, chỉ số | Siêu tham số | Giá trị | Train | Validation |
|---|---|---|---:|---:|
| 1, F1 | Số mẫu tối thiểu mỗi lá | 2 | 0,9608 | 0,6941 |
| 1, F1 | Số mẫu tối thiểu mỗi lá | 5 | 0,8778 | 0,7029 |
| 1, F1 | Số mẫu tối thiểu mỗi lá | 10 | 0,8113 | 0,6965 |
| 1, F1 | Đặc trưng xét mỗi nút | 20% | 0,8474 | 0,6981 |
| 1, F1 | Đặc trưng xét mỗi nút | 33% | 0,8778 | 0,7029 |
| 2, macro-F1 | Độ sâu tối đa | Không giới hạn | 0,9786 | 0,6963 |
| 2, macro-F1 | Độ sâu tối đa | 12 | 0,7915 | 0,6985 |
| 2, macro-F1 | Cân bằng lớp | Không | 0,9534 | 0,6941 |
| 2, macro-F1 | Cân bằng lớp | Có | 0,9786 | 0,6963 |
| 3, MAE | Hệ số phạt $\alpha$ | 0,00003 | 0,4768 | 0,4906 |
| 3, MAE | Hệ số phạt $\alpha$ | 0,00001 | 0,4600 | 0,4844 |
| 3, MAE | Hệ số phạt $\alpha$ | 0,000001 | 0,4533 | 0,4851 |
| 4, macro-F1 | Cân bằng lớp | Không | 0,7915 | 0,7280 |
| 4, macro-F1 | Cân bằng lớp | Có | 0,8001 | 0,7325 |
| 4, macro-F1 | Hệ số phạt $\alpha$ | 0,0001 | 0,7520 | 0,7252 |
| 4, macro-F1 | Hệ số phạt $\alpha$ | 0,00001 | 0,8001 | 0,7325 |
| 5, PR-AUC | Hệ số phạt $\alpha$ | 0,00003 | 0,8008 | 0,7681 |
| 5, PR-AUC | Hệ số phạt $\alpha$ | 0,00001 | 0,8344 | 0,7817 |

- **Độ phức tạp của cây:** ở Task 1, tăng số mẫu tối thiểu mỗi lá từ 2 lên 5 làm F1 trên tập train giảm nhưng F1 trên tập validation tăng. Tăng tiếp lên 10 làm cả hai cùng giảm. Ở Task 2 (Thời điểm hủy), giới hạn độ sâu ở 12 làm macro-F1 trên tập train giảm 0,1871, trong khi tập validation tăng 0,0022.
- **Số đặc trưng xét mỗi nút:** tăng từ 20% lên 33% làm F1 của Task 1 tăng trên cả hai tập.
- **Hệ số phạt:** ở Task 3, giảm $\alpha$ xuống dưới 0,00001 chỉ làm MAE trên tập train giảm tiếp, còn MAE trên tập validation không giảm nữa. Ở Task 4 và Task 5, mức phạt nhỏ hơn cho kết quả tốt hơn trên cả hai tập trong các giá trị đã thử.
- **Cân bằng lớp:** macro-F1 trên tập validation tăng 0,0022 ở Task 2 và 0,0045 ở Task 4.

Một số chênh lệch chỉ ở mức vài phần nghìn. Các cấu hình được so sánh trên một lần chia tập, nên những chênh lệch này chưa đủ để khẳng định cấu hình nào tốt hơn trên dữ liệu khác.

@bang-truoc-sau so sánh cấu hình đã chốt với một cấu hình khác nhau ở nhiều yếu tố.

Bảng: Cấu hình đối chứng và cấu hình đã chốt trên tập validation {#bang-truoc-sau cot=2.9,7.7,2.7,2.7}
| Task, chỉ số | Điểm khác của cấu hình đối chứng | Đối chứng | Đã chốt |
|---|---|---:|---:|
| 1, F1 | Gini, Hard Voting, 5 mẫu mỗi lá, ít nhóm quốc gia và đại lý hơn | 0,7029 | 0,7014 |
| 2, macro-F1 | Thêm 31 nhóm đại lý | 0,6999 | 0,6985 |
| 3, MAE | Thêm đặc trưng phủ định và độ dài, dùng $1+\ln(\text{tf})$ | 0,4762 | 0,4805 |
| 4, macro-F1 | 10.000 từ, `min_df` bằng 2, không có đặc trưng thêm, $\alpha$ bằng 0,00001 | 0,7325 | 0,7393 |
| 5, PR-AUC | 10.000 từ, `min_df` bằng 2 | 0,7817 | 0,7847 |

Ở Task 4 và Task 5, cấu hình đã chốt có điểm cao hơn. Ở Task 2 và Task 3, cấu hình đã chốt kém hơn 0,0014 macro-F1 và 0,0043 sao nhưng dùng ít đặc trưng hơn. Ở Task 1, cấu hình đã chốt có F1 thấp hơn 0,0015, đổi lại accuracy, PR-AUC và chất lượng xác suất tốt hơn như trong @bang-hard-soft.
