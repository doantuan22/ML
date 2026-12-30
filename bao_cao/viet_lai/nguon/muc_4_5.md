## Phân tích và so sánh

### So sánh với mô hình cơ sở (Baseline)

Mô hình cơ sở cho bài toán phân loại dự đoán xác suất theo tỷ lệ lớp trên tập train và gán nhãn bằng lớp chiếm đa số, còn mô hình cơ sở cho bài toán hồi quy luôn dự đoán giá trị trung bình của nhãn trên tập train. @hinh-so-dummy so sánh chỉ số chính trên tập validation giữa bốn mô hình cho năm task với baseline tương ứng.

![Chỉ số chính của mô hình đã chốt và baseline trên tập validation](hinh/so_voi_dummy.png){#hinh-so-dummy rong=16}

Cả năm task đều vượt trội so với baseline trên tập validation. Ở hai task đặt phòng, Task 1 (Có hủy không) nâng F1 từ 0,0000 lên 0,7014 và accuracy từ 0,7250 lên 0,8255; Task 2 (Thời điểm hủy) nâng macro-F1 từ 0,2321 lên 0,6985 và accuracy từ 0,5342 lên 0,7464. Ở nhóm phân tích đánh giá, Task 3 (Số sao) giảm MAE từ 0,9043 sao xuống 0,4805 sao (giảm 46,9%) và đưa R² từ 0,0000 lên 0,7114; Task 4 (Cảm xúc) nâng macro-F1 từ 0,2816 lên 0,7393; Task 5 (Cần phản hồi gấp) nâng PR-AUC từ 0,0647 lên 0,7847.

Xét riêng chỉ số accuracy trên dữ liệu lệch lớp, khoảng cách với baseline thu hẹp đáng kể ở Task 4 và Task 5. Baseline vốn đạt accuracy 0,7311 ở Task 4 (dự đoán toàn bộ là Tích cực) và 0,9353 ở Task 5 (dự đoán toàn bộ là Không khẩn), trong khi mô hình đã chốt đạt 0,8286 và 0,9619. Các chỉ số nhạy với lớp thiểu số như macro-F1 và PR-AUC phản ánh rõ hơn mức cải thiện thực chất của mô hình.

### So sánh với phương pháp khác

Trong phạm vi thực nghiệm hiện tại, hệ thống chỉ huấn luyện và chấm điểm trên tập validation đối với mô hình cơ sở (`dummy`) và bốn mô hình chính cho năm task, chưa chạy thực nghiệm các thuật toán khác như Gradient Boosting, SVM hay mạng nơ-ron. Không có số liệu đối chứng cho các thuật toán chưa chạy, nên phần so sánh phương pháp chỉ đối chiếu các phương thức tổng hợp đã thực nghiệm trên cùng tập dữ liệu của Task 1 (Có hủy không), cụ thể là Hard Voting và Soft Voting trong Random Forest (@bang-hard-soft).

Bảng: Đối chiếu hai cấu hình Hard Voting và Soft Voting của Random Forest trên Task 1 {#bang-hard-soft cot=4.8,5.6,5.6}
| Tiêu chí trên validation | Cấu hình Hard Voting | Cấu hình Soft Voting (chốt) |
|---|---:|---:|
| F1 | 0,7029 | 0,7014 |
| Chênh F1 (train trừ validation) | 0,1749 | 0,1584 |
| Accuracy | 0,8222 | 0,8255 |
| PR-AUC | 0,7552 | 0,7660 |
| Brier | 0,1253 | 0,1222 |
| Log loss | 0,3947 | 0,3786 |

Cấu hình Hard Voting đạt F1 cao hơn 0,0015 nhưng có sai số xác suất lớn hơn (Brier 0,1253 và log loss 0,3947) cùng mức overfitting cao hơn (chênh F1 giữa train và validation là 0,1749). Cấu hình Soft Voting cải thiện accuracy (0,8255), PR-AUC (0,7660), Brier (0,1222) và log loss (0,3786), phù hợp hơn cho bước hiệu chỉnh xác suất và chia nhóm rủi ro của Task 1. Hai cấu hình này khác nhau đồng thời ở nhiều yếu tố (cách bỏ phiếu, tiêu chí chia Gini so với Entropy, `min_samples_leaf` 5 so với 7, số nhóm `country` 11 so với 31 và số nhóm đại lý 21 so với 51), nên phần chênh lệch điểm không xuất phát riêng từ Hard Voting hay Soft Voting.

### So sánh các cấu hình mô hình

@bang-cap-cau-hinh tập hợp các cặp chạy thử nghiệm chỉ thay đổi đúng một siêu tham số trên mỗi task, cho phép quy phần chênh lệch điểm về đúng siêu tham số đó.

Bảng: Ảnh hưởng của từng siêu tham số khi giữ nguyên các yếu tố còn lại {#bang-cap-cau-hinh cot=3.0,6.6,2.2,2.4,1.8}
| Task | Siêu tham số thay đổi | Train | Validation | Chỉ số |
|---|---|---:|---:|---|
| Task 1 | `min_samples_leaf` bằng 2 | 0,9608 | 0,6941 | F1 |
| Task 1 | `min_samples_leaf` bằng 5 | 0,8778 | 0,7029 | F1 |
| Task 1 | `min_samples_leaf` bằng 10 | 0,8113 | 0,6965 | F1 |
| Task 1 | `max_features` bằng 20% | 0,8474 | 0,6981 | F1 |
| Task 1 | `max_features` bằng 33% | 0,8778 | 0,7029 | F1 |
| Task 2 | `max_depth` không giới hạn | 0,9786 | 0,6963 | macro-F1 |
| Task 2 | `max_depth` bằng 12 | 0,7915 | 0,6985 | macro-F1 |
| Task 2 | `class_weight` không cân bằng (sâu tự do) | 0,9534 | 0,6941 | macro-F1 |
| Task 2 | `class_weight` balanced (sâu tự do) | 0,9786 | 0,6963 | macro-F1 |
| Task 3 | `alpha` bằng 0,00003 (`tol` 0,0001) | 0,4768 | 0,4906 | MAE |
| Task 3 | `alpha` bằng 0,00001 (`tol` 0,0001) | 0,4600 | 0,4844 | MAE |
| Task 3 | `alpha` bằng 0,000001 (`tol` 0,0001) | 0,4533 | 0,4851 | MAE |
| Task 4 | `class_weight` không cân bằng (10.000 từ) | 0,7915 | 0,7280 | macro-F1 |
| Task 4 | `class_weight` balanced (10.000 từ) | 0,8001 | 0,7325 | macro-F1 |
| Task 4 | `alpha` bằng 0,0001 (10.000 từ, cân bằng) | 0,7520 | 0,7252 | macro-F1 |
| Task 4 | `alpha` bằng 0,00001 (10.000 từ, cân bằng) | 0,8001 | 0,7325 | macro-F1 |
| Task 5 | `alpha` bằng 0,00003 (10.000 từ) | 0,8008 | 0,7681 | PR-AUC |
| Task 5 | `alpha` bằng 0,00001 (10.000 từ) | 0,8344 | 0,7817 | PR-AUC |

Từ các cặp đối chứng đơn biến trên tập validation, bốn quy luật kỹ thuật được ghi nhận:

- **Kiểm soát độ phức tạp của cây giảm overfitting.** Trên Task 1, tăng `min_samples_leaf` từ 2 lên 5 làm F1 trên tập train giảm từ 0,9608 xuống 0,8778 nhưng F1 trên validation tăng từ 0,6941 lên 0,7029; tăng tiếp lên 10 khiến mô hình học thiếu chi tiết hơn (validation giảm xuống 0,6965). Trên Task 2, giới hạn `max_depth` ở 12 kéo macro-F1 trên train từ 0,9786 xuống 0,7915 trong khi validation nhích từ 0,6963 lên 0,6985.
- **Tăng số đặc trưng xét ở mỗi nút cải thiện chất lượng phân tách.** Trên Task 1, nâng `max_features` từ 20% lên 33% giúp tăng điểm trên cả train (0,8474 lên 0,8778) và validation (0,6981 lên 0,7029).
- **Hệ số phạt Regularization `alpha` cần mức trung dung.** Trên Task 3, giảm `alpha` từ 0,00003 xuống 0,00001 giúp MAE trên validation giảm từ 0,4906 xuống 0,4844 sao; giảm tiếp xuống 0,000001 làm MAE trên train tiếp tục giảm (0,4533) nhưng validation tăng nhẹ lên 0,4851. Trên Task 4 và Task 5, giảm `alpha` từ mức phạt lớn về 0,00001 giúp cải thiện cả hai tập vì từ điển thưa cần mức phạt nhỏ để giữ tín hiệu từ vựng.
- **Cân bằng lớp có lợi cho các bài toán đa lớp lệch phân bố.** Việc bật `class_weight` bằng `balanced` nâng macro-F1 trên validation ở cả Task 2 (0,6941 lên 0,6963) và Task 4 (0,7280 lên 0,7325).

Bên cạnh các cặp đơn biến, quá trình điều chỉnh tiếp theo thay đổi đồng thời đặc trưng và nhiều siêu tham số (@bang-truoc-sau). Do nhiều yếu tố cùng thay đổi, chênh lệch ở bảng này chỉ phản ánh hiệu quả tổng hợp của cấu hình.

Bảng: Điểm trên tập validation giữa cấu hình đối chứng và cấu hình chốt khi đổi nhiều yếu tố {#bang-truoc-sau cot=3.0,6.6,2.2,2.4,1.8}
| Task | Thay đổi chính ở cấu hình so với đối chứng | Đối chứng | Chốt | Chỉ số |
|---|---|---:|---:|---|
| Task 1 | Tách 31 quốc gia, 51 đại lý, 7 mẫu/lá, Entropy, Soft Voting | 0,7029 | 0,7014 | F1 |
| Task 2 | Không dùng thêm 31 nhóm đại lý (giữ 69 đặc trưng thay vì 100) | 0,6999 | 0,6985 | macro-F1 |
| Task 3 | Chỉ dùng khen chê và tf thường thay cho thêm phủ định, độ dài, `1 + ln tf` | 0,4762 | 0,4805 | MAE |
| Task 4 | Tăng 20.000 từ (`min_df` 3), thêm 7 đặc trưng văn bản, `alpha` 0,00002 | 0,7325 | 0,7393 | macro-F1 |
| Task 5 | Tăng lên 20.000 từ, `min_df` 3 | 0,7817 | 0,7847 | PR-AUC |

Với Task 4 và Task 5, mở rộng từ điển lên 20.000 từ (`min_df` 3) và bổ sung đặc trưng văn bản (cho Task 4) giúp nâng trực tiếp chỉ số chính trên validation. Với Task 2 và Task 3, cấu hình chốt chấp nhận chênh lệch rất nhỏ (0,0014 macro-F1 và 0,0043 sao) để giữ tập đặc trưng gọn hơn (69 đặc trưng thay vì 100 ở Task 2; không thêm nhóm phủ định và độ dài ở Task 3). Với Task 1, cấu hình chốt có F1 thấp hơn 0,0015 nhưng đạt accuracy cao hơn (0,8255 so với 0,8222), PR-AUC cao hơn (0,7660 so với 0,7552), Brier thấp hơn (0,1222 so với 0,1253) và ít overfitting hơn.
