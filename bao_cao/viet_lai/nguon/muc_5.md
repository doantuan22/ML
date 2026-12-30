# Kết luận và hướng phát triển

## Những kết quả đã triển khai được

Nhóm đã xây dựng hệ thống hỗ trợ vận hành khách sạn gồm ứng dụng 6 màn hình (quản lý đơn và phân tích đánh giá) cùng giao diện huấn luyện, chấm validation và chốt mô hình. Quy trình xử lý 87.211 đơn hợp lệ, 150.000 đánh giá và 1.537 cặp khách sạn và đêm theo tập chia 70/15/15. Nhóm tự cài đặt sáu thuật toán bằng NumPy cùng baseline, chốt chín mô hình cho bảy bài toán (tiền xử lý trên train, hậu xử lý trên validation), kèm 26 hàm kiểm thử chống rò rỉ; bộ mô hình chưa chấm trên tập test.

## Mức độ hoàn thành mục tiêu

@bang-muc-tieu đối chiếu kết quả đạt được với các mục tiêu ở Chương 1.

Bảng: Mức độ hoàn thành các mục tiêu trên tập validation {#bang-muc-tieu cot=25,55,20}
| Mục tiêu | Kết quả trên validation và hệ thống | Mức độ |
|---|---|---|
| Hai chức năng ứng dụng | Ứng dụng 6 màn hình tích hợp 9 mô hình: rủi ro, tiền mất, hành động, dự báo phòng, cờ khẩn, cảm xúc, số sao. | Đạt |
| Vượt baseline trên validation | Cả 8 mô hình vượt baseline: F1 0,7014; macro-F1 0,6985 và 0,7393; MAE phòng 6,40; 8,08; 12,80 (so với 40,42); PR-AUC 0,8698; MAE sao 0,4805. | Đạt |
| Cao precision ≥ 80%, Thấp hủy ≤ 7% | Xác suất hủy F1 0,7014; sau hiệu chỉnh Sigmoid đạt trung bình 0,2750. Ngưỡng 0,2648 và 0,6457 cho Cao hủy 80,0%, Thấp 6,99%. | Đạt trên validation |
| Thời điểm hủy và luật dễ đọc | Thời điểm hủy macro-F1 0,6985. Cây luật sâu 6 (≥ 200 đơn/lá) đạt F1 0,5743 với 47 lá (4 Cao, 29 Trung bình, 14 Thấp). | Đạt một phần (47 lá khó rà; Vừa yếu) |
| Đánh giá khẩn recall ≥ 90% | PR-AUC 0,8698; tại ngưỡng 0,2016 trên validation đạt recall 0,9002, precision 0,6722 (gắn cờ 17,95% đánh giá). | Đạt recall; precision còn thấp |
| Dự báo phòng ba mốc 7, 14, 30 ngày | MAE 6,40; 8,08; 12,80 phòng (R² 0,9696; 0,9520; 0,8735); biên 15,96; 19,36; 33,76; sức chứa 225 và 184 phòng. | Đạt một phần (bias âm; phủ thu–đông) |
| Cảm xúc, số sao và chống rò rỉ | Cảm xúc macro-F1 0,7393 (accuracy 0,8286); số sao MAE 0,4805 (R² 0,7114); 26 hàm kiểm thử chống rò rỉ. | Đạt một phần (Trung lập yếu) |

## Những hạn chế còn tồn tại

1. **Xác suất hủy còn overfitting:** F1 giảm từ 0,8598 (train) xuống 0,7014 (validation), chênh 0,1585; thời điểm hủy và cảm xúc chênh 0,0930 và 0,0589.
2. **Lớp Trung lập và Vừa yếu:** Cảm xúc Trung lập F1 0,5260; thời điểm hủy lớp Vừa F1 0,5884 và recall Sát ngày 0,5936; precision khẩn 0,6722 tại recall 90%.
3. **Cây luật 47 lá khó rà bằng tay:** Độ sâu 6 tạo 93 nút và 47 lá nên khó rà soát thủ công từng nhánh điều kiện.
4. **Ngưỡng và biên chọn trên chính validation:** Hiệu chỉnh, ngưỡng và biên đều dùng chung validation chọn mô hình nên điểm có thể lạc quan; chưa có cross-validation và chưa chấm trên tập test.
5. **Chỉ hai khách sạn và văn bản tiếng Anh:** Đơn chỉ từ City và Resort Hotel (2015–2017); đánh giá chỉ tiếng Anh, chưa rõ nguồn; Lasso giữ đủ 10.004 hệ số.
6. **Bảng theo đêm dùng xác suất hủy từ mô hình chia ngẫu nhiên:** Validation chỉ có 362 đêm thu–đông với bias âm (−0,88 đến −1,71 phòng), còn số hủy dự kiến lấy từ mô hình chia ngẫu nhiên theo nhóm.

## Hướng cải tiến mô hình

1. **Giảm overfitting:** Giới hạn `max_depth`, tăng `min_samples_leaf` cho Random Forest; tăng phạt L1/L2 cho mô hình văn bản và tăng `alpha` của Lasso.
2. **Cải thiện lớp yếu:** Thêm đặc trưng tương tác (`lead_time`, loại cọc, kênh đặt) cho lớp Vừa, cụm rào đón cho Trung lập và tinh chỉnh trọng số lớp.
3. **Thu gọn cây luật:** Giảm `max_depth` xuống 4–5 hoặc tỉa nhánh sau huấn luyện để đưa cây về 15–20 lá dễ rà bằng tay nhưng giữ lá rủi ro Cao.
4. **Tách tập hiệu chỉnh và kiểm định độc lập:** Tách riêng tập chọn ngưỡng/hiệu chỉnh khỏi validation; thêm cross-validation theo nhóm và chấm một lần trên tập test.
5. **Mở rộng dữ liệu và ngôn ngữ:** Bổ sung dữ liệu nhiều khách sạn qua nhiều mùa, xác minh nguồn đánh giá và hỗ trợ tiền xử lý đa ngôn ngữ.
6. **Đồng bộ chia theo thời gian:** Tính xác suất hủy ngoài mẫu theo thời gian cho bảng theo đêm, thêm mô hình dưới 7 ngày và kẹp dự báo theo sức chứa.
