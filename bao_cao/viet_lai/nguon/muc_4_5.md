## Phân tích và so sánh

### So sánh với mô hình cơ sở (Baseline)

Mỗi mô hình chính đều vượt xa baseline tương ứng (mô hình dummy theo phân bố lớp hoặc trung bình trên train) trên tập validation. @hinh-so-dummy đối chiếu tám mô hình có lần chạy dummy riêng (cây luật dùng chung tập với mô hình xác suất hủy có F1 dummy bằng 0,0000).

![So sánh kết quả trên tập validation giữa mô hình đã chốt và mô hình dummy](hinh/so_voi_dummy.png){#hinh-so-dummy rong=15}

Ở bốn bài toán phân loại lệch lớp, dummy đạt accuracy không thấp (0,7250 ở hủy đơn; 0,5342 ở thời điểm hủy; 0,8660 ở đánh giá khẩn; 0,7311 ở cảm xúc) nhưng điểm chỉ số chính rất kém (F1 hủy đơn 0,0000; PR-AUC đánh giá khẩn 0,1340; macro-F1 thời điểm hủy 0,2321 và cảm xúc 0,2816), trong khi các mô hình chốt đạt 0,6985 đến 0,8698. Ở nhóm hồi quy, ba mô hình dự báo phòng giảm MAE lần lượt 84,2%, 80,0% và 68,3% so với mức 40,42 phòng của dummy, còn mô hình số sao giảm 46,9% MAE từ 0,9043 xuống 0,4805 sao.

### So sánh với phương pháp khác

Trên cùng 13.090 đơn validation và ngưỡng $0{,}5$, Random Forest (xác suất hủy) vượt Decision Tree (cây luật rủi ro) về F1 (0,7014 vs 0,5743), recall (0,7450 vs 0,4997, phát hiện nhiều hơn 883 đơn hủy), ROC-AUC (0,8923 vs 0,8300) và PR-AUC (0,7660 vs 0,6116). Ngược lại, Decision Tree có precision nhỉnh hơn (0,6750 vs 0,6625), gần như không overfitting (chênh F1 0,0095 vs 0,1585) và cho 47 luật ngắn; so sánh này phản ánh đồng thời khác biệt thuật toán, số cột (144 vs 96) và giới hạn độ sâu.

Với Ridge Regression trên 362 quan sát validation của bài toán dự báo phòng, sai số tăng dần khi mốc dự báo xa hơn từ 7 lên 14 và 30 ngày: MAE tăng 6,40 → 8,08 → 12,80 phòng, $R^2$ giảm 0,9696 → 0,9520 → 0,8735 và biên an toàn tăng 15,96 → 19,36 → 33,76 phòng, do lượng phòng đang giữ ở mốc gần sát trạng thái lấp đầy cuối cùng hơn.

### So sánh các cấu hình mô hình

@hinh-do-nhay và @hinh-alpha-ridge trình bày điểm validation theo cấu hình của các mô hình phân loại và ba mô hình Ridge, còn @bang-so-sanh-cau-hinh tóm tắt các cặp so sánh tiêu biểu.

![Điểm validation theo cấu hình của bốn mô hình phân loại](hinh/do_nhay_cau_hinh.png){#hinh-do-nhay rong=15}

![MAE validation theo hệ số phạt alpha của ba mô hình Ridge Regression](hinh/alpha_ridge.png){#hinh-alpha-ridge rong=15}

Bảng: Các cặp cấu hình tiêu biểu được đối chiếu trên tập validation {#bang-so-sanh-cau-hinh cot=2.5,4.5,3.8,5.2}
| Bài toán | Cặp so sánh | Yếu tố thay đổi | Kết quả (validation) |
|---|---|---|---|
| Xác suất hủy | `min_samples_leaf` 2 vs 5 vs 10 (cùng 94 cột, Gini, hard) | Một yếu tố (`min_samples_leaf`) | F1: 0,6941 vs 0,7029 vs 0,6965; chênh train–val: 0,2667 → 0,1749 → 0,1149 |
| Xác suất hủy | 94 cột (Gini, leaf 5, hard) vs chốt 144 cột (Entropy, leaf 7, soft) | Nhiều yếu tố (nhóm quốc gia/đại lý, tiêu chí, lá, voting) | F1 giảm nhẹ 0,7029 → 0,7014; accuracy tăng 0,8222 → 0,8255; PR-AUC tăng 0,7552 → 0,7660; chênh F1 giảm 0,1749 → 0,1585 |
| Thời điểm hủy | `max_depth` None/50 vs 12 (cùng 69 cột) vs thêm đại lý (100 cột) | Độ sâu: một yếu tố; thêm đại lý: hai yếu tố | `max_depth` 12 đạt macro-F1 0,6985 vs 0,6963 (chênh 0,0930 vs 0,2823); thêm đại lý đạt 0,6999 (+0,0014) |
| Cây luật rủi ro | `max_depth` 3 vs 4 (69 cột) vs chốt sâu 6 (96 cột) | 3→4: một yếu tố; 4→6: nhiều yếu tố (độ sâu + 3 nhóm đặc trưng) | F1: 0,4681 → 0,5585 → 0,5743; bản sâu 6 tăng ROC-AUC 0,8032 → 0,8300 |
| Dự báo phòng | Lưới $\alpha$ (27 cột) vs bản chốt (33 cột) | Trong lưới: một yếu tố ($\alpha$); so chốt: nhiều yếu tố (+6 cột, batch 128) | Mốc 30 ngày: $\alpha=0{,}1$ giảm MAE 16,21 → 14,39; bản chốt giảm còn 6,40 / 8,08 / 12,80 |
| Đánh giá khẩn | `class_weight` None vs `balanced` vs thêm khen chê | Từng cặp thay đổi một yếu tố | Không cân bằng lớp đạt PR-AUC 0,8698 vs 0,8674, log loss 0,1395 vs 0,1963; thêm khen chê 0,8695 |
| Cảm xúc | `class_weight` `balanced` ($\alpha=2\cdot 10^{-5}$) vs None ($\alpha=10^{-5}$) trên 20.007 cột | Hai yếu tố (`class_weight`, $\alpha$) | Bản None đạt accuracy 0,8647 vs 0,8286 nhưng macro-F1 giảm còn 0,7305 (F1 Trung lập 0,4672 vs 0,5260) |
| Số sao | Bản chốt (10.004 cột) vs thêm phủ định, độ dài, log TF | Nhiều yếu tố | MAE 0,4805 → 0,4762 (~0,9%) nhưng chênh train–val nhích lên 0,0226 → 0,0249 |

Ở bốn bài toán có cấu hình thử nghiệm đạt điểm validation nhỉnh hơn bản chốt, nhóm ưu tiên hiệu năng tổng thể và chống overfitting: bản chốt xác suất hủy chấp nhận F1 thấp hơn 0,0015 để đạt accuracy, PR-AUC, log loss tốt hơn và ít overfitting hơn; thời điểm hủy và số sao giữ bản gọn vì mức tăng quá nhỏ; còn cảm xúc loại phương án không cân bằng lớp (accuracy 0,8647) vì làm yếu lớp Trung lập và tăng chênh train–validation (0,0711 so với 0,0589).
