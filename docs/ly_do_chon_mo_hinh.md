# Lý do chọn mô hình cho từng phần

> **Lưu ý (24/12/2026):** số liệu trong file này đo trên bản tiền xử lý trước. Sau đó tiền xử lý đã được làm lại (`docs/tien_xu_ly.md`), trong đó tập validation của các bài về đơn đặt phòng đã đổi. Khi train lại trên dữ liệu mới, cần cập nhật các con số ở đây trước khi đưa vào báo cáo.

Tài liệu này giải thích vì sao mỗi phần của hệ thống dùng một mô hình cụ thể. Ban đầu mỗi phần có nhiều mô hình ứng viên. Sau khi train thử và so sánh trên tập validation, mỗi phần chỉ giữ lại một mô hình.

Mọi điểm số ở đây là điểm **validation**. Tập test chưa được dùng, nên đây chưa phải kết quả đánh giá cuối cùng.

## 1. Cách chọn

**Dữ liệu.** Train 70%, validation 15%, test 15%. Riêng dự báo phòng chia theo thời gian: train đến 31/8/2016, validation từ 1/9/2016 đến 28/2/2017. Mô hình chỉ học trên train và được so sánh trên validation.

**Quy trình.** Mỗi mô hình được train lần đầu với tham số mặc định, sau đó chỉnh tham số dựa trên kết quả lần trước. Tổng cộng có 233 lần train. Mỗi mô hình ứng viên được đại diện bằng cấu hình tốt nhất của chính nó, để không mô hình nào thua chỉ vì chưa được chỉnh. Khi hai cấu hình của cùng một mô hình gần bằng điểm, cấu hình ít overfit hoặc gọn hơn được lấy.

**Tiêu chí, theo thứ tự ưu tiên:**

1. Chỉ số chính của bài trên validation.
2. Chênh lệch train - validation (mức overfit) và các chỉ số phụ, khi điểm chính gần nhau.
3. Đầu ra có dùng được cho mục đích của phần đó không. Ví dụ, phần cây luật phải cho ra luật đọc được.

**Chỉ số chính của từng loại bài:**

| Phần | Chỉ số | Vì sao |
|---|---|---|
| Xác suất hủy, cây luật | F1 lớp Hủy | Chỉ 27,5% đơn bị hủy. Luôn đoán "không hủy" đã đúng 72,5% nên accuracy gây hiểu nhầm |
| Thời điểm hủy, cảm xúc, luật chủ đề | macro-F1 | Các lớp lệch nhau, macro-F1 coi mỗi lớp quan trọng như nhau |
| Review khẩn | PR-AUC | Review khẩn chỉ chiếm 15,7%. PR-AUC đo khả năng xếp hạng, không phụ thuộc ngưỡng |
| Dự báo phòng, số sao | MAE | Cùng đơn vị với đại lượng dự báo (phòng, sao), dễ diễn giải |

**Độ chắc chắn.** Với mỗi cặp mô hình, tập validation được lấy mẫu lại 1.000 lần (bootstrap) để tính khoảng tin cậy 95% của chênh lệch điểm. Khoảng không chứa 0 nghĩa là chênh lệch khó có thể do ngẫu nhiên. Dự báo phòng lấy mẫu theo khối 14 ngày, vì các đêm liền nhau có liên quan với nhau.

## 2. Kết quả tổng hợp

| Phần | Mã bài | Mô hình được chọn | Chỉ số | Validation | Ứng viên xếp sau | Mốc |
|---|---|---|---|---|---|---|
| Xác suất hủy | `xac_suat_huy` | **Decision Tree** | F1 | 0,631 | Logistic Regression 0,614 | 0,263 |
| Thời điểm hủy (đơn đã hủy) | `thoi_diem_huy` | **Decision Tree** | macro-F1 | 0,662 | Softmax Regression 0,581 | 0,343 |
| Cây luật nhóm rủi ro | `luat_rui_ro_huy` | **Decision Tree** | F1 | 0,513 | - | - |
| Dự báo phòng có khách, mốc 7 ngày | `du_bao_phong_k7` | **Ridge** | MAE | 7,63 | Lasso 7,88 | 11,39 |
| Dự báo phòng có khách, mốc 14 ngày | `du_bao_phong_k14` | **Ridge** | MAE | 9,83 | Lasso 10,31 | 17,77 |
| Dự báo phòng có khách, mốc 30 ngày | `du_bao_phong_k30` | **Ridge** | MAE | 14,21 | Lasso 14,87 | 29,63 |
| Cờ cần phản hồi gấp | `review_khan` | **Logistic Regression** | PR-AUC | 0,890 | Bernoulli NB 0,799 | 0,157 |
| Cảm xúc 3 mức | `cam_xuc` | **Softmax Regression** | macro-F1 | 0,718 | Multinomial NB 0,692 | 0,332 |
| Dự đoán số sao | `so_sao` | **Lasso** | MAE | 0,501 | Ridge 0,507 | 0,931 |
| Chủ đề phàn nàn (PCA) | `chu_de_phan_nan` | **PCA** | Phương sai giải thích | 0,061 | - | - |
| Luật chủ đề kéo điểm xuống | `luat_chu_de` | **Logistic Regression** | macro-F1 | 0,719 | Decision Tree 0,703 | 0,497 |

MAE càng thấp càng tốt, các chỉ số khác càng cao càng tốt. "Mốc" là cách đoán đơn giản không cần học, dùng để kiểm tra mô hình có học được gì không.

Hệ thống cuối dùng 6 thuật toán: Decision Tree, Ridge, Logistic Regression, Softmax Regression, Lasso và PCA.

## 3. Lý do chọn ở từng phần

### 3.1. Xác suất hủy: Decision Tree

**Bài toán.** Dự đoán một đơn đặt phòng có bị hủy hay không, từ thông tin biết lúc đặt.

| Mô hình | Số cấu hình đã thử | F1 train | **F1 validation** | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|---|---|---|
| **Decision Tree** (chọn) | 8 | 0,637 | **0,631** | 0,672 | 0,844 | 0,544 | 0,752 |
| Logistic Regression | 8 | 0,604 | **0,614** | 0,627 | 0,816 | 0,524 | 0,739 |
| Mốc (đoán theo tỷ lệ lớp) | 2 | 0,269 | **0,263** | 0,273 | 0,494 | 0,266 | 0,260 |

| So với | Chênh lệch | Khoảng tin cậy 95% | Kết luận |
|---|---|---|---|
| Logistic Regression | 0,018 | [0,007; 0,028] | tốt hơn rõ ràng |

**Vì sao chọn:**

- Decision Tree cao hơn Logistic ở F1, PR-AUC và ROC-AUC, tức là vừa phân loại vừa xếp hạng đơn tốt hơn.
- Logistic đã chạm trần. Đổi mức điều chuẩn, ngưỡng cắt ngoại lệ hay cho hội tụ lâu hơn chỉ làm F1 thay đổi không quá 0,001. Giới hạn nhiều khả năng nằm ở dạng tuyến tính của mô hình, không phải ở tham số.
- Cây học được quan hệ theo ngưỡng và sự kết hợp giữa các đặc trưng, điều mà mô hình tuyến tính không tự làm được. Các đặc trưng quan trọng nhất là khách Bồ Đào Nha (0,244), lead_time (0,225) và số yêu cầu đặc biệt (0,128).
- Cây không overfit đáng kể: F1 train và validation chỉ chênh 0,006. Cây sâu 15 có F1 cao hơn 0,0002 nhưng số lá nhiều gấp đôi, nên độ sâu 10 được giữ lại.

**Sau khi chọn.** Mô hình được train với trọng số lớp cân bằng nên xác suất bị đẩy cao hơn thực tế. Khi chốt, xác suất được hiệu chỉnh bằng hàm sigmoid trên validation, Brier score giảm từ 0,165 xuống 0,139. Hai ngưỡng rủi ro cũng chọn trên validation:

| Nhóm rủi ro | P(hủy) | Tỷ lệ đơn | Tỷ lệ hủy thật |
|---|---|---|---|
| Thấp | ≤ 0,280 | 50,3% | 7,8% |
| Trung bình | giữa hai ngưỡng | 42,7% | 41,9% |
| Cao | ≥ 0,574 | 7,1% | 81,2% |

**Lưu ý.** F1 = 0,631 đo trước khi hiệu chỉnh. Sau hiệu chỉnh, F1 tại ngưỡng 0,5 là 0,552, vì xác suất được kéo về đúng tỷ lệ thật nên ít đơn vượt 0,5 hơn. Khả năng xếp hạng (PR-AUC) không đổi. Hệ thống dùng hai ngưỡng rủi ro ở trên, không dùng ngưỡng 0,5.

### 3.2. Thời điểm hủy: Decision Tree

**Bài toán.** Với đơn bị hủy, dự đoán hủy Sớm (trước hơn 30 ngày), Vừa (8 đến 30 ngày) hay Sát ngày (từ 7 ngày trở xuống hoặc không đến).

| Mô hình | Số cấu hình đã thử | macro-F1 train | **macro-F1 validation** | F1 Sớm | F1 Vừa | F1 Sát ngày | Log loss |
|---|---|---|---|---|---|---|---|
| **Decision Tree** (chọn) | 10 | 0,670 | **0,662** | 0,834 | 0,556 | 0,595 | 0,656 |
| Softmax Regression | 10 | 0,606 | **0,581** | 0,802 | 0,450 | 0,492 | 0,808 |
| Mốc (đoán theo tỷ lệ lớp) | 2 | 0,341 | **0,343** | 0,523 | 0,279 | 0,228 | 21,684 |

| So với | Chênh lệch | Khoảng tin cậy 95% | Kết luận |
|---|---|---|---|
| Softmax Regression | 0,081 | [0,062; 0,100] | tốt hơn rõ ràng |

**Vì sao chọn:**

- Decision Tree cao hơn ở cả ba lớp, nhiều nhất ở hai lớp khó là Vừa và Sát ngày.
- Bản chất bài toán có dạng ngưỡng. Đơn đặt trước không quá 7 ngày thì chỉ có thể hủy trong 7 ngày đó, tức chắc chắn là Sát ngày. Cây tìm ra đúng luật này: với lead_time ≤ 7,5, cả 1.054 đơn train đều là Sát ngày. lead_time chiếm 89% độ quan trọng của cây.
- Softmax chỉ tạo được ranh giới tuyến tính nên không biểu diễn được luật ngưỡng này. Mọi cấu hình đã thử chỉ đạt 0,56 đến 0,58.
- Xác suất của cây sát thực tế: P(Sát ngày) trung bình 0,198, tỷ lệ thật cũng là 0,198. Điều này quan trọng vì xác suất được nhân vào công thức tính tiền có thể mất. Các bản có cân bằng lớp đoán trung bình khoảng 0,27 nên bị loại.

**Lưu ý.** Mô hình vẫn bỏ sót hơn nửa số đơn hủy Sát ngày (recall 0,486), chủ yếu do nhầm sang lớp Sớm.

### 3.3. Cây luật nhóm rủi ro: Decision Tree

**Bài toán.** Chia đơn thành các nhóm bằng luật đọc được, để gắn mỗi nhóm với một hành động cho nhân viên.

Phần này không so sánh nhiều thuật toán. Decision Tree là thuật toán duy nhất trong các ứng viên sinh ra trực tiếp luật "nếu... thì...". Việc lựa chọn nằm ở kích thước cây:

| Cây | Số lá | F1 train | F1 validation |
|---|---|---|---|
| Sâu 3, lá ≥ 200 đơn | 8 | 0,476 | 0,475 |
| **Sâu 4, lá ≥ 200 đơn** (chọn) | 16 | 0,511 | **0,513** |
| Sâu 5, lá ≥ 50 đơn | 29 | 0,504 | 0,509 |

**Vì sao chọn cây sâu 4:** F1 cao nhất trong ba cây, chỉ 16 luật nên nhân viên đọc được, và mỗi luật dựa trên ít nhất 200 đơn nên tỷ lệ hủy của nhóm ổn định. Mô hình không cân bằng lớp để tỷ lệ hủy ở mỗi lá là tỷ lệ thật.

**Lưu ý.** F1 thấp hơn phần 3.1 là chủ ý. Phần 3.1 cần dự đoán chính xác, phần này cần luật ngắn để giải thích và hành động.

### 3.4. Dự báo số phòng có khách trước 7, 14 và 30 ngày: Ridge

**Bài toán.** Dự báo số phòng có khách của từng khách sạn trong một đêm, từ số phòng đang được giữ và lịch. Phần này dùng xác suất hủy của phần 3.1, nên cả ba mô hình ứng viên được train lại sau khi phần 3.1 chuyển sang Decision Tree.

**Trước 7 ngày**

| Mô hình | Số cấu hình đã thử | MAE train | **MAE validation** | RMSE | R² | Sai lệch TB |
|---|---|---|---|---|---|---|
| **Ridge** (chọn) | 8 | 8,29 | **7,63** | 10,25 | 0,952 | −3,25 |
| Lasso | 6 | 7,77 | **7,88** | 10,28 | 0,952 | −3,35 |
| Linear Regression | 3 | 7,78 | **8,03** | 10,54 | 0,950 | −3,85 |
| Mốc (số phòng đang giữ × tỷ lệ) | 2 | 12,43 | **11,39** | 14,32 | 0,907 | −1,88 |

| So với | Chênh lệch | Khoảng tin cậy 95% | Kết luận |
|---|---|---|---|
| Lasso | −0,25 | [−0,77; 0,24] | tốt hơn nhưng chưa chắc chắn |
| Linear Regression | −0,40 | [−0,93; 0,12] | tốt hơn nhưng chưa chắc chắn |

**Trước 14 ngày**

| Mô hình | Số cấu hình đã thử | MAE train | **MAE validation** | RMSE | R² | Sai lệch TB |
|---|---|---|---|---|---|---|
| **Ridge** (chọn) | 8 | 10,21 | **9,83** | 12,69 | 0,927 | −3,53 |
| Lasso | 6 | 11,51 | **10,31** | 13,20 | 0,921 | −2,49 |
| Linear Regression | 3 | 9,87 | **10,75** | 13,63 | 0,916 | −4,31 |
| Mốc (số phòng đang giữ × tỷ lệ) | 2 | 19,26 | **17,77** | 21,28 | 0,794 | −0,91 |

| So với | Chênh lệch | Khoảng tin cậy 95% | Kết luận |
|---|---|---|---|
| Lasso | −0,48 | [−1,66; 0,64] | tốt hơn nhưng chưa chắc chắn |
| Linear Regression | −0,93 | [−1,61; −0,28] | tốt hơn rõ ràng |

**Trước 30 ngày**

| Mô hình | Số cấu hình đã thử | MAE train | **MAE validation** | RMSE | R² | Sai lệch TB |
|---|---|---|---|---|---|---|
| **Ridge** (chọn) | 8 | 14,38 | **14,21** | 18,28 | 0,848 | −4,35 |
| Lasso | 6 | 15,12 | **14,87** | 19,03 | 0,835 | −4,36 |
| Linear Regression | 3 | 13,34 | **15,56** | 19,47 | 0,828 | −5,35 |
| Mốc (số phòng đang giữ × tỷ lệ) | 2 | 31,85 | **29,63** | 34,32 | 0,465 | −4,96 |

| So với | Chênh lệch | Khoảng tin cậy 95% | Kết luận |
|---|---|---|---|
| Lasso | −0,67 | [−1,21; −0,12] | tốt hơn rõ ràng |
| Linear Regression | −1,35 | [−2,96; 0,23] | tốt hơn nhưng chưa chắc chắn |

**Vì sao chọn:**

- Ridge có MAE thấp nhất ở cả ba mốc.
- Dữ liệu có đa cộng tuyến mạnh: số phòng đang giữ ở các mốc liền nhau tương quan 0,98 đến 0,99. Điều chuẩn L2 của Ridge chia trọng số cho các cột tương quan thay vì để hệ số dao động, nên hợp với dữ liệu này.
- Linear Regression có MAE train thấp hơn Ridge nhưng MAE validation cao hơn Ridge ở cả ba mốc. Điều này cho thấy điều chuẩn có ích.
- Lasso chỉ có lợi khi có nhiều cột thừa. Ở cấu hình tốt nhất, Lasso vẫn giữ 27/27 cột (7 ngày), 24/27 cột (14 ngày) và 27/27 cột (30 ngày), nên lợi thế chọn cột gần như không phát huy.
- Dùng chung một loại mô hình cho cả ba mốc giúp hệ thống đơn giản và dễ so sánh hệ số.

**Lưu ý.**

- Ridge vượt xa mốc nghiệp vụ, nhưng khoảng cách với Lasso và Linear nhỏ. Một số khoảng tin cậy chứa 0, vì validation chỉ có 362 dòng. Lý do chọn Ridge là nó tốt nhất một cách nhất quán ở cả ba mốc và phù hợp với đặc điểm dữ liệu, không phải vì vượt trội ở từng mốc.
- Mô hình có xu hướng đoán thấp hơn thực tế 3 đến 4 phòng.
- Validation chỉ gồm mùa thu và đông, nên sai số ở mùa cao điểm có thể khác.

### 3.5. Review cần phản hồi gấp: Logistic Regression

**Bài toán.** Phát hiện review khẩn (1 đến 2 sao) từ nội dung văn bản.

| Mô hình | Số cấu hình đã thử | PR-AUC train | **PR-AUC validation** | ROC-AUC | F1 | Precision | Recall | Log loss |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** (chọn) | 7 | 0,939 | **0,890** | 0,976 | 0,807 | 0,736 | 0,892 | 0,222 |
| Bernoulli NB | 13 | 0,911 | **0,799** | 0,957 | 0,745 | 0,774 | 0,718 | 0,976 |
| Mốc (luôn đoán tỷ lệ lớp) | 2 | 0,157 | **0,157** | 0,500 | 0,000 | 0,000 | 0,000 | 0,434 |

| So với | Chênh lệch | Khoảng tin cậy 95% | Kết luận |
|---|---|---|---|
| Bernoulli NB | 0,091 | [0,067; 0,118] | tốt hơn rõ ràng |

**Vì sao chọn:**

- Logistic có PR-AUC cao hơn rõ rệt, đồng thời cao hơn ở mọi chỉ số phụ trong bảng trừ precision.
- Bernoulli NB giả định các từ xuất hiện độc lập với nhau. Giả định này không đúng với văn bản, khiến xác suất quá tự tin: log loss gấp hơn 4 lần Logistic.
- Bernoulli NB chỉ biết một từ có xuất hiện hay không. Logistic dùng TF-IDF nên phân biệt được từ quan trọng với từ phổ biến.
- Bernoulli NB overfit nhiều hơn: chênh train - validation 0,112, so với 0,049 của Logistic.
- Logistic dễ giải thích. Các từ đẩy về phía khẩn mạnh nhất gồm "not", "told", "worst", "dirty", "rude"; đẩy ngược lại gồm "great", "excellent", "loved".

**Sau khi chọn.** Ngưỡng 0,495 được chọn trên validation để bắt được ít nhất 90% review khẩn. Tại ngưỡng này recall là 0,900, precision 0,733, và 19,3% review được gắn cờ.

### 3.6. Cảm xúc ba mức: Softmax Regression

**Bài toán.** Phân loại review thành Tiêu cực, Trung lập, Tích cực.

| Mô hình | Số cấu hình đã thử | macro-F1 train | **macro-F1 validation** | F1 Tiêu cực | F1 Trung lập | F1 Tích cực | Accuracy | Log loss |
|---|---|---|---|---|---|---|---|---|
| **Softmax Regression** (chọn) | 6 | 0,875 | **0,718** | 0,804 | 0,424 | 0,925 | 0,852 | 0,420 |
| Multinomial NB | 13 | 0,826 | **0,692** | 0,755 | 0,412 | 0,910 | 0,821 | 1,628 |
| Mốc (đoán theo tỷ lệ lớp) | 2 | 0,330 | **0,332** | 0,155 | 0,112 | 0,728 | 0,569 | 15,548 |

| So với | Chênh lệch | Khoảng tin cậy 95% | Kết luận |
|---|---|---|---|
| Multinomial NB | 0,025 | [0,006; 0,045] | tốt hơn rõ ràng |

**Vì sao chọn:**

- Softmax có macro-F1 cao nhất, cao hơn ở cả ba lớp.
- Giống phần 3.5, Multinomial NB giả định các từ độc lập nên xác suất quá tự tin, log loss gấp gần 4 lần Softmax.
- Cân bằng trọng số lớp và cho mô hình hội tụ đủ giúp Softmax nhận ra lớp Trung lập. Với tham số mặc định, F1 lớp này chỉ 0,108; sau khi chỉnh là 0,424.

**Lưu ý.**

- Đây là phần overfit rõ nhất: train 0,875, validation 0,718. Tăng điều chuẩn làm giảm chênh lệch nhưng điểm validation cũng giảm (0,711 và 0,704), nên cấu hình này vẫn được giữ.
- Lớp Trung lập khó với cả hai mô hình, vì review 3 sao thường vừa khen vừa chê.

### 3.7. Dự đoán số sao: Lasso

**Bài toán.** Ước lượng số sao (1 đến 5) từ nội dung review.

| Mô hình | Số cấu hình đã thử | MAE train | **MAE validation** | RMSE | R² | Sai lệch TB |
|---|---|---|---|---|---|---|
| **Lasso** (chọn) | 5 | 0,410 | **0,501** | 0,670 | 0,705 | 0,007 |
| Ridge | 6 | 0,423 | **0,507** | 0,679 | 0,696 | 0,058 |
| Linear Regression | 6 | 0,466 | **0,518** | 0,682 | 0,694 | −0,038 |
| Mốc (luôn đoán trung vị) | 2 | 0,932 | **0,931** | 1,234 | −0,002 | 0,048 |

| So với | Chênh lệch | Khoảng tin cậy 95% | Kết luận |
|---|---|---|---|
| Ridge | −0,006 | [−0,009; −0,004] | tốt hơn rõ ràng |
| Linear Regression | −0,017 | [−0,021; −0,012] | tốt hơn rõ ràng |

**Vì sao chọn:**

- Lasso có MAE và RMSE thấp nhất, trung bình lệch khoảng nửa sao. Luôn đoán trung vị thì lệch 0,93 sao.
- Chênh lệch với Ridge nhỏ (0,006 sao) nhưng ổn định khi lấy mẫu lại.
- Dự đoán của Lasso gần như không lệch về một phía (sai lệch trung bình 0,007 sao).
- Hệ số dùng để giải thích: "excellent", "great", "fantastic" kéo điểm lên; "worst", "rude", "terrible" kéo điểm xuống.

**Lưu ý.** Lasso ở đây được chọn vì sai số thấp nhất, **không phải** vì khả năng chọn lọc từ. Ở mức điều chuẩn tốt nhất, cả 10.000 hệ số đều khác 0. Điều chuẩn mạnh hơn có loại bớt từ nhưng sai số tăng.

### 3.8. Chủ đề phàn nàn: PCA

**Bài toán.** Tìm các chủ đề chính trong review 1 đến 2 sao. Không có nhãn, nên đây là học không giám sát.

PCA là thuật toán không giám sát duy nhất trong các ứng viên. Việc lựa chọn nằm ở số thành phần và số từ:

| Số từ | Số thành phần | Phương sai giải thích (validation) |
|---|---|---|
| 2.000 | 6 | 0,040 |
| 2.000 | 8 | 0,047 |
| 2.000 | 10 | 0,051 |
| **1.000** | **8** (chọn) | **0,061** |
| 1.000 | 10 | 0,068 |

**Vì sao chọn 8 thành phần:** thêm thành phần thì phương sai giải thích luôn tăng, nên không thể chọn theo điểm cao nhất. Khi xem các từ đặc trưng, thành phần 9 và 10 trộn lẫn nhiều ý và khó đặt tên. Giới hạn 1.000 từ giúp bỏ các từ hiếm.

**Lưu ý.**

- Tám thành phần chỉ giữ khoảng 6% phương sai. Kết quả này phù hợp để gợi ý chủ đề, không đủ để tóm tắt toàn bộ nội dung review.
- Điểm của bản 1.000 từ và 2.000 từ tính trên hai ma trận khác nhau nên không so trực tiếp được.
- Quyết định về số thành phần có phần chủ quan. Các chủ đề hiện mang tên PC1 đến PC8, chưa được đặt tên.

### 3.9. Chủ đề kéo điểm xuống: Logistic Regression

**Bài toán.** Từ điểm 8 chủ đề của phần 3.8, xác định chủ đề nào làm tăng khả năng review bị đánh giá thấp.

| Mô hình | Số cấu hình đã thử | macro-F1 train | **macro-F1 validation** | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** (chọn) | 4 | 0,712 | **0,719** | 0,594 | 0,838 | 0,463 | 0,666 |
| Decision Tree | 7 | 0,723 | **0,703** | 0,461 | 0,800 | 0,474 | 0,544 |
| Mốc (đoán theo tỷ lệ lớp) | 2 | 0,501 | **0,497** | 0,156 | 0,497 | 0,152 | 0,160 |

| So với | Chênh lệch | Khoảng tin cậy 95% | Kết luận |
|---|---|---|---|
| Decision Tree | 0,016 | [−0,003; 0,034] | tốt hơn nhưng chưa chắc chắn |

**Vì sao chọn:**

- Logistic cao hơn ở macro-F1, và cao hơn nhiều ở PR-AUC (0,594 so với 0,461).
- Không overfit: điểm validation không thấp hơn train.
- Hệ số cho biết cả mức độ và **chiều** ảnh hưởng, trong khi độ quan trọng của cây chỉ cho biết mức độ. Hai chủ đề làm tăng khả năng khẩn mạnh nhất là PC6 (dirty, bed, worst) và PC2 (told, desk, said, called: làm việc với lễ tân). PC4 (service, staff, good, breakfast) làm giảm.

**Lưu ý.** Chênh lệch macro-F1 còn nhỏ và khoảng tin cậy có chứa 0, nên lý do chính là khả năng xếp hạng và việc hệ số có chiều. Đổi lại, phần này không còn cho ra luật dạng "nếu... thì...".

## 4. Các thuật toán không dùng trong hệ thống cuối

| Thuật toán | Đã thử ở | Lý do loại |
|---|---|---|
| Bernoulli NB | Review khẩn | PR-AUC thấp hơn Logistic 0,091, overfit và xác suất quá tự tin |
| Multinomial NB | Cảm xúc | macro-F1 thấp hơn Softmax 0,025, xác suất quá tự tin |
| Linear Regression | Dự báo phòng, số sao | Kém nhất trong ba mô hình hồi quy ở cả bốn bài, không có tham số điều chuẩn để giảm overfit |

Naive Bayes có ưu điểm là train rất nhanh và không cần chỉnh nhiều. Với 14.343 review train, tốc độ không phải là hạn chế nên độ chính xác được ưu tiên.

Ba thuật toán này đã được xóa khỏi code sau khi so sánh. Số liệu của chúng trong tài liệu này được ghi lại từ các lần train trước khi xóa.

## 5. Giới hạn chung

- **Điểm validation có thể hơi lạc quan.** Cùng một tập validation được dùng để chỉnh tham số, chọn mô hình, hiệu chỉnh xác suất và chọn ngưỡng. Tập test sẽ cho đánh giá khách quan hơn.
- **Khoảng tin cậy chỉ phản ánh sự ngẫu nhiên của tập validation.** Nó không tính đến việc cấu hình tốt nhất đã được chọn từ nhiều lần thử.
- **Chỉ một lần chia dữ liệu.** Thứ hạng của các mô hình sát điểm nhau có thể thay đổi với cách chia khác.
- **Kết quả chỉ đúng với các ứng viên đã thử.** Các mô hình khác như Random Forest hay Gradient Boosting không nằm trong phạm vi so sánh.

## 6. Cấu hình cuối

Các tham số không liệt kê giữ giá trị mặc định trong file `src/train_<thuật toán>.py`.

| Bài | Mô hình | Tham số khác mặc định | Run |
|---|---|---|---|
| `xac_suat_huy` | Decision Tree | `country_max_categories=31`, `criterion=entropy`, `max_depth=10`, `class_weight=balanced` | `decision_tree_20261224-151953-694200` |
| `thoi_diem_huy` | Decision Tree | `criterion=entropy`, `max_depth=6`, `min_samples_leaf=100` | `decision_tree_20261224-152654-546115` |
| `luat_rui_ro_huy` | Decision Tree | `max_depth=4`, `min_samples_leaf=200` | `decision_tree_20261224-151757-378848` |
| `du_bao_phong_k7` | Ridge | `learning_rate=0.01`, `epochs=1000`, `tol=1e-05`, `alpha=0.03` | `ridge_20261224-153420-139770` |
| `du_bao_phong_k14` | Ridge | `learning_rate=0.01`, `epochs=1000`, `tol=1e-05`, `alpha=0.03` | `ridge_20261224-153432-878977` |
| `du_bao_phong_k30` | Ridge | `learning_rate=0.01`, `epochs=1000`, `tol=1e-05`, `alpha=0.1` | `ridge_20261224-153434-866759` |
| `review_khan` | Logistic Regression | `sublinear_tf=True`, `learning_rate=0.5`, `tol=0.0001`, `class_weight=balanced` | `logistic_20261224-151838-283025` |
| `cam_xuc` | Softmax Regression | `learning_rate=0.5`, `tol=0.0001`, `class_weight=balanced` | `softmax_20261224-151754-998547` |
| `so_sao` | Lasso | `learning_rate=0.1`, `tol=0.0001`, `alpha=3e-05` | `lasso_20261224-152030-067102` |
| `chu_de_phan_nan` | PCA | `max_features=1000` | `pca_20261224-151948-427494` |
| `luat_chu_de` | Logistic Regression | `learning_rate=0.5`, `tol=1e-05`, `class_weight=balanced` | `logistic_20261224-152203-492859` |
