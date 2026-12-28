# Kết luận và hướng phát triển

## Những kết quả đã triển khai được

Nhóm đã xây dựng một ứng dụng desktop với hai chức năng hỗ trợ vận hành khách sạn và một giao diện riêng để huấn luyện mô hình. Quy trình gồm làm sạch dữ liệu, tạo nhãn, chia tập, xây dựng đặc trưng, huấn luyện, đánh giá, chốt mô hình và tích hợp vào ứng dụng desktop. Nhóm dùng NumPy để tự cài đặt phần học của sáu thuật toán: Decision Tree, Random Forest, Ridge Regression, Lasso Regression, Logistic Regression và Softmax Regression. Nhóm cũng cài đặt một mô hình baseline đơn giản. Các phép tiền xử lý đặc trưng chỉ được học trên tập train, còn bước hiệu chỉnh xác suất (Sigmoid Calibration) được học trên tập validation. Nhóm đã chọn chín mô hình cho bảy bài toán. Báo cáo trình bày cả kết quả trên tập train và tập validation, trong đó tập validation được dùng để so sánh và chọn cấu hình; bộ mô hình đang chốt chưa được chấm trên tập test.

Với đơn đặt phòng, mô hình xác suất hủy đạt F1 0,7029; sau Sigmoid Calibration, xác suất hủy trung bình và tỷ lệ hủy thực tế cùng bằng 0,2750 khi làm tròn bốn chữ số, với hai ngưỡng rủi ro 0,2557 và 0,6538. Mô hình thời điểm hủy đạt macro-F1 0,6985. Cây luật rủi ro sâu 4 và có 16 lá; theo quy tắc tỷ lệ hủy của lá từ 0,5 trở lên được tính là hủy, F1 validation là 0,5585, gần bằng 0,5595 trên train. Có 1 lá Cao với 662 đơn và tỷ lệ hủy 97,7%, 12 lá Trung bình và 3 lá Thấp.

Ba mô hình Ridge Regression ở mốc 7, 14 và 30 ngày có MAE 7,5915; 9,9171 và 14,3926 phòng trên 362 cặp khách sạn và đêm của validation; R² lần lượt là 0,9550; 0,9278 và 0,8464; biên an toàn là 18,78; 23,67 và 35,94 phòng. Mô hình đánh giá khẩn đạt PR-AUC 0,8698; ở ngưỡng triển khai (xấp xỉ 0,2016), recall là 0,9002, precision là 0,6722 và 17,95% đánh giá validation được gắn cờ. Mô hình cảm xúc đạt macro-F1 0,7325; mô hình số sao đạt MAE 0,4805 sao và R² 0,7114.

Ứng dụng vận hành có sáu màn hình. Trên giao diện huấn luyện, người dùng có thể chạy lưới, xem các chỉ số, ma trận nhầm lẫn, biểu đồ hàm mất mát và phần diễn giải trước khi chốt mô hình. Giao diện này không có nút chạy tập test. Bộ kiểm thử chống rò rỉ dữ liệu gồm 26 hàm kiểm thử với 34 trường hợp.

## Mức độ hoàn thành mục tiêu

@bang-muc-tieu đối chiếu kết quả với chín mục tiêu ở @muc-muc-tieu, theo đúng thứ tự. Các chỉ số trong bảng đều được tính trên tập validation.

Bảng: Mức độ hoàn thành các mục tiêu {#bang-muc-tieu cot=28,52,20}
| Mục tiêu | Kết quả trên tập validation hoặc trên hệ thống | Mức độ |
|---|---|---|
| 1. Hoàn thiện hai chức năng trên ứng dụng máy tính. | Ứng dụng vận hành có 6 màn hình, cung cấp rủi ro, tiền có thể mất, hành động, dự báo phòng, số đơn có thể nhận thêm, cờ khẩn, cảm xúc và số sao. | Đạt. |
| 2. Vượt baseline trên tập validation. | Cả tám mô hình có mô hình dummy đều vượt baseline: F1 0,7029 so với 0,0000; macro-F1 0,6985 so với 0,2321; MAE phòng 7,5915; 9,9171; 14,3926 so với 40,4178; PR-AUC 0,8698 so với 0,1340; macro-F1 cảm xúc 0,7325 so với 0,2816; MAE số sao 0,4805 so với 0,9043. Cây luật rủi ro không đặt mục tiêu với dummy mà so cấu hình sâu 4 (F1 0,5585) với cấu hình sâu 3 (F1 0,4681). | Đạt ở cả 8 mô hình có dummy; cây luật so với cấu hình sâu 3. |
| 3. Ước lượng và phân tầng rủi ro hủy. | F1 0,7029. Xác suất hủy trung bình sau hiệu chỉnh và tỷ lệ hủy thực cùng bằng 0,2750 khi làm tròn bốn chữ số. Trên validation, ngưỡng Thấp 0,2557 cho tỷ lệ hủy không quá 7% và ngưỡng Cao 0,6538 cho precision ít nhất 0,80. | Đạt trên tập validation; chưa chấm trên tập test. |
| 4. Phân loại thời điểm hủy. | Macro-F1 0,6985. F1 lớp Sớm, Vừa, Sát ngày lần lượt 0,8384; 0,5884; 0,6688. Xác suất hủy sát ngày trung bình sau hiệu chỉnh là 0,2041, gần tỷ lệ thực 0,1989. | Đạt một phần: lớp Vừa và recall lớp Sát ngày (0,5936) còn thấp. |
| 5. Xây dựng luật dễ áp dụng. | Cây sâu 4, 16 lá, mỗi lá ít nhất 200 đơn, không cân bằng lớp. Theo quy tắc tỷ lệ hủy của lá từ 0,5 trở lên tính là hủy, F1 validation 0,5585, chênh train 0,0010. Có 1 lá Cao, 12 Trung bình, 3 Thấp; đủ quy tắc gán hành động. | Đạt. |
| 6. Dự báo số phòng có khách và xác định biên an toàn. | MAE 7,5915; 9,9171; 14,3926 phòng; R² 0,9550; 0,9278; 0,8464; biên 18,78; 23,67; 35,94 phòng; sức chứa 225 và 184 phòng. | Đạt một phần: bias âm, từ −2,71 đến −4,29 phòng; validation chỉ có 362 cặp khách sạn và đêm thu–đông. |
| 7. Nhận diện đánh giá khẩn. | PR-AUC 0,8698 (baseline 0,1340). Ở ngưỡng triển khai (xấp xỉ 0,2016), recall là 0,9002, precision 0,6722, gắn cờ 17,95%. | Đạt mục tiêu recall trên validation; precision còn thấp; chưa chấm trên tập test. |
| 8. Phân loại cảm xúc và dự đoán số sao. | Cảm xúc: macro-F1 0,7325 (baseline 0,2816), accuracy 0,8255. Số sao: MAE 0,4805 (baseline 0,9043), R² 0,7114. | Đạt một phần: F1 lớp Trung lập 0,5167; chênh train – validation 0,0677. |
| 9. Kiểm soát rò rỉ dữ liệu. | 26 hàm kiểm thử (34 trường hợp); loại cột rò rỉ, chia theo nhóm đơn giống hệt, phân tầng theo nhãn, chia bảng theo đêm theo thời gian. | Đạt về quy trình; chưa có đánh giá độc lập trên tập test. |

## Những hạn chế còn tồn tại

1. Chưa có kết quả trên tập test cho bộ mô hình đang chốt. Nhóm dùng cùng tập validation để chọn siêu tham số, hiệu chỉnh xác suất, chọn ngưỡng và xác định biên an toàn. Vì nhiều lựa chọn cùng dựa trên một tập, điểm validation có thể cao hơn khi áp dụng cho dữ liệu mới. Với một lần chia cố định 70/15/15, nhóm chưa làm cross-validation và chưa có khoảng tin cậy.
2. Chênh lệch giữa train và validation: F1 của mô hình xác suất hủy giảm 0,1749; macro-F1 của mô hình thời điểm hủy giảm 0,0930; macro-F1 của mô hình cảm xúc giảm 0,0677; PR-AUC của mô hình đánh giá khẩn giảm 0,0334; MAE của mô hình số sao tăng nhẹ. Các mô hình này còn overfitting ở mức khác nhau.
3. Lớp khó: F1 lớp Trung lập 0,5167 so với lớp Tích cực 0,9109; F1 lớp Vừa 0,5884 và recall lớp Sát ngày 0,5936; precision của đánh giá khẩn 0,6722 nên danh sách gắn cờ vẫn có nhiều đánh giá không khẩn.
4. Thiên lệch theo mùa và rò rỉ gián tiếp: validation của bảng theo đêm chỉ có 362 cặp khách sạn và đêm thuộc mùa thu–đông; cả ba mô hình dự báo phòng đều dự báo thiếu, với bias từ −2,71 đến −4,29 phòng, và hệ thống chưa giới hạn dự báo theo sức chứa. Biên an toàn tính trên validation, sức chứa tính trên train. Bảng theo đêm chia theo thời gian nhưng xác suất hủy dùng cho số hủy dự kiến đến từ Random Forest học trên bảng đơn chia ngẫu nhiên theo nhóm; vì vậy chưa thể coi kết quả dự báo theo đêm là kiểm định theo thời gian của toàn bộ quy trình.
5. Với Regularization L1 rất nhỏ (α = 10⁻⁶), Lasso Regression giữ 10.004 trên 10.004 hệ số khác 0; mô hình số sao chưa chọn lọc được từ vựng nên khả năng giải thích còn hạn chế.
6. Phạm vi dữ liệu và cách dùng: dữ liệu đặt phòng chỉ gồm hai khách sạn trong giai đoạn 2015–2017; cột quốc gia có thể được cập nhật khi khách nhận phòng và nhóm chưa kiểm chứng được nguy cơ rò rỉ từ cột này. Với các đêm còn dưới 7 ngày, hệ thống dùng mô hình ở mốc 7 ngày. Mức rủi ro và hành động đề xuất trên cùng một đơn có thể khác nhau vì hai mô hình hoạt động độc lập. Mô-đun văn bản chỉ hỗ trợ tiếng Anh và áp dụng quy tắc cố định; xuất xứ của bộ 150.000 đánh giá chưa được ghi trong kho mã [cần bổ sung].

## Hướng cải tiến mô hình

1. Đánh giá độc lập và kiểm định nhiều lần. Sau khi cố định toàn bộ tham số, ngưỡng và biên an toàn, nhóm đề xuất đánh giá trên một tập dữ liệu mới chưa từng được xem và công bố riêng kết quả này. Trên dữ liệu phát triển, có thể dùng cross-validation theo nhóm cho bảng đơn và kiểm định trượt theo thời gian cho bảng theo đêm để ước lượng khoảng tin cậy.
2. Thu hẹp chênh lệch train – validation. Với các mô hình xác suất hủy, thời điểm hủy, cảm xúc và đánh giá khẩn, cần thử các mức Regularization L1 và L2 và độ phức tạp trung gian; với mô hình cây, giảm độ sâu hoặc tăng số mẫu tối thiểu ở mỗi lá. Việc bổ sung đặc trưng nên tập trung vào lớp Vừa, lớp Sát ngày và lớp Trung lập.
3. Kiểm soát thông tin tại thời điểm dự đoán. Cần ghi nhận thời điểm cập nhật cột quốc gia hoặc thử bỏ cột này; tính xác suất hủy ngoài mẫu cho các đơn tập train trước khi cộng số hủy dự kiến theo đêm; so sánh thêm với các baseline tính theo tỷ lệ đặt trước hoặc theo cùng kỳ năm trước.
4. Cải thiện dự báo phòng. Cần dữ liệu trải qua nhiều chu kỳ năm để validation bao phủ đủ bốn mùa; hiệu chỉnh bias âm, giới hạn dự báo theo sức chứa, xây dựng mô hình riêng cho khoảng dưới 7 ngày và ước lượng lại biên an toàn trên một giai đoạn khác.
5. Cải thiện từ vựng và diễn giải phản hồi. Với mô hình số sao, tăng Regularization L1 để chọn lọc từ vựng; phần xử lý văn bản cần mở rộng quy tắc chuẩn hóa lỗi chính tả và hỗ trợ nhiều ngôn ngữ.
6. Làm rõ thông tin trên giao diện và hoàn thiện tài liệu. Khi mức rủi ro và hành động khác nhau, ứng dụng cần thống nhất cách hiển thị hoặc giải thích căn cứ; ghi rõ các điểm công bố là điểm validation cho đến khi có đánh giá độc lập; bổ sung nguồn của bộ 150.000 đánh giá.
