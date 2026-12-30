## Thảo luận

### Mô hình hoạt động tốt đến mức nào

Toàn bộ chín mô hình đều vượt xa ngưỡng baseline trên tập validation theo chỉ số chuyên biệt của từng bài toán. Ở nhóm hồi quy, mô hình dự báo số phòng tại mốc 7 ngày giải thích được gần như toàn bộ biến động thực tế ($R^2 = 0{,}9696$) với sai số dưới 7 phòng, còn mô hình số sao đạt sai số trung bình dưới nửa sao ($R^2 = 0{,}7114$). Ở nhóm phân loại, khả năng xếp hạng đạt mức cao ở bài toán đánh giá khẩn (PR-AUC 0,8698) và xác suất hủy (ROC-AUC 0,8923), trong khi hai bài toán ba lớp giải quyết được đáng kể bài toán mất cân bằng nhưng vẫn chịu sai số ở nhóm trung gian.

### Ưu điểm và hạn chế

Về ưu điểm, hệ thống sử dụng bộ chỉ số đánh giá sát với đặc thù lệch lớp và đơn vị nghiệp vụ, đóng gói trọn vẹn tiền xử lý trong pipeline để chống rò rỉ dữ liệu thống kê từ tập kiểm định, và cho phép đọc trực tiếp trọng số cũng như 47 luật ra quyết định. Sáu thuật toán lõi tự cài đặt giúp kiểm soát chặt quá trình hội tụ và cân bằng trọng số.

Về hạn chế, mô hình xác suất hủy vẫn còn tình trạng overfitting đáng kể khi F1 trên train đạt 0,8598 nhưng giảm xuống 0,7014 trên tập validation (chênh lệch 0,1585). Hai lớp thiểu số chuyển tiếp là lớp Trung lập của mô hình cảm xúc và lớp Vừa của mô hình thời điểm hủy có kết quả yếu nhất trong từng bài toán. Về mặt quy trình, tập validation được dùng chung cho nhiều bước từ chọn cấu hình, Sigmoid Calibration, xác định các ngưỡng rủi ro và ngưỡng khẩn cho đến tính biên an toàn, nên các điểm số báo cáo trên tập này có thể hơi lạc quan so với dữ liệu mới hoàn toàn. Ngoài ra, dữ liệu đơn chỉ đến từ hai khách sạn tại Bồ Đào Nha, nguồn gốc bộ đánh giá chưa được xác minh đầy đủ, và mô hình xác suất hủy dùng để tính hủy kỳ vọng cho bảng theo đêm được chia ngẫu nhiên theo cụm thay vì chia theo trình tự thời gian.

### Nguyên nhân của kết quả

Độ chính xác và các điểm yếu của từng mô hình gắn trực tiếp với tín hiệu thống kê trong dữ liệu đầu vào:

- **Bài toán hủy đơn và thời điểm hủy:** Với mô hình xác suất hủy, năm yếu tố quan trọng nhất gồm `lead_time` (0,1625), quốc gia `PRT` (0,1026), `adr` (0,0835), số yêu cầu đặc biệt (0,0661) và tuần đến trong năm (0,0607); cây luật rủi ro cũng dựa chủ yếu vào `PRT` (0,2451), yêu cầu đặc biệt (0,2107), `lead_time` (0,1805), phân khúc `Online TA` (0,1292) và cọc `Non Refund` (0,0528). Với thời điểm hủy, `lead_time` chiếm tới 0,5224 tổng độ quan trọng vì trực tiếp giới hạn khoảng thời gian khách có thể hủy (trung vị trên train là 130 ngày cho lớp Sớm, 35 ngày cho Vừa và 18 ngày cho Sát ngày). Do đó, lớp Sớm được nhận diện rất tốt, còn lớp Vừa nằm kẹp giữa hai ranh giới nên dễ bị nhầm sang Sớm.
- **Dự báo số phòng có khách:** Các hệ số chuẩn hóa lớn nhất của Ridge Regression nằm ở `log_otb` và số phòng đang giữ tại các mốc $k$, $k+7$ và $k+14$. Tương quan giữa lượng phòng giữ và số phòng có khách thực tế giảm từ 0,974 (7 ngày) xuống 0,952 (14 ngày) và 0,898 (30 ngày), giải thích trực tiếp vì sao sai số MAE tăng nhanh ở mốc xa.
- **Xử lý đánh giá văn bản:** Ở mô hình đánh giá khẩn, các từ khóa mang trọng số dương mạnh nhất là `"not"` (6,61), `"dirty"` (6,38) và `"rude"` (5,84), đối trọng với các từ khen có trọng số âm lớn như `"great"` (−8,80) và `"comfortable"` (−6,40). Với mô hình cảm xúc, lớp Trung lập phụ thuộc vào các từ trung tính hoặc từ nối dè dặt như `"average"`, `"however"` hay `"ok"` vốn xuất hiện lẫn trong cả các nhận xét khen và chê nhẹ, khiến ranh giới với lớp Tích cực bị mờ.

### Trường hợp tốt và chưa tốt

Các mô hình hoạt động tốt nhất trên những nhóm có tín hiệu phân tách rõ ràng: nhận diện đánh giá khẩn tại ngưỡng 0,2016 bao phủ được 90,02% phản hồi tiêu cực với tỷ lệ gắn cờ chỉ 17,95%; phân lớp Tích cực của bài toán cảm xúc đạt F1 0,9115; dự báo phòng ở mốc 7 ngày bám sát thực tế; và phân nhóm rủi ro Cao gom được 45,8% tổng số đơn hủy vào nhóm chỉ chiếm 15,7% lượng đơn với độ chính xác 80,0%.

Ngược lại, hiệu năng giảm mạnh ở các trường hợp giao thoa hoặc ngoại lai: lớp Trung lập chỉ đạt F1 0,5260 với 2.000 nhận xét Tích cực bị xếp nhầm sang Trung lập; lớp Vừa của thời điểm hủy chỉ đạt F1 0,5884 và có 142 đơn hủy Sát ngày bị dự đoán nhầm thành Sớm; dự báo phòng mốc 30 ngày vẫn có sai số cực đại lên tới 52,31 phòng; và mô hình số sao có sai số lớn nhất 3,66 sao ở các nhận xét pha trộn lời khen và lời chê.

### Khả năng áp dụng thực tế

Hệ thống đủ điều kiện hỗ trợ vận hành thực tế theo hướng gợi ý quyết định thay vì tự động hóa hoàn toàn. Bộ ba mô hình đơn đặt phòng giúp lễ tân ưu tiên liên hệ nhóm rủi ro Cao theo số tiền có thể mất và kiểm tra điều kiện cụ thể từ cây luật để chọn biện pháp nhắc xác nhận hoặc yêu cầu đặt cọc. Mô hình dự báo số phòng cung cấp ước lượng lượng phòng nhận thêm an toàn nhờ kết hợp sức chứa ước tính với biên an toàn, dù cần đối chiếu thêm với danh sách đơn thực tế vì bảng đặt phòng hiện tại không ghi nhận lại các đơn đã hủy trước ngày quan sát khi áp dụng trên lô dữ liệu đang hiệu lực.

Với phản hồi khách hàng, mô hình đánh giá khẩn giúp bộ phận chăm sóc khách hàng xử lý sớm khoảng 90% khiếu nại khẩn chỉ bằng việc rà soát gần 18% lượng đánh giá bị gắn cờ. Khi triển khai sang cơ sở khách sạn mới có phân bố thị trường, sức chứa hoặc ngôn ngữ đánh giá khác biệt, các ngưỡng quyết định, hiệu chỉnh xác suất và biên an toàn cần được hiệu chỉnh lại trên dữ liệu độc lập của chính cơ sở đó.
