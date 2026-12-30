# Kết luận và hướng phát triển

## Những kết quả đã triển khai được

Nhóm đã xây dựng một hệ thống hỗ trợ vận hành khách sạn gồm hai chức năng: quản lý đơn đặt phòng và phân tích đánh giá của khách. Hệ thống dùng chín mô hình cho bảy bài toán. Sáu thuật toán Decision Tree, Random Forest, Ridge, Lasso, Logistic và Softmax Regression đều do nhóm tự cài đặt bằng NumPy.

Quy trình đi từ làm sạch dữ liệu, chia tập, huấn luyện, chọn cấu hình đến hậu xử lý và đưa mô hình vào ứng dụng. Nhân viên có thể nhập một lô đơn hoặc một lô đánh giá để nhận danh sách ưu tiên, hoặc kiểm tra riêng từng trường hợp.

## Mức độ hoàn thành mục tiêu

@bang-muc-tieu đối chiếu kết quả trên tập validation với các mục tiêu nêu ở Chương 1.

Bảng: Mức độ hoàn thành các mục tiêu {#bang-muc-tieu cot=5,7.5,3.5}
| Mục tiêu | Kết quả trên tập validation | Mức độ |
|---|---|---|
| Nhóm Thấp có tỷ lệ hủy không quá 7%, nhóm Cao ít nhất 80% | Nhóm Thấp 6,99%, nhóm Cao 80,0% | Đạt |
| Dự đoán thời điểm hủy, trả về luật kèm gợi ý xử lý | macro-F1 0,6985; cây luật 47 lá, mỗi lá có một gợi ý | Đạt một phần: lớp Vừa còn yếu, cây còn nhiều lá |
| Dự báo số phòng tốt hơn baseline ở ba mốc | MAE 6,40; 8,08 và 12,80 phòng, baseline 40,42 phòng | Đạt |
| Nhận diện ít nhất 90% đánh giá khẩn | Recall 0,9002, precision 0,6722 | Đạt |
| Cảm xúc và số sao tốt hơn baseline | macro-F1 0,7393 so với 0,2816; MAE 0,4805 so với 0,9043 sao | Đạt |

## Những hạn chế còn tồn tại

- **Overfitting:** F1 của mô hình xác suất hủy giảm từ 0,8598 trên tập train xuống 0,7014 trên tập validation.
- **Các lớp ở giữa khó nhận diện:** lớp Vừa của thời điểm hủy và lớp Trung lập của cảm xúc có F1 thấp nhất trong từng bài toán.
- **Cây luật khó rà soát:** 47 lá là quá nhiều để nhân viên kiểm tra thủ công toàn bộ luật.
- **Đánh giá chưa độc lập:** cấu hình, ngưỡng và biên an toàn đều được chọn trên cùng tập validation. Các mô hình đã chốt chưa được chấm trên tập test, nên kết quả có thể lạc quan hơn thực tế.
- **Phạm vi dữ liệu hẹp:** dữ liệu chỉ có hai khách sạn và các đánh giá tiếng Anh. Tập validation của bài toán dự báo phòng chỉ gồm các đêm từ tháng 9 đến tháng 2.
- **Chia tập chưa thống nhất theo thời gian:** bảng theo đêm được chia theo thời gian, nhưng số hủy dự kiến lấy từ mô hình học trên các đơn chia ngẫu nhiên.

## Hướng cải tiến mô hình

- **Giảm overfitting cho Random Forest:** thử giới hạn độ sâu, tăng số mẫu tối thiểu mỗi lá và kiểm tra lại bằng cross-validation theo nhóm đơn.
- **Cải thiện lớp Vừa và lớp Trung lập:** xem lại các mẫu bị nhầm, bổ sung đặc trưng phân biệt hai lớp này và thử các mức trọng số lớp khác nhau.
- **Rút gọn cây luật:** tỉa các nhánh có cùng gợi ý xử lý để giảm số lá mà không làm thay đổi hành động đề xuất.
- **Đánh giá độc lập:** tách riêng một phần dữ liệu để hiệu chỉnh và chọn ngưỡng, sau đó chấm mô hình cuối cùng một lần trên tập test.
- **Mở rộng dữ liệu:** thu thập đơn của nhiều khách sạn trong nhiều năm, bổ sung sức chứa thật và đánh giá bằng tiếng Việt.
- **Chia theo thời gian cho toàn bộ quy trình:** huấn luyện mô hình xác suất hủy chỉ trên các đơn trước ngày quan sát rồi mới tính số hủy dự kiến cho bảng theo đêm.
