# Chương 3. Mục 3.3: Minh họa hoạt động của mô hình — phần 3.3.1 và 3.3.2 (Random Forest)

## 3.3.1 Dự đoán xác suất hủy với Random Forest
**Đánh giá:** Đây là một trong những phần chạy tay chi tiết nhất của báo cáo: toàn bộ 8 đơn, mẫu Bootstrap của 3 cây, ngưỡng chia ở từng nút, lá, độ quan trọng, Soft Voting và ví dụ dòng 69 đều tính lại được; các bảng 3.9–3.22 khớp từng ô với dữ liệu, mã nguồn và mô hình đã chốt. Độ sâu rất tốt vì có cả bảng "mọi ngưỡng hợp lệ" lẫn lời giải cho từng nút. Điểm yếu là trình bày quá dài (13 trang, 14 bảng), nhiều bảng rộng lặp lại số liệu nên mạch chính khó theo dõi. Ngoài ra có vài chỗ cần làm rõ: quy tắc chọn khi hòa, ý nghĩa cột "Dòng", cột "Tỷ lệ", và phát biểu dùng 33% thay cho √n.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 26–38 | Toàn mục 3.3.1, từ Bảng 3.9 đến Bảng 3.22 | Trình bày dài, có 14 bảng và nhiều đoạn tính lại số đã có trong bảng; bảng "Mọi ngưỡng hợp lệ" rộng 9 cột nên khó theo dõi mạch chính (cây nào chia ở đâu) | Đếm được 14 bảng (3.9–3.22) trong 13 trang in (26–38); Bảng 3.14 và Bảng 3.18 chỉ có 1–2 dòng; số ngưỡng trong Bảng 3.12–3.18 được nhắc lại ở đoạn văn và Bảng 3.19, 3.20 | Gợi ý | Đưa các bảng "Mọi ngưỡng hợp lệ" đầy đủ (3.12, 3.13, 3.14, 3.16, 3.18) vào phụ lục; trong thân bài giữ bảng nút/lá, ngưỡng được chọn và Bảng 3.22; thêm một sơ đồ cây ngắn cho mỗi cây |

**Cần thêm:** Ghi rõ tiêu chí chọn 8 đơn train (Bảng 3.9 chỉ nêu "8 đơn thật" nên người đọc không biết vì sao chọn đúng các dòng 10216, 22641, 27705, 53632, 55135, 94337, 101212, 118552; dữ liệu xác nhận cả 8 dòng thuộc split train, nhãn gồm 5 đơn không hủy và 3 đơn hủy).
**Cần bớt:** Nên bỏ bớt các bảng ngưỡng trung gian nêu ở hàng 1 (chuyển phụ lục); gộp các câu tính lại p0, p1 của lá thuần đã suy trực tiếp từ bảng.
**Đoạn viết lại:** Không cần.

## 3.3.1 Mô tả dữ liệu đầu vào
**Đánh giá:** Bảng 3.9 khớp từng ô với bảng đơn đã làm sạch và Bảng 3.10 khớp cấu hình mô hình đã chốt lẫn cấu hình chạy tay, kể cả số đặc trưng 144 và nhóm quốc gia/đại lý. Trình bày rõ 7 đặc trưng rút gọn và lý do thu nhỏ tham số. Cần chỉnh ba chỗ diễn đạt: cột "Dòng" chưa nói là chỉ số dòng của bảng đơn sạch, dòng "Tiền xử lý: Như mô hình đã chốt" dễ gây hiểu nhầm là dùng đủ 144 đặc trưng, và câu nói "xét 33% ... thay cho √n" chưa đúng cho mọi cấu hình.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 27 | Bảng 3.9, cột "Dòng": "10216", "22641", ..., "118552" | Chưa nói đây là chỉ số dòng của bảng đơn đã làm sạch (0-based), không phải số dòng của CSV gốc; người đọc có thể tra nhầm dữ liệu | bookings_clean.parquet có 87.211 dòng (raw 119.390 dòng, src/clean.py:68-78); tại index 10216, 22641, 27705, 53632, 55135, 94337, 101212, 118552 các giá trị và nhãn khớp Bảng 3.9, đều split=train | Gợi ý | Thêm chú thích: "Dòng là chỉ số dòng (0-based) của bảng đơn sạch bookings_clean" |
| 2 | 28 | Bảng 3.10, dòng "Tiền xử lý": "Như mô hình đã chốt" | Dễ hiểu nhầm là mô hình chạy tay dùng đủ 144 đặc trưng, nhóm quốc gia 31 nhóm, mã đại lý 51 nhóm và đặc trưng lịch như mô hình chốt, trong khi mô hình nhỏ chỉ giữ 7 đặc trưng | models/final/xac_suat_huy__random_forest.json:5-11 cho them_dai_ly=true, them_lich=true, country_max_categories=31, agent_max_categories=51; transform của pipeline chốt có 144 đặc trưng (31 country + 51 agent + 47 one-hot còn lại + 15 số); Bảng 3.9 chỉ có 7 đặc trưng | Nên sửa | Ghi: "Giữ quy tắc mã hóa One-hot cho biến phân loại và giữ nguyên biến số; chỉ thu gọn còn 7 đặc trưng để tính tay" |
| 3 | 28–29 | "So với tài liệu môn học, cách cài đặt trong đề tài có thêm ... xét 33% số đặc trưng ở mỗi nút thay cho √n" | Diễn đạt như thể code luôn dùng 33% thay cho √n; thực tế đây là lựa chọn của cấu hình đã chốt, còn code mặc định √n và nhận nhiều tỷ lệ | src/train_random_forest.py:18 (DEFAULTS max_features="sqrt"), :21-22 (CHOICES gồm "sqrt", 0.2, 0.33, 0.5, None); models/final/xac_suat_huy__random_forest.json:13-14 max_features=0.33 | Nên sửa | "So với tài liệu môn học, cách cài đặt của đề tài có thêm trọng số cân bằng lớp, gộp cây bằng Soft Voting và hiệu chỉnh xác suất bằng Sigmoid Calibration; cấu hình đã chốt dùng 33% số đặc trưng ở mỗi nút (0,33) thay cho √n" |

**Cần thêm:** Chú thích cho cột "Dòng" (hàng 1) và một câu nói rõ số đặc trưng 144 gồm 31 nhóm quốc gia, 51 nhóm đại lý, 47 cột One-hot của 8 biến phân loại còn lại và 15 biến số (đã kiểm bằng transform của pipeline chốt).
**Cần bớt:** Không.
**Đoạn viết lại:** Thay đoạn từ "Các phép tính dùng số chưa làm tròn..." đến "... ở mô hình đã chốt" bằng: "Các phép tính dùng số chưa làm tròn, nên khi thay số đã hiển thị, chữ số cuối có thể lệch một đơn vị. So với tài liệu môn học, cách cài đặt của đề tài có thêm trọng số cân bằng lớp, gộp cây bằng Soft Voting và hiệu chỉnh xác suất bằng Sigmoid Calibration; cấu hình đã chốt dùng 33% số đặc trưng ở mỗi nút (max_features = 0,33) thay cho √n."

## 3.3.1 Bước 1: Tạo mẫu Bootstrap
**Đánh giá:** Bảng 3.11 khớp hoàn toàn: thứ tự 8 lượt rút của ba cây, đơn vắng mặt, số đơn khác nhau, tỷ lệ, số lượt theo lớp (m0/m1) và trọng số lớp (w0/w1) đều đúng khi tái hiện cơ chế sinh số ngẫu nhiên của src với hạt giống 28. Trọng số lớp đúng công thức cân bằng lớp. Chỉ có cột "Tỷ lệ" là hơi mơ hồ về cách tính và cách ghi.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 29 | Bảng 3.11, cột "Tỷ lệ": "87,5%", "75%", "62,5%" | Chưa nêu tỷ lệ gì; cách ghi khác Bảng 3.25 của 3.3.2 (ghi dạng 5/9 = 0,5556) nên người đọc phải suy ra | Số đơn khác nhau lần lượt 7, 6, 5 trên 8: 7/8 = 0,875; 6/8 = 0,750; 5/8 = 0,625; các giá trị rút lại khớp Bảng 3.11 | Gợi ý | Ghi "7/8 = 87,5%", "6/8 = 75%", "5/8 = 62,5%" và chú thích "Tỷ lệ = số đơn khác nhau / 8" |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.1 Bước 2: Dựng ba cây
**Đánh giá:** Các bảng 3.12–3.18 và toàn bộ lời giải từng nút khớp: ngưỡng, trọng số trái/phải, Entropy, IG, đặc trưng được rút và điều kiện dừng đều đúng với thuật toán trong src và kết quả chạy trực tiếp lớp RandomForest. Lời giải nêu rõ vì sao lá dừng (một lớp, không đủ 4 mẫu, hết ngưỡng). Hai điểm làm phần này khó theo dõi: quy tắc chọn khi nhiều cách chia hòa nhau không được nêu, và thứ tự xét nút (0, 1, 3, 4, 5, 6, 2) khác thứ tự mô tả nút trong đoạn văn; ngoài ra các bảng ngưỡng rất dài.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 29–34 | "Cây 1 có m0 = 5, m1 = 3. Các nút được xét theo thứ tự 0, 1, 3, 4, 5, 6, 2." | Thứ tự xét nút khác thứ tự mô tả các nút (đoạn sau mô tả lần lượt nút 0, 1, 2, 3, 4, 5, 6); nếu không nói rõ thì người đọc dễ gắn nhầm lần rút đặc trưng với nút | src/train_decision_tree.py:151,155-156,180-181 duyệt ngăn xếp theo chiều sâu, con trái trước; thứ tự xét sinh ra các cặp đặc trưng khớp Bảng 3.12–3.18 và Bảng 3.15/3.17 | Gợi ý | Thêm câu: "Các nút được đánh số theo thứ tự tạo khi dựng cây; thứ tự xét nút (ví dụ 0, 1, 3, 4, 5, 6, 2) là thứ tự duyệt ngăn xếp, dùng để xác định thứ tự rút đặc trưng" |
| 2 | 33 | Bảng 3.16: x3 ≤ 59,65 và x3 ≤ 124,525 cùng IG = 0,3113 nhưng chọn 59,65 | Thiếu quy tắc chọn khi hòa: bảng có hai ngưỡng đồng IG nhưng không nói vì sao chọn một ngưỡng; người tự tính không thể tái tạo lựa chọn | src/train_decision_tree.py:105 (argmax lấy vị trí đầu tiên, tức ngưỡng nhỏ hơn khi cùng đặc trưng), :111 (chỉ cập nhật khi gain > best + 1e-12, tức đặc trưng rút trước thắng khi khác đặc trưng), :163 (thứ tự rút đặc trưng); lựa chọn 59,65 trong báo cáo khớp đúng quy tắc này | Thiếu | Bổ sung: "Trong cùng một đặc trưng, nếu nhiều ngưỡng có IG bằng nhau thì chọn ngưỡng nhỏ hơn; nếu nhiều đặc trưng hòa nhau thì chọn đặc trưng được rút trước" |
| 3 | 30–34 | Bảng 3.12–3.18 "Mọi ngưỡng hợp lệ..." | Bảng rộng 9 cột, nhiều ô lặp lại; Bảng 3.14 chỉ 1 dòng, Bảng 3.18 chỉ 2 dòng; lời giải lại nhắc lại đúng các số đó nên phần chính bị loãng | 7 bảng ngưỡng cho 3 cây; Bảng 3.12–3.18 nằm trong 5 trang in (30–34) | Gợi ý | Đưa bảng ngưỡng đầy đủ vào phụ lục; giữ trong thân bài bảng tóm tắt nút và ngưỡng được chọn |

**Cần thêm:** Quy tắc chọn khi hòa (hàng 2) và quy ước thứ tự xét nút (hàng 1).
**Cần bớt:** Bớt các bảng ngưỡng đầy đủ khỏi thân bài (hàng 3).
**Đoạn viết lại:** Thay đoạn mở đầu "Tại mỗi nút, thuật toán rút ngẫu nhiên ... thì được gọi là Information Gain, ký hiệu IG:" bằng: "Tại mỗi nút, thuật toán rút ngẫu nhiên k = ⌊0,33 × 7⌋ = 2 đặc trưng để tìm cách chia. Trọng số lớp, tỷ trọng của lớp và Entropy tại nút S được tính với quy ước 0 log2 0 = 0: w_c = m / (K·m_c), p_c(S) = W_c(S) / W(S), H(S) = −Σ_{c=0}^{1} p_c log2(p_c). Ngưỡng t là trung điểm của hai giá trị liền kề a và b. Với mỗi đặc trưng, thuật toán chọn ngưỡng có IG lớn nhất (nếu hòa, chọn ngưỡng nhỏ hơn); sau đó chọn đặc trưng có IG lớn nhất trong các đặc trưng được rút (nếu hòa, giữ đặc trưng được rút trước). Khi độ đo là Entropy, mức giảm độ hỗn tạp G được gọi là Information Gain, ký hiệu IG: t = (a + b) / 2, IG(S, t) = H(S) − W(S_L) / W(S) H(S_L) − W(S_R) / W(S) H(S_R). Các nút được đánh số theo thứ tự tạo; thứ tự xét nút là thứ tự duyệt ngăn xếp (con trái trước), ví dụ cây 1 là 0, 1, 3, 4, 5, 6, 2."

## 3.3.1 Kết quả trung gian: ba cây và độ quan trọng của đặc trưng
**Đánh giá:** Bảng 3.19, 3.20 và 3.21 khớp từng ô: số nút chia, số lá, độ sâu, đặc trưng dùng để chia, trọng số và xác suất từng lá, độ quan trọng ở từng cây và trung bình đều đúng. Hai ví dụ "Thay số cho cây 1", "Thay số cho cây 2 và cây 3" khớp công thức và kết quả tính lại. Công thức độ quan trọng cũng đúng với cách cộng weighted gain rồi chuẩn hóa từng cây và lấy trung bình trong src. Không phát hiện sai lệch số.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.1 Bước 3: Tổng hợp xác suất bằng Soft Voting
**Đánh giá:** Công thức soft voting và Bảng 3.22 khớp hoàn toàn: xác suất từng lá, xác suất tổng hợp của 8 đơn, nhãn dự đoán và nhận xét cả 8 đơn đều dự đoán đúng. Ngưỡng 0,5 được dùng nhất quán cho các đơn (không có đơn nào có p̂1 = 0,5). Riêng câu phát biểu ngưỡng cần chính xác hơn so với phép argmax trong code.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 37 | "Nhãn dự đoán là 1 khi p̂1 ≥ 0,5." | Mô hình RandomForest dự đoán bằng argmax; với hai lớp xếp theo thứ tự 0, 1 thì p̂1 = 0,5 đúng bằng nhau sẽ chọn lớp 0 (tức nhãn 1 chỉ khi p̂1 > 0,5). Không ảnh hưởng kết quả 8 đơn vì không có giá trị nào bằng 0,5 | src/train_random_forest.py:96-97; 8 giá trị p̂1 tính lại: 0,8333; 0,0000; 0,2917; 0,6667; 0,6667; 0,3333; 0,2083; 0,0000 | Gợi ý | Ghi: "Nhãn dự đoán của mô hình nhỏ là lớp có xác suất lớn nhất (argmax); với hai lớp, đơn được dự đoán hủy khi p̂1 > 0,5 (ứng dụng dùng ngưỡng p̂ ≥ 0,5 ở mục 3.2.8)" |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Thay câu "Nhãn dự đoán là 1 khi p̂1 ≥ 0,5. Cả 8 đơn train đều được dự đoán đúng." bằng: "Nhãn dự đoán là lớp có xác suất lớn nhất (argmax); với hai lớp, đơn được dự đoán hủy khi p̂1 > 0,5. Cả 8 đơn train đều được dự đoán đúng."

## 3.3.1 Giải thích cách mô hình tạo ra kết quả đầu ra
**Đánh giá:** Ví dụ đơn ở dòng 69 khớp dữ liệu (quốc gia PRT, phân khúc Online TA, thực tế hủy) và khớp mô hình chạy tay: đi qua 3 cây cho p̂1 = 0,3333, dự đoán sai. Với mô hình đã chốt, các số liệu được tính lại đều khớp: xác suất thô 0,676831 (0,6768), hai tham số hiệu chỉnh a = −1,051297, b = 0,534019, kết quả hiệu chỉnh 0,5605, hai ngưỡng rủi ro 0,2648/0,6457 nên xếp mức Trung bình. Chỉ cần làm rõ ký hiệu "dòng 69".

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 37 (và 38) | "Ví dụ minh họa là đơn ở dòng 69 của tập validation" | Dễ hiểu thành dòng thứ 69 của tập validation (dòng thứ 69 của 13.090 dòng), trong khi thực tế là chỉ số dòng 69 trong bảng đơn sạch (0-based), đứng thứ 12 trong tập validation; cách ghi này không thống nhất với cột "Dòng" của Bảng 3.9 nếu không nói rõ | bookings_clean.parquet: index 69 có split=val, is_canceled=1, cancel_timing=Vua, adr=82, total_nights=2, country=PRT, market_segment=Online TA, total_of_special_requests=2, arrival_date_week_number=27, lead_time=63; đó là dòng thứ 12 trong 13.090 dòng validation | Nên sửa | Ghi "đơn có chỉ số dòng 69 trong bảng đơn sạch (thuộc tập validation)" |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Thay câu "Ví dụ minh họa là đơn ở dòng 69 của tập validation, có x = [63; 1; 82; 2; 27; 1; 2]." bằng: "Ví dụ minh họa là đơn có chỉ số dòng 69 trong bảng đơn sạch, thuộc tập validation, với x = [63; 1; 82; 2; 27; 1; 2]."

## 3.3.2 Phân loại thời điểm hủy với Random Forest
**Đánh giá:** Toàn bộ phần chạy tay 9 đơn, 3 cây Gini, 7 bảng ngưỡng, bảng lá, bảng nút, độ quan trọng, Soft Voting, hiệu chỉnh Sigmoid Calibration và phần ghép với Task 1 đều tính lại được; các bảng 3.23–3.39 khớp từng ô với dữ liệu, mã nguồn và mô hình đã chốt. Độ sâu và mức chi tiết tương tự 3.3.1. Nhược điểm cũng giống 3.3.1: dài (15 trang, 17 bảng), nhiều bảng ngưỡng lặp lại, thiếu quy tắc chọn khi hòa, và Bước 3 chưa có bảng tổng hợp Soft Voting trên 9 đơn như Task 1.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 38–52 | Toàn mục 3.3.2, từ Bảng 3.23 đến Bảng 3.39 | Dài 15 trang, 17 bảng; có bảng chỉ một dòng (Bảng 3.29, 3.32) và nhiều bảng ngưỡng lặp lại số đã có trong Bảng 3.34–3.36 | Đếm 17 bảng (3.23–3.39) trong 15 trang in (38–52); Bảng 3.29 và 3.32 mỗi bảng một dòng | Gợi ý | Tương tự 3.3.1: chuyển bảng ngưỡng đầy đủ sang phụ lục; giữ bảng nút (3.34–3.36), Bảng 3.33, 3.38 và phần ghép |

**Cần thêm:** Ghi rõ tiêu chí chọn 9 đơn train (đã kiểm cả 9 dòng thuộc split train, đều is_canceled=1; nhãn 2 Sát ngày, 4 Sớm, 3 Vừa).
**Cần bớt:** Bớt các bảng ngưỡng đầy đủ khỏi thân bài (hàng 1).
**Đoạn viết lại:** Không cần.

## 3.3.2 Mô tả dữ liệu đầu vào
**Đánh giá:** Quy tắc nhãn (Sát ngày: g ≤ 7 hoặc No-Show; Vừa: 8 ≤ g ≤ 30; Sớm: g > 30) đúng với src và Bảng 3.23 khớp từng ô với dữ liệu, kể cả g (số ngày hủy trước ngày đến) và phân bố 2 Sát ngày, 4 Sớm, 3 Vừa. Bảng 3.24 khớp cấu hình mô hình đã chốt (69 đặc trưng, 11 nhóm quốc gia, Gini, độ sâu 12, min_samples_leaf 2, class_weight balanced, voting soft, seed 42) và mô hình chạy tay. Cần chỉnh cách diễn đạt về hạt giống 20, về dòng "Tiền xử lý: Như mô hình đã chốt" và câu "xét 33% ... thay cho √n"; nên bổ sung chú thích cột "Dòng".

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 39 | Bảng 3.23, cột "Dòng": "8365", "10108", ..., "71093" | Chưa nói đây là chỉ số dòng của bảng đơn sạch (0-based), không phải số dòng CSV gốc (như Bảng 3.9) | bookings_clean.parquet: index 8365, 10108, 12887, 52177, 60131, 63085, 65932, 68173, 71093 đều split=train, is_canceled=1; các giá trị g, x1..x7 và nhãn khớp Bảng 3.23 | Gợi ý | Thêm chú thích "Dòng là chỉ số dòng (0-based) của bảng đơn sạch bookings_clean" |
| 2 | 40 | Bảng 3.24, dòng "Hạt giống ngẫu nhiên": "42", "20", "Đổi hạt giống để ba mẫu Bootstrap đều có đủ ba lớp và cả ba cây đều chia được" | Điều kiện nêu không xác định riêng hạt giống 20: nhiều hạt giống nhỏ hơn cũng thỏa (ví dụ 0, 1, 2, 3) nên người đọc không biết vì sao chọn 20 và không tái lập được tiêu chí chọn | Quét hạt giống 0–20 bằng đúng SeedSequence(seed).spawn(3) của src: seed 0 cho cả 3 mẫu Bootstrap đủ 3 lớp và cả 3 cây đều có nút chia (2, 2, 2 nút chia); seed 20 cũng thỏa (2, 2, 3 nút chia) | Nên sửa | Ghi "chọn hạt giống 20 (thỏa điều kiện cả ba mẫu Bootstrap đủ ba lớp và cả ba cây đều chia được; nhiều hạt giống khác cũng thỏa, ví dụ seed 0)" hoặc nêu thêm tiêu chí chọn cụ thể |
| 3 | 40 | Bảng 3.24, dòng "Tiền xử lý": "Gộp còn 11 nhóm quốc gia; không dùng mã đại lý và đặc trưng lịch", cột Chạy tay "Như mô hình đã chốt" | Dễ hiểu nhầm là mô hình chạy tay dùng đủ 69 đặc trưng; thực tế chỉ giữ 7 đặc trưng | models/final/thoi_diem_huy__random_forest.json:5-11 có country_max_categories=11, them_dai_ly=false, them_lich=false; transform của pipeline chốt có 69 đặc trưng (11 country + 47 one-hot + 11 số); Bảng 3.23 chỉ 7 đặc trưng | Nên sửa | Ghi: "Giữ quy tắc One-hot biến phân loại và giữ nguyên biến số; chỉ thu gọn còn 7 trong 69 đặc trưng để tính tay" |
| 4 | 40 | "So với tài liệu môn học, cách cài đặt trong đề tài có thêm ... xét 33% số đặc trưng ở mỗi nút thay cho √n" | Như hàng 3 của 3.3.1: chỉ cấu hình đã chốt dùng 0,33; code mặc định √n và hỗ trợ nhiều tỷ lệ | src/train_random_forest.py:18 (DEFAULTS max_features="sqrt"), :21-22 (CHOICES ... 0.2, 0.33, 0.5 ...); models/final/thoi_diem_huy__random_forest.json:13-14 max_features=0.33 | Nên sửa | "So với tài liệu môn học, cách cài đặt của đề tài có thêm trọng số cân bằng lớp, gộp cây bằng Soft Voting và hiệu chỉnh xác suất bằng Sigmoid Calibration; cấu hình đã chốt dùng 33% số đặc trưng ở mỗi nút (0,33) thay cho √n" |

**Cần thêm:** Chú thích cột "Dòng" (hàng 1).
**Cần bớt:** Không.
**Đoạn viết lại:** Thay đoạn từ "Các phép tính dùng số chưa làm tròn..." đến "... ở mô hình đã chốt" bằng: "Các phép tính dùng số chưa làm tròn, nên khi thay số đã hiển thị, chữ số cuối có thể lệch một đơn vị. So với tài liệu môn học, cách cài đặt của đề tài có thêm trọng số cân bằng lớp, gộp cây bằng Soft Voting và hiệu chỉnh xác suất bằng Sigmoid Calibration; cấu hình đã chốt dùng 33% số đặc trưng ở mỗi nút (max_features = 0,33) thay cho √n."

## 3.3.2 Bước 1: Tạo mẫu Bootstrap
**Đánh giá:** Bảng 3.25 khớp hoàn toàn: 9 lượt rút của ba cây theo đúng thứ tự, đơn vắng mặt, tỷ lệ số đơn khác nhau trên 9, số lượt theo lớp (m_c) và trọng số lớp (w_c) đều đúng khi tái hiện cơ chế sinh số ngẫu nhiên của src với hạt giống 20. Trọng số lớp cân bằng cho 3 lớp đúng công thức w_c = m / (K·m_c). Không phát hiện sai lệch số.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.2 Bước 2: Dựng ba cây độc lập
**Đánh giá:** Các bảng 3.26–3.32 và lời giải từng nút khớp: ngưỡng, trọng số 3 lớp, Gini, GG, đặc trưng được rút, điều kiện dừng và lựa chọn đều đúng với code và kết quả chạy trực tiếp lớp RandomForest. Công thức trọng số lớp, Gini và Gini Gain đúng với src, kể cả việc dùng trọng số chứ không dùng số mẫu. Thiếu quy tắc chọn khi nhiều cách chia hòa nhau; phần bảng ngưỡng cũng dài và lặp lại.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 42, 43, 45 | Bảng 3.26: x6 ≤ 0,5 và x2 ≤ 132,955 cùng GG = 0,3333 nhưng chọn x6; Bảng 3.27: x2 ≤ 132,955 và x3 ≤ 6 cùng GG = 0,5 nhưng chọn x2; Bảng 3.30: x1 ≤ 72,5 và x1 ≤ 105,5 cùng GG = 0,2476 nhưng chọn 72,5 | Thiếu quy tắc chọn khi hòa IG/GG: người đọc không biết vì sao chọn một trong các ngưỡng đồng điểm | src/train_decision_tree.py:105 (argmax lấy vị trí đầu tiên, tức ngưỡng nhỏ hơn khi cùng đặc trưng), :111 (chỉ cập nhật khi gain > best + 1e-12, tức đặc trưng rút trước thắng khi khác đặc trưng), :163 (rút đặc trưng theo rng.choice); ba lựa chọn trong báo cáo khớp đúng quy tắc này | Thiếu | Bổ sung: "Trong cùng một đặc trưng, nếu nhiều ngưỡng có GG bằng nhau thì chọn ngưỡng nhỏ hơn; nếu nhiều đặc trưng hòa nhau thì chọn đặc trưng được rút trước" |
| 2 | 42–46 | Bảng 3.26–3.32 "Mọi ngưỡng hợp lệ..." | Bảng ngưỡng chiếm 5 trang in, Bảng 3.29 và 3.32 chỉ có một dòng, số liệu lặp lại nhiều lần trong Bảng 3.34–3.36 và đoạn văn | 7 bảng ngưỡng cho 3 cây; Bảng 3.29 (1 dòng) và Bảng 3.32 (1 dòng) | Gợi ý | Chuyển các bảng ngưỡng đầy đủ sang phụ lục; thân bài giữ bảng nút và ngưỡng được chọn |

**Cần thêm:** Quy tắc chọn khi hòa (hàng 1).
**Cần bớt:** Bớt các bảng ngưỡng đầy đủ khỏi thân bài (hàng 2).
**Đoạn viết lại:** Thay đoạn "Trọng số lớp, tỷ trọng của lớp và chỉ số Gini tại nút S là: ... thì mức giảm độ hỗn tạp G được gọi là Gini Gain, ký hiệu GG:" bằng: "Trọng số lớp, tỷ trọng của lớp và chỉ số Gini tại nút S là w_c = m / (K·m_c), p_c(S) = W_c(S) / W(S), Gini(S) = 1 − Σ_{c=1}^{3} p_c(S)². Ngưỡng t là trung điểm của hai giá trị liền kề a và b. Với mỗi đặc trưng, thuật toán chọn ngưỡng có Gini Gain lớn nhất (nếu hòa, chọn ngưỡng nhỏ hơn); sau đó chọn đặc trưng có Gini Gain lớn nhất trong các đặc trưng được rút (nếu hòa, giữ đặc trưng được rút trước). Khi độ đo là Gini, mức giảm độ hỗn tạp G được gọi là Gini Gain, ký hiệu GG: t = (a + b) / 2, GG(S, t) = Gini(S) − W(S_L) / W(S) Gini(S_L) − W(S_R) / W(S) Gini(S_R)."

## 3.3.2 Bước 3: Tổng hợp ba cây theo Soft Voting
**Đánh giá:** Công thức Soft Voting và Bảng 3.33 khớp: xác suất từng lá và phân bố 3 lớp ở 10 lá đúng với kết quả chạy trực tiếp. Tuy nhiên mục này thiếu bảng tổng hợp xác suất sau Soft Voting trên 9 đơn train (Task 1 có Bảng 3.22), nên không thể hiện kết quả dự đoán của mô hình nhỏ trên 9 đơn; tính lại cho thấy cả 9 đơn đều được dự đoán đúng. Ngoài ra lá 6 của cây 3 có hai lớp cùng xác suất 0,5 nhưng bảng ghi lớp Sớm mà không giải thích quy tắc hòa.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 46–47 | Sau "Bước 3: Tổng hợp ba cây theo Soft Voting" và Bảng 3.33 không có bảng/câu tổng hợp xác suất trên 9 đơn train | Thiếu bảng tổng hợp Soft Voting như Bảng 3.22 của 3.3.1, nên không có trong báo cáo kết quả dự đoán của mô hình nhỏ trên 9 đơn | Tính lại với mô hình chạy tay (seed 20): xác suất tổng hợp (Sát ngày; Sớm; Vừa) lần lượt D1 [0,0000; 0,7778; 0,2222], D2 [0,0000; 0,7778; 0,2222], D3 [0,0000; 0,6111; 0,3889], D4 [0,0000; 0,1111; 0,8889], D5 [0,9333; 0,0000; 0,0667], D6 [0,2667; 0,1111; 0,6222], D7 [0,0000; 0,6667; 0,3333], D8 [0,6000; 0,3333; 0,0667], D9 [0,0000; 0,2778; 0,7222]; cả 9 đơn đều dự đoán đúng | Thiếu | Bổ sung bảng giống Bảng 3.22 (mỗi đơn: xác suất 3 lớp, lớp dự đoán, lớp thật) và câu "Cả 9 đơn train đều được dự đoán đúng" |
| 2 | 47 | Bảng 3.33, dòng cây 3 lá 6: "0 / 0,75 / 0,75", "0,0000", "0,5000", "0,5000", "Sớm" | Hai lớp Sớm và Vừa cùng xác suất 0,5 nhưng bảng ghi lớp Sớm mà không nêu quy tắc khi hòa | Code dùng argmax nên chọn chỉ số lớp đầu tiên; thứ tự lớp do np.unique là Sat_ngay, Som, Vua (src/train_random_forest.py:66,96-97; src/train_decision_tree.py:132,220-221), tương ứng thứ tự Sát ngày, Sớm, Vừa đang dùng trong mục | Gợi ý | Thêm chú thích: "Khi các lớp cùng xác suất, lớp đứng trước theo thứ tự Sát ngày, Sớm, Vừa được chọn" |

**Cần thêm:** Bổ sung bảng tổng hợp Soft Voting trên 9 đơn train (hàng 1).
**Cần bớt:** Không.
**Đoạn viết lại:** Thêm sau đoạn công thức Soft Voting: "Lấy trung bình ba vectơ xác suất theo từng lớp, thu được xác suất tổng hợp của 9 đơn train lần lượt là D1 [0,0000; 0,7778; 0,2222], D2 [0,0000; 0,7778; 0,2222], D3 [0,0000; 0,6111; 0,3889], D4 [0,0000; 0,1111; 0,8889], D5 [0,9333; 0,0000; 0,0667], D6 [0,2667; 0,1111; 0,6222], D7 [0,0000; 0,6667; 0,3333], D8 [0,6000; 0,3333; 0,0667] và D9 [0,0000; 0,2778; 0,7222] theo thứ tự Sát ngày; Sớm; Vừa. Chọn lớp có xác suất lớn nhất, cả 9 đơn train đều được dự đoán đúng."

## 3.3.2 Kết quả trung gian: ba cây và độ quan trọng của đặc trưng
**Đánh giá:** Bảng 3.34–3.37 khớp từng ô: số mẫu, trọng số 3 lớp, Gini, kết quả chia, số nút chia, độ sâu, độ quan trọng từng cây và trung bình đều đúng. Công thức độ quan trọng dùng GG khớp với cách cộng weighted gain và chuẩn hóa trong src; ví dụ tính tay cho cây 1 đúng. Không phát hiện sai lệch số.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.3.2 Giải thích cách mô hình tạo ra kết quả đầu ra
**Đánh giá:** Ví dụ dòng 69 khớp dữ liệu và khớp mô hình: vector [63; 82; 2; 1; 2; 1; 2], nhãn thật Vừa, đi qua 3 cây cho xác suất trung bình 0,2667; 0,1111; 0,6222 nên đoán Vừa đúng. Với mô hình đã chốt, xác suất thô [0,0953; 0,4129; 0,4918], các cặp a_c, b_c, s_c, r_c, q_c của Bảng 3.38 và kết quả sau hiệu chỉnh [0,0391; 0,5023; 0,4586] đều khớp; dự đoán đổi thành Sớm, khác xác suất thô và khác thực tế Vừa — báo cáo đã nêu đúng. Chỉ cần làm rõ cách gọi "dòng 69".

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 50 (và 51) | "Ví dụ minh họa là đơn ở dòng 69 của tập validation" | Như 3.3.1: dễ hiểu là dòng thứ 69 của tập validation, trong khi thực tế là chỉ số dòng 69 trong bảng đơn sạch (0-based), đứng thứ 12 của 13.090 dòng validation | bookings_clean.parquet: index 69 có split=val, cancel_timing=Vua, cancel_gap=15, adr=82, total_nights=2, deposit_type=No Deposit, is_canceled=1 | Nên sửa | Ghi "đơn có chỉ số dòng 69 trong bảng đơn sạch (thuộc tập validation)" |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Thay câu "Ví dụ minh họa là đơn ở dòng 69 của tập validation, có x = [63; 82; 2; 1; 2; 1; 2]." bằng: "Ví dụ minh họa là đơn có chỉ số dòng 69 trong bảng đơn sạch, thuộc tập validation, có x = [63; 82; 2; 1; 2; 1; 2]."

## 3.3.2 Ghép kết quả của Task 1 và Task 2
**Đánh giá:** Các giá trị ghép đều khớp với mô hình đã chốt và hàm ghép của đề tài: p = 0,5605 nên kết luận có hủy, thời điểm Sớm (q2 = 0,5023 lớn nhất), khả năng hủy sát ngày 0,0219, giá trị đơn 164, tiền nguy cơ mất 3,5940 EUR, mức rủi ro Trung bình và việc nên làm là gửi email/SMS nhắc xác nhận; Bảng 3.39 khớp từng ô. Kết quả cuối cùng đúng, nhưng biểu thức nhân in ra bị sai số và vài chỗ dùng từ/ngữ pháp cần chỉnh.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 51 | "Phép nhân dùng p_s chưa làm tròn: L = p_s × a × n = 0,0219 × 164,0000 = 3,5940" | Biểu thức số sai: 0,0219 × 164 = 3,5916, không phải 3,5940; kết quả 3,5940 chỉ đúng khi dùng p_s chưa làm tròn (0,021914657 × 164 = 3,5940038) | Tính lại từ models/final: p = 0,560489994, q1 = 0,039099106, p_s = 0,021914657, a×n = 164, L = 3,59400382 → 3,5940; 0,0219 × 164 = 3,5916 | Sai | Ghi "p_s = 0,560489994 × 0,039099106 = 0,021914657; L = 0,021914657 × 164 = 3,5940 EUR" |
| 2 | 51 | "Còn với câu hỏi vào thời điểm hủy, Trong ba xác suất q1 = 0,0391, q2 = 0,5023 và q3 = 0,4586..." | Viết hoa "Trong" giữa câu; dùng "vào" chưa đúng ngữ cảnh | ảnh trang p061 (trang in 51); văn bản van_ban/03.txt:510 | Nên sửa | "Còn với câu hỏi về thời điểm hủy, trong ba xác suất q1 = 0,0391, q2 = 0,5023 và q3 = 0,4586, giá trị lớn nhất là q2, nên thời điểm hủy là Sớm." |
| 3 | 51 | "Vào khả năng hủy sát ngày là tích của xác suất hủy và xác suất Sát ngày có điều kiện q1:" | "Vào" dùng sai ngữ cảnh, nên dùng "Về" hoặc bỏ | ảnh trang p061 (trang in 51); văn bản van_ban/03.txt:511 | Nên sửa | "Khả năng hủy sát ngày là tích của xác suất hủy và xác suất Sát ngày có điều kiện q1:" |
| 4 | 51 | "Với tiền nguy cơ mất, nếu đơn không thuộc loại cọc Non Refund nên tiền nguy cơ mất là tích của khả năng hủy sát ngày và giá trị của đơn." | Cặp "nếu ... nên ..." không đúng ngữ pháp và lặp "tiền nguy cơ mất" | ảnh trang p061 (trang in 51); văn bản van_ban/03.txt:512 | Nên sửa | "Nếu đơn không thuộc loại cọc Non Refund thì tiền nguy cơ mất bằng tích của khả năng hủy sát ngày và giá trị của đơn." |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Thay đoạn từ "Còn với câu hỏi vào thời điểm hủy..." đến "L = p_s × a × n = 0,0219 × 164,0000 = 3,5940" bằng: "Còn với câu hỏi về thời điểm hủy, trong ba xác suất q1 = 0,0391, q2 = 0,5023 và q3 = 0,4586, giá trị lớn nhất là q2, nên thời điểm hủy là Sớm. Khả năng hủy sát ngày là tích của xác suất hủy và xác suất Sát ngày có điều kiện q1: p_s = p × q1 = 0,5605 × 0,0391 = 0,0219. Nếu đơn không thuộc loại cọc Non Refund thì tiền nguy cơ mất bằng tích của khả năng hủy sát ngày và giá trị của đơn. Giá trị của đơn là a × n = 82 × 2 = 164. Phép nhân dùng p_s chưa làm tròn: p_s = 0,021914657; L = p_s × a × n = 0,021914657 × 164 = 3,5940 EUR."

## Phạm vi đã kiểm
- **Nguồn báo cáo đã đọc:** toàn bộ ảnh trang PDF p036–p062 (trang in 26–52) của `D:/ML/.ai/onni/tmp/e26f3344-106e-483a-8fc7-ed5015cf1c72/trang/pNNN.png`; đối chiếu với chữ trong `bao_cao/danh_gia_nguon/van_ban/03.txt` các đoạn [P425]–[P653]. Đã xem đủ 27 ảnh (p036–p062) và cropped lại các vùng công thức, bảng để đọc rõ.
- **Dữ liệu:** đối chiếu với `D:/ML/data/processed/bookings_clean.parquet` (87.211 dòng: 61.051 train, 13.090 validation, 13.070 test) và cấu trúc cột được tạo bởi `src/clean.py`.
  - Bảng 3.9: cả 8 dòng 10216, 22641, 27705, 53632, 55135, 94337, 101212, 118552 đều có split=train, đúng country, market_segment, đúng 7 đặc trưng và nhãn (3 đơn hủy, 5 đơn không hủy).
  - Bảng 3.23: cả 9 dòng 8365, 10108, 12887, 52177, 60131, 63085, 65932, 68173, 71093 đều split=train, is_canceled=1, đúng g (cancel_gap), deposit_type, 7 đặc trưng và nhãn (2 Sát ngày, 4 Sớm, 3 Vừa). Kiểm nhãn theo `src/labels.py:13-15` và `src/config.py:33-35`.
  - Dòng 69: là index 69 trong bảng đơn sạch, split=val, is_canceled=1, cancel_timing=Vua, cancel_gap=15, adr=82, total_nights=2, deposit_type=No Deposit, country=PRT, market_segment=Online TA, distribution_channel=TA/TO, lead_time=63, total_of_special_requests=2, arrival_date_week_number=27, total_guests=2; là dòng thứ 12 trong 13.090 dòng validation.
- **Mô hình và tham số:** đối chiếu `models/final/xac_suat_huy__random_forest.json` và `.pkl`, `models/final/thoi_diem_huy__random_forest.json` và `.pkl`, `models/runs/xac_suat_huy/random_forest_20261229-230402-213252.json`, `models/runs/thoi_diem_huy/random_forest_20261227-143500-938150.json`. Đã xác nhận: Task 1 n_features=144 (31 cột country, 51 cột agent, 47 cột One-hot của 8 biến phân loại còn lại, 15 biến số), 100 cây, max_features 0,33, criterion entropy, max_depth None, min_samples_split 2, min_samples_leaf 7, class_weight balanced, voting soft, random_state 42; Task 2 n_features=69 (11 country, 47 One-hot, 11 số), 100 cây, max_features 0,33, criterion gini, max_depth 12, min_samples_split 2, min_samples_leaf 2, class_weight balanced, voting soft, random_state 42.
- **Tính lại phần chạy tay:** viết script tạm trong thư mục scratchpad, tái hiện đúng cơ chế `SeedSequence(seed).spawn(3)`, `rng.integers`, `rng.choice`, `class_weight="balanced"`, impurity, tìm ngưỡng, dừng nút, importance và soft voting; đồng thời chạy trực tiếp lớp `RandomForest` của `src/train_random_forest.py` trên cùng 8×7 và 9×7 để so chéo. Kết quả: không có ô số nào lệch giữa báo cáo và tính lại. Các bảng đã tính lại:
  - 3.3.1: Bảng 3.9 (đối chiếu dữ liệu); 3.10 (đối chiếu json/params và đếm đặc trưng); 3.11 (bootstrap: rút 8 lượt, vắng mặt, số đơn khác nhau, tỷ lệ, m0/m1, w0/w1); 3.12–3.14 (mọi ngưỡng hợp lệ tại nút 0, 1, 4 cây 1: W trái/phải, Entropy, IG); 3.15–3.16 (cây 2: nút và mọi ngưỡng); 3.17–3.18 (cây 3: nút và mọi ngưỡng); 3.19 (số nút chia, lá, độ sâu, đặc trưng dùng); 3.20 (lá: trọng số, xác suất); 3.21 (độ quan trọng từng cây và trung bình); 3.22 (Soft Voting 8 đơn và nhãn dự đoán, đúng 8/8); các số trong P427–P519.
  - 3.3.2: Bảng 3.23 (đối chiếu dữ liệu); 3.24 (json/params, đếm đặc trưng); 3.25 (bootstrap 9 lượt, vắng mặt, tỷ lệ, m_c, w_c); 3.26–3.32 (mọi ngưỡng hợp lệ tại các nút của 3 cây: trọng số 3 lớp, Gini, GG); 3.33 (xác suất các lá); 3.34–3.36 (nút: số mẫu, trọng số, Gini, kết quả chia, gain); 3.37 (độ quan trọng từng cây và trung bình); 3.38 (Sigmoid Calibration cho dòng 69: a_c, b_c, p̂_c, s_c, r_c, q_c); 3.39 (ghép Task 1 và Task 2: p_s, giá trị đơn, tiền nguy cơ mất, mức rủi ro, việc nên làm); các số trong P526–P652.
  - Kiểm hạt giống: quét seed 0–28 cho Task 1, hạt giống 28 là hạt giống nhỏ nhất thỏa đồng thời: cả 3 mẫu Bootstrap đủ hai lớp, cả 3 cây đều chia được và cây 1 sâu ít nhất 3 tầng (khớp Bảng 3.10). Quét seed 0–20 cho Task 2: seed 20 thỏa điều kiện đã nêu nhưng không phải nhỏ nhất (seed 0, 1, 2, 3 cũng thỏa điều kiện "đủ ba lớp và cả ba cây đều chia được").
- **Đối chiếu mô hình đã chốt cho dòng 69:** nạp `models/final/*.pkl`. Task 1: xác suất thô 0,67683149 (báo cáo 0,6768); hệ số calibrator a = −1,051297379, b = 0,534019043 (báo cáo −1,051297; 0,534019); s = 0,739248 → 0,7392; a·s + b = −0,243151 → −0,2432; p = 0,560489994 → 0,5605. Ngưỡng rủi ro lấy từ JSON là 0,264843836 (0,2648) và 0,645684951 (0,6457); tính lại bằng `src.finalize.threshold_low_rate` và `threshold_for_precision` trên 13.090 đơn validation ra đúng hai giá trị này. Task 2: xác suất thô [0,0953171; 0,4128869; 0,4917961] theo thứ tự Sát ngày, Sớm, Vừa (báo cáo 0,0953; 0,4129; 0,4918), các cặp calibrator (−1,26573575; 0,27779008), (−1,27128267; −0,60840837), (−1,33895742; −0,01618494) (báo cáo −1,2657/0,2778; −1,2713/−0,6084; −1,3390/−0,0162), tính lại s_c, r_c, q_c cho đúng Bảng 3.38; q từ pkl là [0,0390991; 0,5023378; 0,4585631]. Ghép: p_s = 0,021914657 (0,0219), L = 3,59400382 (3,5940 EUR), mức rủi ro Trung bình, hàm `risk_level`, `money_at_risk`, `suggest_action` của `src/huy_phong.py:12-32` cho đúng kết quả báo cáo.
- **Công thức đối chiếu src:** Entropy `H(S) = −Σ p_c log2(p_c)` và Gini `1 − Σ p_c²` khớp `src/train_decision_tree.py:46-56`; trọng số lớp `w_c = m/(K·m_c)` khớp dòng 134-135; mức giảm hỗn tạp `G = H(S) − W(S_L)/W(S) H(S_L) − W(S_R)/W(S) H(S_R)` khớp dòng 100-104; ngưỡng trung điểm `(a+b)/2` khớp dòng 106-109; quy tắc chọn khi hòa khớp dòng 105, 111; độ quan trọng `I_j = Σ W(S)/W(S_0)·IG` (hoặc GG) rồi chuẩn hóa và lấy trung bình khớp dòng 165, 170, 193 và `src/train_random_forest.py:79`; Bootstrap khớp `src/train_random_forest.py:38-45,72-74`; Soft Voting khớp `src/train_random_forest.py:85-94`; rút đặc trưng khớp `src/train_decision_tree.py:163` và `_n_features_to_try` dòng 72-82 (33% của 7 = 2, 144 = 47, 69 = 22); dự đoán argmax khớp `src/train_random_forest.py:96-97`. `src/calibrate.py:4-8` chỉ ghi đè `predict` để giữ nhãn từ mô hình gốc; công thức sigmoid mà báo cáo dùng (`s = logit(p)`, `r = 1/(1+e^{a·s+b})`) tương đương `sklearn.calibration._SigmoidCalibration` (hàm predict là expit(−(a·T+b)) = 1/(1+e^{a·T+b})) và khớp đúng các hệ số lưu trong mô hình đã chốt; việc hiệu chỉnh Task 1 và Task 2 nằm ở `src/finalize.py:61-66,81-89`. Ngưỡng rủi ro và ngưỡng ứng dụng khớp `src/config.py:98-99,102` và `src/finalize.py:20-31`; ghép Task 1 và Task 2 khớp `src/huy_phong.py:39-48`; quy tắc nhãn thời điểm hủy khớp `src/labels.py:8-25`.
- **Chưa kiểm:** Không có con số nào trong 3.3.1 và 3.3.2 còn ở trạng thái CHƯA KIỂM. Chưa kiểm định dạng/trình bày của file Word gốc (số trang, font công thức MathType) vì chỉ đọc nguồn PDF/ảnh và văn bản đã trích; không chạy lại toàn bộ huấn luyện 100 cây (chỉ nạp mô hình đã chốt trong `models/final/`); không kiểm tra các mục 3.3.3–3.3.5 và phần 3.4 ngoài phạm vi được giao; không kiểm tra giao diện ứng dụng, chỉ đọc `app/mo_hinh.py:32-33` để xác nhận ứng dụng dùng ngưỡng rủi ro lưu trong JSON và hàm `huy_phong.predict_bookings`.
