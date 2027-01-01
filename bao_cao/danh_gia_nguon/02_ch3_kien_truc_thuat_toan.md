# Chương 3. Mô hình triển khai / đề xuất (mục 3.1, 3.2 và 3.4)

## 3.1 Kiến trúc tổng thể
**Đánh giá:** Mục 3.1 là tiêu đề mở đầu cho bốn tiểu mục 3.1.1–3.1.4, không có đoạn văn dẫn riêng trong báo cáo (trang 14). Cấu trúc bốn tiểu mục (sơ đồ, thành phần, luồng dữ liệu, mối quan hệ) trình bày mạch lạc, đúng template và sát với kiến trúc tách biệt hai luồng xử lý trong mã nguồn.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 14 | Tiêu đề mục 3.1 (không có đoạn dẫn trước 3.1.1) | Có thể bổ sung 1–2 câu mở đầu giới thiệu phạm vi bốn tiểu mục của kiến trúc tổng thể | `bc_pdf.txt` trang 14 | Gợi ý | Giữ nguyên hoặc thêm 1 câu dẫn ngắn nối sang 3.1.1 |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.1.1 Sơ đồ kiến trúc
**Đánh giá:** Mục này nêu rõ lý do tách hai luồng xử lý độc lập (không có khóa chung giữa dữ liệu đặt phòng và đánh giá) và minh họa bằng Hình 3.1 (6 tầng). Tuy nhiên, Hình 3.1 lược bớt một số đầu ra ở tầng Hậu xử lý (kết luận Có hủy của Task 1) và chỉ liệt kê ví dụ một số trường ở tầng Dữ liệu gốc nên dễ gây hiểu nhầm đó là toàn bộ đầu vào. Ở tầng Ứng dụng, phần mềm thực tế còn có thêm mục Hệ thống (trang Thông tin mô hình) ngoài hai chức năng dự đoán.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 14 | Hình 3.1, tầng Dữ liệu gốc (nhánh Đơn đặt phòng): "Ngày đến, giá, số đêm, loại cọc" | Chỉ nêu 4 trường minh họa nhưng không ghi chú đây là ví dụ, trong khi đầu vào thực tế gồm 21 trường nhập trên biểu mẫu đơn lẻ hoặc đầy đủ các cột của bảng đơn khi đọc CSV | `app/trang_huy_phong.py:30-54`, `src/features.py:42-76` | Gợi ý | Sửa nhãn phụ thành "Ví dụ: ngày đến, giá, số đêm, loại cọc..." |
| 2 | 14 | Hình 3.1, tầng Hậu xử lý (nhánh Dự đoán hủy phòng): "Mức rủi ro, khả năng hủy sát ngày, tiền nguy cơ mất, việc nên làm" | Thiếu kết luận "Có hủy không" (ngưỡng 0,5) và "Thời điểm hủy" (lớp có xác suất cao nhất) dù cả hai đều do `predict_bookings` tạo ra | `src/huy_phong.py:35-44` | Thiếu | Bổ sung "kết luận có hủy, thời điểm hủy" vào ô Hậu xử lý của nhánh Đơn đặt phòng |
| 3 | 14 | Hình 3.1, tầng Ứng dụng | Chưa thể hiện trang "Thông tin mô hình" trong nhóm Hệ thống của ứng dụng (chấp nhận được vì chú thích ghi "khi dự đoán", nên ghi chú thêm trong lời dẫn nếu cần) | `app/hotel_app.py:19-21`, `app/trang_mo_hinh.py:12-34` | Gợi ý | Giữ Hình 3.1 tập trung vào 2 luồng dự đoán, có thể nhắc trang Thông tin mô hình trong 3.1.2 hoặc 3.2.10 |

**Cần thêm:**
- Ghi rõ trong Hình 3.1 (tầng Dữ liệu gốc) rằng các trường liệt kê chỉ mang tính minh họa.
- Bổ sung đầu ra "kết luận có hủy, thời điểm hủy" vào ô Hậu xử lý nhánh đặt phòng của Hình 3.1.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần (chỉ cần chỉnh nhãn trong Hình 3.1).

## 3.1.2 Các thành phần chính
**Đánh giá:** Phần giải thích sự tách biệt giữa pipeline (biến đổi đặc trưng + mô hình) và tầng hậu xử lý là chính xác, phản ánh đúng thiết kế `sklearn.pipeline.Pipeline` trong `src/tasks.py` và các hàm nghiệp vụ trong `src/huy_phong.py`, `src/danh_gia.py`. Bảng 3.2 khớp 100% về tên nhãn, mô hình, số đặc trưng (144, 69, 10.004, 20.007, 20.000) và đầu ra với các tệp trong `models/final/`. Tuy nhiên, câu "Bốn mô hình đảm nhiệm năm task" dễ gây hiểu nhầm số lượng mô hình đã huấn luyện, và Bảng 3.1 còn sót một vài đầu ra ở tầng Hậu xử lý.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 15 | Bảng 3.1, hàng Hậu xử lý, cột Kết quả: "Thời điểm hủy, khả năng hủy sát ngày, mức rủi ro, tiền nguy cơ mất, việc nên làm hoặc cờ khẩn và cảnh báo mâu thuẫn" | Thiếu kết luận "Có hủy không" (nhánh đơn), cũng như "số sao, cảm xúc" đi cùng cờ khẩn và cảnh báo mâu thuẫn (nhánh đánh giá); đồng thời việc hiệu chỉnh xác suất (Sigmoid Calibration) thực chất đã được bọc bên trong tệp `.pkl` của Task 1 và Task 2 | `src/huy_phong.py:35-44`, `src/danh_gia.py:25-36`, `src/finalize.py:61-87` | Thiếu | Bổ sung "kết luận có hủy" và "số sao, cảm xúc" vào cột Kết quả của tầng Hậu xử lý trong Bảng 3.1 |
| 2 | 15 | [P333]: "Bốn mô hình đảm nhiệm năm task." | Diễn đạt dễ hiểu nhầm là chỉ có 4 mô hình được lưu, trong khi thực tế có 4 thuật toán tạo thành 5 mô hình huấn luyện riêng biệt (Random Forest được huấn luyện riêng cho Task 1 và Task 2) | `models/final/*.pkl` (5 tệp riêng), `src/config.py:109-112` | Nên sửa | Sửa thành "Bốn thuật toán được dùng để huấn luyện năm mô hình riêng cho năm task." |

**Cần thêm:**
- Bổ sung "kết luận có hủy" và "số sao, cảm xúc" ở hàng Hậu xử lý trong Bảng 3.1.
**Cần bớt:** Không.
**Đoạn viết lại:** (Thay câu đầu đoạn [P333], trang 15):
Bốn thuật toán được dùng để huấn luyện năm mô hình riêng cho năm task. Random Forest được huấn luyện riêng cho Task 1 (Có hủy không) và Task 2 (Thời điểm hủy) với hai nhãn và hai cấu hình khác nhau. Task 1 học trên cả đơn hủy và đơn không hủy. Task 2 chỉ học trên đơn đã hủy.

## 3.1.3 Luồng dữ liệu
**Đánh giá:** Hai luồng dữ liệu được mô tả chi tiết, theo đúng thứ tự xử lý từ đầu vào đến giao diện và khớp chặt với `src/clean.py`, `src/huy_phong.py`, `src/danh_gia.py`, `app/trang_huy_phong.py`, `app/trang_danh_gia.py`. Điểm chưa chính xác là báo cáo gán việc giới hạn số sao `[1, 5]` cho "Ứng dụng", trong khi phép cắt `ClipRegressor` nằm sẵn bên trong pipeline `so_sao__lasso.pkl`. Ngoài ra, một vài chi tiết triển khai thực tế của màn hình nhập một đơn (`FIXED` 6 trường bằng 0) chưa được nhắc tới.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 16 | [P337]: "Hệ thống chuẩn hóa mã bữa ăn và quốc gia, tính tổng số đêm, tổng số khách, các thông tin lịch và các cờ trẻ em, đại lý, công ty." | Hàm `add_derived` còn tính thêm `agent_id`, `adr_per_guest`, `total_price`, `previous_bookings`, `previous_cancel_rate` (dù các cấu hình chốt của Task 1–2 không chọn hai nhóm sau); riêng màn hình nhập một đơn gán cố định 6 trường (`babies`, `previous_bookings_not_canceled`, `is_repeated_guest` và 3 trường thay đổi sau đặt) bằng 0 | `src/clean.py:33-57`, `app/trang_huy_phong.py:55-56` | Thiếu | Nêu thêm các trường suy ra khác nếu muốn đầy đủ hoặc ghi chú màn hình kiểm tra một đơn gán cố định một số trường ít biến động bằng 0 |
| 2 | 17 | [P344]: "Ứng dụng giới hạn số sao dự đoán trong đoạn từ 1 đến 5, lấy cảm xúc có xác suất cao nhất và gắn cờ khẩn khi xác suất của Task 5 đạt ngưỡng 0,1366." | Việc giới hạn số sao trong đoạn `[1, 5]` được thực hiện ngay trong pipeline đã chốt của Task 3 (`ClipRegressor`) trước khi ra khỏi mô hình, không phải do tầng ứng dụng thực hiện sau đó | `src/tasks.py:132-135`, `src/features.py:143-154`, `models/final/so_sao__lasso.pkl` | Sai | Sửa thành "Pipeline Task 3 giới hạn số sao dự đoán trong đoạn từ 1 đến 5; ứng dụng lấy cảm xúc có xác suất cao nhất và gắn cờ khẩn khi xác suất của Task 5 đạt ngưỡng 0,1366." |
| 3 | 17 | [P345]: "Với một nhận xét, ứng dụng hiển thị tối đa 10 từ khóa hoặc đặc điểm có đóng góp lớn nhất theo giá trị tuyệt đối vào số sao." | Đóng góp hiển thị được tính bằng tích `x_j × coef_j` (chưa tính hệ số chặn) và kiểm tra từ điển chỉ áp dụng trên màn hình một nhận xét qua bộ từ vựng Task 4 (không kiểm tra khi đọc CSV hàng loạt) | `src/danh_gia.py:39-44`, `app/trang_danh_gia.py:42, 55, 92-108` | Gợi ý | Giữ nguyên hoặc chú thích thêm cách tính đóng góp là tích giá trị đặc trưng và hệ số hồi quy |

**Cần thêm:**
- Làm rõ phép cắt `[1, 5]` nằm trong pipeline Task 3 (`ClipRegressor`) chứ không phải ở tầng ứng dụng.
**Cần bớt:** Không.
**Đoạn viết lại:** (Thay đoạn [P344], trang 17):
Pipeline Task 3 giới hạn số sao dự đoán trong đoạn từ 1 đến 5; tầng xử lý sau mô hình lấy cảm xúc có xác suất cao nhất của Task 4 và gắn cờ khẩn khi xác suất của Task 5 đạt ngưỡng 0,1366 (0,136648 làm tròn 4 chữ số thập phân).

## 3.1.4 Mối quan hệ giữa các thành phần
**Đánh giá:** Các công thức (3.1), (3.2), ngưỡng phân mức rủi ro (`0,2648` và `0,6457`), Bảng 3.3 về việc nên làm và ba điều kiện kiểm tra mâu thuẫn đánh giá đều khớp hoàn toàn với mã nguồn (`src/huy_phong.py`, `src/danh_gia.py`, `src/config.py`) và tệp tham số `models/final/xac_suat_huy__random_forest.json`. Chỉ có một sai khác rất nhỏ về dấu gạch chéo trong một chuỗi của Bảng 3.3 và chưa giải thích rõ ngưỡng giá trị `0,2648` / `0,6457` được chọn từ đâu ở ngay mục này (mãi đến 3.2.8 mới nêu quy tắc chọn).

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 18 | Bảng 3.3, hàng Trung bình: "Gửi email hoặc SMS nhắc xác nhận" | Trong mã nguồn ghi là `"Gửi email / SMS nhắc xác nhận"` (chỉ khác ký tự phân cách, không sai nghĩa) | `src/huy_phong.py:26` | Gợi ý | Giữ nguyên câu chữ cho tự nhiên trong báo cáo hoặc thống nhất ký tự `/` nếu trích nguyên văn chuỗi giao diện |
| 2 | 17 | [P352]: "Ứng dụng xếp mức Thấp khi p ≤ 0,2648, mức Cao khi p ≥ 0,6457 và mức Trung bình khi p nằm giữa hai ngưỡng." | Giá trị số khớp chính xác đến 4 chữ số (`0,2648438...` và `0,6456849...`), nhưng chưa dẫn chiếu sang Bước 8 (mục 3.2.8) để người đọc biết nguồn gốc hai ngưỡng này | `models/final/xac_suat_huy__random_forest.json:63-66` | Gợi ý | Thêm cụm "(hai ngưỡng xác định trên tập validation ở Bước 8)" |

**Cần thêm:**
- Dẫn chiếu ngắn tới Bước 8 (mục 3.2.8) khi nêu hai ngưỡng `0,2648` và `0,6457`.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.2 Các bước triển khai
**Đánh giá:** Phần tổng quan 10 bước và Hình 3.2 trình bày rõ ràng toàn bộ vòng đời phát triển từ dữ liệu thô đến ứng dụng, khớp với cấu trúc kịch bản `src/` (`eda_*`, `clean`, `features`, `train_*`, `validate`, `finalize`, `test`) và `app/`. Tuy nhiên, thông tin về Bước 9 (tập test) trong đoạn [P362] và Hình 3.2 đã lỗi thời so với hiện trạng kho mã vì `python -m src.test` đã được chạy một lần vào lúc `2026-12-31 14:13` và đã sinh `docs/results_summary.md` cùng `models/final/test_metrics.json`. Ngoài ra, ô Bước 3 trong Hình 3.2 chưa nhắc đến việc tạo nhãn thời điểm hủy cho Task 2 và loại các cột rò rỉ.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 18 | [P362]: "Đến thời điểm viết báo cáo, các mô hình đã chốt chưa được đánh giá trên tập test; ứng dụng nạp trực tiếp các mô hình này." | Không còn đúng với hiện trạng kho mã: tập test đã được chạy một lần lúc `2026-12-31 14:13` và có đầy đủ kết quả trong `docs/results_summary.md` và `models/final/test_metrics.json` | `models/final/test_done.json:1`, `docs/results_summary.md:2`, `models/final/test_metrics.json` | Sai | Cập nhật lại câu thành các mô hình đã chốt được đánh giá độc lập một lần trên tập test và đồng thời được nạp trực tiếp vào ứng dụng |
| 2 | 19 | Hình 3.2, ô 9: "9. Đánh giá trên tập test / Đánh giá độc lập sau khi chốt (chưa thực hiện)" | Chú thích "(chưa thực hiện)" đã lỗi thời vì Bước 9 đã thực hiện xong một lần | `models/final/test_done.json:1`, `docs/results_summary.md` | Sai | Bỏ cụm "(chưa thực hiện)" trong ô 9 của Hình 3.2 |
| 3 | 19 | Hình 3.2, ô 3 (nhánh Đơn đặt phòng): "Loại đơn trùng và đơn không hợp lệ; tính số khách, số đêm, ngày đặt" | Thiếu việc gán nhãn `cancel_timing` (Task 2) và loại các cột rò rỉ (`reservation_status`, `reservation_status_date`, `assigned_room_type`, `agent`, `company`) trong `clean_bookings` | `src/clean.py:67-76`, `src/config.py:45-46` | Thiếu | Bổ sung "gán nhãn thời điểm hủy, loại cột rò rỉ" vào ô 3 nhánh Đơn đặt phòng của Hình 3.2 |

**Cần thêm:**
- Cập nhật trạng thái đã đánh giá tập test ở đoạn mở đầu [P362] và Hình 3.2.
- Bổ sung tạo nhãn thời điểm hủy và loại cột rò rỉ vào ô 3 của Hình 3.2.
**Cần bớt:**
- Xóa cụm `(chưa thực hiện)` trong ô 9 của Hình 3.2 và mệnh đề phủ định việc chạy test ở [P362].
**Đoạn viết lại:** (Thay đoạn [P362], trang 18):
Khâu đánh giá trên tập test và khâu đưa mô hình vào ứng dụng cùng sử dụng các pipeline đã chốt. Sau khi hoàn tất việc hiệu chỉnh xác suất và chọn ngưỡng trên tập validation, năm mô hình đã chốt được đánh giá độc lập một lần trên tập test để kiểm tra khả năng tổng quát hóa; đồng thời ứng dụng nạp trực tiếp các mô hình này để dự đoán trên dữ liệu mới.

## 3.2.1 Bước 1: Thu thập dữ liệu và xác định bài toán
**Đánh giá:** Mục này nêu đúng kích thước bộ Hotel Booking Demand (119.390 dòng, 32 cột), hai khách sạn (City Hotel, Resort Hotel), khoảng ngày đến (01/07/2015–31/08/2017), kích thước dữ liệu đánh giá (150.000 dòng, cột Review và Rating) và phân loại chính xác năm task theo ba nhóm bài toán. Riêng chi tiết "lấy mẫu phân tầng theo số sao từ bộ Hotel Reviews [5]" chưa thể tự kiểm từ dữ liệu trong máy vì kho dữ liệu gốc chỉ chứa tệp đã trích 150.000 dòng.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 19 | [P366]: "Dữ liệu đánh giá gồm 150.000 nhận xét tiếng Anh, lấy mẫu phân tầng theo số sao từ bộ Hotel Reviews [5]." | Tệp `tripadvisor_hotel_reviews.csv` hiện có đúng 150.000 dòng × 2 cột (`Review`, `Rating`), nhưng bộ gốc [5] trước khi lấy mẫu phân tầng không lưu trong `D:/ML/data/raw` nên quá trình lấy mẫu phân tầng từ [5] thuộc diện CHƯA KIỂM | `D:/ML/data/raw/tripadvisor_hotel_reviews.csv` (150.000 × 2), `D:/ML/data/raw` không có tệp gốc [5] | Gợi ý | Giữ nguyên nếu nhóm có nhật ký trích mẫu ngoài kho mã, hoặc ghi rõ tệp đầu vào của dự án là tập 150.000 đánh giá trích phân tầng theo số sao từ bộ Hotel Reviews [5] |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.2.2 Bước 2: Phân tích khám phá dữ liệu (EDA)
**Đánh giá:** Mọi con số trong đoạn văn, Hình 3.3 và Bảng 3.4 đều khớp hoàn toàn khi tính lại trực tiếp trên dữ liệu thô và dữ liệu đã chia tập (`D:/ML/data/raw`, `D:/ML/data/processed`) cũng như đối chiếu với `docs/eda_summary.md`. Nguyên tắc chỉ tính thống kê liên quan nhãn trên tập train được tuân thủ chặt chẽ. Tuy nhiên, phát hiện về `required_car_parking_spaces` trong Bảng 3.4 có thể gây hiểu nhầm nhỏ về lý do loại bỏ, và phần trình bày chưa nêu số dòng lỗi phủ định trong dữ liệu đánh giá.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 21 | Bảng 3.4, hàng 6: "Không có đơn nào yêu cầu chỗ đỗ xe bị hủy trên tập train" / "Loại trường này vì giá trị có thể thay đổi sau khi đặt" | Số liệu chính xác (`0` đơn hủy trong `5.133` đơn `required_car_parking_spaces ≥ 1` trên train), nhưng lý do cốt lõi trong `docs/eda_summary.md` là dấu hiệu cột này được cập nhật khi khách đã đến (rò rỉ thời gian), bên cạnh tính chất có thể thay đổi sau đặt | `docs/eda_summary.md:196-205`, kiểm tra lại trên `bookings_clean.parquet`: `0 / 5.133` | Nên sửa | Sửa cột Cách xử lý thành "Loại trường này vì có dấu hiệu được ghi lúc khách đến và có thể thay đổi sau khi đặt" |
| 2 | 21 | Bảng 3.4, phần Đánh giá | Bảng chỉ nêu thống kê từ `"not"` và tỷ lệ 1 sao, chưa nêu phát hiện từ EDA về 3.629 đánh giá (3,5%) trên tập train có dạng phủ định viết dính (`didnt`) hoặc lỗi mã hóa dấu nháy là căn cứ trực tiếp cho quy tắc làm sạch ở Bước 3 | `docs/eda_summary.md:247-249`, `src/eda_reviews.py:92-95` | Gợi ý | Có thể bổ sung 1 dòng tóm tắt phát hiện phủ định viết dính / lỗi mã hóa trong Bảng 3.4 nếu còn chỗ |

**Cần thêm:**
- Làm rõ lý do loại `required_car_parking_spaces` là dấu hiệu rò rỉ lúc nhận phòng / thay đổi sau đặt.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.2.3 Bước 3: Tiền xử lý dữ liệu
**Đánh giá:** Các quy tắc làm sạch, tạo nhãn (Bảng 3.5), tạo đặc trưng cố định (Bảng 3.6) và loại cột rò rỉ đều khớp với `src/clean.py`, `src/labels.py` và `src/config.py`. Các con số tổng đơn còn lại (`87.211`) và số đơn hủy (`23.993`) đã được xác nhận đúng. Tuy nhiên, có bốn lỗi dấu câu lặp lại ở đầu câu (dùng dấu phẩy rồi viết hoa ngay sau đó), thiếu mô tả quy tắc xử lý hai cột `agent` và `company`, và chưa nêu hai đặc trưng được `add_derived` tạo ra nhưng không dùng ở mô hình chốt.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 21–23 | [P378]: "Bước đầu là làm sạch, Hệ thống..."; [P380]: "Tiếp đến là tạo nhãn, Task 2..."; [P383]: "Bước tiếp theo tạo đặc trưng, Các quy tắc..."; [P387]: "Về loại cột rò rỉ, Các trường..." | Lỗi đánh máy/dấu câu ở cả 4 đoạn mở đầu ý: dùng dấu phẩy `,` rồi viết hoa chữ cái đầu vế sau | `van_ban/03.txt` [P378], [P380], [P383], [P387], `p031.png`, `p032.png`, `p033.png` | Nên sửa | Thay dấu phẩy sau cụm mở đầu bằng dấu hai chấm `:` hoặc dấu chấm `.` (ví dụ: "Bước đầu là làm sạch. Hệ thống...") |
| 2 | 21 | [P379]: "Các dạng “didn't” và “didnt” cùng chuyển thành “did not”." | Đúng với `normalize_text`, nhưng chưa nêu việc các dạng lỗi mã hóa như `didn__ç_é_` cũng được quy về `did not` và dấu gạch dưới bị thay bằng khoảng trắng | `src/clean.py:106-127`, chạy thử `normalize_text`: `didn't`, `didnt`, `didn__ç_é_` đều thành `did not` | Gợi ý | Bổ sung ngắn gọn "cũng như các lỗi mã hóa dấu nháy" vào câu này |
| 3 | 23 | Bảng 3.6, hàng 2 (Kênh đặt) và [P386] | Thiếu ghi chú `add_derived` còn tính `adr_per_guest`, `total_price`, `previous_bookings`, `previous_cancel_rate` nhưng cấu hình chốt không bật; ngoài ra, mã gốc `agent` và `company` cũng bị xóa sau khi chuyển thành cờ và `agent_id` | `src/clean.py:48-57, 73`, `src/config.py:46, 62-65` | Thiếu | Thêm câu ghi chú `agent` và `company` gốc được loại sau khi tạo đặc trưng đại diện |
| 4 | 23 | [P387]: "Cả sáu trường đều nằm ngoài tập đặc trưng dự đoán." | Đúng cho tập đặc trưng đi vào mô hình, nhưng về mặt kỹ thuật `booking_X` vẫn lấy cả 3 trường `CHANGEABLE_FEATURES` và bộ biến đổi `ColumnTransformer` sẽ bỏ qua chúng khi `changeable=False` | `src/features.py:48-66, 70`, `src/config.py:85-86` | Gợi ý | Giữ nguyên vì diễn đạt đúng kết quả cuối cùng, không cần sửa nếu không đi sâu chi tiết code |

**Cần thêm:**
- Nêu rõ `agent` và `company` gốc cũng bị loại bỏ sau khi đã chuyển thành `has_agent`, `agent_id`, `has_company`.
**Cần bớt:** Không.
**Đoạn viết lại:** (Thay 4 câu mở đầu ở [P378], [P380], [P383], [P387], trang 21–23):
- [P378]: Bước đầu là làm sạch. Hệ thống loại dòng trùng trên bảng đơn gốc, gộp mã bữa ăn `Undefined` vào `SC` và điền `Unknown` cho quốc gia bị thiếu. Khi tính số khách, hệ thống coi số trẻ em bị thiếu là 0. Sau khi loại các đơn không hợp lệ, dữ liệu còn 87.211 đơn, trong đó có 23.993 đơn hủy.
- [P380]: Tiếp đến là tạo nhãn. Task 2 chỉ có nhãn khi đơn đã hủy. Với đánh giá, cùng một số sao gốc xác định cả ba nhãn. Đánh giá 2 sao có cảm xúc Tiêu cực nhưng không mang nhãn khẩn.
- [P383]: Bước tiếp theo là tạo đặc trưng. Các quy tắc tạo đặc trưng chỉ cần dữ liệu của từng mẫu và từ điển cố định...
- [P387]: Về loại cột rò rỉ, các trường `reservation_status`, `reservation_status_date` và `assigned_room_type` có thể tiết lộ kết quả của đơn...

## 3.2.4 Bước 4: Chia tập train, validation và test
**Đánh giá:** Mọi tỷ lệ chia (70/15/15), `random_state = 42`, kỹ thuật gom nhóm các đơn trùng đặc trưng cơ bản rồi phân tầng theo 4 lớp, cùng toàn bộ số lượng mẫu từng tập (`61.051 / 13.090 / 13.070`, `16.792 / 3.600 / 3.601`, `105.000 / 22.500 / 22.500`) đều khớp 100% với `src/clean.py` và dữ liệu trong `D:/ML/data/processed/`. Diễn đạt ngắn gọn, rõ ràng và chính xác.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 23–24 | Toàn mục 3.2.4 | Không phát hiện sai lệch | `src/clean.py:79-97, 136-138`, kiểm tra `bookings_clean.parquet` và `reviews_clean.parquet` | Gợi ý | Giữ nguyên |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.2.5 Bước 5: Biến đổi đặc trưng
**Đánh giá:** Bảng 3.7 và hai đoạn thuyết minh mô tả chính xác cách `ColumnTransformer`, `OneHotEncoder`, `TfidfVectorizer` và `TextFeatures` chỉ học trên tập train rồi biến đổi cho validation/test/dữ liệu mới. Quy tắc xử lý nhãn mới (`infrequent_if_exist` so với `ignore`), `sublinear_tf` (Task 3 dùng `tf` gốc, Task 4 và 5 dùng `1 + ln f`) và chuẩn hóa z-score cho nhãn của Task 3 hoàn toàn khớp với `src/features.py`, `src/train_lasso.py` và các tệp `.pkl` đã chốt. Có thể bổ sung thêm số lượng nhóm giữ lại cụ thể của các cấu hình đã chốt (31, 51, 11) và ghi rõ `TextFeatures` dùng ngưỡng phân vị 99% trị tuyệt đối.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 24 | Bảng 3.7, hàng 1: "One-hot Encoding cho biến phân loại; gộp mã quốc gia ít gặp ở cả hai task và mã đại lý ít gặp ở Task 1" | Chưa nêu con số giữ lại của cấu hình đã chốt (Task 1 giữ 31 nhóm quốc gia và 51 nhóm đại lý; Task 2 giữ 11 nhóm quốc gia) | `models/final/xac_suat_huy__random_forest.json:6,9`, `models/final/thoi_diem_huy__random_forest.json:6`, kiểm tra `.pkl` | Gợi ý | Bổ sung ngắn gọn "(31 quốc gia, 51 đại lý ở Task 1; 11 quốc gia ở Task 2)" vào Bảng 3.7 hoặc đoạn bên dưới |
| 2 | 24 | [P397]: "Task 4 và Task 5 thay tần suất dương f bằng 1 + ln f trước khi nhân với IDF." | Khớp `sublinear_tf=True` trong `sklearn` (`TfidfVectorizer`), ngoài ra mặc định vector TF-IDF còn được chuẩn hóa L2 theo từng dòng (nên nhắc thêm nếu cần đầy đủ, dù Bước 5 chỉ tóm tắt nét chính) | `models/final/cam_xuc__softmax.pkl`, `models/final/review_khan__logistic.pkl` (`sublinear_tf=True`, `norm='l2'`) | Gợi ý | Giữ nguyên hoặc thêm cụm "và chuẩn hóa L2 cho mỗi vectơ TF-IDF" |

**Cần thêm:** Không bắt buộc (có thể bổ sung số nhóm `31`, `51`, `11` để liên kết mượt với Bảng 3.2 và mục 3.3).
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.2.6 Bước 6: Huấn luyện mô hình
**Đánh giá:** Trình tự 5 bước huấn luyện (Dummy, Random Forest, Mini-batch GD + Momentum, chấm train, lưu run) và đoạn giải thích về cân bằng lớp, cách chọn trọng số epoch cuối khi không phân kỳ đều khớp chính xác với `src/fit.py`, `src/train_dummy.py`, `src/train_random_forest.py`, `src/train_lasso.py`, `src/train_softmax.py` và `src/train_logistic.py`.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 24–25 | [P405]: "Task 1, Task 2 và Task 4 dùng trọng số lớp để xử lý mất cân bằng. Với ba mô hình văn bản, cấu hình đã chốt giữ trọng số của epoch cuối khi dừng bình thường. Chỉ khi hàm mục tiêu phân kỳ, thuật toán mới khôi phục bộ trọng số tốt nhất đã lưu." | Đúng với `early_stopping=False` ở cả 3 mô hình văn bản đã chốt; tuy nhiên có thể nói rõ thêm rằng khi `early_stopping=True` (nếu cấu hình thử nghiệm có bật) thì thuật toán cũng khôi phục bộ trọng số tốt nhất trên holdout | `src/train_lasso.py:177`, `src/train_softmax.py:203`, `src/train_logistic.py:205` | Gợi ý | Giữ nguyên (vì câu đang nói về "cấu hình đã chốt", tất cả đều có `early_stopping=False`) |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.2.7 Bước 7: Đánh giá trên tập validation và tinh chỉnh
**Đánh giá:** Bảng 3.8 về chỉ số chính cho năm task và cơ chế đánh giá trên xác suất chưa hiệu chỉnh (ngưỡng 0,5 cho phân loại nhị phân) khớp hoàn toàn với `src/tasks.py`, `src/validate.py` và `src/metrics.py`. Tuy nhiên, danh sách các siêu tham số được liệt kê là "thay đổi" khi thử nghiệm chưa phản ánh hết các yếu tố thực tế đã thay đổi trong `docs/validation_summary.md`.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 25 | [P410]: "Các cấu hình thử nghiệm thay đổi số mẫu tối thiểu mỗi lá, độ sâu của cây, kích thước từ vựng hoặc hệ số phạt." | Trong nhật ký validation thực tế, ngoài các tham số trên, nhóm còn thử nghiệm thay đổi hàm đánh giá độ hỗn tạp (`gini`/`entropy`), cách gộp phiếu (`hard`/`soft`), số nhóm quốc gia/đại lý, nhóm đặc trưng bổ sung, lịch giảm learning rate, `sublinear_tf` và `class_weight` | `docs/validation_summary.md:5-50` | Thiếu | Mở rộng câu liệt kê để phản ánh đủ các nhóm tham số đã thử nghiệm (ví dụ thêm cách gộp phiếu, tiêu chuẩn chia nút, đặc trưng bổ sung, cân bằng lớp và lịch learning rate) |

**Cần thêm:**
- Bổ sung các siêu tham số và nhóm đặc trưng khác thực sự đã được thử nghiệm trong `docs/validation_summary.md`.
**Cần bớt:** Không.
**Đoạn viết lại:** (Thay câu thứ hai của đoạn [P410], trang 25):
Các cấu hình thử nghiệm thay đổi các tham số như số mẫu tối thiểu mỗi lá, độ sâu của cây, tiêu chuẩn chia nút, cách gộp phiếu (Hard/Soft Voting), kích thước từ vựng, các nhóm đặc trưng bổ sung, trọng số lớp, hệ số phạt và lịch điều chỉnh learning rate.

## 3.2.8 Bước 8: Hậu xử lý và chốt mô hình
**Đánh giá:** Cách chọn các tham số hậu xử lý trên tập validation (Sigmoid Calibration cho Task 1 và Task 2; ngưỡng Thấp `≤ 7%` tỷ lệ hủy, ngưỡng Cao `≥ 80%` precision cho Task 1; ngưỡng khẩn `recall ≥ 90%` cho Task 5; không gộp validation vào train) khớp 100% với `src/finalize.py`. Có một điểm kỹ thuật đặc biệt trong `src/calibrate.py` (`CalibratedKeepLabel`) ở Task 2 mà báo cáo chưa nhắc tới: hàm `predict` của đối tượng đã chốt vẫn giữ nhãn thô khi tính `val`, còn ứng dụng (`src/huy_phong.py`) và `val_ung_dung` thì lấy `argmax` của xác suất sau hiệu chỉnh.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 26 | [P414]: "Task 2: Sigmoid Calibration hiệu chỉnh xác suất từng lớp trên các đơn đã hủy. Ứng dụng chọn lớp có xác suất sau hiệu chỉnh cao nhất." | Đúng với `src/huy_phong.py`, nhưng chưa nói rõ đối tượng mô hình chốt của Task 2 dùng lớp `CalibratedKeepLabel` nên khi gọi `predict()` trong đánh giá chuẩn (`val` / `test`) vẫn giữ nhãn dự đoán từ xác suất thô trước hiệu chỉnh, còn `val_ung_dung` / `ung_dung` mới tính theo xác suất đã hiệu chỉnh | `src/calibrate.py:4-8`, `src/finalize.py:76-86`, `src/metrics.py:55-58`, `models/final/thoi_diem_huy__random_forest.json:48-80` | Thiếu | Nêu rõ sự khác biệt giữa đánh giá theo mô hình gốc (`val`/`test`) và đánh giá theo kết luận ứng dụng (`val_ung_dung`/`test, theo kết luận của ứng dụng`) ở Task 2 |
| 2 | 25–26 | [P413]–[P415] | Có thể nhắc lại giá trị cụ thể sau khi chốt (`0,2648`, `0,6457` và `0,1366`) để liên kết trực tiếp với mục 3.1.4 | `models/final/xac_suat_huy__random_forest.json:63-66`, `models/final/review_khan__logistic.json:66` | Gợi ý | Bổ sung giá trị các ngưỡng thu được trong ngoặc đơn |

**Cần thêm:**
- Giải thích ngắn cơ chế `CalibratedKeepLabel` của Task 2 (đánh giá chuẩn giữ nhãn thô, ứng dụng lấy lớp xác suất sau hiệu chỉnh cao nhất).
**Cần bớt:** Không.
**Đoạn viết lại:** (Thay ý Task 2 ở [P414], trang 26):
- **Task 2:** Sigmoid Calibration hiệu chỉnh xác suất từng lớp trên tập các đơn đã hủy. Khi đánh giá chỉ số chuẩn của mô hình gốc, nhãn dự đoán vẫn giữ theo xác suất thô (`CalibratedKeepLabel`); khi dự đoán trong ứng dụng, hệ thống lấy lớp có xác suất sau hiệu chỉnh cao nhất.

## 3.2.9 Bước 9: Đánh giá độc lập trên tập test
**Đánh giá:** Mô tả nguyên tắc không dùng tập test để tinh chỉnh là đúng phương pháp luận, nhưng trạng thái "chưa có kết quả test" (khi kết hợp với [P362] ở trang 18 và Hình 3.2 ở trang 19) đã không còn đúng vì tập test đã được chạy một lần lúc `2026-12-31 14:13` và ghi đầy đủ kết quả tại `docs/results_summary.md` và `models/final/test_metrics.json`. Mục này cần được cập nhật để phản ánh lần chạy test độc lập đó cùng các chỉ số thực tế thu được trên cả năm task.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 26 | [P418]: "Các kết quả trong báo cáo được tính trên tập train và tập validation." | Thiếu kết quả chạy test độc lập đã thực hiện một lần lúc `2026-12-31 14:13` (đã lưu trong `models/final/test_done.json`, `models/final/test_metrics.json` và `docs/results_summary.md`) | `models/final/test_done.json:1`, `models/final/test_metrics.json`, `docs/results_summary.md:1-35` | Thiếu | Cập nhật đoạn văn nêu rõ tập test đã được chạy một lần sau khi chốt mô hình và tóm tắt kết quả từng task đối chiếu với tập validation |

**Cần thêm:**
- Bổ sung kết quả đánh giá độc lập một lần trên tập test của cả 5 task (`xac_suat_huy`, `thoi_diem_huy`, `so_sao`, `cam_xuc`, `review_khan`), bao gồm cả kết quả theo quy tắc ứng dụng (`test, theo kết luận của ứng dụng`).
**Cần bớt:**
- Loại bỏ hàm ý cho rằng chưa có đánh giá trên tập test.
**Đoạn viết lại:** (Thay toàn bộ đoạn [P418], trang 26):
Tập test được dành cho lần đánh giá độc lập duy nhất sau khi đã cố định cấu hình, phép hiệu chỉnh xác suất và các ngưỡng quyết định; kết quả bước này tuyệt đối không dùng để tinh chỉnh lại mô hình. Lần chạy kiểm tra trên tập test được thực hiện vào ngày 31/12/2026 cho thấy độ ổn định sát với tập validation trên cả năm task: Task 1 đạt F1 = 0,6653, ROC-AUC = 0,8932 và PR-AUC = 0,7651 (n = 13.070 đơn, tại ngưỡng 0,5 sau hiệu chỉnh; so với validation là F1 = 0,7014 và F1 theo kết luận ứng dụng = 0,6701); Task 2 đạt macro-F1 = 0,6830 và accuracy = 0,7348 theo nhãn thô, hoặc macro-F1 = 0,6832 và accuracy = 0,7442 theo xác suất đã hiệu chỉnh của ứng dụng (n = 3.601 đơn hủy; validation lần lượt là 0,6985 và 0,6879); Task 3 đạt MAE = 0,4812, RMSE = 0,6354 và R² = 0,7118 (n = 22.500 đánh giá; validation là MAE = 0,4805); Task 4 đạt macro-F1 = 0,7373 và accuracy = 0,8275 (n = 22.500 đánh giá; validation là 0,7393); Task 5 đạt PR-AUC = 0,7818 và ROC-AUC = 0,9786 (n = 22.500 đánh giá; validation là PR-AUC = 0,7847), và khi áp dụng ngưỡng khẩn 0,1366 của ứng dụng đạt recall = 0,9100 (vượt mức mục tiêu 90%), precision = 0,5266 và F1 = 0,6672.

## 3.2.10 Bước 10: Đưa mô hình vào ứng dụng
**Đánh giá:** Nội dung tóm tắt đúng hai chức năng chính trong `app/hotel_app.py` (`trang_huy_phong.py` và `trang_danh_gia.py`), khớp với luồng nạp mô hình trong `app/mo_hinh.py`. Tuy nhiên, ứng dụng thực tế còn có màn hình Thông tin mô hình (`app/trang_mo_hinh.py`) và tự động nạp sẵn tệp dữ liệu minh họa trong `data/demo/` nếu tồn tại.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 26 | [P420]–[P422] | Chưa nhắc tới trang "Thông tin mô hình" (nhóm Hệ thống) hiển thị điểm validation, điểm khi kết luận và mốc baseline của 5 task | `app/hotel_app.py:19-21`, `app/trang_mo_hinh.py:12-34` | Thiếu | Thêm 1 gạch đầu dòng ngắn giới thiệu trang Thông tin mô hình trong nhóm Hệ thống |
| 2 | 26 | [P420]: "Ứng dụng nạp các pipeline và ngưỡng đã lưu khi chốt mô hình." | Chưa đề cập việc ứng dụng tự nạp dữ liệu minh họa (`upcoming_bookings.csv`, `reviews_batch.csv`) khi khởi động nếu có sẵn | `app/trang_huy_phong.py:169-170`, `app/trang_danh_gia.py:86-87` | Gợi ý | Giữ nguyên hoặc thêm 1 câu ngắn nếu cần mô tả trải nghiệm mở ứng dụng lần đầu |

**Cần thêm:**
- Bổ sung mô tả ngắn về màn hình Thông tin mô hình (`app/trang_mo_hinh.py`).
**Cần bớt:** Không.
**Đoạn viết lại:** (Bổ sung thêm 1 gạch đầu dòng vào cuối mục 3.2.10, trang 26):
- **Thông tin mô hình:** hiển thị bảng tổng hợp thuật toán, chỉ số chính trên tập validation, chỉ số theo quy tắc kết luận của ứng dụng, mốc baseline và mã phiên bản (`source_run`) của cả năm task.

## 3.4 Thuật toán (Algorithm)
**Đánh giá:** Đoạn dẫn mở đầu mục 3.4 giới thiệu chính xác hai giai đoạn (huấn luyện và dự đoán), liệt kê đúng thuật toán của từng task và quy ước ký hiệu phép gán `←` trong giả mã. Không có sai lệch về mặt kỹ thuật.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 92 | [P1042]: "Thuật toán gồm hai giai đoạn..." | Không phát hiện sai lệch | `bc_pdf.txt` trang 92, `src/train_*.py`, `src/huy_phong.py`, `src/danh_gia.py` | Gợi ý | Giữ nguyên |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 3.4.1 Thuật toán huấn luyện
**Đánh giá:** Các công thức (3.3), (3.4), (3.5), (3.6), Bảng 3.92, lưu đồ Hình 3.4 và các Thuật toán 1–4 trình bày có hệ thống, sát với mã nguồn tự cài đặt trong `src/train_decision_tree.py`, `src/train_random_forest.py`, `src/train_lasso.py`, `src/train_softmax.py`, `src/train_logistic.py` và `src/finalize.py`. Công thức Sigmoid Calibration (3.6) đã được đối chiếu với cài đặt nội bộ của `scikit-learn 1.10.0` (`LogitLink` + `expit(-(aT + b))`) và hoàn toàn chính xác. Tuy nhiên, có một lỗi ký hiệu chữ hoa/thường (`S_i` thay vì `s_i`) ở dòng 09 của Thuật toán 3 và một số chi tiết biên (ngưỡng phân kỳ `J > 10^12`, sai số tie-break `10^-12`, làm tròn trung điểm trong cây, chuẩn hóa tổng 3 xác suất về 1 ở Thuật toán 4) nên được bổ sung để giả mã và lưu đồ chặt chẽ tuyệt đối.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 96 | Thuật toán 3, dòng 09: `g_b ← (Σ_{i∈B} E_i) / Σ_{i∈B} S_i` | Lỗi đánh máy ký hiệu ở mẫu số của `g_b`: viết chữ hoa `S_i` thay vì `s_i` như ở `g_W` ngay bên cạnh và trong công thức (3.5) | `p106.png` dòng 09, `src/train_softmax.py:105`, `src/train_logistic.py:99` | Sai | Sửa `Σ_{i∈B} S_i` thành `Σ_{i∈B} s_i` |
| 2 | 93 | Thuật toán 1, dòng 01–02: `w_c = m / (K m_c)` và `k ← max(1, ⌊0,33d⌋)` | Cố định riêng cho cấu hình đã chốt (`class_weight="balanced"`, `max_features=0.33`) thay vì tham số tổng quát; ngoài ra dòng 12–14 chưa nêu ngưỡng phân biệt làm tròn trung điểm (`t = a` nếu `(a+b)/2` làm tròn thành `b`), sai số so sánh `+ 10^-12` và điều kiện `min_impurity_decrease` | `src/train_decision_tree.py:72-73, 95-100, 118-121, 146` | Gợi ý | Ghi chú rõ Thuật toán 1 trình bày theo thiết lập đã chốt của Task 1 và Task 2 |
| 3 | 94 | Hình 3.4(b), nhánh `Còn epoch? -> Không -> Giữ W, b của epoch cuối` và nhánh `Phân kỳ? -> Có -> Khôi phục W, b tốt nhất đã lưu` | Lưu đồ chưa thể hiện bước cuối cùng của Lasso (đổi `W, b` từ thang chuẩn hóa z-score về đơn vị sao ở dòng 21 Thuật toán 3) và ghi cứng `5 epoch` thay cho `r epoch` | `p104.png`, `src/train_lasso.py:179-181` | Thiếu | Bổ sung chú thích bước quy đổi đơn vị sao cho Lasso (hoặc thêm một khối sau nhánh kết thúc nếu trình bày chung) và thay `5` bằng `r (= 5)` |
| 4 | 97 | Thuật toán 3, dòng 15: `Nếu J phân kỳ: khôi phục W, b tốt nhất đã lưu và dừng.` | Chưa định nghĩa tiêu chí phân kỳ cụ thể trong mã nguồn (`J` không hữu hạn hoặc `J > 10^12`) | `src/train_lasso.py:148`, `src/train_softmax.py:175`, `src/train_logistic.py:177` | Thiếu | Sửa thành "Nếu J không hữu hạn hoặc J > 10^12 (phân kỳ): khôi phục W, b tốt nhất đã lưu và dừng." |
| 5 | 95 | Thuật toán 2, dòng 01–04 | Trong mã nguồn, hạt giống sinh cho mỗi cây vừa dùng lấy mẫu Bootstrap vừa sinh hạt giống con cho cây đó; đồng thời rừng còn tính trung bình độ quan trọng đặc trưng qua `B` cây | `src/train_random_forest.py:42-45, 78` | Gợi ý | Có thể bổ sung 1 câu chú thích sau Thuật toán 2 về cách tính `feature_importances_` trung bình qua `B` cây |
| 6 | 98 | Thuật toán 4, dòng 02 và 08 | Trong giả mã chưa nhắc lại bước chuẩn hóa ba xác suất của Task 2 bằng cách chia cho tổng của chúng (dù đoạn [P1069] trang 97 có nêu) | `p107.png` [P1069], `p108.png`, `sklearn.calibration._CalibratedClassifier.predict_proba` | Gợi ý | Thêm chú thích "chuẩn hóa tổng ba xác suất về 1" ngay ở dòng 02 hoặc dòng 08 của Thuật toán 4 |

**Cần thêm:**
- Sửa ký hiệu `S_i` thành `s_i` ở dòng 09 Thuật toán 3.
- Nêu rõ điều kiện phân kỳ (`J` không hữu hạn hoặc `J > 10^12`) ở dòng 15 Thuật toán 3.
- Bổ sung bước đổi đơn vị sao cho Lasso trong Hình 3.4(b) hoặc chú thích dưới hình.
**Cần bớt:** Không.
**Đoạn viết lại:** (Thay dòng 09 và dòng 15 trong Thuật toán 3, trang 96–97):
- Dòng 09: `g_W ← (X_B^T E) / Σ_{i∈B} s_i ; g_b ← (Σ_{i∈B} E_i) / Σ_{i∈B} s_i.`
- Dòng 15: `Nếu J không hữu hạn hoặc J > 10^12 (phân kỳ): khôi phục W, b tốt nhất đã lưu và dừng.`

## 3.4.2 Thuật toán dự đoán cho dữ liệu mới
**Đánh giá:** Các Thuật toán 5, 6 và 7 phản ánh chính xác quy trình suy luận một mẫu, ghép Task 1–2 cho đơn đặt phòng (`src/huy_phong.py`) và ghép Task 3–4–5 cho đánh giá (`src/danh_gia.py`). Ngưỡng và thứ tự kiểm tra điều kiện trong Thuật toán 6 và Thuật toán 7 trùng khớp từng dòng với mã nguồn. Chỉ còn một vài điểm nhỏ về chi tiết cài đặt (như cắt `z` trong đoạn `[-35, 35]` ở hàm Sigmoid, chuẩn hóa tổng xác suất về 1 ở Task 2, sắp xếp theo `p_urgent` giảm dần trên màn hình danh sách đánh giá, và kiểm tra từ vựng Task 4 trên màn hình một đánh giá) có thể bổ sung ngắn gọn để nối liền thuật toán lõi với lớp ứng dụng.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 99 | Thuật toán 5, dòng 07: `Trả về p_hat sau khi hiệu chỉnh bằng Sigmoid Calibration.` | Ký hiệu `p_hat` dễ nhầm với xác suất thô trước hiệu chỉnh (trong công thức (3.6) trang 97 ký hiệu sau hiệu chỉnh là `p`, trước hiệu chỉnh là `p_hat`); đồng thời với Task 2 còn có bước chuẩn hóa 3 xác suất sau hiệu chỉnh cho tổng bằng 1 | `p107.png` eq (3.6), `p109.png` dòng 06–07 | Nên sửa | Đổi dòng 07 thành "Tính xác suất đã hiệu chỉnh p bằng Sigmoid Calibration (và chuẩn hóa tổng về 1 nếu có 3 lớp), rồi trả về p." |
| 2 | 99 | Thuật toán 5, dòng 10: `Logistic: trả về xác suất khẩn 1 / (1 + e^{-z}).` | Trong mã nguồn, `z` được giới hạn trong đoạn `[-35, 35]` trước khi lấy hàm mũ để tránh tràn số | `src/train_logistic.py:59` | Gợi ý | Giữ nguyên công thức toán học trong giả mã hoặc chú thích ngắn việc cắt `z` trong `[-35, 35]` khi cài đặt |
| 3 | 100 | Thuật toán 7, dòng 01 và 13 | Dòng 01 chưa nhắc thao tác bỏ ký tự gạch dưới/điều khiển và thu gọn khoảng trắng trong `normalize_text`; dòng 13 nêu trả về theo thứ tự đầu vào (đúng với `predict_reviews`), nhưng cần phân biệt với màn hình Tổng hợp đánh giá của ứng dụng vốn sắp xếp lại theo `u` giảm dần và màn hình một đánh giá kiểm tra từ vựng Task 4 trước khi gọi dự đoán | `src/clean.py:114-127`, `src/danh_gia.py:21-36`, `app/trang_danh_gia.py:42, 99` | Gợi ý | Thêm 1 câu chú thích dưới Thuật toán 7 nêu rõ giao diện Tổng hợp đánh giá sắp xếp danh sách theo `u` giảm dần và giao diện một đánh giá kiểm tra từ điển Task 4 trước khi phân tích |

**Cần thêm:**
- Đổi ký hiệu đầu ra ở dòng 07 Thuật toán 5 từ `p_hat` sang `p` cho thống nhất với công thức (3.6) và nhắc chuẩn hóa tổng bằng 1 cho Task 2.
**Cần bớt:** Không.
**Đoạn viết lại:** (Thay dòng 07 Thuật toán 5, trang 99):
- Dòng 07: `Trả về p sau khi hiệu chỉnh p_hat bằng Sigmoid Calibration (với bài toán 3 lớp, chia mỗi lớp cho tổng ba lớp để tổng bằng 1).`

## Phạm vi đã kiểm
- **Văn bản và ảnh trang báo cáo:** Đã đọc toàn bộ văn bản Chương 3 liên quan trong `bao_cao/danh_gia_nguon/van_ban/03.txt` (mục 3.1: `[P323]`–`[P359]`, mục 3.2: `[P360]`–`[P422]`, mục 3.4: `[P1041]`–`[P1080]`), đối chiếu mục lục/chữ trong `bc_pdf.txt` và đã xem trực tiếp 100% ảnh trang PNG độ phân giải cao gồm 13 trang `p024.png`–`p036.png` (trang in 14–26) và 10 trang `p102.png`–`p111.png` (trang in 92–101), kiểm tra cả hình vẽ (Hình 3.1–3.4), bảng (Bảng 3.1–3.8 và Bảng 3.92), công thức (3.1)–(3.6) và giả mã (Thuật toán 1–7). Không đánh giá mục 3.3 (thuộc phạm vi khác).
- **Mã nguồn và cấu hình:** Đã đọc và đối chiếu với `src/config.py`, `src/clean.py`, `src/labels.py`, `src/features.py`, `src/tasks.py`, `src/fit.py`, `src/validate.py`, `src/metrics.py`, `src/finalize.py`, `src/calibrate.py`, `src/huy_phong.py`, `src/danh_gia.py`, `src/test.py`, `src/interpret.py`, `src/eda_booking.py`, `src/eda_reviews.py`, `src/train_dummy.py`, `src/train_decision_tree.py`, `src/train_random_forest.py`, `src/train_lasso.py`, `src/train_softmax.py`, `src/train_logistic.py`, cùng các tệp ứng dụng `app/hotel_app.py`, `app/mo_hinh.py`, `app/trang_huy_phong.py`, `app/trang_danh_gia.py`, `app/trang_mo_hinh.py`, `app/ui_common.py`.
- **Mô hình, kết quả và dữ liệu thực tế:** Đã kiểm tra toàn bộ 5 tệp JSON + `.pkl` trong `models/final/`, `models/final/test_done.json`, `models/final/test_metrics.json`, `docs/eda_summary.md`, `docs/validation_summary.md`, `docs/results_summary.md`. Đã viết lệnh Python chỉ-đọc chạy kiểm tra trực tiếp trên `D:/ML/data/raw/hotel_bookings.csv`, `D:/ML/data/raw/tripadvisor_hotel_reviews.csv`, `D:/ML/data/processed/bookings_clean.parquet`, `D:/ML/data/processed/reviews_clean.parquet` và kiểm tra hàm hiệu chỉnh nội bộ của `scikit-learn 1.10.0` (`_CalibratedClassifier.predict_proba`, `_ensure_logits`, `_SigmoidCalibration.predict`) để xác thực toàn bộ số lượng mẫu, dòng trùng, bản ghi bị loại, phân bố lớp, trung vị, tỷ lệ hủy/khẩn, số đặc trưng, tham số mô hình, hàm `normalize_text` và các ngưỡng (`0,2648`, `0,6457`, `0,1366`).
- **Phần CHƯA KIỂM:** Nguồn gốc trích mẫu phân tầng 150.000 dòng từ bộ dữ liệu gốc Hotel Reviews [5] ở mục 3.2.1 (tệp gốc trước khi trích mẫu không nằm trong `D:/ML/data/raw`, chỉ xác thực được tệp đầu vào `tripadvisor_hotel_reviews.csv` hiện có 150.000 dòng × 2 cột).
