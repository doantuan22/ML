# Tiền xử lý dữ liệu

Bảng số đầy đủ của phần khảo sát: `docs/eda_summary.md` (sinh tự động).

## Thứ tự

1. Làm sạch bằng quy tắc cố định, tạo nhãn và đặc trưng suy ra (`src/clean.py`, `src/labels.py`). Không học gì từ dữ liệu nên làm trước khi chia tập.
2. Chia cứng train / validation / test = 70 / 15 / 15.
3. Các phép phải học từ dữ liệu (one-hot, TF-IDF, thang đo) nằm trong Pipeline (`src/features.py`), chỉ fit trên train.

## Đơn đặt phòng (task 1, 2)

119.390 đơn gốc, còn 87.211 đơn: train 61.051, validation 13.090, test 13.070. Task 2 chỉ dùng các đơn đã hủy.

- Bỏ dòng trùng, đơn không có khách hoặc hơn 5 khách, giá âm hoặc trên 1.000.
- Gộp `Undefined` vào `SC` ở cột bữa ăn. Quốc gia thiếu ghi `Unknown`.
- Xóa 3 cột lộ đáp án: `reservation_status`, `reservation_status_date`, `assigned_room_type`.
- Các đơn giống hệt nhau ở mọi đặc trưng đi cùng một tập.
- Task 1 dùng thêm mã đại lý và nhóm lịch (thứ, tuần). Task 2 không dùng.

Hai task dùng Random Forest nên không chuẩn hóa cột số.

## Đánh giá (task 3, 4, 5)

150.000 đánh giá: train 105.000, validation 22.500, test 22.500, phân tầng theo số sao. Ba task dùng chung cách chia.

- Chuyển chữ thường, đưa mọi dạng phủ định (`did n't`, `didnt`, lỗi mã hóa) về `not`.
- Đổi thành TF-IDF từ đơn và cụm hai từ. Không xóa stop word vì danh sách có sẵn xóa cả `not`, `no`.
- Task 3 ghép thêm tỷ lệ từ khen, chê (từ điển Hu và Liu, `src/lexicon/`). Task 4 ghép thêm khen chê, phủ định và độ dài.
- Ba nhãn được tính lại từ `Rating` mỗi lần đọc, nên đổi định nghĩa nhãn không phải ghi lại dữ liệu.

## Hạn chế

`country` có thể được nhân viên cập nhật khi khách nhận phòng, nên có nguy cơ mang thông tin sau thời điểm đặt. Bộ dữ liệu không cho cách kiểm chứng.
