"""Toàn bộ phần ghi nhật ký (log) của các lần chạy. Các file train chỉ gọi vào đây, không tự soạn nội dung log.

    nhat_ky.py           mở / đóng file log và các lệnh ghi cơ bản (start, session, get, step, line, table...)
    lan_train.py         khung log của một lần train: thông tin, tham số, tiền xử lý, kết quả (dùng ở src/fit.py)
    gradient_descent.py  từng epoch, từng mini-batch của logistic, softmax, ridge, lasso
    decision_tree.py     từng nút của cây quyết định
    random_forest.py     từng cây của rừng
    pca.py               các bước của PCA
    dummy.py             mô hình mốc

Các lớp NhatKy... chỉ ĐỌC dữ liệu của mô hình để ghi, không làm thay đổi kết quả train. Khi không có log nào đang mở
(ví dụ trong ứng dụng) thì mọi lệnh ghi không làm gì."""
from src.log_run.nhat_ky import NULL, fmt, get, log_dir, session, stamp, start, summary, tat

__all__ = ["NULL", "fmt", "get", "log_dir", "session", "stamp", "start", "summary", "tat"]
