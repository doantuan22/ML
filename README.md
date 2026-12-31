# Hỗ trợ khách sạn: dự đoán hủy phòng và phân tích đánh giá

Hệ thống có 2 chức năng, 5 task. Mỗi task có một nhãn và một model train riêng. Người dùng nhập một mẫu dữ liệu và nhận kết quả của mọi task thuộc chức năng đó.

| Chức năng | Task | Nhãn | Loại | Model | Đầu ra |
|---|---|---|---|---|---|
| **Dự đoán hủy phòng** (nhập một đơn) | 1. Có hủy không | `is_canceled` | phân loại 2 lớp | Random Forest | có / không, xác suất hủy |
| | 2. Thời điểm hủy | `cancel_timing` | phân loại 3 lớp | Random Forest | sớm / vừa / sát ngày |
| **Phân tích đánh giá** (nhập một đánh giá) | 3. Số sao | `Rating` | hồi quy | Lasso | 1 đến 5 sao |
| | 4. Cảm xúc | `sentiment` | phân loại 3 lớp | Softmax | tiêu cực / trung lập / tích cực |
| | 5. Cần phản hồi gấp | `urgent` | phân loại 2 lớp | Logistic | có / không, mức khẩn |

## Định nghĩa nhãn

- `cancel_timing`: số ngày từ lúc hủy đến ngày đến. Sớm: hơn 30 ngày. Vừa: 8–30 ngày. Sát ngày: từ 7 ngày trở xuống hoặc không đến. Task 2 chỉ học trên đơn đã hủy, nên kết quả đọc là "nếu khách hủy thì hủy lúc nào".
- `sentiment`: 1–2 sao tiêu cực, 3 sao trung lập, 4–5 sao tích cực.
- `urgent`: chỉ 1 sao. Khác với "tiêu cực", nên task 4 và task 5 không trùng nhãn.

## Cách ghép các model

- **Hủy phòng** (`src/huy_phong.py`): khả năng hủy sát ngày = P(hủy) × P(sát ngày nếu hủy). Nhân với giá trị đơn ra tiền nguy cơ mất. Mức rủi ro lấy từ task 1; việc nên làm dựa trên cả hai task.
- **Đánh giá** (`src/danh_gia.py`): đối chiếu số sao, cảm xúc và cờ khẩn. Nếu trái ngược nhau thì báo mâu thuẫn để nhân viên đọc lại.

## Cấu trúc

```
app/
  hotel_app.py          cửa sổ chính, thực đơn 2 chức năng
  trang_huy_phong.py    chức năng 1: kiểm tra một đơn, danh sách đơn
  trang_danh_gia.py     chức năng 2: kiểm tra một đánh giá, tổng hợp đánh giá
  trang_mo_hinh.py      trang phụ: 5 model và điểm validation
  mo_hinh.py            nạp model đã chốt
  giao_dien.py          màu, phông chữ, kiểu widget của ứng dụng
  train_ui.py           giao diện huấn luyện (tách khỏi ứng dụng)
src/
  config.py  labels.py  clean.py  features.py    cấu hình, nhãn, làm sạch, đặc trưng
  tasks.py                                       khai báo 5 task
  train_*.py  fit.py  log_run/                   thuật toán tự viết, chạy train, nhật ký
  validate.py  finalize.py  calibrate.py         chấm validation, chốt model, hiệu chỉnh xác suất
  huy_phong.py  danh_gia.py                      ghép các model của từng chức năng
  test.py                                        chấm tập test một lần
models/final/                                    5 model ứng dụng đang dùng
```

`train_decision_tree.py` là cây thành phần của Random Forest. `train_ridge.py` được giữ lại nhưng không task nào dùng.

## Chạy

```
pip install -r requirements.txt
python app/hotel_app.py       # ứng dụng
python app/train_ui.py        # giao diện huấn luyện
python -m pytest -q           # kiểm thử
bash run_all.sh               # làm lại từ dữ liệu gốc (không chạy tập test)
```
