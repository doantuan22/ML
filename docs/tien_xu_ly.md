# Từ EDA đến tiền xử lý: phát hiện, thay đổi và kiểm chứng

Cập nhật 26/12/2026 (thêm mục 2.3 và 2.4). Bảng số đầy đủ: `docs/eda_summary.md` (sinh tự động). Bản EDA và tiền xử lý trước đó nằm trong `backup/eda_tien_xu_ly_20261224/`.

## 1. Nguyên tắc của EDA

- Chất lượng dữ liệu (thiếu, trùng, mã lạ) và phân bố nhãn xem trên toàn bộ dữ liệu.
- Mọi bảng nối đặc trưng với đáp án chỉ tính trên tập **train**. Bảng theo đêm mô tả train + validation. EDA trước đây tính các bảng này trên cả tập test, tức là nhìn tập test khi ra quyết định; nay đã bỏ.
- Quy tắc làm sạch là quy tắc cố định, không học thống kê từ dữ liệu, nên chạy được trước khi chia tập. Những gì phải học (chuẩn hóa, ngưỡng IQR, từ vựng TF-IDF) nằm trong Pipeline và chỉ fit trên train.

## 2. Phát hiện và thay đổi

### 2.1. Đơn đặt phòng

| Phát hiện từ EDA | Trước | Nay | Lý do |
|---|---|---|---|
| 17 đơn ghi từ 6 đến 55 khách cho một phòng; số khách của mọi đơn khác liền mạch từ 1 đến 5 | Giữ | Xóa (`MAX_GUESTS = 5`) | 14 đơn có giá 0 (nhiều khả năng là đơn giữ chỗ cho đoàn), 3 đơn ghi 9-10 trẻ em/em bé (nhiều khả năng gõ nhầm). Không phải một lượt đặt phòng bình thường |
| 1 đơn giá âm (−6,38) | Giữ | Xóa | Giá phòng không thể âm |
| `meal` có cả `Undefined` và `SC` | Hai nhóm | Gộp thành `SC` | Tài liệu bộ dữ liệu ghi hai mã cùng nghĩa "không kèm bữa ăn" |
| 452 đơn thiếu `country`: hủy 7,1%, trong khi đơn PRT hủy 35,6% (train) | Điền giá trị phổ biến nhất (PRT) | Nhãn riêng `Unknown` | Điền PRT gán cho các đơn này đặc điểm trái ngược với thực tế |
| 5.650 đơn (6,5%) giống hệt một đơn khác ở mọi đặc trưng của mô hình | Chia ngẫu nhiên từng đơn: 4,7% đơn test trùng đặc trưng với đơn train | Cả nhóm đi cùng một tập | Mô hình không được chấm trên đơn nó đã thấy nguyên văn khi train |

Giữ nguyên: bỏ trùng trước khi xóa `agent`, `company`; xóa 3 cột lộ đáp án (`reservation_status`, `reservation_status_date`, `assigned_room_type`); thêm 10 cột (nay là 17, xem mục 2.3); giữ đơn giá 0 và đơn 0 đêm vì là tình huống có thật.

### 2.2. Review

| Phát hiện từ EDA (train) | Trước | Nay |
|---|---|---|
| `did n't` tách rời: 13.304 lần | Đổi thành `did not` | Như trước |
| `didnt`, `cant` viết thiếu dấu nháy: 1.746 lần | Thành từ lạ | Đổi thành `did not`, `can not` |
| `didn__ç_é_` do dấu nháy cong bị lỗi mã hóa: 1.132 lần | Thành từ lạ | Đổi thành `did not` |
| `ca n't`, `wo n't` | `ca not`, `wo not` | `can not`, `will not` |
| Phần lỗi mã hóa còn lại (`hotel__ç_é_`), gạch dưới dính vào từ | Tạo từ rác | Bỏ, trả lại từ đúng (`hotel`) |

Vì sao quan trọng: review có chữ `not` khẩn 19,6%, review không có chỉ 4,1%. Trước đây 1.178 review train (8,2%) có ít nhất một phủ định mà mô hình không nhận ra.

### 2.3. Đặc trưng thêm cho đơn đặt phòng (26/12/2026)

Bảy cột mới, chỉ tính từ các cột của chính dòng đó và đều dùng thông tin lúc đặt. Mỗi nhóm là một ô bật/tắt trên giao diện train.

| Nhóm | Cột mới | Cách tính | Kết quả trên `xac_suat_huy` (F1 validation, 50 cây) |
|---|---|---|---|
| `them_dai_ly` | `agent_id` | Mã đại lý; không qua đại lý ghi `Khong_co`. One-hot 20 đại lý lớn nhất, học trên train | 0,676 → 0,691, **giữ** |
| `them_lich` | `arrival_dow`, `booking_dow` | Thứ của ngày đến và ngày đặt (0 = thứ Hai). Nhóm này dùng thêm hai cột gốc `arrival_date_week_number`, `stays_in_weekend_nights` | 0,691 → 0,700, **giữ** |
| `them_gia` | `adr_per_guest`, `total_price` | Giá đêm / số khách; giá đêm × số đêm; làm tròn 2 chữ số | 0,700 → 0,694, bỏ |
| `them_lich_su` | `previous_bookings`, `previous_cancel_rate` | Số lần đặt trước đây; tỷ lệ đã hủy (0 nếu chưa đặt lần nào) | 0,700 → 0,701, bỏ |

Với `thoi_diem_huy`, không nhóm nào giúp ích nên bài này giữ đặc trưng cũ. Hai nhóm bị bỏ vẫn có cột trong bảng để lặp lại được phép thử, nhưng mặc định tắt.

Kiểm chứng: bảy cột được tính lại độc lập từ file CSV gốc cho cả 87.211 đơn, không dòng nào lệch (hai cột giá so trong mức làm tròn); không có ô trống. 37 cột cũ và cách chia train/validation/test giống hệt trước khi thêm.

### 2.4. Đặc trưng thêm cho review (26/12/2026)

Các con số tính trên cả review, ghép cạnh các cột TF-IDF của hai bài `cam_xuc` và `so_sao`. Chúng được tính trong Pipeline từ cột `Review`, nên bảng review đã làm sạch không có thêm cột. Từ khen và từ chê lấy theo từ điển của Hu và Liu (KDD 2004; 2.006 từ khen, 4.783 từ chê), lưu ở `src/lexicon/`. Từ điển này có sẵn, không chỉnh theo dữ liệu của dự án.

| Nhóm | Đặc trưng | `so_sao` (MAE ↓) | `cam_xuc` (macro-F1 ↑, mốc 0,718) |
|---|---|---|---|
| `them_khen_che` | Tỷ lệ từ khen; tỷ lệ từ chê; mức lẫn lộn = số nhỏ hơn trong hai tỷ lệ; cân bằng = (khen − chê) / (khen + chê) | 0,504 → 0,494, **giữ** | 0,699, bỏ |
| `them_phu_dinh` | Tỷ lệ *not, no, never*; tỷ lệ phủ định đứng trước từ khen trong vòng 2 từ | 0,494 → 0,493, bỏ | 0,710, bỏ |
| `them_do_dai` | log(1 + số từ) | 0,494 → 0,495, bỏ | 0,719, bỏ |

Mỗi con số được chia cho phân vị 99% trên train rồi cắt về [−1, 1] để cùng thang với TF-IDF. Các con số được tính lại độc lập cho cả 20.491 review, không review nào lệch.

## 3. Kết quả tiền xử lý

| | Đơn đặt phòng | Review |
|---|---|---|
| Dữ liệu gốc | 119.390 dòng × 32 cột | 20.491 × 2 |
| Bỏ dòng trùng | −31.994 | 0 |
| Bỏ bản ghi phi lý | −185 | 0 |
| **Sau tiền xử lý** | **87.211 × 44** | **20.491 × 5** |
| Train / validation / test | 61.051 / 13.090 / 13.070 | 14.343 / 3.074 / 3.074 |

Mỗi bảng được ghi hai định dạng trong `data/processed/`: `.parquet` (code đọc) và `.csv` (mở bằng Excel). Nội dung hai định dạng giống nhau; code không đọc lại file CSV nên sửa CSV không làm thay đổi mô hình.

## 4. Kiểm chứng: tiền xử lý mới có làm mô hình kém đi không?

Train lại 11 mô hình với đúng tham số đã chọn, trên dữ liệu cũ và mới, chấm trên validation. Không dùng tập test.

| Bài | Chỉ số | Cũ | Mới |
|---|---|---|---|
| xac_suat_huy | F1 ↑ | 0,631 | 0,615 |
| thoi_diem_huy | macro-F1 ↑ | 0,662 | 0,659 |
| luat_rui_ro_huy | F1 ↑ | 0,513 | 0,559 |
| du_bao_phong_k7 / k14 / k30 | MAE ↓ | 7,63 / 9,83 / 14,21 | 7,62 / 9,84 / 14,26 |
| review_khan | PR-AUC ↑ | 0,8898 | 0,8903 |
| cam_xuc | macro-F1 ↑ | 0,718 | 0,717 |
| so_sao | MAE ↓ | 0,501 | 0,501 |
| chu_de_phan_nan | phương sai giải thích ↑ | 0,0615 | 0,0619 |
| luat_chu_de | macro-F1 ↑ | 0,719 | 0,718 |

Ba bài đầu có tập validation khác nhau giữa hai bản nên không so trực tiếp được. Để tách ảnh hưởng của quy tắc và của cách chia, chia lại train/validation 6 lần:

| F1 trung bình 6 lần chia | Quy tắc cũ, chia từng đơn | Quy tắc mới, chia từng đơn | Quy tắc mới, chia theo nhóm |
|---|---|---|---|
| xac_suat_huy | 0,628 | 0,628 | 0,626 (từ 0,612 đến 0,634) |
| luat_rui_ro_huy | 0,518 | 0,518 | 0,528 (từ 0,496 đến 0,599) |

**Kết luận:** tiền xử lý mới không làm tăng điểm đáng kể, cũng không làm giảm. Giá trị của nó là dữ liệu đúng hơn và cách chấm điểm chặt hơn. Chênh lệch lớn ở hai bài xac_suat_huy và luat_rui_ro_huy là do lần chia tập. Điều này cũng cho thấy F1 của cây luật dao động nhiều theo lần chia (ROC-AUC thì ổn định, khoảng 0,80 đến 0,81), nên không nên diễn giải chênh lệch F1 vài phần trăm ở bài này.

## 5. Hạn chế

- `country` có thể được nhân viên cập nhật khi khách nhận phòng, nên có nguy cơ mang thông tin sau thời điểm đặt. Bộ dữ liệu không cho cách kiểm chứng; báo cáo nên nêu.
- Danh sách động từ được sửa khi thiếu dấu nháy là danh sách cố định; các kiểu gõ sai khác (ví dụ `did'nt`) không được sửa.
- Các tham số mô hình được chọn trên dữ liệu cũ. Khi train lại nên chạy lại bước so sánh.
