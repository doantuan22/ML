# Phần mở đầu

## Trang bìa
**Đánh giá:** Trang bìa (trang PDF 1, không đánh số chân trang) trình bày đầy đủ thông tin hành chính theo mẫu báo cáo cuối kỳ, đúng tên trường hiện hành của HCM-UTE sau đổi tên (Trường Đại học Công nghệ Kỹ thuật Thành phố Hồ Chí Minh), đúng tên đề tài và thời điểm hoàn thành thực nghiệm (tháng 12/2026). Bố cục nhìn chung gọn, cân đối, chỉ có vài điểm nhỏ về căn lề khối thông tin sinh viên và chưa có nguồn nội bộ trong mã nguồn để đối chiếu mã học phần, tên giảng viên hướng dẫn và mã số sinh viên.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | Không đánh số (PDF 1) | Khối thông tin dưới logo: MÃ HỌC PHẦN, GIẢNG VIÊN HƯỚNG DẪN, NHÓM SINH VIÊN THỰC HIỆN | Khối văn bản này thụt lề bằng khoảng trắng/tab không đều giữa nhãn nhóm và ba dòng họ tên sinh viên, không có tiêu đề phụ phân tách danh sách thành viên. | bao_cao/danh_gia_nguon/van_ban/00_dau.txt:8-13 (P15-P20); Ảnh trang p001.png | Gợi ý | Căn bảng ẩn 2 cột đều nhau hoặc thêm dòng "Thành viên thực hiện:" trước danh sách 3 sinh viên để thẳng hàng cột họ tên và cột MSSV. |
| 2 | Không đánh số (PDF 1) | "MÃ HỌC PHẦN: 261MALE431984_08", "TS. PHAN THỊ HUYỀN TRANG", MSSV 3 sinh viên | Thông tin hành chính ngoài mã nguồn (trong repo chỉ có tài khoản GitHub doantuan22 ở liên kết kho mã), chưa kiểm chứng được từ dữ liệu/code dự án. | bao_cao/danh_gia_nguon/van_ban/08.txt:2 (P1287); bao_cao/danh_gia_nguon/van_ban/09.txt:3 (P1290); bao_cao/danh_gia_nguon/van_ban/00_dau.txt:8-13 (CHƯA KIỂM tính chính xác hành chính) | Gợi ý | Giữ nguyên nếu đúng hồ sơ môn học, sinh viên đối chiếu lại MSSV và mã lớp học phần trước khi nộp. |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## Nhận xét của giảng viên hướng dẫn
**Đánh giá:** Trang nhận xét (trang `i`, PDF 2) có bố cục sạch, khoảng dòng chấm đủ ghi nhận xét, ngày tháng và chữ ký giảng viên. Nội dung phù hợp mẫu hành chính, không có lỗi chính tả hay sai lệch kỹ thuật.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | i | Cuối trang: "…, ngày … tháng … năm …" | Chưa điền sẵn địa danh "TP. Hồ Chí Minh" như trang bìa. | bao_cao/danh_gia_nguon/van_ban/00_dau.txt:16 (P53); Ảnh trang p002.png | Gợi ý | Thành phố Hồ Chí Minh, ngày … tháng … năm … |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## Mục lục
**Đánh giá:** Mục lục (trang `ii–iv`, PDF 3–5) khớp 100% về số trang và tên đề mục với toàn bộ các chương, mục, tiểu mục, Tài liệu tham khảo và Phụ lục A–D trong phần nội dung (đã đối chiếu toàn bộ 141 trang PDF). Tuy nhiên, Mục lục thiếu hai mục đầu là Danh mục bảng và Danh mục hình, đồng thời cách đặt khoảng trắng quanh dấu gạch chéo `/` giữa các tiêu đề chương/mục chưa thống nhất.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | ii | Đầu Mục lục, trước "CHƯƠNG 1. GIỚI THIỆU BÀI TOÁN" | Mục lục không liệt kê "DANH MỤC BẢNG" (trang v) và "DANH MỤC HÌNH" (trang ix), trong khi vẫn liệt kê các phần phụ cuối báo cáo. | bc_pdf.txt:69-70, 169, 302; Ảnh trang p003.png, p006.png, p010.png | Thiếu | Thêm "DANH MỤC BẢNG ..... v" và "DANH MỤC HÌNH ..... ix" vào đầu Mục lục (nếu template giảng viên cho phép). |
| 2 | ii | "2.2 Các mô hình/phương pháp liên quan", "2.3 Lựa chọn mô hình/phương pháp" so với "CHƯƠNG 3. MÔ HÌNH TRIỂN KHAI / ĐỀ XUẤT" | Không nhất quán khoảng trắng quanh dấu "/": mục 2.2, 2.3 viết dính "/", tiêu đề Chương 3 trong Mục lục và trang 14 có khoảng trắng " / ", còn header đầu trang 14–101 viết dính "/". | bc_pdf.txt:84, 89, 94, 1372, 1374; Ảnh trang p003.png, p024.png | Nên sửa | Thống nhất một quy tắc viết "/" trên toàn báo cáo (ví dụ giữ dính "mô hình/phương pháp" và "TRIỂN KHAI/ĐỀ XUẤT", hoặc thống nhất có khoảng trắng hai bên). |

**Cần thêm:**
- Bổ sung mục `DANH MỤC BẢNG` (trang v) và `DANH MỤC HÌNH` (trang ix) nếu phù hợp quy định trình bày của khoa/giảng viên.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## Danh mục bảng
**Đánh giá:** Danh mục bảng (trang `v–viii`, PDF 6–9) liệt kê đủ cả 117 bảng trong báo cáo (`Bảng 1.1`, `Bảng 3.1–3.92`, `Bảng 4.1–4.19`, `Bảng 5.1`, `Bảng PL.1–PL.4`), đánh số liên tục theo chương và khớp hoàn toàn về tên bảng lẫn số trang in. Chương 2 không có bảng nào. Điểm hạn chế nhỏ là một số tiêu đề bảng trong Chương 3 thiếu nhãn `(Task X)` khiến khi nhìn riêng danh mục dễ nhầm giữa các task.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | v–vii | "Bảng 3.13: Mọi ngưỡng hợp lệ tại nút 1 của cây 1", "Bảng 3.34: Các nút của cây 1", "Bảng 3.49: Cập nhật ở epoch 1, mini-batch 1" | Thiếu nhất quán khi gắn nhãn "(Task X)": Bảng 3.12 có "(Task 1)" nhưng 3.13–3.14 không có; Bảng 3.34 không có "(Task 2)" nhưng 3.35–3.36 có; Bảng 3.49–3.50 không có "(Task 3)" nhưng 3.52, 3.54 có. | bao_cao/danh_gia_nguon/van_ban/00_dau.txt:123-125, 145-147, 160-165; Ảnh trang p006.png–p008.png | Gợi ý | Bổ sung nhãn "(Task X)" đồng bộ cho các bảng lặp lại tên giữa các task (nhất là Bảng 3.34 dễ nhầm với các cây của Task 1) rồi cập nhật lại Danh mục bảng. |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## Danh mục hình
**Đánh giá:** Danh mục hình (trang `ix`, PDF 10) liệt kê đủ 10 hình (`Hình 3.1–3.4`, `Hình 4.1–4.6`), đánh số liên tục và khớp chính xác tên hình cùng số trang với phần nội dung. Chương 1 và Chương 2 không có hình minh họa. Lỗi trình bày duy nhất là dòng `Hình 4.4` bị ngắt số `0,5` sang dòng mới kèm cả một hàng dấu chấm dẫn.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | ix | "Hình 4.4: Ma trận nhầm lẫn của Task 1 và Task 5 trên tập validation ở ngưỡng 0,5 / ................... 113" | Tiêu đề dài vừa chạm cuối dòng nên số "0,5" nằm sát lề, còn toàn bộ dấu chấm dẫn và số trang "113" bị đẩy xuống dòng riêng bên dưới, gây mất thẩm mỹ. | bc_pdf.txt:312-313; Ảnh trang p010.png | Nên sửa | Rút gọn nhẹ hoặc ngắt dòng hợp lý để chữ cuối cùng đứng cùng hàng với số trang 113 (ví dụ đặt tab/right-indent cho Danh mục hình tương tự Bảng 4.10 ở trang viii). |

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

---

# CHƯƠNG 1. GIỚI THIỆU BÀI TOÁN

## 1.1 Bối cảnh và nhu cầu giải quyết bài toán
**Đánh giá:** Mục 1.1 (trang 1, PDF 11) nêu trúng hai bài toán nghiệp vụ cốt lõi của khách sạn (dự đoán hủy phòng sát ngày để kịp bán lại phòng và lọc đánh giá cần phản hồi gấp, tổng hợp cảm xúc/hài lòng). Văn phong rõ ràng, súc tích, không phóng đại, đúng định hướng ứng dụng. Tuy nhiên, độ sâu phần dẫn nhập còn hơi mỏng vì chưa chỉ rõ vì sao quy tắc thủ công không đủ sức xử lý đồng thời nhiều yếu tố đặt phòng hoặc hàng chục nghìn đánh giá văn bản.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 1 | P190–P192 (toàn mục 1.1) | Chưa nêu lý do cần dùng mô hình học máy (dữ liệu đặt phòng có nhiều thuộc tính tương tác phi tuyến; văn bản đánh giá có số lượng lớn, đa dạng cách diễn đạt nên lọc từ khóa đơn giản dễ bỏ sót). | bao_cao/danh_gia_nguon/van_ban/01.txt:3-5 (P190-P192); Ảnh trang p011.png | Gợi ý | Bổ sung 1–2 câu ở cuối đoạn 2 hoặc đầu đoạn 3 giải thích vì sao cách kiểm tra thủ công hoặc lọc từ khóa cứng không đáp ứng được quy mô và sự đa dạng của dữ liệu, từ đó dẫn sang ứng dụng học máy. |

**Cần thêm:**
- Một câu nối làm rõ hạn chế của cách lọc thủ công/luật cứng trước khi giới thiệu ứng dụng hai chức năng.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay đoạn `[P192]` bằng:
> Với dữ liệu đặt phòng gồm hàng chục nghìn đơn và nhiều điều kiện ràng buộc chéo nhau, cũng như lượng lớn nhận xét tự nhiên bằng văn bản, việc rà soát thủ công hoặc đặt luật cứng theo từng từ khóa khó bảo đảm tính nhất quán và kịp thời. Đề tài giải quyết hai nhu cầu này bằng một ứng dụng học máy gồm hai chức năng: dự đoán hủy phòng và phân tích đánh giá.

## 1.2 Giới thiệu bài toán
**Đánh giá:** Đây là đề mục cha dẫn vào bốn tiểu mục `1.2.1`–`1.2.4` và không có đoạn văn bản riêng. Cấu trúc phân rã bốn tiểu mục bám sát template báo cáo.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 1.2.1 Dữ liệu đầu vào
**Đánh giá:** Mục 1.2.1 (trang 1, PDF 11) tóm tắt chính xác quy mô hai bộ dữ liệu gốc, khoảng thời gian ngày đến (`01/07/2015–31/08/2017`), quy mô sau làm sạch (`87.211` đơn, `27,5%` hủy) và quy mô `150.000` đánh giá tiếng Anh cùng hai phương thức nhập trên ứng dụng (nhập đơn lẻ hoặc mở tệp CSV). Mức độ chính xác số liệu rất cao. Chỉ còn thiếu một vài trường thông tin đầu vào thực sự có mặt trong dữ liệu hoặc mô hình (`babies` góp vào `total_guests` và `has_children`, lịch sử không hủy, khách quen, đặt qua công ty) và thông tin lấy mẫu phân tầng của bộ đánh giá.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 1 | P197: "Khách: số người lớn và trẻ em, quốc gia, loại khách, số yêu cầu đặc biệt, số lần từng hủy." | Thiếu "khách quen" (is_repeated_guest) và "số lần không hủy trước đó" (previous_bookings_not_canceled) thuộc NUM_FEATURES, cùng với "em bé" (babies không thuộc NUM_FEATURES mà góp vào total_guests và has_children trong NUM_FEATURES). | src/config.py:49-51; src/clean.py:43-44; bao_cao/danh_gia_nguon/van_ban/01.txt:10 (P197); Ảnh trang p011.png | Thiếu | Bổ sung "em bé" (góp vào tổng khách và cờ có trẻ em), "khách quen" và "số lần không hủy trước đó" vào nhóm thông tin khách. |
| 2 | 1 | P198: "Điều kiện đặt: số ngày đặt trước, giá phòng mỗi đêm, hình thức đặt cọc, phân khúc thị trường, kênh phân phối, đại lý." | Thiếu thông tin "đặt qua công ty (has_company)", dù cột này thuộc NUM_FEATURES và có trên giao diện nhập một đơn. | src/config.py:51; src/clean.py:46; app/trang_huy_phong.py:58; bao_cao/danh_gia_nguon/van_ban/01.txt:11 (P198) | Thiếu | Bổ sung ", công ty" vào cuối danh sách điều kiện đặt. |
| 3 | 1 | P199: "Bộ dữ liệu gồm 150.000 đánh giá bằng tiếng Anh, lấy mẫu từ bộ Hotel Reviews [5]." | Chưa nêu cách lấy mẫu là lấy mẫu phân tầng theo số sao (Rating) như mô tả ở Chương 4 và Phụ lục C. | bao_cao/danh_gia_nguon/van_ban/09.txt:8 (P1295); src/clean.py:137-139; bao_cao/danh_gia_nguon/van_ban/01.txt:12 (P199) | Gợi ý | Sửa thành "lấy mẫu phân tầng theo số sao từ bộ Hotel Reviews [5]". |
| 4 | 1 | P195: "trong đó 27,5% bị hủy." | Con số 27,5% là làm tròn từ 27,51% (23.993 / 87.211). Đúng nhưng chưa nêu số đơn hủy tuyệt đối (23.993 đơn). | docs/eda_summary.md:8, 83-85 (23.993 / 87.211 = 0,275114) | Gợi ý | Có thể ghi rõ "23.993 đơn bị hủy (27,5%)" để đồng bộ với Chương 4. |

**Cần thêm:**
- Bổ sung `em bé`, `khách quen`, `số lần không hủy trước đó` và `đặt qua công ty` vào nhóm thông tin đầu vào của đơn đặt phòng.
- Nêu rõ `150.000` đánh giá được lấy mẫu phân tầng theo `Rating`.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay đoạn `[P197]`–`[P199]` bằng:
> ‒ Khách: số người lớn, trẻ em và em bé, quốc gia, loại khách, khách quen, số yêu cầu đặc biệt, số lần từng hủy và số lần không hủy trước đó.
> ‒ Điều kiện đặt: số ngày đặt trước, giá phòng mỗi đêm, hình thức đặt cọc, phân khúc thị trường, kênh phân phối, đại lý, đặt qua công ty.
> **Đánh giá của khách.** Bộ dữ liệu gồm 150.000 đánh giá bằng tiếng Anh, lấy mẫu phân tầng theo số sao từ bộ Hotel Reviews [5]. Mỗi dòng có nội dung nhận xét (Review) và số sao từ 1 đến 5 (Rating). Khi dự đoán, mô hình chỉ nhận phần văn bản; số sao được dùng để tạo nhãn huấn luyện và đối chiếu kết quả.

## 1.2.2 Kết quả đầu ra
**Đánh giá:** Mục 1.2.2 (trang 2, PDF 12) phân chia rõ 5 task, nêu đúng tên nhãn (`is_canceled`, `cancel_timing`, `Rating`, `sentiment`, `urgent`), đúng loại bài toán, đúng mô hình và cách ghép kết quả trong từng chức năng. Diễn đạt mạch lạc, giải thích chính xác ý nghĩa xác suất có điều kiện của Task 2. Tuy nhiên, cột "Đầu ra" trong `Bảng 1.1` chưa ghi đầy đủ phần xác suất của Task 2 và Task 4 dù ứng dụng có hiển thị và mục 1.2.3 có yêu cầu.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 2 | Bảng 1.1, dòng Task 2, cột Đầu ra: "Sớm, Vừa hoặc Sát ngày" | Thiếu phần "xác suất từng thời điểm" trong khi Task 1 ghi kèm "xác suất hủy", mục 1.2.3 yêu cầu Task 2 cho xác suất từng thời điểm và ứng dụng hiển thị cả 3 xác suất. | bao_cao/danh_gia_nguon/van_ban/01.txt:16, 30 (P203, P211); src/huy_phong.py:40-48; app/trang_huy_phong.py:131-132 | Thiếu | Sửa cột Đầu ra của Task 2 thành "Sớm, Vừa hoặc Sát ngày, xác suất từng thời điểm". |
| 2 | 2 | Bảng 1.1, dòng Task 4, cột Đầu ra: "Tiêu cực, Trung lập hoặc Tích cực" | Thiếu phần xác suất từng lớp cảm xúc (ứng dụng hiển thị xác suất 3 lớp khi kiểm tra một đánh giá). | app/trang_danh_gia.py:55-56; src/danh_gia.py:30, 34-36 | Gợi ý | Sửa thành "Tiêu cực, Trung lập hoặc Tích cực, xác suất từng lớp". |
| 3 | 2 | P208: "Đánh giá có kết quả trái ngược sẽ được báo mâu thuẫn để nhân viên đọc lại." | Chưa nhắc tới đầu ra giải thích từ khóa/đặc điểm ảnh hưởng nhiều nhất đến số sao trên màn hình kiểm tra một đánh giá. | app/trang_danh_gia.py:36, 61-65; src/danh_gia.py:39-44 | Gợi ý | Bổ sung một câu ngắn: khi kiểm tra một đánh giá, ứng dụng còn hiển thị các từ khóa và đặc điểm ảnh hưởng mạnh nhất đến số sao ước lượng. |

**Cần thêm:**
- Bổ sung xác suất đầu ra vào cột "Đầu ra" của Task 2 (bắt buộc để khớp 1.2.3) và Task 4 trong `Bảng 1.1`.
**Cần bớt:** Không.
**Đoạn viết lại:**
Cập nhật dòng Task 2 và Task 4 trong `Bảng 1.1` (giữ nguyên các dòng còn lại) và thêm 1 câu cuối `[P208]`:
- Dòng Task 2, cột Đầu ra: `Sớm, Vừa hoặc Sát ngày, xác suất từng thời điểm`
- Dòng Task 4, cột Đầu ra: `Tiêu cực, Trung lập hoặc Tích cực, xác suất từng lớp`
- Thay `[P208]` bằng:
> ‒ Phân tích đánh giá: số sao, cảm xúc và cờ khẩn (dấu báo đánh giá cần phản hồi gấp) được đối chiếu với nhau. Đánh giá có kết quả trái ngược sẽ được báo mâu thuẫn để nhân viên đọc lại; ở chế độ kiểm tra một đánh giá, hệ thống còn hiển thị các từ khóa và đặc điểm tác động mạnh nhất đến số sao dự đoán.

## 1.2.3 Mục tiêu cần đạt được
**Đánh giá:** Mục 1.2.3 (trang 3, PDF 13) xác định chính xác chỉ số đánh giá chính của cả 5 task (`F1`, `macro-F1`, `MAE`, `macro-F1`, `PR-AUC`) và các ngưỡng vận hành (`7%`, `80%`, `90%`) khớp hoàn toàn với cấu hình hệ thống. Tuy nhiên, mục này nhắc "mô hình cơ sở (baseline)" ở cả 5 task mà chưa định nghĩa ngắn gọn baseline là gì, đồng thời mục tiêu của ứng dụng mới nêu phần dự đoán mẫu đơn lẻ mà bỏ sót yêu cầu xếp hạng ưu tiên danh sách CSV.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 3 | P210–P214: "cao hơn mô hình cơ sở (baseline)" / "thấp hơn baseline" | Chưa giải thích ngắn gọn mô hình cơ sở là lớp tự viết BaselineClassifier/BaselineRegressor không dùng đặc trưng (dự đoán theo phân phối lớp hoặc giá trị trung bình tập train). | src/train_dummy.py:22-89; bao_cao/danh_gia_nguon/van_ban/01.txt:29-33 (P210-P214) | Thiếu | Giải thích trong dấu ngoặc ở lần đầu nhắc tới: "mô hình cơ sở (baseline, tức lớp tự viết BaselineClassifier/BaselineRegressor chỉ dự đoán theo phân phối lớp hoặc trung bình tập train mà không dùng đặc trưng)". |
| 2 | 3 | P215: "Ứng dụng: với một đơn hoặc một đánh giá, trả về kết quả của mọi task thuộc chức năng đó và kết quả đã ghép." | Thiếu mục tiêu xử lý theo lô (CSV) và sắp xếp thứ tự ưu tiên theo tiền nguy cơ mất hoặc mức khẩn như đã đặt vấn đề ở 1.1 và 1.2.1. | src/huy_phong.py:49; app/trang_danh_gia.py:116; bao_cao/danh_gia_nguon/van_ban/01.txt:3-4, 13, 34 (P190-P191, P200, P215) | Thiếu | Bổ sung yêu cầu ứng dụng đọc tệp CSV và sắp xếp danh sách đơn theo tiền nguy cơ mất giảm dần, danh sách đánh giá theo mức khẩn giảm dần. |

**Cần thêm:**
- Định nghĩa ngắn gọn khái niệm mô hình cơ sở (`baseline`).
- Mục tiêu xếp hạng ưu tiên khi nhập danh sách CSV trên ứng dụng.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay `[P210]` và `[P215]` bằng:
> ‒ Task 1: đạt F1 cao hơn mô hình cơ sở (baseline — lớp tự viết BaselineClassifier/BaselineRegressor không dùng đặc trưng, dự đoán theo phân phối lớp hoặc trung bình trên tập train). Hai ngưỡng rủi ro được chọn trên tập validation sao cho tỷ lệ hủy ở nhóm Thấp không quá 7% và ở nhóm Cao ít nhất 80%.
> ...
> ‒ Ứng dụng: với một đơn hoặc một đánh giá, trả về kết quả của mọi task thuộc chức năng đó và kết quả đã ghép; với tệp CSV nhiều mẫu, sắp xếp danh sách đơn theo tiền nguy cơ mất giảm dần và danh sách đánh giá theo mức khẩn giảm dần.

## 1.2.4 Các điều kiện và giới hạn
**Đánh giá:** Mục 1.2.4 (trang 3, PDF 13) nêu được các điều kiện và giới hạn cốt lõi về rò rỉ dữ liệu, phạm vi dữ liệu hai khách sạn và ngôn ngữ tiếng Anh, tính độc lập của hai nguồn dữ liệu, quy ước nhãn đánh giá và giả định tính tiền khi hủy sớm. Tuy nhiên, mục này còn bỏ sót một nhóm cột bị loại do phản ánh trạng thái cuối đơn (`CHANGEABLE_FEATURES` và `reservation_status_date`) và bỏ sót điều kiện đặt cọc `Non Refund` khi tính tiền nguy cơ mất.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 3 | P217: "các cột cho biết kết quả của đơn, như trạng thái cuối và loại phòng được giao, bị loại khỏi đầu vào." | Thiếu ngày cập nhật trạng thái (reservation_status_date) và nhóm 3 cột ghi ở trạng thái cuối của đơn (booking_changes, days_in_waiting_list, required_car_parking_spaces) cũng bị loại khỏi đầu vào các mô hình chính. | src/config.py:45-46, 88-89; docs/eda_summary.md:304, 326-327 | Thiếu | Nêu rõ các cột kết quả (trạng thái cuối, ngày cập nhật trạng thái, loại phòng được giao) và các cột thay đổi đến lúc nhận phòng (số lần sửa đơn, số ngày chờ, chỗ đậu xe) bị loại khỏi đầu vào mô hình chính. |
| 2 | 3 | P221: "phòng bị hủy trước ngày đến hơn 7 ngày được coi là vẫn bán lại được; chỉ trường hợp hủy sát ngày mới làm mất doanh thu." | Thiếu giả định với đơn đặt cọc không hoàn lại (Non Refund): hệ thống gán tiền nguy cơ mất bằng 0 vì khách sạn giữ tiền cọc. | src/huy_phong.py:17-19; app/trang_huy_phong.py:134-135 | Thiếu | Bổ sung điều kiện đơn đặt cọc không hoàn lại (Non Refund) có tiền nguy cơ mất bằng 0. |

**Cần thêm:**
- Nhóm cột `CHANGEABLE_FEATURES` và `reservation_status_date` bị loại khỏi mô hình chính.
- Giả định `money_at_risk = 0` với đơn `Non Refund`.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay `[P217]` và `[P221]` bằng:
> ‒ Thông tin đầu vào: các cột tiết lộ kết quả của đơn (trạng thái cuối, ngày cập nhật trạng thái, loại phòng được giao) và các cột ghi nhận ở trạng thái cuối (số lần sửa đơn, số ngày trong danh sách chờ, số chỗ đậu xe yêu cầu) đều bị loại khỏi đầu vào của các mô hình chính. Riêng cột quốc gia có thể được cập nhật khi khách nhận phòng, và bộ dữ liệu không có thông tin để kiểm chứng điều này.
> ...
> ‒ Giả định khi tính tiền: phòng bị hủy trước ngày đến hơn 7 ngày được coi là vẫn bán lại được, chỉ trường hợp hủy sát ngày mới làm mất doanh thu; riêng đơn có hình thức đặt cọc không hoàn lại (Non Refund) được tính tiền nguy cơ mất bằng 0 do khách sạn giữ tiền cọc.

---

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ MÔ HÌNH LIÊN QUAN

## 2.1 Kiến thức nền tảng
**Đánh giá:** Đây là đề mục cha dẫn vào năm tiểu mục `2.1.1`–`2.1.5` và không có nội dung riêng. Việc nhóm năm kỹ thuật nền tảng trước khi sang từng mô hình giúp tránh lặp lại ở phần sau, nhưng cần lưu ý template Chương 2 chưa có tiểu mục riêng cho chỉ số đánh giá và baseline nên các phần này cần được lồng ghép hợp lý vào các mục hiện có.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 2.1.1 One-hot Encoding
**Đánh giá:** Mục 2.1.1 (trang 4, PDF 14) trình bày công thức `(2.1)` đúng bản chất, giải thích chính xác việc gộp quốc gia/đại lý ít gặp và giữ nguyên thang đo các biến số cho Random Forest, khớp hoàn toàn với `src/features.py` và cấu hình hai task đặt phòng. Điểm thiếu nhẹ là chưa nêu bước điền giá trị thiếu của `country` trước khi mã hóa và cách xử lý giá trị lạ chưa từng gặp trên tập train.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 4 | Công thức (2.1): x_j = 1(c = c_j) | Ký hiệu hàm chỉ thị "1(...)" viết thẳng thường, dễ nhìn nhầm là phép nhân với 1 nếu đọc nhanh; nên in đậm hoặc viết rõ là hàm chỉ thị I(c = c_j) hay 1{c = c_j}. | bao_cao/danh_gia_nguon/van_ban/02.txt:5-6 (P228-P229); bc_pdf.txt:472-486; Ảnh trang p014.png | Gợi ý | Dùng ký hiệu 1{c = c_j} hoặc I(c = c_j) và giải thích ngắn là hàm chỉ thị. |
| 2 | 4 | P229–P230: "Bộ mã hóa xác định danh sách cột trên tập train và giữ nguyên danh sách này khi xử lý đơn mới." | Chưa nêu: (1) cột quốc gia thiếu được điền thành "Unknown" trước khi One-hot Encoding; (2) khi gặp giá trị mới ngoài tập train, các cột phân loại thông thường cho toàn số 0 (handle_unknown="ignore"), còn quốc gia/đại lý được đưa vào cột gộp ít gặp (handle_unknown="infrequent_if_exist"). | src/features.py:57-60, 68-70; src/clean.py:25 | Thiếu | Bổ sung 1–2 câu về điền "Unknown" cho quốc gia bị thiếu và cơ chế xử lý giá trị lạ trên dữ liệu mới. |

**Cần thêm:**
- Cách điền `Unknown` cho `country` bị thiếu và cách xử lý nhãn chưa từng thấy (`ignore` vs `infrequent_if_exist`) khi suy luận trên dữ liệu mới.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay đoạn `[P230]` bằng:
> Cả hai bài toán về đơn đặt phòng đều điền nhãn riêng "Unknown" cho các đơn thiếu quốc gia rồi gộp các quốc gia ít gặp (cùng giá trị lạ trên dữ liệu mới) vào một cột chung. Task 1 (Có hủy không) cũng gộp mã đại lý theo cách này, còn Task 2 (Thời điểm hủy) không dùng mã đại lý. Với các thuộc tính phân loại còn lại, giá trị chưa từng xuất hiện trên tập train nhận giá trị 0 ở mọi cột nhị phân tương ứng. Các cột số như số ngày đặt trước và tổng số đêm lưu trú được giữ nguyên giá trị khi đưa vào cây.

## 2.1.2 TF-IDF
**Đánh giá:** Mục 2.1.2 (trang 4–5, PDF 14–15) đối chiếu rất khớp với `TfidfVectorizer` và `TextFeatures` trong `src/features.py`: cả công thức làm trơn IDF và chuẩn hóa L2 `(2.2)`, phân biệt `tf` thường (Lasso) với `1 + ln(f)` (Softmax, Logistic), bốn đặc trưng khen/chê `(2.3)`, ba đặc trưng phủ định/độ dài của Softmax, cũng như quy tắc chia và chặn theo phân vị 99% `(2.4)`. Tuy nhiên, mục này thiếu trích dẫn nguồn từ điển Hu & Liu `[3]`, `[4]`, chưa nêu ngưỡng lọc từ vựng (`min_df`, `max_features`) và việc giữ stop words, đồng thời có một câu diễn đạt thiếu chủ ngữ ở `[P239]`.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 5 | P237: "Lasso và Softmax ghép thêm bốn đặc trưng tính theo từ điển khen, chê." | Chưa trích dẫn nguồn từ điển cảm xúc Hu & Liu (2004) [3], [4] dù code dùng lexicon Hu & Liu và Tài liệu tham khảo có liệt kê [3], [4]. | src/features.py:93-96; bao_cao/danh_gia_nguon/van_ban/06.txt:4-5 (TLTK [3], [4]); bao_cao/danh_gia_nguon/van_ban/02.txt:14 (P237) | Thiếu | Bổ sung trích dẫn "theo từ điển cảm xúc Hu và Liu [3], [4]". |
| 2 | 4 | P232: "Từ vựng và tần suất xuất hiện của từng từ trong tập văn bản được xác định trên tập train." | Chưa nêu nguyên tắc lọc từ hiếm theo số đánh giá chứa từ (min_df: Task 3 là 2 đánh giá, Task 4 và Task 5 là 3 đánh giá), giới hạn kích thước từ vựng (max_features) và lý do không loại bỏ stop words tiếng Anh (vì chứa "not", "no", "never"). | src/features.py:83-86; src/tasks.py:96-98; docs/eda_summary.md:394, 411-421; models/final/so_sao__lasso.json:5-6; models/final/cam_xuc__softmax.json:5-6; models/final/review_khan__logistic.json:5-6 | Thiếu | Bổ sung 1–2 câu về lọc từ xuất hiện trong ít nhất min_df đánh giá (Task 3 là 2, Task 4 và 5 là 3), giới hạn max_features mục phổ biến nhất và giữ lại stop words để bảo toàn từ phủ định. |
| 3 | 5 | P239: "Đặc trưng thứ hai chỉ đếm những lần có ít nhất một từ khen trong hai từ kế tiếp rồi chia cho n." | Diễn đạt thiếu chủ ngữ ("những lần" gì), dễ hiểu nhầm là đếm bất kỳ vị trí nào trước từ khen thay vì đếm lần xuất hiện của từ phủ định. | src/features.py:101, 105, 109; bao_cao/danh_gia_nguon/van_ban/02.txt:16 (P239); Ảnh trang p015.png | Nên sửa | Sửa thành "Đặc trưng thứ hai đếm số lần xuất hiện của “not”, “no” hoặc “never” mà trong hai từ kế tiếp có ít nhất một từ khen, rồi chia cho n." |
| 4 | 5 | P240: "nằm trong đoạn [-1,1]" | Dấu phẩy không có khoảng trắng dễ nhầm với số thập phân tiếng Việt "-1,1". | bao_cao/danh_gia_nguon/van_ban/02.txt:17 (P240); bc_pdf.txt:620; Ảnh trang p015.png | Nên sửa | Viết thành "[-1; 1]". |

**Cần thêm:**
- Trích dẫn tài liệu `[3]`, `[4]` cho từ điển khen/chê.
- Nêu cơ chế lọc từ vựng (`min_df` là số đánh giá chứa từ: Task 3 là 2, Task 4 và 5 là 3; `max_features`) và việc giữ lại stop words.
- Giải thích ngắn ý nghĩa của hai đại lượng `r` (mức độ lẫn lộn khen – chê) và `h` (độ cân bằng khen – chê) ngay sau `(2.3)`.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay `[P232]` và `[P237]`–`[P240]` bằng:
> TF-IDF biểu diễn mỗi đánh giá bằng một vectơ trọng số của các từ đơn và cặp từ liên tiếp (1-gram và 2-gram). Chẳng hạn, “clean” và “not clean” có thể nhận hai hệ số riêng. Từ vựng và tần suất xuất hiện của từng từ được xác định trên tập train; chỉ các từ hoặc cụm từ xuất hiện trong ít nhất `min_df` đánh giá (Task 3 là 2 đánh giá; Task 4 và Task 5 là 3 đánh giá) mới được giữ lại và giới hạn ở `max_features` mục phổ biến nhất. Danh sách stop words tiếng Anh không bị loại bỏ để tránh mất các từ phủ định như “not”, “no” và “never”.
> ...
> Lasso và Softmax ghép thêm bốn đặc trưng tính theo từ điển khen, chê của Hu và Liu [3], [4]. Gọi L là số từ trong đánh giá, n = max(L, 1), a và c lần lượt là số lần xuất hiện của từ khen và từ chê. Hai tỷ lệ a/n và c/n đo tần suất khen và chê. Hai đặc trưng còn lại là r (mức độ xuất hiện đồng thời khen và chê) và h (độ chênh lệch tương đối giữa hai loại từ):
> [Công thức (2.3)]
> Softmax bổ sung hai đặc trưng phủ định và một đặc trưng độ dài. Đặc trưng thứ nhất là số lần xuất hiện của “not”, “no” hoặc “never” chia cho n. Đặc trưng thứ hai đếm số lần xuất hiện của một trong ba từ phủ định đó mà trong hai từ kế tiếp có ít nhất một từ khen, rồi chia cho n. Cách đếm này bao quát cả “not good” và “not very clean”. Đặc trưng độ dài là ln(1 + L).
> Mỗi cột bổ sung có một hệ số tỷ lệ riêng bằng phân vị thứ 99 của giá trị tuyệt đối trên tập train. Nếu phân vị này bằng 0, hệ số tỷ lệ nhận giá trị 1. Với giá trị gốc v và hệ số tỷ lệ s, giá trị đưa vào mô hình nằm trong đoạn [-1; 1]:

## 2.1.3 Hàm mất mát và Regularization L1/L2
**Đánh giá:** Mục 2.1.3 (trang 5–6, PDF 15–16) nêu đúng dạng hàm mất mát bình phương (Lasso), Cross-entropy (Softmax, Logistic) và hệ số phạt L1/L2 trong `(2.5)`–`(2.6)`, khớp với `src/train_lasso.py`, `src/train_softmax.py` và `src/train_logistic.py`. Tuy nhiên, mục này còn nông ở phần liên hệ lý thuyết: các ký hiệu trong `(2.5)` chưa được định nghĩa tường minh (nhất là với Logistic Regression chỉ có một xác suất `p_i`), và báo cáo chưa nối hàm mất mát lúc huấn luyện với lý thuyết **chỉ số đánh giá** (vì sao dữ liệu mất cân bằng và bài toán xếp hạng/hồi quy cần các chỉ số riêng như F1, macro-F1, PR-AUC, MAE chứ không dùng thẳng Accuracy hay loss để kết luận).

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 5 | P244–(2.5): "Với mẫu i, hai dạng mất mát là: l_i^reg = (y_hat_i - y_i)^2, l_i^cls = -ln(p_{i, y_i})" | Chưa định nghĩa y_hat_i, y_i và p_{i, y_i} trước công thức (2.5). Với Logistic Regression (nhãn y_i thuộc {0, 1} và mô hình chỉ trả về một xác suất p_i), ký hiệu p_{i, y_i} không khớp trực tiếp nếu không quy ước p_{i,1} = p_i và p_{i,0} = 1 - p_i. | src/train_logistic.py:88-91; bao_cao/danh_gia_nguon/van_ban/02.txt:21-22 (P244-P245); Ảnh trang p015.png | Thiếu | Định nghĩa rõ y_i, ŷ_i và p_(i, y_i) ngay trước (2.5), đồng thời ghi chú trường hợp 2 lớp: p_(i,1) = p_i và p_(i,0) = 1 - p_i. |
| 2 | 5–6 | P243–P249 (toàn mục 2.1.3) | Chưa phân biệt vai trò của hàm mất mát khi tối ưu (cần khả vi/trơn, như MSE cho Lasso hay Cross-entropy cho Logistic/Softmax) với các chỉ số đánh giá mô hình trên dữ liệu lệch lớp (F1, macro-F1, PR-AUC tính bằng average_precision_score) và hồi quy (MAE). | bao_cao/danh_gia_nguon/van_ban/01.txt:29-33 (P210-P214); src/metrics.py:12-45; src/tasks.py:12-24 | Thiếu | Bổ sung 1 đoạn ngắn làm rõ mối liên hệ giữa hàm mất mát huấn luyện và nhóm chỉ số đánh giá (giải thích vì sao Accuracy không phản ánh đúng chất lượng trên lớp thiểu số và vì sao cần F1, macro-F1, PR-AUC theo average_precision_score, MAE). |

**Cần thêm:**
- Định nghĩa đầy đủ các ký hiệu trong `(2.5)` và quy ước cho trường hợp nhị phân.
- Đoạn lý thuyết phân biệt hàm mất mát huấn luyện với chỉ số đánh giá cho bài toán phân loại mất cân bằng và hồi quy.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay `[P244]` và thêm cuối mục sau `[P249]`:
> Hàm mất mát đo sai lệch giữa dự đoán và nhãn thật trong quá trình tối ưu tham số. Với mẫu i, gọi y_i là nhãn thật, ŷ_i là dự đoán trên thang nhãn huấn luyện (với hồi quy) và p_(i, y_i) là xác suất mô hình gán cho lớp đúng (trong phân loại nhị phân với y_i ∈ {0, 1}, quy ước p_(i,1) = p_i và p_(i,0) = 1 - p_i). Lasso tính bình phương sai số trên thang nhãn đã chuẩn hóa, còn Softmax và Logistic dùng Cross-entropy, tức logarit âm của xác suất gán cho lớp đúng:
> [Công thức (2.5)]
> ... *(giữ nguyên `[P246]`–`[P249]`)*
>
> Trong đánh giá mô hình, hàm mất mát huấn luyện (vốn ưu tiên tính trơn và khả vi cho quá trình tối ưu) không đồng nhất với chỉ số đánh giá chất lượng cuối cùng. Khi dữ liệu mất cân bằng như dự đoán hủy phòng hay nhận diện đánh giá khẩn, chỉ số Accuracy có thể vẫn cao nếu mô hình chỉ đoán lớp đa số; do đó bài toán phân loại cần dùng các chỉ số dựa trên Precision, Recall như F1, macro-F1 và PR-AUC (tính bằng average_precision_score), còn bài toán hồi quy số sao đối chiếu sai lệch thực tế bằng sai số tuyệt đối trung bình (MAE).

## 2.1.4 Mini-batch Gradient Descent và Momentum
**Đánh giá:** Mục 2.1.4 (trang 6, PDF 16) mô tả chính xác công thức cập nhật Momentum `(2.7)` và sự khác biệt giữa cách cộng gradient L2 trực tiếp (Softmax, Logistic) với bước Soft-thresholding tách riêng cho L1 (Lasso) trong code `src/train_*.py`. Tuy nhiên, mô tả cơ chế giảm learning rate thích ứng ở `[P253]` còn thiếu điều kiện ngưỡng cải thiện `tol` và ngưỡng dừng khi `η_t / 5 ≤ 10⁻⁶`.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 6 | P253: "Softmax và Logistic chia η_t cho 5 khi hàm mục tiêu không cải thiện trong 5 epoch liên tiếp." | Thiếu ngưỡng cải thiện tối thiểu tol (code kiểm tra monitor < best - tol với tol = 0,0001 ở cấu hình chốt Task 4–5) và thiếu điều kiện dừng khi η_t / 5 ≤ 10⁻⁶. | src/train_softmax.py:188, 194-201; src/train_logistic.py:188, 194-201; models/final/cam_xuc__softmax.json:21; models/final/review_khan__logistic.json:21 | Thiếu | Sửa thành "...không cải thiện quá ngưỡng tol trong 5 epoch liên tiếp, đến khi η_t / 5 ≤ 10⁻⁶ thì dừng huấn luyện." |
| 2 | 6 | P253: "Ở bước t, θ gồm các hệ số và hệ số chặn... Đại lượng η_t là learning rate... v_0 = 0." | Chưa nói rõ chỉ số t là bước cập nhật theo từng mini-batch trong khi η_t chỉ thay đổi giữa các epoch (giữ không đổi trong suốt một epoch), và v_0 là vectơ 0 cùng kích thước với θ. | src/train_lasso.py:122, 132-143; src/train_softmax.py:146, 157-169 | Gợi ý | Bổ sung cụm làm rõ t là bước cập nhật từng batch, η_t giữ cố định trong mỗi epoch và v_0 là vectơ 0 cùng chiều với θ. |

**Cần thêm:**
- Điều kiện ngưỡng `tol` và điều kiện dừng của lịch `adaptive` learning rate.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay `[P253]` bằng:
> Ở bước cập nhật mini-batch thứ t, θ gồm các hệ số và hệ số chặn, g_t là gradient của phần khả vi trong hàm mục tiêu trên batch hiện tại. Đại lượng η_t là learning rate (giữ cố định trong suốt một epoch), μ là hệ số Momentum và v_0 là vectơ 0 cùng kích thước với θ. Lasso giữ η_t cố định; Softmax và Logistic chia η_t cho 5 khi hàm mục tiêu không giảm thêm quá ngưỡng tol trong 5 epoch liên tiếp, và dừng khi η_t / 5 ≤ 10⁻⁶.

## 2.1.5 Sigmoid Calibration
**Đánh giá:** Mục 2.1.5 (trang 6–7, PDF 16–17) nêu đúng công thức chuyển đổi logit và Sigmoid `(2.8)`–`(2.9)` khớp với cài đặt của `CalibratedClassifierCV(..., method="sigmoid")` trong scikit-learn 1.10.0 (`_ensure_logits` và `_SigmoidCalibration`). Tuy nhiên, về mặt lý thuyết mục này còn quá mỏng: chưa gọi tên phương pháp Platt Scaling, chưa nêu nguyên lý ước lượng hai tham số `(a, b)` qua tối ưu log-loss trên tập validation, chưa phân tích ý nghĩa tham số, tác động đến các chỉ số đánh giá (giữ nguyên ROC-AUC/PR-AUC qua `average_precision_score` nhưng đổi Brier, Log-loss, ngưỡng 0,5), chưa nói rõ hai luồng nhãn ở Task 2 (ứng dụng lấy `argmax` xác suất đã hiệu chỉnh, còn đánh giá chuẩn giữ nhãn thô qua `CalibratedKeepLabel`), cũng như rủi ro dùng chung tập validation.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 6 | P256: "Sigmoid Calibration giữ cố định các cây và ước lượng hai tham số a, b trên tập validation." | Thiếu tên chuẩn (Platt Scaling) và cơ chế ước lượng (tối ưu log-loss / hợp lý cực đại của mô hình logistic một chiều theo s trên tập validation), thiếu ý nghĩa trực giác của a (độ dốc, thường a < 0 để bảo toàn thứ tự tăng của p̂) và b (độ lệch nền). | src/finalize.py:64, 85; sklearn/calibration.py:1112-1164; kiểm tra trực tiếp models/final/xac_suat_huy__random_forest.pkl (a = -1,0513, b = 0,5340) | Thiếu | Nêu tên Platt Scaling, cách ước lượng (a, b) bằng tối ưu log-loss trên tập validation và ý nghĩa của a, b. |
| 2 | 6–7 | P256–P260 (toàn mục 2.1.5) | Thiếu liên kết lý thuyết với đánh giá hiệu chỉnh và hai luồng xử lý nhãn của Task 2: (1) không nhắc Brier score và Log-loss để đo chất lượng xác suất; (2) không nêu biến đổi đơn điệu nhị phân giữ nguyên ROC-AUC/PR-AUC (average_precision_score) nhưng làm thay đổi điểm tại ngưỡng 0,5; (3) không nêu chuẩn hóa OvR ở (2.9) có thể làm đổi lớp argmax ở Task 2 nên có hai luồng (ứng dụng và val_ung_dung lấy argmax xác suất đã hiệu chỉnh, còn đánh giá chuẩn qua metrics.score dùng CalibratedKeepLabel giữ nhãn thô), cùng rủi ro lạc quan khi hiệu chỉnh trên chính tập validation. | src/calibrate.py:4-8; src/finalize.py:64-92; src/metrics.py:19-21, 57-60; src/huy_phong.py:40-41; bao_cao/danh_gia_nguon/van_ban/10.txt:3-11 (Bảng PL.2) | Thiếu | Bổ sung đoạn phân tích tác động của hiệu chỉnh lên chỉ số xếp hạng (ROC-AUC, PR-AUC theo average_precision_score), chỉ số tại ngưỡng, thước đo Brier/Log-loss, làm rõ hai luồng nhãn của Task 2 (ứng dụng lấy argmax xác suất đã hiệu chỉnh vs đánh giá chuẩn giữ nhãn thô bằng CalibratedKeepLabel) và lưu ý tính độc lập dữ liệu hiệu chỉnh. |
| 3 | 6 | P256: "trong khoảng (0,1)" | Không gian giữa 0 và 1 có thể nhầm với số thập phân 0,1 theo chuẩn dấu phẩy tiếng Việt. | bao_cao/danh_gia_nguon/van_ban/02.txt:33 (P256); bc_pdf.txt:771; Ảnh trang p016.png | Nên sửa | Viết thành "(0; 1)". |
| 4 | 6 | P258–(2.9): "Gọi r_k là đầu ra của hàm thứ k." | Chưa viết rõ biểu thức r_k = 1 / (1 + exp(a_k · s_k + b_k)) với s_k = ln(p̂_k / (1 - p̂_k)) để nối trực tiếp từ (2.8) sang (2.9). | bc_pdf.txt:773-813; sklearn/calibration.py:78-159, 1164; Ảnh trang p016.png | Gợi ý | Bổ sung biểu thức r_k theo a_k, b_k, s_k ngay trong câu dẫn trước (2.9). |

**Cần thêm:**
- Nêu bản chất Platt Scaling (ước lượng `(a, b)` theo log-loss trên tập validation) và ý nghĩa hai tham số.
- Phân tích tác động của hiệu chỉnh lên `ROC-AUC`/`PR-AUC` (`average_precision_score`), ngưỡng quyết định, hai luồng nhãn của Task 2 (ứng dụng lấy `argmax` xác suất đã hiệu chỉnh vs đánh giá chuẩn dùng `CalibratedKeepLabel` giữ nhãn thô), thước đo chất lượng xác suất (`Brier`, `Log-loss`) và hạn chế khi dùng chung tập validation.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay `[P256]`–`[P260]` bằng:
> Khi Random Forest cân bằng lớp bằng trọng số, tỷ trọng của một lớp tại lá phản ánh phân phối đã điều chỉnh trọng số chứ không trùng với tần suất quan sát thực tế. Sigmoid Calibration (còn gọi là Platt Scaling) giữ cố định các cây và ước lượng hai tham số a, b bằng cách tối ưu hàm Log-loss của mô hình logistic một chiều trên tập validation. Gọi p̂ là xác suất thô do Random Forest trả về, giá trị này được chặn trong khoảng (0; 1) trước khi lấy logit s:
> [Công thức (2.8)]
> Trong đó, a điều chỉnh độ dốc (với a < 0 để bảo toàn thứ tự đồng biến của p̂) và b hiệu chỉnh mức xác suất nền về tỷ lệ thực tế. Về mặt đánh giá, chất lượng xác suất sau hiệu chỉnh được kiểm tra bằng Brier score và Log-loss. Với bài toán hai lớp, phép biến đổi đơn điệu này không làm thay đổi thứ tự xếp hạng nên giữ nguyên ROC-AUC và PR-AUC (tính bằng average_precision_score), nhưng dịch chuyển xác suất tuyệt đối nên tác động trực tiếp đến Precision, Recall và F1 tại các ngưỡng cố định.
> Ở Task 1, ứng dụng dùng xác suất hủy đã hiệu chỉnh để kết luận có hủy hay không ở ngưỡng 0,5 và phân mức rủi ro. Ở Task 2, mỗi lớp có một hàm Sigmoid một đối tất cả (one-vs-rest) riêng r_k = 1 / (1 + exp(a_k · s_k + b_k)) với s_k = ln(p̂_k / (1 - p̂_k)). Ba giá trị được chuẩn hóa để tổng ba xác suất bằng 1:
> [Công thức (2.9)]
> Vì ba lớp hiệu chỉnh độc lập rồi mới chuẩn hóa theo (2.9), thứ tự lớp có xác suất lớn nhất q_k có thể thay đổi nhẹ so với xác suất thô. Do đó, hệ thống tách hai luồng cho Task 2: trên ứng dụng (và khi chấm val_ung_dung), kết quả lấy lớp có xác suất đã hiệu chỉnh q_k cao nhất (argmax) làm nhãn thời điểm hủy; còn khi đánh giá chuẩn trên tập validation, lớp bọc CalibratedKeepLabel giữ nguyên nhãn dự đoán từ xác suất thô của Random Forest trong khi vẫn tính Log-loss theo xác suất đã hiệu chỉnh. Việc ước lượng (a, b) trên cùng tập validation dùng để chọn cấu hình cũng cần được lưu ý như một nguồn thiên lệch lạc quan khi đánh giá chất lượng xác suất.

## 2.2 Các mô hình/phương pháp liên quan
**Đánh giá:** Đây là đề mục cha dẫn vào bốn mô hình học máy chính (`2.2.1`–`2.2.4`), không có nội dung riêng. Cấu trúc trình bày từng mô hình theo mạch nguyên lý – công thức – kiến trúc/ưu nhược điểm – gắn với bài toán rất rõ ràng và đồng đều.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 2.2.1 Random Forest
**Đánh giá:** Mục 2.2.1 (trang 7–8, PDF 17–18) mô tả sát phần tự cài đặt `DecisionTree` và `RandomForest` (`src/train_decision_tree.py`, `src/train_random_forest.py`), từ lấy mẫu Bootstrap, trọng số lớp `m/(K m_c)`, ngưỡng chia giữa hai giá trị liên tiếp khác nhau, điều kiện dừng tạo lá đến Soft Voting `(2.14)`. Tuy nhiên, có **lỗi ký hiệu toán học** ở `(2.10)` và `(2.12)` (`c ∈ C` trong khi lại định nghĩa `C là số lớp`), lỗi lẫn phông chữ công thức và chữ thường trong `[P264]–[P272]`, đồng thời thiếu giải thích cách tính độ quan trọng đặc trưng (`feature_importances_`) và phân biệt đếm mẫu thô với tổng trọng số khi chia nút.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 7 | Công thức (2.10), (2.12) và P266: "Σ_{c ∈ C} ... Trong đó, p_c là xác suất có nhãn c trong S và C là số lớp." | Lỗi ký hiệu tập hợp và số lượng: vừa định nghĩa "C là số lớp" (một số nguyên, lại mâu thuẫn với K lớp vừa dùng ở P264 ngay trên), vừa viết c ∈ C như thể C là tập hợp nhãn. | bc_pdf.txt:841-912; bao_cao/danh_gia_nguon/van_ban/02.txt:41-47 (P264-P270); Ảnh trang p017.png | Sai | Thống nhất dùng K là số lớp (như P264) và viết tổng từ c = 1 đến K trong cả (2.10) và (2.12), hoặc định nghĩa rõ tập hợp nhãn C nếu giữ c ∈ C. |
| 2 | 7–8 | P264, P266, P268, P270, P272: "trong S", "C là số lớp", "A = v", "với G(S) chính là Gini(S)" | Lẫn lộn phông chữ: một số biến gõ bằng chữ thẳng thường (S, C, A, v, c, G(S), Gini(S)) xen kẽ với đối tượng công thức in nghiêng (p_c, Entropy(S), S_v, GG(S, A)). Câu "với G(S) chính là Gini(S)" lặp từ. | bc_pdf.txt:841-939; bao_cao/danh_gia_nguon/van_ban/02.txt:41-49 (P264-P272); Ảnh trang p017.png–p018.png | Nên sửa | Đưa toàn bộ ký hiệu biến (S, A, v, c, K, G(S), Gini(S)) về cùng định dạng công thức như phần còn lại; định nghĩa gọn G(S) = Gini(S) ngay trước (2.13). |
| 3 | 7–8 | P268: "Entropy(S) là độ hỗn loạn ban đầu của tập dữ liệu" và P272–P273 | Chưa nói rõ: (1) S là tập mẫu tại nút đang xét chứ không chỉ toàn bộ tập train; (2) quy ước 0·log_2(0) = 0; (3) trong code, tỷ trọng kích thước nhánh con abs(S_v)/abs(S) dùng tổng trọng số mẫu nhưng điều kiện số mẫu tối thiểu mỗi lá (min_samples_leaf) và điều kiện chia nút (min_samples_split) lại kiểm tra theo số lượng mẫu gốc n. | src/train_decision_tree.py:54-55, 86, 96-103, 160; Ảnh trang p017.png–p018.png | Thiếu | Sửa "tập dữ liệu" thành "tập mẫu tại nút đang xét", nêu quy ước 0·log_2(0) = 0 và làm rõ số mẫu tối thiểu ở lá/nút tính trên số mẫu gốc. |
| 4 | 8 | P274–P276 (sau công thức (2.14)) | Chưa nêu nguyên lý tính độ quan trọng đặc trưng (feature_importances_: cộng mức giảm độ hỗn tạp có trọng số nút trên từng cây, chuẩn hóa về tổng 1 rồi lấy trung bình qua B cây), trong khi Chương 4 và Phụ lục PL.3 dùng chỉ số này để giải thích mô hình. | src/train_decision_tree.py:147, 165, 170, 193; src/train_random_forest.py:79; bao_cao/danh_gia_nguon/van_ban/10.txt:14-18 (Bảng PL.3) | Thiếu | Bổ sung 1–2 câu mô tả cách tính độ quan trọng đặc trưng ngay sau phần Soft Voting (2.14). |

**Cần thêm:**
- Giải thích cơ chế tính độ quan trọng đặc trưng (`feature_importances_`) của Random Forest.
- Quy ước `0 log_2(0) = 0` và phân biệt rõ phép tính theo tổng trọng số (trong IG/GG, xác suất lá) với phép đếm số mẫu thô (trong điều kiện dừng và `min_samples_leaf`).
**Cần bớt:**
- Lối diễn đạt lặp `"còn G(S) đo mức độ không thuần trong phân phối nhãn, với G(S) chính là Gini(S)"`.
**Đoạn viết lại:**
Thay `[P265]`–`[P275]` (giữ nguyên các công thức sau khi sửa `(2.10)` và `(2.12)` dùng Σ_(c=1)^K):
> [Công thức (2.10): Entropy(S) = -Σ_(c=1)^K p_c · log₂(p_c)]
> Trong đó, p_c là tỷ trọng có nhãn c trong tập mẫu S tại nút đang xét (quy ước 0·log₂(0) = 0) và K là số lớp. Information Gain đo lượng thông tin thu được khi chia tập S theo một thuộc tính A:
> [Công thức (2.11)]
> Trong đó, Entropy(S) là độ hỗn loạn tại nút trước khi chia, S_v là tập con của S ứng với nhánh v ∈ Values(A) và |S_v| / |S| là tỷ trọng kích thước của nhánh con. Gini Impurity đo mức độ không thuần của phân phối nhãn trong nút:
> [Công thức (2.12): Gini(S) = Σ_(c=1)^K p_c · (1 - p_c) = 1 - Σ_(c=1)^K p_c²]
> Đặt G(S) = Gini(S), Gini Gain đo mức giảm độ hỗn tạp thu được khi chia tập S theo thuộc tính A:
> [Công thức (2.13)]
> Với đặc trưng số, A là phép so sánh với một ngưỡng nên v ứng với hai nhánh trái và phải. Khi dùng trọng số lớp, p_c là tỷ trọng có trọng số của lớp c, còn kích thước |S| và |S_v| trong công thức tính theo tổng trọng số các mẫu trong tập; riêng điều kiện số mẫu tối thiểu tại nút và tại lá vẫn đếm theo số lượng đơn thực tế. Entropy và Gini đều bằng 0 khi mọi mẫu tại nút thuộc cùng một lớp.
> Cây xét các ngưỡng trung điểm giữa hai giá trị liên tiếp khác nhau của từng đặc trưng được chọn ngẫu nhiên tại nút. Trong các phép chia bảo đảm số mẫu tối thiểu ở mỗi lá, cây chọn phép chia có IG (khi dùng Entropy) hoặc GG (khi dùng Gini) lớn nhất. Nút trở thành lá khi chỉ còn một lớp, đạt giới hạn độ sâu, không đủ số mẫu tối thiểu để tách hoặc không có phép chia hợp lệ nào làm giảm độ hỗn tạp.
> Về kiến trúc, mỗi cây nhận cùng một đơn x khi dự đoán. Tại mỗi nút trong, đơn đi sang trái nếu giá trị đặc trưng không vượt ngưỡng và sang phải nếu vượt ngưỡng. Lá trả về tỷ trọng có trọng số p_(bc)(x) của từng lớp c trong cây thứ b. Với B cây, Soft Voting lấy trung bình các xác suất theo từng lớp:
> [Công thức (2.14)]
> Để đánh giá mức đóng góp của từng thuộc tính, mỗi phép chia cộng lượng giảm độ hỗn tạp có nhân tỷ trọng mẫu tại nút (theo tổng trọng số) vào độ quan trọng của đặc trưng được chọn, chuẩn hóa tổng bằng 1 trên từng cây rồi lấy trung bình trên toàn bộ B cây.

## 2.2.2 Lasso Regression
**Đánh giá:** Mục 2.2.2 (trang 8–9, PDF 18–19) chính xác hoàn toàn ở cả ba công thức `(2.15)`–`(2.17)`, quy đổi trọng số từ thang chuẩn hóa về thang sao gốc và các con số cấu hình (`10.004` đặc trưng, `α = 0,000001`, toàn bộ `10.004` hệ số khác 0). Có hai điểm cần bổ sung để tăng chiều sâu: làm rõ vì sao `α = 0,000001` không triệt tiêu hệ số nào (bước cắt `ηα = 10^-7` quá nhỏ) và chỉ rõ sự khác biệt giữa tối ưu MSE khi huấn luyện với đánh giá bằng MAE.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 9 | Công thức (2.15): J = (1/(2m)) Σ e_i^2 + α Σ abs(w_j) | Ký hiệu hàm mục tiêu là J, nhưng xuống (2.19) và (2.21) lại đổi sang ký hiệu L (trùng chữ cái L đã dùng cho số từ ở 2.1.2). | bc_pdf.txt:1011-1042, 1170-1197, 1270-1281, 11345-11395; Ảnh trang p019.png, p020.png | Nên sửa | Thống nhất dùng J cho hàm mục tiêu ở cả ba mô hình (2.15), (2.19), (2.21) để khớp luôn với Chương 3. |
| 2 | 9 | P286: "L1 có khả năng loại đặc trưng, nhưng với α = 0,000001, cả 10.004 hệ số của Lasso trong ứng dụng đều khác 0." | Chưa giải thích nguyên nhân trực tiếp theo công thức (2.16): với η = 0,1 và α = 10⁻⁶, ngưỡng cắt Soft-thresholding chỉ bằng ηα = 10⁻⁷ nên hầu như không triệt tiêu trọng số nào về 0. | src/train_lasso.py:102; models/runs/so_sao/lasso_20261228-122152-009276.json:13, 26, 42-43 (η·α = 0,1 × 10⁻⁶ = 10⁻⁷) | Gợi ý | Bổ sung giá trị ngưỡng cắt ηα = 0,1 × 10⁻⁶ = 10⁻⁷ để giải thích vì sao mô hình chưa loại bỏ đặc trưng nào. |
| 3 | 9 | P287: "Hàm mất mát bình phương phù hợp với yêu cầu này: khi độ lệch tuyệt đối tăng gấp đôi, bình phương sai số tăng gấp bốn." | Chưa nhắc rằng chỉ số đánh giá chính của Task 3 là MAE (khác với MSE tối ưu khi train) và hàm MSE có xu hướng kéo dự đoán các mẫu ít gặp (như 1 sao) về gần trung bình. | src/tasks.py:18; src/train_lasso.py:78-80, 146; bao_cao/danh_gia_nguon/van_ban/01.txt:31 (P212); bc_pdf.txt:13182-13184 | Thiếu | Nêu rõ huấn luyện tối ưu MSE vì tính trơn/khả vi và phạt nặng sai số lớn, còn đánh giá hiệu năng đối chiếu bằng MAE; đồng thời lưu ý xu hướng co về trung bình. |

**Cần thêm:**
- Giải thích ngắn mối liên hệ `ηα = 10⁻⁷` với việc `10.004` hệ số đều khác `0`.
- Lưu ý phân biệt hàm tối ưu MSE khi train và chỉ số đánh giá MAE của Task 3.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay `[P286]`–`[P287]` bằng:
> Một ưu điểm của mô hình là khả năng diễn giải. Trước khi giới hạn kết quả, đóng góp của đặc trưng thứ j vào số sao là s_y · w_j · x_j. Dấu của tích này cho biết đặc trưng làm tăng hay giảm số sao ước lượng. L1 có khả năng loại đặc trưng, nhưng ở cấu hình đã chốt (η = 0,1 và α = 0,000001), ngưỡng cắt Soft-thresholding chỉ bằng η·α = 10⁻⁷ nên cả 10.004 hệ số của Lasso trong ứng dụng đều khác 0.
> Trong đề tài, Task 3 (Số sao) cần một ước lượng trên thang có thứ tự. Hàm mất mát bình phương (MSE) khả vi và phạt nặng các dự đoán lệch xa (khi độ lệch tuyệt đối tăng gấp đôi, bình phương sai số tăng gấp bốn), trong khi chất lượng đầu ra cuối cùng được đánh giá bằng MAE trên đoạn [1; 5]. Ứng dụng giữ giá trị dự đoán liên tục và hiển thị các từ hoặc đặc điểm có đóng góp lớn nhất vào số sao.

## 2.2.3 Softmax Regression
**Đánh giá:** Mục 2.2.3 (trang 9–10, PDF 19–20) giải thích tốt cách tính xác suất đa lớp, trọng số lớp `s_i = m / (K m_{y_i})`, số chiều đầu vào `20.007` và nhược điểm Cross-entropy không xét thứ tự giữa các mức cảm xúc. Tuy nhiên, **công thức `(2.19)` có lỗi đánh máy toán học nghiêm trọng** khi viết `ln(p_i, y_i)` thay vì `ln(p_{i, y_i})`, đồng thời thiếu cận tổng `i = 1..m` và dùng chữ `L` cho hàm mục tiêu thay vì `J`.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 10 | Công thức (2.19): L = -(Σ_i s_i ln(p_i, y_i)) / (Σ_i s_i) + (α/2) Σ_{k=1}^K Σ_j w_{kj}^2 | Lỗi công thức: "ln(p_i, y_i)" bị tụt chỉ số y_i lên ngang hàng thành hàm 2 đối số p_i và y_i thay vì chỉ số dưới ln(p_{i, y_i}); ngoài ra tổng theo i thiếu cận từ i = 1 đến m. | src/train_softmax.py:90-96; bc_pdf.txt:1170-1197; Ảnh trang p015.png, p020.png | Sai | Sửa thành J = -(Σ_(i=1)^m s_i ln(p_(i, y_i))) / (Σ_(i=1)^m s_i) + (α/2) Σ_(k=1)^K Σ_j w_(kj)². |
| 2 | 10 | Công thức (2.19): số hạng phạt Σ_{k=1}^K Σ_{j}^K w_{kj}^2 | Dấu tổng thứ hai (theo đặc trưng j) bị ghi cận trên K; K là số lớp, không phải số đặc trưng | src/train_softmax.py:95-96, 131, 142, 145; bc_pdf.txt:1170-1197; Ảnh trang p020.png | Sai | Bỏ cận trên K ở tổng theo j |
| 3 | 10 | Công thức (2.19): Ký hiệu L cho hàm mục tiêu | Không thống nhất với ký hiệu J ở (2.15) và Chương 3 (3.5), đồng thời trùng ký hiệu L (số từ) ở mục 2.1.2. | bc_pdf.txt:1011-1042, 1170-1197, 11345-11395; Ảnh trang p019.png, p020.png | Nên sửa | Đổi L thành J. |
| 4 | 9–10 | P290–P292 | Chưa ghi chú kỹ thuật ổn định số khi tính hàm mũ (trừ max_r z_{ir} trên mỗi mẫu) và cắt xác suất về [10⁻¹⁵; 1] trước khi lấy logarit trong cài đặt. | src/train_softmax.py:57-60, 91 | Gợi ý | Thêm 1 câu ngắn trong phần nguyên lý hoặc chú thích công thức (2.18). |

**Cần thêm:**
- Ghi chú ngắn về kỹ thuật trừ `max_r z_{ir}` để tránh tràn số khi tính `exp(z_{ik})`.
**Cần bớt:** Không.
**Đoạn viết lại:**
Sửa công thức `(2.19)` và phần dẫn `[P291]`–`[P292]` thành:
> Gọi y_i là lớp đúng và m_(y_i) là số mẫu thuộc lớp đó trong tập train gồm m mẫu. Trọng số s_i = m / (K · m_(y_i)) làm cho các lớp có tổng trọng số bằng nhau trên tập train. Hàm mục tiêu kết hợp Cross-entropy có trọng số với mức phạt L2 (khi cài đặt, hàm mũ trừ giá trị lớn nhất theo từng mẫu để tránh tràn số và xác suất được chặn từ 10⁻¹⁵ trước khi lấy logarit):
> [Công thức (2.19): J = -(Σ_(i=1)^m s_i · ln(p_(i, y_i))) / (Σ_(i=1)^m s_i) + (α / 2) · Σ_(k=1)^K Σ_j w_(kj)²]

## 2.2.4 Logistic Regression
**Đánh giá:** Mục 2.2.4 (trang 10–11, PDF 20–21) trình bày chính xác công thức Sigmoid `(2.20)` và hàm mục tiêu Cross-entropy nhị phân kèm phạt L2 `(2.21)`, khớp hoàn toàn với `src/train_logistic.py` (do cấu hình Task 5 dùng `class_weight = None` nên mọi mẫu có trọng số bằng 1). Diễn đạt rõ khả năng diễn giải tuyến tính, hạn chế với phủ định xa và đánh đổi ngưỡng `τ`. Chỉ có một điểm nhỏ về thống nhất ký hiệu hàm mục tiêu `L` sang `J` và ghi chú chặn giá trị `z_i, p_i` khi cài đặt.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 10 | Công thức (2.21): L = -(1/m) Σ_{i=1}^m [y_i ln p_i + (1 - y_i) ln(1 - p_i)] + (α/2) Σ_j w_j^2 | Ký hiệu hàm mục tiêu là L, không thống nhất với J ở (2.15) và Chương 3 (3.5). | bc_pdf.txt:1270-1281, 11345-11395; Ảnh trang p020.png | Nên sửa | Đổi L thành J. |
| 2 | 10 | P297–P300 | Chưa ghi chú giới hạn tránh tràn số trong cài đặt (cắt z_i trong [-35; 35] khi tính Sigmoid và chặn p_i trong [10⁻¹⁵; 1 - 10⁻¹⁵] khi tính Cross-entropy). | src/train_logistic.py:57-58, 89 | Gợi ý | Thêm 1 câu ngắn ghi chú kỹ thuật chặn số học ở phần nguyên lý. |

**Cần thêm:** Không (chỉ bổ sung 1 câu ghi chú chặn số học nếu muốn đồng bộ với code).
**Cần bớt:** Không.
**Đoạn viết lại:**
Đổi `L` thành `J` trong `(2.21)`:
> [Công thức (2.21): J = -(1 / m) · Σ_(i=1)^m [y_i · ln(p_i) + (1 - y_i) · ln(1 - p_i)] + (α / 2) · Σ_j w_j²]

## 2.3 Lựa chọn mô hình/phương pháp
**Đánh giá:** Đây là đề mục cha dẫn vào bốn tiểu mục `2.3.1`–`2.3.4`, không có đoạn văn bản riêng. Bố cục bốn tiểu mục logic, bám sát template.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** Không.
**Cần bớt:** Không.
**Đoạn viết lại:** Không cần.

## 2.3.1 Mối liên hệ giữa các mô hình và đề tài
**Đánh giá:** Mục 2.3.1 (trang 11, PDF 21) tóm tắt đúng sự ánh xạ giữa 4 mô hình chính và 5 task, nêu chính xác Task 2 chỉ học trên đơn đã hủy và ba mô hình đánh giá nhận cùng văn bản độc lập với nhau. Điểm thiếu rõ nhất là chưa đặt các mô hình chính cạnh **mô hình cơ sở (baseline)** (`BaselineClassifier`, `BaselineRegressor`) đã nêu ở Chương 1 và chưa nhắc cây thành phần `DecisionTree` của Random Forest.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 11 | P306: "Hệ thống sử dụng bốn mô hình cho hai chức năng." | Chưa đề cập mô hình cơ sở (baseline: lớp tự viết BaselineClassifier và BaselineRegressor trong src/train_dummy.py) dùng làm mốc so sánh cho cả 5 task, và vai trò của DecisionTree làm cây thành phần trong Random Forest. | src/train_dummy.py:22-89; src/train_decision_tree.py:59-204; src/train_random_forest.py:15, 42; bao_cao/danh_gia_nguon/van_ban/01.txt:29-33 (P210-P214) | Thiếu | Bổ sung 1 đoạn ngắn giới thiệu hai lớp baseline tự viết (BaselineClassifier theo phân phối lớp prior cho 4 task phân loại và BaselineRegressor theo giá trị trung bình mean cho Task 3) dùng làm mốc tối thiểu. |

**Cần thêm:**
- Vai trò của mô hình cơ sở (`BaselineClassifier`, `BaselineRegressor`) làm mốc đối chiếu cho 5 task, và `DecisionTree` là cây thành phần cho Random Forest.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thêm vào cuối mục sau `[P308]`:
> Để đánh giá mức cải thiện thực chất của bốn mô hình trên, mỗi task đều có một mô hình cơ sở (baseline) không sử dụng đặc trưng đầu vào: các bài toán phân loại (Task 1, Task 2, Task 4, Task 5) dùng `BaselineClassifier` dự đoán theo phân phối lớp trên tập train (`prior`), còn bài toán hồi quy (Task 3) dùng `BaselineRegressor` dự đoán giá trị trung bình (`mean`). Ngoài ra, thuật toán `DecisionTree` được cài đặt làm cây thành phần bên trong Random Forest.

## 2.3.2 Lý do lựa chọn mô hình
**Đánh giá:** Mục 2.3.2 (trang 11–12, PDF 21–22) giải thích đúng trực giác lựa chọn từng mô hình theo đặc trưng dữ liệu (chia nhánh phi tuyến theo `lead_time`, `deposit_type`, `adr`; giảm độ phức tạp ở Task 2 ít mẫu; xử lý ma trận TF-IDF thưa trực tiếp ở ba mô hình tuyến tính; tách xác suất khỏi ngưỡng ở Logistic). Tuy nhiên, lý luận còn nông vì thiếu đối chiếu so sánh với các họ mô hình thay thế (vì sao chọn Random Forest thay vì một cây đơn hay hồi quy tuyến tính; vì sao chọn tuyến tính + TF-IDF thay vì cây/rừng trên văn bản hoặc mô hình học sâu; vì sao chọn Lasso L1 thay cho L2 cho Task 3) và dùng lẫn tiếng Việt với tên cột `lead_time`.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 11–12 | P310–P313 (toàn mục 2.3.2) | Chưa so sánh lý do chọn với các phương án thay thế: (1) Random Forest ổn định hơn một cây quyết định đơn lẻ nhờ tổng hợp nhiều cây bootstrap và không đòi hỏi chuẩn hóa/cắt ngoại lệ như mô hình tuyến tính trên dữ liệu bảng; (2) với 10.000–20.000 chiều TF-IDF thưa, mô hình tuyến tính huấn luyện nhanh và giải thích trực tiếp theo từng từ, phù hợp hơn Random Forest hay mô hình ngôn ngữ lớn về chi phí tính toán. | src/features.py:61-65; src/tasks.py:12-25; src/train_ridge.py:52-104; bao_cao/danh_gia_nguon/van_ban/02.txt:87-90 (P310-P313) | Thiếu | Bổ sung phân tích đối chiếu ngắn với các họ mô hình thay thế cho cả hai nhóm dữ liệu (bảng và văn bản thưa) và lý do chọn chuẩn phạt L1/L2 tương ứng. |
| 2 | 11 | P310: "tỷ lệ hủy thay đổi theo số ngày đặt trước... chia đơn theo nhiều ngưỡng của lead_time" | Trong cùng đoạn đổi đột ngột từ tiếng Việt "số ngày đặt trước" sang tên cột code "lead_time" chưa chú thích trước đó. | bao_cao/danh_gia_nguon/van_ban/02.txt:87 (P310); bc_pdf.txt:1317-1322; Ảnh trang p021.png | Nên sửa | Viết "số ngày đặt trước (lead_time)" ở lần đầu xuất hiện trong câu. |

**Cần thêm:**
- So sánh ngắn lý do chọn Random Forest (so với Decision Tree đơn và mô hình tuyến tính trên dữ liệu bảng) và ba mô hình tuyến tính trên TF-IDF (so với mô hình cây trên văn bản nhiều chiều thưa hoặc mô hình phức tạp hơn).
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay `[P310]` và `[P312]` bằng:
> Đối với đơn đặt phòng, trên tập train, tỷ lệ hủy thay đổi phi tuyến theo số ngày đặt trước (`lead_time`), và trung vị số ngày đặt trước cũng khác nhau giữa các lớp Sớm, Vừa và Sát ngày. So với một cây quyết định đơn lẻ dễ quá khớp hoặc các mô hình tuyến tính đòi hỏi chuẩn hóa thang đo và khó tự nắm bắt tương tác nhiều điều kiện, Random Forest có thể chia đơn theo nhiều ngưỡng của `lead_time` kết hợp điều kiện đặt cọc hoặc giá phòng trên từng nhánh mà không cần cắt ngoại lệ hay chuẩn hóa biến số, đồng thời giảm phương sai dự đoán nhờ lấy trung bình nhiều cây.
> ... *(giữ nguyên `[P311]`)*
> Đối với đánh giá của khách, ma trận TF-IDF có tới 10.000–20.000 chiều nhưng rất thưa vì mỗi nhận xét chỉ chứa một phần nhỏ từ vựng. Các mô hình cây khó tối ưu hiệu quả trên không gian thưa hàng chục nghìn chiều, trong khi ba mô hình tuyến tính xử lý trực tiếp ma trận thưa với chi phí tính toán thấp (các phần tử bằng 0 không đóng góp vào phép tính) và cho phép đọc trực tiếp trọng số từng từ/cụm từ để giải thích dự đoán.

## 2.3.3 Khả năng đáp ứng yêu cầu bài toán của các mô hình
**Đánh giá:** Mục 2.3.3 (trang 12, PDF 22) kết nối mạch lạc đầu ra của các mô hình thành công thức nghiệp vụ (`P(hủy) × P(sát ngày | hủy)`, `money_at_risk`, gợi ý hành động, lọc ngưỡng recall và đối chiếu mâu thuẫn). Điểm thiếu quan trọng là chưa giải thích đầy đủ vì sao hệ thống lựa chọn **hệ thống chỉ số đánh giá** tương ứng cho từng task (`F1`, `macro-F1`, `PR-AUC`, `MAE`) để đáp ứng bài toán mất cân bằng và xếp hạng ưu tiên, và chỉ nêu 1 trong 3 luật kiểm tra mâu thuẫn của `src/danh_gia.py`.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 12 | P315–P318 (toàn mục 2.3.3) | Chỉ nhắc "yêu cầu về recall" ở P317 mà chưa liên kết rõ khả năng đáp ứng yêu cầu theo từng chỉ số đánh giá mục tiêu (F1 cho Task 1, macro-F1 để không bỏ rơi lớp Vừa/Trung lập ở Task 2 & 4, PR-AUC tính bằng average_precision_score cho xếp hạng lớp khẩn 6,5% ở Task 5, MAE cho sai số sao ở Task 3). | bao_cao/danh_gia_nguon/van_ban/01.txt:29-33 (P210-P214); src/tasks.py:12-24; src/metrics.py:16, 20, 31, 43; docs/eda_summary.md:84-85, 353, 361 | Thiếu | Bổ sung đoạn giải thích sự phù hợp giữa đầu ra mô hình và chỉ số đánh giá tương ứng của năm task (nêu rõ PR-AUC là average_precision_score). |
| 2 | 12 | P318: "Chẳng hạn, một đánh giá có thể được gắn cờ khẩn trong khi Softmax dự đoán Tích cực." | Chỉ nêu 1 trong 3 điều kiện mâu thuẫn được kiểm tra trong code (thiếu mâu thuẫn giữa số sao Lasso và cảm xúc Softmax: sao ≥ 3,5 mà Tiêu cực, hoặc sao < 2,5 mà Tích cực). | src/danh_gia.py:10-18; src/config.py:103-104 | Gợi ý | Nêu đủ cả hai nhóm đối chiếu: mâu thuẫn giữa số sao với cảm xúc và giữa cờ khẩn với cảm xúc Tích cực. |

**Cần thêm:**
- Giải thích mối liên hệ giữa tính chất đầu ra mô hình với các chỉ số đánh giá (`F1`, `macro-F1`, `PR-AUC` tính bằng `average_precision_score`, `MAE`).
- Nêu đủ các điều kiện kiểm tra mâu thuẫn trong `src/danh_gia.py`.
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay `[P318]` và thêm một đoạn tổng kết cuối mục:
> Ứng dụng đối chiếu ba kết quả để cảnh báo khi chúng mâu thuẫn, gồm các trường hợp số sao dự đoán cao (từ 3,5 sao trở lên) nhưng cảm xúc là Tiêu cực, số sao thấp (dưới 2,5 sao) nhưng cảm xúc là Tích cực, hoặc đánh giá bị gắn cờ khẩn nhưng cảm xúc lại là Tích cực. Khi đó, các dự đoán vẫn được giữ nguyên để nhân viên đối chiếu với văn bản gốc.
> Về thước đo đáp ứng mục tiêu, xác suất và nhãn đầu ra của các mô hình phù hợp với nhóm chỉ số đánh giá cho dữ liệu lệch lớp và hồi quy: `F1` và hai ngưỡng rủi ro ở Task 1 giúp cân bằng giữa phát hiện đơn hủy và tránh gọi nhầm; `macro-F1` ở Task 2 và Task 4 đánh giá đồng đều các lớp ít mẫu (Vừa, Trung lập) vốn dễ bị che khuất bởi Accuracy; `PR-AUC` (tính bằng `average_precision_score`) ở Task 5 đo trực tiếp chất lượng xếp hạng cho lớp khẩn chỉ chiếm 6,5%; còn `MAE` ở Task 3 phản ánh trực tiếp sai lệch bình quân theo đơn vị sao.

## 2.3.4 Các hạn chế cần cải thiện
**Đánh giá:** Mục 2.3.4 (trang 12–13, PDF 22–23) nhận diện chính xác ba hạn chế gắn với dữ liệu và quy trình thực nghiệm (dùng chung tập validation để chọn cấu hình/hiệu chỉnh/ngưỡng, nghi vấn cập nhật `country` lúc check-in, nhãn khẩn suy từ 1 sao và giới hạn n-gram với câu vừa khen vừa chê). Tuy nhiên, mục này còn thiếu các hạn chế về **mặt lý thuyết và cấu trúc của chính bốn thuật toán đã chọn** (overfitting và kích thước cây của Random Forest, tính tuyến tính và không loại đặc trưng của Lasso khi `α` nhỏ, mất thông tin thứ tự của Softmax Cross-entropy).

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|
| 1 | 12–13 | P320–P322 (toàn mục 2.3.4) | Thiếu hạn chế nội tại của các mô hình: (1) Random Forest dễ quá khớp khi không giới hạn độ sâu (max_depth=None ở Task 1) và thiên lệch độ quan trọng về biến liên tục nhiều giá trị; (2) Lasso dùng MSE coi khoảng cách các mức sao bằng nhau và với α nhỏ chưa phát huy chọn lọc đặc trưng thưa; (3) Softmax Cross-entropy không phạt theo khoảng cách thứ tự (nhầm Tiêu cực thành Tích cực bị phạt như nhầm thành Trung lập). | bao_cao/danh_gia_nguon/van_ban/02.txt:63, 71 (P286, P294); models/final/xac_suat_huy__random_forest.json:15; bao_cao/danh_gia_nguon/van_ban/10.txt:27-35 (Bảng PL.4); bc_pdf.txt:13042-13052 | Thiếu | Bổ sung một đoạn tóm tắt các hạn chế thuật toán của Random Forest, Lasso và Softmax ngay trong mục 2.3.4. |
| 2 | 12 | P321: "liệu country có được cập nhật khi khách nhận phòng hay không." | Dùng trực tiếp tên cột code "country" không kèm giải thích tiếng Việt trong văn bản lý thuyết. | bao_cao/danh_gia_nguon/van_ban/02.txt:98 (P321); bc_pdf.txt:1357-1360; Ảnh trang p022.png | Nên sửa | Sửa thành "quốc gia (`country`)". |

**Cần thêm:**
- Một đoạn nêu hạn chế thuật toán của Random Forest (overfitting khi cây sâu, thiên lệch độ quan trọng biến liên tục, kích thước mô hình), Lasso (khoảng cách sao tuyến tính, không tạo độ thưa ở `α` nhỏ) và Softmax (không xét thứ tự lớp).
**Cần bớt:** Không.
**Đoạn viết lại:**
Thay `[P321]` và bổ sung cuối mục sau `[P322]`:
> Về thông tin tại thời điểm đặt phòng, dữ liệu không cho phép xác minh liệu cột quốc gia (`country`) có được cập nhật khi khách nhận phòng hay không. Cần đối chiếu với thông tin ghi nhận lúc đặt phòng để xác định giá trị nào thực sự có sẵn khi dự đoán.
> *(Giữ nguyên `[P322]` rồi thêm đoạn sau)*
> Về bản chất thuật toán, Random Forest không giới hạn độ sâu ở Task 1 dễ quá khớp dữ liệu huấn luyện, tốn bộ nhớ lưu trữ nhiều lá và có xu hướng đánh giá cao độ quan trọng của các biến liên tục có nhiều ngưỡng chia. Ở nhóm mô hình văn bản, Lasso với hàm mất mát MSE giả định khoảng cách đồng đều giữa các mức sao và với α rất nhỏ vẫn giữ nguyên toàn bộ đặc trưng; trong khi Softmax Regression sử dụng Cross-entropy coi các lớp cảm xúc bình đẳng về mặt hình học nên chưa phản ánh thứ tự Tiêu cực – Trung lập – Tích cực.

---

## Phạm vi đã kiểm
- **Nguồn văn bản và ảnh trang PDF đã kiểm:** Toàn bộ trang 1–23 của tệp PDF (`D:/ML/.ai/onni/tmp/e26f3344-106e-483a-8fc7-ed5015cf1c72/trang/p001.png` tới `p023.png`, kèm `p024.png` làm ranh giới Chương 3), chữ trích theo trang `bc_pdf.txt` (trang PDF 1–24 và đối chiếu Mục lục/Danh mục bảng/Danh mục hình với toàn bộ 141 trang PDF), cùng các tệp văn bản trích xuất `bao_cao/danh_gia_nguon/van_ban/00_dau.txt`, `01.txt`, `02.txt` (và đối chiếu chéo mục `4.3`, `Tài liệu tham khảo`, `Phụ lục` trong `bc_pdf.txt` và `06.txt`, `08.txt`, `09.txt`, `10.txt`).
- **Mã nguồn và hiện vật dự án đã đối chiếu:**
  - Đường ống dữ liệu và đặc trưng: `src/config.py`, `src/clean.py`, `src/labels.py`, `src/features.py`, `src/tasks.py`.
  - Thuật toán, huấn luyện, hiệu chỉnh và đánh giá: `src/train_decision_tree.py`, `src/train_random_forest.py`, `src/train_lasso.py`, `src/train_softmax.py`, `src/train_logistic.py`, `src/train_ridge.py`, `src/train_dummy.py`, `src/fit.py`, `src/calibrate.py`, `src/metrics.py`, `src/validate.py`, `src/finalize.py`, `src/eda_booking.py`, `src/eda_reviews.py`.
  - Ghép chức năng và ứng dụng: `src/huy_phong.py`, `src/danh_gia.py`, `app/mo_hinh.py`, `app/trang_huy_phong.py`, `app/trang_danh_gia.py`.
  - Mô hình chốt và nhật ký/báo cáo tự động: `models/final/*.json`, `models/final/xac_suat_huy__random_forest.pkl`, `models/final/thoi_diem_huy__random_forest.pkl`, `models/runs/*/*.json` (5 run được chốt), `docs/eda_summary.md`, `docs/validation_summary.md`, `docs/results_summary.md`.
  - Dữ liệu thô (chỉ đọc): `D:/ML/data/raw/hotel_bookings.csv`, `D:/ML/data/raw/tripadvisor_hotel_reviews.csv` (kiểm kích thước, cột, khoảng ngày đến, tên khách sạn, dải Rating) và kiểm tra mã nguồn `sklearn.calibration` (v1.10.0) bằng Python để đối chiếu công thức `(2.8)`–`(2.9)`.
- **Những nội dung CHƯA KIỂM (ngoài phạm vi hoặc không có nguồn trong repo):**
  - Thông tin hành chính trên trang bìa (`MÃ HỌC PHẦN: 261MALE431984_08`, `TS. PHAN THỊ HUYỀN TRANG`, họ tên và MSSV của 3 thành viên): không có tài liệu đối chiếu trong mã nguồn (CHƯA KIỂM tính chính xác hành chính).
  - Nội dung chi tiết của Chương 3, Chương 4 (ngoài mục 4.3 đối chiếu cấu trúc), Chương 5, Tài liệu tham khảo và Phụ lục thuộc phạm vi của các phần rà soát khác.
