# Quy ước chung khi rà soát báo cáo

## Việc cần làm
Kiểm tra báo cáo chính thức `bao_cao/Học máy_Nhóm 05.docx` so với dự án thực tế (code `src/`, `app/`,
`models/final/`, `models/logs/`, `docs/`, dữ liệu). Kiểm tra TỪNG mục, từng con số, từng kỹ thuật,
từng công thức; đánh giá câu chữ, cách diễn đạt, độ sâu; nêu chỗ thiếu, sai, thừa; viết lại đoạn cần sửa.
Không sửa file báo cáo, không sửa code, không train, không chạy `python -m src.test`.

## Nguồn đọc
- Chữ báo cáo: `bao_cao/danh_gia_nguon/van_ban/*.txt` (`[Pn]` = số đoạn). Công thức là đối tượng MathType nên
  KHÔNG có trong file chữ.
- Công thức và bảng đúng như in: ảnh trang `D:/ML/.ai/onni/tmp/e26f3344-106e-483a-8fc7-ed5015cf1c72/trang/pNNN.png`
  (PDF `.../bc.pdf`, chữ theo trang `.../bc_pdf.txt`). BẮT BUỘC xem ảnh của mọi trang thuộc phần mình.
  Nếu không đọc được các file này thì dừng và báo lại, không đoán.
- Dữ liệu (chỉ đọc): `D:/ML/data/raw`, `D:/ML/data/processed`. Worktree không có `data/`; đừng commit dữ liệu.
- Script tính lại để tạm trong thư mục tạm của bạn, không commit. Không ghi gì vào `D:/ML` ngoài worktree của bạn.

## Yêu cầu văn phong của nhóm
- Đề mục theo template của giảng viên: không đề xuất thêm đề mục mới ngoài template.
- Không viết kiểu "vì thế nên nhóm dùng...". Không bịa số, không nói quá.
- Giữ tên thuật toán tiếng Anh. Phần chạy tay phải khớp hệ thống, không tự thêm/bớt công thức ngoài `src/`.

## Định dạng file kết quả (bắt buộc, sẽ được dựng thẳng thành Word; viết tiếng Việt có dấu)
```
# <Tên phần, ví dụ: Chương 2. Cơ sở lý thuyết>
## <Số mục và tên mục đúng như báo cáo>
**Đánh giá:** 2-5 câu về độ đúng, độ sâu, diễn đạt của mục này.

| STT | Trang | Vị trí / trích nguyên văn | Vấn đề | Bằng chứng | Mức độ | Sửa thành |
|---|---|---|---|---|---|---|

**Cần thêm:** gạch đầu dòng (hoặc "Không").
**Cần bớt:** gạch đầu dòng (hoặc "Không").
**Đoạn viết lại:** đoạn văn hoàn chỉnh dán được vào báo cáo (ghi rõ thay đoạn nào); "Không cần" nếu không có.
```
- Mọi mục/tiểu mục trong phần được giao đều phải có một khối `##`, kể cả khi không lỗi.
- `Trang` = số trang in ở chân trang. `Mức độ` = một trong: `Sai`, `Thiếu`, `Nên sửa`, `Gợi ý`.
- `Bằng chứng` = `file:dòng`, hoặc phép tính lại ra số nào. Con số nào chưa kiểm được thì liệt kê rõ là CHƯA KIỂM.
- Cuối file: `## Phạm vi đã kiểm` — đã đối chiếu những gì, bằng cách nào, còn gì chưa kiểm.
- Trong ô bảng không xuống dòng và không dùng ký tự `|` (viết "trị tuyệt đối" bằng abs()). Công thức viết dạng chữ một dòng, dùng Unicode (Σ, η, ≤, √).
