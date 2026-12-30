# Quy ước viết lại báo cáo (bao_cao/viet_lai)

Người đọc là giảng viên môn Machine Learning. Bản cũ (`bao_cao/nguon/chuong_*.md`) dài, lan man và ghi số của mô hình cũ. Bản mới: mỗi mục một file, ngắn, trả lời đúng yêu cầu của template.

## 1. Bám template

- Chỉ dùng các đề mục nêu ở phần 2. Không thêm mục, không thêm "Kết chương", "Tóm tắt", "Mở đầu". Không viết mục 3.3 (đã có ở `bao_cao/chay_tay/`); khi cần chỉ ghi "mục 3.3".
- Mỗi yêu cầu của template phải có chỗ trả lời rõ ràng, nhìn tiêu đề con là thấy.
- Giới hạn trang (A4, chữ 13, giãn dòng 1,3) là mức trần, ngắn hơn càng tốt.

## 2. Các file, đề mục và giới hạn

| File `.md` | Đề mục (đúng thứ tự) | Trần |
|---|---|---|
| muc_1 | `# Giới thiệu bài toán`; `## Bối cảnh và nhu cầu giải quyết bài toán`; `## Giới thiệu bài toán` gồm `###` Dữ liệu đầu vào, Kết quả đầu ra, Mục tiêu cần đạt được, Các điều kiện và giới hạn | 4 trang |
| muc_2_1 | `# Cơ sở lý thuyết và mô hình liên quan`; `## Kiến thức nền tảng`, các `###` là khối kiến thức | 4 |
| muc_2_2 | `## Các mô hình/phương pháp liên quan`; mỗi thuật toán một `###`, trong đó 4 ý in đậm đầu đoạn: Nguyên lý hoạt động, Kiến trúc tổng quát, Ưu điểm và hạn chế, Khả năng áp dụng vào bài toán | 7 |
| muc_2_3 | `## Lựa chọn mô hình/phương pháp`; bốn `###` ứng với bốn câu hỏi của template | 3 |
| muc_3_1 | `# Mô hình triển khai / đề xuất`; `## Kiến trúc tổng thể`; `###` Sơ đồ kiến trúc, Các thành phần chính, Luồng dữ liệu, Mối quan hệ giữa các thành phần | 4 |
| muc_3_2 | `## Các bước triển khai`; mỗi bước một `### Bước n: ...` (10 bước, đủ EDA; tạo đặc trưng nằm trong tiền xử lý, trước khi chia tập; phép biến đổi phải học thì sau khi chia tập), một lưu đồ | 9 |
| muc_3_4 | `## Thuật toán (Algorithm)`; `###` Thuật toán huấn luyện, Thuật toán dự đoán cho dữ liệu mới; mỗi thuật toán là giả mã, một lưu đồ huấn luyện | 9 |
| muc_4_1 | `# Thực nghiệm và đánh giá`; `## Dữ liệu thực nghiệm`; `###` Nguồn dữ liệu, Mô tả dữ liệu, Đặc điểm và quy mô dữ liệu, Tiền xử lý dữ liệu, Phương pháp chia tập dữ liệu | 5 |
| muc_4_2 | `## Cấu hình mô hình và môi trường thực nghiệm`; `###` Tham số và siêu tham số, Cách lựa chọn tham số, Ngôn ngữ, công cụ và thư viện, Cấu hình phần cứng và phần mềm | 4 |
| muc_4_3 | `## Phương pháp đánh giá`; `###` Chỉ số cho bài toán phân loại, Chỉ số cho bài toán hồi quy | 3 |
| muc_4_4 | `## Kết quả thực nghiệm`; `###` Kết quả tổng hợp, Nhóm bài toán về đơn đặt phòng, Dự báo số phòng có khách, Nhóm bài toán về đánh giá của khách | 5 |
| muc_4_5 | `## Phân tích và so sánh`; `###` So sánh với mô hình cơ sở (Baseline), So sánh với phương pháp khác, So sánh các cấu hình mô hình | 4 |
| muc_4_6 | `## Thảo luận`; năm `###` ứng với năm câu hỏi của template | 3 |
| muc_5 | `# Kết luận và hướng phát triển`; bốn `##` ứng với bốn ý của template | 2 |
| phu_luc | `# TÀI LIỆU THAM KHẢO`; `# PHỤ LỤC A. SOURCE CODE`; `# PHỤ LỤC B. LINK GITHUB`; `# PHỤ LỤC C. HƯỚNG DẪN CÀI ĐẶT VÀ THỰC THI`; `# PHỤ LỤC D. KẾT QUẢ THỰC NGHIỆM BỔ SUNG` | 6 |

## 3. Câu chữ

- Văn báo cáo kỹ thuật tiếng Việt tự nhiên, như một sinh viên viết kỹ. Câu ngắn, một ý một câu, chủ ngữ rõ ("Nhóm", "Mô hình", "Ứng dụng"). Nói thẳng ý chính ở câu đầu đoạn.
- Không câu dẫn rỗng ("Có thể thấy rằng", "Trong bối cảnh", "đóng vai trò quan trọng"), không tự khen, không kể lại hình hay bảng từng ô: chỉ nêu điều cần rút ra. Không dùng dấu gạch ngang dài, không dùng "không chỉ... mà còn".
- Một ý chỉ nói ở một mục. Số liệu kết quả chỉ nằm ở Chương 4 (và Phụ lục D); Chương 1, 2, 3 không nêu điểm. Chi tiết đã có ở mục khác thì tham chiếu một câu.
- Thông tin cùng loại lặp cho nhiều mô hình thì dùng bảng; lập luận thì dùng đoạn văn. Bảng tối đa 6 cột, ô ngắn. Mỗi bảng, hình phải được nhắc trong đoạn văn trước đó.
- Không gọi "bài 1", "bài toán 1". Tên bài toán, tên thuật toán, từ giữ tiếng Anh: theo `bao_cao/nguon/QUY_UOC.md` mục 2, 3. Dùng "tập validation", không dịch thành "tập xác thực". Số kiểu Việt Nam: 87.211; 0,7014; 27,5%.
- Tên cột, tham số trong backtick. Không đưa tên hàm, tên file mã nguồn vào Chương 1 đến 5.
- Không nhắc: PCA, chủ đề phàn nàn, tên nhánh, mã lần chạy, "bản cũ", "bản mới", điểm test.

## 4. Số liệu

Chỉ lấy từ `SO_LIEU.md` cùng thư mục, `models/final/*.json`, `models/runs/**/*.json`, `docs/eda_summary.md`, `src/`. KHÔNG chép số về mô hình từ `bao_cao/nguon/chuong_*.md`, `docs/ly_do_chon_mo_hinh.md`: đã lỗi thời (chỉ được chép số mô tả dữ liệu thô). Không có nguồn thì viết `[cần bổ sung]`. Không chạy train, không chạy `src.test`, không sửa `src/`, `models/`, `docs/`.

## 5. Cú pháp và dựng Word

Cú pháp theo `bao_cao/nguon/QUY_UOC.md` mục 4 (bảng, hình, `$...$`, `@bang-`, `@hinh-`, `@muc-`). Bảng và hình tự đánh số liên tục trong chương. Trích dẫn `[n]` theo mục 7 của file đó. Chỉ tham chiếu chéo trong cùng chương; sang chương khác thì viết "Chương 4", "mục 4.4".
Hình đặt trong `bao_cao/viet_lai/nguon/hinh/`, viết `![Tên hình](hinh/ten.png){#hinh-ten rong=16}`. Hình EDA: `../../../reports/figures/ten.png`. Chữ trong hình Times New Roman, không nhỏ hơn 9 pt khi in rộng 16 cm; màu: dữ liệu vàng nhạt, xử lý xanh dương nhạt, mô hình xanh lá nhạt, kết quả trắng viền đậm.

    uv run --no-project --python 3.12 --with python-docx --with latex2mathml --with lxml python bao_cao/viet_lai/nguon/dung.py muc_2_1 --pdf <thư mục tạm ngoài repo>
