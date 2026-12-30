# Quy ước viết các bản chạy tay (mục 3.3)

Mỗi bài toán có một file `<bài>.py` trong thư mục này. File đó tính tay, đối chiếu với `src/`, ghi `<bài>.md`; `dung.py` đổi `.md` thành Word.
Năm bản: `xac_suat_huy` (3.3.1, Task 1), `thoi_diem_huy` (3.3.2, Task 2), `so_sao` (3.3.3, Task 3), `cam_xuc` (3.3.4, Task 4), `review_khan` (3.3.5, Task 5). Thư mục `cu/` chứa hai bản của mô hình không còn dùng, không sửa, không dựng. Tuân theo cả `bao_cao/nguon/QUY_UOC.md` (mục 3 từ ngữ, mục 4 cú pháp).

## Yêu cầu của người dùng

- Dữ liệu lấy từ bảng đã tiền xử lý (`chung.doc_bang`), một mẫu nhỏ vừa đủ để chạy tay. Không dùng số giả định.
- Đúng thứ tự các bước trong file `src/train_<thuật toán>.py`. Tên bước theo docstring của file đó.
- Mỗi bước có: công thức tổng quát, giải thích ký hiệu và lý do viết như vậy, thay số thật vào, kết quả. Không được ghi "tương tự" mà bỏ mất số: bước lặp lại thì đưa đủ kết quả vào bảng.
- Không bịa, không sửa số tay. Mọi con số trong `.md` do file `.py` tính và in ra bằng `so`, `tex`, `vec`, `mat`, `nguyen`.

## Khớp với hệ thống: không thêm, không bớt công thức

- Công thức trong bản chạy tay là đúng các công thức mà mã nguồn và `models/final/*.json` đang dùng, không hơn không kém. Bỏ mọi phép tính hệ thống không dùng (ví dụ Hard Voting khi mô hình chốt dùng Soft Voting, xác suất một dòng không được rút, số dòng khác nhau kỳ vọng, điểm "nếu không hiệu chỉnh"). Không bỏ bước nào hệ thống có dùng.
- Siêu tham số giữ ĐÚNG giá trị đã chốt. Chỉ được thu nhỏ các tham số về kích thước vì mẫu chỉ có vài dòng: số cây, số từ TF-IDF, `min_df`, `batch_size`, `min_samples_leaf` của Task 1, tập cột được giữ. Mọi tham số khác (α, η, Momentum, `tol`, `epochs`, `max_depth`, `criterion`, `class_weight`, `lr_schedule`, `max_features`...) không đổi. `random_state` của rừng được đổi để ba cây nhỏ có cách chia dùng được, phải ghi rõ.
- Đặc trưng văn bản bổ sung giữ đủ như mô hình chốt: Task 3 đủ bốn đặc trưng khen chê, Task 4 đủ bảy đặc trưng, Task 5 không có.
- Nhãn `urgent` = 1 chỉ khi `Rating` = 1. Đánh giá 2 sao là không khẩn.
- Ứng dụng kết luận: Task 1 "có hủy" khi xác suất ĐÃ HIỆU CHỈNH ≥ 0,5, mức rủi ro theo hai ngưỡng chốt; Task 2 lấy lớp có xác suất ĐÃ HIỆU CHỈNH lớn nhất (`src/huy_phong.py`); Task 5 gắn cờ khi xác suất ≥ `threshold` đã chốt.
- Phần dự đoán: 3.3.1 và 3.3.2 dùng cùng một đơn validation (dòng 69); 3.3.3, 3.3.4 và 3.3.5 dùng cùng một đánh giá validation (dòng 10537). Mỗi bản dự đoán bằng mô hình nhỏ, rồi nêu kết quả của mô hình đã chốt trên cùng mẫu đó. Cuối 3.3.2 ghép Task 1 và Task 2 theo `src/huy_phong.py` (khả năng hủy sát ngày, tiền nguy cơ mất, mức rủi ro, việc nên làm). Cuối 3.3.5 ghép Task 3, 4, 5 theo `src/danh_gia.py` (ba điều kiện mâu thuẫn). Kết quả ghép phải `khop` với hàm thật trong `src/`.
- Văn phong: câu kỹ thuật, ngắn, khách quan; không viết "nhóm" để chỉ người làm, không mở câu bằng "Vì vậy", "Vì thế", "Do đó". Lần đầu nhắc phải viết "Task n (tên task)". Tên lớp trong câu văn viết có dấu: Sát ngày, Sớm, Vừa, Tiêu cực, Trung lập, Tích cực.

## Cấu trúc

`### Tên bài toán với Tên thuật toán`, rồi các mục `####`:
1. Mô tả dữ liệu đầu vào: bài toán dự đoán gì; cách lấy mẫu (tập train, `random_state` hoặc điều kiện lọc, nói thật lý do chọn); chỉ số dòng trong bảng; bảng dữ liệu; bảng tham số "Mô hình đã chốt / Chạy tay / Ghi chú" (tham số nào đổi phải nói lý do).
2. Các mục "Bước 1: ...", "Bước 2: ..." theo đúng mã nguồn. Tiền xử lý (chuẩn hóa, TF-IDF) nằm trong mục "Tiền xử lý" trước Bước 1, cũng có công thức và thay số.
3. Kết quả trung gian: bảng tổng hợp.
4. Giải thích cách mô hình tạo ra kết quả đầu ra: dự đoán một dòng thật của tập validation, thay số từng bước, nêu nhãn thật. Mô hình nhỏ dự đoán sai thì ghi là sai.
Câu cuối: nói đã đối chiếu với mã nguồn và trùng những gì.

## Tính đúng

- Phần tính tay trong `.py` tự cài công thức, không gọi hàm tính của `src/`. Sau đó gọi lớp thật trong `src/` trên cùng dữ liệu, tham số và dùng `khop(...)` cho mọi đại lượng (trọng số, bias, loss từng epoch, hàm mục tiêu, dự đoán). Lệch thì dừng, không ghi file.
- Hiển thị 4 chữ số thập phân (6 nếu số quá nhỏ), tính bằng số chưa làm tròn, có câu nhắc chữ số cuối có thể lệch 1 đơn vị.
- Chỉ dùng tập train để học và một dòng validation để dự đoán. Không đụng tập test, không chạy `src.test`, không train lại, không ghi vào `models/`, `src/`, `docs/`.

## Công thức theo tài liệu môn học (thư mục Lý thuyết ML) và chỗ mã nguồn mở rộng

- **Linear / Lasso (buổi 4, 6).** Tài liệu: ŷ = Xw + b; Lasso: Loss = (1/m)Σ(ŷ−y)² + λΣ|w_j|, đạo hàm của |w| là sign(w). Mã nguồn: Lasso J = (1/2m)Σe² + αΣ|w_j|, bằng một nửa Loss với λ = 2α. Nhân cả hàm với 1/2 không đổi điểm cực tiểu, chỉ để số 2 triệt tiêu khi đạo hàm. Phải nêu ý này.
- **Logistic (buổi 7, 8).** z = Xw + b; ŷ = 1/(1+e^(−z)); BCE = −(1/m)Σ[y ln ŷ + (1−y) ln(1−ŷ)]; dw = (1/m)Xᵀ(ŷ−y); db = (1/m)Σ(ŷ−y); w = w − η·dw; b = b − η·db.
- **Softmax (buổi 8).** Z = XW + b; ŷ_ik = e^(z_ik)/Σ_j e^(z_ij); L = −(1/m)ΣΣ y_ik ln ŷ_ik; dW = (1/m)Xᵀ(Ŷ−Y); db = (1/m)Σ_i(ŷ_i−y_i).
- **Random Forest (buổi 13).** Bước 1 bootstrap (lấy mẫu có hoàn lại); Bước 2 dựng các cây độc lập, mỗi nút chọn ngẫu nhiên m trong n đặc trưng (m ≈ √n với phân loại); Bước 3 tổng hợp. Cây con theo buổi 12: Entropy(S) = −Σp_c log2 p_c, IG = Entropy(S) − Σ|S_v|/|S|·Entropy(S_v); Gini(S) = 1 − Σp_c², GG tương tự.
- Mã nguồn thêm so với tài liệu, phải nói rõ là phần mở rộng: mini-batch, momentum v = μv − η·dw rồi w = w + v (μ = 0 thì về đúng công thức tài liệu), xáo trộn mỗi epoch, class_weight, soft voting, soft-threshold, `lr_schedule = adaptive`.
- Tài liệu dùng α cho learning rate; báo cáo dùng η cho learning rate và α cho độ mạnh Regularization như mã nguồn.

## Lệnh

    python bao_cao/chay_tay/nguon/<bài>.py
    uv run --no-project --python 3.12 --with python-docx --with latex2mathml --with lxml python bao_cao/chay_tay/nguon/dung.py <bài>

`dung.py ... --pdf <thư mục tạm ngoài repo>` xuất PDF để xem lại. LaTeX dùng được: `\frac \sum \sqrt \left[\begin{matrix}...\end{matrix}\right] \begin{cases} \text \left \right \times \cdot \hat \bar \ln \log \max`; không dùng `\_` trong `\text`.
Công thức dài hơn khoảng 90 ký tự hiển thị thì tách thành nhiều dòng. Ma trận rộng quá 4 cột thì đưa vào bảng.
