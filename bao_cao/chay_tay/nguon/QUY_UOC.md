# Quy ước viết các bản chạy tay (mục 3.3)

Mỗi bài toán có một file `<bài>.py` trong thư mục này. File đó tính tay, đối chiếu với `src/`, ghi `<bài>.md`; `dung.py` đổi `.md` thành Word.
Bản mẫu: `luat_rui_ro_huy.py` / `.md`. Đọc bản mẫu trước, viết bản mới cùng cấu trúc, cùng giọng văn. Tuân theo cả `bao_cao/nguon/QUY_UOC.md` (mục 3 từ ngữ, mục 4 cú pháp).

## Yêu cầu của người dùng

- Dữ liệu lấy từ bảng đã tiền xử lý (`chung.doc_bang`), một mẫu nhỏ vừa đủ để chạy tay. Không dùng số giả định.
- Đúng thứ tự các bước trong file `src/train_<thuật toán>.py`. Tên bước theo docstring của file đó.
- Mỗi bước có: công thức tổng quát, giải thích ký hiệu và lý do viết như vậy, thay số thật vào, kết quả. Không được ghi "tương tự" mà bỏ mất số: bước lặp lại thì đưa đủ kết quả vào bảng.
- Không bịa, không sửa số tay. Mọi con số trong `.md` do file `.py` tính và in ra bằng `so`, `tex`, `vec`, `mat`, `nguyen`.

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

- **Linear / Ridge / Lasso (buổi 4, 6).** Tài liệu: ŷ = Xw + b; Ridge: Loss = (1/m)Σ(ŷ−y)² + λΣw_j²; Lasso: Loss = (1/m)Σ(ŷ−y)² + λΣ|w_j|, đạo hàm của |w| là sign(w). Mã nguồn: Ridge J = (1/2m)Σe² + (α/2)Σw_j², đúng bằng một nửa Loss của tài liệu với λ = α; Lasso J = (1/2m)Σe² + αΣ|w_j|, bằng một nửa Loss với λ = 2α. Nhân cả hàm với 1/2 không đổi điểm cực tiểu, chỉ để số 2 triệt tiêu khi đạo hàm. Phải nêu ý này.
- **Logistic (buổi 7, 8).** z = Xw + b; ŷ = 1/(1+e^(−z)); BCE = −(1/m)Σ[y ln ŷ + (1−y) ln(1−ŷ)]; dw = (1/m)Xᵀ(ŷ−y); db = (1/m)Σ(ŷ−y); w = w − η·dw; b = b − η·db.
- **Softmax (buổi 8).** Z = XW + b; ŷ_ik = e^(z_ik)/Σ_j e^(z_ij); L = −(1/m)ΣΣ y_ik ln ŷ_ik; dW = (1/m)Xᵀ(Ŷ−Y); db = (1/m)Σ_i(ŷ_i−y_i).
- **Random Forest (buổi 13).** Bước 1 bootstrap (lấy mẫu có hoàn lại); Bước 2 dựng các cây độc lập, mỗi nút chọn ngẫu nhiên m trong n đặc trưng (m ≈ √n với phân loại); Bước 3 tổng hợp (bỏ phiếu). Cây con theo buổi 12: Entropy(S) = −Σp_c log2 p_c, IG = Entropy(S) − Σ|S_v|/|S|·Entropy(S_v); Gini(S) = 1 − Σp_c², GG tương tự.
- Mã nguồn thêm so với tài liệu, phải nói rõ là phần mở rộng: mini-batch, momentum v = μv − η·dw rồi w = w + v (μ = 0 thì về đúng công thức tài liệu), xáo trộn mỗi epoch, class_weight, soft voting, soft-threshold, `lr_schedule = adaptive`.
- Tài liệu dùng α cho learning rate; báo cáo dùng η cho learning rate và α cho độ mạnh Regularization như mã nguồn.

## Lệnh

    python bao_cao/chay_tay/nguon/<bài>.py
    uv run --no-project --python 3.12 --with python-docx --with latex2mathml --with lxml python bao_cao/chay_tay/nguon/dung.py <bài>

`dung.py ... --pdf <thư mục tạm ngoài repo>` xuất PDF để xem lại. LaTeX dùng được: `\frac \sum \sqrt \left[\begin{matrix}...\end{matrix}\right] \begin{cases} \text \left \right \times \cdot \hat \bar \ln \log \max`; không dùng `\_` trong `\text`.
Công thức dài hơn khoảng 90 ký tự hiển thị thì tách thành nhiều dòng. Ma trận rộng quá 4 cột thì đưa vào bảng.
