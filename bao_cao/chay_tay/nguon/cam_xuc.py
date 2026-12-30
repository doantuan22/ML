"""Chạy tay Softmax Regression. Chạy: python bao_cao/chay_tay/nguon/cam_xuc.py"""
import json
import warnings

import numpy as np

from chung import GOC, TaiLieu, doc_bang, khop, mo_hinh_chot, so, tex, vec
from so_sao import dac_trung, day, tien_xu_ly
from src.train_softmax import ConvergenceWarning, SoftmaxRegressionGD

chot = json.loads((GOC / "models/final/cam_xuc__softmax.json").read_text(encoding="utf8"))["params"]
p = {k: chot[k] for k in SoftmaxRegressionGD().get_params()}
p["batch_size"] = 3
assert p["class_weight"] == "balanced" and p["lr_schedule"] == "adaptive"
assert not p["early_stopping"] and p["shuffle"] and p["fit_intercept"] and not p["l1_ratio"]
alpha, mu, tol = p["alpha"], p["momentum"], p["tol"]
dong = [4206, 3268, 5020, 64311, 119644, 35059]
reviews = doc_bang("reviews")
so_train = int((reviews.split == "train").sum())
bang = reviews.loc[dong + [10537]]
m = len(dong)
assert list(bang.split) == ["train"] * m + ["val"]
train, val = bang.iloc[:m], bang.iloc[-1]
lop, y, dem = np.unique(train.sentiment, return_inverse=True, return_counts=True)
K = len(lop)
Y = np.eye(K)[y]
s = m / (K * dem[y])


ten = {"Tich_cuc": "Tích cực", "Tieu_cuc": "Tiêu cực", "Trung_lap": "Trung lập"}
nhan = [ten[k] for k in lop]
d = dac_trung(bang, chot, "cam_xuc", "softmax")
A, ref = d.A, d.ref
X, x = A[:m], A[-1]


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def mat_mat(P, idx):
    ce = -(Y[idx] * np.log(P.clip(1e-15, 1))).sum(axis=1)
    return ce, s[idx] @ ce / s[idx].sum()


# Gộp b vào hàng cuối của H để tính cùng lúc; không phạt hàng này.
H = np.zeros((X.shape[1] + 1, K))
V = np.zeros_like(H)
D = np.column_stack((X, np.ones(m)))
rng = np.random.default_rng(p["random_state"])
eta, best, cho = p["learning_rate"], np.inf, 0
lich_su, batches = [], []
for epoch in range(1, p["epochs"] + 1):
    order = rng.permutation(m)
    for idx in np.split(order, m // p["batch_size"]):
        Z = D[idx] @ H
        P = softmax(Z)
        E = (P - Y[idx]) * s[idx, None]
        G = D[idx].T @ E / s[idx].sum()
        G[:-1] += alpha * H[:-1]
        v = mu * V - eta * G
        if epoch <= 2:
            batches.append((idx, Z, P, E, G, V, H, v, H + v))
        V, H = v, H + v
    P = softmax(D @ H)
    ce, loss = mat_mat(P, np.arange(m))
    J = loss + alpha / 2 * np.sum(H[:-1] ** 2)
    assert np.isfinite(J) and J <= 1e12
    cu = best
    if J < best - tol:
        best, cho = J, 0
    else:
        cho += 1
    giam = cho >= p["n_iter_no_change"]
    dung = giam and eta / 5 <= 1e-6
    lich_su.append(dict(epoch=epoch, lr=eta, loss_train=loss, objective=J, H=H, P=P, ce=ce,
                        cu=cu, cho=cho, giam=giam, dung=dung))
    if dung:
        break
    if giam:
        eta, cho = eta / 5, 0

z = x @ H[:-1] + H[-1]
du_doan = lop[softmax(z).argmax()]

# Đối chiếu độc lập cả biến đổi và huấn luyện trên ma trận thưa của src.
for n in [1, 2, p["epochs"]]:
    with warnings.catch_warnings():
        if n <= 2:
            warnings.simplefilter("ignore", ConvergenceWarning)
        model = SoftmaxRegressionGD(**{**p, "epochs": n}).fit(ref[:m], train.sentiment)
    assert np.array_equal(lop, model.classes_)
    ls = lich_su[:n]
    h = ls[-1]["H"]
    khop(f"n_iter_ (epochs={n})", len(ls), model.n_iter_)
    for key in ("epoch", "lr", "loss_train", "objective"):
        khop(key, [a[key] for a in ls], model.history_[key])
    khop("coef_", h[:-1].T, model.coef_)
    khop("intercept_", h[-1], model.intercept_)
    khop("điểm", A @ h[:-1] + h[-1], model.decision_function(ref))
    khop("predict_proba", softmax(A @ h[:-1] + h[-1]), model.predict_proba(ref))
assert model.predict(ref[-1:])[0] == du_doan
for idx, _, prob, _, grad, vel, old, new_vel, new in batches:
    xb = ref[idx]
    wb = (old[:-1], old[-1])
    khop("xác suất batch", prob, model.du_doan(xb, *wb))
    dw, db = model.dao_ham(xb, Y[idx], s[idx], *wb)
    khop("đạo hàm batch", grad, np.vstack((dw, db)))
    wn, bn, vw, vb = model.cap_nhat(*wb, dw, db, vel[:-1], vel[-1], p["learning_rate"])
    khop("Momentum và cập nhật", np.vstack((new_vel, new)), np.vstack((vw, vb, wn, bn)))
print(len(lich_su), "epoch;", du_doan, softmax(z))


final = mo_hinh_chot("cam_xuc__softmax")
van_ban = bang.Review.iloc[-1:]
assert np.array_equal(lop, final.classes_)
P_chot = softmax(final.decision_function(van_ban)[0])
khop("xác suất mô hình chốt", P_chot, final.predict_proba(van_ban)[0])
chot_lop = lop[P_chot.argmax()]
assert chot_lop == final.predict(van_ban)[0]
print("Softmax chốt:", chot_lop, P_chot)


def ma(i):
    return f"D{i+1}"


t = TaiLieu("Phân loại cảm xúc với Softmax Regression")
t.muc("Mô tả dữ liệu đầu vào")
t.doan("Task 4 (Phân loại cảm xúc) dự đoán `sentiment` từ nội dung `Review`. Sáu đánh giá ngắn được chọn theo chỉ số dòng trong tập train của `reviews_clean` để có đủ ba lớp với tần số khác nhau, từ lặp và phủ định trước từ khen. Đầu vào gồm ba cột TF-IDF và bảy cột bổ sung.")
t.bang("Đánh giá nguyên văn và chỉ số dòng sau tiền xử lý", "cx-dl",
       ["Mã", "Dòng", "`Review`", "`sentiment`"],
       [[ma(i), j, a.Review, ten[a.sentiment]] for i, (j, a) in enumerate(train.iterrows())], "1,1.7,10,2.5")
tien_xu_ly(t, d, chot, p, so_train, "cx")

t.muc("Bước 1: Khởi tạo trọng số, bias và mã hóa nhãn")
t.doan("Các cột lớp theo thứ tự mã nhãn đã sắp xếp: " + ", ".join(nhan) + ". One-hot Encoding đặt 1 tại lớp thật, 0 ở hai lớp còn lại. Với K lớp, lớp k có mₖ dòng. Trọng số mẫu theo `class_weight = balanced` làm tổng trọng số của mỗi lớp bằng nhau trên toàn mẫu train.")
t.ct(r"Y_{ik}=\begin{cases}1 & y_i=k \\ 0 & y_i\ne k\end{cases}",
          r"s_i=\frac{m}{K m_k},\qquad " + r",\quad ".join(
         rf"s_{{{np.flatnonzero(y==k)[0]+1}}}=\frac{{{m}}}{{{K}\cdot {n}}}={tex(m/(K*n))}" for k, n in enumerate(dem)))
t.bang("Nhãn và trọng số mẫu", "cx-y", ["Mã", "Lớp", "$Y_i$", "$s_i$"],
       [[ma(i), nhan[y[i]], day(Y[i],0), so(s[i])] for i in range(m)])
t.ct(r"W=v_W=0_{10\times3},\qquad b=v_b=[0;0;0]")
t.doan("Mỗi epoch xáo trộn sáu dòng rồi chia thành hai batch cỡ ba. Thứ tự ở epoch 1 (`default_rng(42)`): " + ", ".join(map(ma, np.concatenate([b[0] for b in batches[:2]]))) + ".")


def diem(a, h, ten):
    """Bỏ các tích bằng 0 khi khai triển điểm của từng lớp."""
    for k, score in enumerate(a @ h[:-1] + h[-1]):
        terms = [rf"{tex(c,ngoac=True)}\cdot {tex(w, ngoac=True)}" for c, w in zip(a, h[:-1, k]) if c]
        terms.append(tex(h[-1, k], ngoac=True))
        for j in range(0,len(terms),4):
            prefix = f"z_{{{ten}{k+1}}}=" if not j else "+"
            t.ct(prefix + "+".join(terms[j:j+4]) + ("=" + tex(score) if j+4 >= len(terms) else ""))


def viet_xac_suat(v):
    if 0 < v < 1e-6:
        bac = int(np.floor(np.log10(v)))
        return rf"{tex(v / 10.**bac)}\times 10^{{{bac}}}"
    return tex(v, 6)


def xac_suat(z):
    e = np.exp(z-z.max())
    tu_so = "; ".join(map(viet_xac_suat, e))
    ket_qua = "; ".join(map(viet_xac_suat, softmax(z)))
    t.ct(rf"M={tex(z.max())},\quad z-M={vec(z-z.max())}",
         rf"P=\frac{{[{tu_so}]}}{{{tex(e.sum(),6)}}}=[{ket_qua}]")


def bang_batch(j, chi_tiet):
    idx, Z, P, E, G, V, H, v, h = batches[j]
    ten = f"epoch {j//2+1}, batch {j%2+1}"
    S = s[idx].sum()
    if chi_tiet:
        if j == 0:
            t.muc("Bước 2: Tính điểm và xác suất Softmax")
            t.doan("Mỗi dòng của Z có ba điểm. Trừ điểm lớn nhất của dòng trước khi lấy hàm mũ để tránh tràn số mà không đổi xác suất.")
            t.ct(r"Z=X_B W+b,\qquad M_i=\max_k z_{ik},\qquad "
                 r"P_{ik}=\frac{e^{z_{ik}}}{\sum_j e^{z_{ij}}}=\frac{e^{z_{ik}-M_i}}{\sum_j e^{z_{ij}-M_i}}")
            t.ct(rf"z_{{{idx[0]+1},k}}=x_{{{idx[0]+1}}}\cdot 0_{{10\times1}}+0=0,\quad P_{{{idx[0]+1},k}}="
                 rf"\frac{{e^0}}{{3e^0}}={tex(P[0,0])}")
        else:
            t.muc("Epoch 1, batch 2: Lặp lại các bước 2 đến 5")
            diem(X[idx[0]], H, idx[0]+1)
            xac_suat(Z[0])
        if j == 0:
            t.muc("Bước 3: Tính Cross-entropy có trọng số")
            t.doan("Mã nguồn tính Cross-entropy sau mỗi epoch trên toàn bộ mẫu train (thay số ở Bước 6). Cắt xác suất trước khi lấy log để tránh log của 0.")
            t.ct(r"p'_{ik}=\min(1;\max(10^{-15};P_{ik})),\quad \ell_i=-\sum_{k=1}^K Y_{ik}\ln p'_{ik}",
                 r"L=\frac{\sum_i s_i\ell_i}{\sum_i s_i}")
            t.muc("Bước 4: Tính đạo hàm theo trọng số và bias")
            t.doan("Mẫu số là tổng trọng số trong batch B. Regularization L2 chỉ tác động lên W.")
            t.ct(r"S_B=\sum_{i\in B}s_i")
            t.ct(r"E_i=s_i(P_i-Y_i),\quad dW=\frac{X_B^T E}{S_B}+\alpha W,\quad db=\frac{\sum_{i\in B} E_i}{S_B}")
        t.ct("S_B=" + "+".join(map(tex, s[idx])) + "=" + tex(S))
        t.ct(rf"E_{{{idx[0]+1}}}={tex(s[idx[0]])}({vec(P[0])}-{vec(Y[idx[0]],0)})={vec(E[0])}")
    t.bang(f"Điểm, xác suất và sai số có trọng số ({ten})", f"cx-pe{j}",
           ["Mã", "$s_i$", "$z_i$", "$P_i$", "$E_i$"],
           [[ma(i), so(s[i]), day(Z[l]), day(P[l]), day(E[l])] for l, i in enumerate(idx)],
           "1,1.5,4.5,4.5,4.5", "lrlll")
    if chi_tiet:
        prod = "+".join(rf"{tex(c)}\cdot {tex(e,ngoac=True)}" for c, e in zip(X[idx, 0], E[:, 0]))
        t.ct(rf"R_{{11}}=\frac{{{prod}}}{{{tex(S)}}}={tex(G[0,0]-alpha*H[0,0],6)}",
             rf"dW_{{11}}=R_{{11}}+{tex(alpha,6)}\cdot {tex(H[0,0],ngoac=True)}={tex(G[0,0],6)}",
             r"db_1=\frac{" + "+".join(tex(e, ngoac=True) for e in E[:, 0]) + rf"}}{{{tex(S)}}}={tex(G[-1,0])}")
        if j == 0:
            t.muc("Bước 5: Cập nhật tham số bằng Momentum")
            t.doan("Với mỗi phần tử a của W hoặc b, cập nhật vận tốc v trước khi cộng vào tham số.")
            t.ct(r"v'_a=\mu v_a-\eta\,da,\qquad a'=a+v'_a")
        for l, name in [(0, "W_{11}"), (-1, "b_1")]:
            t.ct(rf"v'_{{{name}}}={tex(mu,1)}\cdot {tex(V[l,0],ngoac=True)}-{tex(p['learning_rate'],1)}"
                 rf"\cdot {tex(G[l,0],6,True)}={tex(v[l,0])},\qquad "
                 rf"{name[0]}'{name[1:]}={tex(H[l,0])}+{tex(v[l,0],ngoac=True)}={tex(h[l,0])}")
    t.bang(f"Đạo hàm, vận tốc và tham số mới ({ten})", f"cx-h{j}",
           ["Hàng", "Đạo hàm", "Vận tốc", "Tham số"],
           [[a, day(g), day(b), day(c)] for a, g, b, c in zip([f"W{i}" for i in range(1,11)] + ["b"], G, v, h)],
           "1.4,5.6,5.6,5.6")


def cuoi(i):
    a = lich_su[i]
    t.ct(rf"\ell_1=-\ln {tex(a['P'][0,y[0]],6)}={tex(a['ce'][0],6)}")
    t.bang(f"Tính lại trên cả tập train sau epoch {i+1}", f"cx-ep{i}",
           ["Mã", "$P_i$", "$\\ell_i$", "$s_i\\ell_i$"],
           [[ma(j), day(row), so(c), so(s[j]*c)] for j, (row, c) in enumerate(zip(a["P"], a["ce"]))],
           "1,6,2,2")
    t.ct(r"L=\frac{" + "+".join(map(tex, s*a["ce"])) + rf"}}{{{tex(s.sum(),0)}}}={tex(a['loss_train'],6)}",
         rf"J={tex(a['loss_train'],6)}+\frac{{{tex(alpha,6)}}}{{2}}\cdot {tex(np.sum(a['H'][:-1]**2))}"
         rf"={tex(a['objective'],6)}")


for j in range(2):
    bang_batch(j, True)
t.muc("Bước 6: Tính mất mát và kiểm tra điều kiện dừng sau mỗi epoch")
t.ct(r"L=\frac{\sum_i s_i\ell_i}{\sum_i s_i},\qquad J=L+\frac{\alpha}{2}\sum_{j,k}W_{jk}^2")
cuoi(0)
t.doan(f"Cải thiện nếu $J < J_{{\\text{{tốt nhất}}}} - \\text{{tol}}$. Sau {p['n_iter_no_change']} epoch liên tiếp không cải thiện, chia $\\eta$ cho 5 nếu $\\eta/5 > 10^{{-6}}$, ngược lại dừng. Bộ đếm trở về 0 khi J cải thiện hoặc khi giảm learning rate.")
t.muc("Kết quả trung gian")
t.doan("**Epoch 2** (hoán vị): " + ", ".join(map(ma, np.concatenate([b[0] for b in batches[2:]]))) + ".")
for j in (2, 3):
    bang_batch(j, False)
cuoi(1)
dau = "<" if not lich_su[1]["cho"] else r"\ge"
t.ct(rf"J_2={tex(lich_su[1]['objective'],6)} {dau} {tex(lich_su[0]['objective'],6)}-{tex(tol)}"
     rf"={tex(lich_su[0]['objective']-tol,6)}")
moc = [a for a in lich_su if a["epoch"] in (1, 2, 3, chot["epochs"]) or a["giam"] or a is lich_su[-1]]
t.bang("Các mốc thay đổi learning rate và kết thúc huấn luyện", "cx-ls",
       ["Epoch", "$\\eta$", "L", "J", "Ngưỡng cũ", "Trạng thái"],
       [[a["epoch"], so(a["lr"],8), so(a["loss_train"],6), so(a["objective"],6),
         so(a["cu"]-tol,6) if np.isfinite(a["cu"]) else "∞",
         "Dừng" if a["dung"] else "Giảm η" if a["giam"] else "Cải thiện" if not a["cho"] else "Chờ"]
        for a in moc], "1.5,2.8,2.4,2.4,2.4,2.5")
if dung:
    t.ct(rf"\eta/5={tex(eta/5,9)}\le 10^{{-6}}")
else:
    t.doan(f"Mô hình chạy đủ {epoch} epoch theo giới hạn `epochs`.")
t.doan(f"Không tách holdout (`early_stopping = False`) và không xảy ra phân kỳ. Tham số dùng để dự đoán là W và b sau epoch cuối ({epoch}), không khôi phục tham số ở epoch có J tốt nhất.")
t.bang("Trọng số W và bias b khi dừng", "cx-w", ["Đặc trưng", *nhan],
       [[w, *map(so, row)] for w, row in zip(d.cot + [f"`{k}`" for k in d.them] + ["Bias"], H)], "6,3,3,3", "lrrr")

t.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
t.doan(f"Dòng validation {val.name}: “{val.Review}” Nhãn thật: {ten[val.sentiment]}. Dùng từ vựng, idf và thang đo của tập train ở phần tiền xử lý (dòng Val). Tính điểm từng lớp, bỏ các tích bằng 0 khi khai triển, rồi chọn lớp có xác suất lớn nhất.")
t.ct(rf"tf={vec(d.tf[-1],0)},\quad x_{{1:3}}=\frac{{{vec(d.u[-1])}}}{{{tex(d.norm[-1])}}}={vec(x[:3])}",
     rf"x_{{4:10}}={vec(x[3:])}")
diem(x, H, "")
xac_suat(z)
t.ct(rf"\hat{{k}}=\arg\max_k P_k={softmax(z).argmax()+1}")
def ket_qua(ten_mh, label, prob):
    dung_sai = "đúng" if label == val.sentiment else "sai"
    t.doan(f"{ten_mh} dự đoán {ten[label]} ({dung_sai} so với nhãn thật). Xác suất theo lớp: "
           + "; ".join(f"{k}: ${viet_xac_suat(v)}$" for k,v in zip(nhan,prob)) + ".")


ket_qua("Mô hình nhỏ", du_doan, softmax(z))
ket_qua("Mô hình đã chốt `cam_xuc__softmax` trên cùng dòng", chot_lop, P_chot)
t.doan("Đối chiếu với `TextFeatures` và `SoftmaxRegressionGD` trong mã nguồn cho kết quả trùng khớp về đặc trưng, thứ tự lớp, trọng số, bias, learning rate, Cross-entropy và J từng epoch, số epoch, điểm, xác suất và lớp dự đoán.")
t.ghi("cam_xuc")
