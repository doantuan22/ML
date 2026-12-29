"""Chạy tay Softmax Regression. Chạy: python bao_cao/chay_tay/nguon/cam_xuc.py"""
import json
import re
import warnings
from collections import Counter

import numpy as np

from chung import GOC, TaiLieu, doc_bang, khop, nguyen, so, tex, vec
from src.features import TextFeatures, review_stats, tfidf_vectorizer
from src.train_softmax import ConvergenceWarning, SoftmaxRegressionGD

chot = json.loads((GOC / "models/final/cam_xuc__softmax.json").read_text(encoding="utf8"))["params"]
p = {k: chot[k] for k in SoftmaxRegressionGD().get_params()}
p["batch_size"] = 3
p["epochs"] = 1000
assert p["class_weight"] == "balanced" and p["lr_schedule"] == "adaptive"
assert not p["early_stopping"] and p["shuffle"] and p["fit_intercept"] and not p["l1_ratio"]
alpha, mu, tol = p["alpha"], p["momentum"], p["tol"]
dong = [4206, 3268, 5020, 64311, 119644, 35059]
bang = doc_bang("reviews").loc[dong + [10537]]
m = len(dong)
assert list(bang.split) == ["train"] * m + ["val"]
train, val = bang.iloc[:m], bang.iloc[-1]
lop, y, dem = np.unique(train.sentiment, return_inverse=True, return_counts=True)
K = len(lop)
Y = np.eye(K)[y]
s = m / (K * dem[y])

# Đếm từ đơn và cặp từ kề nhau. Chỉ sáu dòng đầu được tham gia chọn từ và học thang đo.
tu = [re.findall(r"\b\w+\b", t.lower()) for t in bang.Review]


def tan_so(words):
    a = [w for w in words if len(w) >= 2]
    return Counter(a + [u + " " + v for u, v in zip(a, a[1:])])


ds = list(map(tan_so, tu))
df = Counter(w for c in ds[:m] for w in c)
tong = sum(ds[:m], Counter())
ung_vien = sorted((w for w in df if df[w] >= 2), key=lambda w: -tong[w])
assert tong[ung_vien[2]] > tong[ung_vien[3]]
cot = sorted(ung_vien[:3])
assert cot == ["clean", "great", "not"]
tf = np.array([[c[w] for w in cot] for c in ds])
idf = 1 + np.log((1 + m) / (1 + np.array([df[w] for w in cot])))
tf_log = np.where(tf, 1 + np.log(tf.clip(min=1)), 0)
u = tf_log * idf
norm = np.linalg.norm(u, axis=1)
td = (GOC / "src/lexicon/positive.txt").read_text(encoding="utf8").splitlines()
td = {w.strip() for w in td if w.strip() and not w.startswith(";")}
khen = [[w for w in a if w in td] for a in tu]
r = np.array([len(b) / len(a) for a, b in zip(tu, khen)])
q = np.percentile(abs(r[:m]), 99)
A = np.column_stack((u / norm[:, None], np.clip(r / q, -1, 1)))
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
prep = TextFeatures(tfidf_vectorizer(max_features=3, min_df=2, ngram_max=2, sublinear_tf=True),
                    columns=["ty_le_khen"]).fit(train.Review)
ref = prep.transform(bang.Review)
assert list(prep.tfidf_.get_feature_names_out()) == cot
khop("idf", idf, prep.tfidf_.idf_)
khop("ty_le_khen", r, [review_stats(t)["ty_le_khen"] for t in bang.Review])
khop("phân vị 99", [q], prep.scale_)
khop("TextFeatures train và validation", A, ref.toarray())
for n in [1, 2, p["epochs"]]:
    with warnings.catch_warnings():
        if n <= 2:
            warnings.simplefilter("ignore", ConvergenceWarning)
        model = SoftmaxRegressionGD(**{**p, "epochs": n}).fit(ref[:m], train.sentiment)
    assert np.array_equal(lop, model.classes_)
    ls = lich_su[:n]
    h = ls[-1]["H"]
    khop(f"n_iter_ (epochs={n})", len(ls), model.n_iter_)
    for key in ("lr", "loss_train", "objective"):
        khop(key, [a[key] for a in ls], model.history_[key])
    khop("coef_", h[:-1].T, model.coef_)
    khop("intercept_", h[-1], model.intercept_)
    khop("predict_proba", softmax(A @ h[:-1] + h[-1]), model.predict_proba(ref))
assert model.predict(ref[-1:])[0] == du_doan
print(len(lich_su), "epoch;", du_doan, softmax(z))


def day(a, d=4):
    return "; ".join(so(t, d) for t in a)


def ma(i):
    return f"D{i+1}"


def tham_so(k):
    a = chot[k]
    if k == "max_features":
        return nguyen(a)
    return so(a, 6 if k == "alpha" else 4).rstrip("0").rstrip(",") if isinstance(a, float) else str(a)


t = TaiLieu("Phân loại cảm xúc với Softmax Regression")
t.muc("Mô tả dữ liệu đầu vào")
t.doan("Từ nội dung `Review`, mô hình dự đoán `sentiment`: tích cực, tiêu cực hoặc trung lập. "
       "Nhóm chọn có chủ đích sáu đánh giá tiếng Anh ngắn trong tập train của `reviews_clean`. "
       "Các câu có từ chung để tính TF-IDF, có từ lặp để thấy tác dụng của logarit và có cả phủ định. "
       "Số mẫu ba lớp khác nhau để thấy cách tính trọng số lớp.")
t.bang("Đánh giá nguyên văn và chỉ số dòng trong bảng đã tiền xử lý", "cx-dl",
       ["Mã", "Dòng", "`Review`", "`sentiment`"],
       [[ma(i), j, a.Review, a.sentiment] for i, (j, a) in enumerate(train.iterrows())], "1,1.7,10,2.5")
doi = {"max_features": (len(cot), "Giới hạn số cột TF-IDF"),
       "min_df": (2, "Giữ từ có ở hai câu trở lên"),
       "epochs": (nguyen(p["epochs"]), "Tăng trần để thấy lúc dừng theo ngưỡng"),
       "batch_size": (p["batch_size"], "Hai lần cập nhật mỗi epoch")}
rows = []
for k in ["max_features", "min_df", "ngram_max", "sublinear_tf", "batch_size", "learning_rate", "momentum",
          "alpha", "l1_ratio", "class_weight", "fit_intercept", "shuffle", "random_state", "lr_schedule",
          "tol", "n_iter_no_change", "early_stopping", "epochs"]:
    a = tham_so(k)
    rows.append([f"`{k}`", a, *doi.get(k, (a, "Giữ nguyên"))])
rows.insert(4, ["Cột bổ sung", "Khen, chê, phủ định, độ dài", "`ty_le_khen`", "Giữ một cột để tính tay"])
t.bang("Tham số huấn luyện và tạo đặc trưng", "cx-ts", ["Tham số", "Mô hình đã chốt", "Chạy tay", "Ghi chú"],
       rows, "4.6,3.2,3.2,5")
t.doan("Nhóm tính bằng số chưa làm tròn, trình bày bốn chữ số thập phân hoặc sáu khi cần. "
       "Nếu tính lại từ số đã làm tròn, chữ số cuối có thể lệch một đơn vị.")
t.muc("Tiền xử lý")
t.doan("**TF-IDF.** Đổi về chữ thường, lấy các từ có ít nhất hai ký tự chữ, số hoặc gạch dưới và các cặp từ liên tiếp. "
       "Gọi $tf_{ij}$ là số lần từ hoặc cặp từ $j$ xuất hiện trong câu $i$, $df_j$ là số câu chứa nó. "
       "Sau khi loại các mục có $df_j < 2$, giữ ba mục có tổng số lần xuất hiện lớn nhất. Sắp cột theo thứ tự chữ cái.")
t.ct(r"f_{ij}=\begin{cases}1+\ln(tf_{ij}) & tf_{ij}>0 \\ 0 & tf_{ij}=0\end{cases}"
     r"\qquad idf_j=1+\ln\frac{1+m}{1+df_j}",
     r"u_{ij}=f_{ij}\,idf_j,\qquad x_{ij}=\frac{u_{ij}}{\sqrt{\sum_{h=1}^{3}u_{ih}^2}}")
t.doan("Logarit làm giảm ảnh hưởng của từ lặp. Từ có mặt ở nhiều câu được gán idf thấp hơn. "
       "Chuẩn hóa L2 đưa độ dài mỗi vector khác không về một.")
t.bang("Từ vựng học trên sáu câu train", "cx-idf", ["Từ", "Tổng số lần", "$df_j$", "$idf_j$"],
       [[w, tong[w], df[w], so(idf[j])] for j, w in enumerate(cot)], can="lrrr")
t.doan("Ví dụ, trong D1, “great” xuất hiện hai lần:")
t.ct(rf"f_{{12}}=1+\ln {tf[0,1]}={tex(tf_log[0,1])},\qquad idf_2=1+\ln\frac{{1+{m}}}{{1+{df['great']}}}={tex(idf[1])}",
     rf"u_{{12}}={tex(tf_log[0,1])}\cdot {tex(idf[1])}={tex(u[0,1])}",
     rf"x_{{12}}=\frac{{{tex(u[0,1])}}}{{\sqrt{{{tex(u[0,0])}^2+{tex(u[0,1])}^2+0^2}}}}={tex(A[0,1])}")
t.bang("Tần số và tích trước chuẩn hóa theo thứ tự clean, great, not", "cx-tf",
       ["Mã", "$tf_i$", "$f_i$", "$u_i$", "Chuẩn L2"],
       [[ma(i), day(tf[i], 0), day(tf_log[i]), day(u[i]), so(norm[i])] for i in range(m)], "1,2,5,5,2.2")
t.doan("**Tỷ lệ từ khen.** Đếm cả từ một ký tự và từng lần lặp. Từ điển Hu & Liu tính cả “great” trong “not great”. "
       "Chia tỷ lệ cho phân vị 99% trên train rồi cắt về đoạn $[-1;1]$ để cột này có cùng thang với TF-IDF.")
t.ct(r"r_i=\frac{\text{số lần gặp từ khen}}{\text{số từ}},\quad q=Q_{99\%}(|r|),\quad "
     r"x_{i4}=\max(-1,\min(1,r_i/q))")
a, b = sorted(r[:m])[-2:]
t.doan(f"Vị trí phân vị tính từ 0 là {so(0.99,2)} × ({m} − 1) = {so(.99*(m-1),2)}, nên nội suy giữa hai tỷ lệ lớn nhất. "
       f"D1 có các từ khen: {', '.join(khen[0])}.")
t.ct(rf"q={tex(a)}+{tex(.99*(m-1)%1,2)}({tex(b)}-{tex(a)})={tex(q)}",
     rf"r_1=\frac{{{len(khen[0])}}}{{{len(tu[0])}}}={tex(r[0])},\qquad "
     rf"x_{{14}}=\min(1,{tex(r[0])}/{tex(q)})={tex(A[0,3])}")
t.bang("Ma trận X gồm ba cột TF-IDF và tỷ lệ từ khen đã đổi thang", "cx-x",
       ["Mã", "Khen / số từ", "$r_i$", "clean", "great", "not", "$x_{i4}$"],
       [[ma(i), f"{len(khen[i])}/{len(tu[i])}", so(r[i]), *map(so, X[i])] for i in range(m)], can="lcrrrrr")
t.doan("**One-hot Encoding và trọng số lớp.** Các cột của Y theo thứ tự `classes_`: " +
       ", ".join(f"`{c}`" for c in lop) + ". Chỉ cột của nhãn thật bằng 1. Với $m_k$ câu thuộc lớp $k$, "
       "mỗi câu của lớp đó nhận trọng số $s_i$ sao cho tổng trọng số mỗi lớp bằng nhau.")
t.ct(r"s_i=\frac{m}{K m_k},\qquad " + r",\quad ".join(
    rf"s_{{{np.flatnonzero(y==k)[0]+1}}}=\frac{{{m}}}{{{K}\cdot {n}}}={tex(m/(K*n))}" for k, n in enumerate(dem)))
t.bang("Nhãn và trọng số từng câu", "cx-y", ["Mã", "Lớp", "$Y_i$", "$s_i$"],
       [[ma(i), lop[y[i]], day(Y[i], 0), so(s[i])] for i in range(m)])
t.muc("Bước 1: Khởi tạo trọng số và bias")
t.doan("Mỗi đặc trưng có một hệ số cho mỗi lớp. Khởi tạo cả trọng số, bias và vận tốc Momentum bằng 0.")
t.ct(r"W=v_W=0_{4\times3},\qquad b=v_b=[0;0;0]")
t.doan("So với công thức buổi 8, mã nguồn thêm Mini-batch Gradient Descent, xáo trộn mỗi epoch, trọng số lớp, "
       "Regularization L2, Momentum và learning rate thích nghi. Nhóm ký hiệu learning rate là $\\eta$, "
       "độ mạnh Regularization là $\\alpha$. Dùng `np.random.default_rng(42)` và gọi `permutation(6)` "
       f"ở đầu epoch 1 được chỉ số từ 0: {day(np.concatenate([b[0] for b in batches[:2]]),0)}. "
       "Chia theo thứ tự này thành hai batch, mỗi batch thực hiện các bước 2 đến 5.")


def diem(a, h, ten):
    """Bỏ các tích bằng 0 khi khai triển điểm của từng lớp."""
    for k, score in enumerate(a @ h[:-1] + h[-1]):
        terms = [rf"{tex(c)}\cdot {tex(w, ngoac=True)}" for c, w in zip(a, h[:-1, k]) if c]
        terms.append(tex(h[-1, k], ngoac=True))
        t.ct(f"z_{{{ten}{k+1}}}=" + "+".join(terms) + "=" + tex(score))


def xac_suat(z):
    e = np.exp(z-z.max())
    t.ct(rf"M={tex(z.max())},\qquad z-M={vec(z-z.max())}",
         rf"P=\frac{{{vec(e)}}}{{{tex(e.sum())}}}={vec(softmax(z))}")


def bang_batch(j, chi_tiet):
    idx, Z, P, E, G, V, H, v, h = batches[j]
    ten = f"epoch {j//2+1}, batch {j%2+1}"
    ce, L = mat_mat(P, idx)
    S = s[idx].sum()
    if chi_tiet:
        if j == 0:
            t.muc("Bước 2: Tính điểm và xác suất Softmax")
            t.ct(r"Z=X_B W+b,\qquad M_i=\max_k z_{ik},\qquad "
                 r"P_{ik}=\frac{e^{z_{ik}}}{\sum_j e^{z_{ij}}}=\frac{e^{z_{ik}-M_i}}{\sum_j e^{z_{ij}-M_i}}")
            t.doan("Cộng cùng vector bias vào từng dòng của batch B. Trừ điểm lớn nhất trên dòng tương đương "
                   "nhân tử và mẫu với cùng một số dương. Xác suất không đổi, còn số mũ không dương nên tránh tràn số.",
                   f"**Epoch 1, batch 1.** Với {ma(idx[0])}, cả ba lớp đều có điểm bằng 0:")
            t.ct(rf"z_{{{idx[0]+1},k}}={vec(X[idx[0]])}\cdot 0_{{4\times1}}+0=0,\quad P_{{{idx[0]+1},k}}="
                 rf"\frac{{e^0}}{{3e^0}}={tex(P[0,0])}")
        else:
            t.muc("Epoch 1, batch 2: Lặp lại các bước 2 đến 5")
            t.doan(f"**Bước 2.** Dùng W và b vừa cập nhật. Với {ma(idx[0])}, bỏ tích bằng 0, sau đó lấy hàm mũ "
                   "của từng điểm đã trừ cực đại và chia cho tổng:")
            diem(X[idx[0]], H, idx[0]+1)
            xac_suat(Z[0])
    t.bang(f"Điểm, xác suất và Cross-entropy trước cập nhật ({ten})", f"cx-p{j}",
           ["Mã", "$z_i$", "$P_i$", "$\\ell_i$"],
           [[ma(i), day(Z[l]), day(P[l]), so(ce[l])] for l, i in enumerate(idx)], "1,6,5.4,2")
    if chi_tiet:
        if j == 0:
            t.muc("Bước 3: Tính Cross-entropy có trọng số")
            t.doan("Do Y chỉ có một số 1 trên mỗi dòng, chỉ xác suất của lớp thật góp vào mất mát. "
                   "Mã nguồn chặn xác suất dưới ở $10^{-15}$ trước khi lấy logarit. "
                   "Nhóm tính thêm mất mát batch để minh họa. Hàm `fit` chỉ ghi mất mát toàn tập train sau mỗi epoch.")
            t.ct(r"\ell_i=-\sum_{k=1}^K Y_{ik}\ln P_{ik},\qquad S_B=\sum_{i\in B}s_i,\qquad "
                 r"L_B=\frac{\sum_{i\in B}s_i\ell_i}{S_B}")
        else:
            t.doan("**Bước 3.** Trọng số vẫn tính theo số câu từng lớp trong cả sáu câu train.")
        t.ct(rf"\ell_{{{idx[0]+1}}}=-\ln {tex(P[0,y[idx[0]]])}={tex(ce[0])},\quad S_B="
             + "+".join(map(tex, s[idx])) + "=" + tex(S),
             r"L_B=\frac{" + "+".join(rf"{tex(w)}\cdot {tex(c)}" for w, c in zip(s[idx], ce))
             + rf"}}{{{tex(S)}}}={tex(L)}")
        if j == 0:
            t.muc("Bước 4: Tính đạo hàm theo trọng số và bias")
            t.doan("Đạo hàm Cross-entropy qua Softmax theo điểm là xác suất trừ nhãn One-hot. "
                   "Nhân từng dòng sai số với trọng số mẫu rồi chia tổng đóng góp cho tổng trọng số batch. "
                   "Regularization L2 chỉ phạt W nên cộng $\\alpha W$ vào đạo hàm theo W.")
            t.ct(r"E_i=s_i(P_i-Y_i),\quad dW=\frac{X_B^T E}{S_B}+\alpha W,\quad db=\frac{\sum_{i\in B} E_i}{S_B}")
        else:
            t.doan("**Bước 4.** Lần này W đã khác 0 nên phải tính cả số hạng Regularization L2.")
        t.ct(rf"E_{{{idx[0]+1}}}={tex(s[idx[0]])}({vec(P[0])}-{vec(Y[idx[0]],0)})={vec(E[0])}")
    t.bang(f"Sai số có trọng số ({ten}), tổng trọng số {so(S)}, mất mát {so(L)}", f"cx-e{j}",
           ["Mã", "$s_i$", *lop], [[ma(i), so(s[i]), *map(so, E[l])] for l, i in enumerate(idx)], can="lrrrr")
    if chi_tiet:
        prod = "+".join(rf"{tex(c)}\cdot {tex(e,ngoac=True)}" for c, e in zip(X[idx, 0], E[:, 0]))
        t.doan("Ví dụ với hệ số của “clean” và bias ở lớp tích cực:")
        t.ct(rf"R_{{11}}=\frac{{{prod}}}{{{tex(S)}}}={tex(G[0,0]-alpha*H[0,0],6)}",
             rf"dW_{{11}}=R_{{11}}+{tex(alpha,6)}\cdot {tex(H[0,0],ngoac=True)}={tex(G[0,0],6)}",
             r"db_1=\frac{" + "+".join(tex(e, ngoac=True) for e in E[:, 0]) + rf"}}{{{tex(S)}}}={tex(G[-1,0])}")
        if j == 0:
            t.muc("Bước 5: Cập nhật tham số bằng Momentum")
            t.doan("Với $a$ là W hoặc b, vận tốc giữ lại một phần hướng cập nhật trước, rồi trừ đạo hàm nhân "
                   "learning rate. Khi $\\mu=0$, công thức trở về $a'=a-\\eta\\,da$ của buổi 8.")
            t.ct(r"v'_a=\mu v_a-\eta\,da,\qquad a'=a+v'_a")
        else:
            t.doan("**Bước 5.** Giữ vận tốc từ batch 1 khi cập nhật batch 2.")
        for l, name in [(0, "W_{11}"), (-1, "b_1")]:
            t.ct(rf"v'_{{{name}}}={tex(mu,1)}\cdot {tex(V[l,0],ngoac=True)}-{tex(p['learning_rate'],1)}"
                 rf"\cdot {tex(G[l,0],6,True)}={tex(v[l,0])}",
                 rf"{name[0]}'{name[1:]}={tex(H[l,0])}+{tex(v[l,0],ngoac=True)}={tex(h[l,0])}")
    t.bang(f"Đạo hàm, vận tốc và tham số mới theo ba lớp ({ten})", f"cx-h{j}",
           ["Hàng", "Đạo hàm", "Vận tốc", "Tham số"],
           [[a, day(g), day(b), day(c)] for a, g, b, c in zip(["W₁", "W₂", "W₃", "W₄", "b"], G, v, h)],
           "1.8,5.6,5.6,5.6")


def cuoi(i):
    a = lich_su[i]
    t.bang(f"Tính lại trên cả tập train sau epoch {i+1}", f"cx-ep{i}",
           ["Mã", "$P_i$", "$\\ell_i$", "$s_i\\ell_i$"],
           [[ma(j), day(row), so(c), so(s[j]*c)] for j, (row, c) in enumerate(zip(a["P"], a["ce"]))],
           "1,6,2,2")
    t.ct(r"L=\frac{" + "+".join(map(tex, s*a["ce"])) + rf"}}{{{tex(s.sum(),0)}}}={tex(a['loss_train'],6)}",
         rf"J={tex(a['loss_train'],6)}+\frac{{{tex(alpha,6)}}}{{2}}\cdot {tex(np.sum(a['H'][:-1]**2))}"
         rf"={tex(a['objective'],6)}")


for j in range(2):
    bang_batch(j, True)
t.muc("Bước 6: Tính mất mát và kiểm tra mức cải thiện sau mỗi epoch")
t.doan("Sau cả hai lần cập nhật, dùng cùng một bộ W, b mới để tính lại xác suất cho sáu câu. "
       "Không lấy trung bình hai mất mát batch vì chúng được tính với hai bộ tham số khác nhau.")
t.ct(r"L=\frac{\sum_i s_i\ell_i}{\sum_i s_i},\qquad J=L+\frac{\alpha}{2}\sum_{j,k}W_{jk}^2")
cuoi(0)
t.doan("Vì `early_stopping = False`, mã nguồn theo dõi J trên train. Chỉ công nhận cải thiện nếu "
       "$J < J_{\\text{tốt nhất cũ}}-\\text{tol}$. Ban đầu giá trị tốt nhất là dương vô cùng nên nhận J của epoch 1. "
       "Khi cải thiện, đặt bộ đếm về 0; ngược lại tăng một. "
       f"Sau {p['n_iter_no_change']} epoch liên tiếp không cải thiện, nếu $\\eta/5>10^{{-6}}$ thì chia "
       "$\\eta$ cho 5, đặt bộ đếm về 0 và chạy tiếp. Nếu không, dừng.")
t.muc("Kết quả trung gian")
t.doan("**Epoch 2.** Tiếp tục dùng bộ sinh số ngẫu nhiên đã khởi tạo. Thứ tự chỉ số từ 0 là "
       f"{day(np.concatenate([b[0] for b in batches[2:]]),0)}. Giữ cả tham số và vận tốc cuối epoch 1.")
for j in (2, 3):
    bang_batch(j, False)
cuoi(1)
assert lich_su[1]["cho"] == 0
t.ct(rf"J_2={tex(lich_su[1]['objective'],6)}<{tex(lich_su[0]['objective'],6)}-{tex(tol)}"
     rf"={tex(lich_su[0]['objective']-tol,6)}")
t.doan("Epoch 2 cải thiện nên thay giá trị tốt nhất bằng $J_2$. Các epoch tiếp theo lặp lại bước 2 đến 6. "
       "Bảng ghi learning rate dùng trong epoch; mức giảm có hiệu lực từ epoch kế tiếp.")
moc = [a for a in lich_su if a["epoch"] in (1, 2, chot["epochs"]) or a["giam"] or a is lich_su[-1]]
t.bang("Các mốc thay đổi learning rate và kết thúc huấn luyện", "cx-ls",
       ["Epoch", "$\\eta$", "Mất mát L", "Mục tiêu J", "Ngưỡng cũ", "Sau epoch"],
       [[a["epoch"], so(a["lr"],8), so(a["loss_train"],6), so(a["objective"],6),
         so(a["cu"]-tol,6) if np.isfinite(a["cu"]) else "∞",
         "Dừng" if a["dung"] else "Giảm η" if a["giam"] else "Cải thiện" if not a["cho"] else "Chờ"]
        for a in moc], "1.6,2.8,2.4,2.4,2.4,2.5")
assert dung
t.doan(f"Cuối epoch {epoch}, nếu chia tiếp thì learning rate bằng {so(eta/5,9)}, không lớn hơn "
       "$10^{-6}$. Mô hình dừng và dùng W, b của epoch cuối vì không bật `early_stopping`.")
t.bang("Trọng số W và bias b khi dừng", "cx-w", ["Đặc trưng", *lop],
       [[w, *map(so, row)] for w, row in zip(cot + ["`ty_le_khen`", "Bias"], H)], can="lrrr")
t.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
assert np.array_equal(np.sign(H[:-1]), [[1,-1,1], [1,-1,1], [-1,1,1], [1,-1,1]])
t.doan("Khi giữ các cột khác cố định, tăng “clean”, “great” hoặc `ty_le_khen` làm tăng điểm tích cực và "
       "giảm điểm tiêu cực. Với “not”, tác động ngược lại. Cả bốn hệ số của lớp trung lập đều dương, "
       "nhưng lớp này chỉ thắng nếu điểm của nó cao nhất.")
t.doan(f"Chọn dòng {bang.index[-1]} của tập validation vì câu ngắn và chứa hai từ đã học: “{val.Review}” "
       "Dùng lại từ vựng, idf và phân vị của train. Các từ ngoài từ vựng không góp vào TF-IDF.")
t.ct(rf"tf={vec(tf[-1],0)},\qquad u=[1\cdot {tex(idf[0])};1\cdot {tex(idf[1])};0]",
     rf"x_{{1:3}}=\frac{{{vec(u[-1])}}}{{{tex(norm[-1])}}}={vec(x[:3])}",
     rf"x_4=\frac{{{len(khen[-1])}/{len(tu[-1])}}}{{{tex(q)}}}={tex(x[3])},\qquad x={vec(x)}")
t.doan("Tính điểm $z=xW+b$ theo thứ tự ba lớp:")
diem(x, H, "")
xac_suat(z)
t.ct(rf"\hat{{k}}=\arg\max_k P_k={softmax(z).argmax()+1}")
t.doan(f"Xác suất lớp tiêu cực rất nhỏ ({so(softmax(z)[1]*1e7)} × 10⁻⁷) nên hiển thị là 0. "
       f"Lớp `{du_doan}` có xác suất cao nhất ({so(softmax(z).max())}). Nhãn thật là `{val.sentiment}`, "
       f"nên mô hình nhỏ dự đoán {'đúng' if du_doan == val.sentiment else 'sai'} câu này.",
       "Nhóm đã đối chiếu với `TextFeatures` và `SoftmaxRegressionGD` trong mã nguồn. Đặc trưng, learning rate, "
       "mất mát và hàm mục tiêu từng epoch, số epoch, W, b và xác suất dự đoán đều khớp khi chạy một epoch, "
       "hai epoch và khi chạy đến lúc dừng.")
t.ghi("cam_xuc")
