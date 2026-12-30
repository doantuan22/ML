"""Chạy tay Lasso Regression trên sáu đánh giá, đối chiếu trước khi ghi so_sao.md."""
import json
import re
import warnings
from collections import Counter
from types import SimpleNamespace

import numpy as np

from chung import GOC, TaiLieu, doc_bang, khop, nguyen, so, tex, vec
from src.features import ClipRegressor, TextFeatures, tfidf_vectorizer
from src.train_lasso import ConvergenceWarning, LassoRegressionGD

chot = json.loads((GOC / "models/final/so_sao__lasso.json").read_text(encoding="utf8"))["params"]
p = {k: chot[k] for k in LassoRegressionGD().get_params()}
p.update(batch_size=3, alpha=0.3)
assert p["shuffle"] and p["fit_intercept"] and not p["early_stopping"] and p["lr_schedule"] == "constant"
eta, mu, alpha, tol = (p[k] for k in ("learning_rate", "momentum", "alpha", "tol"))
nguong = eta * alpha
dong = [4206, 3268, 5020, 64311, 119644, 35059]
m = len(dong)
bang = doc_bang("reviews").loc[dong + [10537]]
assert list(bang.split) == ["train"] * m + ["val"]
train, val = bang.iloc[:m], bang.iloc[-1]
y = train.Rating.to_numpy(float)
tb, sd = y.mean(), y.std()
z = (y - tb) / sd


def dem(tu):
    a = [w for w in tu if len(w) >= 2]
    return Counter(a + [u + " " + v for u, v in zip(a, a[1:])])


def tra(ten):
    ds = (GOC / f"src/lexicon/{ten}.txt").read_text(encoding="utf8").splitlines()
    td = {w.strip() for w in ds if w.strip() and not w.startswith(";")}
    return [[w for w in a if w in td] for a in tu]


tu = [re.findall(r"\b\w+\b", t.lower()) for t in bang.Review]
ds = list(map(dem, tu))
df = Counter(w for c in ds[:m] for w in c)
tong = sum(ds[:m], Counter())
chon = sorted((w for w in df if df[w] >= 2), key=lambda w: -tong[w])
assert tong[chon[2]] > tong[chon[3]]
cot = sorted(chon[:3])
assert cot == ["clean", "great", "not"]
tf = np.array([[c[w] for w in cot] for c in ds])
idf = 1 + np.log((1 + m) / (1 + np.array([df[w] for w in cot])))
u = tf * idf
norm = np.linalg.norm(u, axis=1)
khen, che = tra("positive"), tra("negative")
a, c = (np.array(list(map(len, ds_tu))) for ds_tu in (khen, che))
r = (a - c) / np.maximum(a + c, 1)
q = np.percentile(abs(r[:m]), 99)
A = np.column_stack((u / norm[:, None], np.clip(r / q, -1, 1)))
X, x = A[:m], A[-1]


def tinh(idx, h):
    du = X[idx] @ h[:-1] + h[-1]
    e = du - z[idx]
    mse = np.mean(e ** 2)
    l1 = abs(h[:-1]).sum()
    return SimpleNamespace(du=du, e=e, mse=mse, l1=l1, J=mse / 2 + alpha * l1)


# Phần tử cuối là bias, có Momentum nhưng không chịu phạt L1.
H = np.column_stack((X, np.ones(m)))
h = v = np.zeros(H.shape[1])
rng = np.random.default_rng(p["random_state"])
tot, cho = np.inf, 0
lich = []
for epoch in range(1, p["epochs"] + 1):
    nhom = []
    for i in np.split(rng.permutation(m), m // p["batch_size"]):
        t = tinh(i, h)
        g = H[i].T @ t.e / len(i)
        moi = mu * v - eta * g
        tam = h + moi
        w = np.sign(tam[:-1]) * np.maximum(abs(tam[:-1]) - nguong, 0)
        sau = np.r_[w, tam[-1]]
        nhom.append(SimpleNamespace(i=i, t=t, h=h, v=v, g=g, moi=moi, tam=tam, sau=sau))
        h, v = sau, moi
    t = tinh(slice(None), h)
    moc = tot - tol
    if t.J < moc:
        tot, cho = t.J, 0
    else:
        cho += 1
    lich.append(SimpleNamespace(epoch=epoch, h=h, nhom=nhom, t=t, moc=moc, cho=cho))
    if cho >= p["n_iter_no_change"]:
        break

prep = TextFeatures(tfidf_vectorizer(max_features=3, min_df=2, ngram_max=2, sublinear_tf=False),
                    columns=["can_bang_khen_che"]).fit(train.Review)
ref = prep.transform(bang.Review)
assert list(prep.tfidf_.get_feature_names_out()) == cot
khop("idf", idf, prep.tfidf_.idf_)
khop("phân vị 99", [q], prep.scale_)
khop("TextFeatures", A, ref.toarray())
for n in (1, 2, p["epochs"]):
    with warnings.catch_warnings():
        if n < len(lich):
            warnings.simplefilter("ignore", ConvergenceWarning)
        clip = ClipRegressor(LassoRegressionGD(**dict(p, epochs=n))).fit(ref[:m], y)
    model = clip.estimator_
    ls = lich[:n]
    w, b = ls[-1].h[:-1] * sd, ls[-1].h[-1] * sd + tb
    du = A @ w + b
    sao = np.clip(du, 1, 5)
    print(f"epochs={n}")
    khop("chuẩn hóa y", [tb, sd], [model.y_mean_, model.y_scale_])
    khop("n_iter_", len(ls), model.n_iter_)
    khop("coef_", w, model.coef_)
    khop("intercept_", b, model.intercept_)
    khop("predict", du, model.predict(ref))
    khop("ClipRegressor", sao, clip.predict(ref))
    for key, values in zip(("epoch", "lr", "loss_train", "objective"),
                           zip(*[(l.epoch, eta, l.t.mse, l.t.J) for l in ls])):
        khop("history_." + key, values, model.history_[key])
print(f"Dừng ở epoch {len(lich)}, validation {sao[-1]:.6f} / {val.Rating} sao")


def day(arr, d=4):
    return "; ".join(so(v, d) for v in arr)


def ma(idx):
    return ", ".join(f"D{i + 1}" for i in idx)


def tong_tich(x1, x2):
    return "+".join(rf"{tex(j, ngoac=True)}\cdot {tex(k, ngoac=True)}"
                    for j, k in zip(x1, x2) if j and (k or not np.any(x2)))


doc = TaiLieu("Dự đoán số sao với Lasso Regression")
doc.muc("Mô tả dữ liệu đầu vào")
doc.doan("Bài toán dự đoán số sao đánh giá khách sạn (`Rating`, từ 1 đến 5) từ nội dung `Review` bằng Lasso Regression. Dữ liệu chạy tay gồm 6 đánh giá tiếng Anh thật lấy từ tập train của `reviews_clean` (đủ mức 1–5 sao), biến đổi thành 3 đặc trưng TF-IDF (`clean`, `great`, `not`) và 1 đặc trưng cân bằng khen/chê (`can_bang_khen_che`):")
doc.bang("Đánh giá nguyên văn và chỉ số dòng sau tiền xử lý", "ss-dl", ["Mã", "Dòng", "`Review`", "Sao"],
         [[f"D{i+1}", j, train.Review.iloc[i], int(y[i])] for i, j in enumerate(dong)], "1,2,11,1", "lrlr")
doc.doan(f"**Tham số** (chốt → chạy tay): `max_features`: {nguyen(chot['max_features'])} → {len(cot)}; `min_df = 2`, `ngram_max = 2`; đặc trưng khen/chê: 4 → 1 (`can_bang_khen_che`); `batch_size`: {chot['batch_size']} → {p['batch_size']}; `alpha` $\\alpha$: {so(chot['alpha'], 6)} → {so(alpha, 1)} (ngưỡng $\\eta\\alpha$: {so(eta*chot['alpha'], 7)} → {so(nguong, 2)}); `learning_rate` $\\eta={so(eta,1)}$; `momentum` $\\mu={so(mu,1)}$; `random_state = {p['random_state']}`; `epochs = {p['epochs']}`; `tol = {so(tol,3)}`; `n_iter_no_change = {p['n_iter_no_change']}`.")

doc.muc("Tiền xử lý")
doc.doan("**TF-IDF** (`sublinear_tf = False`, `min_df = 2`, `max_features = 3`):")
doc.ct(r"idf_j=1+\ln\frac{1+m}{1+df_j},\qquad u_{ij}=tf_{ij}\cdot idf_j,\qquad "
       r"x_{ij}=\frac{u_{ij}}{\sqrt{\sum_{k=1}^3 u_{ik}^2}}")
doc.bang("Từ vựng học trên sáu đánh giá", "ss-idf", ["Từ", "Tổng tf", "df", "idf"],
         [[t, tong[t], df[t], so(idf[j])] for j, t in enumerate(cot)], "4,3,3,4", "lrrr")
doc.ct(rf"idf_2=1+\ln\frac{{1+{m}}}{{1+{df[cot[1]]}}}={tex(idf[1])},\qquad u_1={vec(u[0])}",
       rf"\|u_1\|_2=\sqrt{{{tex(u[0,0])}^2+{tex(u[0,1])}^2}}={tex(norm[0])},\qquad x_{{12}}=\frac{{{tex(u[0,1])}}}{{{tex(norm[0])}}}={tex(X[0,1])}")
doc.doan("**Cân bằng khen, chê** (từ điển Hu & Liu) và **chuẩn hóa nhãn**:")
doc.ct(r"r_i=\frac{a_i-c_i}{\max(a_i+c_i;\,1)},\qquad q=P_{99}(|r|),\qquad x_{i4}=\min(1;\,\max(-1;\,r_i/q))",
       rf"q=P_{{99}}({vec(sorted(abs(r[:m])),1)})={tex(q,0)},\qquad "
       rf"r_6=\frac{{{a[5]}-{c[5]}}}{{{a[5]}+{c[5]}}}={tex(r[5])},\qquad x_{{64}}={tex(r[5])}/{tex(q,0)}={tex(X[5,3])}")
doc.bang("Số lần xuất hiện và ma trận đầu vào X", "ss-x",
         ["Mã", "tf", "L2", "Khen", "Chê", "clean", "great", "not", "$x_4$"],
         [[f"D{i+1}", day(tf[i], 0), so(norm[i]), a[i], c[i], *map(so, X[i])] for i in range(m)],
         "1,2.1,1.8,1.3,1.2,1.8,1.8,1.8,1.8", "lcrrrrrrr")
doc.ct(rf"\bar y=\frac{{{'+'.join(str(int(t)) for t in y)}}}{{{m}}}={tex(tb)},\qquad "
       rf"s_y=\sqrt{{\frac{{\sum_i(y_i-\bar y)^2}}{{m}}}}=\sqrt{{\frac{{{tex(sum((y-tb)**2))}}}{{{m}}}}}={tex(sd)}",
       rf"y'_i=\frac{{y_i-\bar y}}{{s_y}},\quad y'_1=\frac{{{int(y[0])}-{tex(tb)}}}{{{tex(sd)}}}={tex(z[0])},\quad y'={vec(z)}")

doc.muc("Bước 1: Khởi tạo")
doc.ct(rf"w=v_w={vec(np.zeros(4),0)},\qquad b=v_b=0")
for k, l in enumerate(lich[:2], 1):
    if k == 2:
        doc.muc("Kết quả trung gian của epoch 2")
    for j, s in enumerate(l.nhom, 1):
        if k == 1 and j == 1:
            doc.muc("Bước 2: Tính giá trị dự đoán")
            doc.ct(r"\hat y'_i=\sum_{j=1}^4 x_{ij}w_j+b")
        elif k == 1:
            doc.muc("Lặp Bước 2 đến Bước 5 cho mini-batch thứ hai")
        doc.doan(f"**Epoch {k}, mini-batch {j}: {ma(s.i)}.**")
        t = s.t
        if k == 1:
            ii = s.i[0]
            doc.ct(rf"\hat y'_{{{ii+1}}}={tong_tich(X[ii],s.h[:-1])}+{tex(s.h[-1],ngoac=True)}={tex(t.du[0])}",
                   rf"\hat y'={vec(t.du)},\qquad y'={vec(z[s.i])}")
            if j == 1:
                doc.muc("Bước 3: Tính sai số và hàm mất mát")
                doc.ct(r"e_i=\hat y'_i-y'_i,\qquad MSE=\frac{1}{N}\sum_{i\in B}e_i^2,\qquad J=\frac{MSE}{2}+\alpha\sum_j|w_j|")
            bp = "+".join(tex(e, ngoac=True)+"^2" for e in t.e)
            doc.ct(rf"e=\hat y'-y'={vec(t.e)},\qquad MSE=\frac{{{bp}}}{{{len(s.i)}}}={tex(t.mse)},\qquad "
                   rf"J=\frac{{{tex(t.mse)}}}{{2}}+{tex(alpha,1)}\cdot {tex(t.l1)}={tex(t.J)}")
            if j == 1:
                doc.muc("Bước 4: Tính đạo hàm phần MSE")
                doc.ct(r"dw=\frac{X_B^Te}{N},\qquad db=\frac{1}{N}\sum_{i\in B}e_i")
            jj = 2 if j == 1 else 1
            doc.ct(rf"dw_{{{jj+1}}}=\frac{{{tong_tich(X[s.i,jj],t.e)}}}{{{len(s.i)}}}={tex(s.g[jj])},\qquad "
                   rf"db=\frac{{{'+'.join(tex(e,ngoac=True) for e in t.e)}}}{{{len(s.i)}}}={tex(s.g[-1])}")
            if j == 1:
                doc.muc("Bước 5: Cập nhật tham số và áp dụng Soft-thresholding")
                doc.ct(r"v_w\leftarrow\mu v_w-\eta\,dw,\quad u=w+v_w,\quad "
                       r"v_b\leftarrow\mu v_b-\eta\,db,\quad b\leftarrow b+v_b",
                       r"w_j\leftarrow\mathrm{sign}(u_j)\max(|u_j|-\eta\alpha;\,0)")
            doc.ct(rf"v_1={tex(mu,1)}\cdot {tex(s.v[0])}-{tex(eta,1)}\cdot {tex(s.g[0],ngoac=True)}={tex(s.moi[0])},\quad "
                   rf"u_1={tex(s.h[0])}+{tex(s.moi[0])}={tex(s.tam[0])},\quad w_1=\max({tex(s.tam[0])}-{tex(nguong,2)};\,0)={tex(s.sau[0])}",
                   rf"v_b={tex(mu,1)}\cdot {tex(s.v[-1],ngoac=True)}-{tex(eta,1)}\cdot {tex(s.g[-1],ngoac=True)}={tex(s.moi[-1])},\qquad "
                   rf"b={tex(s.h[-1])}+{tex(s.moi[-1],ngoac=True)}={tex(s.sau[-1])}")
        else:
            doc.bang("Dự đoán và sai số trước cập nhật", f"ss-du{j}", ["Mã", "Nhãn chuẩn hóa", "Dự đoán", "Sai số"],
                     [[f"D{i+1}", so(z[i]), so(d), so(e)] for i, d, e in zip(s.i, t.du, t.e)], "2,5,4,4", "lrrr")
            doc.doan(f"MSE = {so(t.mse)}, $\\sum|w_j| = {so(t.l1)}$, $J = {so(t.J)}$.")
        doc.bang(f"Cập nhật ở epoch {k}, mini-batch {j}", f"ss-cap{k}{j}",
                 ["Hệ số", "Cũ", "Đạo hàm", "$v$ cũ", "$v$ mới", "Tạm", "Sau"],
                 [[ten, *map(so, row)] for ten, row in zip(["$w_1$", "$w_2$", "$w_3$", "$w_4$", "$b$"],
                  zip(s.h, s.g, s.v, s.moi, s.tam, s.sau))], "1.5,2,2,2.2,2.2,2,2.2", "lrrrrrr")
    if k == 1:
        doc.muc("Bước 6: Tính loss sau mỗi epoch và xét điều kiện dừng")
    t = l.t
    doc.ct(rf"e={vec(t.e)},\qquad MSE=\frac{{{tex(sum(t.e**2))}}}{{{m}}}={tex(t.mse)},\qquad "
           rf"J=\frac{{{tex(t.mse)}}}{{2}}+{tex(alpha,1)}\cdot {tex(t.l1)}={tex(t.J,6)}")
    if k == 1:
        doc.doan(f"Epoch 1: $J = {so(t.J,6)} < +\\infty$, bộ đếm = {l.cho}.")
    else:
        doc.doan(f"Epoch 2: $J = {so(t.J,6)} > {so(lich[0].t.J,6)} - {so(tol,6)} = {so(l.moc,6)}$, bộ đếm = {l.cho}.")

doc.muc("Kết quả trung gian đến khi dừng")
doc.bang("Hàm mất mát trên toàn bộ mẫu train", "ss-lich", ["Epoch", "MSE", "J", "Tốt nhất cũ − `tol`", "Đếm"],
         [[l.epoch, so(l.t.mse,6), so(l.t.J,6), so(l.moc,6) if l.epoch > 1 else "+∞", l.cho] for l in lich],
         "2,3,3,5,2", "rrrrr")
doc.doan(f"Dừng ở epoch {len(lich)} (bộ đếm = {cho}). Quy đổi về đơn vị sao:")
doc.ct(rf"w={vec(h[:-1])},\quad b={tex(h[-1])},\qquad w^*=s_yw={vec(w)},\quad b^*=s_y b+\bar y={tex(b)}")

doc.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
doc.doan(f"Với đánh giá mới, mô hình trích xuất vector đặc trưng $x$ theo bộ biến đổi của tập train, nhân với trọng số đã quy đổi về thang sao ($\\hat y = xw^* + b^*$; đặc trưng bị phạt L1 về 0 không đóng góp vào dự đoán) rồi cắt kết quả về đoạn $[1; 5]$ qua `ClipRegressor`. Minh họa trên dòng {val.name}: “{val.Review}” (tf = ({day(tf[-1],0)}), khen = {a[-1]}, chê = {c[-1]}, thực tế = {val.Rating} sao):")
doc.ct(rf"u={vec(u[-1])},\qquad \|u\|_2={tex(norm[-1])},\qquad x_4=\frac{{{a[-1]}-{c[-1]}}}{{{a[-1]}+{c[-1]}}}/{tex(q,0)}={tex(x[-1])},\qquad x={vec(x)}",
       rf"\hat y=xw^*+b^*={tong_tich(x,w)}+{tex(b)}={tex(x@w)}+{tex(b)}={tex(du[-1])}",
       rf"\hat y_{{\text{{sao}}}}=\min(5;\,\max(1;\,{tex(du[-1])}))={tex(sao[-1])}")
doc.doan(f"Dự đoán {so(sao[-1])} sao (lệch {so(abs(sao[-1]-val.Rating))} sao). Khớp `TextFeatures`, `LassoRegressionGD`, `ClipRegressor`.")
doc.ghi("so_sao")
