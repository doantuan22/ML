"""Chạy tay Lasso Regression trên sáu đánh giá, đối chiếu trước khi ghi so_sao.md."""
import json
import re
import warnings
from collections import Counter
from types import SimpleNamespace

import numpy as np

from chung import GOC, TaiLieu, doc_bang, khop, mo_hinh_chot, nguyen, so, tex, vec
from src.features import ClipRegressor, review_stats
from src.tasks import prep_steps
from src.train_lasso import ConvergenceWarning, LassoRegressionGD

def dem(tu):
    a = [w for w in tu if len(w) >= 2]
    return Counter(a + [u + " " + v for u, v in zip(a, a[1:])])


def day(arr, d=4):
    return "; ".join(so(v, d) for v in arr)


def ma(idx):
    return ", ".join(f"D{i + 1}" for i in idx)


def tong_tich(x1, x2):
    return "+".join(rf"{tex(j, ngoac=True)}\cdot {tex(k, ngoac=True)}"
                    for j, k in zip(x1, x2) if j and (k or not np.any(x2)))



def dac_trung(bang, chot, task, algo):
    m = len(bang) - 1
    tu = [re.findall(r"\b\w+\b", t.lower()) for t in bang.Review]
    ds = list(map(dem, tu))
    df = Counter(w for c in ds[:m] for w in c)
    tong = sum(ds[:m], Counter())
    chon = sorted((w for w in df if df[w] >= chot["min_df"]), key=lambda w: -tong[w])
    assert len(chon) == 3 or tong[chon[2]] > tong[chon[3]]
    cot = sorted(chon[:3])
    assert cot == ["clean", "great", "not"] and chot["ngram_max"] == 2
    tf = np.array([[c[w] for w in cot] for c in ds])
    idf = 1 + np.log((1 + m) / (1 + np.array([df[w] for w in cot])))
    log = chot["sublinear_tf"]
    f = np.where(tf, 1 + np.log(tf.clip(min=1)), 0) if log else tf
    u = f * idf
    norm = np.linalg.norm(u, axis=1)
    assert np.all(norm > 0)

    def tra(ten):
        ds = (GOC / f"src/lexicon/{ten}.txt").read_text(encoding="utf8").splitlines()
        return {w.strip() for w in ds if w.strip() and not w.startswith(";")}

    good, bad = tra("positive"), tra("negative")
    them = ["ty_le_khen", "ty_le_che", "lan_lon_khen_che", "can_bang_khen_che"]
    if chot["them_phu_dinh"]:
        them += ["ty_le_phu_dinh", "ty_le_phu_dinh_tu_khen", "log_so_tu"]
    dem_tu, raw = [], []
    for words in tu:
        n = max(1, len(words))
        a = sum(w in good for w in words)
        c = sum(w in bad for w in words)
        counts = [len(words), a, c]
        row = [a/n, c/n, min(a, c)/n, (a-c)/max(a+c, 1)]
        if chot["them_phu_dinh"]:
            vi_tri = [i for i, w in enumerate(words) if w in {"not", "no", "never"}]
            h = sum(any(t in good for t in words[i+1:i+3]) for i in vi_tri)
            counts += [len(vi_tri), h]
            row += [len(vi_tri)/n, h/n, np.log1p(len(words))]
        dem_tu.append(counts)
        raw.append(row)
    r = np.array(raw)
    q = np.percentile(abs(r[:m]), 99, axis=0)
    scale = np.where(q > 0, q, 1.)
    A = np.column_stack((u / norm[:, None], np.clip(r / scale, -1, 1)))

    params = {k: chot[k] for k in ("min_df", "ngram_max", "sublinear_tf", "them_khen_che",
                                   "them_phu_dinh", "them_do_dai")}
    prep = prep_steps(task, algo, dict(params, max_features=len(cot)))[0][1].fit(bang.Review.iloc[:m])
    ref = prep.transform(bang.Review)
    assert list(prep.get_feature_names_out()) == cot + them
    khop("idf", idf, prep.tfidf_.idf_)
    khop("đặc trưng thô", r, [[review_stats(t)[k] for k in them] for t in bang.Review])
    khop("thang phân vị 99", scale, prep.scale_)
    khop("TextFeatures train và validation", A, ref.toarray())
    return SimpleNamespace(A=A, ref=ref, cot=cot, them=them, tf=tf, df=df, tong=tong, idf=idf,
                           log=log, f=f, u=u, norm=norm, dem_tu=dem_tu, r=r, q=q, scale=scale, m=m)


def tien_xu_ly(t, d, chot, p, so_train, ma):
    m = d.m
    def hien(v):
        if type(v) is int:
            return nguyen(v)
        if isinstance(v, float):
            return so(v, 6).rstrip("0").rstrip(",")
        return str(v)

    rows = [["Số dòng train", nguyen(so_train), m, "Đủ các mức nhãn và hai batch."]]
    ghi = {"max_features": "Giới hạn số tích khi tính tay.", "batch_size": "Hai lần cập nhật mỗi epoch.",
           "epochs": "Giới hạn trên.", "power_t": "Không dùng với lịch này.",
           "validation_fraction": "Không tách holdout."}
    for k, v in chot.items():
        nho = len(d.cot) if k == "max_features" else p.get(k, v)
        rows.append([f"`{k}`", hien(v), hien(nho), ghi.get(k, "Giữ nguyên.")])
    t.bang("Cấu hình huấn luyện", ma+"-ts", ["Tham số", "Mô hình đã chốt", "Chạy tay", "Ghi chú"],
           rows, "5,3,3,5")
    t.doan("Các phép tính dùng số chưa làm tròn. Khi thay số đã hiển thị, chữ số cuối có thể lệch một đơn vị.",
           "Ký hiệu η chỉ learning rate, α chỉ độ mạnh Regularization. So với tài liệu môn học, mã nguồn mở rộng bằng Mini-batch Gradient Descent, xáo trộn trước mỗi epoch và Momentum. "
           + ("Softmax còn dùng trọng số lớp, Regularization L2 và lịch adaptive." if d.log else "Lasso áp dụng Soft-thresholding cho trọng số."))
    t.muc("Tiền xử lý")
    t.doan(f"**TF-IDF.** Chuyển văn bản sang chữ thường, lấy từ có ít nhất hai ký tự và cặp từ liên tiếp. Với {m} dòng train, giữ các mục có số dòng chứa mục đó (df) từ {chot['min_df']} trở lên. Chọn ba mục có tổng số lần xuất hiện (tf) lớn nhất rồi sắp theo thứ tự chữ cái. Chuẩn hóa L2 riêng phần TF-IDF của từng dòng.")
    t.ct(r"f_{ij}=\begin{cases}1+\ln(tf_{ij}) & tf_{ij}>0 \\ 0 & tf_{ij}=0\end{cases}" if d.log else r"f_{ij}=tf_{ij}",
         r"idf_j=1+\ln\frac{1+m}{1+df_j},\quad u_{ij}=f_{ij}\,idf_j,\quad x_{ij}=\frac{u_{ij}}{\sqrt{\sum_{h=1}^{3}u_{ih}^2}}")
    t.bang("Từ vựng học trên sáu đánh giá", ma+"-idf", ["Từ", "Tổng tf", "df", "idf"],
           [[w, d.tong[w], d.df[w], so(d.idf[j])] for j, w in enumerate(d.cot)], can="lrrr")
    t.ct((rf"f_{{12}}=1+\ln {d.tf[0,1]}={tex(d.f[0,1])}" if d.log else rf"f_{{12}}={d.tf[0,1]}")
         + rf",\quad idf_2=1+\ln\frac{{1+{m}}}{{1+{d.df['great']}}}={tex(d.idf[1])},\quad u_{{12}}={tex(d.f[0,1])}\cdot {tex(d.idf[1])}={tex(d.u[0,1])}",
         rf"x_{{12}}=\frac{{{tex(d.u[0,1])}}}{{\sqrt{{{tex(d.u[0,0])}^2+{tex(d.u[0,1])}^2+0^2}}}}={tex(d.A[0,1])}")
    ids = [f"D{i+1}" for i in range(m)] + ["Val"]
    t.doan("Val là dòng 10537 của tập validation. Dòng này chỉ dùng để dự đoán; từ vựng, idf và thang đo đều học trên D1–D6.")
    t.bang("TF-IDF theo thứ tự clean, great, not", ma+"-tf", ["Mã", "tf", "f", "u", "L2", "Ba cột đầu"],
           [[name, day(d.tf[i],0), day(d.f[i],4 if d.log else 0), day(d.u[i]), so(d.norm[i]), day(d.A[i,:3])]
            for i,name in enumerate(ids)], "1,2,4,4,2,4")
    t.doan("**Đặc trưng bổ sung.** Đếm cả từ một ký tự. Gọi N là số từ, n = max(N; 1), a và c là số lần gặp từ khen và từ chê theo từ điển Hu & Liu.")
    cols = ["N", "a", "c"]
    if d.log:
        cols += ["d", "h"]
        t.doan("d đếm các lần gặp `not`, `no`, `never`; h đếm những lần trong số đó có ít nhất một từ khen ở một trong hai vị trí kế tiếp. Ví dụ, `not great` ở D6 tăng cả d và h lên một.")
    t.bang("Số lần xuất hiện trong từng đánh giá", ma+"-dem", ["Mã", *cols],
           [[name, *row] for name,row in zip(ids, d.dem_tu)])
    N,a,c,*phu = d.dem_tu[5]
    ct = ["a/n","c/n","min(a; c)/n","(a − c)/max(a + c; 1)"]
    thay = [f"{a}/{N}", f"{c}/{N}", f"{min(a,c)}/{N}", f"({a} − {c})/{max(a+c,1)}"]
    if d.log:
        ct += ["d/n","h/n","ln(1 + N)"]
        thay += [f"{v}/{N}" for v in phu] + [f"ln(1 + {N})"]
    t.bang("Công thức và giá trị thô trên D6", ma+"-ct", ["Cột", "Đặc trưng", "Công thức", "Thay số", "Giá trị"],
           [[j+4, f"`{k}`", ct[j], thay[j], so(d.r[5,j])] for j,k in enumerate(d.them)], "1,5,4,3,2")
    t.doan("**Chuẩn hóa từng cột bổ sung.** Với giá trị thô r, lấy phân vị 99% của trị tuyệt đối trên train. Nếu phân vị bằng 0, dùng 1 làm mẫu số. Cắt thương về [−1; 1] để giới hạn biên độ trước khi ghép vào sau ba cột TF-IDF.")
    a,b = np.sort(abs(d.r[:m]),axis=0)[-2:]
    t.ct(r"q_j=P_{99}(|r_j|),\quad s_j=\begin{cases}q_j & q_j>0 \\ 1 & q_j=0\end{cases},\quad x_{ij}=\min(1;\max(-1;r_{ij}/s_j))",
         rf"0{{,}}99({m}-1)=4{{,}}95,\quad q_4={tex(a[0])}+0{{,}}95({tex(b[0])}-{tex(a[0])})={tex(d.q[0])}",
         rf"x_{{64}}=\min(1;\max(-1;{tex(d.r[5,0])}/{tex(d.scale[0])}))={tex(d.A[5,3])}")
    t.bang("Nội suy giữa phần tử thứ 5 và 6 sau khi sắp tăng dần", ma+"-q", ["Cột","Thứ 5","Thứ 6","Phân vị","Mẫu số"],
           [[j+4,*map(so,row)] for j,row in enumerate(zip(a,b,d.q,d.scale))])
    for key,title,arr in [("r","Giá trị thô",d.r), ("x","Các cột bổ sung của X sau chuẩn hóa",d.A[:,3:])]:
        t.bang(title, ma+"-"+key, ["Mã", *[str(j+4) for j in range(len(d.them))]],
               [[name,*map(so,row)] for name,row in zip(ids,arr)])


if __name__ == "__main__":
    chot = json.loads((GOC / "models/final/so_sao__lasso.json").read_text(encoding="utf8"))["params"]
    p = {k: chot[k] for k in LassoRegressionGD().get_params()}
    p["batch_size"] = 3
    assert p["shuffle"] and p["fit_intercept"] and not p["early_stopping"] and p["lr_schedule"] == "constant"
    eta, mu, alpha, tol = (p[k] for k in ("learning_rate", "momentum", "alpha", "tol"))
    nguong = eta * alpha
    dong = [4206, 3268, 5020, 64311, 119644, 35059]
    m = len(dong)
    reviews = doc_bang("reviews")
    so_train = int((reviews.split == "train").sum())
    bang = reviews.loc[dong + [10537]]
    assert list(bang.split) == ["train"] * m + ["val"]
    train, val = bang.iloc[:m], bang.iloc[-1]
    y = train.Rating.to_numpy(float)
    tb, sd = y.mean(), y.std()
    z = (y - tb) / sd
    d = dac_trung(bang, chot, "so_sao", "lasso")
    A, ref = d.A, d.ref
    X, x = A[:m], A[-1]


    def tinh(idx, h, cuoi_epoch=False):
        du = X[idx] @ h[:-1] + h[-1]
        e = du - z[idx]
        if not cuoi_epoch:
            return SimpleNamespace(du=du, e=e)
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
        t = tinh(slice(None), h, cuoi_epoch=True)
        assert np.isfinite(t.J) and t.J <= 1e12
        moc = tot - tol
        if t.J < moc:
            tot, cho = t.J, 0
        else:
            cho += 1
        lich.append(SimpleNamespace(epoch=epoch, h=h, nhom=nhom, t=t, moc=moc, cho=cho))
        if cho >= p["n_iter_no_change"]:
            break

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
    for l in lich[:2]:
        for s in l.nhom:
            xb = ref[s.i]
            wb = (s.h[:-1], s.h[-1])
            khop("dự đoán batch", s.t.du, model.du_doan(xb, *wb))
            dw, db = model.dao_ham(xb, z[s.i], *wb)
            khop("đạo hàm batch", s.g, np.r_[dw, db])
            wn, bn, vw, vb = model.cap_nhat(*wb, dw, db, s.v[:-1], s.v[-1], eta)
            khop("Momentum và Soft-thresholding", np.r_[s.moi, s.sau], np.r_[vw, vb, wn, bn])
    print(f"Dừng ở epoch {len(lich)}, validation {sao[-1]:.6f} / {val.Rating} sao")

    final = mo_hinh_chot("so_sao__lasso")
    van_ban = bang.Review.iloc[-1:]
    du_chot = final["model"].estimator_.predict(final["vec"].transform(van_ban))[0]
    sao_chot = np.clip(du_chot, 1, 5)
    khop("mô hình chốt", sao_chot, final.predict(van_ban)[0])
    print("Lasso chốt:", sao_chot)

    doc = TaiLieu("Dự đoán số sao với Lasso Regression")
    doc.muc("Mô tả dữ liệu đầu vào")
    doc.doan("Task 3 (Dự đoán số sao) ước lượng `Rating` từ nội dung `Review`. Sáu đánh giá ngắn được chọn theo chỉ số dòng trong tập train của `reviews_clean` để có đủ mức 1–5 sao, có từ lặp và có câu vừa khen vừa chê. Mỗi dòng có ba cột TF-IDF và bốn cột khen chê.")
    doc.bang("Đánh giá nguyên văn và chỉ số dòng sau tiền xử lý", "ss-dl", ["Mã", "Dòng", "`Review`", "Sao"],
             [[f"D{i+1}", j, train.Review.iloc[i], int(y[i])] for i, j in enumerate(dong)], "1,2,11,1", "lrlr")
    tien_xu_ly(doc, d, chot, p, so_train, "ss")
    doc.doan("**Chuẩn hóa nhãn.** Trừ trung bình và chia cho độ lệch chuẩn của sáu nhãn train để learning rate không phụ thuộc thang sao.")
    doc.ct(rf"\bar y=\frac{{{'+'.join(str(int(t)) for t in y)}}}{{{m}}}={tex(tb)},\qquad "
           rf"s_y=\sqrt{{\frac{{\sum_i(y_i-\bar y)^2}}{{m}}}}=\sqrt{{\frac{{{tex(sum((y-tb)**2))}}}{{{m}}}}}={tex(sd)}",
           rf"y'_i=\frac{{y_i-\bar y}}{{s_y}},\quad y'_1=\frac{{{int(y[0])}-{tex(tb)}}}{{{tex(sd)}}}={tex(z[0])},\quad y'={vec(z)}")

    doc.muc("Bước 1: Khởi tạo")
    doc.doan("Khởi tạo bảy trọng số, bias và các vận tốc bằng 0. Mỗi epoch xáo trộn sáu dòng với bộ sinh số ngẫu nhiên khởi tạo từ `random_state = 42`, rồi chia thành hai mini-batch.")
    doc.ct(rf"w=v_w={vec(np.zeros(7),0)},\qquad b=v_b=0")
    for k, l in enumerate(lich[:2], 1):
        if k == 2:
            doc.muc("Kết quả trung gian của epoch 2")
        for j, s in enumerate(l.nhom, 1):
            if k == 1 and j == 1:
                doc.muc("Bước 2: Tính giá trị dự đoán")
                doc.ct(r"\hat y'_i=\sum_{j=1}^7 x_{ij}w_j+b")
            elif k == 1:
                doc.muc("Lặp Bước 2 đến Bước 5 cho mini-batch thứ hai")
            doc.doan(f"**Epoch {k}, mini-batch {j}: {ma(s.i)}.**")
            t = s.t
            if k == 1:
                ii = s.i[0]
                if np.any(s.h[:-1]):
                    doc.ct(rf"x_{{{ii+1}}}w={tong_tich(X[ii],s.h[:-1])}={tex(X[ii]@s.h[:-1])}")
                doc.ct(rf"\hat y'_{{{ii+1}}}={tex(X[ii]@s.h[:-1])}+{tex(s.h[-1],ngoac=True)}={tex(t.du[0])}",
                       rf"\hat y'={vec(t.du)},\qquad y'={vec(z[s.i])}")
                if j == 1:
                    doc.muc("Bước 3: Tính sai số và hàm mất mát")
                    doc.doan("Mỗi mini-batch B có N dòng. Sai số e dùng để tính đạo hàm ngay trong batch. Mã nguồn tính MSE và hàm mục tiêu J trên toàn bộ m dòng sau mỗi epoch.")
                    doc.ct(r"e_i=\hat y'_i-y'_i,\qquad MSE=\frac{1}{m}\sum_i e_i^2,\qquad J=\frac{MSE}{2}+\alpha\sum_j|w_j|",
                           rf"Loss=MSE+\lambda\sum_j|w_j|,\quad \lambda=2\alpha={tex(2*alpha,6)},\quad J=\frac{{1}}{{2}}Loss")
                    doc.doan("Nhân Loss của tài liệu với 1/2 giữ nguyên điểm cực tiểu và triệt tiêu hệ số 2 khi lấy đạo hàm phần bình phương.")
                doc.ct(rf"e=\hat y'-y'={vec(t.e)}")
                if j == 1:
                    doc.muc("Bước 4: Tính đạo hàm của một nửa MSE")
                    doc.ct(r"dw=\frac{X_B^Te}{N},\qquad db=\frac{1}{N}\sum_{i\in B}e_i")
                jj = 2 if j == 1 else 1
                doc.ct(rf"dw_{{{jj+1}}}=\frac{{{tong_tich(X[s.i,jj],t.e)}}}{{{len(s.i)}}}={tex(s.g[jj])},\qquad "
                       rf"db=\frac{{{'+'.join(tex(e,ngoac=True) for e in t.e)}}}{{{len(s.i)}}}={tex(s.g[-1])}")
                if j == 1:
                    doc.muc("Bước 5: Cập nhật tham số và áp dụng Soft-thresholding")
                    doc.ct(r"v_w\leftarrow\mu v_w-\eta\,dw,\quad u=w+v_w,\quad "
                           r"v_b\leftarrow\mu v_b-\eta\,db,\quad b\leftarrow b+v_b",
                           r"w_j\leftarrow\mathrm{sign}(u_j)\max(|u_j|-\eta\alpha;\,0)")
                    doc.doan("Vận tốc v giữ quán tính của bước trước. Với trọng số khác 0, đạo hàm phần L1 là α nhân dấu của trọng số. Mã nguồn xử lý L1 sau bước Momentum: đưa hệ số tạm có trị tuyệt đối không vượt ngưỡng về 0, giữ nguyên vận tốc và không phạt bias.")
                    doc.ct(rf"\eta\alpha={tex(eta,1)}\cdot {tex(alpha,6)}=10^{{-7}}")
                doc.ct(rf"v_1={tex(mu,1)}\cdot {tex(s.v[0],ngoac=True)}-{tex(eta,1)}\cdot {tex(s.g[0],ngoac=True)}={tex(s.moi[0])},\quad u_1={tex(s.h[0])}+{tex(s.moi[0],ngoac=True)}={tex(s.tam[0])}",
                       rf"w_1={tex(np.sign(s.tam[0]),0)}\cdot\max({tex(abs(s.tam[0]),8)}-10^{{-7}};\,0)={tex(s.sau[0],8)}",
                       rf"v_b={tex(mu,1)}\cdot {tex(s.v[-1],ngoac=True)}-{tex(eta,1)}\cdot {tex(s.g[-1],ngoac=True)}={tex(s.moi[-1])},\qquad "
                       rf"b={tex(s.h[-1])}+{tex(s.moi[-1],ngoac=True)}={tex(s.sau[-1])}")
            else:
                doc.bang("Dự đoán và sai số trước cập nhật", f"ss-du{j}", ["Mã", "Nhãn chuẩn hóa", "Dự đoán", "Sai số"],
                         [[f"D{i+1}", so(z[i]), so(d), so(e)] for i, d, e in zip(s.i, t.du, t.e)], "2,5,4,4", "lrrr")
            doc.bang(f"Cập nhật ở epoch {k}, mini-batch {j}", f"ss-cap{k}{j}",
                     ["Hệ số", "Cũ", "Đạo hàm", "$v$ cũ", "$v$ mới", "Tạm", "Sau"],
                     [[ten, *map(so, row)] for ten, row in zip([f"$w_{i}$" for i in range(1,8)] + ["$b$"],
                      zip(s.h, s.g, s.v, s.moi, s.tam, s.sau))], "1.5,2,2,2.2,2.2,2,2.2", "lrrrrrr")
        if k == 1:
            doc.muc("Bước 6: Tính loss sau mỗi epoch và xét điều kiện dừng")
            doc.doan("Nếu J nhỏ hơn mốc tốt nhất trừ `tol`, cập nhật mốc tốt nhất và đặt lại bộ đếm. Nếu không, tăng bộ đếm lên một. Lịch constant giữ nguyên η và dừng khi bộ đếm đạt `n_iter_no_change`.")
        t = l.t
        doc.ct(rf"e={vec(t.e)},\qquad MSE=\frac{{{tex(sum(t.e**2))}}}{{{m}}}={tex(t.mse)}",
               rf"J=\frac{{{tex(t.mse)}}}{{2}}+{tex(alpha,6)}\cdot {tex(t.l1)}={tex(t.J,6)}")
        if k == 1:
            doc.doan(f"Epoch 1: $J = {tex(t.J,6)} < +\\infty$, bộ đếm = {l.cho}.")
        else:
            dau = "<" if l.t.J < l.moc else r"\ge"
            doc.ct(rf"J_2={tex(t.J,6)} {dau} {tex(lich[0].t.J,6)}-{tex(tol)}={tex(l.moc,6)}")

    doc.muc("Kết quả trung gian đến khi dừng")
    doc.bang("Hàm mất mát trên toàn bộ mẫu train", "ss-lich", ["Epoch", "MSE", "J", "Tốt nhất cũ − `tol`", "Đếm"],
             [[l.epoch, so(l.t.mse,6), so(l.t.J,6), so(l.moc,6) if l.epoch > 1 else "+∞", l.cho] for l in lich],
             "2,3,3,5,2", "rrrrr")
    doc.doan(f"Dừng ở epoch {len(lich)} (bộ đếm = {cho}). Không tách holdout và không xảy ra phân kỳ. Mô hình dùng trọng số cuối, quy đổi về đơn vị sao:")
    doc.ct(rf"w={vec(h[:-1])},\quad b={tex(h[-1])}",
           rf"w^*=s_yw={vec(w)},\quad b^*=s_y b+\bar y={tex(b)}")

    doc.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
    doc.doan(f"Dòng validation {val.name}: “{val.Review}” Nhãn thật là {val.Rating} sao. Dùng từ vựng, idf và thang đo của tập train ở phần tiền xử lý (dòng Val):")
    doc.ct(rf"tf={vec(d.tf[-1],0)},\quad x_{{1:3}}=\frac{{{vec(d.u[-1])}}}{{{tex(d.norm[-1])}}}={vec(x[:3])}",
           rf"x_{{4:7}}={vec(x[3:])}",
           rf"xw^*={tong_tich(x,w)}={tex(x@w)}",
           rf"\hat y=xw^*+b^*={tex(x@w)}+{tex(b)}={tex(du[-1])}",
           rf"\hat y_{{\text{{sao}}}}=\min(5;\,\max(1;\,{tex(du[-1])}))={tex(sao[-1])}")
    doc.doan(f"Mô hình nhỏ dự đoán {so(sao[-1])} sao, lệch {so(abs(sao[-1]-val.Rating))} sao.",
             f"Trên cùng dòng, mô hình đã chốt `so_sao__lasso` dự đoán {so(sao_chot)} sao sau khi cắt về [1; 5], lệch {so(abs(sao_chot-val.Rating))} sao.",
             "Đối chiếu với `TextFeatures`, `LassoRegressionGD` và `ClipRegressor` trong mã nguồn cho kết quả trùng khớp về đặc trưng, chuẩn hóa nhãn, trọng số, bias, MSE và J từng epoch, số epoch và dự đoán trước và sau khi cắt.")
    doc.ghi("so_sao")
