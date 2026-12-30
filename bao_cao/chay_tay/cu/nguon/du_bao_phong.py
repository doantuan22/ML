"""Chạy tay Ridge trên sáu đêm train, đối chiếu src/train_ridge.py trước khi ghi Markdown."""
import json
import warnings
from types import SimpleNamespace

import numpy as np

from chung import GOC, TaiLieu, doc_bang, khop, mat, mo_hinh_chot, nguyen, so, tex, vec
from src.config import CAPACITY_QUANTILE, MARGIN_QUANTILE
from src.features import night_preprocessor
from src.revenue import can_accept
from src.train_ridge import ConvergenceWarning, RidgeRegressionGD


def ten(k):
    return f"du_bao_phong_k{k}__ridge"


meta = {k: json.loads((GOC / "models/final" / f"{ten(k)}.json").read_text(encoding="utf8"))
        for k in (7, 14, 30)}
p = meta[7]["params"]
eta, mu, alpha, tol = (p[c] for c in ("learning_rate", "momentum", "alpha", "tol"))
assert p["shuffle"] and p["fit_intercept"] and not p["early_stopping"] and p["lr_schedule"] == "constant"
seed, size = 42, 3
dem = doc_bang("nightly")
mau = dem[dem.split == "train"].sample(6, random_state=seed).sort_index()
chot = mo_hinh_chot(ten(7))
for i in dem.index[dem.split == "val"]:
    val = dem.loc[[i]]
    dong = val.iloc[0]
    C, bien = meta[7]["capacity"][dong.hotel], meta[7]["margin"]
    bao = chot.predict(val)[0]
    trong = C - bao
    nhan = max(0, int(np.floor(trong - bien)))
    if nhan:
        break
else:
    raise ValueError("Không tìm được đêm còn nhận thêm đơn")
cot = ["otb_7", "log_otb", "month_August"]


def so_lieu(df):
    a = df.otb_7.to_numpy(float)
    return np.column_stack((a, np.log1p(a)))


A = so_lieu(mau)
trung, lech = A.mean(axis=0), A.std(axis=0)


def bien_doi(df):
    return np.column_stack(((so_lieu(df) - trung) / lech, df.month.eq("August").to_numpy(float)))


X, xv = bien_doi(mau), bien_doi(val)
m, n = X.shape
y = mau.occupied_rooms.to_numpy(float)
yb, sy = y.mean(), y.std()
z = (y - yb) / sy


def danh_gia(i, w, b):
    du = X[i] @ w + b
    e = du - z[i]
    mse = np.mean(e ** 2)
    return du, e, mse, (mse + alpha * (w @ w)) / 2


def chay():
    rng = np.random.default_rng(p["random_state"])
    w = vw = np.zeros(n)
    b = vb = doi = 0
    tot = np.inf
    for epoch in range(1, p["epochs"] + 1):
        thu_tu = rng.permutation(m)
        nhom = []
        for i in np.split(thu_tu, m // size):
            du, e, mse, J = danh_gia(i, w, b)
            dw, db = X[i].T @ e / len(i) + alpha * w, e.mean()
            uw, ub = mu * vw - eta * dw, mu * vb - eta * db
            nhom.append(SimpleNamespace(i=i, du=du, e=e, mse=mse, J=J, dw=dw, db=db,
                                        w=w, b=b, vw=vw, vb=vb, uw=uw, ub=ub))
            w, b, vw, vb = w + uw, b + ub, uw, ub
        du, e, mse, J = danh_gia(slice(None), w, b)
        cu = tot
        if J < cu - tol:
            tot, doi = J, 0
        else:
            doi += 1
        yield SimpleNamespace(t=epoch, order=thu_tu, nhom=nhom, w=w, b=b, du=du, e=e,
                              mse=mse, J=J, cu=cu, tot=tot, doi=doi)
        if doi >= p["n_iter_no_change"]:
            break


lich = list(chay())
mot, hai, cuoi = lich[0], lich[1], lich[-1]
coef, bias = cuoi.w * sy, cuoi.b * sy + yb
du = xv[0] @ coef + bias
he_so = dict(zip(chot[0].get_feature_names_out(), chot[-1].coef_))

# Đối chiếu cả tiền xử lý, ba lần chạy và quyết định nhận đơn.
prep = night_preprocessor(7).fit(mau)
chi_so = [list(prep.get_feature_names_out()).index(c) for c in cot]
for df, x in ((mau, X), (val, xv)):
    khop("X " + df.split.iloc[0], x, prep.transform(df)[:, chi_so])
for gioi_han in (1, 2, p["epochs"]):
    h = lich[:gioi_han]
    r = h[-1]
    model = RidgeRegressionGD(**dict(p, batch_size=size, epochs=gioi_han))
    with warnings.catch_warnings():
        if gioi_han <= 2:
            warnings.filterwarnings("ignore", message="Chạy hết .*", category=ConvergenceWarning)
        model.fit(X, y)
    print(f"epochs={gioi_han}, dừng ở epoch {r.t}")
    khop("n_iter_", r.t, model.n_iter_)
    khop("loss_train", [a.mse for a in h], model.history_["loss_train"])
    khop("objective", [a.J for a in h], model.history_["objective"])
    khop("coef_", r.w * sy, model.coef_)
    khop("intercept_", r.b * sy + yb, model.intercept_)
    khop("predict", (xv @ r.w + r.b) * sy + yb, model.predict(xv))
khop("dự báo theo hệ số đã đổi", du, model.predict(xv)[0])
khop("can_accept", (trong, nhan), can_accept(bao, C, bien))


def day(a):
    return "; ".join(so(x) for x in a)


def cong(a, d=4):
    return "+".join(tex(x, d, ngoac=True) for x in a)


def nhan_cong(a, b):
    def viet(x):
        return tex(x, 0 if x in (0, 1) else 4, ngoac=True)
    return "+".join(rf"{viet(u)}\cdot {viet(v)}" for u, v in zip(a, b))


def binh(a):
    return "+".join(tex(x, ngoac=True) + "^2" for x in a)


tl = TaiLieu("Dự báo số phòng có khách với Ridge Regression")
tl.muc("Mô tả dữ liệu đầu vào")
tl.doan(f"Bài toán dự báo số phòng có khách (`occupied_rooms`, $y$) trước đêm lưu trú 7 ngày bằng Ridge Regression. Dữ liệu chạy tay gồm {m} đêm thật rút từ tập train của bảng `nightly` (`random_state = {seed}`), giữ 3 đặc trưng tiêu biểu: số phòng đang giữ `otb_7` ($a$, hệ số chốt {so(he_so[cot[0]])}), `log_otb` ($L$, {so(he_so[cot[1]])}) và biến chỉ thị tháng 8 `month_August` ($x_3$, {so(he_so[cot[2]])}).")
tl.bang("Các đêm train theo chỉ số gốc", "ct-r-du-lieu",
        ["$i$", "Dòng", "Khách sạn", "Đêm", "`otb_7`", "$y$"],
        [[i, j, a.hotel, a.night.strftime("%d/%m/%Y"), int(a.otb_7), int(a.occupied_rooms)]
         for i, (j, a) in enumerate(mau.iterrows())], "1,2,4,4,2.5,1.5", "rrllrr")
tl.doan(f"**Tham số** (chốt → chạy tay): `learning_rate` $\\eta={so(eta,2)}$, `momentum` $\\mu={so(mu,1)}$, `alpha` $\\alpha={so(alpha,2)}$, `batch_size`: {p['batch_size']} → {size}, `epochs = {nguyen(p['epochs'])}`, `random_state = {p['random_state']}`, `tol = {so(tol,6)}`, `n_iter_no_change = {p['n_iter_no_change']}`, `early_stopping = {p['early_stopping']}`.")

tl.muc("Tiền xử lý")
tl.ct(rf"L=\ln(1+a)=\ln(1+{int(A[0,0])})={tex(A[0,1])},\qquad x_3={int(X[0,2])}",
      r"\mu_u=\frac{\sum_i u_i}{m},\quad \sigma_u=\sqrt{\frac{\sum_i(u_i-\mu_u)^2}{m}},\quad z(u_i)=\frac{u_i-\mu_u}{\sigma_u}")
for j, u in enumerate(("a", "L")):
    tl.ct(rf"\mu_{u}=\frac{{{cong(A[:,j], 4 if j else 0)}}}{{{m}}}={tex(trung[j])},\quad "
          rf"\sigma_{u}=\sqrt{{\frac{{{tex(np.sum((A[:,j]-trung[j])**2))}}}{{{m}}}}}={tex(lech[j])},\quad "
          rf"x_{j+1}=\frac{{{tex(A[0,j])}-{tex(trung[j])}}}{{{tex(lech[j])}}}={tex(X[0,j])}")
tl.ct(rf"\bar y=\frac{{{cong(y,0)}}}{{{m}}}={tex(yb,0)},\quad "
      rf"\sigma_y=\sqrt{{\frac{{{tex(np.sum((y-yb)**2))}}}{{{m}}}}}={tex(sy)},\quad "
      rf"y'_0=\frac{{y_0-\bar y}}{{\sigma_y}}=\frac{{{int(y[0])}-{tex(yb)}}}{{{tex(sy)}}}={tex(z[0])}")
tl.bang("Đầu vào sau biến đổi và nhãn chuẩn hóa", "ct-r-x",
        ["$i$", "$L$", "$x_1$", "$x_2$", "$x_3$", "$y'$"],
        [[i, so(A[i,1]), so(x[0]), so(x[1]), int(x[2]), so(z[i])] for i, x in enumerate(X)], can="rrrrrr")

tl.muc("Bước 1: Khởi tạo tham số")
tl.ct(rf"w=v_w={vec(np.zeros(n),0)},\quad b=v_b=0,\quad \eta={tex(eta,2)},\quad \alpha={tex(alpha,2)}")
tl.doan(f"Hoán vị epoch 1 (`default_rng({p['random_state']})`): ${vec(mot.order,0)}$, chia thành 2 mini-batch cỡ {size}.")

for k, a in enumerate(mot.nhom, 1):
    if k == 1:
        tl.muc("Bước 2: Tính giá trị dự đoán")
        tl.ct(r"p=X_Bw+b,\qquad p_i=x_{i1}w_1+x_{i2}w_2+x_{i3}w_3+b")
    else:
        tl.muc("Lặp bước 2 đến 5 cho nhóm thứ hai")
    tl.ct(rf"B_{k}={vec(a.i,0)},\qquad y'_B={vec(z[a.i])}",
          rf"p={mat(X[a.i])}{mat(a.w[:,None])}+{tex(a.b,ngoac=True)}={mat(a.du[:,None])}")
    if k == 1:
        tl.muc("Bước 3: Tính sai số, MSE và hàm mục tiêu")
        tl.ct(r"e=p-y'_B,\quad MSE=\frac{1}{q}\sum_{i\in B}e_i^2,\quad "
              r"J=\frac{1}{2}MSE+\frac{\alpha}{2}\sum_{j=1}^3 w_j^2")
    tl.ct(rf"e={vec(a.du)}-{vec(z[a.i])}={vec(a.e)}",
          rf"MSE=\frac{{{binh(a.e)}}}{{{size}}}={tex(a.mse)},\quad "
          rf"J=\frac{{{tex(a.mse)}}}{{2}}+\frac{{{tex(alpha,2)}}}{{2}}({binh(a.w)})={tex(a.J,6)}")
    if k == 1:
        tl.muc("Bước 4: Tính đạo hàm")
        tl.ct(r"g=\frac{X_B^Te}{q},\quad dw=g+\alpha w,\qquad db=\frac{\sum_{i\in B}e_i}{q}")
    for j in range(n):
        tl.ct(rf"g_{j+1}=\frac{{{nhan_cong(X[a.i,j],a.e)}}}{{{size}}}={tex(X[a.i,j]@a.e/size,6)},\quad "
              rf"dw_{j+1}={tex(X[a.i,j]@a.e/size,6)}+{tex(alpha,2)}\cdot "
              rf"{tex(a.w[j],6 if k==2 else 0,True)}={tex(a.dw[j])}")
    tl.ct(rf"db=\frac{{{cong(a.e)}}}{{{size}}}={tex(a.db)}")
    if k == 1:
        tl.muc("Bước 5: Cập nhật tham số với Momentum")
        tl.ct(r"v'_w=\mu v_w-\eta\,dw,\quad w'=w+v'_w,\qquad v'_b=\mu v_b-\eta\,db,\quad b'=b+v'_b")
    tl.ct(rf"v'_w={tex(mu,1)}\cdot {vec(a.vw)}-{tex(eta,2)}\cdot {vec(a.dw)}={vec(a.uw,6)}",
          rf"v'_b={tex(mu,1)}\cdot {tex(a.vb,ngoac=True)}-{tex(eta,2)}\cdot {tex(a.db,ngoac=True)}={tex(a.ub,6)},\quad "
          rf"b'={tex(a.b,6)}+{tex(a.ub,6,True)}={tex(a.b+a.ub,6)}",
          rf"w'={vec(a.w)}+{vec(a.uw)}={vec(a.w+a.uw)}")

tl.muc("Bước 6: Tính loss sau mỗi epoch và xét điều kiện dừng")
tl.ct(rf"p_0={nhan_cong(X[0],mot.w)}+{tex(mot.b,ngoac=True)}={tex(mot.du[0])}")
tl.bang("Sai số cuối epoch 1 theo thứ tự ban đầu", "ct-r-e",
        ["$i$", "$p_i$", "$y'_i$", "$e_i$", "$e_i^2$"],
        [[i, so(mot.du[i]), so(z[i]), so(e), so(e**2)] for i,e in enumerate(mot.e)], can="rrrrr")
tl.ct(rf"MSE_1=\frac{{{cong(mot.e**2)}}}{{{m}}}={tex(mot.mse)},\quad "
      rf"J_1=\frac{{{tex(mot.mse)}}}{{2}}+\frac{{{tex(alpha,2)}}}{{2}}({binh(mot.w)})={tex(mot.J,6)}",
      rf"J_t<J_{{\min}}-\mathrm{{tol}},\qquad {tex(mot.J,6)}<+\infty-{tex(tol,6)}")
tl.doan(f"Epoch 1 cải thiện ($J_{{\\min}}={so(mot.tot,6)}$, bộ đếm = 0; dừng khi bộ đếm đạt {p['n_iter_no_change']}).")

tl.muc("Kết quả trung gian")
tl.doan(f"Epoch 2 xáo trộn thành ${vec(hai.order,0)}$:")
hang = [("Chỉ số dòng $i$", lambda a: "; ".join(map(str,a.i))),
        ("$y'_B$", lambda a: day(z[a.i])), ("$p$", lambda a: day(a.du)), ("$e$", lambda a: day(a.e)),
        ("MSE", lambda a: so(a.mse)), ("$J$", lambda a: so(a.J,6)),
        ("$dw$", lambda a: day(a.dw)), ("$db$", lambda a: so(a.db)),
        ("$v'_w$", lambda a: day(a.uw)), ("$v'_b$", lambda a: so(a.ub,6)),
        ("$w'$", lambda a: day(a.w+a.uw)), ("$b'$", lambda a: so(a.b+a.ub,6))]
tl.bang("Hai lần cập nhật trong epoch 2", "ct-r-hai", ["Đại lượng", "Nhóm 1", "Nhóm 2"],
        [[label, *[f(a) for a in hai.nhom]] for label,f in hang], "3,6.5,6.5")
tl.ct(rf"MSE_2=\frac{{{tex(hai.e@hai.e)}}}{{{m}}}={tex(hai.mse)},\quad "
      rf"J_2={tex(hai.J,6)}<{tex(hai.cu,6)}-{tex(tol,6)}")
moc = {1, 2, 5, 10, 20, 50, 100, 200, 500, *range(cuoi.t-cuoi.doi, cuoi.t+1)}
tl.bang("Các mốc cuối epoch trên sáu đêm train", "ct-r-lich",
        ["Epoch", "MSE", "$J$", "$w_1$", "$w_2$", "$w_3$", "$b$", "Đếm"],
        [[r.t, so(r.mse,6), so(r.J,8), *map(so,r.w), so(r.b), r.doi] for r in lich if r.t in moc],
        "1.5,2.3,2.8,2,2,2,2,1.5", "rrrrrrrr")
tl.doan(f"Dừng ở epoch {cuoi.t}: $J={so(cuoi.J,10)} \\ge {tex(cuoi.cu,10)}-{tex(tol,6)}={tex(cuoi.cu-tol,10)}$ (bộ đếm = {cuoi.doi}). Quy đổi về đơn vị phòng:")
tl.ct(r"\hat y=\sigma_y(Xw+b)+\bar y=Xc+d,\quad c=\sigma_y w,\quad d=\sigma_y b+\bar y",
      rf"c={tex(sy)}\cdot {vec(cuoi.w,6)}={vec(coef)},\quad d={tex(sy)}\cdot {tex(cuoi.b,6,True)}+{tex(yb)}={tex(bias)}")

tl.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
tl.doan(f"Mô hình chuẩn hóa các đặc trưng đầu vào bằng trung bình và độ lệch chuẩn của tập train, tính tổ hợp tuyến tính $\\hat y = x\\cdot c + d$ để ra số phòng dự báo, rồi trừ vào sức chứa $C$ và biên an toàn $s$ để quyết định số đơn có thể nhận thêm. Minh họa trên dòng {dong.name} ({dong.hotel}, {dong.night:%d/%m/%Y}, `otb_7` = {int(dong.otb_7)}, thực tế = {int(dong.occupied_rooms)} phòng):")
tl.ct(rf"x_1=\frac{{{int(dong.otb_7)}-{tex(trung[0])}}}{{{tex(lech[0])}}}={tex(xv[0,0])},\quad "
      rf"x_2=\frac{{\ln(1+{int(dong.otb_7)})-{tex(trung[1])}}}{{{tex(lech[1])}}}={tex(xv[0,1])},\quad x_3={int(xv[0,2])}",
      rf"\hat y={nhan_cong(xv[0],coef)}+{tex(bias)}={cong(xv[0]*coef)}+{tex(bias)}={tex(du)}")
tl.doan(f"Mô hình nhỏ dự báo {'thừa' if du > dong.occupied_rooms else 'thiếu'} {so(abs(du-dong.occupied_rooms))} phòng. Với dự báo mô hình chốt $\\hat y_{{\\text{{chốt}}}}={so(bao)}$, sức chứa $C={int(C)}$ ($P_{{{so(CAPACITY_QUANTILE*100,0)}}}$), biên $s={so(bien)}$ ($P_{{{so(MARGIN_QUANTILE*100,0)}}}$):")
tl.ct(rf"F=C-\hat y_{{\text{{chốt}}}}={tex(C,0)}-{tex(bao)}={tex(trong)},\qquad "
      rf"N=\max(0,\lfloor F-s\rfloor)=\max(0,\lfloor {tex(trong)}-{tex(bien)}\rfloor)={nhan}")
tl.bang("Cấu hình và biên an toàn của ba mô hình đã chốt", "ct-r-moc",
        ["$k$", "Mốc `otb`", "Cột hủy kỳ vọng", r"$\alpha$", "$C$ City", "$C$ Resort", "Biên"],
        [[k, "; ".join(map(str,(k,k+7,k+14))), f"`exp_cancel_{k}`", so(info["params"]["alpha"],2),
          int(info["capacity"]["City Hotel"]), int(info["capacity"]["Resort Hotel"]), so(info["margin"])]
         for k,info in meta.items()], "1,3,4,1.5,1.8,2,2.2", "rllrrrr")
tl.doan("Toàn bộ đặc trưng, MSE, $J$, trọng số, dự báo và số đơn nhận thêm khớp `RidgeRegressionGD`.")
tl.ghi("du_bao_phong")
