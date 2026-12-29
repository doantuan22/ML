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
tl.doan(f"Trước đêm lưu trú 7 ngày, khách sạn cần dự báo số phòng sẽ có khách trong đêm đó "
        f"($y$, cột `occupied_rooms`). Nhóm rút ngẫu nhiên {m} dòng không hoàn lại từ tập train "
        f"của bảng `nightly` đã tiền xử lý (`random_state = {seed}`), rồi sắp theo chỉ số dòng. "
        "Hạt giống này cho mẫu có cả hai khách sạn, có đêm trong và ngoài tháng 8. "
        "Cột `otb_7` đếm số phòng đang được giữ cho đêm đó tại thời điểm dự báo.")
tl.bang("Các đêm train theo chỉ số gốc", "ct-r-du-lieu",
        ["$i$", "Dòng", "Khách sạn", "Đêm", "`otb_7`", "$y$"],
        [[i, j, a.hotel, a.night.strftime("%d/%m/%Y"), int(a.otb_7), int(a.occupied_rooms)]
         for i, (j, a) in enumerate(mau.iterrows())], "1,2,4,4,2.5,1.5", "rrllrr")
tl.doan(f"Trong {len(he_so)} đặc trưng của mô hình đã chốt, nhóm giữ hai cột số có hệ số lớn nhất "
        f"về trị tuyệt đối (`otb_7`: {so(he_so[cot[0]])}; `log_otb`: {so(he_so[cot[1]])}) và cột "
        f"One-hot có hệ số lớn nhất về trị tuyệt đối (`month_August`: {so(he_so[cot[2]])}). "
        "Nhóm học lại các hệ số trên mẫu nhỏ.")
tham_so = [
    ("learning_rate", so(eta, 2), "Giữ cố định qua các epoch"),
    ("momentum", so(mu, 1), "Giữ một phần bước trước"),
    ("alpha", so(alpha, 2), "Độ mạnh Regularization L2"),
    ("batch_size", p["batch_size"], "Chia thành hai nhóm"),
    ("epochs", nguyen(p["epochs"]), "Số epoch tối đa"),
    ("random_state", p["random_state"], "Xáo trộn mỗi epoch"),
    ("tol", so(tol, 6), "Ngưỡng cải thiện"),
    ("n_iter_no_change", p["n_iter_no_change"], "Số epoch chờ"),
    ("early_stopping", p["early_stopping"], "Không tách tập giữ lại")]
tl.bang("Tham số của mô hình đã chốt và của bản chạy tay", "ct-r-tham-so",
        ["Tham số", "Mô hình đã chốt", "Chạy tay", "Ghi chú"],
        [[f"`{k}`", v, size if k == "batch_size" else v, note] for k, v, note in tham_so], "4.5,3,2.5,6")
tl.doan("Các phép tính dùng số chưa làm tròn. Kết quả hiển thị 4 chữ số thập phân, hoặc 6 khi cần "
        "phân biệt các số gần nhau. Nếu tính lại từ số đã làm tròn, chữ số cuối có thể lệch 1 đơn vị.")

tl.muc("Tiền xử lý")
tl.doan("Đặt $a$ là `otb_7`. Cột `log_otb` dùng logarit tự nhiên để thu hẹp khoảng cách giữa các "
        "giá trị lớn. Cộng 1 để tính được cả khi chưa có phòng nào được giữ. One-hot Encoding cho "
        "$x_3=1$ nếu đêm thuộc tháng 8, bằng 0 nếu khác. Với dòng đầu:")
tl.ct(rf"L=\ln(1+a)=\ln(1+{int(A[0,0])})={tex(A[0,1])},\qquad x_3={int(X[0,2])}")
tl.doan(f"StandardScaler tính riêng cho từng cột số $u$ trên $m={m}$ đêm train. "
        "Hai cột sau chuẩn hóa là $x_1=z(a)$ và $x_2=z(L)$. Cột One-hot giữ nguyên.")
tl.ct(r"\mu_u=\frac{\sum_i u_i}{m},\quad \sigma_u=\sqrt{\frac{\sum_i(u_i-\mu_u)^2}{m}},"
      r"\quad z(u_i)=\frac{u_i-\mu_u}{\sigma_u}")
for j, u in enumerate(("a", "L")):
    tl.ct(rf"\mu_{u}=\frac{{{cong(A[:,j], 4 if j else 0)}}}{{{m}}}={tex(trung[j])}",
          rf"\sigma_{u}=\sqrt{{\frac{{{tex(np.sum((A[:,j]-trung[j])**2))}}}{{{m}}}}}={tex(lech[j])},"
          rf"\quad x_{j+1}=\frac{{{tex(A[0,j])}-{tex(trung[j])}}}{{{tex(lech[j])}}}={tex(X[0,j])}")
tl.doan("Ridge chuẩn hóa cả nhãn để learning rate không phụ thuộc vào đơn vị phòng. "
        "Với trung bình và độ lệch chuẩn cũng tính trên sáu đêm, nhãn đầu tiên trở thành:")
tl.ct(rf"\bar y=\frac{{{cong(y,0)}}}{{{m}}}={tex(yb,0)},\quad "
      rf"\sigma_y=\sqrt{{\frac{{{tex(np.sum((y-yb)**2))}}}{{{m}}}}}={tex(sy)}",
      rf"y'_0=\frac{{y_0-\bar y}}{{\sigma_y}}=\frac{{{int(y[0])}-{tex(yb)}}}{{{tex(sy)}}}={tex(z[0])}")
tl.bang("Đầu vào sau biến đổi và nhãn chuẩn hóa", "ct-r-x",
        ["$i$", "$L$", "$x_1$", "$x_2$", "$x_3$", "$y'$"],
        [[i, so(A[i,1]), so(x[0]), so(x[1]), int(x[2]), so(z[i])] for i, x in enumerate(X)], can="rrrrrr")

tl.muc("Bước 1: Khởi tạo tham số")
tl.doan("Ba đặc trưng cần ba trọng số. Hệ số chặn $b$ (`fit_intercept = True`) và các vận tốc của Momentum bắt đầu "
        "từ 0. Vì vậy dự báo ban đầu trên thang phòng chính là trung bình của sáu nhãn.")
tl.ct(rf"w=v_w={vec(np.zeros(n),0)},\quad b=v_b=0,\quad \eta={tex(eta,2)},\quad \alpha={tex(alpha,2)}")
tl.doan(f"Mã nguồn mở rộng Gradient Descent bằng cách xáo trộn mỗi epoch, dùng Mini-batch Gradient Descent "
        f"và Momentum. Khởi tạo `np.random.default_rng({p['random_state']})` một lần, rồi gọi "
        f"`permutation({m})` ở đầu mỗi epoch. Epoch 1 cho thứ tự ${vec(mot.order,0)}$. "
        f"Chạy bước 2 đến 5 trên {size} dòng đầu, rồi dùng ngay tham số mới cho {size} dòng sau.")

for k, a in enumerate(mot.nhom, 1):
    if k == 1:
        tl.muc("Bước 2: Tính giá trị dự đoán")
        tl.doan("Mỗi hàng của $X_B$ là một đêm trong nhóm $B$. Nhân từng đặc trưng với trọng số "
                "tương ứng, cộng lại rồi cộng hệ số chặn. Ký hiệu $p$ là dự báo trên thang chuẩn hóa.")
        tl.ct(r"p=X_Bw+b,\qquad p_i=x_{i1}w_1+x_{i2}w_2+x_{i3}w_3+b")
    else:
        tl.muc("Lặp bước 2 đến 5 cho nhóm thứ hai")
        tl.doan("**Bước 2.** Trọng số đã khác 0 nên các đêm có thể nhận dự báo khác nhau.")
    tl.ct(rf"B_{k}={vec(a.i,0)},\qquad y'_B={vec(z[a.i])}",
          rf"p={mat(X[a.i])}{mat(a.w[:,None])}+{tex(a.b,ngoac=True)}={mat(a.du[:,None])}")
    if k == 1:
        tl.muc("Bước 3: Tính sai số, MSE và hàm mục tiêu")
        tl.doan("Sai số dương nghĩa là dự báo cao hơn thực tế. Với $q$ đêm trong nhóm, MSE lấy "
                "trung bình bình phương sai số để các sai số trái dấu không triệt tiêu nhau. "
                "Ridge cộng thêm Regularization L2 để hạn chế trọng số lớn.")
        tl.ct(r"e=p-y'_B,\quad MSE=\frac{1}{q}\sum_{i\in B}e_i^2,\quad "
              r"J=\frac{1}{2}MSE+\frac{\alpha}{2}\sum_{j=1}^3 w_j^2")
        tl.doan(r"Với $\lambda=\alpha$, $J$ bằng một nửa Loss trong tài liệu buổi 6. "
                "Nhân cả hàm với 1/2 giữ nguyên điểm cực tiểu và triệt tiêu hệ số 2 khi lấy đạo hàm. "
                r"Ở đây $\eta$ là learning rate, còn $\alpha$ là độ mạnh Regularization.")
    else:
        tl.doan("**Bước 3.** Lần này phần L2 cũng khác 0.")
    tl.ct(rf"e={vec(a.du)}-{vec(z[a.i])}",
          rf"e={vec(a.e)}",
          rf"MSE=\frac{{{binh(a.e)}}}{{{size}}}={tex(a.mse)}",
          rf"J=\frac{{{tex(a.mse)}}}{{2}}+\frac{{{tex(alpha,2)}}}{{2}}({binh(a.w)})={tex(a.J,6)}")
    if k == 1:
        tl.muc("Bước 4: Tính đạo hàm")
        tl.doan(r"Mỗi $dw_j$ lấy trung bình tích của đặc trưng thứ $j$ với sai số, rồi cộng "
                r"đạo hàm $\alpha w_j$ của phần L2. Hệ số chặn tác động như nhau lên mọi đêm "
                "và không chịu Regularization nên $db$ chỉ là sai số trung bình.")
        tl.ct(r"g=\frac{X_B^Te}{q},\quad dw=g+\alpha w,\qquad db=\frac{\sum_{i\in B}e_i}{q}")
    else:
        tl.doan(r"**Bước 4.** Dùng trọng số cuối nhóm thứ nhất trong số hạng $\alpha w$.")
    for j in range(n):
        tl.ct(rf"g_{j+1}=\frac{{{nhan_cong(X[a.i,j],a.e)}}}{{{size}}}",
              rf"dw_{j+1}={tex(X[a.i,j]@a.e/size,6)}+{tex(alpha,2)}\cdot "
              rf"{tex(a.w[j],6 if k==2 else 0,True)}={tex(a.dw[j])}")
    tl.ct(rf"db=\frac{{{cong(a.e)}}}{{{size}}}={tex(a.db)}")
    if k == 1:
        tl.muc("Bước 5: Cập nhật tham số với Momentum")
        tl.doan(rf"Momentum giữ lại phần $\mu={tex(mu,1)}$ của vận tốc cũ rồi trừ gradient nhân "
                r"với learning rate. Khi $\mu=0$, ta thu được đúng bước cập nhật trong tài liệu buổi 4.")
        tl.ct(r"v'_w=\mu v_w-\eta\,dw,\quad w'=w+v'_w,\qquad v'_b=\mu v_b-\eta\,db,\quad b'=b+v'_b")
    else:
        tl.doan("**Bước 5.** Vận tốc từ nhóm thứ nhất tiếp tục góp vào lần cập nhật này.")
    tl.ct(rf"v'_w={tex(mu,1)}\cdot {vec(a.vw)}-{tex(eta,2)}\cdot {vec(a.dw)}",
          rf"v'_w={vec(a.uw,6)}",
          rf"v'_b={tex(mu,1)}\cdot {tex(a.vb,ngoac=True)}"
          rf"-{tex(eta,2)}\cdot {tex(a.db,ngoac=True)}={tex(a.ub,6)}",
          rf"w'={vec(a.w)}+{vec(a.uw)}", rf"w'={vec(a.w+a.uw)}",
          rf"b'={tex(a.b,6)}+{tex(a.ub,6,True)}={tex(a.b+a.ub,6)}")

tl.muc("Bước 6: Tính loss sau mỗi epoch và xét điều kiện dừng")
tl.doan("Sau cả hai lần cập nhật, nhóm dự báo lại toàn bộ mẫu bằng cùng một bộ hệ số. "
        "Không lấy trung bình hai MSE của hai nhóm vì chúng dùng hai bộ hệ số khác nhau.")
tl.ct(rf"p_0={nhan_cong(X[0],mot.w)}+{tex(mot.b,ngoac=True)}={tex(mot.du[0])}")
tl.bang("Sai số cuối epoch 1 theo thứ tự ban đầu", "ct-r-e",
        ["$i$", "$p_i$", "$y'_i$", "$e_i$", "$e_i^2$"],
        [[i, so(mot.du[i]), so(z[i]), so(e), so(e**2)] for i,e in enumerate(mot.e)], can="rrrrr")
tl.ct(rf"MSE_1=\frac{{{cong(mot.e**2)}}}{{{m}}}={tex(mot.mse)}",
      rf"J_1=\frac{{{tex(mot.mse)}}}{{2}}+\frac{{{tex(alpha,2)}}}{{2}}({binh(mot.w)})={tex(mot.J,6)}")
tl.doan("Mã nguồn ghi MSE vào `loss_train`, nhưng khi `early_stopping = False` lại so sánh "
        "$J$ với giá trị tốt nhất đã ghi nhận. Nếu bất đẳng thức sau đúng, thay giá trị tốt nhất "
        f"bằng $J_t$ và đặt bộ đếm về 0. Nếu sai, tăng bộ đếm lên 1. Dừng khi bộ đếm đạt "
        f"{p['n_iter_no_change']} hoặc hết số epoch cho phép.")
tl.ct(rf"J_t<J_{{\min}}-\mathrm{{tol}},\qquad {tex(mot.J,6)}<+\infty-{tex(tol,6)}")
tl.doan(f"Epoch 1 thỏa điều kiện cải thiện nên giá trị tốt nhất là {so(mot.tot,6)} và bộ đếm bằng 0.")

tl.muc("Kết quả trung gian")
tl.doan(f"Epoch 2 xáo trộn thành ${vec(hai.order,0)}$. Hai nhóm tiếp tục dùng trọng số và vận tốc "
        "từ lần cập nhật liền trước. Các bộ ba dự báo và sai số theo thứ tự dòng trong nhóm; "
        "các bộ ba liên quan đến trọng số theo thứ tự đặc trưng.")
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
tl.doan(f"Ở epoch {cuoi.t}, $J$ bằng {so(cuoi.J,10)}, không thấp hơn ngưỡng "
        f"${tex(cuoi.cu,10)}-{tex(tol,6)}={tex(cuoi.cu-tol,10)}$. Bộ đếm đạt {cuoi.doi} nên dừng. "
        "Vì `early_stopping = False` và quá trình học không phân kỳ, mã nguồn dùng hệ số của epoch cuối.")
tl.doan("Để trả dự báo về đơn vị phòng, nhân với độ lệch chuẩn của nhãn rồi cộng trung bình. "
        "Các đặc trưng đầu vào vẫn dùng thang đo ở bước tiền xử lý.")
tl.ct(r"\hat y=\sigma_y(Xw+b)+\bar y=Xc+d,\quad c=\sigma_y w,\quad d=\sigma_y b+\bar y",
      rf"c={tex(sy)}\cdot {vec(cuoi.w,6)}={vec(coef)}",
      rf"d={tex(sy)}\cdot {tex(cuoi.b,6,True)}+{tex(yb)}={tex(bias)}")
tl.doan("Mô hình lưu $c$ vào `coef_` và $d$ vào `intercept_`.")

tl.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
tl.doan(f"Nhóm chọn dòng đầu tiên trong tập validation mà mô hình đã chốt cho phép nhận thêm ít nhất "
        f"một đơn: dòng {dong.name}, {dong.hotel}, đêm "
        f"{dong.night:%d/%m/%Y}. Trước đó 7 ngày có {int(dong.otb_7)} phòng đang được giữ. "
        "Dùng lại trung bình và độ lệch chuẩn của sáu đêm train:")
tl.ct(rf"x_1=\frac{{{int(dong.otb_7)}-{tex(trung[0])}}}{{{tex(lech[0])}}}={tex(xv[0,0])},\quad "
      rf"x_2=\frac{{\ln(1+{int(dong.otb_7)})-{tex(trung[1])}}}{{{tex(lech[1])}}}={tex(xv[0,1])},\quad x_3={int(xv[0,2])}",
      rf"\hat y={nhan_cong(xv[0],coef)}+{tex(bias)}",
      rf"\hat y={cong(xv[0]*coef)}+{tex(bias)}={tex(du)}")
tl.doan(f"Thực tế có {int(dong.occupied_rooms)} phòng có khách. Mô hình nhỏ dự báo "
        f"{'thừa' if du > dong.occupied_rooms else 'thiếu'} {so(abs(du-dong.occupied_rooms))} phòng.",
        f"Để quyết định nhận thêm đơn cho chính đêm này, nhóm dùng dự báo {so(bao)} phòng của "
        "mô hình đã chốt ở mốc 7 ngày. Biên an toàn được tính từ sai số của mô hình đó nên không "
        "áp dụng cho dự báo của mẫu nhỏ. Sức chứa $C$ là phân vị "
        f"{so(CAPACITY_QUANTILE*100,0)}% của số phòng có khách trên tập train theo từng khách sạn. "
        f"Biên $s$ là phân vị {so(MARGIN_QUANTILE*100,0)}% của phần thiếu trên các đêm validation "
        "mà mô hình dự báo thấp hơn thực tế.")
tl.ct(rf"F=C-\hat y_{{\text{{chốt}}}}={tex(C,0)}-{tex(bao)}={tex(trong)}",
      rf"N=\max(0,\lfloor F-s\rfloor)=\max(0,\lfloor {tex(trong)}-{tex(bien)}\rfloor)={nhan}")
tl.doan(f"Sau khi trừ biên còn {so(trong-bien)} phòng. Làm tròn xuống để chỉ nhận trọn phòng, "
        f"khách sạn có thể nhận thêm {nhan} đơn một phòng. Nếu phần còn lại âm, số đơn nhận thêm bằng 0.",
        "Ở mốc 14 và 30 ngày, Ridge vẫn chạy sáu bước trên. Với mốc $k$, ba cột số phòng đang "
        "được giữ lấy tại các mốc $k$, $k+7$, $k+14$ ngày trước đêm lưu trú. Cột số đơn hủy kỳ vọng "
        "lấy tại mốc $k$. Mỗi mô hình dùng các cột tương ứng để tính lại đặc trưng, học hệ số riêng "
        "và có biên an toàn riêng.")
tl.bang("Cấu hình và biên an toàn của ba mô hình đã chốt", "ct-r-moc",
        ["$k$", "Mốc `otb`", "Cột hủy kỳ vọng", r"$\alpha$", "$C$ City", "$C$ Resort", "Biên"],
        [[k, "; ".join(map(str,(k,k+7,k+14))), f"`exp_cancel_{k}`", so(info["params"]["alpha"],2),
          int(info["capacity"]["City Hotel"]), int(info["capacity"]["Resort Hotel"]), so(info["margin"])]
         for k,info in meta.items()], "1,3,4,1.5,1.8,2,2.2", "rllrrrr")
tl.doan("Nhóm đã đối chiếu với mã nguồn. Đặc trưng sau tiền xử lý và số đơn nhận thêm đều khớp. "
        "Khi giới hạn ở 1 epoch, 2 epoch và khi chạy đến lúc dừng, MSE và $J$ từng epoch, số epoch, "
        "hệ số, hệ số chặn và dự báo validation đều khớp với `RidgeRegressionGD`.")
tl.ghi("du_bao_phong")
