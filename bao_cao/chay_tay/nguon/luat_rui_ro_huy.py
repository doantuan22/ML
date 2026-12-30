"""Chạy tay Decision Tree (cây luật rủi ro hủy) trên 10 đơn thật của tập train, theo đúng src/train_decision_tree.py.
Chạy: python bao_cao/chay_tay/nguon/luat_rui_ro_huy.py"""
import numpy as np
import pandas as pd

from chung import TaiLieu, doc_bang, khop, mo_hinh_chot, nguyen, so, tex

from src.actions import action_for
from src.config import HIGH_RISK_PRECISION, LOW_RISK_CANCEL_RATE
from src.features import booking_X
from src.train_decision_tree import DecisionTree

HAT_GIONG, MOI_LOP, SAU, LA_MIN = 75, 5, 2, 2
COT = ["lead_time", "total_of_special_requests", "country_PRT", "market_segment_Online TA"]
KH = ["x_1", "x_2", "x_3", "x_4"]

# ---------------------------------------------------------------- dữ liệu
don = doc_bang("bookings")
train, val = don[don.split == "train"], don[don.split == "val"]
mau = pd.concat([train[train.is_canceled == c].sample(MOI_LOP, random_state=HAT_GIONG) for c in (0, 1)]).sort_index()
chot = mo_hinh_chot("luat_rui_ro_huy__decision_tree")
prep = chot.named_steps["prep"]
ten_cot = list(prep.get_feature_names_out())
vi_tri = [ten_cot.index(c) for c in COT]


def bien_doi(df):
    """Bước tiền xử lý của mô hình chốt (One-hot học trên toàn tập train), giữ lại 4 cột."""
    A = prep.transform(booking_X(df, True))
    return np.asarray(A.todense() if hasattr(A, "todense") else A, float)[:, vi_tri]


X, y = bien_doi(mau), mau.is_canceled.to_numpy()
N = len(y)


# ---------------------------------------------------------------- tính tay
def dem(ds):
    return [sum(1 for i in ds if y[i] == c) for c in (0, 1)]


def gini(d):
    return 1 - sum((v / sum(d)) ** 2 for v in d)


def cac_nguong(ds, j):
    """Bước 2 cho một thuộc tính: mọi ngưỡng hợp lệ và Gain của nó."""
    ds = sorted(ds, key=lambda i: X[i, j])
    kq = []
    for k in range(LA_MIN - 1, len(ds) - LA_MIN):              # mỗi nhánh có ít nhất LA_MIN đơn
        a, b = X[ds[k], j], X[ds[k + 1], j]
        if a == b:
            continue
        trai, phai = dem(ds[:k + 1]), dem(ds[k + 1:])
        g = gini(dem(ds)) - sum(trai) / len(ds) * gini(trai) - sum(phai) / len(ds) * gini(phai)
        kq.append({"j": j, "a": a, "b": b, "t": (a + b) / 2, "trai": trai, "phai": phai, "gain": g})
    return kq


nut = [{"ds": list(range(N)), "sau": 0}]
cho = [0]
while cho:                                                     # cùng thứ tự với src: nhánh trái xét trước
    k = cho.pop()
    n = nut[k]
    n["dem"], n["gini"] = dem(n["ds"]), gini(dem(n["ds"]))
    n["thu"], n["chon"] = [], None
    if n["gini"] <= 1e-12:
        n["dung"] = "Gini = 0, nút đã thuần khiết"
        continue
    if n["sau"] >= SAU:
        n["dung"] = f"đã ở độ sâu {SAU} = `max_depth`"
        continue
    assert len(n["ds"]) >= 2 * LA_MIN, "mẫu này không minh họa điều kiện dừng do quá ít đơn"
    for j in range(len(COT)):
        n["thu"] += cac_nguong(n["ds"], j)
    for u in n["thu"]:
        if u["gain"] > (n["chon"]["gain"] if n["chon"] else 0) + 1e-12:
            n["chon"] = u
    c = n["chon"]
    n["con"] = (len(nut), len(nut) + 1)
    nut += [{"ds": [i for i in n["ds"] if (X[i, c["j"]] <= c["t"]) == trai], "sau": n["sau"] + 1, "cha": k}
            for trai in (True, False)]
    cho += [n["con"][1], n["con"][0]]

# ---------------------------------------------------------------- đối chiếu với src
cay = DecisionTree(criterion="gini", max_depth=SAU, min_samples_split=2, min_samples_leaf=LA_MIN).fit(X, y)
print("Đối chiếu với src/train_decision_tree.py:")
khop("số nút", len(nut), cay.node_count_)
khop("số đơn từng lớp ở mỗi nút", [n["dem"] for n in nut], cay.value_)
khop("Gini mỗi nút", [n["gini"] for n in nut], cay.impurity_)
khop("cột chia", [n["chon"]["j"] if n["chon"] else -1 for n in nut], cay.feature_)
khop("ngưỡng chia", [n["chon"]["t"] if n["chon"] else np.nan for n in nut], cay.threshold_)
trong = [k for k, n in enumerate(nut) if n["chon"]]
la = [k for k, n in enumerate(nut) if not n["chon"]]
dong_gop = np.zeros(len(COT))
for k in trong:
    dong_gop[nut[k]["chon"]["j"]] += len(nut[k]["ds"]) / N * nut[k]["chon"]["gain"]
khop("độ quan trọng", dong_gop / dong_gop.sum(), cay.feature_importances_)


def di(x):
    k, duong = 0, []
    while nut[k]["chon"]:
        c = nut[k]["chon"]
        trai = x[c["j"]] <= c["t"]
        duong.append((k, c, trai))
        k = nut[k]["con"][0 if trai else 1]
    return k, duong


khop("lá của 10 đơn", [di(x)[0] for x in X], cay.apply(X))
moi = val[(val.lead_time > nut[0]["chon"]["t"])].sample(1, random_state=HAT_GIONG)
x_moi = bien_doi(moi)[0]
la_moi, duong_moi = di(x_moi)
khop("lá của đơn mới", la_moi, cay.apply(x_moi[None])[0])
khop("xác suất của đơn mới", np.array(nut[la_moi]["dem"]) / sum(nut[la_moi]["dem"]), cay.predict_proba(x_moi[None])[0])

# ---------------------------------------------------------------- viết
T = TaiLieu("Xây dựng luật rủi ro hủy với Decision Tree")
D = [f"D{i + 1}" for i in range(N)]


def ten(j):
    return f"`{COT[j]}`"


def nguong(j, t):
    return f"${KH[j]} \\le {tex(t, 1)}$"


def ds_don(ds):
    return ", ".join(D[i] for i in ds)


def ct_gini(ky, d):
    n = sum(d)
    return (rf"Gini({ky}) = 1 - \left(\frac{{{d[0]}}}{{{n}}}\right)^2 - \left(\frac{{{d[1]}}}{{{n}}}\right)^2 = {tex(gini(d))}")


def ct_gain(ky, n, u):
    m, a, b = len(n["ds"]), sum(u["trai"]), sum(u["phai"])
    return (rf"GG({ky};\ {KH[u['j']]} \le {tex(u['t'], 1)}) = {tex(n['gini'])} - \frac{{{a}}}{{{m}}} \times {tex(gini(u['trai']))}"
            rf" - \frac{{{b}}}{{{m}}} \times {tex(gini(u['phai']))} = {tex(u['gain'])}")


def bang_thu(k, ma):
    n = nut[k]
    dong = []
    for u in n["thu"]:
        d = "**" if u is n["chon"] else ""
        dong.append([ten(u["j"]), f"{d}{so(u['a'], 0)} và {so(u['b'], 0)}{d}", f"{d}{so(u['t'], 1)}{d}",
                     f"{u['trai'][0]} / {u['trai'][1]}", so(gini(u["trai"])), f"{u['phai'][0]} / {u['phai'][1]}",
                     so(gini(u["phai"])), f"{d}{so(u['gain'])}{d}"])
    T.bang(f"Mọi ngưỡng hợp lệ tại nút {k}", ma, ["Thuộc tính", "Hai giá trị liền kề", "Ngưỡng $t$", "Trái: 0 / 1",
           "Gini trái", "Phải: 0 / 1", "Gini phải", "$GG$"], dong, rong="4.6,2.2,1.6,1.5,1.4,1.5,1.4,1.6", can="lcrcrcrr")


T.muc("Mô tả dữ liệu đầu vào")
T.doan(f"""Bài toán xây dựng cây luật phân loại đơn đặt phòng bị hủy (`is_canceled`: 1 là hủy, 0 là không hủy) và gắn hành động ứng phó cho từng lá. Dữ liệu chạy tay gồm {N} đơn thật rút từ tập train của `bookings_clean` ({MOI_LOP} không hủy, {MOI_LOP} hủy, `random_state = {HAT_GIONG}`), qua One-hot Encoding và giữ 4 đặc trưng quan trọng nhất: `lead_time` ($x_1$), `total_of_special_requests` ($x_2$), `country_PRT` ($x_3$), `market_segment_Online TA` ($x_4$).""")
T.ct(r"x_3 = \begin{cases} 1 & \text{nếu quốc gia là PRT} \\ 0 & \text{nếu khác} \end{cases} \qquad "
     r"x_4 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}")
T.bang(f"{N} đơn train và bốn đặc trưng sau tiền xử lý", "ct-dt-du-lieu",
       ["Đơn", "Dòng", "Quốc gia", "Phân khúc", "$x_1$", "$x_2$", "$x_3$", "$x_4$", "$y$"],
       [[D[i], mau.index[i], mau.country.iloc[i], mau.market_segment.iloc[i], *(so(v, 0) for v in X[i]), y[i]] for i in range(N)],
       rong="1.0,1.6,1.6,2.4,1.3,1.1,1.0,1.0,0.8", can="lrllrrrrr")
T.doan(f"""**Tham số** (mô hình chốt → chạy tay): `criterion = gini`, `class_weight = None`, `min_samples_split = 2`; `max_depth`: 6 → {SAU}; `min_samples_leaf`: 200 → {LA_MIN}. Các phép tính dùng số chưa làm tròn, hiển thị 4 chữ số thập phân.""")

T.muc("Bước 1: Tính độ hỗn loạn Gini của nút gốc")
T.ct(r"Gini(S) = 1 - \sum_{c} p_c^2, \qquad p_c = \frac{\text{số đơn nhãn } c \text{ trong } S}{|S|}")
T.doan(f"Nút gốc (nút 0) có {N} đơn ({nut[0]['dem'][0]} không hủy, {nut[0]['dem'][1]} hủy):")
T.ct(ct_gini("S_0", nut[0]["dem"]))

T.muc("Bước 2: Tính Gini Gain cho từng thuộc tính tại nút gốc")
T.ct(r"t = \frac{a + b}{2}, \qquad GG(S, A) = Gini(S) - \frac{|S_\text{trái}|}{|S|}\,Gini(S_\text{trái}) - \frac{|S_\text{phải}|}{|S|}\,Gini(S_\text{phải})")
g0 = nut[0]["chon"]
xep = sorted(range(N), key=lambda i: X[i, g0["j"]])
T.doan(f"""Xét {ten(g0['j'])} tăng dần: {', '.join(f'{D[i]} ({so(X[i, g0["j"]], 0)})' for i in xep)}. Với `min_samples_leaf = {LA_MIN}`, điểm cắt giữa {so(g0['a'], 0)} và {so(g0['b'], 0)} cho trái {sum(g0['trai'])} đơn ({g0['trai'][0]}/{g0['trai'][1]}), phải {sum(g0['phai'])} đơn ({g0['phai'][0]}/{g0['phai'][1]}):""")
T.ct(rf"t = \frac{{{tex(g0['a'], 0)} + {tex(g0['b'], 0)}}}{{2}} = {tex(g0['t'], 1)}",
     ct_gini(r"S_\text{trái}", g0["trai"]) + r", \qquad " + ct_gini(r"S_\text{phải}", g0["phai"]),
     ct_gain("S_0", nut[0], g0))
bang_thu(0, "ct-dt-nut0")

T.muc("Bước 3: Chọn phép chia tốt nhất và lặp lại cho nút con")
c1, c2 = nut[0]["con"]
T.doan(f"""Chọn {ten(g0['j'])} $\\le {so(g0['t'], 1)}$ ($GG = {so(g0['gain'])}$): nút {c1} ({ds_don(nut[c1]['ds'])}) và nút {c2} ({ds_don(nut[c2]['ds'])}).""")
for k in (c1, c2):
    n, c = nut[k], nut[k]["chon"]
    T.doan(f"**Nút {k}** ({n['dem'][0]} không hủy, {n['dem'][1]} hủy):")
    T.ct(ct_gini(f"S_{k}", n["dem"]))
    bang_thu(k, f"ct-dt-nut{k}")
    T.doan(f"Chọn {ten(c['j'])} $\\le {so(c['t'], 1)}$ → nút {n['con'][0]} ({ds_don(nut[n['con'][0]]['ds'])}) và nút {n['con'][1]} ({ds_don(nut[n['con'][1]]['ds'])}):")
    T.ct(ct_gain(f"S_{k}", n, c))
T.doan("Điều kiện dừng (lá): " + "; ".join(f"nút {k}: {nut[k]['dung']}" for k in la) + ".")

T.muc("Kết quả trung gian: cây thu được")
dk = {0: "Gốc"}
for k in trong:
    c = nut[k]["chon"]
    dau = "" if k == 0 else dk[k] + "; "
    dk[nut[k]["con"][0]] = f"{dau}${KH[c['j']]} \\le {tex(c['t'], 1)}$"
    dk[nut[k]["con"][1]] = f"{dau}${KH[c['j']]} > {tex(c['t'], 1)}$"
T.bang("Các nút của cây chạy tay", "ct-dt-cay", ["Nút", "Điều kiện từ gốc", "Đơn", "0 / 1", "Gini", "$GG$"],
       [[k, dk[k], ds_don(n["ds"]) if k else "Cả 10 đơn", f"{n['dem'][0]} / {n['dem'][1]}", so(n["gini"]),
         so(n["chon"]["gain"]) if n["chon"] else "Lá"] for k, n in enumerate(nut)], rong="1,5,4.4,1.8,1.5,1.8", can="cllcrr")
T.doan("**Độ quan trọng thuộc tính:**")
T.ct(r"I_j = \sum_{S \text{ chia theo } j} \frac{|S|}{N}\,GG(S), \qquad \tilde{I}_j = \frac{I_j}{\sum_k I_k}")
T.ct(r", \qquad ".join(
    rf"I_{{{j + 1}}} = " + " + ".join(rf"\frac{{{len(nut[k]['ds'])}}}{{{N}}} \times {tex(nut[k]['chon']['gain'])}" for k in trong if nut[k]["chon"]["j"] == j)
    + rf" = {tex(dong_gop[j])}" for j in range(len(COT)) if dong_gop[j] > 0))
T.ct(r",\qquad ".join(rf"\tilde{{I}}_{{{j + 1}}} = \frac{{{tex(dong_gop[j])}}}{{{tex(dong_gop.sum())}}} = {tex(dong_gop[j] / dong_gop.sum())}"
                      for j in range(len(COT)) if dong_gop[j] > 0))

T.muc("Bước 4: Dự đoán tại lá và gắn hành động")
T.ct(r"P(y = 1 \mid \text{lá}) = \frac{\text{số đơn hủy trong lá}}{\text{số đơn trong lá}}")
T.doan(rf"Mức rủi ro: Cao ($\ge {so(HIGH_RISK_PRECISION * 100, 0)}\%$), Thấp ($\le {so(LOW_RISK_CANCEL_RATE * 100, 0)}\%$), còn lại Trung bình.")
hang, ket = [], {}
for k in la:
    g = mau.iloc[nut[k]["ds"]]
    tk = {"cancel_rate": nut[k]["dem"][1] / len(g), "share_no_deposit": float((g.deposit_type == "No Deposit").mean()),
          "share_group": float((g.customer_type.isin(["Group", "Transient-Party"]) | g.market_segment.eq("Groups")).mean())}
    muc = "Cao" if tk["cancel_rate"] >= HIGH_RISK_PRECISION else "Thấp" if tk["cancel_rate"] <= LOW_RISK_CANCEL_RATE else "Trung bình"
    ket[k] = (tk, muc, action_for(tk), int(nut[k]["dem"][1] > nut[k]["dem"][0]))
    hang.append([k, rf"$\frac{{{nut[k]['dem'][1]}}}{{{len(g)}}} = {tex(tk['cancel_rate'])}$", ket[k][3], so(tk["share_group"], 2),
                 so(tk["share_no_deposit"], 2), muc, ket[k][2]])
khop("nhãn tại lá", [ket[k][3] for k in la], cay.leaf_proba()[la].argmax(axis=1))
T.bang("Tỷ lệ hủy, mức rủi ro và hành động của bốn lá", "ct-dt-la", ["Lá", "Tỷ lệ hủy", "Nhãn", "Nhóm", "Không cọc", "Rủi ro", "Hành động"],
       hang, rong="0.9,2.7,1.1,1.6,1.8,2.0,5.4", can="ccccccl")

T.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
r = moi.iloc[0]
duong_txt = "; ".join(f"Nút {k}: ${KH[c['j']]} = {tex(x_moi[c['j']], 0)} {'\\le' if trai else '>'} {tex(c['t'], 1)}$ → nút {nut[k]['con'][0 if trai else 1]}"
                      for k, c, trai in duong_moi)
tk, muc, viec, nhan = ket[la_moi]
T.doan(f"""Mô hình đưa đơn mới đi từ nút gốc theo từng điều kiện rẽ nhánh cho tới khi rơi vào một lá; tỷ lệ hủy tại lá đó quyết định nhãn dự đoán, mức rủi ro và hành động đề xuất (mỗi đường đi từ gốc đến lá là một luật dễ đọc). Minh họa trên đơn validation dòng {moi.index[0]} (`lead_time` = {so(r.lead_time, 0)}, yêu cầu = {so(r.total_of_special_requests, 0)}, `country` = {r.country}, `market_segment` = {r.market_segment}), $x = [{';\\; '.join(tex(v, 0) for v in x_moi)}]$: {duong_txt}.""")
T.doan(f"""Kết quả tại lá {la_moi}: $P(y=1) = {so(tk['cancel_rate'])}$, nhãn dự đoán = {nhan}, rủi ro {muc}, hành động “{viec}” (nhãn thật: {r.is_canceled}). Mọi kết quả khớp với `src/train_decision_tree.py` (mô hình chốt học trên {nguyen(len(train))} đơn, 96 đặc trưng).""")
T.ghi("luat_rui_ro_huy")
