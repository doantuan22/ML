"""Chạy tay Random Forest (phân loại thời điểm hủy) trên 9 đơn thật của tập train, theo đúng src/train_random_forest.py.
Chạy: python bao_cao/chay_tay/nguon/thoi_diem_huy.py"""
import numpy as np
import pandas as pd

from chung import TaiLieu, doc_bang, khop, mo_hinh_chot, nguyen, so, tex, vec

from src.config import EARLY_DAYS, LATE_DAYS
from src.features import booking_X
from src.revenue import money_at_risk
from src.train_random_forest import RandomForest

HAT_MAU, HAT_RUNG = 0, 20          # hạt giống lấy mẫu và random_state của rừng (cách chọn ghi trong .md)
N_C, SAU, LA_MIN, SPLIT_MIN = 3, 3, 2, 2
MF = 0.33
LOP = ["Sat_ngay", "Som", "Vua"]                  # classes_ của mô hình, thứ tự abc
DEM = {"Sat_ngay": 2, "Som": 4, "Vua": 3}          # số đơn mỗi lớp trong mẫu chạy tay
COT = ["lead_time", "adr", "total_nights", "distribution_channel_TA/TO",
       "total_of_special_requests", "market_segment_Online TA", "total_guests"]
KH = [f"x_{j + 1}" for j in range(len(COT))]
TEN_NGAN = ["$x_1$ lead_time", "$x_2$ adr", "$x_3$ total_nights", "$x_4$ TA/TO",
            "$x_5$ yêu cầu", "$x_6$ Online TA", "$x_7$ total_guests"]

# ---------------------------------------------------------------- dữ liệu và mô hình chốt
don = doc_bang("bookings")
train, val = don[don.split == "train"], don[don.split == "val"]
mau = pd.concat([train[(train.is_canceled == 1) & (train.cancel_timing == c)].sample(n, random_state=HAT_MAU)
                 for c, n in DEM.items()]).sort_index()
N = len(mau)

chot = mo_hinh_chot("thoi_diem_huy__random_forest")
cc = chot.calibrated_classifiers_[0]
goc = cc.estimator
if hasattr(goc, "estimator"):
    goc = goc.estimator                                        # FrozenEstimator -> Pipeline
prep, rf_chot = goc.named_steps["prep"], goc.named_steps["model"]
ten_cot = list(prep.get_feature_names_out())
vi_tri = [ten_cot.index(c) for c in COT]


def bien_doi(df):
    """Bước tiền xử lý của mô hình chốt, giữ lại 7 cột theo đúng thứ tự COT."""
    A = prep.transform(booking_X(df, True))
    return np.asarray(A.todense() if hasattr(A, "todense") else A, float)[:, vi_tri]


X = bien_doi(mau)
y = mau.cancel_timing.to_numpy()
y_ma = np.array([LOP.index(v) for v in y])                    # nhãn số theo classes_ (abc)
assert list(goc.classes_) == LOP and list(cc.classes) == LOP and list(chot.classes_) == LOP


def so_gon(x, dmax=2):
    x = float(x)
    for d in range(dmax + 1):
        if abs(round(x, d) - x) < 1e-9:
            return so(x, d)
    return so(x, dmax)


def tex_gon(x, dmax=2):
    x = float(x)
    for d in range(dmax + 1):
        if abs(round(x, d) - x) < 1e-9:
            return tex(x, d)
    return tex(x, dmax)


# ---------------------------------------------------------------- tính tay: cây và rừng
def gini_w(counts):
    """Gini theo tổng trọng số: p_c = W_c / W."""
    W = float(np.sum(counts))
    if W <= 0:
        return 0.0
    p = np.asarray(counts, float) / W
    return float(1.0 - np.sum(p ** 2))


def dung_cay(Xb, yb, seed_tree):
    """Tự cài Bước 2 của DecisionTree cho một mẫu bootstrap, cùng rng và thứ tự duyệt của src."""
    m, d = Xb.shape
    lop, yi = np.unique(yb, return_inverse=True)
    assert list(lop) == [0, 1, 2], "mẫu bootstrap phải có đủ 3 lớp"
    K = len(lop)
    mc = np.bincount(yi, minlength=K)
    wc = m / (K * mc)
    sw = wc[yi]
    Yw = np.zeros((m, K))
    Yw[np.arange(m), yi] = sw
    k_try = max(1, int(MF * d))
    rng = np.random.default_rng(seed_tree)
    root_total = float(Yw.sum())
    nodes = []

    def them_nut(counts, n, depth, duong):
        nodes.append({"counts": np.asarray(counts, float).copy(), "n": int(n), "gini": gini_w(counts),
                      "depth": int(depth), "duong": list(duong), "feats": None, "cands": [],
                      "chon": None, "feature": -1, "threshold": np.nan, "gain": None,
                      "left": -1, "right": -1, "stop": None})
        return len(nodes) - 1

    root = them_nut(Yw.sum(axis=0), m, 0, [])
    stack = [(root, np.arange(m))]
    while stack:
        k, idx = stack.pop()
        nd = nodes[k]
        counts, imp, depth, n = nd["counts"], nd["gini"], nd["depth"], len(idx)
        if imp <= 1e-12:
            nd["stop"] = "Gini = 0, nút đã thuần khiết"
            continue
        if depth >= SAU:
            nd["stop"] = f"đã ở độ sâu {SAU} = `max_depth`"
            continue
        if n < SPLIT_MIN:
            nd["stop"] = f"{n} < `min_samples_split` = {SPLIT_MIN}"
            continue
        if n < 2 * LA_MIN:
            nd["stop"] = f"{n} < 2 × `min_samples_leaf` = {2 * LA_MIN}"
            continue
        feats = rng.choice(d, k_try, replace=False)
        nd["feats"] = [int(f) for f in feats]
        total = counts.sum()
        Yn = Yw[idx]
        best, best_gain = None, 0.0
        for f in feats:
            x = Xb[idx, f]
            order = np.argsort(x, kind="stable")
            xs = x[order]
            pos = np.arange(LA_MIN - 1, n - LA_MIN)
            pos = pos[xs[pos] < xs[pos + 1]]
            if len(pos) == 0:
                continue
            left = np.cumsum(Yn[order], axis=0)[pos]
            right = counts - left
            wl, wr = left.sum(axis=1), right.sum(axis=1)
            gl = np.array([gini_w(row) for row in left])
            gr = np.array([gini_w(row) for row in right])
            gains = imp - (wl * gl + wr * gr) / total
            dau = len(nd["cands"])
            for q_i, q in enumerate(pos):
                lo, hi = float(xs[q]), float(xs[q + 1])
                t = (lo + hi) / 2
                if not lo <= t < hi:
                    t = lo
                nd["cands"].append({"j": int(f), "a": lo, "b": hi, "t": float(t),
                                    "left": left[q_i].copy(), "right": right[q_i].copy(),
                                    "gl": float(gl[q_i]), "gr": float(gr[q_i]), "gain": float(gains[q_i])})
            j = int(np.argmax(gains))
            if float(gains[j]) > best_gain + 1e-12:
                best_gain = float(gains[j])
                best = nd["cands"][dau + j]
        if best is None:
            nd["stop"] = "không có phép chia làm giảm Gini" if nd["cands"] else "không có ngưỡng hợp lệ"
            continue
        nd["chon"] = best
        nd["feature"], nd["threshold"], nd["gain"] = best["j"], best["t"], best["gain"]
        go_left = Xb[idx, best["j"]] <= best["t"]
        con = []
        for ben, part in ((True, idx[go_left]), (False, idx[~go_left])):
            c = Yw[part].sum(axis=0)
            con.append((them_nut(c, len(part), depth + 1,
                                 nd["duong"] + [(best["j"], best["t"], ben)]), part))
        nd["left"], nd["right"] = con[0][0], con[1][0]
        stack.append(con[1])
        stack.append(con[0])
    for nd in nodes:
        nd["proba"] = nd["counts"] / nd["counts"].sum()
    return nodes, mc, wc, root_total


def do_quan_trong(nodes, root_total):
    imp = np.zeros(len(COT))
    for nd in nodes:
        if nd["feature"] != -1:
            imp[nd["feature"]] += nd["counts"].sum() / root_total * nd["gain"]
    return imp, (imp / imp.sum() if imp.sum() > 0 else imp)


def di_trong_cay(c, x):
    k, duong = 0, []
    while c["nodes"][k]["feature"] != -1:
        nd = c["nodes"][k]
        f, t = nd["feature"], nd["threshold"]
        trai = bool(x[f] <= t)
        duong.append((k, f, t, trai))
        k = nd["left"] if trai else nd["right"]
    return k, duong


def du_bao_rung(cay, x):
    la, xac, duong = [], [], []
    for c in cay:
        k, dd = di_trong_cay(c, x)
        la.append(k)
        xac.append(c["nodes"][k]["proba"])
        duong.append(dd)
    return np.mean(xac, axis=0), np.array(xac), la, duong


seeds = np.random.SeedSequence(HAT_RUNG).spawn(N_C)
cay = []
for b, seed in enumerate(seeds):
    rng = np.random.default_rng(seed)
    bidx = rng.integers(0, N, size=N)
    tree_seed = int(rng.integers(2 ** 31))
    nodes, mc, wc, root_total = dung_cay(X[bidx], y_ma[bidx], tree_seed)
    imp_raw, imp = do_quan_trong(nodes, root_total)
    cay.append({"so": b + 1, "bidx": bidx, "tree_seed": tree_seed, "nodes": nodes,
                "mc": mc, "wc": wc, "root_total": root_total, "imp_raw": imp_raw, "imp": imp})

# ---------------------------------------------------------------- đối chiếu với src
rf = RandomForest(n_estimators=N_C, max_features=MF, criterion="gini", max_depth=SAU,
                  min_samples_split=SPLIT_MIN, min_samples_leaf=LA_MIN, min_impurity_decrease=0.0,
                  class_weight="balanced", voting="soft", random_state=HAT_RUNG).fit(X, y_ma)
print("Đối chiếu với src/train_random_forest.py:")
khop("số cây", len(cay), len(rf.trees_))
bidx_src = []
for seed in np.random.SeedSequence(rf.random_state).spawn(rf.n_estimators):
    r = np.random.default_rng(seed)
    bidx_src.append(r.integers(0, N, size=N))
khop("chỉ số bootstrap từng cây", [c["bidx"] for c in cay], bidx_src)
khop("hạt giống từng cây", [c["tree_seed"] for c in cay], [st.random_state for st in rf.trees_])
for c, st in zip(cay, rf.trees_):
    b = c["so"]
    khop(f"cây {b} số nút", len(c["nodes"]), st.node_count_)
    khop(f"cây {b} đặc trưng chia", [nd["feature"] for nd in c["nodes"]], st.feature_)
    khop(f"cây {b} ngưỡng chia", [nd["threshold"] for nd in c["nodes"]], st.threshold_)
    khop(f"cây {b} phân bố trọng số các lớp ở nút", [nd["counts"] for nd in c["nodes"]], st.value_)
    khop(f"cây {b} Gini", [nd["gini"] for nd in c["nodes"]], st.impurity_)
    khop(f"cây {b} số đơn mỗi nút", [nd["n"] for nd in c["nodes"]], st.n_node_samples_)
    khop(f"cây {b} độ sâu nút", [nd["depth"] for nd in c["nodes"]], st.node_depth_)
    khop(f"cây {b} con trái", [nd["left"] for nd in c["nodes"]], st.children_left_)
    khop(f"cây {b} con phải", [nd["right"] for nd in c["nodes"]], st.children_right_)
khop("độ quan trọng thuộc tính", np.mean([c["imp"] for c in cay], axis=0), rf.feature_importances_)
khop("độ sâu rừng", max(max(nd["depth"] for nd in c["nodes"]) for c in cay), rf.get_depth())
khop("số lá rừng", sum(sum(1 for nd in c["nodes"] if nd["feature"] == -1) for c in cay), rf.get_n_leaves())
pp_train_tay = np.array([du_bao_rung(cay, x)[0] for x in X])
khop("xác suất rừng nhỏ trên 9 đơn train", pp_train_tay, rf.predict_proba(X))

# ---------------------------------------------------------------- đơn validation thật
vc = val[val.is_canceled == 1].sort_index()
Xvc = booking_X(vc, True)
raw_vc, cal_vc = goc.predict_proba(Xvc), chot.predict_proba(Xvc)
khac_nhan = np.flatnonzero(raw_vc.argmax(axis=1) != cal_vc.argmax(axis=1))
vi_tri_val = int(khac_nhan[0])
dong_val = vc.iloc[[vi_tri_val]]
idx_val = int(dong_val.index[0])
r_val = dong_val.iloc[0]
x_val = bien_doi(dong_val)[0]
pp_val, leaf_xac, la_rung, duong_rung = du_bao_rung(cay, x_val)
khop("lá của đơn validation trong từng cây",
     la_rung, [st.apply(x_val[None])[0] for st in rf.trees_])
khop("xác suất lá của đơn validation từng cây",
     leaf_xac, np.array([st.predict_proba(x_val[None])[0] for st in rf.trees_]))
khop("xác suất rừng nhỏ của đơn validation", pp_val, rf.predict_proba(x_val[None])[0])

x_val_df = booking_X(dong_val, True)
raw_chot = goc.predict_proba(x_val_df)[0]
khop("xác suất thô mô hình chốt trên đơn validation",
     raw_chot, rf_chot.predict_proba(prep.transform(x_val_df))[0])
a_c = np.array([cal.a_ for cal in cc.calibrators], float)
b_c = np.array([cal.b_ for cal in cc.calibrators], float)
eps = np.finfo(float).eps
p_clip = np.clip(raw_chot, eps, 1 - eps)
T_c = np.log(p_clip / (1 - p_clip))
q_c = 1.0 / (1.0 + np.exp(a_c * T_c + b_c))
cal_tay = q_c / q_c.sum()
cal_sk = chot.predict_proba(x_val_df)[0]
khop("xác suất hiệu chỉnh Sigmoid của mô hình chốt", cal_tay, cal_sk)
nhan_tho = LOP[int(raw_chot.argmax())]
nhan_hieu_chinh = LOP[int(cal_tay.argmax())]
nhan_chot = str(chot.predict(x_val_df)[0])
assert nhan_chot == nhan_tho, "CalibratedKeepLabel phải lấy nhãn từ xác suất thô"

m_xac = mo_hinh_chot("xac_suat_huy__random_forest")
assert list(m_xac.classes_) == [0, 1]
p_huy = float(m_xac.predict_proba(x_val_df)[0, 1])
p_sat = float(cal_tay[LOP.index("Sat_ngay")])
adr_val, dem_val = float(r_val.adr), float(r_val.total_nights)
deposit_val = str(r_val.deposit_type)
gia_tri_tay = adr_val * dem_val
tien_mat_tay = 0.0 if deposit_val == "Non Refund" else p_huy * p_sat * gia_tri_tay
gia_tri_src, ky_vong_src, mat_src = money_at_risk(p_huy, p_sat, adr_val, dem_val, deposit_val)
khop("doanh thu danh nghĩa", gia_tri_tay, float(np.ravel(gia_tri_src)[0]))
khop("tiền có thể mất", tien_mat_tay, float(np.ravel(mat_src)[0]))

# ---------------------------------------------------------------- viết tài liệu
T = TaiLieu("Phân loại thời điểm hủy với Random Forest")
D = [f"D{i + 1}" for i in range(N)]
m_dac_trung = max(1, int(MF * len(COT)))
m_chot = max(1, int(MF * len(ten_cot)))


def ten_feat(j):
    return TEN_NGAN[j]


def ds_feats(feats):
    return " và ".join(ten_feat(j) for j in feats)


def ds_trong_so(W):
    return " / ".join(so_gon(W[i], 2) for i in range(3))


def ds_don(vi_tri_b):
    return [f"D{int(i) + 1}" for i in vi_tri_b]


def dem_xuat_hien(bidx):
    dem = {}
    for i in bidx:
        dem[int(i)] = dem.get(int(i), 0) + 1
    return ", ".join(f"D{i + 1}×{n}" if n > 1 else f"D{i + 1}" for i, n in sorted(dem.items()))


def bang_ung_vien(c, k):
    nd = c["nodes"][k]
    dong = []
    for u in nd["cands"]:
        dam = "**" if u is nd["chon"] else ""
        dong.append([ten_feat(u["j"]), f"{dam}{so_gon(u['a'], 3)} và {so_gon(u['b'], 3)}{dam}",
                     f"{dam}{so_gon(u['t'], 3)}{dam}", ds_trong_so(u["left"]), so(u["gl"]),
                     ds_trong_so(u["right"]), so(u["gr"]), f"{dam}{so(u['gain'])}{dam}"])
    T.bang(f"Cây {c['so']}, nút {k}: mọi ngưỡng hợp lệ", f"rf-cay{c['so']}-nut{k}",
           ["Thuộc tính", "Hai giá trị liền kề", "$t$", "Trái: Sat / Som / Vua", "$Gini_\\text{trái}$",
            "Phải: Sat / Som / Vua", "$Gini_\\text{phải}$", "$GG$"], dong,
           rong="2.9,1.9,1.7,2.4,1.3,2.4,1.3,1.4", can="lcrcrcrr")


def cau_cung_gain(c, k):
    nd = c["nodes"][k]
    if nd["chon"] is None:
        return ""
    khac = [u for u in nd["cands"] if u is not nd["chon"] and abs(u["gain"] - nd["chon"]["gain"]) <= 1e-12]
    if not khac:
        return ""
    ds = ", ".join(rf"${KH[u['j']]} \le {tex_gon(u['t'], 3)}$" for u in khac)
    return (f" Ứng viên {ds} có cùng $GG$ lớn nhất; mã nguồn chỉ cập nhật phép chia khi Gain lớn hơn hẳn "
            f"1e-12 nên giữ ứng viên được xét trước (trong cùng một thuộc tính, `np.argmax` lấy ngưỡng đứng trước).")


def ct_gini(ky, counts):
    W = float(np.sum(counts))
    terms = " - ".join(rf"\left(\frac{{{tex_gon(counts[i], 2)}}}{{{tex_gon(W, 2)}}}\right)^2" for i in range(3))
    return rf"Gini({ky}) = 1 - {terms} = {tex(gini_w(counts))}"


def ct_gain(ky, nd, u):
    WL, WR, W = float(np.sum(u["left"])), float(np.sum(u["right"])), float(np.sum(nd["counts"]))
    return (rf"GG({ky};\ {KH[u['j']]} \le {tex_gon(u['t'], 3)}) = {tex(nd['gini'])} - "
            rf"\frac{{{tex_gon(WL, 2)}}}{{{tex_gon(W, 2)}}} \times {tex(u['gl'])} - "
            rf"\frac{{{tex_gon(WR, 2)}}}{{{tex_gon(W, 2)}}} \times {tex(u['gr'])} = {tex(u['gain'])}")


def dieu_kien(nd):
    if not nd["duong"]:
        return "Gốc"
    return "; ".join(rf"${KH[f]} {'\\le' if trai else '>'} {tex_gon(t, 3)}$" for f, t, trai in nd["duong"])


def cot_ket_qua(nd):
    if nd["chon"] is None:
        return "Lá: " + nd["stop"]
    return rf"${KH[nd['feature']]} \le {tex_gon(nd['threshold'], 3)}$ (GG {so(nd['gain'])})"


def ten_nut(c, k):
    return f"nút {k} của cây {c['so']}"


# #### Mô tả dữ liệu đầu vào
T.muc("Mô tả dữ liệu đầu vào")
T.doan(f"""Bài toán phân loại một đơn đã hủy (`is_canceled = 1`) sẽ hủy ở thời điểm nào: `Sat_ngay` (sát ngày), `Vua` (vừa)
hay `Som` (sớm). Dữ liệu chạy tay là {N} đơn thật lấy từ tập train của bảng đã tiền xử lý `bookings_clean`: rút ngẫu nhiên
{DEM['Sat_ngay']} đơn `Sat_ngay`, {DEM['Som']} đơn `Som`, {DEM['Vua']} đơn `Vua` (`random_state = {HAT_MAU}`).
Hạt giống lấy mẫu {HAT_MAU} và `random_state` {HAT_RUNG} của rừng được chọn bằng cách duyệt `HAT_MAU` từ 0, với mỗi giá trị
duyệt `random_state` từ 0, lấy cặp đầu tiên thỏa: mỗi mẫu bootstrap có đủ 3 lớp, mỗi cây có ít nhất 2 nút chia, cả 7
đặc trưng đều được rút ở ít nhất một nút, và cây sâu nhất đạt `max_depth` = {SAU}.""")
T.doan(f"""Nhãn `cancel_timing` do `src/labels.py` tạo từ `cancel_gap` = số ngày từ ngày hủy đến ngày đến dự kiến. Với đơn
`is_canceled = 1`, đặt $gap = \\text{{ngày đến}} - \\text{{ngày hủy}}$ (ngày); trường hợp `reservation_status` là `No-Show`
được xếp `Sat_ngay`:""")
T.ct(r"y = \begin{cases} \text{Sát ngày} & \text{nếu } gap \le 7 \text{ hoặc No-Show} \\ "
     r"\text{Vừa} & \text{nếu } 8 \le gap \le 30 \\ \text{Sớm} & \text{nếu } gap > 30 \end{cases}")
T.doan(f"""Hai mốc lấy từ `src/config.py`: `LATE_DAYS` = {LATE_DAYS} và `EARLY_DAYS` = {EARLY_DAYS}.
Trong `bookings_clean`, `cancel_gap` đã tính sẵn; `reservation_status_date` bị bỏ vì là cột rò rỉ. Bảng
@bang-rf-du-lieu ghi chỉ số dòng và nhãn của {N} đơn. Cả {N} đơn đều theo nhánh `cancel_gap` (không đơn nào là No-Show).
Thứ tự ba lớp theo `classes_` của mô hình là `Sat_ngay`, `Som`, `Vua` (xếp theo bảng chữ cái), mọi vector trong tài liệu
ghi theo thứ tự này.""")
T.bang(f"{N} đơn train và nhãn thời điểm hủy", "rf-du-lieu",
       ["Đơn", "Dòng trong bảng", "`cancel_gap`", "`cancel_timing`", "`deposit_type`"],
       [[D[i], mau.index[i], so_gon(mau.cancel_gap.iloc[i], 2), y[i], mau.deposit_type.iloc[i]] for i in range(N)],
       rong="1,1.8,2,2.6,3.4", can="lrlrl")
T.doan("""Các đơn đi qua đúng bước `prep` của mô hình chốt: cột số giữ nguyên (cây không cần chuẩn hóa), `country` được điền
`Unknown` nếu thiếu rồi One-hot Encoding cùng 8 cột phân loại còn lại. Sau biến đổi có 69 đặc trưng; bản chạy tay giữ
bảy đặc trưng gồm sáu đặc trưng đứng đầu theo `feature_importances_` của mô hình chốt và `total_guests`: $x_1$ `lead_time`,
$x_2$ `adr`, $x_3$ `total_nights`, $x_4$ `distribution_channel_TA/TO`, $x_5$ `total_of_special_requests`,
$x_6$ `market_segment_Online TA`, $x_7$ `total_guests`. Với One-hot Encoding:""")
T.ct(r"x_4 = \begin{cases} 1 & \text{nếu kênh phân phối là TA/TO} \\ 0 & \text{nếu khác} \end{cases} \qquad "
     r"x_6 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}")
T.bang(f"{N} đơn train và bảy đặc trưng sau tiền xử lý", "rf-dac-trung",
       ["Đơn", "$x_1$ lead_time", "$x_2$ adr", "$x_3$ số đêm", "$x_4$ TA/TO", "$x_5$ yêu cầu",
        "$x_6$ Online TA", "$x_7$ số khách", "$y$"],
       [[D[i], *(so_gon(X[i, j], 2) for j in range(len(COT))), y[i]] for i in range(N)],
       rong="0.9,1.9,1.3,1.4,1.2,1.35,1.45,1.5,1.8", can="lrrrrrrrl")
T.bang("Tham số của mô hình đã chốt và của bản chạy tay", "rf-tham-so",
       ["Tham số", "Mô hình đã chốt", "Chạy tay", "Ghi chú"], [
           ["`n_estimators`", "100", str(N_C), "Giảm còn 3 cây để chạy tay"],
           ["`max_depth`", "12", str(SAU), f"Giảm vì chỉ có {N} đơn"],
           ["`max_features`", "0,33", "0,33", f"Giữ; $m = \\text{{floor}}(0{{,}}33 \\times 69) = {m_chot}$ ở mô hình chốt, "
                                              f"$m = \\text{{floor}}(0{{,}}33 \\times 7) = {m_dac_trung}$ ở bản chạy tay"],
           ["`criterion`", "gini", "gini", "Giữ nguyên (Gini Gain)"],
           ["`min_samples_split`", "2", str(SPLIT_MIN), "Giữ nguyên"],
           ["`min_samples_leaf`", "2", str(LA_MIN), "Giữ nguyên"],
           ["`min_impurity_decrease`", "0,0", "0,0", "Giữ nguyên"],
           ["`class_weight`", "balanced", "balanced", "Giữ nguyên; trọng số tính trên mẫu bootstrap từng cây"],
           ["`voting`", "soft", "soft", "Giữ nguyên; Hard Voting của tài liệu nêu ở Bước 3 để so sánh"],
           ["`random_state`", "42", str(HAT_RUNG), "Chọn để 3 cây chia được và mỗi bootstrap đủ 3 lớp"]],
       rong="4.8,2.3,2.1,6.8")
T.doan("""Mọi phép tính dùng số chưa làm tròn, kết quả viết ra làm tròn 4 chữ số thập phân. Nếu nhân lại từ các số đã làm tròn, chữ số cuối có thể lệch 1 đơn vị.""")

# #### Bước 1
T.muc("Bước 1: Tạo mẫu Bootstrap")
T.doan(f"""Với mỗi cây thứ $b$, mã nguồn lấy mẫu Bootstrap bằng cách rút ngẫu nhiên có hoàn lại đúng $N = {N}$ dòng từ $N$ dòng train:
lần rút thứ $r$ chọn dòng $i_r^{{(b)}}$ độc lập, mỗi dòng có xác suất $1/N$:""")
T.ct(r"i_r^{(b)} \sim \text{Uniform}\{1, \ldots, N\}, \qquad r = 1, \ldots, N, \quad \text{rút có hoàn lại}")
T.doan(f"""Vì lấy có hoàn lại, một đơn có thể xuất hiện nhiều lần, đơn khác không xuất hiện lần nào và bị bỏ khỏi cây đó.
Mã nguồn `RandomForest.fit` tạo $B = {N_C}$ bộ sinh số bằng `SeedSequence({HAT_RUNG}).spawn({N_C})`; với mỗi cây,
`default_rng(seed)` lần lượt gọi `integers(0, {N}, size={N})` để có chỉ số dòng 0..{N - 1} (tương ứng D1..D{N}), rồi gọi
`integers(2**31)` để lấy `random_state` cho cây. Bảng @bang-rf-bootstrap ghi đủ 9 lần rút, các đơn xuất hiện và các đơn bị bỏ.""")
dong_bs = []
for c in cay:
    duy = sorted(set(int(i) + 1 for i in c["bidx"]))
    bo = [f"D{i}" for i in range(1, N + 1) if i not in duy]
    dong_bs.append([c["so"], c["tree_seed"], ", ".join(D[int(i)] for i in c["bidx"]), dem_xuat_hien(c["bidx"]),
                    ", ".join(bo), f"{len(duy)}/{N} = {so(len(duy) / N)}"])
T.bang("Ba mẫu Bootstrap của ba cây", "rf-bootstrap",
       ["Cây", "`random_state` cây", f"{N} lần rút", "Đơn xuất hiện (số lần)", "Đơn bị bỏ", "Tỷ lệ đơn khác nhau"],
       dong_bs, rong="1.0,2.4,4.1,3.1,1.85,1.8", can="clllll")

# #### Bước 2
T.muc("Bước 2: Dựng ba cây độc lập")
T.doan(f"""**Trọng số lớp.** Mô hình chốt dùng `class_weight = balanced` — đây là phần mở rộng của mã nguồn so với tài liệu
(bài phân loại của tài liệu dùng trọng số 1 cho mọi mẫu). Với mẫu bootstrap của cây $b$, gọi $m = {N}$ là số dòng bootstrap,
$K = 3$ là số lớp, $m_c$ là số dòng lớp $c$ trong mẫu bootstrap của cây đó:""")
T.ct(r"w_c = \frac{m}{K \cdot m_c}")
T.doan("""Mỗi dòng lớp $c$ có trọng số $w_c$; tổng trọng số của lớp $c$ trong cả cây là $m_c \\cdot w_c = m/K = 3$, nên tổng
trọng số các lớp bằng nhau và tổng trọng số cả cây $W_\\text{gốc} = m = 9$. Trong một nút $S$, gọi $W_c(S)$ là tổng trọng
số các dòng lớp $c$ trong $S$ và $W(S)$ là tổng trọng số của nút; tỷ lệ lớp dùng trong Gini là:""")
T.ct(r"p_c(S) = \frac{W_c(S)}{W(S)}, \qquad Gini(S) = 1 - \sum_{c=1}^{3} p_c(S)^2")
T.doan("""Thuộc tính liên tục (và cột One-hot 0/1) được chia nhị phân thành $x_j \\le t$ (nhánh trái) và $x_j > t$ (nhánh phải).
Với thuộc tính $j$ tại nút $S$, sắp các dòng theo $x_j$ tăng dần; chỉ xét điểm cắt làm mỗi nhánh có ít nhất
`min_samples_leaf` = 2 dòng và hai giá trị liền kề khác nhau $a < b$, đặt $t = (a+b)/2$:""")
T.ct(r"t = \frac{a + b}{2}, \qquad "
     r"GG(S;\ j, t) = Gini(S) - \frac{W(S_\text{trái})}{W(S)}\,Gini(S_\text{trái}) - \frac{W(S_\text{phải})}{W(S)}\,Gini(S_\text{phải})")
T.doan(f"""Hai tỷ số $W(S_v)/W(S)$ là trọng số theo tổng trọng số của nhánh, nên nhánh thuần nhưng ít trọng số không lấn át
nhánh còn lại. Tài liệu (buổi 13) chọn ngẫu nhiên $m$ trong $n$ đặc trưng ở mỗi nút, với bài phân loại thường dùng
$m \\approx \\sqrt{{n}}$; mô hình chốt dùng `max_features = 0,33`, tức $m = \\text{{floor}}(0{{,}}33 \\cdot 7) = {m_dac_trung}$
đặc trưng ở bản chạy tay và $m = {m_chot}$ ở mô hình chốt (69 đặc trưng). Mã nguồn tạo một rng cho mỗi cây từ `random_state`
của cây và gọi `rng.choice(7, 2, replace=False)` tại mỗi nút khi nút được xử lý theo chiều sâu, nhánh trái trước. Mỗi
nút dừng thành lá khi: $Gini(S) \\le 10^{{-12}}$ (thuần khiết); độ sâu $\\ge$ `max_depth` = {SAU}; số dòng $n <$
`min_samples_split` = {SPLIT_MIN}; hoặc $n < 2 \\times$ `min_samples_leaf` = {2 * LA_MIN}; sau khi xét ngưỡng, nút cũng
dừng nếu không có ứng viên nào cho $GG > 10^{{-12}}$ (vì `min_impurity_decrease` = 0). Thuộc tính được rút nhưng không có trong
bảng ứng viên là thuộc tính không có ngưỡng hợp lệ tại nút đó (mọi giá trị bằng nhau hoặc điểm cắt duy nhất vi phạm
`min_samples_leaf`).""")
T.bang("Trọng số lớp của ba cây", "rf-trong-so", ["Cây", "$m_\\text{Sat}, m_\\text{Som}, m_\\text{Vua}$",
       "$w_\\text{Sat}, w_\\text{Som}, w_\\text{Vua}$", "Tổng trọng số mỗi lớp"],
       [[c["so"], " / ".join(str(int(v)) for v in c["mc"]), " / ".join(so_gon(v, 2) for v in c["wc"]),
         " / ".join(so_gon(c["mc"][i] * c["wc"][i], 2) for i in range(3))] for c in cay],
       rong="0.8,2.6,2.8,2.6", can="clcc")

# Cây 1: thay số đủ từng nút
c1 = cay[0]
T.doan(f"""**Cây 1.** Ở Bước 1, cây 1 rút {', '.join(D[int(i)] for i in c1['bidx'])}; trọng số lớp là
$w_\\text{{Sat}} = {so_gon(c1['wc'][0], 2)}$, $w_\\text{{Som}} = {so_gon(c1['wc'][1], 2)}$,
$w_\\text{{Vua}} = {so_gon(c1['wc'][2], 2)}$. Dưới đây thay số từng nút theo đúng thứ tự duyệt của mã nguồn.""")
for k, nd in enumerate(c1["nodes"]):
    if nd["chon"] is None:
        T.doan(f"""**Nút {k}** là lá: $n = {nd['n']}$ dòng, $(W_\\text{{Sat}}, W_\\text{{Som}}, W_\\text{{Vua}}) = ({ds_trong_so(nd['counts'])})$,
$Gini = {so(nd['gini'])}$, xác suất ba lớp $p = {vec(nd['proba'])}$. Dừng vì {nd['stop']}.""")
        continue
    T.doan(f"""**Nút {k}** (độ sâu {nd['depth']}, $n = {nd['n']}$ dòng bootstrap, tổng trọng số
$W = {tex_gon(nd['counts'].sum(), 2)}$, $(W_\\text{{Sat}}, W_\\text{{Som}}, W_\\text{{Vua}}) = ({ds_trong_so(nd['counts'])})$).
Theo công thức $p_c = W_c/W$ và Gini ba lớp có trọng số:""")
    T.ct(ct_gini(f"S_{{{c1['so']},{k}}}", nd["counts"]))
    T.doan(f"""Rng của cây 1 (hạt giống cây {c1["tree_seed"]}) rút được $m = {m_dac_trung}$ đặc trưng: {ds_feats(nd["feats"])}.
Mọi ngưỡng hợp lệ của các thuộc tính này được tính theo công thức $GG$ ở trên và ghi ở @bang-rf-cay{c1['so']}-nut{k}.""")
    bang_ung_vien(c1, k)
    u = nd["chon"]
    them = (" $x_6$ Online TA là cột One-hot chỉ nhận giá trị 0 và 1 nên chỉ có một ngưỡng 0,5."
            if u["j"] == 5 else "")
    T.doan(f"""Phép chia được chọn là {ten_feat(u['j'])} $\\le {tex_gon(u['t'], 3)}$ vì có $GG$ lớn nhất ({so(u['gain'])}).{them}
Hai nhánh có tổng trọng số $W_\\text{{trái}} = {tex_gon(u['left'].sum(), 2)}$ và
$W_\\text{{phải}} = {tex_gon(u['right'].sum(), 2)}$; Gini từng nhánh:""")
    T.ct(ct_gini(r"S_\text{trái}", u["left"]), ct_gini(r"S_\text{phải}", u["right"]), ct_gain(f"S_{{{c1['so']},{k}}}", nd, u))
    if (cung := cau_cung_gain(c1, k)):
        T.doan(cung.strip())
    T.doan(f"""Nút {k} chia thành nút {nd['left']} (${KH[u['j']]} \\le {tex_gon(u['t'], 3)}$) và nút {nd['right']}
(${KH[u['j']]} > {tex_gon(u['t'], 3)}$).""")

# Cây 2 và 3
for c in cay[1:]:
    b = c["so"]
    T.doan(f"""**Cây {b}.** Mẫu bootstrap ở Bước 1 gồm {dem_xuat_hien(c['bidx'])}; trọng số lớp
$w_\\text{{Sat}} = {so_gon(c['wc'][0], 2)}$, $w_\\text{{Som}} = {so_gon(c['wc'][1], 2)}$,
$w_\\text{{Vua}} = {so_gon(c['wc'][2], 2)}$. Nút gốc của cây {b} có cùng phân bố trọng số $(3, 3, 3)$ như cây 1 nên
$Gini = 2/3$; cách tính các ứng viên và $GG$ giống cây 1, bảng @bang-rf-cay{b}-nut0 ghi đủ mọi ứng viên tại nút gốc.""")
    for k, nd in enumerate(c["nodes"]):
        if nd["chon"] is None:
            T.doan(f"""**Nút {k}** là lá: $n = {nd['n']}$ dòng, $(W_\\text{{Sat}}, W_\\text{{Som}}, W_\\text{{Vua}}) = ({ds_trong_so(nd['counts'])})$,
$Gini = {so(nd['gini'])}$, xác suất ba lớp $p = {vec(nd['proba'])}$. Dừng vì {nd['stop']}.""")
            continue
        if k == 0:
            T.doan(f"""**Nút 0 (gốc, độ sâu 0, $n = {nd['n']}$)**: $(W_\\text{{Sat}}, W_\\text{{Som}}, W_\\text{{Vua}}) = ({ds_trong_so(nd['counts'])})$.""")
            T.ct(ct_gini(f"S_{{{b},0}}", nd["counts"]))
        else:
            T.doan(f"""**Nút {k}** (độ sâu {nd['depth']}, $n = {nd['n']}$ dòng, tổng trọng số $W = {tex_gon(nd['counts'].sum(), 2)}$,
$(W_\\text{{Sat}}, W_\\text{{Som}}, W_\\text{{Vua}}) = ({ds_trong_so(nd['counts'])})$, $Gini = {so(nd['gini'])}$).""")
        T.doan(f"""Rng của cây {b} (hạt giống cây {c["tree_seed"]}) rút được $m = {m_dac_trung}$ đặc trưng: {ds_feats(nd["feats"])};
các ứng viên và kết quả ở @bang-rf-cay{b}-nut{k}.""")
        bang_ung_vien(c, k)
        u = nd["chon"]
        T.doan(f"Phép chia được chọn là {ten_feat(u['j'])} $\\le {tex_gon(u['t'], 3)}$ có $GG$ lớn nhất:")
        T.ct(ct_gain(f"S_{{{b},{k}}}", nd, u))
        if (cung := cau_cung_gain(c, k)):
            T.doan(cung.strip())
        T.doan(f"""Nút {k} chia thành nút {nd['left']} (${KH[u['j']]} \\le {tex_gon(u['t'], 3)}$) và nút {nd['right']}
(${KH[u['j']]} > {tex_gon(u['t'], 3)}$).""")

# #### Bước 3
T.muc("Bước 3: Tổng hợp ba cây theo Soft Voting")
T.doan("""Xác suất ba lớp tại một lá là tổng trọng số của từng lớp trong lá chia cho tổng trọng số của lá (cùng công thức
$p_c = W_c/W$ ở Bước 2). Mỗi cây trả về một vector xác suất 3 lớp; Soft Voting là trung bình cộng của ba vector:""")
T.ct(r"p_c(\text{lá}) = \frac{W_c(\text{lá})}{W(\text{lá})}, \qquad "
     r"p^{(b)} = [p_\text{Sat}^{(b)};\ p_\text{Som}^{(b)};\ p_\text{Vua}^{(b)}], \qquad "
     r"P_\text{soft} = \frac{1}{B}\sum_{b=1}^{B} p^{(b)}")
T.doan(f"""Nhãn dự đoán của rừng là lớp có $P_\\text{{soft}}$ lớn nhất. Tài liệu (buổi 13) mô tả Hard Voting: mỗi cây chọn
một lớp (lớp có xác suất lá lớn nhất), xác suất của lớp bằng số cây chọn lớp đó chia cho số cây. Mã nguồn mặc định
`voting = "hard"`, còn mô hình chốt dùng `voting = "soft"` — đây là phần mở rộng của mã nguồn; so sánh hai cách ở
Bảng @bang-rf-la và đơn validation bên dưới:""")
T.ct(r"\hat{y}^{(b)} = \text{argmax}_c\ p_c^{(b)}, \qquad "
     r"P_\text{hard}(c) = \frac{\text{số cây dự đoán lớp } c}{B}")
dong_la = []
for c in cay:
    for k, nd in enumerate(c["nodes"]):
        if nd["chon"] is None:
            dong_la.append([c["so"], k, nd["n"], ds_trong_so(nd["counts"]),
                            *(so(nd["proba"][i]) for i in range(3)), LOP[int(nd["proba"].argmax())]])
T.bang("Xác suất ba lớp tại các lá của ba cây", "rf-la",
       ["Cây", "Lá", "$n$", "$W$ Sat / Som / Vua", "$p_\\text{Sat}$", "$p_\\text{Som}$", "$p_\\text{Vua}$", "Lớp theo `argmax`"],
       dong_la, rong="0.7,0.7,0.7,2.2,1.3,1.3,1.3,1.8", can="cccrrrrc")
T.doan("""Nếu hai lớp có xác suất bằng nhau, `argmax` lấy lớp đứng trước trong `classes_` (ví dụ lá 6 của cây 3 có 0,5 và 0,5, nhãn là `Som`).""")


# #### Kết quả trung gian
T.muc("Kết quả trung gian: ba cây và độ quan trọng thuộc tính")
T.doan(f"""Ba cây có tổng cộng {sum(len(c['nodes']) for c in cay)} nút:
""" + "; ".join(f"cây {c['so']} có {len(c['nodes'])} nút, {sum(1 for nd in c['nodes'] if nd['chon'] is None)} lá, "
                f"sâu {max(nd['depth'] for nd in c['nodes'])}" for c in cay) + ".")
for c in cay:
    dong = [[k, dieu_kien(nd), nd["n"], ds_trong_so(nd["counts"]), so(nd["gini"]), cot_ket_qua(nd)]
            for k, nd in enumerate(c["nodes"])]
    T.bang(f"Các nút của cây {c['so']}", f"rf-cay{c['so']}",
           ["Nút", "Đường đi từ gốc", "$n$", "Trọng số Sat / Som / Vua", "Gini", "Phép chia / dừng"],
           dong, rong="1.0,4.0,0.7,2.3,1.2,4.6", can="clcrrr")
T.doan("""**Độ quan trọng của thuộc tính.** Mã nguồn cộng dồn Gain có trọng số ở các nút chia theo thuộc tính $j$ (đúng bằng
`weighted_gain` = $(W(S)/W_\\text{gốc}) \\times GG(S)$ đã dùng khi chia), chuẩn hóa từng cây rồi lấy trung bình các cây:""")
T.ct(r"I_j^{(b)} = \sum_{S \text{ chia bởi } j \text{ trong cây } b} \frac{W(S)}{W_\text{gốc}}\,GG(S), \qquad "
     r"\tilde I_j^{(b)} = \frac{I_j^{(b)}}{\sum_k I_k^{(b)}}, \qquad "
     r"\bar I_j = \frac{1}{B}\sum_{b=1}^{B} \tilde I_j^{(b)}")
for j in range(len(COT)):
    phan = [nd for nd in cay[0]["nodes"] if nd["feature"] == j]
    if phan:
        bieu = " + ".join(rf"\frac{{{tex_gon(nd['counts'].sum(), 2)}}}{{{tex_gon(cay[0]['root_total'], 2)}}} \times {tex(nd['gain'])}" for nd in phan)
        T.ct(rf"I_{{{j + 1}}}^{{(1)}} = {bieu} = {tex_gon(cay[0]['imp_raw'][j], 4)}, \qquad "
             rf"\tilde I_{{{j + 1}}}^{{(1)}} = \frac{{{tex_gon(cay[0]['imp_raw'][j], 4)}}}{{{tex_gon(cay[0]['imp_raw'].sum(), 4)}}} = {tex(cay[0]['imp'][j])}")
T.bang("Độ quan trọng thuộc tính của ba cây và trung bình", "rf-quan-trong",
       ["Cây", "$\\tilde I_1$", "$\\tilde I_2$", "$\\tilde I_3$", "$\\tilde I_4$", "$\\tilde I_5$", "$\\tilde I_6$", "$\\tilde I_7$"],
       [[f"Cây {c['so']}", *(so(c["imp"][j]) for j in range(len(COT)))] for c in cay]
       + [["Trung bình $\\bar I_j$", *[so(np.mean([c["imp"][j] for c in cay])) for j in range(len(COT))]]],
       rong="1.8,1.5,1.5,1.5,1.5,1.5,1.5,1.5", can="lrrrrrrr")
T.doan("Thuộc tính không được dùng để chia trong cả ba cây có độ quan trọng bằng 0.")

# #### Giải thích cách mô hình tạo ra kết quả đầu ra
T.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
T.doan(f"""Lấy một đơn hủy thật của tập validation: dòng {idx_val} của bảng `bookings_clean` (đơn hủy đầu tiên theo thứ tự
bảng mà nhãn `argmax` của xác suất hiệu chỉnh của mô hình chốt khác nhãn `argmax` của xác suất thô, dùng để minh họa việc
nhãn vẫn lấy từ xác suất thô). Đơn có `lead_time` = {so_gon(r_val.lead_time)}, `adr` = {so_gon(r_val.adr, 2)},
`total_nights` = {so_gon(r_val.total_nights)}, `total_guests` = {so_gon(r_val.total_guests)}, `cancel_gap` =
{so_gon(r_val.cancel_gap)}, `deposit_type` = {r_val.deposit_type}; kênh phân phối là TA/TO, phân khúc là Online TA và có
{so_gon(r_val.total_of_special_requests)} yêu cầu đặc biệt. Sau tiền xử lý, $x = [{r';\; '.join(tex_gon(v, 3) for v in x_val)}]$.
Đơn đi từ gốc qua ba cây:""")
for b, (c, dd, la) in enumerate(zip(cay, duong_rung, la_rung)):
    cau = []
    for (k, f, t, trai) in dd:
        nd = c["nodes"][k]
        nxt = nd["left"] if trai else nd["right"]
        cau.append(f"Nút {k}: ${KH[f]} = {tex_gon(x_val[f], 3)} {'\\le' if trai else '>'} {tex_gon(t, 3)}$ nên sang nhánh "
                   f"{'trái' if trai else 'phải'}, tới nút {nxt}.")
    la_nd = c["nodes"][la]
    T.y(f"Cây {b + 1}: " + " ".join(cau) + f" Lá {la} có $W$ = ({ds_trong_so(la_nd['counts'])}), nên "
        f"$p^{{({b + 1})}} = {vec(leaf_xac[b])}$.")
T.doan("Lấy trung bình ba vector xác suất theo Soft Voting, sau đó chọn lớp có xác suất lớn nhất:")
T.ct(rf"\bar P = \frac{{1}}{{3}}\left({vec(leaf_xac[0])} + {vec(leaf_xac[1])} + {vec(leaf_xac[2])}\right) = {vec(pp_val)}")
nhan_cay = [LOP[int(p.argmax())] for p in leaf_xac]
hard = np.array([sum(1 for z in nhan_cay if z == lop) / N_C for lop in LOP])
T.doan(f"""Nhãn dự đoán của rừng nhỏ là `{LOP[int(pp_val.argmax())]}` (lớp có $P_\\text{{soft}}$ lớn nhất); nhãn thật của đơn
là `{r_val.cancel_timing}`. Rừng nhỏ dự đoán {'đúng' if LOP[int(pp_val.argmax())] == r_val.cancel_timing else 'sai'}; đây là rừng
{N_C} cây học từ {N} đơn chỉ để minh họa cách tính, không dùng để đánh giá mô hình. Với Hard Voting (tài liệu), ba cây dự
đoán lần lượt là `{nhan_cay[0]}`, `{nhan_cay[1]}`, `{nhan_cay[2]}`, nên $P_\\text{{hard}} = {vec(hard)}$ và nhãn Hard Voting
là `{LOP[int(hard.argmax())]}`; Soft Voting cho phân bố mịn hơn thay vì chỉ ba mức rời rạc.""")
T.doan(f"""**Hậu xử lý lúc chốt: Sigmoid Calibration và nhãn từ xác suất thô.** Mô hình chốt là `CalibratedKeepLabel` bọc
`FrozenEstimator(Pipeline)` gồm `prep` và `RandomForest` 100 cây; hệ số hiệu chỉnh Sigmoid được học trên validation cho
mô hình 100 cây này, nên không áp $a_c, b_c$ vào rừng nhỏ {N_C} cây ở trên.""")
T.doan(f"""Với đúng đơn validation này, lấy xác suất thô của rừng đã chốt (100 cây) theo thứ tự `Sat_ngay`, `Som`, `Vua`:
$p = {vec(raw_chot)}$.""")
T.doan("""Kiểm tra mã `sklearn` 1.10: `_CalibratedClassifier.predict_proba` gọi `_get_calibration_logits`; với đầu vào
`predict_proba` và `method="sigmoid"`, `_ensure_logits` cắt xác suất vào $[\\epsilon, 1-\\epsilon]$ rồi đổi sang logit
$T = \\ln(p/(1-p))$.""")
T.doan("""Sau đó `_SigmoidCalibration.predict(T)` tính $\\text{expit}(-(aT+b))$. Vì vậy tính tay phải đi qua bước logit này:""")
T.ct(r"\tilde p_c = \text{clip}(p_c;\ \epsilon,\ 1-\epsilon), \qquad T_c = \ln\frac{\tilde p_c}{1-\tilde p_c}")
T.ct(r"q_c = \frac{1}{1 + e^{a_c T_c + b_c}}, \qquad P^\text{cal}_c = \frac{q_c}{\sum_{c'} q_{c'}}")
T.doan(f"""với $\\epsilon = {tex(eps * 1e16, 2)} \\times 10^{{-16}}$ là epsilon của số thực 64 bit; ở đơn này
mọi $p_c$ nằm trong khoảng $(\\epsilon, 1-\\epsilon)$ nên không bị cắt. Bảng @bang-rf-hieu-chinh ghi $a_c, b_c$ lưu trong
mô hình (theo thứ tự `classes_` = `Sat_ngay`, `Som`, `Vua`), các giá trị trung gian và kết quả; phép chia cho tổng đưa tổng
xác suất về 1.""")
T.bang("Sigmoid Calibration cho đơn validation dòng " + str(idx_val), "rf-hieu-chinh",
       ["Lớp", "$a_c$", "$b_c$", "$p_c$ thô", "$T_c$", "$q_c$", "$P^\\text{cal}_c$"],
       [[LOP[i], so(a_c[i]), so(b_c[i]), so(raw_chot[i]), so(T_c[i]), so(q_c[i]), so(cal_tay[i])] for i in range(3)],
       rong="1.6,1.7,1.7,1.9,1.9,1.7,2.2", can="lrrrrrr")
T.doan(f"""Kết quả tính tay $P^\\text{{cal}} = {vec(cal_tay)}$ trùng xác suất `predict_proba` của mô hình chốt.""")
T.doan(f"""Nhãn `argmax` của xác suất thô là `{nhan_tho}`, của xác suất hiệu chỉnh là `{nhan_hieu_chinh}`;
`CalibratedKeepLabel.predict` trả về `{nhan_chot}` (nhãn của mô hình gốc, tức lấy từ xác suất thô), đúng thiết kế.""")
T.doan("""**Tiền có thể mất.** Theo `src/revenue.py` (`money_at_risk`), giá trị danh nghĩa của đơn là $adr \\times$ số đêm;
tiền có thể mất là 0 nếu đơn đặt cọc `Non Refund` (cọc đã thu), còn lại là xác suất hủy nhân xác suất sát ngày khi hủy nhân
giá trị đơn:""")
T.ct(r"\text{giá trị đơn} = adr \times \text{số đêm}, \qquad "
     r"\text{tiền có thể mất} = \begin{cases} 0 & \text{nếu loại cọc là Non Refund} \\ "
     r"P(\text{hủy}) \cdot P(\text{Sát ngày} \mid \text{hủy}) \cdot adr \cdot \text{số đêm} & \text{nếu khác} \end{cases}")
T.doan(f"""Ở đây $P(\\text{{hủy}}) = {so(p_huy)}$ lấy từ cột lớp 1 của `predict_proba` ở mô hình xác suất hủy đã chốt
(`mo_hinh_chot` với tên `xac_suat_huy__random_forest`); $P(\\text{{Sát ngày}} \\mid \\text{{hủy}}) = {so(p_sat)}$ là xác suất
hiệu chỉnh của lớp `Sat_ngay` từ mô hình thời điểm hủy đã chốt (đúng như `revenue.score_bookings` dùng `predict_proba`
của mô hình chốt). Đơn này có `adr` =
{so_gon(adr_val, 2)}, số đêm = {so_gon(dem_val)}, nên giá trị đơn = {so_gon(adr_val, 2)} $\\times$ {so_gon(dem_val)} =
{so(gia_tri_tay, 2)} và `deposit_type` = {deposit_val} nên không phải trường hợp bằng 0:""")
T.ct(rf"\text{{tiền có thể mất}} = {tex(p_huy)} \times {tex(p_sat)} \times {tex(adr_val, 2)} \times {tex_gon(dem_val, 2)} = {tex(tien_mat_tay)}")
T.doan(f"""Giá trị này trùng kết quả của `revenue.money_at_risk`. Với đơn `Non Refund`, công thức cho 0 dù xác suất hủy cao,
vì toàn bộ giá trị đơn đã được giữ bằng cọc.""")
T.doan(f"""Khi chạy mã nguồn `train_random_forest.py` trên cùng dữ liệu và tham số, số cây, chỉ số Bootstrap, hạt giống
từng cây, số nút, đặc trưng chia, ngưỡng chia, phân bố trọng số các lớp ở từng nút, Gini, số đơn mỗi nút, độ sâu, con
trái/phải, xác suất lá, xác suất Soft Voting và độ quan trọng thuộc tính đều trùng với kết quả tính tay; xác suất Sigmoid
Calibration tính tay trùng `predict_proba` của mô hình chốt và tiền có thể mất trùng `money_at_risk`. Mô hình chốt được
tổng hợp từ 100 cây và học từ {nguyen(len(train))} đơn train, 69 đặc trưng, theo đúng ba bước trên.""")
T.ghi("thoi_diem_huy")
