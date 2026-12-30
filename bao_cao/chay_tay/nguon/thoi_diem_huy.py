"""Chạy tay Random Forest (phân loại thời điểm hủy) trên 9 đơn thật của tập train, theo đúng src/train_random_forest.py.
Chạy: python bao_cao/chay_tay/nguon/thoi_diem_huy.py"""
import json

import numpy as np
import pandas as pd

from chung import GOC, TaiLieu, doc_bang, khop, mo_hinh_chot, nguyen, so, tex, thu_muc_du_lieu, vec

from src.config import CANCEL_THRESHOLD, EARLY_DAYS, LATE_DAYS, TIMING_CLASSES
from src.features import booking_X
from src.huy_phong import money_at_risk, predict_bookings, risk_level, suggest_action
from src.train_random_forest import RandomForest

HAT_MAU, HAT_RUNG = 0, 20          # hạt giống lấy mẫu và random_state của rừng (cách chọn ghi trong .md)
N_C, SAU, LA_MIN, SPLIT_MIN = 3, 12, 2, 2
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
meta = json.loads((GOC / "models" / "final" / "thoi_diem_huy__random_forest.json").read_text(encoding="utf-8"))
params_chot = meta["params"]
assert (params_chot["n_estimators"], params_chot["max_depth"], params_chot["max_features"],
        params_chot["criterion"], params_chot["min_samples_split"], params_chot["min_samples_leaf"],
        params_chot["min_impurity_decrease"], params_chot["class_weight"], params_chot["voting"]) == (
    100, 12, 0.33, "gini", 2, 2, 0.0, "balanced", "soft")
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
DONG_VAL = 69
dong_val = val.loc[[DONG_VAL]]
assert len(dong_val) == 1 and int(dong_val.is_canceled.iloc[0]) == 1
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

# ---------------------------------------------------------------- ghép Task 1 và Task 2
m_xac = mo_hinh_chot("xac_suat_huy__random_forest")
assert list(m_xac.classes_) == [0, 1]
meta_xac = json.loads((GOC / "models" / "final" / "xac_suat_huy__random_forest.json").read_text(encoding="utf-8"))
risk_low, risk_high = meta_xac["risk_thresholds"]["low"], meta_xac["risk_thresholds"]["high"]
p_huy = float(m_xac.predict_proba(x_val_df)[0, 1])
p_sat = float(cal_tay[LOP.index("Sat_ngay")])
adr_val, dem_val = float(r_val.adr), float(r_val.total_nights)
deposit_val = str(r_val.deposit_type)
will_cancel_tay = p_huy >= CANCEL_THRESHOLD
timing_tay = LOP[int(cal_tay.argmax())]
p_late_tay = p_huy * p_sat
gia_tri_tay = adr_val * dem_val
tien_mat_tay = 0.0 if deposit_val == "Non Refund" else p_late_tay * gia_tri_tay
risk_tay = "Cao" if p_huy >= risk_high else "Thấp" if p_huy <= risk_low else "Trung bình"


def viec_tay(risk, timing, deposit):
    if risk == "Thấp":
        return "Không cần hành động"
    if risk == "Trung bình":
        return "Gửi email / SMS nhắc xác nhận"
    if deposit == "Non Refund":
        return "Gọi điện xác nhận, chuẩn bị bán lại phòng"
    if timing == "Sat_ngay":
        return "Đề nghị đặt cọc, gọi điện xác nhận trước ngày đến"
    return "Gọi điện xác nhận sớm, đề nghị đặt cọc"


action_tay = viec_tay(risk_tay, timing_tay, deposit_val)
df_val_raw = (pd.read_csv(thu_muc_du_lieu() / "raw" / "hotel_bookings.csv").loc[[DONG_VAL]]
              .drop(columns=["is_canceled", "reservation_status", "reservation_status_date", "assigned_room_type"],
                    errors="ignore"))
ket_hop = predict_bookings(df_val_raw, m_xac, chot, meta_xac["risk_thresholds"]).loc[DONG_VAL]
ma_muc = {"Thấp": 0, "Trung bình": 1, "Cao": 2}
VIEC = ["Không cần hành động", "Gửi email / SMS nhắc xác nhận", "Gọi điện xác nhận, chuẩn bị bán lại phòng",
        "Đề nghị đặt cọc, gọi điện xác nhận trước ngày đến", "Gọi điện xác nhận sớm, đề nghị đặt cọc"]
print("Đối chiếu bước ghép Task 1 và Task 2 trên đơn validation dòng 69 với src/huy_phong.py:")
khop("P(hủy) của mô hình Task 1", p_huy, float(ket_hop.p_cancel))
khop("kết luận có hủy", [int(will_cancel_tay)], [int(bool(ket_hop.will_cancel))])
khop("thời điểm hủy theo xác suất đã hiệu chỉnh", [LOP.index(timing_tay)], [LOP.index(str(ket_hop.timing))])
khop("xác suất Sát ngày đã hiệu chỉnh", p_sat, float(ket_hop.p_Sat_ngay))
khop("xác suất Sớm đã hiệu chỉnh", float(cal_tay[LOP.index("Som")]), float(ket_hop.p_Som))
khop("xác suất Vừa đã hiệu chỉnh", float(cal_tay[LOP.index("Vua")]), float(ket_hop.p_Vua))
khop("khả năng hủy sát ngày", p_late_tay, float(ket_hop.p_late))
khop("giá trị đơn", gia_tri_tay, float(ket_hop.value))
khop("tiền nguy cơ mất theo money_at_risk",
     tien_mat_tay, float(np.ravel(money_at_risk(p_late_tay, gia_tri_tay, deposit_val))[0]))
khop("tiền nguy cơ mất theo predict_bookings", tien_mat_tay, float(ket_hop.money_at_risk))
khop("mức rủi ro theo risk_level", [ma_muc[risk_tay]], [ma_muc[str(risk_level(p_huy, risk_low, risk_high))]])
khop("mức rủi ro theo predict_bookings", [ma_muc[risk_tay]], [ma_muc[str(ket_hop.risk)]])
khop("việc nên làm theo suggest_action", [VIEC.index(action_tay)],
     [VIEC.index(suggest_action(risk_tay, timing_tay, deposit_val))])
khop("việc nên làm theo predict_bookings", [VIEC.index(action_tay)], [VIEC.index(str(ket_hop.action))])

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
           ["Thuộc tính", "Hai giá trị liền kề", "$t$", "Trái: Sát ngày / Sớm / Vừa", "$Gini_\\text{trái}$",
            "Phải: Sát ngày / Sớm / Vừa", "$Gini_\\text{phải}$", "$GG$"], dong,
           rong="2.6,1.9,1.6,2.6,1.5,2.6,1.5,1.3", can="lcrcrcrr")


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
TEN_LOP = {"Sat_ngay": "Sát ngày", "Som": "Sớm", "Vua": "Vừa"}
T.muc("Mô tả dữ liệu đầu vào")
T.doan(f"""Task 2 (Thời điểm hủy) phân loại các đơn đã hủy (`is_canceled = 1`) thành 3 lớp **Sát ngày** (`Sat_ngay`), **Sớm** (`Som`), **Vừa** (`Vua`); nhãn được xác định từ số ngày hủy trước khi đến (`cancel_gap`), cột này không thuộc các đặc trưng đầu vào. Dữ liệu chạy tay gồm {N} đơn thật rút từ tập train của `bookings_clean` ({DEM['Sat_ngay']} Sát ngày, {DEM['Som']} Sớm, {DEM['Vua']} Vừa, `random_state = {HAT_MAU}`), qua tiền xử lý của mô hình chốt (One-hot Encoding cho cột phân loại, giữ nguyên cột số) và giữ 7 đặc trưng: $x_1$ `lead_time`, $x_2$ `adr`, $x_3$ `total_nights`, $x_4$ `distribution_channel_TA/TO`, $x_5$ `total_of_special_requests`, $x_6$ `market_segment_Online TA`, $x_7$ `total_guests`.""")
T.ct(r"y = \begin{cases} \text{Sát ngày} & \text{nếu } gap \le 7 \text{ hoặc No-Show} \\ "
     r"\text{Vừa} & \text{nếu } 8 \le gap \le 30 \\ \text{Sớm} & \text{nếu } gap > 30 \end{cases}")
T.ct(r"x_4 = \begin{cases} 1 & \text{nếu kênh phân phối là TA/TO} \\ 0 & \text{nếu khác} \end{cases} \qquad "
     r"x_6 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}")
T.bang(f"{N} đơn train và bảy đặc trưng sau tiền xử lý", "rf-dac-trung",
       ["Đơn", "Dòng", "`gap`", "Cọc", "$x_1$", "$x_2$", "$x_3$", "$x_4$", "$x_5$", "$x_6$", "$x_7$", "$y$"],
       [[D[i], mau.index[i], so_gon(mau.cancel_gap.iloc[i], 2), mau.deposit_type.iloc[i],
         *(so_gon(X[i, j], 2) for j in range(len(COT))), TEN_LOP[y[i]]] for i in range(N)],
       rong="0.8,1.3,0.9,1.8,0.9,1.1,0.7,0.7,0.7,0.7,0.7,1.5", can="lrrlrrrrrrrl")
T.doan(f"Thứ tự lớp của mô hình: {', '.join(f'`{c}`' for c in LOP)}. Khi ghép Task 1 (Có hủy không) và Task 2 (Thời điểm hủy), `src/huy_phong.py` dùng thứ tự `TIMING_CLASSES`: {', '.join(f'`{c}`' for c in TIMING_CLASSES)}.")
T.bang("Tham số mô hình đã chốt và mô hình chạy tay", "rf-tham-so",
       ["Tham số", "Mô hình đã chốt", "Chạy tay", "Ghi chú"],
       [["`n_estimators`", str(params_chot["n_estimators"]), str(N_C), "Mẫu chỉ 9 đơn; giữ 3 cây để trình bày đủ ba cây"],
        ["`max_depth`", str(params_chot["max_depth"]), str(SAU), "Giữ nguyên 12"],
        ["`max_features`", f"{so(params_chot['max_features'], 2)} ($m={m_chot}$)", f"{so(MF, 2)} ($m={m_dac_trung}$)",
         f"Giữ nguyên tỷ lệ 0,33; thu từ {len(ten_cot)} xuống 7 cột nên $m = \\lfloor 0{{,}}33 \\times 7 \\rfloor = {m_dac_trung}$"],
        ["`criterion`", str(params_chot["criterion"]), "gini", "Giữ nguyên"],
        ["`min_samples_split`", str(params_chot["min_samples_split"]), str(SPLIT_MIN), "Giữ nguyên"],
        ["`min_samples_leaf`", str(params_chot["min_samples_leaf"]), str(LA_MIN), "Giữ nguyên"],
        ["`min_impurity_decrease`", so(params_chot["min_impurity_decrease"], 1), "0,0", "Giữ nguyên"],
        ["`class_weight`", str(params_chot["class_weight"]), "balanced", "Giữ nguyên"],
        ["`voting`", str(params_chot["voting"]), "soft", "Giữ nguyên; mô hình chốt dùng Soft Voting"],
        ["`random_state`", str(params_chot["random_state"]), str(HAT_RUNG),
         "Đổi hạt giống để ba mẫu bootstrap của mẫu 9 đơn có đủ ba lớp và cả ba cây chia được"],
        ["Tập cột", f"{len(ten_cot)} đặc trưng sau tiền xử lý", "7 đặc trưng: " + ", ".join(TEN_NGAN),
         "Giữ 7 cột để tính tay; tiền xử lý và One-hot dùng đúng `prep` của mô hình chốt"],
        ["Tiền xử lý",
         f"`changeable = {str(params_chot['changeable']).lower()}`, `country_max_categories = {params_chot['country_max_categories']}`, "
         f"`agent_max_categories = {params_chot['agent_max_categories']}`, `them_dai_ly = {str(params_chot['them_dai_ly']).lower()}`, "
         f"`them_lich = {str(params_chot['them_lich']).lower()}`, `them_gia = {str(params_chot['them_gia']).lower()}`, "
         f"`them_lich_su = {str(params_chot['them_lich_su']).lower()}`",
         "Như mô hình chốt", "Không đổi"]],
       rong="1.3,2.6,2.3,4.8", can="llll")

# #### Bước 1
T.doan("Các phép tính dùng số chưa làm tròn. Khi thay số đã hiển thị, chữ số cuối có thể lệch một đơn vị.")
T.doan("So với tài liệu môn học, mã nguồn mở rộng bằng trọng số lớp `class_weight = balanced`, tỷ lệ đặc trưng xét ở mỗi nút 0,33 thay cho $\\sqrt{n}$, Soft Voting và Sigmoid Calibration ở mô hình đã chốt.")
T.muc("Bước 1: Tạo mẫu Bootstrap")
T.ct(r"i_r^{(b)} \sim \text{Uniform}\{1, \ldots, N\}, \qquad r = 1, \ldots, N, \quad \text{rút có hoàn lại}")
dong_bs = []
for c in cay:
    duy = sorted(set(int(i) + 1 for i in c["bidx"]))
    bo = [f"D{i}" for i in range(1, N + 1) if i not in duy]
    dong_bs.append([c["so"], c["tree_seed"], ", ".join(D[int(i)] for i in c["bidx"]),
                    ", ".join(bo), f"{len(duy)}/{N} = {so(len(duy) / N)}",
                    "/".join(str(int(v)) for v in c["mc"]), "/".join(so_gon(v, 2) for v in c["wc"])])
T.bang("Ba mẫu Bootstrap và trọng số lớp của ba cây", "rf-bootstrap",
       ["Cây", "Seed", f"{N} lần rút", "Bị bỏ", "Tỷ lệ", "$m_c$", "$w_c$"],
       dong_bs, rong="0.7,1.8,3.6,1.6,1.8,1.5,2.2", can="cllllcc")

# #### Bước 2
T.muc("Bước 2: Dựng ba cây độc lập")
T.ct(r"w_c = \frac{m}{K \cdot m_c}, \qquad p_c(S) = \frac{W_c(S)}{W(S)}, \qquad Gini(S) = 1 - \sum_{c=1}^{3} p_c(S)^2")
T.ct(r"t = \frac{a + b}{2}, \qquad "
     r"GG(S;\ j, t) = Gini(S) - \frac{W(S_\text{trái})}{W(S)}\,Gini(S_\text{trái}) - \frac{W(S_\text{phải})}{W(S)}\,Gini(S_\text{phải})")

# Cây 1: thay số đủ từng nút
c1 = cay[0]
T.doan(f"**Cây 1** ($w = ({so_gon(c1['wc'][0], 2)}, {so_gon(c1['wc'][1], 2)}, {so_gon(c1['wc'][2], 2)})$):")
for k, nd in enumerate(c1["nodes"]):
    if nd["chon"] is None:
        T.doan(f"**Nút {k}** (lá, {nd['stop']}): $n = {nd['n']}$, $W = ({ds_trong_so(nd['counts'])})$, $Gini = {so(nd['gini'])}$, $p = {vec(nd['proba'])}$.")
        continue
    T.doan(f"**Nút {k}** (sâu {nd['depth']}, $n = {nd['n']}$, $W = {tex_gon(nd['counts'].sum(), 2)}$: {ds_trong_so(nd['counts'])}; rút {ds_feats(nd['feats'])}):")
    T.ct(ct_gini(f"S_{{{c1['so']},{k}}}", nd["counts"]))
    bang_ung_vien(c1, k)
    u = nd["chon"]
    T.doan(f"Chọn {ten_feat(u['j'])} $\\le {tex_gon(u['t'], 3)}$ → nút {nd['left']}, nút {nd['right']}:")
    T.ct(ct_gini(r"S_\text{trái}", u["left"]) + r", \qquad " + ct_gini(r"S_\text{phải}", u["right"]),
         ct_gain(f"S_{{{c1['so']},{k}}}", nd, u))

# Cây 2 và 3
for c in cay[1:]:
    b = c["so"]
    T.doan(f"**Cây {b}** ($w = ({so_gon(c['wc'][0], 2)}, {so_gon(c['wc'][1], 2)}, {so_gon(c['wc'][2], 2)})$):")
    for k, nd in enumerate(c["nodes"]):
        if nd["chon"] is None:
            T.doan(f"**Nút {k}** (lá, {nd['stop']}): $n = {nd['n']}$, $W = ({ds_trong_so(nd['counts'])})$, $Gini = {so(nd['gini'])}$, $p = {vec(nd['proba'])}$.")
            continue
        if k == 0:
            T.doan(f"**Nút 0** ($n = {nd['n']}$, $W = ({ds_trong_so(nd['counts'])})$; rút {ds_feats(nd['feats'])}):")
            T.ct(ct_gini(f"S_{{{b},0}}", nd["counts"]))
        else:
            T.doan(f"**Nút {k}** (sâu {nd['depth']}, $n = {nd['n']}$, $W = ({ds_trong_so(nd['counts'])})$, $Gini = {so(nd['gini'])}$; rút {ds_feats(nd['feats'])}):")
        bang_ung_vien(c, k)
        u = nd["chon"]
        T.doan(f"Chọn {ten_feat(u['j'])} $\\le {tex_gon(u['t'], 3)}$ → nút {nd['left']}, nút {nd['right']}:")
        T.ct(ct_gain(f"S_{{{b},{k}}}", nd, u))

# #### Bước 3
T.muc("Bước 3: Tổng hợp ba cây theo Soft Voting")
T.ct(r"p_c(\text{lá}) = \frac{W_c(\text{lá})}{W(\text{lá})}, \qquad "
     r"p^{(b)} = [p_\text{Sát ngày}^{(b)};\ p_\text{Sớm}^{(b)};\ p_\text{Vừa}^{(b)}], \qquad "
     r"P_\text{soft} = \frac{1}{B}\sum_{b=1}^{B} p^{(b)}")
dong_la = []
for c in cay:
    for k, nd in enumerate(c["nodes"]):
        if nd["chon"] is None:
            dong_la.append([c["so"], k, nd["n"], ds_trong_so(nd["counts"]),
                            *(so(nd["proba"][i]) for i in range(3)), TEN_LOP[LOP[int(nd["proba"].argmax())]]])
T.bang("Xác suất ba lớp tại các lá của ba cây", "rf-la",
       ["Cây", "Lá", "$n$", "$W$ Sát ngày/Sớm/Vừa", "$p_\\text{Sát ngày}$", "$p_\\text{Sớm}$", "$p_\\text{Vừa}$", "Lớp"],
       dong_la, rong="0.7,0.7,0.7,2.3,1.4,1.2,1.2,1.5", can="cccrrrrc")

# #### Kết quả trung gian
T.muc("Kết quả trung gian: ba cây và độ quan trọng thuộc tính")
for c in cay:
    dong = [[k, dieu_kien(nd), nd["n"], ds_trong_so(nd["counts"]), so(nd["gini"]), cot_ket_qua(nd)]
            for k, nd in enumerate(c["nodes"])]
    T.bang(f"Các nút của cây {c['so']}", f"rf-cay{c['so']}",
           ["Nút", "Đường đi từ gốc", "$n$", "$W$ Sát ngày/Sớm/Vừa", "Gini", "Phép chia / dừng"],
           dong, rong="0.9,4.0,0.7,2.3,1.2,4.6", can="clcrrl")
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

# #### Giải thích cách mô hình tạo ra kết quả đầu ra
T.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
T.doan(f"""Với mỗi đơn mới, Random Forest cho vector đặc trưng $x$ đi qua từng cây để lấy vector xác suất 3 lớp tại lá, rồi tính trung bình (Soft Voting) và chọn lớp lớn nhất. Ở mô hình chốt ({params_chot['n_estimators']} cây), xác suất thô được hiệu chỉnh Sigmoid; lớp có xác suất đã hiệu chỉnh lớn nhất là nhãn kết luận theo `src/huy_phong.py`, còn xác suất Sát ngày đã hiệu chỉnh dùng để tính khả năng hủy sát ngày. Minh họa trên đơn validation dòng {idx_val} (`cancel_gap` = {so_gon(r_val.cancel_gap)}, `deposit_type` = {r_val.deposit_type}, `is_canceled` = {int(r_val.is_canceled)}, `cancel_timing` = {TEN_LOP[str(r_val.cancel_timing)]}), $x = [{r';\; '.join(tex_gon(v, 3) for v in x_val)}]$:""")
for b, (c, dd, la) in enumerate(zip(cay, duong_rung, la_rung)):
    cau = "; ".join(f"Nút {k}: ${KH[f]} = {tex_gon(x_val[f], 3)} {'\\le' if trai else '>'} {tex_gon(t, 3)}$ → {c['nodes'][k]['left'] if trai else c['nodes'][k]['right']}"
                    for (k, f, t, trai) in dd)
    la_nd = c["nodes"][la]
    T.y(f"Cây {b + 1}: {cau} (lá {la}, $W = ({ds_trong_so(la_nd['counts'])})$, $p^{{({b + 1})}} = {vec(leaf_xac[b])}$).")
T.ct(rf"\bar P = \frac{{1}}{{3}}\left({vec(leaf_xac[0])} + {vec(leaf_xac[1])} + {vec(leaf_xac[2])}\right) = {vec(pp_val)}")
nhan_nho = LOP[int(pp_val.argmax())]
nhan_that = str(r_val.cancel_timing)
T.doan(f"Mô hình nhỏ Soft Voting → **{TEN_LOP[nhan_nho]}** (`{nhan_nho}`); nhãn thật: **{TEN_LOP[nhan_that]}** (`{nhan_that}`); mô hình nhỏ dự đoán {'đúng' if nhan_nho == nhan_that else 'sai'}.")
T.doan(f"**Kết quả mô hình chốt (Sigmoid Calibration trên {params_chot['n_estimators']} cây):** $p_\\text{{thô}} = {vec(raw_chot)}$, $\\epsilon = {tex(eps * 1e16, 2)} \\times 10^{{-16}}$:")
T.ct(r"\tilde p_c = \text{clip}(p_c;\ \epsilon,\ 1-\epsilon), \qquad T_c = \ln\frac{\tilde p_c}{1-\tilde p_c}, \qquad "
     r"r_c = \frac{1}{1 + e^{a_c T_c + b_c}}, \qquad P^\text{cal}_c = \frac{r_c}{\sum_{c'} r_{c'}}")
T.bang("Sigmoid Calibration cho đơn validation dòng " + str(idx_val), "rf-hieu-chinh",
       ["Lớp", "$a_c$", "$b_c$", "$p_c$ thô", "$T_c$", "$r_c$", "$P^\\text{cal}_c$"],
       [[TEN_LOP[LOP[i]], so(a_c[i]), so(b_c[i]), so(raw_chot[i]), so(T_c[i]), so(q_c[i]), so(cal_tay[i])] for i in range(3)],
       rong="1.6,1.7,1.7,1.9,1.9,1.7,2.2", can="lrrrrrr")
T.doan(f"Kết quả $P^\\text{{cal}} = {vec(cal_tay)}$; lớp có xác suất đã hiệu chỉnh lớn nhất là **{TEN_LOP[nhan_hieu_chinh]}**, nên kết luận của mô hình chốt theo `src/huy_phong.py` là **{TEN_LOP[nhan_hieu_chinh]}**. Lớp có xác suất thô lớn nhất là **{TEN_LOP[nhan_tho]}**; `CalibratedKeepLabel.predict` trả nhãn theo xác suất thô, còn `predict_bookings` dùng xác suất đã hiệu chỉnh. Nhãn thật: **{TEN_LOP[nhan_that]}** (`{nhan_that}`).")

# #### Ghép Task 1 và Task 2
T.muc(f"Ghép Task 1 (Có hủy không) và Task 2 (Thời điểm hủy) trên đơn validation dòng {idx_val}")
q_som, q_vua = float(cal_tay[LOP.index("Som")]), float(cal_tay[LOP.index("Vua")])
T.doan(f"""Task 1 (Có hủy không) dự đoán xác suất một đơn bị hủy; Task 2 (Thời điểm hủy) dự đoán xác suất ba thời điểm với điều kiện khách hủy đơn. Hai xác suất đã hiệu chỉnh trên đơn validation dòng {idx_val} (`adr` = {so_gon(adr_val, 2)}, số đêm = {so_gon(dem_val, 2)}, `deposit_type` = {deposit_val}, `is_canceled` = {int(r_val.is_canceled)}, `cancel_timing` = {TEN_LOP[nhan_that]}): $p = P(\\text{{hủy}}) = {tex(p_huy)}$; $q_\\text{{Sát ngày}} = {tex(p_sat)}$, $q_\\text{{Sớm}} = {tex(q_som)}$, $q_\\text{{Vừa}} = {tex(q_vua)}$.""")
T.doan("**Kết luận có hủy** theo `CANCEL_THRESHOLD`:")
T.ct(rf"\text{{có hủy}} = \begin{{cases}} \text{{có}} & p \ge {tex(CANCEL_THRESHOLD, 1)} \\ \text{{không}} & p < {tex(CANCEL_THRESHOLD, 1)} \end{{cases}}, \qquad p = {tex(p_huy)} {'\\ge' if will_cancel_tay else '<'} {tex(CANCEL_THRESHOLD, 1)}")
T.doan(f"$p = {tex(p_huy)} {'\\ge' if will_cancel_tay else '<'} {tex(CANCEL_THRESHOLD, 1)}$ → **{'có hủy' if will_cancel_tay else 'không hủy'}**.")
T.doan("**Thời điểm hủy** là lớp có xác suất đã hiệu chỉnh lớn nhất:")
T.ct(rf"q_\text{{Sát ngày}} = {tex(p_sat)}, \qquad q_\text{{Sớm}} = {tex(q_som)}, \qquad q_\text{{Vừa}} = {tex(q_vua)}, \qquad \arg\max_c q_c = \text{{{TEN_LOP[timing_tay]}}}")
T.doan("**Khả năng hủy sát ngày** là tích xác suất hủy của Task 1 và xác suất Sát ngày có điều kiện của Task 2:")
T.ct(r"p_\text{late} = P(\text{hủy}) \cdot P(\text{Sát ngày} \mid \text{hủy})")
T.ct(rf"p_\text{{late}} = {tex(p_huy)} \times {tex(p_sat)} = {tex(p_late_tay)}")
T.doan(f"**Tiền nguy cơ mất.** Giá trị đơn $= adr \\times \\text{{số đêm}} = {tex_gon(adr_val, 2)} \\times {tex_gon(dem_val, 2)} = {tex(gia_tri_tay)}$.")
T.ct(r"\text{tiền nguy cơ mất} = \begin{cases} 0 & \text{nếu cọc Non Refund} \\ p_\text{late} \times \text{giá trị đơn} & \text{nếu khác} \end{cases}")
if deposit_val == "Non Refund":
    T.ct(rf"\text{{tiền nguy cơ mất}} = 0 \quad (\text{{cọc Non Refund}})")
else:
    T.ct(rf"\text{{tiền nguy cơ mất}} = {tex(p_late_tay)} \times {tex(gia_tri_tay)} = {tex(tien_mat_tay)}")
T.doan(f"**Mức rủi ro** theo hai ngưỡng của Task 1 (`low` = {so(risk_low)}, `high` = {so(risk_high)}):")
T.ct(rf"\text{{mức rủi ro}} = \begin{{cases}} \text{{Cao}} & p \ge {tex(risk_high)} \\ \text{{Trung bình}} & {tex(risk_low)} < p < {tex(risk_high)} \\ \text{{Thấp}} & p \le {tex(risk_low)} \end{{cases}}")
T.doan(f"$p = {tex(p_huy)}$ → mức **{risk_tay}**.")
T.doan("**Việc nên làm** theo quy tắc cố định `suggest_action(risk, timing, deposit_type)`:")
T.y("Mức rủi ro Thấp → \"Không cần hành động\".",
    "Mức rủi ro Trung bình → \"Gửi email / SMS nhắc xác nhận\".",
    "Mức rủi ro Cao và cọc `Non Refund` → \"Gọi điện xác nhận, chuẩn bị bán lại phòng\".",
    "Mức rủi ro Cao, cọc khác, thời điểm Sát ngày → \"Đề nghị đặt cọc, gọi điện xác nhận trước ngày đến\".",
    "Mức rủi ro Cao, cọc khác, thời điểm Sớm hoặc Vừa → \"Gọi điện xác nhận sớm, đề nghị đặt cọc\".")
T.doan(f"Mức rủi ro **{risk_tay}** → việc nên làm: \"{action_tay}\".")
T.doan(f"""**Kết quả ghép trên đơn dòng {idx_val}:** {'có hủy' if will_cancel_tay else 'không hủy'}, thời điểm nếu hủy là **{TEN_LOP[timing_tay]}**, khả năng hủy sát ngày $p_\\text{{late}} = {so(p_late_tay)}$, tiền nguy cơ mất = {so(tien_mat_tay)} EUR, mức rủi ro **{risk_tay}**, việc nên làm \"{action_tay}\". Nhãn thật: `is_canceled` = {int(r_val.is_canceled)}, `cancel_timing` = {TEN_LOP[nhan_that]}.""")
T.doan(f"Mọi kết quả khớp `src/train_random_forest.py`, mô hình chốt ({nguyen(int((train.is_canceled == 1).sum()))} đơn hủy, 69 đặc trưng) và `src/huy_phong.py` (`predict_bookings`, `money_at_risk`, `risk_level`, `suggest_action`).")
T.ghi("thoi_diem_huy")
