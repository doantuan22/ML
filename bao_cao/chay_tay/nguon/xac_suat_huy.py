"""Chạy tay Random Forest (dự đoán xác suất hủy) trên 8 đơn thật của tập train, theo đúng src/train_random_forest.py.
Chạy: python bao_cao/chay_tay/nguon/xac_suat_huy.py"""
import json
import numpy as np
import pandas as pd
import sklearn

from chung import GOC, TaiLieu, doc_bang, khop, mo_hinh_chot, so, tex

from src.config import CANCEL_THRESHOLD
from src.features import booking_X
from src.huy_phong import risk_level
from src.train_random_forest import RandomForest, _fit_tree

HAT_GIONG = 75
KHONG_HUY, HUY = 5, 3
SO_CAY, SO_LOP, LA_MIN = 3, 2, 2
MAX_DEPTH = None
MIN_SPLIT = 2
MIN_IMP = 0.0
COT = ["lead_time", "country_PRT", "adr", "total_of_special_requests",
       "arrival_date_week_number", "market_segment_Online TA", "total_nights"]
KH = [f"x_{i + 1}" for i in range(len(COT))]
DONG_MOI = 69

# ---------------------------------------------------------------- dữ liệu
don = doc_bang("bookings")
train, val = don[don.split == "train"], don[don.split == "val"]
mau = pd.concat([train[train.is_canceled == 0].sample(KHONG_HUY, random_state=HAT_GIONG),
                 train[train.is_canceled == 1].sample(HUY, random_state=HAT_GIONG)]).sort_index()
chot = mo_hinh_chot("xac_suat_huy__random_forest")
calibrated = chot.calibrated_classifiers_[0]
est = calibrated.estimator
goc = est.estimator if hasattr(est, "estimator") else est      # bỏ FrozenEstimator nếu có
assert hasattr(goc, "named_steps"), "không lấy được pipeline gốc của mô hình đã chốt"
prep = goc.named_steps["prep"]
ten_cot = list(prep.get_feature_names_out())
vi_tri = [ten_cot.index(c) for c in COT]


def bien_doi(df):
    """Đúng bước prep của mô hình đã chốt (One-hot học trên tập train), giữ lại bảy cột."""
    A = prep.transform(booking_X(df, True))
    return np.asarray(A.todense() if hasattr(A, "todense") else A, float)[:, vi_tri]


X, y = bien_doi(mau), mau.is_canceled.to_numpy()
N, SO_COT = X.shape
meta = json.loads((GOC / "models" / "final" / "xac_suat_huy__random_forest.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- tính tay
def _entropy(counts):
    counts = np.atleast_2d(np.asarray(counts, float))
    total = counts.sum(axis=1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
    return -np.sum(p * logp, axis=1)


def bootstrap(rs):
    """Đúng bộ sinh số của src: SeedSequence(random_state).spawn, rồi default_rng(seed).integers."""
    seeds = np.random.SeedSequence(rs).spawn(SO_CAY)
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        idx = rng.integers(0, N, size=N)
        tree_seed = int(rng.integers(2 ** 31))
        out.append((idx, tree_seed))
    return out


def xay_cay(X, y, boot_idx, tree_seed):
    m = len(boot_idx)
    Xb, yb = X[boot_idx], y[boot_idx]
    assert len(np.unique(yb)) == SO_LOP, "mẫu bootstrap không có đủ hai lớp"
    m_c = np.bincount(yb, minlength=SO_LOP)
    w = m / (SO_LOP * m_c)
    Yw = np.zeros((m, SO_LOP))
    Yw[np.arange(m), yb] = w[yb]
    root_total = Yw.sum()
    rng = np.random.default_rng(tree_seed)
    root_counts = Yw.sum(axis=0)
    nodes = [{"ds": np.arange(m), "depth": 0, "counts": root_counts, "imp": float(_entropy(root_counts)[0])}]
    stack, imp_acc, lay_dac_trung, thu_tu = [0], np.zeros(SO_COT), [], []
    m_feat = max(1, int(0.33 * SO_COT))                         # _n_features_to_try với max_features = 0.33
    while stack:
        k = stack.pop()
        thu_tu.append(k)
        nd = nodes[k]
        ds, depth = nd["ds"], nd["depth"]
        nd["n"] = len(ds)
        if nd["imp"] <= 1e-12:
            nd["dung"] = "nút đã thuần khiết"
            continue
        if MAX_DEPTH is not None and depth >= MAX_DEPTH:
            nd["dung"] = f"đã ở độ sâu {MAX_DEPTH} = `max_depth`"
            continue
        if nd["n"] < MIN_SPLIT:
            nd["dung"] = f"{nd['n']} < min_samples_split = {MIN_SPLIT}"
            continue
        if nd["n"] < 2 * LA_MIN:
            nd["dung"] = f"{nd['n']} < 2 × min_samples_leaf = {2 * LA_MIN}"
            continue
        feats = [int(f) for f in rng.choice(SO_COT, m_feat, replace=False)]
        nd["feats"] = feats
        lay_dac_trung.append(k)
        total = nd["counts"].sum()
        Yn, parent = Yw[ds], nd["counts"]
        nd["cands"] = []
        best = (None, None, 0.0, None)
        for f in feats:
            x = Xb[ds, f]
            order = np.argsort(x, kind="stable")
            xs = x[order]
            pos = np.arange(LA_MIN - 1, len(ds) - LA_MIN)
            pos = pos[xs[pos] < xs[pos + 1]]
            items = []
            if len(pos):
                left = np.cumsum(Yn[order], axis=0)[pos]
                right = parent - left
                wl, wr = left.sum(axis=1), right.sum(axis=1)
                hl, hr = _entropy(left), _entropy(right)
                gain = nd["imp"] - (wl * hl + wr * hr) / total
                j = int(np.argmax(gain))
                for q, kpos in enumerate(pos):
                    lo, hi = float(xs[kpos]), float(xs[kpos + 1])
                    t = (lo + hi) / 2
                    if not lo <= t < hi:                          # giống mã nguồn: điểm giữa bị làm tròn thành hi
                        t = lo
                    items.append({"lo": lo, "hi": hi, "t": t, "left": left[q], "right": right[q],
                                  "hl": float(hl[q]), "hr": float(hr[q]), "gain": float(gain[q])})
                if gain[j] > best[2] + 1e-12:
                    best = (int(f), items[j]["t"], float(gain[j]), items[j])
            nd["cands"].append({"f": int(f), "items": items})
        f, t, gain, item = best
        if f is None:
            nd["dung"] = "không có cách chia nào làm giảm độ hỗn loạn"
            continue
        wg = total / root_total * gain
        if wg < MIN_IMP:
            nd["dung"] = f"trọng số nút × IG = {tex(wg)} < min_impurity_decrease = {tex(MIN_IMP)}"
            continue
        imp_acc[f] += wg
        nd["chon"] = {"f": f, "t": t, "gain": gain, "wg": wg, "item": item}
        gl = Xb[ds, f] <= t
        parts = [ds[gl], ds[~gl]]
        con = (len(nodes), len(nodes) + 1)
        nd["con"], nd["trai"], nd["phai"] = con, parts[0], parts[1]
        for cid, part in zip(con, parts):
            c = Yw[part].sum(axis=0)
            nodes.append({"ds": part, "depth": depth + 1, "counts": c, "imp": float(_entropy(c)[0])})
        stack.append(con[1])
        stack.append(con[0])
    imp = imp_acc / imp_acc.sum() if imp_acc.sum() > 0 else imp_acc
    return {"nodes": nodes, "dong_gop": imp_acc, "imp": imp, "w": w, "m_c": m_c, "boot": boot_idx,
            "tree_seed": tree_seed, "lay": lay_dac_trung, "thu_tu": thu_tu, "root_total": root_total}


def xay_rung(X, y, rs):
    boots = bootstrap(rs)
    if any(len(np.unique(y[idx])) < SO_LOP for idx, _ in boots):
        return None, boots
    return [xay_cay(X, y, idx, seed) for idx, seed in boots], boots


def chon_random_state(X, y):
    """Quét random_state từ 0: mỗi bootstrap có đủ hai lớp, cả ba cây chia được và cây 1 sâu ≥ 3 tầng."""
    truoc, dau_tien = [], None
    for rs in range(0, 500):
        trees, _ = xay_rung(X, y, rs)
        if trees is None or not all("chon" in t["nodes"][0] for t in trees):
            continue
        if dau_tien is None:
            dau_tien = rs
        d0 = max(nd["depth"] for nd in trees[0]["nodes"])
        if d0 >= 3:
            return rs, dau_tien, len(truoc), max(truoc, default=0)
        truoc.append(d0)
    raise RuntimeError("không tìm thấy random_state phù hợp")


def la_cua_don(cay, x):
    k = 0
    while "chon" in cay["nodes"][k]:
        c = cay["nodes"][k]["chon"]
        k = cay["nodes"][k]["con"][0] if x[c["f"]] <= c["t"] else cay["nodes"][k]["con"][1]
    return k


def xac_suat_la(cay, k):
    c = cay["nodes"][k]["counts"]
    return c / c.sum()


def duong_di(cay, x):
    k, duong = 0, []
    while "chon" in cay["nodes"][k]:
        c = cay["nodes"][k]["chon"]
        trai = x[c["f"]] <= c["t"]
        toi = cay["nodes"][k]["con"][0 if trai else 1]
        duong.append({"nut": k, "f": c["f"], "gt": float(x[c["f"]]), "t": c["t"], "trai": bool(trai), "toi": toi})
        k = toi
    return k, duong


def soft_voting(trees, x):
    return np.mean([xac_suat_la(c, la_cua_don(c, x)) for c in trees], axis=0)


RS, DAU_TIEN, SO_TRUOC, SAU_TRUOC = chon_random_state(X, y)
trees, boots = xay_rung(X, y, RS)
assert all("chon" in t["nodes"][0] for t in trees)

# ---------------------------------------------------------------- đối chiếu với src
params_so = dict(max_features=0.33, criterion="entropy", max_depth=MAX_DEPTH, min_samples_split=MIN_SPLIT,
                 min_samples_leaf=LA_MIN, min_impurity_decrease=MIN_IMP, class_weight="balanced")
rf = RandomForest(n_estimators=SO_CAY, voting="soft", random_state=RS, **params_so).fit(X, y)
print(f"Chọn hạt giống: mẫu 8 đơn (5 không hủy, 3 hủy) random_state = {HAT_GIONG}; "
      f"quét random_state = 0..{RS}: {RS} là bộ đầu tiên có cả hai lớp trong mọi bootstrap, cả ba cây chia được "
      f"và cây 1 sâu ≥ 3 tầng (bộ đầu tiên thỏa hai điều kiện đầu: {DAU_TIEN}; {SO_TRUOC} bộ nhỏ hơn có cây 1 sâu tối đa {SAU_TRUOC})")
for ti, (idx, seed) in enumerate(boots):
    print(f"  cây {ti + 1}: bootstrap {idx.tolist()}, {len(np.unique(idx))}/{N} dòng khác nhau, "
          f"lớp {np.bincount(y[idx], minlength=SO_LOP).tolist()}, seed đặc trưng {seed}")
print("Đối chiếu với src/train_random_forest.py:")
for ti, (cay, src) in enumerate(zip(trees, rf.trees_)):
    nodes = cay["nodes"]
    khop(f"cây {ti + 1} feature_", [n["chon"]["f"] if "chon" in n else -1 for n in nodes], src.feature_)
    khop(f"cây {ti + 1} threshold_", [n["chon"]["t"] if "chon" in n else np.nan for n in nodes], src.threshold_)
    khop(f"cây {ti + 1} value_", [n["counts"] for n in nodes], src.value_)
    khop(f"cây {ti + 1} impurity_", [n["imp"] for n in nodes], src.impurity_)
    khop(f"cây {ti + 1} n_node_samples_", [n["n"] for n in nodes], src.n_node_samples_)
    khop(f"cây {ti + 1} children_left_", [n["con"][0] if "chon" in n else -1 for n in nodes], src.children_left_)
    khop(f"cây {ti + 1} children_right_", [n["con"][1] if "chon" in n else -1 for n in nodes], src.children_right_)
    khop(f"cây {ti + 1} feature_importances_", cay["imp"], src.feature_importances_)
    khop(f"cây {ti + 1} lá của 8 đơn", [la_cua_don(cay, x) for x in X], src.apply(X))
seeds = np.random.SeedSequence(RS).spawn(SO_CAY)
khop("tỷ lệ dòng khác nhau trong bootstrap", [len(np.unique(idx)) / N for idx, _ in boots],
     [_fit_tree(X, y, params_so, s)[1] for s in seeds])
khop("feature_importances_ của mô hình", np.mean([c["imp"] for c in trees], axis=0), rf.feature_importances_)
khop("predict_proba Soft Voting trên 8 đơn", np.array([soft_voting(trees, x) for x in X]), rf.predict_proba(X))

# ---------------------------------------------------------------- đơn validation và hậu xử lý
val_row = val.loc[[DONG_MOI]]
assert len(val_row) == 1
x_moi = bien_doi(val_row)[0]
khop(f"predict_proba Soft Voting của đơn dòng {DONG_MOI}", soft_voting(trees, x_moi), rf.predict_proba(x_moi[None])[0])

p_raw = float(goc.predict_proba(booking_X(val_row, True))[0, 1])
p_cal_src = chot.predict_proba(booking_X(val_row, True))[0]
cal = getattr(calibrated, "calibrators", getattr(calibrated, "calibrators_", None))[0]
a, b = float(cal.a_), float(cal.b_)
eps = float(np.finfo(np.float64).eps)
p_clip = min(max(p_raw, eps), 1 - eps)
z = float(np.log(p_clip / (1 - p_clip)))
p_cal_tay = float(1 / (1 + np.exp(a * z + b)))
p_cal_tay_pair = np.array([1 - p_cal_tay, p_cal_tay])
so_huy_tay = p_cal_tay >= CANCEL_THRESHOLD
so_huy_src = bool(p_cal_src[1] >= CANCEL_THRESHOLD)
risk_low, risk_high = meta["risk_thresholds"]["low"], meta["risk_thresholds"]["high"]
muc_tay = "Cao" if p_cal_tay >= risk_high else "Thấp" if p_cal_tay <= risk_low else "Trung bình"
muc_src = str(risk_level(p_cal_src[1], risk_low, risk_high))
ma_muc = {"Thấp": 0, "Trung bình": 1, "Cao": 2}
print("Đối chiếu bước hậu xử lý với mô hình đã chốt (CalibratedClassifierCV, 100 cây):")
print(f"  đơn dòng {DONG_MOI}: p_thô = {p_raw:.6f}, z = {z:.6f}, a = {a:.10f}, b = {b:.10f}, p' = {p_cal_tay:.6f}")
khop("xác suất hiệu chỉnh của mô hình đã chốt", p_cal_tay_pair, p_cal_src)
khop("kết luận có hủy theo CANCEL_THRESHOLD", [int(so_huy_tay)], [int(so_huy_src)])
khop("mức rủi ro theo risk_thresholds trong json", [ma_muc[muc_tay]], [ma_muc[muc_src]])
print(f"  CANCEL_THRESHOLD = {CANCEL_THRESHOLD:.2f} → có hủy = {so_huy_tay}; "
      f"ngưỡng rủi ro low = {risk_low:.10f}, high = {risk_high:.10f}; mức rủi ro = {muc_tay}")

# ---------------------------------------------------------------- viết
T = TaiLieu("Dự đoán xác suất hủy với Random Forest")
D = [f"D{i + 1}" for i in range(N)]


def ten(j):
    return f"`{COT[j]}`"


def _so_g(x):
    return f"{float(x):.6g}".replace(".", ",")


def _tex_g(x):
    return f"{float(x):.6g}".replace(".", "{,}")


def _so_t(x):
    s = f"{float(x):.6g}"
    return (s + ".0" if "." not in s and "e" not in s else s).replace(".", ",")


def _tex_t(x):
    return _so_t(x).replace(",", "{,}")


def ds_don(ds, boot):
    dem = {}
    for p in ds:
        r = int(boot[p])
        dem[r] = dem.get(r, 0) + 1
    return ", ".join(D[r] + (f"×{v}" if v > 1 else "") for r, v in sorted(dem.items()))


def p_node(counts):
    return counts / counts.sum()


def ct_entropy(ky, nd):
    p = p_node(nd["counts"])
    terms = [rf"{tex(pc)} \log_2 {tex(pc)}" for pc in p if pc > 0]
    if len(terms) == 1:
        return rf"H({ky}) = 0{{,}}0000"
    return rf"H({ky}) = -" + " - ".join(terms) + rf" = {tex(nd['imp'])}"


def ct_ig(ky, nd, it):
    f, t = nd["chon"]["f"], nd["chon"]["t"]
    wl, wr = it["left"].sum(), it["right"].sum()
    tot = nd["counts"].sum()
    return (rf"IG({ky};\ {KH[f]} \le {_tex_t(t)}) = {tex(nd['imp'])} "
            rf"- \frac{{{tex(wl)}}}{{{tex(tot)}}} \times {tex(it['hl'])} "
            rf"- \frac{{{tex(wr)}}}{{{tex(tot)}}} \times {tex(it['hr'])} = {tex(it['gain'])}")


def ct_trong_so(cay):
    m0, m1 = cay["m_c"]
    w0, w1 = cay["w"]
    return (rf"w_0 = \frac{{{N}}}{{{SO_LOP} \times {m0}}} = {tex(w0)}, \qquad "
            rf"w_1 = \frac{{{N}}}{{{SO_LOP} \times {m1}}} = {tex(w1)}")


def ct_xac_suat_la(nd):
    c = nd["counts"]
    tot = c.sum()
    p = c / tot
    return (rf"p_0 = \frac{{{tex(c[0])}}}{{{tex(tot)}}} = {tex(p[0])}, \qquad "
            rf"p_1 = \frac{{{tex(c[1])}}}{{{tex(tot)}}} = {tex(p[1])}")


def hieu_kien(cay):
    cond = {0: "Gốc"}
    for k, nd in enumerate(cay["nodes"]):
        if "chon" in nd:
            c = nd["chon"]
            for cid, dau in zip(nd["con"], (r"\le", ">")):
                left = "" if k == 0 else cond[k] + "; "
                cond[cid] = f"{left}${KH[c['f']]} {dau} {_tex_t(c['t'])}$"
    return cond


COT_NUT = ["Thuộc tính", "Hai giá trị liền kề", "Ngưỡng $t$", "Trái: $W_0 / W_1$", "$H$ trái",
           "Phải: $W_0 / W_1$", "$H$ phải", "$IG$"]
RONG_NUT, CAN_NUT = "2.8,2.3,1.6,1.7,1.4,1.7,1.4,1.5", "lcrcrcrr"


def hang_ung_vien(fc, it, chon_item, nut=None):
    d = "**" if it is chon_item else ""
    return ([nut] if nut is not None else []) + [
        f"${KH[fc['f']]}$",
        f"{d}{_so_g(it['lo'])} và {_so_g(it['hi'])}{d}",
        f"{d}{_so_t(it['t'])}{d}",
        f"{so(it['left'][0])} / {so(it['left'][1])}",
        so(it["hl"]),
        f"{so(it['right'][0])} / {so(it['right'][1])}",
        so(it["hr"]),
        f"{d}{so(it['gain'])}{d}",
    ]


# ---------------------------------------------------------------- mở đầu
T.muc("Mô tả dữ liệu đầu vào")
T.doan(f"""Task 1 (Có hủy không) dự đoán xác suất một đơn đặt phòng bị hủy (`is_canceled`: 1 là hủy, 0 là không hủy) bằng Random Forest. Dữ liệu chạy tay gồm {N} đơn thật rút từ tập train của `bookings_clean` ({KHONG_HUY} không hủy, {HUY} hủy, `random_state = {HAT_GIONG}`), qua tiền xử lý của mô hình chốt (One-hot Encoding cho cột phân loại, giữ nguyên cột số) và giữ 7 đặc trưng: `lead_time` ($x_1$), `country_PRT` ($x_2$), `adr` ($x_3$), `total_of_special_requests` ($x_4$), `arrival_date_week_number` ($x_5$), `market_segment_Online TA` ($x_6$), `total_nights` ($x_7$).""")
T.ct(r"x_2 = \begin{cases} 1 & \text{nếu quốc gia là PRT} \\ 0 & \text{nếu khác} \end{cases} \qquad "
     r"x_6 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}")
T.bang(f"{N} đơn train và bảy đặc trưng sau tiền xử lý", "ct-rf-dac-trung",
       ["Đơn", "Dòng", "Quốc gia", "Phân khúc", "$x_1$", "$x_2$", "$x_3$", "$x_4$", "$x_5$", "$x_6$", "$x_7$", "$y$"],
       [[D[i], int(mau.index[i]), str(mau.country.iloc[i]), str(mau.market_segment.iloc[i]),
         *(_so_g(v) for v in X[i]), int(y[i])] for i in range(N)],
       rong="0.8,1.3,1.2,1.9,0.9,0.7,1.1,0.7,0.8,0.7,0.7,0.6", can="lrllrrrrrrrr")
params_chot = meta["params"]
m_chot, m_tay = int(float(params_chot["max_features"]) * len(ten_cot)), int(float(params_chot["max_features"]) * SO_COT)
assert (params_chot["n_estimators"], params_chot["max_features"], params_chot["criterion"], params_chot["max_depth"],
        params_chot["min_samples_split"], params_chot["min_samples_leaf"], params_chot["min_impurity_decrease"],
        params_chot["class_weight"], params_chot["voting"]) == (100, 0.33, "entropy", None, 2, 7, 0.0, "balanced", "soft")
assert all(params_so[k] == params_chot[k] for k in ("max_features", "criterion", "max_depth", "min_samples_split",
                                                    "min_impurity_decrease", "class_weight"))
T.bang("Tham số mô hình đã chốt và mô hình chạy tay", "ct-rf-tham-so",
       ["Tham số", "Mô hình đã chốt", "Chạy tay", "Ghi chú"],
       [["`n_estimators`", str(params_chot["n_estimators"]), str(SO_CAY), "Mẫu chỉ 8 đơn; giữ 3 cây để trình bày đủ ba cây"],
        ["`max_features`", f"{so(params_chot['max_features'], 2)} ($q={m_chot}$)", f"{so(params_so['max_features'], 2)} ($q={m_tay}$)",
         f"Giữ nguyên tỷ lệ 0,33; thu từ {len(ten_cot)} xuống 7 cột nên $q = \\lfloor 0{{,}}33 \\times 7 \\rfloor = {m_tay}$"],
        ["`criterion`", str(params_chot["criterion"]), str(params_so["criterion"]), "Giữ nguyên"],
        ["`max_depth`", str(params_chot["max_depth"]), str(params_so["max_depth"]), "Giữ nguyên"],
        ["`min_samples_split`", str(params_chot["min_samples_split"]), str(params_so["min_samples_split"]), "Giữ nguyên"],
        ["`min_samples_leaf`", str(params_chot["min_samples_leaf"]), str(LA_MIN), "Thu nhỏ vì mẫu chỉ 8 đơn; lá tối thiểu 7 đơn thì cây không tách được"],
        ["`min_impurity_decrease`", so(params_chot["min_impurity_decrease"], 1), so(params_so["min_impurity_decrease"], 1), "Giữ nguyên"],
        ["`class_weight`", str(params_chot["class_weight"]), str(params_so["class_weight"]), "Giữ nguyên"],
        ["`voting`", str(params_chot["voting"]), str(params_chot["voting"]), "Giữ nguyên; mô hình chốt dùng Soft Voting"],
        ["`random_state`", str(params_chot["random_state"]), str(RS),
         f"Đổi hạt giống để mỗi mẫu bootstrap của ba cây có đủ hai lớp, cả ba cây chia được và cây 1 sâu từ 3 tầng; {RS} là giá trị nhỏ nhất thỏa cả ba điều kiện"],
        ["Tập cột", f"{len(ten_cot)} đặc trưng sau tiền xử lý", "7 đặc trưng: " + ", ".join(ten(j) for j in range(SO_COT)),
         "Giữ 7 cột để tính tay; tiền xử lý và One-hot dùng đúng `prep` của mô hình chốt"],
        ["Tiền xử lý",
         f"`changeable = {str(params_chot['changeable']).lower()}`, `country_max_categories = {params_chot['country_max_categories']}`, "
         f"`agent_max_categories = {params_chot['agent_max_categories']}`, `them_dai_ly = {str(params_chot['them_dai_ly']).lower()}`, "
         f"`them_lich = {str(params_chot['them_lich']).lower()}`, `them_gia = {str(params_chot['them_gia']).lower()}`, "
         f"`them_lich_su = {str(params_chot['them_lich_su']).lower()}`",
         "Như mô hình chốt", "Không đổi"]],
       rong="1.3,2.6,2.3,4.8", can="llll")

# ---------------------------------------------------------------- Bước 1
T.doan("Các phép tính dùng số chưa làm tròn. Khi thay số đã hiển thị, chữ số cuối có thể lệch một đơn vị.")
T.doan("So với tài liệu môn học, mã nguồn mở rộng bằng trọng số lớp `class_weight = balanced`, tỷ lệ đặc trưng xét ở mỗi nút 0,33 thay cho $\\sqrt{n}$, Soft Voting và Sigmoid Calibration ở mô hình đã chốt.")
T.muc("Bước 1: Tạo mẫu bootstrap")
rows_boot = []
for ti, (idx, seed) in enumerate(boots):
    cay = trees[ti]
    dem = {}
    for r in idx:
        dem[int(r)] = dem.get(int(r), 0) + 1
    bo = ", ".join(D[r] for r in range(N) if r not in dem)
    m0, m1 = cay["m_c"]
    rows_boot.append([ti + 1, ", ".join(D[int(r)] for r in idx), bo, len(np.unique(idx)),
                      f"{len(np.unique(idx)) / N * 100:.4g}%".replace(".", ","),
                      f"{m0} / {m1}", f"{so(cay['w'][0])} / {so(cay['w'][1])}"])
T.bang("Mẫu bootstrap của ba cây", "ct-rf-bootstrap",
       ["Cây", "8 lượt rút (theo thứ tự)", "Dòng bị bỏ", "Khác nhau", "Tỷ lệ", "$m_0 / m_1$", "$w_0 / w_1$"],
       rows_boot, rong="0.7,3.6,1.3,1.0,1.0,1.0,1.8", can="clccccc")
T.doan(f"Hạt giống rút đặc trưng của 3 cây: {', '.join(str(s) for _, s in boots)}.")

# ---------------------------------------------------------------- Bước 2
T.muc("Bước 2: Dựng ba cây")
T.doan(rf"Mỗi nút rút ngẫu nhiên $q = \lfloor 0{{,}}33 \times {SO_COT} \rfloor = {m_tay}$ đặc trưng (`min_samples_leaf = {LA_MIN}`, `class_weight = balanced`):")
T.ct(r"w_c = \frac{m}{K \, m_c}, \qquad p_c(S) = \frac{W_c(S)}{W(S)}, \qquad H(S) = -\sum_{c=0}^{1} p_c \log_2 p_c \quad (0 \log_2 0 = 0)")
T.ct(r"t = \frac{a + b}{2}, \qquad IG(S, A) = H(S) - \frac{W_{\text{trái}}}{W(S)} H(S_{\text{trái}}) - \frac{W_{\text{phải}}}{W(S)} H(S_{\text{phải}})")

# --- Cây 1: đầy đủ số từng nút
cay1, boot1 = trees[0], boots[0][0]
cond1 = hieu_kien(cay1)
T.doan(f"**Cây 1** ($m_0/m_1 = {cay1['m_c'][0]}/{cay1['m_c'][1]}$, thứ tự duyệt {' → '.join(str(k) for k in cay1['thu_tu'])}):")
T.ct(ct_trong_so(cay1))
for k, nd in enumerate(cay1["nodes"]):
    p = p_node(nd["counts"])
    tot = nd["counts"].sum()
    dau = (f"**Nút {k}** ({cond1[k]}, sâu {nd['depth']}): {ds_don(nd['ds'], boot1)} ($W_0/W_1 = {so(nd['counts'][0])}/{so(nd['counts'][1])}$, $W = {so(tot)}$).")
    if "chon" in nd:
        T.doan(dau + f" Rút {', '.join(ten(f) for f in nd['feats'])}:")
        T.ct(ct_entropy(f"S_{k}", nd))
        rows = [hang_ung_vien(fc, it, nd["chon"]["item"]) for fc in nd["cands"] for it in fc["items"]]
        T.bang(f"Mọi ngưỡng hợp lệ tại nút {k} của cây 1", f"ct-rf-c1-nut{k}", COT_NUT, rows, rong=RONG_NUT, can=CAN_NUT)
        c = nd["chon"]
        ca, cb = nd["con"]
        T.doan(f"Chọn {ten(c['f'])} $\\le {_so_t(c['t'])}$ → nút {ca} ({ds_don(nd['trai'], boot1)}), nút {cb} ({ds_don(nd['phai'], boot1)}):")
        T.ct(ct_ig(f"S_{k}", nd, c["item"]))
    else:
        T.doan(dau + f" Lá ({nd['dung']}):")
        T.ct(ct_entropy(f"S_{k}", nd) + r", \qquad " + ct_xac_suat_la(nd))

# --- Cây 2 và cây 3
for so_cay in (2, 3):
    cay, boot = trees[so_cay - 1], boots[so_cay - 1][0]
    cond = hieu_kien(cay)
    r0 = cay["nodes"][0]
    T.doan(f"**Cây {so_cay}** ($m_0/m_1 = {cay['m_c'][0]}/{cay['m_c'][1]}$, thứ tự {' → '.join(str(k) for k in cay['thu_tu'])}):")
    T.ct(ct_trong_so(cay) + r", \qquad " + ct_entropy("S_0", r0))
    rows = []
    for k, nd in enumerate(cay["nodes"]):
        if "chon" in nd:
            c = nd["chon"]
            ket = f"Chọn ${KH[c['f']]} \\le {_so_t(c['t'])}$ (IG = {so(c['gain'])})"
            rut = ", ".join(f"${KH[f]}$" for f in nd["feats"])
        else:
            ket, rut = f"Lá: {nd['dung']}", "—"
        rows.append([k, cond[k], ds_don(nd["ds"], boot), f"{so(nd['counts'][0])} / {so(nd['counts'][1])}",
                     so(nd["imp"]), rut, ket])
    T.bang(f"Các nút của cây {so_cay}", f"ct-rf-c{so_cay}-nut",
           ["Nút", "Điều kiện từ gốc", "Lượt rút", "$W_0 / W_1$", "$H$", "Rút", "Kết quả"], rows,
           rong="0.9,3.3,2.3,1.8,1.3,1.5,3.8", can="cllcccl")
    rows = []
    for k, nd in enumerate(cay["nodes"]):
        if "chon" in nd:
            for fc in nd["cands"]:
                for it in fc["items"]:
                    rows.append(hang_ung_vien(fc, it, nd["chon"]["item"], nut=k))
    T.bang(f"Mọi ngưỡng hợp lệ của cây {so_cay}", f"ct-rf-c{so_cay}-nguong",
           ["Nút"] + COT_NUT, rows, rong="0.9,2.2,2.2,1.5,1.7,1.4,1.7,1.4,1.5", can="clcrcrcrr")

# ---------------------------------------------------------------- kết quả trung gian
T.muc("Kết quả trung gian: ba cây và độ quan trọng thuộc tính")
rows = [[ti + 1, f"{c['m_c'][0]} / {c['m_c'][1]}", f"{so(c['w'][0])} / {so(c['w'][1])}",
         sum(1 for n in c["nodes"] if "chon" in n), sum(1 for n in c["nodes"] if "chon" not in n),
         max(n["depth"] for n in c["nodes"]),
         ", ".join(ten(f) for f in sorted({n["chon"]["f"] for n in c["nodes"] if "chon" in n}))]
        for ti, c in enumerate(trees)]
T.bang("Ba cây của mô hình chạy tay", "ct-rf-cay",
       ["Cây", "$m_0 / m_1$", "$w_0 / w_1$", "Nút chia", "Số lá", "Sâu", "Thuộc tính chia"],
       rows, rong="0.9,1.2,2.0,1.2,1.0,0.9,4.2", can="ccccccl")
rows = []
for ti, cay in enumerate(trees):
    cond = hieu_kien(cay)
    for k, nd in enumerate(cay["nodes"]):
        if "chon" not in nd:
            p = p_node(nd["counts"])
            rows.append([ti + 1, k, cond[k], ds_don(nd["ds"], boots[ti][0]),
                         f"{so(nd['counts'][0])} / {so(nd['counts'][1])}", so(p[0]), so(p[1])])
T.bang("Các lá của ba cây", "ct-rf-la", ["Cây", "Lá", "Điều kiện từ gốc", "Lượt rút", "$W_0 / W_1$", "$p_0$", "$p_1$"],
       rows, rong="0.8,0.8,3.5,2.5,2.2,1.3,1.3", can="ccllcrr")
T.ct(r"I_j^{(t)} = \sum_{S \text{ chia theo } j} \frac{W_S}{W_\text{gốc}^{(t)}}\,IG(S), \qquad "
     r"\tilde I_j^{(t)} = \frac{I_j^{(t)}}{\sum_k I_k^{(t)}}, \qquad "
     r"\tilde I_j = \frac{1}{T}\sum_{t=1}^{T}\tilde I_j^{(t)}")
for ti, cay in enumerate(trees):
    raw_parts = []
    for j in range(SO_COT):
        if cay["dong_gop"][j] > 0:
            terms = [rf"\frac{{{tex(nd['counts'].sum())}}}{{{tex(cay['root_total'])}}} \times {tex(nd['chon']['gain'])}"
                     for nd in cay["nodes"] if "chon" in nd and nd["chon"]["f"] == j]
            raw_parts.append(rf"I_{{{j + 1}}}^{{({ti + 1})}} = " + " + ".join(terms) + rf" = {tex(cay['dong_gop'][j])}")
    if raw_parts:
        T.ct(r", \qquad ".join(raw_parts))
norm_all = []
for ti, cay in enumerate(trees):
    for j in range(SO_COT):
        if cay["dong_gop"][j] > 0:
            norm_all.append(rf"\tilde{{I}}_{{{j + 1}}}^{{({ti + 1})}} = \frac{{{tex(cay['dong_gop'][j])}}}{{{tex(cay['dong_gop'].sum())}}} = {tex(cay['imp'][j])}")
T.ct(r", \qquad ".join(norm_all[:2]))
if len(norm_all) > 2:
    T.ct(r", \qquad ".join(norm_all[2:]))
imp_mean = np.mean([c["imp"] for c in trees], axis=0)
T.bang("Độ quan trọng của bảy đặc trưng ở từng cây và trung bình", "ct-rf-quan-trong",
       ["Thuộc tính", "Cây 1", "Cây 2", "Cây 3", "Trung bình"],
       [[ten(j)] + [so(c["imp"][j]) for c in trees] + [so(imp_mean[j])] for j in range(SO_COT)],
       rong="5.8,2.0,2.0,2.0,2.4", can="lrrrr")

# ---------------------------------------------------------------- Bước 3
T.muc("Bước 3: Tổng hợp xác suất bằng Soft Voting")
T.ct(r"p_t(c \mid \text{lá}) = \frac{W_c(\text{lá})}{W(\text{lá})}, \qquad "
     r"\hat p^S(c \mid x) = \frac{1}{T}\sum_{t=1}^{T} p_t(c \mid \text{lá}_t(x))")
rows = []
for i in range(N):
    x = X[i]
    la = [la_cua_don(c, x) for c in trees]
    p1s = [xac_suat_la(c, l)[1] for c, l in zip(trees, la)]
    ps = soft_voting(trees, x)
    rows.append([D[i], *[f"{l}; {so(v)}" for l, v in zip(la, p1s)], so(ps[1]), int(ps.argmax()), int(y[i])])
T.bang("Xác suất lá và tổng hợp của ba cây trên 8 đơn train", "ct-rf-tong-hop",
       ["Đơn", "Cây 1: lá; $p_1$", "Cây 2: lá; $p_1$", "Cây 3: lá; $p_1$", "Soft $p_1$", "Nhãn", "$y$"],
       rows, rong="0.7,1.9,1.9,1.9,1.4,1.0,0.7", can="lcccccc")

# ---------------------------------------------------------------- giải thích đầu ra
T.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
r = val_row.iloc[0]
x_text = r";\; ".join(_tex_g(v) for v in x_moi)
T.doan(f"""Khi nhận một đơn mới, mô hình đưa vector đặc trưng $x$ đi từ gốc đến một lá trên từng cây để lấy xác suất hủy có trọng số $p_t(1\\mid\\text{{lá}})$, rồi lấy trung bình cộng (Soft Voting) để ra xác suất dự đoán. Ở mô hình chốt ({params_chot['n_estimators']} cây), xác suất thô tiếp tục qua Sigmoid Calibration; kết luận có hủy khi xác suất đã hiệu chỉnh từ ${tex(CANCEL_THRESHOLD, 1)}$ trở lên và mức rủi ro theo hai ngưỡng `low`/`high`. Minh họa trên đơn validation dòng {int(val_row.index[0])}: $x = [{x_text}]$ (`country` = {r.country}, `market_segment` = {r.market_segment}, `is_canceled` = {int(r.is_canceled)}).""")
for ti, cay in enumerate(trees):
    la, duong = duong_di(cay, x_moi)
    buoc = "; ".join(f"Nút {d['nut']}: ${KH[d['f']]} = {_tex_g(d['gt'])} {'\\le' if d['trai'] else '>'} {_tex_t(d['t'])}$ → nút {d['toi']}" for d in duong)
    p = xac_suat_la(cay, la)
    c = cay["nodes"][la]["counts"]
    T.doan(f"**Cây {ti + 1}:** {buoc} (lá {la}, $W_0/W_1 = {so(c[0])}/{so(c[1])}$, $p_0 = {so(p[0])}$, $p_1 = {so(p[1])}$).")
ps = soft_voting(trees, x_moi)
p1s = [xac_suat_la(c, la_cua_don(c, x_moi))[1] for c in trees]
nhan_s, nhan_that = int(ps.argmax()), int(r.is_canceled)
T.ct(rf"\hat p^S(1 \mid x) = \frac{{{tex(p1s[0])} + {tex(p1s[1])} + {tex(p1s[2])}}}{{3}} = {tex(ps[1])}, \qquad "
     rf"\hat p^S(0 \mid x) = 1 - {tex(ps[1])} = {tex(ps[0])}")
T.doan(f"Mô hình nhỏ dự đoán nhãn {nhan_s} ($p_1 = {tex(ps[1])}$); nhãn thật = {nhan_that} (mô hình nhỏ dự đoán {'đúng' if nhan_s == nhan_that else 'sai'}).")
T.doan(f"**Kết quả mô hình chốt (Sigmoid Calibration trên mô hình {params_chot['n_estimators']} cây):** với $p_\\text{{thô}} = {tex(p_raw)}$:")
T.ct(rf"a = {tex(a, 6)}, \qquad b = {tex(b, 6)}, \qquad "
     rf"\tilde p = \mathrm{{clip}}(p_\text{{thô}};\ \varepsilon;\ 1-\varepsilon) = {tex(p_clip)}, \qquad "
     rf"z = \ln\left(\frac{{{tex(p_clip)}}}{{1 - {tex(p_clip)}}}\right) = {tex(z)}")
T.ct(rf"a z + b = ({tex(a, 6)})({tex(z)}) + {tex(b, 6)} = {tex(a * z + b)}, \qquad "
     rf"p' = \sigma(-(az+b)) = \frac{{1}}{{1 + \exp({tex(a * z + b)})}} = {tex(p_cal_tay)}")
so_sanh = r"\ge" if so_huy_tay else "<"
T.doan(f"Sau hiệu chỉnh $p' = {tex(p_cal_tay)}$ ($p'_0 = {tex(1 - p_cal_tay)}$). Ngưỡng `CANCEL_THRESHOLD` = {so(CANCEL_THRESHOLD, 1)}: $p' {so_sanh} {tex(CANCEL_THRESHOLD, 1)}$ → kết luận **{'có hủy' if so_huy_tay else 'không hủy'}**. Ngưỡng rủi ro: `low` = {so(risk_low)}, `high` = {so(risk_high)} → mức **{muc_tay}**. Nhãn thật = {nhan_that}. Toàn bộ kết quả khớp `src/train_random_forest.py`, mô hình chốt và `src/huy_phong.risk_level`.")
T.ghi("xac_suat_huy")
