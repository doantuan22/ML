"""Chạy tay Random Forest (dự đoán xác suất hủy) trên 8 đơn thật của tập train, theo đúng src/train_random_forest.py.
Chạy: python bao_cao/chay_tay/nguon/xac_suat_huy.py"""
import json
import numpy as np
import pandas as pd
import sklearn

from chung import GOC, TaiLieu, doc_bang, khop, mo_hinh_chot, so, tex

from src.features import booking_X
from src.revenue import risk_level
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
DONG_MOI = 1010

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


def hard_voting(trees, x):
    phieu = []
    for c in trees:
        p = xac_suat_la(c, la_cua_don(c, x))
        phieu.append([1.0, 0.0] if p[1] <= p[0] else [0.0, 1.0])      # argmax: hòa thì lấy lớp 0
    return np.mean(phieu, axis=0)


RS, DAU_TIEN, SO_TRUOC, SAU_TRUOC = chon_random_state(X, y)
trees, boots = xay_rung(X, y, RS)
assert all("chon" in t["nodes"][0] for t in trees)

# ---------------------------------------------------------------- đối chiếu với src
params_so = dict(max_features=0.33, criterion="entropy", max_depth=MAX_DEPTH, min_samples_split=MIN_SPLIT,
                 min_samples_leaf=LA_MIN, min_impurity_decrease=MIN_IMP, class_weight="balanced")
rf = RandomForest(n_estimators=SO_CAY, voting="soft", random_state=RS, **params_so).fit(X, y)
rf_hard = RandomForest(n_estimators=SO_CAY, voting="hard", random_state=RS, **params_so).fit(X, y)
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
khop("predict_proba Hard Voting trên 8 đơn", np.array([hard_voting(trees, x) for x in X]), rf_hard.predict_proba(X))

# ---------------------------------------------------------------- đơn validation và hậu xử lý
val_row = val.loc[[DONG_MOI]]
assert len(val_row) == 1 and int(val_row.is_canceled.iloc[0]) == 0
x_moi = bien_doi(val_row)[0]
khop("predict_proba Soft Voting của đơn dòng 1010", soft_voting(trees, x_moi), rf.predict_proba(x_moi[None])[0])
khop("predict_proba Hard Voting của đơn dòng 1010", hard_voting(trees, x_moi), rf_hard.predict_proba(x_moi[None])[0])

p_raw = float(goc.predict_proba(booking_X(val_row, True))[0, 1])
p_cal_src = chot.predict_proba(booking_X(val_row, True))[0]
cal = getattr(calibrated, "calibrators", getattr(calibrated, "calibrators_", None))[0]
a, b = float(cal.a_), float(cal.b_)
eps = float(np.finfo(np.float64).eps)
p_clip = min(max(p_raw, eps), 1 - eps)
z = float(np.log(p_clip / (1 - p_clip)))
p_cal_tay = float(1 / (1 + np.exp(a * z + b)))
p_cal_tay_pair = np.array([1 - p_cal_tay, p_cal_tay])
p_truc_tiep = float(1 / (1 + np.exp(a * p_raw + b)))           # công thức cũ áp thẳng lên xác suất thô, để so
risk_low, risk_high = meta["risk_thresholds"]["low"], meta["risk_thresholds"]["high"]
muc_tay = "Cao" if p_cal_tay >= risk_high else "Thấp" if p_cal_tay <= risk_low else "Trung bình"
muc_raw = "Cao" if p_raw >= risk_high else "Thấp" if p_raw <= risk_low else "Trung bình"
muc_src = str(risk_level(p_cal_src[1], risk_low, risk_high))
ma_muc = {"Thấp": 0, "Trung bình": 1, "Cao": 2}
print("Đối chiếu bước hậu xử lý với mô hình đã chốt (CalibratedClassifierCV, 100 cây):")
print(f"  đơn dòng {DONG_MOI}: p_thô = {p_raw:.6f}, z = {z:.6f}, a = {a:.10f}, b = {b:.10f}, p' = {p_cal_tay:.6f}")
khop("xác suất hiệu chỉnh của mô hình đã chốt", p_cal_tay_pair, p_cal_src)
khop("mức rủi ro theo risk_thresholds trong json", [ma_muc[muc_tay]], [ma_muc[muc_src]])
print(f"  ngưỡng rủi ro low = {risk_low:.10f}, high = {risk_high:.10f}; mức rủi ro = {muc_tay} "
      f"(áp thẳng lên p_thô sẽ ra {p_truc_tiep:.6f}, mức {muc_raw})")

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
T.doan(f"""Random Forest dự đoán một đơn đặt phòng có bị hủy hay không (`is_canceled`: 1 là hủy, 0 là không hủy).
Mỗi cây cho xác suất hủy tại lá mà đơn rơi vào; mô hình tổng hợp các cây rồi đưa kết quả qua bước hậu xử lý
(Sigmoid Calibration và hai ngưỡng rủi ro) khi chốt. Dữ liệu chạy tay là {N} đơn thật lấy từ tập train của bảng đã
tiền xử lý `bookings_clean`, rút ngẫu nhiên {KHONG_HUY} đơn không hủy và {HUY} đơn hủy (`random_state = {HAT_GIONG}`).
Hạt giống lấy mẫu và `random_state` của mô hình chạy tay được chọn để mỗi mẫu bootstrap có đủ hai lớp và cả ba cây
đều chia được; cách chọn ghi ở Bước 1.""")
T.doan("""Các đơn đi qua đúng bước `prep` của mô hình đã chốt: cột số giữ nguyên, cột phân loại đổi sang One-hot Encoding;
bước này tạo ra 144 đặc trưng. Bản chạy tay giữ bảy đặc trưng có độ quan trọng cao nhất trong mô hình đã chốt:
`lead_time` ($x_1$), `country_PRT` ($x_2$), `adr` ($x_3$), `total_of_special_requests` ($x_4$),
`arrival_date_week_number` ($x_5$), `market_segment_Online TA` ($x_6$) và `total_nights` ($x_7$). Hai cột chỉ thị:""")
T.ct(r"x_2 = \begin{cases} 1 & \text{nếu quốc gia là PRT} \\ 0 & \text{nếu khác} \end{cases} \qquad "
     r"x_6 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}")
T.bang(f"{N} đơn train được lấy mẫu", "ct-rf-du-lieu", ["Đơn", "Dòng trong bảng", "Quốc gia", "Phân khúc", "$y$"],
       [[D[i], int(mau.index[i]), str(mau.country.iloc[i]), str(mau.market_segment.iloc[i]), int(y[i])] for i in range(N)],
       rong="1.1,1.9,1.4,2.2,0.9", can="lrllc")
T.bang(f"{N} đơn train và bảy đặc trưng sau tiền xử lý", "ct-rf-dac-trung",
       ["Đơn", "Dòng", "$x_1$", "$x_2$", "$x_3$", "$x_4$", "$x_5$", "$x_6$", "$x_7$", "$y$"],
       [[D[i], int(mau.index[i]), *(_so_g(v) for v in X[i]), int(y[i])] for i in range(N)],
       rong="0.8,1.5,1.0,0.9,1.1,1.0,1.2,0.9,1.0,0.8", can="lrrrrrrrrr")
params_chot = meta["params"]
m_chot, m_tay = int(float(params_chot["max_features"]) * len(ten_cot)), int(float(params_chot["max_features"]) * SO_COT)
T.bang("Tham số của mô hình đã chốt và của bản chạy tay", "ct-rf-tham-so", ["Tham số", "Mô hình đã chốt", "Chạy tay", "Ghi chú"], [
    ["`n_estimators`", str(params_chot["n_estimators"]), str(SO_CAY), f"Giảm vì chỉ có {N} đơn"],
    ["`max_features`", so(params_chot["max_features"], 2), "0,33",
     f"Giữ nguyên; d = {len(ten_cot)} → m = {m_chot}; d = {SO_COT} → m = ⌊0,33 × {SO_COT}⌋ = {m_tay}"],
    ["`criterion`", params_chot["criterion"], "entropy", "Giữ nguyên"],
    ["`max_depth`", str(params_chot["max_depth"]), "None", "Giữ nguyên"],
    ["`min_samples_split`", str(params_chot["min_samples_split"]), str(MIN_SPLIT), "Giữ nguyên"],
    ["`min_samples_leaf`", str(params_chot["min_samples_leaf"]), str(LA_MIN), f"Giảm vì chỉ có {N} đơn"],
    ["`class_weight`", params_chot["class_weight"], "balanced", "Giữ nguyên"],
    ["`voting`", params_chot["voting"], "soft", "Giữ nguyên"],
    ["`random_state`", str(params_chot["random_state"]), str(RS), "Chọn ở Bước 1 để mọi bootstrap có hai lớp và các cây chia được"]],
       rong="3.8,2.6,1.8,6.6")
T.doan("""Mọi phép tính dùng số chưa làm tròn, kết quả viết ra làm tròn 4 chữ số thập phân. Nếu nhân lại từ các số đã làm tròn, chữ số cuối có thể lệch 1 đơn vị.""")

# ---------------------------------------------------------------- Bước 1
T.muc("Bước 1: Tạo mẫu bootstrap")
T.doan(f"""Mã nguồn sinh hạt giống cho từng cây bằng `np.random.SeedSequence(random_state).spawn(n_estimators)`. Với mỗi hạt giống con,
cây lấy mẫu bằng `rng = np.random.default_rng(seed)` rồi `idx = rng.integers(0, len(y), size=len(y))`: mỗi cây rút $M = {N}$ lượt
có hoàn lại từ $M = {N}$ dòng train. Tiếp theo, cùng `rng` đó lấy `int(rng.integers(2**31))` làm hạt giống rút đặc trưng khi dựng cây.
Một dòng không được rút với xác suất:""")
T.ct(rf"P(\text{{không được rút}}) = \left(1 - \frac{{1}}{{M}}\right)^{{M}} = \left(\frac{{{N - 1}}}{{{N}}}\right)^{{{N}}} = {tex((1 - 1 / N) ** N)}")
T.ct(rf"E[\text{{số dòng khác nhau}}] = M\left[1 - \left(1 - \frac{{1}}{{M}}\right)^{{M}}\right] = {tex(N * (1 - (1 - 1 / N) ** N), 4)}")
T.doan(f"""Vì vậy mỗi mẫu chứa khoảng {so(100 * (1 - (1 - 1 / N) ** N), 1)}% số dòng khác nhau khi $M = {N}$, ít hơn mức 63,2% của công thức tiệm cận vì $M$ nhỏ.
Mỗi cây nhận một mẫu khác nhau nên các cây học từ dữ liệu không giống nhau. Hạt giống lấy mẫu là {HAT_GIONG};
với mẫu này, `random_state` được quét từ 0 theo điều kiện: mọi mẫu bootstrap có đủ hai lớp, cả ba cây chia được ở nút gốc và cây 1 sâu ít nhất 3 tầng
để thấy vòng lặp chia nút. Trong {RS} giá trị `random_state` từ 0 đến {RS - 1}, có {SO_TRUOC} giá trị thỏa hai điều kiện đầu và tất cả đều có cây 1 sâu tối đa {SAU_TRUOC} tầng
(giá trị nhỏ nhất là {DAU_TIEN}); {RS} là giá trị đầu tiên có cây 1 sâu 3 tầng, nên chọn `random_state = {RS}`.""")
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
       ["Cây", "8 lượt rút (theo thứ tự)", "Dòng bị bỏ", "Dòng khác nhau", "Tỷ lệ", "$m_0 / m_1$", "$w_0 / w_1$"],
       rows_boot, rong="0.7,3.6,1.3,1.1,1.0,1.0,1.8", can="clccccc")
T.doan(f"""Mẫu bootstrap nào cũng có cả hai lớp; cột $m_0 / m_1$ là số dòng không hủy / hủy trong mẫu, $w_0 / w_1$ là trọng số lớp ở Bước 2.
Hạt giống rút đặc trưng lấy tiếp từ cùng bộ sinh số lần lượt là {', '.join(str(s) for _, s in boots)}.""")
bo_c3 = ", ".join(D[r] for r in range(N) if r not in {int(v) for v in boots[2][0]})
T.doan(f"""Cột “Dòng bị bỏ” là các đơn không có mặt trong mẫu (out-of-bag); ví dụ cây 3 bỏ {bo_c3}.
Tỷ lệ dòng khác nhau tính bằng số dòng khác nhau chia cho {N}, trùng với giá trị mà `_fit_tree` của mã nguồn trả về (khop đạt).""")

# ---------------------------------------------------------------- Bước 2
T.muc("Bước 2: Dựng ba cây")
T.doan(r"""Mỗi cây dùng thuật toán Decision Tree của `src/train_decision_tree.py`. Ở mỗi nút, nếu nút chưa dừng, cây rút ngẫu nhiên
$m = \lfloor 0{,}33 \times 7 \rfloor = 2$ trong 7 đặc trưng bằng `rng.choice(7, 2, replace=False)` trên bộ sinh số có hạt giống lấy sau bootstrap,
theo thứ tự duyệt chiều sâu nhánh trái trước. Thuộc tính không có trong bảng ứng viên là thuộc tính đã rút nhưng không còn ngưỡng hợp lệ.
Trọng số lớp tính một lần trên mẫu bootstrap của cây (phần mở rộng `class_weight = "balanced"` so với tài liệu):""")
T.ct(r"w_c = \frac{m}{K \, m_c}, \qquad p_c(S) = \frac{W_c(S)}{W(S)}")
T.doan(r"""$m$ là số dòng của mẫu bootstrap ($m = 8$), $K = 2$ là số lớp, $m_c$ là số dòng lớp $c$ trong mẫu bootstrap, $W_c(S)$ là tổng trọng số
của các dòng lớp $c$ trong nút $S$ và $W(S)$ là tổng trọng số của nút. Vì mỗi dòng lớp $c$ có trọng số $w_c$, tổng trọng số của từng lớp ở nút gốc
bằng $m_c w_c = m/2 = 4$; tức là $p_c$ luôn tính theo tổng trọng số, không theo số dòng thô. Độ hỗn loạn dùng Entropy (tài liệu buổi 12, 13):""")
T.ct(r"H(S) = -\sum_{c=0}^{1} p_c \log_2 p_c, \qquad 0 \log_2 0 = 0")
T.doan(r"""Với mỗi đặc trưng, các dòng trong nút được sắp theo giá trị tăng dần; thuật toán chỉ thử ngưỡng giữa hai giá trị liền kề khác nhau
$a < b$ và yêu cầu mỗi nhánh có ít nhất `min_samples_leaf = 2` dòng. Dòng có $x_A \le t$ sang nhánh trái. Information Gain có trọng số:""")
T.ct(r"t = \frac{a + b}{2}, \qquad IG(S, A) = H(S) - \frac{W_{\text{trái}}}{W(S)} H(S_{\text{trái}}) - \frac{W_{\text{phải}}}{W(S)} H(S_{\text{phải}})")
T.doan(r"""Tại mỗi đặc trưng được rút, thuật toán lấy ngưỡng có $IG$ lớn nhất; sau đó chọn trong hai đặc trưng rút được đặc trưng có $IG$ lớn nhất
(ứng viên cùng $IG$ đứng sau không thay thế ứng viên đứng trước). Trong các bảng ngưỡng, thuộc tính ghi bằng ký hiệu $x_k$ đã định nghĩa ở Mô tả dữ liệu đầu vào;
tên đầy đủ của đặc trưng rút in ngay trước bảng. Nút chỉ chia khi $IG > 10^{-12}$. Độ quan trọng của cây được cộng dồn
$(W_S / W_\text{gốc}) \times IG$ tại các nút chia theo đặc trưng đó. Các điều kiện dừng của mã nguồn: nút thuần khiết ($H \le 10^{-12}$);
độ sâu chạm `max_depth` (ở đây `max_depth = None` nên không dừng vì độ sâu); số dòng rút $n <$ `min_samples_split` (2);
$n < 2 \times$ `min_samples_leaf` (4); hoặc không có cách chia nào làm giảm độ hỗn loạn; hoặc $(W_S / W_\text{gốc})\,IG <$ `min_impurity_decrease` (0,0). Soft Voting là phần mở rộng của mã nguồn
so với Hard Voting mặc định trong tài liệu; mô hình đã chốt đặt `voting = "soft"`, còn bước dựng cây thì hai cách không khác nhau.""")

# --- Cây 1: đầy đủ số từng nút
cay1, boot1 = trees[0], boots[0][0]
cond1 = hieu_kien(cay1)
T.doan(f"**Cây 1.** Mẫu bootstrap có {cay1['m_c'][0]} đơn không hủy và {cay1['m_c'][1]} đơn hủy, nên trọng số lớp:")
T.ct(ct_trong_so(cay1))
T.doan(f"Thứ tự xét nút theo chiều sâu, nhánh trái trước, là {' → '.join(str(k) for k in cay1['thu_tu'])}; "
       f"các lần rút đặc trưng xảy ra ở nút {', '.join(str(k) for k in cay1['lay'])} (nút gặp điều kiện dừng thì không rút).")
for k, nd in enumerate(cay1["nodes"]):
    p = p_node(nd["counts"])
    tot = nd["counts"].sum()
    dau = (f"**Nút {k}** ({cond1[k]}, độ sâu {nd['depth']}): {ds_don(nd['ds'], boot1)} — {nd['n']} lượt rút, "
           f"$W_0 = {so(nd['counts'][0])}$, $W_1 = {so(nd['counts'][1])}$, $W = {so(tot)}$; $p_0 = {so(p[0])}$, $p_1 = {so(p[1])}$.")
    if "chon" in nd:
        T.doan(dau + f""" Nút chưa dừng ($H > 10^{{-12}}$, $n = {nd['n']} \\ge 4$, `max_depth = None`). Entropy có trọng số:""")
        T.ct(ct_entropy(f"S_{k}", nd))
        T.doan(f"Đặc trưng rút ngẫu nhiên, theo thứ tự rút: {', '.join(ten(f) for f in nd['feats'])}. Mọi ngưỡng hợp lệ:")
        rows = [hang_ung_vien(fc, it, nd["chon"]["item"]) for fc in nd["cands"] for it in fc["items"]]
        T.bang(f"Mọi ngưỡng hợp lệ tại nút {k} của cây 1", f"ct-rf-c1-nut{k}", COT_NUT, rows, rong=RONG_NUT, can=CAN_NUT)
        thieu = [ten(fc["f"]) for fc in nd["cands"] if not fc["items"]]
        if thieu:
            T.doan(f"Đặc trưng {', '.join(thieu)} được rút nhưng không có ngưỡng hợp lệ (mọi cách cắt đều để một nhánh dưới 2 đơn hoặc hai giá trị liền kề bằng nhau).")
        c = nd["chon"]
        ties = [it for fc in nd["cands"] for it in fc["items"] if it is not c["item"] and abs(it["gain"] - c["gain"]) <= 1e-12]
        T.doan(f"IG lớn nhất thuộc về {ten(c['f'])} với ${KH[c['f']]} \\le {_so_t(c['t'])}$" +
               (" (ứng viên cùng IG đứng sau không thay thế ứng viên đứng trước)" if ties else "") + ":")
        T.ct(ct_ig(f"S_{k}", nd, c["item"]))
        ca, cb = nd["con"]
        T.doan(f"Nút {k} chia thành nút {ca} ({ds_don(nd['trai'], boot1)}) và nút {cb} ({ds_don(nd['phai'], boot1)}).")
    else:
        T.doan(dau + f""" Nút dừng và trở thành lá vì {nd['dung']}. Entropy có trọng số:""")
        T.ct(ct_entropy(f"S_{k}", nd))
        T.ct(ct_xac_suat_la(nd))

# --- Cây 2 và cây 3
for so_cay in (2, 3):
    cay, boot = trees[so_cay - 1], boots[so_cay - 1][0]
    cond = hieu_kien(cay)
    r0, p0 = cay["nodes"][0], p_node(cay["nodes"][0]["counts"])
    T.doan(f"**Cây {so_cay}.** Mẫu bootstrap có {cay['m_c'][0]} đơn không hủy và {cay['m_c'][1]} đơn hủy, nên trọng số lớp:")
    T.ct(ct_trong_so(cay))
    T.doan(f"Nút gốc có $W_0 = {so(r0['counts'][0])}$, $W_1 = {so(r0['counts'][1])}$, $W = {so(r0['counts'].sum())}$; "
           f"$p_0 = {so(p0[0])}$, $p_1 = {so(p0[1])}$. Entropy có trọng số:")
    T.ct(ct_entropy("S_0", r0))
    T.doan(f"Thứ tự xét nút là {' → '.join(str(k) for k in cay['thu_tu'])}; các lần rút đặc trưng xảy ra ở nút {', '.join(str(k) for k in cay['lay'])}.")
    rut_mt = "; ".join(f"nút {k}: " + ", ".join(f"{ten(f)} (${KH[f]}$)" for f in nd["feats"])
                       for k, nd in enumerate(cay["nodes"]) if "chon" in nd)
    T.doan(f"Các đặc trưng rút theo thứ tự ở từng nút: {rut_mt}.")
    rows = []
    for k, nd in enumerate(cay["nodes"]):
        if "chon" in nd:
            c = nd["chon"]
            ket = f"Chọn ${KH[c['f']]} \\le {_so_t(c['t'])}$ (IG = {so(c['gain'])})"
            rut = ", ".join(f"${KH[f]}$" for f in nd["feats"])
        else:
            ket, rut = f"Lá — {nd['dung']}", "—"
        rows.append([k, cond[k], ds_don(nd["ds"], boot), f"{so(nd['counts'][0])} / {so(nd['counts'][1])}",
                     so(nd["imp"]), rut, ket])
    T.bang(f"Các nút của cây {so_cay}", f"ct-rf-c{so_cay}-nut",
           ["Nút", "Điều kiện từ gốc", "Lượt rút", "$W_0 / W_1$", "$H$", "Đặc trưng rút", "Kết quả"], rows,
           rong="1.1,3.3,2.3,1.8,1.5,2.5,3.8", can="cllcccl")
    rows = []
    for k, nd in enumerate(cay["nodes"]):
        if "chon" in nd:
            for fc in nd["cands"]:
                for it in fc["items"]:
                    rows.append(hang_ung_vien(fc, it, nd["chon"]["item"], nut=k))
    T.bang(f"Mọi ngưỡng hợp lệ của cây {so_cay}", f"ct-rf-c{so_cay}-nguong",
           ["Nút"] + COT_NUT, rows, rong="1.0,2.5,2.2,1.5,1.7,1.5,1.7,1.5,1.5", can="clcrcrcrr")

# ---------------------------------------------------------------- kết quả trung gian
T.muc("Kết quả trung gian: ba cây của mô hình chạy tay")
rows = [[ti + 1, f"{c['m_c'][0]} / {c['m_c'][1]}", f"{so(c['w'][0])} / {so(c['w'][1])}",
         sum(1 for n in c["nodes"] if "chon" in n), sum(1 for n in c["nodes"] if "chon" not in n),
         max(n["depth"] for n in c["nodes"]),
         ", ".join(ten(f) for f in sorted({n["chon"]["f"] for n in c["nodes"] if "chon" in n}))]
        for ti, c in enumerate(trees)]
T.bang("Ba cây của mô hình chạy tay", "ct-rf-cay",
       ["Cây", "$m_0 / m_1$", "$w_0 / w_1$", "Số nút chia", "Số lá", "Độ sâu", "Thuộc tính được dùng để chia"],
       rows, rong="0.9,1.2,2.0,1.2,1.0,1.0,4.2", can="ccccccl")
rows = []
for ti, cay in enumerate(trees):
    cond = hieu_kien(cay)
    for k, nd in enumerate(cay["nodes"]):
        if "chon" not in nd:
            p = p_node(nd["counts"])
            rows.append([ti + 1, k, cond[k], ds_don(nd["ds"], boots[ti][0]),
                         f"{so(nd['counts'][0])} / {so(nd['counts'][1])}", so(p[0]), so(p[1])])
T.bang("Các lá của ba cây", "ct-rf-la", ["Cây", "Lá", "Điều kiện từ gốc", "Lượt rút", "$W_0 / W_1$", "$p_0$", "$p_1$"],
       rows, rong="0.9,0.8,3.5,2.5,2.2,1.3,1.3", can="ccllcrr")
T.doan(r"""**Độ quan trọng của thuộc tính.** Mã nguồn cộng dồn $(W_S / W_\text{gốc}) \times IG$ tại mọi nút chia theo đặc trưng $j$, chuẩn hóa từng cây về tổng 1,
rồi lấy trung bình các cây:""")
T.ct(r"I_j^{(t)} = \sum_{S \text{ chia theo } j} \frac{W_S}{W_\text{gốc}^{(t)}}\,IG(S), \qquad "
     r"\tilde I_j^{(t)} = \frac{I_j^{(t)}}{\sum_k I_k^{(t)}}, \qquad "
     r"\tilde I_j = \frac{1}{T}\sum_{t=1}^{T}\tilde I_j^{(t)}")
T.doan(r"""$W_\text{gốc}^{(t)} = m = 8$ là tổng trọng số ở nút gốc của cây $t$. Từng cây chuẩn hóa riêng, sau đó mã nguồn lấy `np.mean` trên các cây. Thay số:""")
for ti, cay in enumerate(trees):
    for j in range(SO_COT):
        if cay["dong_gop"][j] > 0:
            terms = [rf"\frac{{{tex(nd['counts'].sum())}}}{{{tex(cay['root_total'])}}} \times {tex(nd['chon']['gain'])}"
                     for nd in cay["nodes"] if "chon" in nd and nd["chon"]["f"] == j]
            T.ct(rf"I_{{{j + 1}}}^{{({ti + 1})}} = " + " + ".join(terms) + rf" = {tex(cay['dong_gop'][j])}")
for ti, cay in enumerate(trees):
    parts = [rf"\tilde{{I}}_{{{j + 1}}}^{{({ti + 1})}} = \frac{{{tex(cay['dong_gop'][j])}}}{{{tex(cay['dong_gop'].sum())}}} = {tex(cay['imp'][j])}"
             for j in range(SO_COT) if cay["dong_gop"][j] > 0]
    T.ct(r", \qquad ".join(parts))
imp_mean = np.mean([c["imp"] for c in trees], axis=0)
T.bang("Độ quan trọng của bảy đặc trưng ở từng cây và trung bình", "ct-rf-quan-trong",
       ["Thuộc tính", "Cây 1", "Cây 2", "Cây 3", "Trung bình (mô hình)"],
       [[ten(j)] + [so(c["imp"][j]) for c in trees] + [so(imp_mean[j])] for j in range(SO_COT)],
       rong="5.8,2.0,2.0,2.0,2.4", can="lrrrr")
T.doan("Thuộc tính không được chia trong cây nào có độ quan trọng 0. Vector trung bình này trùng với `feature_importances_` của `RandomForest` (khop đạt).")

# ---------------------------------------------------------------- Bước 3
T.muc("Bước 3: Tổng hợp xác suất — Soft Voting và Hard Voting")
T.doan(r"""Xác suất lớp $c$ tại lá của cây $t$ là tỷ lệ tổng trọng số lớp đó trên tổng trọng số của lá (`leaf_proba` trong mã nguồn):""")
T.ct(r"p_t(c \mid \text{lá}) = \frac{W_c(\text{lá})}{W(\text{lá})}")
T.doan(r"""Soft Voting lấy trung bình xác suất ở lá của $T$ cây. Hard Voting cho mỗi cây một phiếu theo lớp có xác suất lớn nhất tại lá rồi đếm tỷ lệ phiếu:""")
T.ct(r"\hat p^S(c \mid x) = \frac{1}{T}\sum_{t=1}^{T} p_t(c \mid \text{lá}_t(x))")
T.doan(r"""Với Hard Voting, gọi $\hat y_t(x)$ là lớp có xác suất lớn nhất của cây $t$ tại $x$ (hai lớp bằng nhau thì lấy lớp đứng trước, giống `argmax`):""")
T.ct(r"\hat p^H(c \mid x) = \frac{1}{T}\sum_{t=1}^{T}\mathbf{1}\{\hat y_t(x) = c\}")
T.doan(r"""Nhãn dự đoán là lớp có xác suất tổng hợp lớn nhất ở cả hai cách; với hai lớp, $\hat p(0 \mid x) = 1 - \hat p(1 \mid x)$.
Mô hình đã chốt dùng `voting = "soft"` (phần mở rộng của mã nguồn); Hard Voting là quy tắc trong tài liệu và là giá trị mặc định của mã nguồn, được tính thêm để so sánh.""")
rows = []
for i in range(N):
    x = X[i]
    la = [la_cua_don(c, x) for c in trees]
    p1s = [xac_suat_la(c, l)[1] for c, l in zip(trees, la)]
    ps, ph = soft_voting(trees, x), hard_voting(trees, x)
    rows.append([D[i], *[f"{l}; {so(v)}" for l, v in zip(la, p1s)], so(ps[1]), int(ps.argmax()),
                 so(ph[1]), int(ph.argmax()), int(y[i])])
T.bang("Xác suất lá và tổng hợp của ba cây trên 8 đơn train", "ct-rf-tong-hop",
       ["Đơn", "Cây 1: lá; $p_1$", "Cây 2: lá; $p_1$", "Cây 3: lá; $p_1$", "Soft $p_1$", "Nhãn Soft", "Hard $p_1$", "Nhãn Hard", "$y$"],
       rows, rong="0.7,1.8,1.8,1.8,1.3,1.1,1.3,1.1,0.7", can="lcccccccc")
khac_cc = [D[i] for i in range(N) if abs(soft_voting(trees, X[i])[1] - hard_voting(trees, X[i])[1]) > 1e-12]
khac_nhan = [D[i] for i in range(N) if soft_voting(trees, X[i]).argmax() != hard_voting(trees, X[i]).argmax()]
i_g = D.index(khac_cc[0])
ps_g, ph_g = soft_voting(trees, X[i_g]), hard_voting(trees, X[i_g])
p1_g = [xac_suat_la(c, la_cua_don(c, X[i_g]))[1] for c in trees]
T.doan(f"""Trên 8 đơn train, hai cách cho cùng nhãn ({'không có đơn nào lệch nhãn' if not khac_nhan else 'lệch nhãn ở ' + ', '.join(khac_nhan)}).
Giá trị $p_1$ khác nhau ở {', '.join(khac_cc)} vì Hard Voting chỉ tính một phiếu cho mỗi cây chọn lớp 1, còn Soft Voting giữ nguyên độ lớn xác suất ở lá;
ví dụ ở {khac_cc[0]}, ba cây có $p_1$ tại lá lần lượt là {', '.join(so(v) for v in p1_g)}, nên Hard Voting cho $p_1 = {so(ph_g[1])}$ còn Soft Voting cho $p_1 = {so(ps_g[1])}$.
Nhãn theo cả hai cách đều lấy lớp đứng trước khi hai giá trị bằng nhau.""")

# ---------------------------------------------------------------- giải thích đầu ra
T.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
r = val_row.iloc[0]
x_text = r";\; ".join(_tex_g(v) for v in x_moi)
T.doan(f"""Lấy một đơn chưa dùng để dựng cây, dòng {int(val_row.index[0])} của tập validation: `lead_time` = {_so_g(r.lead_time)},
`country` = {r.country}, `market_segment` = {r.market_segment}, `adr` = {_so_g(r.adr)}, `total_of_special_requests` = {_so_g(r.total_of_special_requests)},
`arrival_date_week_number` = {_so_g(r.arrival_date_week_number)}, `total_nights` = {_so_g(r.total_nights)}.
Sau tiền xử lý, $x = [{x_text}]$. Đơn đi qua ba cây:""")
for ti, cay in enumerate(trees):
    la, duong = duong_di(cay, x_moi)
    buoc = "; ".join(f"Nút {d['nut']}: ${KH[d['f']]} = {_tex_g(d['gt'])} {'\\le' if d['trai'] else '>'} {_tex_t(d['t'])}$ "
                     f"nên sang nhánh {'trái' if d['trai'] else 'phải'}, tới nút {d['toi']}" for d in duong)
    p = xac_suat_la(cay, la)
    c = cay["nodes"][la]["counts"]
    T.doan(f"""**Cây {ti + 1}:** {buoc}; tới lá {la}. Lá {la} có $W_0 = {so(c[0])}$, $W_1 = {so(c[1])}$, $W = {so(c.sum())}$, nên
$p_0 = {so(p[0])}$, $p_1 = {so(p[1])}$.""")
ps, ph = soft_voting(trees, x_moi), hard_voting(trees, x_moi)
p1s = [xac_suat_la(c, la_cua_don(c, x_moi))[1] for c in trees]
phieu = [int(xac_suat_la(c, la_cua_don(c, x_moi)).argmax()) for c in trees]
nhan_s, nhan_h, nhan_that = int(ps.argmax()), int(ph.argmax()), int(r.is_canceled)
T.doan(r"""Ba xác suất hủy tại lá lần lượt là các giá trị ở trên. Soft Voting:""")
T.ct(rf"\hat p^S(1 \mid x) = \frac{{{tex(p1s[0])} + {tex(p1s[1])} + {tex(p1s[2])}}}{{3}} = {tex(ps[1])}")
T.ct(rf"\hat p^S(0 \mid x) = 1 - {tex(ps[1])} = {tex(ps[0])}")
T.doan(rf"""Nhãn theo Soft Voting là {nhan_s} ({'hủy' if nhan_s else 'không hủy'}). Với Hard Voting, ba cây bỏ phiếu lần lượt cho lớp {', '.join(str(v) for v in phieu)};
tỷ lệ phiếu hủy là $\hat p^H(1 \mid x) = {sum(phieu)}/3 = {tex(ph[1])}$ và $\hat p^H(0 \mid x) = {3 - sum(phieu)}/3 = {tex(ph[0])}$,
nhãn theo Hard Voting là {nhan_h}.""")
T.doan(f"""Hai cách cho cùng nhãn {nhan_s}. Nhãn thật của đơn dòng {DONG_MOI} là {nhan_that} ({'hủy' if nhan_that else 'không hủy'}).
{'Mô hình chạy tay dự đoán đúng.' if nhan_s == nhan_that else 'Mô hình chạy tay dự đoán sai: ba cây và 8 đơn chỉ để minh họa cách tính, không dùng để đánh giá mô hình.'}""")

T.doan(f"""**Hậu xử lý của mô hình đã chốt.** Ba cây chạy tay giữ nguyên xác suất thô $p_1 = {tex(ps[1])}$; không áp hệ số hiệu chỉnh vào mô hình ba cây.
Mô hình đã chốt là `CalibratedClassifierCV` (`method = "sigmoid"`) bọc `FrozenEstimator` của pipeline `prep` + `RandomForest`
({params_chot['n_estimators']} cây, {len(ten_cot)} đặc trưng, `min_samples_leaf = {params_chot['min_samples_leaf']}`, `class_weight = "balanced"`, `voting = "soft"`).
Trong `src/finalize.py`, vì `class_weight = "balanced"` làm xác suất thô lệch so với tỷ lệ hủy thật, mô hình được hiệu chỉnh trên tập validation bằng
`CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")`. Từ mô hình nạp được, lấy pipeline gốc qua
`calibrated_classifiers_[0].estimator.estimator` (lớp bọc ngoài là `FrozenEstimator`). Hai hệ số lưu trong calibrator:""")
T.ct(rf"a = {tex(a, 6)}, \qquad b = {tex(b, 6)}")
T.doan(f"""Với chính đơn dòng {DONG_MOI}, pipeline gốc của mô hình đã chốt (Random Forest {params_chot['n_estimators']} cây, {len(ten_cot)} đặc trưng)
cho xác suất thô của lớp hủy $p_\\text{{thô}} = {tex(p_raw)}$ (đây là $p_\\text{{thô}}$ của mô hình đã chốt, không phải $p_1 = {tex(ps[1])}$ của ba cây chạy tay).
Kiểm tra mã nguồn `sklearn.calibration` (scikit-learn {sklearn.__version__}): với `predict_proba` và `method = "sigmoid"`, `_get_calibration_logits` gọi `_ensure_logits`,
chặn xác suất vào $[\\varepsilon, 1 - \\varepsilon]$ rồi lấy logit $z = \\ln\\left(\\frac{{\\tilde p}}{{1 - \\tilde p}}\\right)$ trước khi đưa vào calibrator;
vì vậy hệ số không áp trực tiếp lên xác suất thô. Với $0 < p_\\text{{thô}} < 1$, phép chặn không đổi giá trị:""")
T.ct(rf"\tilde p = \mathrm{{clip}}(p_\text{{thô}}, \varepsilon, 1-\varepsilon) = {tex(p_clip)}, \qquad "
     rf"z = \ln\left(\frac{{{tex(p_clip)}}}{{1 - {tex(p_clip)}}}\right) = {tex(z)}")
T.ct(rf"a z + b = ({tex(a, 6)})({tex(z)}) + {tex(b, 6)} = {tex(a * z + b)}")
T.ct(rf"p' = \sigma(-(az+b)) = \frac{{1}}{{1 + \exp({tex(a * z + b)})}} = {tex(p_cal_tay)}")
T.doan(f"""Xác suất sau hiệu chỉnh của lớp hủy là $p' = {tex(p_cal_tay)}$, lớp không hủy $p'_0 = 1 - p' = {tex(1 - p_cal_tay)}$.
Hai giá trị này khớp với `predict_proba` của mô hình đã chốt (khop đạt). Nếu áp công thức trực tiếp lên $p_\\text{{thô}}$ mà không qua logit sẽ ra {so(p_truc_tiep)},
lệch khỏi mô hình đã chốt, nên bước lấy logit phải kiểm tra đúng theo mã nguồn.""")
T.doan(f"""Trong `models/final/xac_suat_huy__random_forest.json`, `risk_thresholds` có `low` = {so(risk_low)} và `high` = {so(risk_high)}.
Hàm `risk_level` của `src/revenue.py` gán mức Cao khi $p' \\ge$ `high`, mức Thấp khi $p' \\le$ `low`, còn lại là Trung bình.
Vì $p' = {tex(p_cal_tay)} \\le {tex(risk_low)}$, đơn dòng {DONG_MOI} có mức rủi ro **{muc_tay}**. Nếu so ngưỡng với xác suất thô {so(p_raw)} (chưa hiệu chỉnh) thì đơn này rơi vào mức {muc_raw},
nên phép hiệu chỉnh làm đổi mức rủi ro; ứng dụng dùng xác suất đã hiệu chỉnh.""")
T.doan(f"""Khi chạy `RandomForest` của `src/train_random_forest.py` trên cùng 8 đơn và tham số (3 cây, `max_features = 0,33`, `criterion = entropy`,
`max_depth = None`, `min_samples_split = 2`, `min_samples_leaf = 2`, `class_weight = balanced`, `voting = soft`, `random_state = {RS}`),
`feature_`, `threshold_`, `value_`, `impurity_`, `n_node_samples_`, `children_left_`, `children_right_` của từng cây, tỷ lệ dòng khác nhau trong mỗi mẫu bootstrap,
`predict_proba` (Soft Voting và Hard Voting), `feature_importances_` và lá của từng đơn đều trùng với kết quả tính tay; công thức Sigmoid Calibration theo logit ở trên cũng khớp `predict_proba` của mô hình đã chốt.""")
T.ghi("xac_suat_huy")
