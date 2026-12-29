"""Chạy tay Logistic Regression (nhận diện đánh giá khẩn) trên 6 đánh giá thật của tập train, theo đúng src/train_logistic.py.
Chạy: python bao_cao/chay_tay/nguon/review_khan.py"""
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from chung import GOC, TaiLieu, doc_bang, khop, mo_hinh_chot, nguyen, so, tex, vec

from src.features import tfidf_vectorizer
from src.train_logistic import ConvergenceWarning, LogisticRegressionGD
from src.config import URGENT_RECALL

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------------------------------------------------------------- dữ liệu
DONG = sorted([55150, 64311, 136387, 19588, 108210, 137991])
BANG = doc_bang("reviews")
TRAIN, VAL = BANG[BANG.split == "train"], BANG[BANG.split == "val"]
MAU = TRAIN.loc[DONG]
N = len(MAU)
y_raw = MAU.urgent.to_numpy()

assert (MAU.split == "train").all()
assert set(y_raw) == {0, 1}
MIN_TU, MAX_TU = 5, 15
so_tu = MAU.Review.str.split().str.len()
assert so_tu.between(MIN_TU, MAX_TU).all(), so_tu.tolist()
assert MAU.Review.str.isascii().all()
N_U, N_K = int(np.sum(y_raw == 1)), int(np.sum(y_raw == 0))
assert N_U > 0 and N_K > 0

INFO = json.loads((GOC / "models" / "final" / "review_khan__logistic.json").read_text(encoding="utf-8"))
P = INFO["params"]
MAXF, BATCH = 4, 3
LR, SCHEDULE = float(P["learning_rate"]), P["lr_schedule"]
MU, ALPHA, TOL = float(P["momentum"]), float(P["alpha"]), float(P["tol"])
NI, EPOCHS, RS = int(P["n_iter_no_change"]), int(P["epochs"]), int(P["random_state"])
MIN_DF, NGRAM_MAX, SUBLINEAR = int(P["min_df"]), int(P["ngram_max"]), bool(P["sublinear_tf"])
L1_RATIO, CLASS_WEIGHT = float(P["l1_ratio"]), P["class_weight"]
FIT_INTERCEPT, SHUFFLE = bool(P["fit_intercept"]), bool(P["shuffle"])
assert (LR, SCHEDULE, MU, ALPHA, TOL, NI, EPOCHS, RS, MIN_DF, NGRAM_MAX, SUBLINEAR, L1_RATIO,
        CLASS_WEIGHT, FIT_INTERCEPT, SHUFFLE) == (0.5, "adaptive", 0.9, 1e-5, 1e-4, 5, 200, 42, 2, 2, True,
                                                  0.0, None, True, True)

# ---------------------------------------------------------------- tính tay: TF-IDF
RE_TU = re.compile(r"(?u)\b\w\w+\b")


def dem_tu(doc, ngram_max):
    """Đếm từ đơn và cụm từ (mặc định của TfidfVectorizer: chữ thường, token >= 2 ký tự)."""
    toks = RE_TU.findall(str(doc).lower())
    c = {}
    for t in toks:
        c[t] = c.get(t, 0) + 1
    for n in range(2, ngram_max + 1):
        for i in range(len(toks) - n + 1):
            term = " ".join(toks[i:i + n])
            c[term] = c.get(term, 0) + 1
    return c


def fit_tfidf_tay(docs, max_features, min_df, ngram_max, sublinear_tf):
    m = len(docs)
    dem = [dem_tu(d, ngram_max) for d in docs]
    df = {}
    for c in dem:
        for t in c:
            df[t] = df.get(t, 0) + 1
    terms = sorted(t for t in df if df[t] >= min_df)          # min_df tính theo số đánh giá chứa từ (df)
    if len(terms) > max_features:                              # giữ từ có tổng tf thô lớn nhất, như _limit_features
        tfs = np.array([sum(c.get(t, 0) for c in dem) for t in terms])
        giu = set(terms[i] for i in (-tfs).argsort()[:max_features])
        terms = sorted(giu)
    idf = np.array([np.log((1 + m) / (1 + df[t])) + 1.0 for t in terms], float)
    X = np.zeros((m, len(terms)))
    for d, c in enumerate(dem):
        for j, t in enumerate(terms):
            tf = c.get(t, 0)
            if tf > 0:
                X[d, j] = (1.0 + np.log(tf) if sublinear_tf else float(tf)) * idf[j]
        nrm = np.sqrt(np.sum(X[d] ** 2))
        if nrm > 0:
            X[d] /= nrm
    return {"X": X, "vocab": terms, "idf": idf, "df": df, "dem": dem}


def bien_doi_tfidf_tay(docs, vocab, idf, ngram_max, sublinear_tf):
    """Biến đổi đánh giá mới bằng từ vựng và idf đã học (không fit lại)."""
    X = np.zeros((len(docs), len(vocab)))
    for d, doc in enumerate(docs):
        c = dem_tu(doc, ngram_max)
        for j, t in enumerate(vocab):
            tf = c.get(t, 0)
            if tf > 0:
                X[d, j] = (1.0 + np.log(tf) if sublinear_tf else float(tf)) * idf[j]
        nrm = np.sqrt(np.sum(X[d] ** 2))
        if nrm > 0:
            X[d] /= nrm
    return X


TF = fit_tfidf_tay(list(MAU.Review), MAXF, MIN_DF, NGRAM_MAX, SUBLINEAR)
X_tay, VOCAB, IDF, DF, DEM = TF["X"], TF["vocab"], TF["idf"], TF["df"], TF["dem"]
VEC = tfidf_vectorizer(max_features=MAXF, min_df=MIN_DF, ngram_max=NGRAM_MAX, sublinear_tf=SUBLINEAR)
X_src = VEC.fit_transform(list(MAU.Review))
X_src_dense = X_src.toarray()

print("Đối chiếu TF-IDF với src/features.py (tfidf_vectorizer):")
assert list(VOCAB) == list(VEC.get_feature_names_out())
print(f"  khớp  từ vựng {list(VOCAB)}")
khop("idf", IDF, VEC.idf_)
khop("ma trận TF-IDF của 6 đánh giá", X_tay, X_src_dense)

# ---------------------------------------------------------------- tính tay: Logistic Regression
def sigmoid_tay(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def huan_luyen_tay(X, y_raw, learning_rate, lr_schedule, epochs, batch_size, momentum, n_iter_no_change, tol,
                   random_state, alpha, l1_ratio, fit_intercept=True, shuffle=True, power_t=0.5,
                   early_stopping=False, validation_fraction=0.1, class_weight=None):
    if early_stopping:
        raise NotImplementedError("bản chạy tay chỉ cài nhánh early_stopping = False như mô hình đã chốt")
    if class_weight is not None:
        raise NotImplementedError("bản chạy tay chỉ cài class_weight = None như mô hình đã chốt")
    classes = np.unique(y_raw)
    y = (y_raw == classes[1]).astype(float)
    m, n = X.shape
    w, b = np.zeros(n), 0.0
    vw, vb = np.zeros(n), 0.0
    rng = np.random.default_rng(random_state)
    lr = learning_rate
    hist = {"epoch": [], "lr": [], "loss_train": [], "objective": []}
    best, best_w, best_b, no_improve, best_epoch = np.inf, w.copy(), b, 0, 0
    converged, diverged = False, False
    vong = []
    for epoch in range(epochs):
        if lr_schedule == "invscaling":
            lr = learning_rate / (epoch + 1) ** power_t
        order = rng.permutation(m) if shuffle else np.arange(m)
        batches = []
        for start in range(0, m, batch_size):
            idx = order[start:start + batch_size]
            xb, yb = X[idx], y[idx]
            z = xb @ w + b
            p = sigmoid_tay(z)
            e = p - yb
            mb = len(yb)
            p_clip = np.clip(p, 1e-15, 1 - 1e-15)
            bce = float(-np.sum(yb * np.log(p_clip) + (1 - yb) * np.log(1 - p_clip)) / mb)
            dw = (xb.T @ e) / mb + alpha * (1.0 - l1_ratio) * w
            db = np.sum(e) / mb
            rec = {"idx": idx.copy(), "y": y_raw[idx].copy(), "x": xb.copy(), "z": z.copy(), "p": p.copy(),
                   "e": e.copy(), "bce": bce, "mb": mb, "dw": dw.copy(), "db": float(db),
                   "w_truoc": w.copy(), "b_truoc": float(b), "vw_truoc": vw.copy(), "vb_truoc": float(vb)}
            vw = momentum * vw - lr * dw
            w = w + vw
            if fit_intercept:
                vb = momentum * vb - lr * db
                b = b + vb
            if l1_ratio > 0:
                w = np.sign(w) * np.maximum(np.abs(w) - lr * alpha * l1_ratio, 0.0)
            rec.update({"vw": vw.copy(), "vb": float(vb), "w": w.copy(), "b": float(b)})
            batches.append(rec)
        logits = X @ w + b
        p_all = np.clip(sigmoid_tay(logits), 1e-15, 1 - 1e-15)
        loss = float(-np.sum(y * np.log(p_all) + (1 - y) * np.log(1 - p_all)) / m)
        reg = alpha * (0.5 * (1 - l1_ratio) * np.sum(w ** 2) + l1_ratio * np.sum(np.abs(w)))
        obj = loss + reg
        hist["epoch"].append(epoch + 1)
        hist["lr"].append(float(lr))
        hist["loss_train"].append(loss)
        hist["objective"].append(float(obj))
        entry = {"epoch": epoch + 1, "order": order.copy(), "batches": batches, "lr": float(lr),
                 "z_all": logits, "p_all": sigmoid_tay(logits), "y": y.copy(), "loss": loss, "reg": float(reg),
                 "obj": float(obj), "w": w.copy(), "b": float(b), "cai_thien": False, "best": float(best),
                 "no_improve": int(no_improve), "giam_lr": False, "lr_after": float(lr), "dung": "",
                 "best_epoch": best_epoch}
        if not np.isfinite(obj) or obj > 1e12:
            diverged = True
            entry["dung"] = "phân kỳ"
            vong.append(entry)
            break
        cai_thien = obj < best - tol
        entry["cai_thien"] = bool(cai_thien)
        if cai_thien:
            best, best_w, best_b, no_improve, best_epoch = obj, w.copy(), b, 0, epoch + 1
        else:
            no_improve += 1
        entry["best"] = float(best)
        entry["no_improve"] = int(no_improve)
        entry["best_epoch"] = best_epoch
        if no_improve >= n_iter_no_change:
            if lr_schedule == "adaptive" and lr / 5 > 1e-6:
                lr = lr / 5
                no_improve = 0
                entry["giam_lr"] = True
                entry["lr_after"] = float(lr)
                vong.append(entry)
                continue
            converged = True
            entry["dung"] = "dừng"
            vong.append(entry)
            break
        vong.append(entry)
    if diverged:
        w, b = best_w, best_b
    return {"w": w, "b": b, "coef_": w[None, :], "intercept_": np.array([b]), "history_": hist,
            "n_iter_": len(hist["epoch"]), "best_epoch_": best_epoch, "converged_": converged,
            "diverged_": diverged, "vong": vong, "best": float(best), "best_w": best_w, "best_b": best_b,
            "classes_": classes}


def tham_so(epochs):
    return dict(learning_rate=LR, lr_schedule=SCHEDULE, power_t=P["power_t"], epochs=epochs, batch_size=BATCH,
                momentum=MU, early_stopping=bool(P["early_stopping"]), validation_fraction=P["validation_fraction"],
                n_iter_no_change=NI, tol=TOL, fit_intercept=FIT_INTERCEPT, shuffle=SHUFFLE, random_state=RS,
                alpha=ALPHA, l1_ratio=L1_RATIO, class_weight=CLASS_WEIGHT)


def mo_hinh_src(epochs):
    return LogisticRegressionGD(**tham_so(epochs)).fit(X_src, y_raw)


def doi_chieu_tay(ep):
    tay = huan_luyen_tay(X_tay, y_raw, **tham_so(ep))
    may = mo_hinh_src(ep)
    khop(f"epochs = {ep}: history['epoch']", tay["history_"]["epoch"], may.history_["epoch"])
    khop(f"epochs = {ep}: history['lr']", tay["history_"]["lr"], may.history_["lr"])
    khop(f"epochs = {ep}: history['loss_train']", tay["history_"]["loss_train"], may.history_["loss_train"])
    khop(f"epochs = {ep}: history['objective']", tay["history_"]["objective"], may.history_["objective"])
    khop(f"epochs = {ep}: coef_", tay["coef_"], may.coef_)
    khop(f"epochs = {ep}: intercept_", tay["intercept_"], may.intercept_)
    khop(f"epochs = {ep}: n_iter_", tay["n_iter_"], may.n_iter_)
    khop(f"epochs = {ep}: best_epoch_", tay["best_epoch_"], may.best_epoch_)
    khop(f"epochs = {ep}: converged_", tay["converged_"], may.converged_)
    p_tay = np.column_stack([1 - sigmoid_tay(X_tay @ tay["w"] + tay["b"]), sigmoid_tay(X_tay @ tay["w"] + tay["b"])])
    khop(f"epochs = {ep}: predict_proba trên 6 đánh giá train", p_tay, may.predict_proba(X_src))
    return tay, may


print("Đối chiếu Logistic Regression với src/train_logistic.py (LogisticRegressionGD):")
TAY_FULL, MAY_FULL = doi_chieu_tay(200)
TAY_1, _ = doi_chieu_tay(1)
TAY_2, _ = doi_chieu_tay(2)
TL = TAY_FULL
VONG = TL["vong"]
assert TL["n_iter_"] == MAY_FULL.n_iter_
assert TL["best_epoch_"] == MAY_FULL.best_epoch_

# ---------------------------------------------------------------- đầu ra: một đánh giá validation
HANG_VAL = 149319
assert HANG_VAL in VAL.index
R_VAL = VAL.loc[HANG_VAL]
assert MIN_TU <= len(R_VAL.Review.split()) <= MAX_TU
assert R_VAL.Review.isascii()
X_VAL_TAY = bien_doi_tfidf_tay([R_VAL.Review], VOCAB, IDF, NGRAM_MAX, SUBLINEAR)
X_VAL_SRC = VEC.transform([R_VAL.Review])
khop("TF-IDF của đánh giá validation", X_VAL_TAY, X_VAL_SRC.toarray())
z_val = float((X_VAL_TAY @ TL["w"] + TL["b"])[0])
p_val = float(sigmoid_tay(z_val))
nhan_val = int(p_val >= 0.5)
khop("z của đánh giá validation", z_val, MAY_FULL.decision_function(X_VAL_SRC)[0])
khop("predict_proba của mô hình nhỏ trên đánh giá validation",
     np.array([1 - p_val, p_val]), MAY_FULL.predict_proba(X_VAL_SRC)[0])
khop("nhãn dự đoán của mô hình nhỏ trên đánh giá validation", nhan_val,
     int(MAY_FULL.predict(X_VAL_SRC)[0]))

CHOT = mo_hinh_chot("review_khan__logistic")
P_CHOT = float(CHOT.predict_proba(pd.Series([R_VAL.Review]))[0, 1])
NHAN_CHOT = int(CHOT.predict(pd.Series([R_VAL.Review]))[0])
NGUONG_CHOT = float(INFO["threshold"])
VAL_JSON = INFO["val"]
N1_VAL = int(round(VAL_JSON["n"] * VAL_JSON["positive_rate"]))
K_VAL = int(np.ceil(URGENT_RECALL * N1_VAL))
assert R_VAL.urgent == 1

# ---------------------------------------------------------------- định dạng
D = [f"Đ{i + 1}" for i in range(N)]
Y = [int(v) for v in y_raw]


def so_lr(x):
    s = so(float(x), 10).rstrip("0").rstrip(",")
    return s if s else "0"


def ds_ten(idx):
    return ", ".join(D[int(i)] for i in idx)


def co_tu(t):
    """Các đánh giá trong mẫu chứa từ t."""
    return ", ".join(D[i] for i in range(N) if DEM[i].get(t, 0) > 0)


def vec_math(v, d=4):
    return f"${vec(v, d)}$"


def gt_text(v):
    if v is None:
        return "None"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and v != int(v):
        if v < 1e-3:
            return so(v, 5)
        return so(v, 4).rstrip("0").rstrip(",")
    return str(int(v)) if isinstance(v, (int, float)) and float(v) == int(v) else str(v)


# các đại lượng dùng lại khi viết
V1, V2 = VONG[0]["batches"], VONG[1]["batches"]
E1, E2 = VONG[0], VONG[1]
B1_1, B1_2 = V1[0], V1[1]
B2_1, B2_2 = V2[0], V2[1]
TD = next(i for i in range(N) if DEM[i].get("not", 0) > 0 and DEM[i].get("dirty", 0) > 0)   # Đ2 = dòng 55150
TD6 = next(i for i in range(N) if DEM[i].get("great", 0) >= 3)                               # Đ6 = dòng 137991
TD5 = next(i for i in range(N) if DEM[i].get("dirty", 0) > 0 and DEM[i].get("old", 0) > 0
           and DEM[i].get("not", 0) == 0)                                                    # Đ5 = dòng 136387
TD3 = next(i for i in range(N) if [t for t in VOCAB if DEM[i].get(t, 0) > 0] == ["not"])      # Đ3 = dòng 64311
TERM = VOCAB
TD_TF = [DEM[TD].get(t, 0) for t in TERM]
TD_KHAC_0 = int(sum(1 for v in TD_TF if v > 0))
TD_RAW = np.array([(1 + np.log(DEM[TD].get(t, 0))) * IDF[j] if DEM[TD].get(t, 0) > 0 else 0.0
                   for j, t in enumerate(TERM)])
TD_NORM = float(np.sqrt(np.sum(TD_RAW ** 2)))
TF6 = DEM[TD6].get("great", 0)
GREAT_SUB = 1 + np.log(TF6) if TF6 > 0 else 0.0
IDF_GREAT = float(IDF[TERM.index("great")])
NF = len(VOCAB)
W0 = np.zeros(NF)
V0 = np.zeros(NF)
K_GREAT = [i for i in range(N) if DEM[i].get("great", 0) > 0]
K_U = [i for i in range(N) if y_raw[i] == 1]
K_KHONG = [i for i in range(N) if y_raw[i] == 0]


def bce_mini_ct(b):
    """Công thức BCE thay số cho một mini-batch (dùng y để chọn ln ŷ hay ln(1-ŷ))."""
    terms = []
    for k in range(len(b['y'])):
        if int(b['y'][k]) == 1:
            terms.append(r"\ln " + tex(b['p'][k]))
        else:
            terms.append(r"\ln(1 - " + tex(b['p'][k]) + ")")
    return (r"BCE = -\frac{1}{" + str(b['mb']) + r"}\left[" + " + ".join(terms)
            + r"\right] = " + tex(b['bce']))

# ---------------------------------------------------------------- viết .md
T = TaiLieu("Nhận diện đánh giá khẩn với Logistic Regression")

T.muc("Mô tả dữ liệu đầu vào")
T.doan(f"""Bài toán dự đoán một đánh giá khách sạn có cần phản hồi gấp hay không: nhãn nhị phân `urgent`, bằng 1 khi
`Rating ≤ 2` (theo `URGENT_MAX_RATING = 2` trong `src/config.py`) và bằng 0 khi ngược lại. Mô hình biến mỗi đánh giá
thành vector TF-IDF theo `tfidf_vectorizer` của dự án rồi phân loại bằng Logistic Regression.""")
T.doan(f"""Dữ liệu chạy tay là {N} đánh giá thật lấy từ tập train của bảng đã tiền xử lý `reviews_clean` (`doc_bang('reviews')`),
ở các dòng {", ".join(str(i) for i in DONG)}. Cách chọn: lọc các đánh giá tiếng Anh ngắn (khoảng {MIN_TU}–{MAX_TU} từ) của tập train
có cả hai nhãn `urgent`, rồi chọn thủ công {N_U} đánh giá khẩn (chứa `dirty`, `not`, `old`) và {N_K} đánh giá không khẩn (chứa
`great`) sao cho khi gọi `tfidf_vectorizer(min_df=2, max_features=4, ngram_max=2, sublinear_tf=True)` trên đúng
{N} đánh giá này, sau bước lọc `min_df = {MIN_DF}` chỉ còn các từ mang nghĩa `dirty`, `great`, `not`, `old` (không từ dừng nào
và không cụm 2 từ nào xuất hiện trong từ {MIN_DF} đánh giá trở lên). Vì vậy `max_features = {MAXF}` giữ đúng {NF} từ đó, không
phải cắt từ nào và cũng không có chỗ hòa tần suất ở biên. Đây là cách chọn có chủ đích để minh họa, không phải rút ngẫu nhiên.""")
T.bang(f"{N} đánh giá train dùng cho bản chạy tay", "ct-lr-du-lieu",
       ["Mã", "Dòng trong bảng", "Review (nguyên văn)", "Số từ", "`Rating`", "`urgent`"],
       [[D[i], MAU.index[i], MAU.Review.iloc[i], so(so_tu.iloc[i], 0), MAU.Rating.iloc[i], Y[i]] for i in range(N)],
       rong="1.15,1.5,9.3,1.05,1.5,1.5", can="cllrcc")
T.doan("""Mỗi đánh giá đi qua đúng phép biến đổi TF-IDF của mô hình đã chốt: `ngram_max = 2` (từ đơn và cụm 2 từ),
`min_df = 2`, `max_features = 4`, `sublinear_tf = True`. Mã nguồn không đặt `stop_words`, nên các từ phủ định như `not`
được giữ lại. Bảng tham số dưới đây lấy cột “Mô hình đã chốt” từ `models/final/review_khan__logistic.json`; bản chạy
tay khác mô hình đã chốt ở `max_features` (giảm còn 4 vì chỉ có 6 đánh giá) và `batch_size` (giảm còn 3 để chia
6 đánh giá thành 2 mini-batch).""")
CAC_TS = ["max_features", "min_df", "ngram_max", "sublinear_tf", "learning_rate", "lr_schedule", "power_t",
          "epochs", "batch_size", "momentum", "early_stopping", "validation_fraction", "n_iter_no_change", "tol",
          "fit_intercept", "shuffle", "random_state", "alpha", "l1_ratio", "class_weight"]
GHI_CHU_TS = {
    "max_features": f"Giảm còn {MAXF} vì chỉ có {N} đánh giá, giữ đủ 4 từ mang nghĩa",
    "min_df": None, "ngram_max": "Giữ nguyên: từ đơn và cụm 2 từ",
    "sublinear_tf": "Giữ nguyên: tf thay bằng 1 + ln(tf)",
    "learning_rate": None, "lr_schedule": "Giữ nguyên: chia η cho 5 khi J ngừng giảm",
    "power_t": "Không dùng vì `lr_schedule = adaptive`",
    "epochs": f"Giữ nguyên; mã nguồn dừng sớm ở epoch {TL['n_iter_']}",
    "batch_size": f"Giảm còn {BATCH}; {N} đánh giá chia thành {N // BATCH} mini-batch",
    "momentum": None, "early_stopping": "Giữ nguyên: không tách holdout",
    "validation_fraction": "Không dùng vì `early_stopping = false`",
    "n_iter_no_change": None, "tol": None, "fit_intercept": "Giữ nguyên: có học hệ số chặn b",
    "shuffle": "Giữ nguyên: xáo trộn đầu mỗi epoch", "random_state": "Hạt giống của `np.random.default_rng`",
    "alpha": "Giữ nguyên: phạt L2, J thêm (α/2)Σw²", "l1_ratio": "Giữ nguyên: chỉ L2, không soft-threshold",
    "class_weight": "Mỗi đánh giá có trọng số 1",
}
dong_ts = []
for k in CAC_TS:
    model_v = gt_text(P[k])
    if k == "max_features":
        model_v, tay_v = nguyen(P[k]), str(MAXF)
    elif k == "batch_size":
        model_v, tay_v = nguyen(P[k]), str(BATCH)
    else:
        tay_v = model_v
    if k == "alpha":
        model_v = tay_v = so(P[k], 5)
    elif k == "tol":
        model_v = tay_v = so(P[k], 4)
    elif k == "learning_rate":
        model_v = tay_v = so(P[k], 1)
    elif k == "momentum":
        model_v = tay_v = so(P[k], 1)
    elif k == "power_t":
        model_v = tay_v = so(P[k], 1)
    elif k == "validation_fraction":
        model_v = tay_v = so(P[k], 1)
    elif k == "l1_ratio":
        model_v = tay_v = so(P[k], 0)
    dong_ts.append([f"`{k}`", model_v, tay_v, GHI_CHU_TS[k] or "Giữ nguyên"])
T.bang("Tham số của mô hình đã chốt và của bản chạy tay", "ct-lr-tham-so",
       ["Tham số", "Mô hình đã chốt", "Chạy tay", "Ghi chú"], dong_ts, rong="4.2,2.6,2.2,6.6", can="lccc")
T.doan("""Mọi phép tính dùng số chưa làm tròn; kết quả viết ra bốn chữ số thập phân (riêng loss và J viết sáu chữ số
vì các giá trị này nhỏ). Nếu nhân lại từ các số đã làm tròn, chữ số cuối có thể lệch 1 đơn vị.""")

# ---------------------------------------------------------------- Tiền xử lý TF-IDF
T.muc("Tiền xử lý: TF-IDF")
T.doan(f"""`tfidf_vectorizer` gọi `TfidfVectorizer` của scikit-learn với `min_df = {MIN_DF}`, `max_features = {MAXF}`,
`ngram_range = (1, {NGRAM_MAX})`, `sublinear_tf = {str(SUBLINEAR).lower()}`, giữ mặc định `smooth_idf = True`,
`norm = 'l2'`, `use_idf = True`. Mặc định của sklearn tách chữ thường theo mẫu `(?u)\\b\\w\\w+\\b` (token có ít nhất
2 ký tự chữ/số), rồi ghép các cặp từ liền nhau thành cụm {NGRAM_MAX} từ. Gọi $m = {N}$ là số đánh giá, $df_t$ là số đánh giá chứa
từ hoặc cụm $t$, và $tf_{{t,d}}$ là số lần $t$ xuất hiện trong đánh giá $d$:""")
T.ct(r"tf_{t,d} = \text{số lần } t \text{ xuất hiện trong đánh giá } d")
T.ct(r"\bar{tf}_{t,d} = \begin{cases} 1 + \ln(tf_{t,d}) & \text{nếu } tf_{t,d} > 0 \\ 0 & \text{nếu } tf_{t,d} = 0 \end{cases}")
T.ct(r"idf_t = \ln\left(\frac{1 + m}{1 + df_t}\right) + 1")
T.ct(r"x_{t,d} = \frac{\bar{tf}_{t,d} \cdot idf_t}{\sqrt{\sum_{k} \left(\bar{tf}_{k,d} \cdot idf_k\right)^2}}")
T.doan(f"""Ở đây $\\bar{{tf}}_{{t,d}} = 1 + \\ln(tf_{{t,d}})$ là công thức `sublinear_tf = True`: số lần xuất hiện tăng theo
logarit nên một từ lặp {int(TF6)} lần (như `great` ở {D[TD6]}) không mạnh gấp {int(TF6)} lần từ lặp 1 lần. Công thức $idf_t$ có dạng
smooth của sklearn (`smooth_idf = True`): thêm 1 vào tử và mẫu để không chia cho 0, cộng thêm 1 ở ngoài để từ xuất hiện
trong mọi đánh giá vẫn có $idf = 1$ thay vì 0. Mẫu số của $x_{{t,d}}$ là chuẩn L2 của vector trong đánh giá $d$:
chia cho chuẩn làm các đánh giá có độ dài khác nhau nằm trên cùng thang, để tổng bình phương các thành phần bằng 1.""")
T.doan(f"""Tách từ và cụm {NGRAM_MAX} từ trên {N} đánh giá cho {nguyen(len(DF))} từ/cụm khác nhau. Bước `min_df = {MIN_DF}`
loại các từ/cụm chỉ xuất hiện trong 1 đánh giá (ví dụ `the`, `hotel`, `was`, `and`, `small`, `for`, `is`, `has`); không
có cụm 2 từ nào xuất hiện trong từ {MIN_DF} đánh giá trở lên. Còn lại đúng {NF} từ, nên `max_features = {MAXF}` giữ
hết cả {NF} từ (nếu còn nhiều hơn {MAXF}, sklearn giữ {MAXF} từ có tổng $tf$ thô lớn nhất):""")
T.bang("Từ vựng còn lại sau `min_df = 2`", "ct-lr-tu-vung",
       ["Từ", "df", "Xuất hiện trong", "Tổng tf thô", "idf"],
       [[f"`{t}`", DF[t], ", ".join(D[i] for i in range(N) if DEM[i].get(t, 0) > 0),
         sum(DEM[i].get(t, 0) for i in range(N)), so(IDF[j])] for j, t in enumerate(VOCAB)],
       rong="2.2,1.1,4.2,2.0,2.2", can="lclrr")
T.bang("Ma trận TF-IDF của 6 đánh giá (thứ tự cột theo từ vựng)", "ct-lr-tfidf",
       ["Đánh giá"] + [f"`{t}`" for t in VOCAB] + ["`urgent`"],
       [[D[i]] + [so(X_tay[i, j]) for j in range(len(VOCAB))] + [Y[i]] for i in range(N)],
       rong="1.2,1.6,1.6,1.6,1.6,1.4", can="crrrrc")
T.doan(f"""Ví dụ tính đầy đủ cho **{D[TD]}** ({MAU.index[TD]}, đánh giá khẩn). Sau khi tách từ, đánh giá này chứa
`dirty`, `not`, `old` mỗi từ 1 lần và không có `great`; không có cụm 2 từ nào thuộc từ vựng. Ba từ `dirty`, `not`, `old` cùng có
$df = {DF['dirty']}$ nên cùng $idf$; từ `great` có $df = {DF['great']}$:""")
T.ct(r",\quad ".join(rf"tf_{{{t},\text{{{D[TD]}}}}} = {int(TD_TF[j])}" for j, t in enumerate(VOCAB)),
     rf"idf_{{dirty}} = idf_{{not}} = idf_{{old}} = \ln\left(\frac{{1 + {N}}}{{1 + {DF['dirty']}}}\right) + 1 = {tex(IDF[0])}",
     rf"\|x_{{\cdot,\text{{{D[TD]}}}}}\|_2 = \sqrt{{{TD_KHAC_0}}} \times {tex(IDF[0])} = {tex(TD_NORM)}")
T.ct(r"x_{\cdot,\text{" + D[TD] + r"}} = \frac{1}{" + tex(TD_NORM) + r"}\," + vec(TD_RAW)
     + r" = " + vec(X_tay[TD]))
T.doan(f"""Cột thứ tự là [`dirty`, `great`, `not`, `old`]. Với $tf = 1$ thì $\\bar{{tf}} = 1 + \\ln 1 = 1$. Từ `great` có
$idf = \\ln(7/4) + 1 = {tex(IDF_GREAT)}$. Ở **{D[TD6]}**, `great` lặp $tf = {int(TF6)}$ lần nên $\\bar{{tf}} = 1 + \\ln {int(TF6)} = {tex(GREAT_SUB)}$:
đây là đặc trưng duy nhất khác 0 của {D[TD6]} nên sau khi chia cho chuẩn L2, giá trị bằng 1:""")
T.ct(rf"\bar{{tf}}_{{great,\text{{{D[TD6]}}}}} = 1 + \ln {int(TF6)} = {tex(GREAT_SUB)}",
     rf"x_{{great,\text{{{D[TD6]}}}}} = \frac{{{tex(GREAT_SUB)} \times {tex(IDF_GREAT)}}}{{{tex(GREAT_SUB)} \times {tex(IDF_GREAT)}}} = {tex(X_tay[TD6, TERM.index('great')])}")
T.doan(f"""{N_K} đánh giá không khẩn ({", ".join(D[i] for i in K_KHONG)}) chỉ có `great` là thành phần khác 0 (dù $tf$ thô lần lượt là
{", ".join(so(DEM[i].get('great', 0), 0) for i in K_KHONG)}), nên sau chuẩn hóa L2 cả {N_K} đều có `great` bằng 1; {D[TD3]} chỉ có `not` bằng 1;
{D[TD5]} có `dirty` và `old` cùng bằng {so(X_tay[TD5, 0])} vì hai cột này giống nhau trên cả {N} đánh giá; {D[TD]} có `dirty`, `not`, `old` cùng bằng {so(X_tay[TD, 0])}. Ma trận trên tính khớp với `tfidf_vectorizer` (từ vựng, `idf_` và ma trận `transform` đều trùng).""")

# ---------------------------------------------------------------- Bước 1
T.muc("Bước 1: Khởi tạo tham số")
T.doan(f"""Mã nguồn tạo $n = {NF}$ trọng số, một hệ số chặn $b$, hai vận tốc Momentum khởi tạo bằng 0, và dùng
$\\eta = {so(LR, 1)}$, $\\mu = {so(MU, 1)}$, $\\alpha = {so(ALPHA, 5)}$, `tol` $= {so(TOL, 4)}$,
`n_iter_no_change` $= {NI}$, `batch_size` $= {BATCH}$, `epochs` tối đa $= {EPOCHS}$:""")
T.ct(r"w^{(0)} = " + vec(W0, 0) + r",\qquad b^{(0)} = 0")
T.ct(r"v_w^{(0)} = " + vec(V0, 0) + r",\qquad v_b^{(0)} = 0")
T.doan(f"""Bốn trọng số $w_{{{VOCAB[0]}}}, w_{{{VOCAB[1]}}}, w_{{{VOCAB[2]}}}, w_{{{VOCAB[3]}}}$ ứng với bốn từ trong
thứ tự từ vựng; $b$ là hệ số chặn. $v_w, v_b$ là vận tốc momentum (mở rộng so với công thức gốc của tài liệu: khi
$\\mu = 0$ chúng bằng đúng bước cập nhật gradient thường). Mã nguồn cũng tạo `rng = np.random.default_rng({RS})`
một lần ở đây; ở đầu mỗi epoch nó gọi `order = rng.permutation({N})`. Hai lần gọi đầu tiên cho:""")
T.y(f"Epoch 1: `order` = {vec_math(VONG[0]['order'], 0)} (chỉ số 0-based) → {ds_ten(VONG[0]['order'])};",
    f"Epoch 2: `order` = {vec_math(VONG[1]['order'], 0)} → {ds_ten(VONG[1]['order'])}.")
T.doan(f"""Với `batch_size = {BATCH}`, epoch 1 cắt `order` thành {N // BATCH} mini-batch: mini-batch 1 gồm {ds_ten(B1_1['idx'])}
(nhãn $y = {vec(B1_1['y'], 0)}$) và mini-batch 2 gồm {ds_ten(B1_2['idx'])} (nhãn $y = {vec(B1_2['y'], 0)}$);
epoch 2 có mini-batch 1 gồm {ds_ten(B2_1['idx'])} (nhãn $y = {vec(B2_1['y'], 0)}$) và mini-batch 2 gồm
{ds_ten(B2_2['idx'])} (nhãn $y = {vec(B2_2['y'], 0)}$).""")

# ---------------------------------------------------------------- Bước 2
T.muc("Bước 2: Tính z và xác suất dự đoán bằng Sigmoid")
T.doan(f"""Với mỗi hàng $x_i$ (một đánh giá) trong mini-batch hiện tại, mã nguồn tính điểm logit $z_i$ rồi đưa qua
hàm Sigmoid để được xác suất dự đoán lớp 1 ($\\hat{{y}}_i$ là xác suất `urgent = 1`):""")
T.ct(rf"z_i = x_i \cdot w + b = \sum_{{j=1}}^{{{NF}}} x_{{i,j}} w_j + b")
T.ct(r"\hat{y}_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}")
T.doan(f"""Mã nguồn cắt $z$ về $[-35; 35]$ trước khi lấy mũ để tránh tràn số; ở ví dụ này $|z|$ nhỏ nên không bị cắt.
Với mini-batch có $m_b = {B1_1['mb']}$ hàng, công thức áp dụng cho từng hàng và cho vector $z, \\hat{{y}}$ có $m_b$ phần tử.""")
T.doan(f"""**Epoch 1, mini-batch 1** ({ds_ten(B1_1['idx'])}). Ba hàng đầu vào lần lượt là
{vec_math(B1_1['x'][0])}, {vec_math(B1_1['x'][1])}, {vec_math(B1_1['x'][2])}. Vì $w^{{(0)}} = {vec(W0, 0)}$ và $b^{{(0)}} = 0$,
mọi $z_i = 0$ và mọi $\\hat{{y}}_i = \\sigma(0) = 0{{,}}5$:""")
T.ct(r"z = X_b w^{(0)} + b^{(0)} = " + vec(B1_1['z']),
     r"\hat{y} = \sigma(z) = " + vec(B1_1['p']))
T.doan(f"""**Epoch 1, mini-batch 2** ({ds_ten(B1_2['idx'])}). Lúc này $w, b$ là kết quả sau khi cập nhật của mini-batch 1
(xem Bước 5 ở dưới): $w = {vec(B1_2['w_truoc'])}$, $b = {tex(B1_2['b_truoc'])}$. Ba hàng lần lượt là
{vec_math(B1_2['x'][0])}, {vec_math(B1_2['x'][1])}, {vec_math(B1_2['x'][2])}; thay từng hàng vào $z_i = x_i \\cdot w + b$
(xem ví dụ {D[TD]}: ${tex(B1_2['x'][1][2])} \\times {tex(B1_2['w_truoc'][2])} + ({tex(B1_2['b_truoc'])}) = {tex(B1_2['z'][1])}$) được:""")
T.ct(r"z = X_b w + b = " + vec(B1_2['z']),
     r"\hat{y} = \sigma(z) = " + vec(B1_2['p']))

# ---------------------------------------------------------------- Bước 3
T.muc("Bước 3: Hàm mất mát BCE")
T.doan("""Hàm mất mát Binary Cross-entropy đo độ lệch giữa xác suất dự đoán $\\hat{y}_i$ và nhãn thật
$y_i \\in \\{0, 1\\}$. Mã nguồn kẹp $\\hat{y}$ trong $[10^{-15}; 1 - 10^{-15}]$ trước khi lấy log để $\\ln$ không âm vô cùng:""")
T.ct(r"BCE = -\frac{1}{m_b}\sum_{i=1}^{m_b}\left[y_i \ln \hat{y}_i + (1 - y_i)\ln(1 - \hat{y}_i)\right]")
T.doan(f"""Trong từng mini-batch, $m = m_b = {B1_1['mb']}$ (BCE của mini-batch được tính thêm để dễ theo dõi; mã nguồn chỉ cần đạo hàm ở Bước 4 để cập nhật, còn
`loss_train` của mỗi epoch được tính trên cả {N} đánh giá ở Bước 6).""")
T.doan(f"""**Epoch 1, mini-batch 1**: $\\hat{{y}} = {vec(B1_1['p'])}$, $y = {vec(B1_1['y'], 0)}$:""")
T.ct(bce_mini_ct(B1_1))
T.doan(f"""**Epoch 1, mini-batch 2**: $\\hat{{y}} = {vec(B1_2['p'])}$, $y = {vec(B1_2['y'], 0)}$:""")
T.ct(bce_mini_ct(B1_2))

# ---------------------------------------------------------------- Bước 4
T.muc("Bước 4: Đạo hàm dw, db (có Regularization L2)")
T.doan("""Đặt $e_i = \\hat{y}_i - y_i$ là sai số xác suất. Với `class_weight = None`, mỗi đánh giá có trọng số 1, nên đạo
hàm trung bình trên mini-batch $m_b$ hàng và cộng thêm phần phạt L2 của $\\alpha$ (mã nguồn viết
`alpha * (1 - l1_ratio) * w`; ở đây `l1_ratio = 0` nên phần L1 bằng 0 và không có bước soft-threshold):""")
T.ct(r"dw = \frac{1}{m_b} X_b^{\top} e + \alpha w, \qquad db = \frac{1}{m_b}\sum_{i=1}^{m_b} e_i")
T.doan("""Vì sao có dạng này: đạo hàm của BCE theo $z_i$ là $\\hat{y}_i - y_i$, nên đạo hàm theo từng trọng số là trung
bình của $x_{i,j} e_i$; đạo hàm của số hạng phạt $(\\alpha/2) w_j^2$ là $\\alpha w_j$. Khi $w = 0$ thì
$\\alpha w = 0$; khi $w \\ne 0$ thì phần $\\alpha w$ được giữ nguyên trong code.""")
XTE1 = B1_1['x'].T @ B1_1['e']
XTE2 = B1_2['x'].T @ B1_2['e']
AW1 = ALPHA * B1_1['w_truoc']
AW2 = ALPHA * B1_2['w_truoc']
T.doan(f"""**Epoch 1, mini-batch 1**: $e = \\hat{{y}} - y = {vec(B1_1['e'])}$. Nhân $X_b^{{\\top}} e$ (các cột là bốn từ):""")
T.ct(r"X_b^{\top} e = " + vec(XTE1) + r",\qquad \alpha w^{(0)} = " + vec(AW1, 0))
T.doan(f"""Chia {B1_1['mb']} rồi cộng phần phạt (bằng 0 vì $w^{{(0)}} = 0$):""")
T.ct(r"dw = \frac{1}{" + str(B1_1['mb']) + r"}\, " + vec(XTE1) + r" + \alpha w = " + vec(B1_1['dw']),
     r"db = \frac{1}{" + str(B1_1['mb']) + r"}\left(" + tex(B1_1['e'][0]) + " + " + tex(B1_1['e'][1], ngoac=True) + " + "
     + tex(B1_1['e'][2]) + r"\right) = " + tex(B1_1['db']))
T.doan(f"""**Epoch 1, mini-batch 2**: $e = \\hat{{y}} - y = {vec(B1_2['e'])}$. Nhân $X_b^{{\\top}} e$:""")
T.ct(r"X_b^{\top} e = " + vec(XTE2))
T.doan(f"""Chia {B1_2['mb']} được $X_b^{{\\top}} e / {B1_2['mb']}$; phần phạt L2 lúc này khác 0 vì $w$ đã cập nhật ở
mini-batch 1 (rất nhỏ, nhưng mã nguồn vẫn cộng vào trước khi làm tròn):""")
T.ct(r"\frac{1}{" + str(B1_2['mb']) + r"}\, X_b^{\top} e = " + vec(XTE2 / B1_2['mb']),
     r"\alpha w = " + vec(AW2, 6))
T.doan("Cộng hai số hạng rồi tính $db$:")
T.ct(r"dw = \frac{1}{" + str(B1_2['mb']) + r"}\, " + vec(XTE2) + r" + \alpha w = " + vec(B1_2['dw']),
     r"db = \frac{1}{" + str(B1_2['mb']) + r"}\left(" + tex(B1_2['e'][0], ngoac=True) + " + " + tex(B1_2['e'][1], ngoac=True) + " + "
     + tex(B1_2['e'][2]) + r"\right) = " + tex(B1_2['db']))

# ---------------------------------------------------------------- Bước 5
T.muc("Bước 5: Cập nhật tham số với Momentum")
T.doan("""Mã nguồn dùng Momentum (mở rộng so với công thức tài liệu $w \\leftarrow w - \\eta\\,dw$, $b \\leftarrow b - \\eta\\,db$;
khi $\\mu = 0$ thì hai công thức trùng nhau). Vận tốc cộng dồn hướng của các bước trước với hệ số $\\mu$ rồi mới cộng
vào tham số; vì `fit_intercept = True` nên hệ số chặn $b$ cũng được cập nhật theo cùng cách:""")
T.ct(r"v_w \leftarrow \mu\, v_w - \eta\, dw, \qquad w \leftarrow w + v_w")
T.ct(r"v_b \leftarrow \mu\, v_b - \eta\, db, \qquad b \leftarrow b + v_b")
T.doan(f"""Các bước giữa hai mini-batch dùng cùng $\\eta = {so(LR, 1)}$ và $\\mu = {so(MU, 1)}$; `l1_ratio = 0` nên
không có bước soft-threshold.""")
T.doan(f"""**Epoch 1, mini-batch 1**: dùng $dw$ và $db$ ở Bước 4, vận tốc trước bằng 0:""")
T.ct(r"v_w = " + tex(MU, 1) + r" \cdot " + vec(B1_1['vw_truoc']) + r" - " + tex(LR, 1) + r" \cdot " + vec(B1_1['dw'])
     + r" = " + vec(B1_1['vw']),
     r"w = " + vec(B1_1['w_truoc']) + r" + v_w = " + vec(B1_1['w']),
     r"v_b = " + tex(MU, 1) + r" \cdot 0 - " + tex(LR, 1) + r" \cdot " + tex(B1_1['db'])
     + r" = " + tex(B1_1['vb']),
     r"b = 0 + " + tex(B1_1['vb'], ngoac=True) + r" = " + tex(B1_1['b']))
T.doan(f"""**Epoch 1, mini-batch 2**: dùng $w, b$ vừa có ở trên và $dw, db$ của mini-batch 2 ở Bước 4:""")
T.ct(r"v_w = " + tex(MU, 1) + r" \cdot " + vec(B1_2['vw_truoc']) + r" - " + tex(LR, 1) + r" \cdot " + vec(B1_2['dw'])
     + r" = " + vec(B1_2['vw']),
     r"w = " + vec(B1_2['w_truoc']) + r" + v_w = " + vec(B1_2['w']),
     r"v_b = " + tex(MU, 1) + r" \cdot " + tex(B1_2['vb_truoc'], ngoac=True) + r" - " + tex(LR, 1) + r" \cdot "
     + tex(B1_2['db'], ngoac=True) + r" = " + tex(B1_2['vb']),
     r"b = " + tex(B1_2['b_truoc']) + r" + " + tex(B1_2['vb']) + r" = " + tex(B1_2['b']))
T.doan(f"""Hết epoch 1, tham số là $w = {vec(B1_2['w'])}$, $b = {tex(B1_2['b'])}$.""")

# ---------------------------------------------------------------- Bước 6: giới thiệu
T.muc("Bước 6: Loss sau epoch, hàm mục tiêu J và quy tắc adaptive")
T.doan(f"""Sau khi duyệt hết {N} đánh giá của một epoch, mã nguồn tính `loss_train` = BCE trên toàn bộ {N} đánh giá
với $(w, b)$ cuối epoch (không phải BCE trung bình các mini-batch), rồi cộng số hạng Regularization L2. Ở đây
`l1_ratio = 0` nên hàm mục tiêu là:""")
T.ct(rf"BCE = -\frac{{1}}{{m}}\sum_{{i=1}}^{{m}}\left[y_i \ln \hat{{y}}_i + (1 - y_i)\ln(1 - \hat{{y}}_i)\right], \qquad m = {N}")
T.ct(rf"J = BCE + \frac{{\alpha}}{{2}}\sum_{{j=1}}^{{{NF}}} w_j^2")
T.doan(f"""Vì `early_stopping = false`, mã nguồn so $J$ với số tốt nhất `best` đã ghi (khởi tạo $+\\infty$) theo điều kiện
cải thiện $J < \\text{{best}} - \\text{{tol}}$, với `tol` $= {so(TOL, 4)}$. Nếu cải thiện thì `best` $\\leftarrow J$ và
`no_improve` $\\leftarrow 0$; nếu không thì `no_improve` tăng thêm 1. Khi `no_improve` đạt `n_iter_no_change` $= {NI}$,
mã nguồn xét `lr_schedule = {SCHEDULE}`: nếu $\\eta / 5 > 10^{{-6}}$ thì giảm $\\eta \\leftarrow \\eta / 5$, đặt lại
`no_improve` $\\leftarrow 0$ rồi chạy tiếp; nếu $\\eta / 5 \\le 10^{{-6}}$ thì đặt `converged_ = True` và dừng. (Nhánh
`invscaling` của mã nguồn không dùng ở đây; `power_t` vì vậy không ảnh hưởng.) Nếu $J$ không hữu hạn hoặc
$J > 10^{{12}}$ thì mô hình bị coi là phân kỳ và dừng.""")
T.doan(f"""**Epoch 1**: sau hai mini-batch $w = {vec(B1_2['w'])}$, $b = {tex(B1_2['b'])}$. Với cả {N} hàng của ma trận TF-IDF:""")
T.ct(r"z = " + vec(E1['z_all']), r"\hat{y} = " + vec(E1['p_all']))
T.doan(f"""Nhãn $y = {vec(E1['y'], 0)}$. Thay vào BCE được `loss_train` $= {tex(E1['loss'], 6)}$; số hạng phạt
$\\alpha/2 \\sum w_j^2 = {tex(E1['reg'], 6)}$ nên""")
T.ct(r"J = " + tex(E1['loss'], 6) + r" + " + tex(E1['reg'], 6) + r" = " + tex(E1['obj'], 6))
T.doan(f"""Vì $J < +\\infty - \\text{{tol}}$, epoch 1 cải thiện: `best` $\\leftarrow {tex(E1['best'], 6)}$, `no_improve` $= 0$.""")
T.doan(f"""**Epoch 2**: tham số sau epoch 2 là $w = {vec(E2['w'])}$, $b = {tex(E2['b'])}$. Với cả {N} hàng của ma trận TF-IDF:""")
T.ct(r"z = " + vec(E2['z_all']), r"\hat{y} = " + vec(E2['p_all']))
T.doan(f"""Thay vào BCE được `loss_train` $= {tex(E2['loss'], 6)}$, số hạng phạt $= {tex(E2['reg'], 6)}$:""")
T.ct(r"J = " + tex(E2['loss'], 6) + r" + " + tex(E2['reg'], 6) + r" = " + tex(E2['obj'], 6))
T.doan(f"""$J = {tex(E2['obj'], 6)} < \\text{{best}} - \\text{{tol}} = {tex(E1['obj'] - TOL, 6)}$ nên epoch 2 cũng cải thiện:
`best` $\\leftarrow {tex(E2['best'], 6)}$, `no_improve` $= 0$.""")

T.doan("""Bảng dưới đây ghi đủ kết quả hai mini-batch của epoch 2 theo thứ tự tính của mã nguồn: trước hết là
$z_i, \\hat{y}_i, e_i$ cho từng đánh giá, kế đến là BCE, $dw$, $db$ của từng mini-batch, và cuối cùng là giá trị trước,
vận tốc, đạo hàm, vận tốc sau, giá trị sau của từng tham số trong Bước 5.""")
T.bang("Epoch 2: $z$, xác suất và sai số của từng đánh giá", "ct-lr-e2-mau",
       ["Mini-batch", "Đánh giá", "$y_i$", "$z_i$", "$\\hat{y}_i$", "$e_i$"],
       [[f"MB {bi + 1}", D[int(b['idx'][k])], so(b['y'][k], 0), so(b['z'][k]), so(b['p'][k]), so(b['e'][k])]
        for bi, b in enumerate(V2) for k in range(len(b['idx']))],
       rong="1.5,1.6,1.1,1.6,1.6,1.6", can="cccrrr")
T.bang("Epoch 2: BCE, đạo hàm $dw$ và $db$ của hai mini-batch", "ct-lr-e2-dh",
       ["Mini-batch", "BCE", "$dw$ `dirty`", "$dw$ `great`", "$dw$ `not`", "$dw$ `old`", "$db$"],
       [[f"MB {bi + 1} ({ds_ten(b['idx'])})", so(b['bce'])] + [so(b['dw'][j]) for j in range(4)] + [so(b['db'])]
        for bi, b in enumerate(V2)],
       rong="3.2,1.5,1.5,1.5,1.5,1.5,1.5", can="lrrrrrr")
for bi, b in enumerate(V2):
    dong_up = []
    for j, t in enumerate(VOCAB):
        dong_up.append([f"`{t}`", so(b['w_truoc'][j]), so(b['vw_truoc'][j]), so(b['dw'][j]),
                        so(b['vw'][j]), so(b['w'][j])])
    dong_up.append(["`b`", so(b['b_truoc']), so(b['vb_truoc']), so(b['db']), so(b['vb']), so(b['b'])])
    T.bang(f"Epoch 2, mini-batch {bi + 1}: cập nhật theo Momentum", f"ct-lr-e2-capnhat{bi + 1}",
           ["Tham số", "giá trị trước", "$v$ trước", "$dw$ / $db$", "$v$ sau", "giá trị sau"], dong_up,
           rong="1.8,2.4,2.3,2.3,2.3,2.4", can="lrrrrr")

# ---------------------------------------------------------------- Kết quả trung gian
T.muc("Kết quả trung gian: chạy tiếp tới khi mã nguồn dừng")
T.doan(f"""Sau epoch 2, mã nguồn chạy tiếp và dừng ở epoch {TL['n_iter_']} (chưa dùng hết `epochs = {EPOCHS}` vì
luật adaptive dừng sớm). Các mốc thay đổi $\\eta$, đổi `best`, epoch dừng và kết quả $J$, loss, $w$, $b$ ở những mốc đó:""")
MOC = {1, 2, TL['best_epoch_'], TL['n_iter_']}
for e in VONG:
    if e['giam_lr']:
        MOC.add(e['epoch'])
dong_moc_a, dong_moc_w = [], []
for e in VONG:
    if e['epoch'] not in MOC or e['epoch'] == 3:
        continue
    if e['dung']:
        ghi = "dừng (η/5 $\\le 10^{-6}$)"
    elif e['giam_lr']:
        ghi = f"`no_improve = {e['no_improve']}` → $\\eta$ sau $= {so_lr(e['lr_after'])}$"
    elif e['epoch'] == TL['best_epoch_']:
        ghi = "J < best − tol → best = J (lần cuối J giảm quá tol)"
    elif e['epoch'] in (1, 2):
        ghi = "minh họa đầy đủ ở trên"
    else:
        ghi = ""
    dong_moc_a.append([e['epoch'], so_lr(e['lr']), so(e['loss'], 6), so(e['obj'], 6), ghi])
    dong_moc_w.append([e['epoch'], so(e['w'][0]), so(e['w'][1]), so(e['w'][2]), so(e['w'][3]), so(e['b'])])
T.bang("Các mốc giảm η, đổi best và lần dừng", "ct-lr-moc",
       ["Epoch", "$\\eta$", "loss", "J", "Diễn biến"], dong_moc_a,
       rong="1.45,2.2,1.85,1.85,8.0", can="crrrl")
T.bang("Trọng số và hệ số chặn tại các mốc", "ct-lr-moc-w",
       ["Epoch", "$w_{dirty}$", "$w_{great}$", "$w_{not}$", "$w_{old}$", "$b$"], dong_moc_w,
       rong="1.45,2.3,2.3,2.3,2.3,2.3", can="crrrrr")
T.doan("""Sau epoch 37, $J$ vẫn giảm nhưng tổng mức giảm so với `best` không vượt quá `tol`, nên `best_epoch_` dừng ở 37. Vì
`early_stopping = false`, mã nguồn trả về tham số của epoch cuối cùng, không quay lại epoch 37.""")
T.doan(f"""Kết quả cuối của bản chạy tay sau khi mã nguồn dừng:
$w = {vec(TL['w'])}$, $b = {tex(TL['b'])}$, `n_iter_` $= {TL['n_iter_']}$, `best_epoch_` $= {TL['best_epoch_']}$,
`converged_` $= {str(bool(TL['converged_'])).lower()}$. Các giá trị `loss_train`, `objective`, `lr` của mọi epoch và
`coef_`, `intercept_`, `n_iter_` đều khớp với `LogisticRegressionGD` trong `src/train_logistic.py` (cũng khớp cho
`epochs = 1` và `epochs = 2`).""")

# ---------------------------------------------------------------- Giải thích đầu ra
T.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
DEM_VAL = dem_tu(R_VAL.Review, NGRAM_MAX)
TF_VAL_NOT = DEM_VAL.get("not", 0)
T.doan(f"""Lấy một đánh giá validation thật, ngắn, chưa hề dùng để học: dòng {HANG_VAL} của tập validation, nguyên văn
“{R_VAL.Review}”. Đánh giá có `Rating` $= {int(R_VAL.Rating)}$ nên nhãn thật `urgent` $= {int(R_VAL.urgent)}$. Tách từ
đánh giá này chỉ có `not` nằm trong {NF} từ của từ vựng (xuất hiện {so(TF_VAL_NOT, 0)} lần); `dirty`, `great`, `old` không có nên bằng 0.
Dùng đúng $idf$ đã học ở trên cho `not`:""")
T.ct(rf"idf_{{not}} = \ln\left(\frac{{1 + {N}}}{{1 + {DF['not']}}}\right) + 1 = {tex(IDF[TERM.index('not')])}")
T.doan("""Đánh giá này chỉ có một thành phần khác 0 nên sau chuẩn hóa L2:""")
T.ct(r"x_{\text{validation}} = " + vec(X_VAL_TAY[0]) + r" \qquad \text{(cột: dirty, great, not, old)}")
T.doan("Thay vào Bước 2 với tham số cuối cùng:")
T.ct(r"w = " + vec(TL['w']) + r",\qquad b = " + tex(TL['b']))
T.ct(r"z = " + vec(X_VAL_TAY[0]) + r" \cdot " + vec(TL['w']) + r" + (" + tex(TL['b']) + r") = " + tex(z_val))
T.ct(r"\hat{y} = \sigma(z) = \frac{1}{1 + e^{-" + tex(z_val) + r"}} = " + tex(p_val))
T.doan(f"""Hàm `predict` của mô hình nhỏ so $\\hat{{y}} = {so(p_val)}$ với ngưỡng $0{{,}}5$: vì ${so(p_val)} \\ge 0{{,}}5$ nên
dự đoán `urgent = {nhan_val}`. Nhãn thật là {int(R_VAL.urgent)} nên mô hình nhỏ dự đoán {'đúng' if nhan_val == R_VAL.urgent else 'sai'}.
Nếu đánh giá chứa `great` mà không có từ khẩn nào khác, $z = {tex(TL['w'][VOCAB.index('great')])} + {tex(TL['b'])} =
{tex(TL['w'][VOCAB.index('great')] + TL['b'])}$ và Sigmoid cho xác suất rất nhỏ, tức mô hình đẩy về `urgent = 0`.""")
N_NOT = int(sum(1 for i in range(N) if DEM[i].get("not", 0) > 0))
T.doan(f"""**Giải thích dấu của $w$.** Các trọng số có dấu phản ánh từ nào đi với lớp nào trong {N} đánh giá đã học:
$w_{{{VOCAB[0]}}} = {tex(TL['w'][0])}$ và $w_{{{VOCAB[3]}}} = {tex(TL['w'][3])}$ dương, bằng nhau (vì `dirty` và `old` cùng xuất hiện ở
các đánh giá khẩn {co_tu('dirty')}, với cùng $tf = {so(DEM[TD]['dirty'], 0)}$ nên hai cột đầu vào giống nhau; gradient và momentum cho hai trọng số
giống nhau từ đầu); $w_{{great}} = {tex(TL['w'][1])}$ âm vì `great` chỉ có trong {N_K} đánh giá không khẩn ({co_tu('great')});
$w_{{not}} = {tex(TL['w'][2])}$ dương vì `not` chỉ có trong {N_NOT} đánh giá khẩn ({co_tu('not')}). Hệ số chặn
$b = {tex(TL['b'])}$ dương: khi mọi đặc trưng bằng 0 thì $z = b$ nghiêng về lớp 1; khi có `great` thì
$w_{{great}}$ kéo $z$ xuống mạnh, còn khi có `dirty`/`not`/`old` thì các trọng số dương kéo $z$ lên.""")
T.doan(f"""**So với mô hình đã chốt.** Đưa nguyên văn đánh giá dòng {HANG_VAL} qua `mo_hinh_chot('review_khan__logistic')`
(Pipeline TF-IDF {nguyen(P['max_features'])} đặc trưng + Logistic RegressionGD đã huấn luyện trên tập train đầy đủ):
xác suất lớp khẩn là ${so(P_CHOT, 6)}$. Ngưỡng lưu trong `models/final/review_khan__logistic.json` là
`threshold` $= {so(NGUONG_CHOT, 6)}$ (viết gọn {so(NGUONG_CHOT)}), được chọn trên validation bởi `threshold_for_recall`
trong `src/finalize.py` với `URGENT_RECALL` $= {so(URGENT_RECALL, 2)}$: sắp xác suất của các đánh giá `urgent = 1` trên
validation giảm dần, lấy $k = \\text{{ceil}}({so(URGENT_RECALL, 2)} \\times {N1_VAL}) = {K_VAL}$ (trên {nguyen(VAL_JSON['n'])}
đánh giá validation có {so(VAL_JSON['positive_rate'] * 100, 2)}% là khẩn), ngưỡng là xác suất thứ $k$. Vì vậy với ngưỡng
{so(NGUONG_CHOT)}, xác suất ${so(P_CHOT, 6)}$ của đánh giá này ${'\\ge' if P_CHOT >= NGUONG_CHOT else '<'}$
{so(NGUONG_CHOT)} nên mô hình đã chốt gắn cờ `urgent = {'1' if P_CHOT >= NGUONG_CHOT else '0'}`;
tại ngưỡng mặc định $0{{,}}5$ của `predict` thì ${so(P_CHOT, 6)} < 0{{,}}5$ nên `predict` trả về {NHAN_CHOT}
({'bỏ sót' if NHAN_CHOT != R_VAL.urgent else 'đúng'}). Đây là vai trò của ngưỡng thấp hơn $0{{,}}5$: đánh đổi precision để
recall lớp khẩn đạt mục tiêu (trong json, recall validation tại ngưỡng $0{{,}}5$ là {so(VAL_JSON['recall'])}).""")
T.doan(f"""**Không áp ngưỡng {so(NGUONG_CHOT)} cho mô hình nhỏ.** Bản chạy tay chỉ so $\\hat{{y}}$ với ngưỡng $0{{,}}5$
của hàm `predict`, không so với {so(NGUONG_CHOT)} và không dùng {so(NGUONG_CHOT)} làm ngưỡng cho mô hình {NF} đặc trưng.
Lý do: ngưỡng {so(NGUONG_CHOT)} được chọn trên validation cho mô hình đã chốt có {nguyen(P['max_features'])} đặc trưng học từ
{nguyen(len(TRAIN))} đánh giá train, gắn với phân bố xác suất của chính mô hình đó và mục tiêu recall $\\ge {so(URGENT_RECALL, 2)}$
trên validation; mô hình nhỏ chỉ có {NF} đặc trưng học từ {N} đánh giá, không có cùng thang xác suất nên một ngưỡng chép
sang không còn bảo đảm recall. Hơn nữa xác suất của hai mô hình không so sánh trực tiếp được: ở đánh giá này mô hình nhỏ cho
{so(p_val)} còn mô hình đã chốt cho {so(P_CHOT, 6)}.""")

T.doan("""Khi chạy mã nguồn huấn luyện của dự án (`src/train_logistic.py`) trên cùng dữ liệu và tham số, ma trận TF-IDF, từ
vựng, `idf_`, `loss_train`, `objective`, `lr` từng epoch, `coef_`, `intercept_`, `n_iter_`, `predict_proba` (cả `epochs = 1`,
`epochs = 2` và lần chạy đủ tới epoch dừng) đều trùng với kết quả tính tay.""")

T.ghi("review_khan")
