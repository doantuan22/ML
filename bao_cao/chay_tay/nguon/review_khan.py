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

from src.clean import normalize_text
from src.danh_gia import find_conflict, predict_reviews
from src.features import tfidf_vectorizer
from src.labels import urgent_label
from src.metrics import ordered_proba
from src.train_logistic import ConvergenceWarning, LogisticRegressionGD
from src.config import SENTIMENT_CLASSES, STAR_NEGATIVE, STAR_POSITIVE, URGENT_RECALL

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------------------------------------------------------------- dữ liệu
DONG = sorted([55150, 74304, 137415, 14283, 137991, 108210])
BANG = doc_bang("reviews")
TRAIN, VAL = BANG[BANG.split == "train"], BANG[BANG.split == "val"]
MAU = TRAIN.loc[DONG]
N = len(MAU)
y_raw = (MAU.Rating == 1).astype(int).to_numpy()
khop("nhãn urgent = 1 chỉ khi Rating = 1 (src/labels.py)", y_raw, urgent_label(MAU.Rating))

assert (MAU.split == "train").all()
assert set(y_raw) == {0, 1}
MIN_TU, MAX_TU = 5, 15
so_tu = MAU.Review.str.split().str.len()
assert so_tu.between(MIN_TU, MAX_TU).all(), so_tu.tolist()
assert MAU.Review.str.isascii().all()
N_U, N_K = int(np.sum(y_raw == 1)), int(np.sum(y_raw == 0))
assert N_U == 3 and N_K == 3

INFO = json.loads((GOC / "models" / "final" / "review_khan__logistic.json").read_text(encoding="utf-8"))
P = INFO["params"]
MAXF, BATCH = 4, 3
LR, SCHEDULE = float(P["learning_rate"]), P["lr_schedule"]
MU, ALPHA, TOL = float(P["momentum"]), float(P["alpha"]), float(P["tol"])
NI, EPOCHS, RS = int(P["n_iter_no_change"]), int(P["epochs"]), int(P["random_state"])
MIN_DF, NGRAM_MAX, SUBLINEAR = int(P["min_df"]), int(P["ngram_max"]), bool(P["sublinear_tf"])
L1_RATIO, CLASS_WEIGHT = float(P["l1_ratio"]), P["class_weight"]
FIT_INTERCEPT, SHUFFLE = bool(P["fit_intercept"]), bool(P["shuffle"])
assert (int(P["max_features"]), LR, SCHEDULE, MU, ALPHA, TOL, NI, EPOCHS, RS, MIN_DF, NGRAM_MAX, SUBLINEAR, L1_RATIO,
        CLASS_WEIGHT, FIT_INTERCEPT, SHUFFLE, bool(P["early_stopping"]), float(P["power_t"]),
        float(P["validation_fraction"]), int(P["batch_size"])) == (20000, 0.5, "adaptive", 0.9, 1e-5, 1e-4, 5, 200, 42,
                                                                   3, 2, True, 0.0, None, True, True, False, 0.5, 0.1, 256)
assert not any(bool(P[k]) for k in ("them_khen_che", "them_phu_dinh", "them_do_dai"))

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
HANG_VAL = 10537
assert HANG_VAL in VAL.index
R_VAL = VAL.loc[HANG_VAL]
assert MIN_TU <= len(R_VAL.Review.split()) <= MAX_TU
assert R_VAL.Review.isascii()
VAL_TEXTS = pd.Series([R_VAL.Review], index=[HANG_VAL])
X_NORM = normalize_text(VAL_TEXTS)
assert X_NORM.iloc[0] == R_VAL.Review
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
P_CHOT = float(CHOT.predict_proba(X_NORM)[0, 1])
NHAN_CHOT = int(CHOT.predict(X_NORM)[0])
NGUONG_CHOT = float(INFO["threshold"])
assert NGUONG_CHOT == 0.13664835300496603
R_VAL_URGENT = int(R_VAL.Rating == 1)
khop("nhãn urgent thật của đánh giá validation", R_VAL_URGENT, urgent_label(pd.Series([R_VAL.Rating]))[0])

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
TERM = VOCAB
TD_TF = [DEM[TD].get(t, 0) for t in TERM]
TD_RAW = np.array([(1 + np.log(DEM[TD].get(t, 0))) * IDF[j] if DEM[TD].get(t, 0) > 0 else 0.0
                   for j, t in enumerate(TERM)])
TD_NORM = float(np.sqrt(np.sum(TD_RAW ** 2)))
TD_CO_TU = [t for j, t in enumerate(TERM) if TD_TF[j] > 0]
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
T.doan(f"Bài toán nhận diện đánh giá khách sạn cần phản hồi gấp (nhãn nhị phân `urgent`: 1 khi `Rating = 1`, 0 khi `Rating ≥ 2`; đánh giá 2 sao là không khẩn) bằng Logistic Regression trên đặc trưng TF-IDF. Dữ liệu chạy tay gồm {N} đánh giá tiếng Anh thật lấy thủ công (không dùng `random_state`) từ tập train của `reviews_clean`: 3 đánh giá 1 sao (`urgent = 1`) và 3 đánh giá 4–5 sao (`urgent = 0`), mỗi đánh giá từ {MIN_TU} đến {MAX_TU} từ, chọn để sau `min_df = {MIN_DF}` còn đúng 4 từ (`{'`, `'.join(VOCAB)}`) và `max_features` thu nhỏ còn {MAXF} giữ đủ 4 từ:")
T.bang(f"{N} đánh giá train dùng cho bản chạy tay", "ct-lr-du-lieu",
       ["Mã", "Dòng", "Review (nguyên văn)", "Từ", "`Rating`", "`urgent`"],
       [[D[i], MAU.index[i], MAU.Review.iloc[i], so(so_tu.iloc[i], 0), MAU.Rating.iloc[i], Y[i]] for i in range(N)],
       rong="1.0,1.4,9.6,0.9,1.2,1.2", can="cllrcc")
thr_text = str(NGUONG_CHOT).replace(".", ",")
T.bang("Tham số: Mô hình đã chốt / Chạy tay / Ghi chú", "ct-lr-tham-so",
       ["Tham số", "Mô hình đã chốt", "Chạy tay", "Ghi chú"],
       [["Số đánh giá train", nguyen(len(TRAIN)), str(N), "thu nhỏ mẫu để chạy tay; chọn thủ công 3 đánh giá 1 sao và 3 đánh giá 4–5 sao"],
        ["`max_features`", nguyen(P["max_features"]), str(MAXF),
         "thu nhỏ số từ TF-IDF vì mẫu chỉ có 6 đánh giá; mẫu được chọn để giữ đủ 4 từ sau `min_df`"],
        ["`min_df`", str(MIN_DF), str(MIN_DF), "giữ nguyên"],
        ["`ngram_max`", str(NGRAM_MAX), str(NGRAM_MAX), "giữ nguyên"],
        ["`sublinear_tf`", gt_text(SUBLINEAR), gt_text(SUBLINEAR), "giữ nguyên"],
        ["Đặc trưng văn bản bổ sung", "không có", "không có",
         "`them_khen_che = them_phu_dinh = them_do_dai = false`"],
        ["`learning_rate` $\\eta$", so(LR, 1), so(LR, 1), "giữ nguyên"],
        ["`lr_schedule`", SCHEDULE, SCHEDULE, "giữ nguyên"],
        ["`power_t`", so(P["power_t"], 1), so(P["power_t"], 1), "không dùng vì `lr_schedule = adaptive`"],
        ["`epochs`", str(EPOCHS), str(EPOCHS), f"giữ nguyên; dừng ở epoch {TL['n_iter_']}"],
        ["`batch_size`", nguyen(P["batch_size"]), str(BATCH),
         "thu nhỏ còn 2 mini-batch 3 đánh giá vì mẫu có 6 dòng"],
        ["`momentum` $\\mu$", so(MU, 1), so(MU, 1), "giữ nguyên"],
        ["`early_stopping`", gt_text(bool(P["early_stopping"])), gt_text(bool(P["early_stopping"])),
         "không dùng nhánh holdout"],
        ["`validation_fraction`", so(P["validation_fraction"], 1), so(P["validation_fraction"], 1),
         "chỉ dùng khi `early_stopping = true`"],
        ["`n_iter_no_change`", str(NI), str(NI), "giữ nguyên"],
        ["`tol`", so(TOL, 4), so(TOL, 4), "giữ nguyên"],
        ["`fit_intercept`", gt_text(FIT_INTERCEPT), gt_text(FIT_INTERCEPT), "giữ nguyên"],
        ["`shuffle`", gt_text(SHUFFLE), gt_text(SHUFFLE), "giữ nguyên"],
        ["`random_state`", str(RS), str(RS), "giữ nguyên"],
        ["`alpha` $\\alpha$", so(ALPHA, 5), so(ALPHA, 5), "giữ nguyên; điều chuẩn L2 vì `l1_ratio = 0`"],
        ["`l1_ratio`", "0", "0", "điều chuẩn L2"],
        ["`class_weight`", "None", "None", "giữ nguyên"],
        ["`threshold`", thr_text, thr_text, "gắn cờ khẩn khi xác suất ≥ `threshold`; chọn trên validation để recall lớp khẩn ≥ 0,90"]],
       rong="2.2,2.4,2.4,4.6", can="llll")

# ---------------------------------------------------------------- Tiền xử lý TF-IDF
T.muc("Tiền xử lý: TF-IDF")
T.ct(r"tf_{t,d} = \text{số lần } t \text{ xuất hiện trong đánh giá } d, \qquad "
     r"\bar{tf}_{t,d} = \begin{cases} 1 + \ln(tf_{t,d}) & \text{nếu } tf_{t,d} > 0 \\ 0 & \text{nếu } tf_{t,d} = 0 \end{cases}")
T.ct(r"idf_t = \ln\left(\frac{1 + m}{1 + df_t}\right) + 1, \qquad "
     r"x_{t,d} = \frac{\bar{tf}_{t,d} \cdot idf_t}{\sqrt{\sum_{k} \left(\bar{tf}_{k,d} \cdot idf_k\right)^2}}")
T.bang(f"Từ vựng còn lại sau `min_df = {MIN_DF}`", "ct-lr-tu-vung",
       ["Từ", "df", "Xuất hiện trong", "Tổng tf", "idf"],
       [[f"`{t}`", DF[t], ", ".join(D[i] for i in range(N) if DEM[i].get(t, 0) > 0),
         sum(DEM[i].get(t, 0) for i in range(N)), so(IDF[j])] for j, t in enumerate(VOCAB)],
       rong="2.2,1.1,4.2,2.0,2.2", can="lclrr")
T.bang(f"Ma trận TF-IDF của {N} đánh giá", "ct-lr-tfidf",
       ["Mã"] + [f"`{t}`" for t in VOCAB] + ["`urgent`"],
       [[D[i]] + [so(X_tay[i, j]) for j in range(len(VOCAB))] + [Y[i]] for i in range(N)],
       rong="1.2,1.6,1.6,1.6,1.6,1.4", can="crrrrc")
T.doan(f"Ví dụ **{D[TD]}** ({MAU.index[TD]}) và **{D[TD6]}** ($tf_{{great}} = {int(TF6)}$):")
idf_td = r",\quad ".join(
    rf"idf_{{{t}}} = \ln\left(\frac{{1 + {N}}}{{1 + {DF[t]}}}\right) + 1 = {tex(IDF[TERM.index(t)])}"
    for t in TD_CO_TU)
norm_ct = r"\sqrt{" + " + ".join(
    f"({int(TD_TF[TERM.index(t)])} \\times {tex(IDF[TERM.index(t)])})^2" for t in TD_CO_TU) + r"}"
T.ct(r",\quad ".join(rf"tf_{{{t},\text{{{D[TD]}}}}} = {int(TD_TF[j])}" for j, t in enumerate(VOCAB)),
     idf_td + rf", \quad \|x_{{\cdot,\text{{{D[TD]}}}}}\|_2 = {norm_ct} = {tex(TD_NORM)}",
     r"x_{\cdot,\text{" + D[TD] + r"}} = \frac{1}{" + tex(TD_NORM) + r"}\," + vec(TD_RAW) + r" = " + vec(X_tay[TD]),
     rf"\bar{{tf}}_{{great,\text{{{D[TD6]}}}}} = 1 + \ln {int(TF6)} = {tex(GREAT_SUB)}, \quad "
     rf"x_{{great,\text{{{D[TD6]}}}}} = \frac{{{tex(GREAT_SUB)} \times {tex(IDF_GREAT)}}}{{{tex(GREAT_SUB)} \times {tex(IDF_GREAT)}}} = {tex(X_tay[TD6, TERM.index('great')])}")

# ---------------------------------------------------------------- Bước 1
T.muc("Bước 1: Khởi tạo tham số")
T.ct(r"w^{(0)} = " + vec(W0, 0) + r",\quad b^{(0)} = 0,\qquad v_w^{(0)} = " + vec(V0, 0) + r",\quad v_b^{(0)} = 0")
T.doan(f"Hoán vị (`default_rng({RS})`): Epoch 1 = {vec_math(VONG[0]['order'], 0)} (MB1: {ds_ten(B1_1['idx'])}; MB2: {ds_ten(B1_2['idx'])}); Epoch 2 = {vec_math(VONG[1]['order'], 0)} (MB1: {ds_ten(B2_1['idx'])}; MB2: {ds_ten(B2_2['idx'])}).")

# ---------------------------------------------------------------- Bước 2
T.muc("Bước 2: Tính z và xác suất dự đoán bằng Sigmoid")
T.ct(rf"z_i = x_i \cdot w + b = \sum_{{j=1}}^{{{NF}}} x_{{i,j}} w_j + b, \qquad \hat{{y}}_i = \sigma(z_i) = \frac{{1}}{{1 + e^{{-z_i}}}}")
T.doan(f"**Epoch 1, MB1** ({ds_ten(B1_1['idx'])}):")
T.ct(r"z = X_b w^{(0)} + b^{(0)} = " + vec(B1_1['z']) + r", \qquad \hat{y} = \sigma(z) = " + vec(B1_1['p']))
T.doan(f"**Epoch 1, MB2** ({ds_ten(B1_2['idx'])}; $w = {vec(B1_2['w_truoc'])}$, $b = {tex(B1_2['b_truoc'])}$):")
T.ct(r"z = X_b w + b = " + vec(B1_2['z']) + r", \qquad \hat{y} = \sigma(z) = " + vec(B1_2['p']))

# ---------------------------------------------------------------- Bước 3
T.muc("Bước 3: Hàm mất mát BCE")
T.ct(r"BCE = -\frac{1}{m_b}\sum_{i=1}^{m_b}\left[y_i \ln \hat{y}_i + (1 - y_i)\ln(1 - \hat{y}_i)\right]")
T.doan(f"**Epoch 1, MB1** ($y = {vec(B1_1['y'], 0)}$) và **MB2** ($y = {vec(B1_2['y'], 0)}$):")
T.ct(bce_mini_ct(B1_1), bce_mini_ct(B1_2))

# ---------------------------------------------------------------- Bước 4
T.muc("Bước 4: Đạo hàm dw, db (có Regularization L2)")
T.ct(r"dw = \frac{1}{m_b} X_b^{\top} e + \alpha w, \qquad db = \frac{1}{m_b}\sum_{i=1}^{m_b} e_i")
XTE1 = B1_1['x'].T @ B1_1['e']
XTE2 = B1_2['x'].T @ B1_2['e']
AW1 = ALPHA * B1_1['w_truoc']
AW2 = ALPHA * B1_2['w_truoc']
T.doan(f"**Epoch 1, MB1** ($e = {vec(B1_1['e'])}$):")
T.ct(r"X_b^{\top} e = " + vec(XTE1) + r",\qquad \alpha w^{(0)} = " + vec(AW1, 0),
     r"dw = \frac{1}{" + str(B1_1['mb']) + r"}\, " + vec(XTE1) + r" + \alpha w = " + vec(B1_1['dw']),
     r"db = \frac{1}{" + str(B1_1['mb']) + r"}\left(" + tex(B1_1['e'][0]) + " + " + tex(B1_1['e'][1], ngoac=True) + " + "
     + tex(B1_1['e'][2]) + r"\right) = " + tex(B1_1['db']))
T.doan(f"**Epoch 1, MB2** ($e = {vec(B1_2['e'])}$):")
T.ct(r"X_b^{\top} e = " + vec(XTE2) + r",\qquad \frac{1}{" + str(B1_2['mb']) + r"}\, X_b^{\top} e = " + vec(XTE2 / B1_2['mb'])
     + r",\qquad \alpha w = " + vec(AW2, 6),
     r"dw = \frac{1}{" + str(B1_2['mb']) + r"}\, " + vec(XTE2) + r" + \alpha w = " + vec(B1_2['dw']),
     r"db = \frac{1}{" + str(B1_2['mb']) + r"}\left(" + tex(B1_2['e'][0], ngoac=True) + " + " + tex(B1_2['e'][1], ngoac=True) + " + "
     + tex(B1_2['e'][2]) + r"\right) = " + tex(B1_2['db']))

# ---------------------------------------------------------------- Bước 5
T.muc("Bước 5: Cập nhật tham số với Momentum")
T.ct(r"v_w \leftarrow \mu\, v_w - \eta\, dw,\quad w \leftarrow w + v_w, \qquad v_b \leftarrow \mu\, v_b - \eta\, db,\quad b \leftarrow b + v_b")
T.doan("**Epoch 1, MB1:**")
T.ct(r"v_w = " + tex(MU, 1) + r" \cdot " + vec(B1_1['vw_truoc']) + r" - " + tex(LR, 1) + r" \cdot " + vec(B1_1['dw'])
     + r" = " + vec(B1_1['vw']),
     r"w = " + vec(B1_1['w_truoc']) + r" + v_w = " + vec(B1_1['w']),
     r"v_b = " + tex(MU, 1) + r" \cdot 0 - " + tex(LR, 1) + r" \cdot " + tex(B1_1['db'])
     + r" = " + tex(B1_1['vb']) + r",\qquad b = 0 + " + tex(B1_1['vb'], ngoac=True) + r" = " + tex(B1_1['b']))
T.doan("**Epoch 1, MB2:**")
T.ct(r"v_w = " + tex(MU, 1) + r" \cdot " + vec(B1_2['vw_truoc']) + r" - " + tex(LR, 1) + r" \cdot " + vec(B1_2['dw'])
     + r" = " + vec(B1_2['vw']),
     r"w = " + vec(B1_2['w_truoc']) + r" + v_w = " + vec(B1_2['w']),
     r"v_b = " + tex(MU, 1) + r" \cdot " + tex(B1_2['vb_truoc'], ngoac=True) + r" - " + tex(LR, 1) + r" \cdot "
     + tex(B1_2['db'], ngoac=True) + r" = " + tex(B1_2['vb']) + r",\qquad b = " + tex(B1_2['b_truoc']) + r" + " + tex(B1_2['vb']) + r" = " + tex(B1_2['b']))

# ---------------------------------------------------------------- Bước 6
T.muc("Bước 6: Loss sau epoch, hàm mục tiêu J và quy tắc adaptive")
T.ct(rf"BCE = -\frac{{1}}{{m}}\sum_{{i=1}}^{{m}}\left[y_i \ln \hat{{y}}_i + (1 - y_i)\ln(1 - \hat{{y}}_i)\right]\ (m = {N}), \qquad "
     rf"J = BCE + \frac{{\alpha}}{{2}}\sum_{{j=1}}^{{{NF}}} w_j^2")
T.doan(f"Cải thiện khi $J < \\text{{best}} - \\text{{tol}}$ (`tol` $= {so(TOL, 4)}$); sau {NI} epoch không cải thiện, chia $\\eta$ cho 5 nếu $\\eta/5 > 10^{{-6}}$, ngược lại dừng.")
T.doan(f"**Epoch 1** ($y = {vec(E1['y'], 0)}$; `best` $\\leftarrow {tex(E1['best'], 6)}$, `no_improve` $= 0$):")
T.ct(r"z = " + vec(E1['z_all']), r"\hat{y} = " + vec(E1['p_all']),
     r"J = " + tex(E1['loss'], 6) + r" + " + tex(E1['reg'], 6) + r" = " + tex(E1['obj'], 6))
T.doan(f"**Epoch 2** ($w = {vec(E2['w'])}$, $b = {tex(E2['b'])}$; `best` $\\leftarrow {tex(E2['best'], 6)}$, `no_improve` $= 0$):")
T.ct(r"z = " + vec(E2['z_all']), r"\hat{y} = " + vec(E2['p_all']),
     r"J = " + tex(E2['loss'], 6) + r" + " + tex(E2['reg'], 6) + r" = " + tex(E2['obj'], 6))
T.bang("Epoch 2: $z$, xác suất và sai số của từng đánh giá", "ct-lr-e2-mau",
       ["MB", "Mã", "$y_i$", "$z_i$", "$\\hat{y}_i$", "$e_i$"],
       [[f"MB {bi + 1}", D[int(b['idx'][k])], so(b['y'][k], 0), so(b['z'][k]), so(b['p'][k]), so(b['e'][k])]
        for bi, b in enumerate(V2) for k in range(len(b['idx']))],
       rong="1.3,1.2,1.0,1.6,1.6,1.6", can="cccrrr")
T.bang("Epoch 2: BCE, đạo hàm $dw$ và $db$ của hai mini-batch", "ct-lr-e2-dh",
       ["Mini-batch", "BCE"] + [f"$dw_{{{t}}}$" for t in VOCAB] + ["$db$"],
       [[f"MB {bi + 1} ({ds_ten(b['idx'])})", so(b['bce'])] + [so(b['dw'][j]) for j in range(NF)] + [so(b['db'])]
        for bi, b in enumerate(V2)],
       rong="3.2," + ",".join(["1.5"] * (NF + 2)), can="l" + "r" * (NF + 2))
for bi, b in enumerate(V2):
    dong_up = []
    for j, t in enumerate(VOCAB):
        dong_up.append([f"`{t}`", so(b['w_truoc'][j]), so(b['vw_truoc'][j]), so(b['dw'][j]),
                        so(b['vw'][j]), so(b['w'][j])])
    dong_up.append(["`b`", so(b['b_truoc']), so(b['vb_truoc']), so(b['db']), so(b['vb']), so(b['b'])])
    T.bang(f"Epoch 2, mini-batch {bi + 1}: cập nhật Momentum", f"ct-lr-e2-capnhat{bi + 1}",
           ["Tham số", "Trước", "$v$ trước", "$dw$ / $db$", "$v$ sau", "Sau"], dong_up,
           rong="1.8,2.2,2.2,2.2,2.2,2.2", can="lrrrrr")

# ---------------------------------------------------------------- Kết quả trung gian
T.muc("Kết quả trung gian đến khi dừng")


def ghi_epoch(e):
    if e['dung']:
        return "Dừng"
    if e['giam_lr']:
        return f"Giảm η → {so_lr(e['lr_after'])}"
    if e['epoch'] == TL['best_epoch_']:
        return "Best cuối"
    return "Cải thiện" if e['cai_thien'] else "Không cải thiện"


T.bang("Lịch sử từng epoch", "ct-lr-lichsu",
       ["Ep", "$\\eta$", "loss", "J", "best", "no_improve", "Ghi chú"],
       [[e['epoch'], so_lr(e['lr']), so(e['loss'], 6), so(e['obj'], 6), so(e['best'], 6),
         e['no_improve'], ghi_epoch(e)] for e in VONG],
       rong="0.8,1.6,1.6,1.6,1.6,1.4,2.6", can="crrrrrl")
MOC = {1, 2, TL['best_epoch_'], TL['n_iter_']}
for e in VONG:
    if e['giam_lr']:
        MOC.add(e['epoch'])
dong_moc = []
for e in VONG:
    if e['epoch'] not in MOC:
        continue
    dong_moc.append([e['epoch'], so_lr(e['lr']), so(e['loss'], 6), so(e['obj'], 6)]
                    + [so(e['w'][j]) for j in range(NF)] + [so(e['b']), ghi_epoch(e)])
T.bang("Các mốc thay đổi η, best, dừng và tham số", "ct-lr-moc",
       ["Ep", "$\\eta$", "loss", "J"] + [f"$w_{j + 1}$" for j in range(NF)] + ["$b$", "Ghi chú"], dong_moc,
       rong="0.8,1.6,1.6,1.6," + ",".join(["1.3"] * (NF + 1)) + ",2.3",
       can="c" + "r" * (NF + 4) + "l")
T.doan(f"Dừng ở epoch {TL['n_iter_']} (`best_epoch_` $= {TL['best_epoch_']}$, `converged_` $= {str(bool(TL['converged_'])).lower()}$): $w = {vec(TL['w'])}$, $b = {tex(TL['b'])}$.")

# ---------------------------------------------------------------- Giải thích đầu ra
T.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
DEM_VAL = dem_tu(R_VAL.Review, NGRAM_MAX)
VAL_PRESENT = [(t, DEM_VAL.get(t, 0)) for t in VOCAB if DEM_VAL.get(t, 0) > 0]
assert VAL_PRESENT
present_text = ", ".join(f"`{t}` xuất hiện {so(c, 0)} lần" for t, c in VAL_PRESENT)
present_keys = [t for t, _ in VAL_PRESENT]
T.doan(f"Khi dự đoán một đánh giá mới, mô hình chuyển văn bản sang vector TF-IDF theo từ vựng đã học, tính điểm tuyến tính $z = x\\cdot w + b$ (từ tiêu cực có trọng số dương đẩy $z$ tăng, từ tích cực có trọng số âm kéo $z$ giảm), đưa qua hàm Sigmoid ra xác suất $\\hat{{y}}$ rồi so với ngưỡng quyết định. Minh họa trên dòng {HANG_VAL}: “{R_VAL.Review}” (`Rating` $= {int(R_VAL.Rating)}$, `urgent` $= {R_VAL_URGENT}$; trong từ vựng chỉ có {present_text}):")
idf_val_ct = r",\quad ".join(
    rf"idf_{{{t}}} = \ln\left(\frac{{1 + {N}}}{{1 + {DF[t]}}}\right) + 1 = {tex(IDF[TERM.index(t)])}"
    for t in present_keys)
T.ct(idf_val_ct + r", \qquad "
     r"x_{\text{validation}} = " + vec(X_VAL_TAY[0]) + r" \quad \text{(" + ", ".join(VOCAB) + r")}",
     r"w = " + vec(TL['w']) + r",\qquad b = " + tex(TL['b']),
     r"z = " + vec(X_VAL_TAY[0]) + r" \cdot " + vec(TL['w']) + r" + (" + tex(TL['b']) + r") = " + tex(z_val) + r",\qquad "
     r"\hat{y} = \sigma(z) = \frac{1}{1 + e^{" + tex(-z_val) + r"}} = " + tex(p_val))
dau_so_sanh = "≥" if P_CHOT >= NGUONG_CHOT else "nhỏ hơn"
co_khan = 1 if P_CHOT >= NGUONG_CHOT else 0
T.doan(f"Mô hình nhỏ (ngưỡng 0,5): $\\hat{{y}} = {so(p_val)}$ {'≥' if nhan_val == 1 else 'nhỏ hơn'} 0,5 → `urgent = {nhan_val}` (nhãn thật: {R_VAL_URGENT}). Mô hình đã chốt (`max_features = {nguyen(P['max_features'])}`, `min_df = {MIN_DF}`, `sublinear_tf = {gt_text(SUBLINEAR)}`, {nguyen(len(TRAIN))} mẫu train): xác suất $= {so(P_CHOT, 6)}$, ngưỡng recall $\\ge {so(URGENT_RECALL, 2)}$ là {so(NGUONG_CHOT, 6)}; {so(P_CHOT, 6)} {dau_so_sanh} {so(NGUONG_CHOT, 6)} → gắn cờ `urgent = {co_khan}` (tại ngưỡng 0,5 là {NHAN_CHOT}). Khớp `src/train_logistic.py`.")

# ---------------------------------------------------------------- ghép Task 3, 4, 5
T.muc("Ghép Task 3 (Số sao), Task 4 (Cảm xúc) và Task 5 (Cần phản hồi gấp) trên dòng 10537")
STAR_MODEL = mo_hinh_chot("so_sao__lasso")
SENT_MODEL = mo_hinh_chot("cam_xuc__softmax")
STARS = float(STAR_MODEL.predict(X_NORM)[0])
P_SENT = np.asarray(ordered_proba(SENT_MODEL, X_NORM, SENTIMENT_CLASSES))[0]
SENT = SENTIMENT_CLASSES[int(np.argmax(P_SENT))]
P_URGENT = float(CHOT.predict_proba(X_NORM)[:, 1][0])
URGENT = bool(P_URGENT >= NGUONG_CHOT)
khop("xác suất khẩn của mô hình chốt (phần trên và phần ghép)", P_URGENT, P_CHOT)
dk1 = bool(SENT == "Tieu_cuc" and STARS >= STAR_POSITIVE)
dk2 = bool(SENT == "Tich_cuc" and STARS < STAR_NEGATIVE)
dk3 = bool(URGENT and SENT == "Tich_cuc")
ly_do_tay = ("số sao cao nhưng cảm xúc tiêu cực" if dk1
             else "số sao thấp nhưng cảm xúc tích cực" if dk2
             else "cần phản hồi gấp nhưng cảm xúc tích cực" if dk3 else "")
ly_do_find = find_conflict(STARS, SENT, URGENT)
OUT = predict_reviews(VAL_TEXTS, STAR_MODEL, SENT_MODEL, CHOT, NGUONG_CHOT)
khop("Task 3: số sao (tính tay vs predict_reviews)", STARS, OUT["stars"].iloc[0])
khop("Task 4: ba xác suất cảm xúc (tính tay vs predict_reviews)",
     P_SENT, [OUT[f"p_{c}"].iloc[0] for c in SENTIMENT_CLASSES])
assert SENT == OUT["sentiment"].iloc[0]
khop("Task 5: xác suất khẩn (tính tay vs predict_reviews)", P_URGENT, OUT["p_urgent"].iloc[0])
khop("Task 5: cờ khẩn (tính tay vs predict_reviews)", int(URGENT), int(OUT["urgent"].iloc[0]))
MA_MAU_THUAN = {"": 0, "số sao cao nhưng cảm xúc tiêu cực": 1, "số sao thấp nhưng cảm xúc tích cực": 2,
                "cần phản hồi gấp nhưng cảm xúc tích cực": 3}
khop("mã lý do mâu thuẫn: tính tay vs find_conflict", MA_MAU_THUAN[ly_do_tay], MA_MAU_THUAN[ly_do_find])
khop("mã lý do mâu thuẫn: tính tay vs predict_reviews", MA_MAU_THUAN[ly_do_tay],
     MA_MAU_THUAN[OUT["conflict"].iloc[0]])
assert ly_do_tay == ly_do_find == OUT["conflict"].iloc[0]

TEN_CAM_XUC = {"Tieu_cuc": "Tiêu cực", "Trung_lap": "Trung lập", "Tich_cuc": "Tích cực"}
T.doan(f"Ba mô hình đã chốt dự đoán trên đúng đánh giá validation dòng {HANG_VAL}. Task 3 (Số sao) dùng Lasso: số sao $= {so(STARS)}$ (cắt về [1, 5]). Task 4 (Cảm xúc) dùng Softmax: xác suất Tiêu cực $= {so(P_SENT[0])}$, Trung lập $= {so(P_SENT[1])}$, Tích cực $= {so(P_SENT[2])}$, lớp có xác suất lớn nhất là {TEN_CAM_XUC[SENT]}. Task 5 (Cần phản hồi gấp) dùng Logistic: xác suất khẩn $= {so(P_URGENT, 6)}$, `threshold` $= {so(NGUONG_CHOT, 6)}$, {so(P_URGENT, 6)} {'≥' if URGENT else 'nhỏ hơn'} {so(NGUONG_CHOT, 6)} nên `urgent = {int(URGENT)}` ({'khẩn' if URGENT else 'không khẩn'}).")
T.doan("Ba điều kiện mâu thuẫn trong `find_conflict` (`src/danh_gia.py`) xét lần lượt:")
CAM = TEN_CAM_XUC[SENT]
T.y(
    f"Điều kiện 1: cảm xúc Tiêu cực và số sao $\\ge {so(STAR_POSITIVE, 1)}$. Cảm xúc dự đoán là {CAM} ({'là' if SENT == 'Tieu_cuc' else 'không phải'} Tiêu cực) và số sao {so(STARS)} {'≥' if STARS >= STAR_POSITIVE else 'nhỏ hơn'} {so(STAR_POSITIVE, 1)} → điều kiện {'đúng' if dk1 else 'sai'}.",
    f"Điều kiện 2: cảm xúc Tích cực và số sao $< {so(STAR_NEGATIVE, 1)}$. Cảm xúc dự đoán là {CAM} ({'đúng là' if SENT == 'Tich_cuc' else 'không phải'} Tích cực) và số sao {so(STARS)} {'nhỏ hơn' if STARS < STAR_NEGATIVE else 'lớn hơn hoặc bằng'} {so(STAR_NEGATIVE, 1)} → điều kiện {'đúng' if dk2 else 'sai'}.",
    f"Điều kiện 3: khẩn (`urgent = 1`) và cảm xúc Tích cực. `urgent = {int(URGENT)}` ({'thỏa' if URGENT else 'không thỏa'} điều kiện khẩn vì {so(P_URGENT, 6)} {'≥' if URGENT else 'nhỏ hơn'} {so(NGUONG_CHOT, 6)}) và cảm xúc dự đoán là {CAM} ({'đúng là' if SENT == 'Tich_cuc' else 'không phải'} Tích cực) → điều kiện {'đúng' if dk3 else 'sai'}.")
ket_qua = "không có mâu thuẫn (chuỗi rỗng)" if not ly_do_tay else f"“{ly_do_tay}”"
conflict_out = OUT["conflict"].iloc[0]
conflict_text = f"“{conflict_out}”" if conflict_out else "chuỗi rỗng"
T.doan(f"Kết quả ghép: {ket_qua}. Tính tay theo ba điều kiện, `find_conflict` và `predict_reviews` đều cho cùng kết quả; `predict_reviews` trả về `stars` $= {so(OUT['stars'].iloc[0])}$, `sentiment` = {TEN_CAM_XUC[OUT['sentiment'].iloc[0]]} (`{OUT['sentiment'].iloc[0]}`), `p_urgent` $= {so(OUT['p_urgent'].iloc[0], 6)}$, `urgent` = {str(bool(OUT['urgent'].iloc[0])).lower()}, `conflict` = {conflict_text}.")
T.doan("Đã đối chiếu với `src/train_logistic.py`: các đại lượng TF-IDF, trọng số, bias, loss từng epoch, hàm mục tiêu, dự đoán và nhãn `urgent` trùng với mô hình tính tay; phần ghép trùng `src/danh_gia.py` (`find_conflict`, `predict_reviews`).")

T.ghi("review_khan")
