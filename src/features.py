"""Biến đổi học thống kê từ dữ liệu (roadmap mục 3.2). Tất cả nằm trong Pipeline, chỉ fit trên train."""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import (AGENT_COL, AGENT_MAX_CATEGORIES, CAT_FEATURES, CHANGEABLE_FEATURES, COUNTRY_COL, COUNTRY_MAX_CATEGORIES, COUNTRY_MISSING,
                        EXTRA_GROUPS, IQR_COLS,
                        IQR_K, NUM_FEATURES, TEXT_MAX_FEATURES, TEXT_MIN_DF)


# ---------------------------------------------------------------- Ngoại lệ theo tứ phân vị (buổi 2)
class IQRClipper(BaseEstimator, TransformerMixin):
    """Fit ngưỡng Q1 - k·IQR, Q3 + k·IQR trên train, rồi cắt (clip) giá trị ngoài ngưỡng."""

    def __init__(self, k=IQR_K):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        self.lo_, self.hi_ = q1 - self.k * (q3 - q1), q3 + self.k * (q3 - q1)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


# ---------------------------------------------------------------- Bảng đơn (xac_suat_huy, thoi_diem_huy, luat_rui_ro_huy)
def booking_columns(changeable=False):
    num = NUM_FEATURES + (CHANGEABLE_FEATURES if changeable else [])
    return num, CAT_FEATURES, [COUNTRY_COL]


def booking_preprocessor(linear=True, changeable=False, country_max_categories=COUNTRY_MAX_CATEGORIES, iqr_k=IQR_K,
                         agent_max_categories=AGENT_MAX_CATEGORIES, **extra):
    """linear=True: IQRClipper + StandardScaler cho Logistic/Softmax. linear=False: cho cây / rừng (không chuẩn hóa).
    extra: bật/tắt từng nhóm đặc trưng thêm, ví dụ them_dai_ly=True (config.EXTRA_GROUPS)."""
    num, cat, country = booking_columns(changeable)
    added = [c for g, cols in EXTRA_GROUPS.items() if extra.pop(g, False) for c in cols]
    if extra:
        raise TypeError(f"Tham số tiền xử lý không có: {sorted(extra)}")
    num = num + [c for c in added if c != AGENT_COL]
    clip_cols = [c for c in IQR_COLS if c in num]
    other_num = [c for c in num if c not in clip_cols]
    country_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=COUNTRY_MISSING)),
        ("onehot", OneHotEncoder(max_categories=country_max_categories, handle_unknown="infrequent_if_exist")),
    ])
    if linear:
        num_parts = [("num_iqr", Pipeline([("iqr", IQRClipper(iqr_k)), ("scale", StandardScaler())]), clip_cols),
                     ("num", StandardScaler(), other_num)]
    else:
        num_parts = [("num", "passthrough", clip_cols + other_num)]
    return ColumnTransformer(num_parts + [
        ("country", country_pipe, country),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ] + ([("agent", OneHotEncoder(max_categories=agent_max_categories, handle_unknown="infrequent_if_exist"),
           [AGENT_COL])] if AGENT_COL in added else []), verbose_feature_names_out=False)


def booking_X(df, changeable=False):
    num, cat, country = booking_columns(changeable)
    X = df[num + cat + country + sum(EXTRA_GROUPS.values(), [])].copy()    # nhóm nào dùng do Pipeline chọn
    for c in cat + country + [AGENT_COL]:
        X[c] = X[c].astype(object)
    X[COUNTRY_COL] = X[COUNTRY_COL].where(X[COUNTRY_COL].notna(), np.nan)
    return X


# ---------------------------------------------------------------- Bảng theo đêm (du_bao_phong)
NIGHT_CAT = ["hotel", "day_of_week", "month"]
NIGHT_NUM_CAL = ["is_weekend", "year"]


def night_columns(k):
    return [f"otb_{k}", f"otb_{k + 7}", f"otb_{k + 14}", f"exp_cancel_{k}"]


NIGHT_DERIVED = ["otb_city", "tang_7", "tang_14", "ty_le_huy_ky_vong", "log_otb", "ty_le_huy_binh_phuong"]


def night_numbers(X, k):
    """Cột số của mốc k, thêm các cột suy ra từ chính chúng (đều biết tại ngày d-k, không học gì từ dữ liệu):
    otb_city: otb_k riêng của City Hotel (hai khách sạn có tỷ lệ otb -> phòng có khách khác nhau);
    tang_7, tang_14: số phòng đặt thêm trong 7 / 14 ngày trước mốc k;
    ty_le_huy_ky_vong = exp_cancel_k / (1 + otb_k) và bình phương của nó; log_otb = log(1 + otb_k)."""
    now, week1, week2, cancel = (X[c] for c in night_columns(k))
    ratio = cancel / (1 + now)
    return X[night_columns(k) + NIGHT_NUM_CAL].assign(
        otb_city=now * X["hotel"].eq("City Hotel"), tang_7=now - week1, tang_14=now - week2,
        ty_le_huy_ky_vong=ratio, log_otb=np.log1p(now), ty_le_huy_binh_phuong=ratio ** 2)


def _night_names(transformer, columns):
    return [c for c in columns if c != "hotel"] + NIGHT_DERIVED


def night_preprocessor(k):
    num = Pipeline([("derive", FunctionTransformer(night_numbers, kw_args={"k": k}, feature_names_out=_night_names)),
                    ("scale", StandardScaler())])
    return ColumnTransformer([
        ("num", num, night_columns(k) + NIGHT_NUM_CAL + ["hotel"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), NIGHT_CAT),
    ], verbose_feature_names_out=False)


class RatioBaseline(BaseEstimator, RegressorMixin):
    """Mốc nghiệp vụ du_bao_phong: occupied = otb_k × (tổng occupied / tổng otb_k trên train)."""

    def __init__(self, col="otb_7"):
        self.col = col

    def fit(self, X, y):
        self.ratio_ = float(np.sum(y) / np.sum(X[self.col]))
        return self

    def predict(self, X):
        return self.ratio_ * np.asarray(X[self.col], dtype=float)


# ---------------------------------------------------------------- Văn bản (review_khan, cam_xuc, so_sao)
def tfidf_vectorizer(max_features=TEXT_MAX_FEATURES, min_df=TEXT_MIN_DF, ngram_max=2, sublinear_tf=False):
    # Không dùng stop_words='english': danh sách này xóa "not", "no" (xem EDA review mục 4).
    return TfidfVectorizer(min_df=min_df, max_features=max_features, ngram_range=(1, ngram_max),
                           sublinear_tf=sublinear_tf)


NEGATIONS = {"not", "no", "never"}


@lru_cache(maxsize=None)
def opinion_words(kind):
    """Từ điển cảm xúc Hu & Liu (KDD 2004), kind = 'positive' / 'negative'. Cố định, không học từ dữ liệu của dự án."""
    text = (Path(__file__).parent / "lexicon" / f"{kind}.txt").read_text(encoding="utf-8")
    return frozenset(w.strip() for w in text.splitlines() if w.strip() and not w.startswith(";"))


def review_stats(text):
    """Các con số của một review, chỉ tính từ chính review đó. Tỷ lệ = số lần / tổng số từ."""
    words = re.findall(r"\b\w+\b", str(text).lower())
    n = max(len(words), 1)
    good, bad = opinion_words("positive"), opinion_words("negative")
    pos, neg = sum(w in good for w in words), sum(w in bad for w in words)
    not_good = sum(w in NEGATIONS and any(x in good for x in words[i + 1:i + 3]) for i, w in enumerate(words))
    return {"ty_le_khen": pos / n, "ty_le_che": neg / n,
            "lan_lon_khen_che": min(pos, neg) / n,                       # cao khi review vừa khen vừa chê
            "can_bang_khen_che": (pos - neg) / max(pos + neg, 1),        # 1 = toàn khen, -1 = toàn chê
            "ty_le_phu_dinh": sum(w in NEGATIONS for w in words) / n, "ty_le_phu_dinh_tu_khen": not_good / n,
            "log_so_tu": float(np.log1p(len(words)))}


class TextFeatures(TransformerMixin, BaseEstimator):
    """TF-IDF ghép thêm các con số của review_stats. Mỗi con số chia cho phân vị 99% của |giá trị| trên train rồi cắt
    về [-1, 1] để cùng thang với TF-IDF (nếu không, cột lớn sẽ lấn át và gradient descent khó hội tụ)."""

    def __init__(self, tfidf=None, columns=()):
        self.tfidf = tfidf
        self.columns = columns

    def _stats(self, X):
        rows = [review_stats(t) for t in X]
        return np.array([[r[c] for c in self.columns] for r in rows], dtype=float).reshape(len(rows), -1)

    def fit(self, X, y=None):
        self.tfidf_ = clone(self.tfidf).fit(X)
        q = np.percentile(np.abs(self._stats(X)), 99, axis=0)
        self.scale_ = np.where(q > 0, q, 1.0)
        return self

    def transform(self, X):
        return sp.hstack([self.tfidf_.transform(X), np.clip(self._stats(X) / self.scale_, -1, 1)], format="csr")

    @property
    def vocabulary_(self):
        return self.tfidf_.vocabulary_

    def get_feature_names_out(self, input_features=None):
        return np.r_[self.tfidf_.get_feature_names_out(), np.asarray(self.columns, dtype=object)]


class ClipRegressor(BaseEstimator, RegressorMixin):
    """Bọc một hồi quy, cắt dự đoán về [lo, hi] (so_sao: số sao 1..5)."""

    def __init__(self, estimator=None, lo=1.0, hi=5.0):
        self.estimator = estimator
        self.lo = lo
        self.hi = hi

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.estimator_.predict(X), self.lo, self.hi)
