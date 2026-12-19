"""Biến đổi học thống kê từ dữ liệu (roadmap mục 3.2). Tất cả nằm trong Pipeline, chỉ fit trên train."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import (CAT_FEATURES, CHANGEABLE_FEATURES, COUNTRY_COL, COUNTRY_MAX_CATEGORIES, IQR_COLS,
                        IQR_K, NUM_FEATURES, TEXT_MAX_FEATURES, TEXT_MIN_DF, THEME_MAX_FEATURES,
                        THEME_MIN_DF)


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


def booking_preprocessor(linear=True, changeable=False, country_max_categories=COUNTRY_MAX_CATEGORIES, iqr_k=IQR_K):
    """linear=True: IQRClipper + StandardScaler cho Logistic/Softmax. linear=False: cho Decision Tree (không chuẩn hóa)."""
    num, cat, country = booking_columns(changeable)
    clip_cols = [c for c in IQR_COLS if c in num]
    other_num = [c for c in num if c not in clip_cols]
    country_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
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
    ], verbose_feature_names_out=False)


def booking_X(df, changeable=False):
    num, cat, country = booking_columns(changeable)
    X = df[num + cat + country].copy()
    for c in cat + country:
        X[c] = X[c].astype(object)
    X[COUNTRY_COL] = X[COUNTRY_COL].where(X[COUNTRY_COL].notna(), np.nan)
    return X


# ---------------------------------------------------------------- Bảng theo đêm (du_bao_phong)
NIGHT_CAT = ["hotel", "day_of_week", "month"]
NIGHT_NUM_CAL = ["is_weekend", "year"]


def night_columns(k):
    return [f"otb_{k}", f"otb_{k + 7}", f"otb_{k + 14}", f"exp_cancel_{k}"]


def night_preprocessor(k):
    return ColumnTransformer([
        ("num", StandardScaler(), night_columns(k) + NIGHT_NUM_CAL),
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


# ---------------------------------------------------------------- Văn bản (review_khan, cam_xuc, so_sao, chu_de_phan_nan)
def count_vectorizer(binary=False, max_features=TEXT_MAX_FEATURES, min_df=TEXT_MIN_DF, ngram_max=1):
    # Không dùng stop_words='english': danh sách này xóa "not", "no" (xem EDA review mục 4).
    return CountVectorizer(binary=binary, min_df=min_df, max_features=max_features, ngram_range=(1, ngram_max))


def tfidf_vectorizer(max_features=TEXT_MAX_FEATURES, min_df=TEXT_MIN_DF, ngram_max=2, sublinear_tf=False):
    return TfidfVectorizer(min_df=min_df, max_features=max_features, ngram_range=(1, ngram_max),
                           sublinear_tf=sublinear_tf)


def _to_dense(X):
    return X.toarray()


def theme_vectorizer(max_features=THEME_MAX_FEATURES, min_df=THEME_MIN_DF):
    """chu_de_phan_nan: bỏ stop word để thành phần chính không bị từ phổ biến chi phối; rồi chuyển sang ma trận đặc cho PCA."""
    return [("tfidf", TfidfVectorizer(min_df=min_df, max_features=max_features, stop_words="english")),
            ("dense", FunctionTransformer(_to_dense, accept_sparse=True))]


class ColumnSigner(BaseEstimator, TransformerMixin):
    """Đổi dấu một số thành phần chính để đầu dương là đầu có nghĩa (dấu của PCA là tùy ý)."""

    def __init__(self, signs=None):
        self.signs = signs

    def fit(self, X, y=None):
        n = np.asarray(X).shape[1]
        s = np.ones(n)
        for i, v in (self.signs or {}).items():
            if i < n:
                s[i] = v
        self.s_ = s
        return self

    def transform(self, X):
        return np.asarray(X) * self.s_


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
