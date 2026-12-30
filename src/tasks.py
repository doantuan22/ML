"""Khai báo 5 task: mỗi task một nhãn, một model. Kèm cách đọc dữ liệu từng tập và dựng Pipeline cho task."""
import os
from functools import lru_cache

import numpy as np
from sklearn.pipeline import Pipeline

from src import config
from src.config import SENTIMENT_CLASSES, TIMING_CLASSES

# "algos": mốc dummy và thuật toán của task. "so": số thứ tự task, "chuc_nang": màn hình dùng nó trong ứng dụng.
TASKS = {
    "xac_suat_huy": {"so": 1, "chuc_nang": "huy_phong", "name": "Có hủy không", "kind": "binary", "metric": "f1",
                     "label": "is_canceled", "algos": ["dummy", "random_forest"]},
    "thoi_diem_huy": {"so": 2, "chuc_nang": "huy_phong", "name": "Thời điểm hủy", "kind": "multiclass",
                      "metric": "f1_macro", "label": "cancel_timing", "classes": TIMING_CLASSES,
                      "algos": ["dummy", "random_forest"]},
    "so_sao": {"so": 3, "chuc_nang": "danh_gia", "name": "Số sao", "kind": "regression", "metric": "mae",
               "label": "Rating", "algos": ["dummy", "lasso"]},
    "cam_xuc": {"so": 4, "chuc_nang": "danh_gia", "name": "Cảm xúc", "kind": "multiclass", "metric": "f1_macro",
                "label": "sentiment", "classes": SENTIMENT_CLASSES, "algos": ["dummy", "softmax"]},
    "review_khan": {"so": 5, "chuc_nang": "danh_gia", "name": "Cần phản hồi gấp", "kind": "binary",
                    "metric": "pr_auc", "label": "urgent", "algos": ["dummy", "logistic"]},
}
TREE_ALGOS = {"decision_tree", "random_forest"}     # không cần cắt ngoại lệ, chuẩn hóa
BOOKING_TASKS = {t for t, s in TASKS.items() if s["chuc_nang"] == "huy_phong"}
REVIEW_TASKS = {t for t, s in TASKS.items() if s["chuc_nang"] == "danh_gia"}


def higher_is_better(task):
    return TASKS[task]["metric"] != "mae"


def is_smoke():
    return os.environ.get("HOTEL_ML_SMOKE") == "1"


def _subsample(df, n, by):
    if not is_smoke() or len(df) <= n:
        return df
    rng = np.random.default_rng(config.RANDOM_STATE)
    pos = [rng.choice(idx, max(1, round(len(idx) * n / len(df))), replace=False)
           for idx in df.groupby(by).indices.values()]
    return df.iloc[np.sort(np.concatenate(pos))]


@lru_cache(maxsize=None)
def _bookings():
    from src.clean import load_bookings
    return _subsample(load_bookings(), 6000, "is_canceled")


@lru_cache(maxsize=None)
def _reviews():
    from src.clean import load_reviews
    return _subsample(load_reviews(), 4000, "Rating")


def rows(task, split):
    """Các dòng dữ liệu gốc của một tập (đủ cột), dùng khi cần thông tin ngoài X, y."""
    if task in BOOKING_TASKS:
        df = _bookings()
        if task == "thoi_diem_huy":
            df = df[df.is_canceled == 1]
    else:
        df = _reviews()
    return df[df.split == split]


def load(task, split):
    """(X, y) của một bài trên một tập."""
    from src.features import booking_X
    d = rows(task, split)
    y = d[TASKS[task]["label"]].to_numpy()
    if task in BOOKING_TASKS:
        return booking_X(d, changeable=True), y
    return d.Review, y


def prep_params(task, algo):
    """Tham số tiền xử lý của bài + thuật toán: {tên: (mặc định, gợi ý, giải thích)}."""
    if algo == "dummy":
        return {}
    if task in BOOKING_TASKS:
        out = {"changeable": (False, None, "dùng thêm " + ", ".join(config.CHANGEABLE_FEATURES)
                              + " (cột ghi ở trạng thái cuối của đơn, chỉ để làm mốc)"),
               "country_max_categories": (config.COUNTRY_MAX_CATEGORIES, [6, 11, 16, 21, 31],
                                          "số nhóm country giữ khi one-hot (còn lại gộp thành 'khác')")}
        on = config.EXTRA_DEFAULTS.get(task, [])
        out |= {g: (g in on, None, h) for g, h in config.EXTRA_HELP.items()}
        out["agent_max_categories"] = (config.AGENT_MAX_CATEGORIES, [11, 21, 31, 51],
                                       "số nhóm đại lý giữ khi one-hot (chỉ dùng khi bật them_dai_ly)")
        if algo not in TREE_ALGOS:
            out["iqr_k"] = (config.IQR_K, [1.5, 2.0, 3.0], "hệ số k của ngưỡng cắt IQR: Q1 - k·IQR, Q3 + k·IQR")
        return out
    out = {"max_features": (config.TEXT_MAX_FEATURES, [1000, 2000, 5000, 10000, 20000, None],
                            "số từ/cụm từ tối đa giữ lại (None = tất cả)"),
           "min_df": (config.TEXT_MIN_DF, [1, 2, 3, 5, 10], "từ phải xuất hiện trong ít nhất min_df review"),
           "ngram_max": (2, [1, 2, 3], "độ dài cụm từ tối đa (1 = chỉ từ đơn)"),
           "sublinear_tf": (False, None, "dùng 1 + log(tf) thay cho tf trong TF-IDF")}
    if task in config.TEXT_EXTRA_TASKS:
        on = config.EXTRA_DEFAULTS.get(task, [])
        out |= {g: (g in on, None, h) for g, h in config.TEXT_EXTRA_HELP.items()}
    return out


def full_params(task, algo, defaults, params):
    """Đủ mọi tham số (tiền xử lý + thuật toán), giá trị thiếu lấy mặc định; bỏ tham số không thuộc bài."""
    allowed = {k: v[0] for k, v in prep_params(task, algo).items()} | dict(defaults)
    return {k: params.get(k, v) for k, v in allowed.items()}


def split_params(task, algo, params):
    prep = prep_params(task, algo)
    return ({k: v for k, v in params.items() if k in prep}, {k: v for k, v in params.items() if k not in prep})


def prep_steps(task, algo, prep=None):
    """Các bước tiền xử lý đặt trước mô hình trong Pipeline, tùy bài và thuật toán."""
    from src.features import TextFeatures, booking_preprocessor, tfidf_vectorizer
    prep = {k: v[0] for k, v in prep_params(task, algo).items()} | (prep or {})
    if algo == "dummy":
        return []
    if task in BOOKING_TASKS:
        return [("prep", booking_preprocessor(linear=algo not in TREE_ALGOS, **prep))]
    columns = [c for g, cols in config.TEXT_EXTRA_GROUPS.items() if prep.pop(g, False) for c in cols]
    vec = tfidf_vectorizer(**prep)
    return [("vec", TextFeatures(vec, columns) if columns else vec)]


def pipeline(task, algo, estimator, prep=None):
    """Pipeline = tiền xử lý của bài + mô hình. so_sao: dự đoán được cắt về [1, 5]."""
    from src.features import ClipRegressor
    if task == "so_sao":
        estimator = ClipRegressor(estimator, lo=1.0, hi=5.0)
    return Pipeline(prep_steps(task, algo, prep) + [("model", estimator)])
