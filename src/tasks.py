"""Định nghĩa các bài M1-M9: dữ liệu của từng tập (train/val/test), nhãn, chỉ số chính, thuật toán được dùng."""
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config
from src.config import HORIZONS, M4_TEST_START, M4_VAL_START, SENTIMENT_CLASSES, TIMING_CLASSES

TASKS = {
    "M1": {"name": "Xác suất hủy", "kind": "binary", "metric": "f1", "label": "is_canceled",
           "algos": ["dummy", "logistic", "decision_tree"]},
    "M2": {"name": "Thời điểm hủy (đơn đã hủy)", "kind": "multiclass", "metric": "f1_macro",
           "label": "cancel_timing", "classes": TIMING_CLASSES, "algos": ["dummy", "softmax", "decision_tree"]},
    "M3": {"name": "Cây luật nhóm rủi ro", "kind": "binary", "metric": "f1", "label": "is_canceled",
           "algos": ["decision_tree"]},
    **{f"M4_k{k}": {"name": f"Dự báo phòng có khách, mốc {k} ngày", "kind": "regression", "metric": "mae",
                    "label": "occupied_rooms", "k": k,
                    "algos": ["dummy", "linear_regression", "ridge", "lasso"]} for k in HORIZONS},
    "M5": {"name": "Cờ cần phản hồi gấp", "kind": "binary", "metric": "pr_auc", "label": "urgent",
           "algos": ["dummy", "bernoulli_nb", "logistic"]},
    "M6": {"name": "Cảm xúc 3 mức", "kind": "multiclass", "metric": "f1_macro", "label": "sentiment",
           "classes": SENTIMENT_CLASSES, "algos": ["dummy", "multinomial_nb", "softmax"]},
    "M7": {"name": "Dự đoán số sao", "kind": "regression", "metric": "mae", "label": "Rating",
           "algos": ["dummy", "linear_regression", "ridge", "lasso"]},
    "M8": {"name": "Chủ đề phàn nàn (PCA)", "kind": "pca", "metric": "explained_variance", "label": None,
           "algos": ["pca"]},
    "M9": {"name": "Luật chủ đề kéo điểm xuống", "kind": "binary", "metric": "f1_macro", "label": "urgent",
           "algos": ["dummy", "decision_tree", "logistic"]},
}
BOOKING_TASKS = {"M1", "M2", "M3"}
REVIEW_TASKS = {"M5", "M6", "M7", "M8", "M9"}
NIGHTLY_CACHE = config.PROCESSED_DIR / "nightly.parquet"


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


def time_split(nights):
    return pd.Series(np.where(nights < M4_VAL_START, "train", np.where(nights < M4_TEST_START, "val", "test")),
                     index=nights.index)


def nightly():
    """Bảng theo đêm có exp_cancel_k (dùng P(hủy) của M1 đã chốt). Lưu cache; xóa khi chốt lại M1."""
    if NIGHTLY_CACHE.exists() and not is_smoke():
        return pd.read_parquet(NIGHTLY_CACHE)
    from src.clean import add_derived, load_bookings_raw
    from src.features import booking_X
    from src.nightly import build_nightly
    from src.runs import load_final
    raw = load_bookings_raw()
    d = add_derived(raw)
    d["country"] = d["country"].astype(object)
    p = pd.Series(load_final("M1", config.MAIN_ALGO["M1"]).predict_proba(booking_X(d, True))[:, 1], index=raw.index)
    night = build_nightly(raw, p_cancel=p)
    night["split"] = time_split(night.night)
    night = night.sort_values(["night", "hotel"]).reset_index(drop=True)
    if not is_smoke():
        night.to_parquet(NIGHTLY_CACHE)
    return night


def clear_nightly_cache():
    NIGHTLY_CACHE.unlink(missing_ok=True)


def rows(task, split):
    """Các dòng dữ liệu gốc của một tập (đủ cột), dùng khi cần thông tin ngoài X, y."""
    if task in BOOKING_TASKS:
        df = _bookings()
        if task == "M2":
            df = df[df.is_canceled == 1]
    elif task.startswith("M4"):
        df = nightly()
    else:
        df = _reviews()
        if task == "M8":
            df = df[df.urgent == 1]
    return df[df.split == split]


def theme_scores(texts):
    from src.runs import load_final
    from src.train_pca import theme_names
    m8 = load_final("M8", config.MAIN_ALGO["M8"])
    return pd.DataFrame(m8.transform(texts), columns=theme_names(m8.named_steps["model"].n_components_),
                        index=texts.index)


def load(task, split):
    """(X, y) của một bài trên một tập."""
    from src.features import booking_X
    d = rows(task, split)
    label = TASKS[task]["label"]
    y = d[label].to_numpy() if label else None
    if task in BOOKING_TASKS:
        return booking_X(d, changeable=True), y
    if task.startswith("M4"):
        return d, y
    if task == "M9":
        return theme_scores(d.Review), y
    return d.Review, y


def prep_steps(task, algo, changeable=False):
    """Các bước tiền xử lý đặt trước mô hình trong Pipeline, tùy bài và thuật toán."""
    from src.features import (booking_preprocessor, count_vectorizer, night_preprocessor, theme_vectorizer,
                              tfidf_vectorizer)
    if algo == "dummy" or task == "M9":
        return []
    if task in BOOKING_TASKS:
        return [("prep", booking_preprocessor(linear=algo != "decision_tree", changeable=changeable))]
    if task.startswith("M4"):
        return [("prep", night_preprocessor(TASKS[task]["k"]))]
    if task == "M8":
        return theme_vectorizer()
    if algo == "bernoulli_nb":
        return [("vec", count_vectorizer(binary=True))]
    if algo == "multinomial_nb":
        return [("vec", count_vectorizer())]
    if algo == "linear_regression":
        return [("vec", tfidf_vectorizer(config.M7_LINEAR_MAX_FEATURES))]
    return [("vec", tfidf_vectorizer())]


def pipeline(task, algo, estimator, changeable=False):
    """Pipeline = tiền xử lý của bài + mô hình. M7: dự đoán được cắt về [1, 5]."""
    from src.features import ClipRegressor
    if task == "M7":
        estimator = ClipRegressor(estimator, lo=1.0, hi=5.0)
    return Pipeline(prep_steps(task, algo, changeable) + [("model", estimator)])
