"""Định nghĩa 9 bài toán: dữ liệu của từng tập (train/val/test), nhãn, chỉ số chính, thuật toán được dùng."""
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config
from src.config import HORIZONS, DU_BAO_PHONG_TEST_START, DU_BAO_PHONG_VAL_START, SENTIMENT_CLASSES, TIMING_CLASSES

TASKS = {
    "xac_suat_huy": {"name": "Xác suất hủy", "kind": "binary", "metric": "f1", "label": "is_canceled",
           "algos": ["dummy", "logistic", "decision_tree"]},
    "thoi_diem_huy": {"name": "Thời điểm hủy (đơn đã hủy)", "kind": "multiclass", "metric": "f1_macro",
           "label": "cancel_timing", "classes": TIMING_CLASSES, "algos": ["dummy", "softmax", "decision_tree"]},
    "luat_rui_ro_huy": {"name": "Cây luật nhóm rủi ro", "kind": "binary", "metric": "f1", "label": "is_canceled",
           "algos": ["decision_tree"]},
    **{f"du_bao_phong_k{k}": {"name": f"Dự báo phòng có khách, mốc {k} ngày", "kind": "regression", "metric": "mae",
                    "label": "occupied_rooms", "k": k,
                    "algos": ["dummy", "linear_regression", "ridge", "lasso"]} for k in HORIZONS},
    "review_khan": {"name": "Cờ cần phản hồi gấp", "kind": "binary", "metric": "pr_auc", "label": "urgent",
           "algos": ["dummy", "bernoulli_nb", "logistic"]},
    "cam_xuc": {"name": "Cảm xúc 3 mức", "kind": "multiclass", "metric": "f1_macro", "label": "sentiment",
           "classes": SENTIMENT_CLASSES, "algos": ["dummy", "multinomial_nb", "softmax"]},
    "so_sao": {"name": "Dự đoán số sao", "kind": "regression", "metric": "mae", "label": "Rating",
           "algos": ["dummy", "linear_regression", "ridge", "lasso"]},
    "chu_de_phan_nan": {"name": "Chủ đề phàn nàn (PCA)", "kind": "pca", "metric": "explained_variance", "label": None,
           "algos": ["pca"]},
    "luat_chu_de": {"name": "Luật chủ đề kéo điểm xuống", "kind": "binary", "metric": "f1_macro", "label": "urgent",
           "algos": ["dummy", "decision_tree", "logistic"]},
}
BOOKING_TASKS = {"xac_suat_huy", "thoi_diem_huy", "luat_rui_ro_huy"}
REVIEW_TASKS = {"review_khan", "cam_xuc", "so_sao", "chu_de_phan_nan", "luat_chu_de"}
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
    return pd.Series(np.where(nights < DU_BAO_PHONG_VAL_START, "train",
                              np.where(nights < DU_BAO_PHONG_TEST_START, "val", "test")),
                     index=nights.index)


def nightly():
    """Bảng theo đêm có exp_cancel_k (dùng P(hủy) của xac_suat_huy đã chốt). Lưu cache; xóa khi chốt lại xac_suat_huy."""
    if NIGHTLY_CACHE.exists() and not is_smoke():
        return pd.read_parquet(NIGHTLY_CACHE)
    from src.clean import add_derived, load_bookings_raw
    from src.features import booking_X
    from src.nightly import build_nightly
    from src.runs import load_final
    raw = load_bookings_raw()
    d = add_derived(raw)
    d["country"] = d["country"].astype(object)
    m = load_final("xac_suat_huy", config.MAIN_ALGO["xac_suat_huy"])
    p = pd.Series(m.predict_proba(booking_X(d, True))[:, 1], index=raw.index)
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
        if task == "thoi_diem_huy":
            df = df[df.is_canceled == 1]
    elif task.startswith("du_bao_phong"):
        df = nightly()
    else:
        df = _reviews()
        if task == "chu_de_phan_nan":
            df = df[df.urgent == 1]
    return df[df.split == split]


def theme_scores(texts):
    from src.runs import load_final
    from src.train_pca import theme_names
    chu_de_phan_nan = load_final("chu_de_phan_nan", config.MAIN_ALGO["chu_de_phan_nan"])
    names = theme_names(chu_de_phan_nan.named_steps["model"].n_components_)
    return pd.DataFrame(chu_de_phan_nan.transform(texts), columns=names,
                        index=texts.index)


def load(task, split):
    """(X, y) của một bài trên một tập."""
    from src.features import booking_X
    d = rows(task, split)
    label = TASKS[task]["label"]
    y = d[label].to_numpy() if label else None
    if task in BOOKING_TASKS:
        return booking_X(d, changeable=True), y
    if task.startswith("du_bao_phong"):
        return d, y
    if task == "luat_chu_de":
        return theme_scores(d.Review), y
    return d.Review, y


def prep_params(task, algo):
    """Tham số tiền xử lý của bài + thuật toán: {tên: (mặc định, gợi ý, giải thích)}."""
    if algo == "dummy" or task == "luat_chu_de" or task.startswith("du_bao_phong"):
        return {}
    if task in BOOKING_TASKS:
        out = {"changeable": (False, None, "dùng thêm " + ", ".join(config.CHANGEABLE_FEATURES)
                              + " (cột ghi ở trạng thái cuối của đơn, chỉ để làm mốc)"),
               "country_max_categories": (config.COUNTRY_MAX_CATEGORIES, [6, 11, 16, 21, 31],
                                          "số nhóm country giữ khi one-hot (còn lại gộp thành 'khác')")}
        if algo != "decision_tree":
            out["iqr_k"] = (config.IQR_K, [1.5, 2.0, 3.0], "hệ số k của ngưỡng cắt IQR: Q1 - k·IQR, Q3 + k·IQR")
        return out
    if task == "chu_de_phan_nan":
        return {"max_features": (config.THEME_MAX_FEATURES, [1000, 2000, 3000, 5000], "số từ tối đa của TF-IDF"),
                "min_df": (config.THEME_MIN_DF, [2, 3, 5, 10], "từ phải xuất hiện trong ít nhất min_df review")}
    max_features = config.SO_SAO_LINEAR_MAX_FEATURES if algo == "linear_regression" else config.TEXT_MAX_FEATURES
    out = {"max_features": (max_features, [1000, 2000, 5000, 10000, 20000, None],
                            "số từ/cụm từ tối đa giữ lại (None = tất cả)"),
           "min_df": (config.TEXT_MIN_DF, [1, 2, 3, 5, 10], "từ phải xuất hiện trong ít nhất min_df review"),
           "ngram_max": (1 if algo.endswith("_nb") else 2, [1, 2, 3], "độ dài cụm từ tối đa (1 = chỉ từ đơn)")}
    if not algo.endswith("_nb"):
        out["sublinear_tf"] = (False, None, "dùng 1 + log(tf) thay cho tf trong TF-IDF")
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
    from src.features import (booking_preprocessor, count_vectorizer, night_preprocessor, theme_vectorizer,
                              tfidf_vectorizer)
    prep = {k: v[0] for k, v in prep_params(task, algo).items()} | (prep or {})
    if algo == "dummy" or task == "luat_chu_de":
        return []
    if task in BOOKING_TASKS:
        return [("prep", booking_preprocessor(linear=algo != "decision_tree", **prep))]
    if task.startswith("du_bao_phong"):
        return [("prep", night_preprocessor(TASKS[task]["k"]))]
    if task == "chu_de_phan_nan":
        return theme_vectorizer(**prep)
    if algo.endswith("_nb"):
        return [("vec", count_vectorizer(binary=algo == "bernoulli_nb", **prep))]
    return [("vec", tfidf_vectorizer(**prep))]


def pipeline(task, algo, estimator, prep=None):
    """Pipeline = tiền xử lý của bài + mô hình. so_sao: dự đoán được cắt về [1, 5]."""
    from src.features import ClipRegressor
    if task == "so_sao":
        estimator = ClipRegressor(estimator, lo=1.0, hi=5.0)
    return Pipeline(prep_steps(task, algo, prep) + [("model", estimator)])
