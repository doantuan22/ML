"""Định nghĩa 9 bài toán: dữ liệu của từng tập (train/val/test), nhãn, chỉ số chính, thuật toán được dùng."""
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config
from src.config import HORIZONS, DU_BAO_PHONG_TEST_START, DU_BAO_PHONG_VAL_START, SENTIMENT_CLASSES, TIMING_CLASSES

# "algos": mốc dummy và mô hình tốt nhất đã chọn cho bài. Các mô hình thua đã bỏ khỏi danh sách sau khi so sánh trên
# validation (docs/ly_do_chon_mo_hinh.md).
TASKS = {
    "xac_suat_huy": {"name": "Xác suất hủy", "kind": "binary", "metric": "f1", "label": "is_canceled",
           "algos": ["dummy", "random_forest"]},
    "thoi_diem_huy": {"name": "Thời điểm hủy (đơn đã hủy)", "kind": "multiclass", "metric": "f1_macro",
           "label": "cancel_timing", "classes": TIMING_CLASSES, "algos": ["dummy", "random_forest"]},
    "luat_rui_ro_huy": {"name": "Cây luật nhóm rủi ro", "kind": "binary", "metric": "f1", "label": "is_canceled",
           "algos": ["decision_tree"]},
    **{f"du_bao_phong_k{k}": {"name": f"Dự báo phòng có khách, mốc {k} ngày", "kind": "regression", "metric": "mae",
                    "label": "occupied_rooms", "k": k,
                    "algos": ["dummy", "ridge"]} for k in HORIZONS},
    "review_khan": {"name": "Cờ cần phản hồi gấp", "kind": "binary", "metric": "pr_auc", "label": "urgent",
           "algos": ["dummy", "logistic"]},
    "cam_xuc": {"name": "Cảm xúc 3 mức", "kind": "multiclass", "metric": "f1_macro", "label": "sentiment",
           "classes": SENTIMENT_CLASSES, "algos": ["dummy", "softmax"]},
    "so_sao": {"name": "Dự đoán số sao", "kind": "regression", "metric": "mae", "label": "Rating",
           "algos": ["dummy", "lasso"]},
    "chu_de_phan_nan": {"name": "Chủ đề phàn nàn (PCA)", "kind": "pca", "metric": "explained_variance", "label": None,
           "algos": ["pca"]},
    "luat_chu_de": {"name": "Luật chủ đề kéo điểm xuống", "kind": "binary", "metric": "f1_macro", "label": "urgent",
           "algos": ["dummy", "logistic"]},
}
TREE_ALGOS = {"decision_tree", "random_forest"}     # không cần cắt ngoại lệ, chuẩn hóa
BOOKING_TASKS = {"xac_suat_huy", "thoi_diem_huy", "luat_rui_ro_huy"}
REVIEW_TASKS = {"review_khan", "cam_xuc", "so_sao", "chu_de_phan_nan", "luat_chu_de"}
NIGHTLY_CACHE = config.NIGHTLY_CACHE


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
        NIGHTLY_CACHE.parent.mkdir(parents=True, exist_ok=True)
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
        on = config.EXTRA_DEFAULTS.get(task, [])
        out |= {g: (g in on, None, h) for g, h in config.EXTRA_HELP.items()}
        out["agent_max_categories"] = (config.AGENT_MAX_CATEGORIES, [11, 21, 31, 51],
                                       "số nhóm đại lý giữ khi one-hot (chỉ dùng khi bật them_dai_ly)")
        if algo not in TREE_ALGOS:
            out["iqr_k"] = (config.IQR_K, [1.5, 2.0, 3.0], "hệ số k của ngưỡng cắt IQR: Q1 - k·IQR, Q3 + k·IQR")
        return out
    if task == "chu_de_phan_nan":
        return {"max_features": (config.THEME_MAX_FEATURES, [1000, 2000, 3000, 5000], "số từ tối đa của TF-IDF"),
                "min_df": (config.THEME_MIN_DF, [2, 3, 5, 10], "từ phải xuất hiện trong ít nhất min_df review")}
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
    from src.features import (TextFeatures, booking_preprocessor, night_preprocessor, theme_vectorizer,
                              tfidf_vectorizer)
    prep = {k: v[0] for k, v in prep_params(task, algo).items()} | (prep or {})
    if algo == "dummy" or task == "luat_chu_de":
        return []
    if task in BOOKING_TASKS:
        return [("prep", booking_preprocessor(linear=algo not in TREE_ALGOS, **prep))]
    if task.startswith("du_bao_phong"):
        return [("prep", night_preprocessor(TASKS[task]["k"]))]
    if task == "chu_de_phan_nan":
        return theme_vectorizer(**prep)
    columns = [c for g, cols in config.TEXT_EXTRA_GROUPS.items() if prep.pop(g, False) for c in cols]
    vec = tfidf_vectorizer(**prep)
    return [("vec", TextFeatures(vec, columns) if columns else vec)]


def pipeline(task, algo, estimator, prep=None):
    """Pipeline = tiền xử lý của bài + mô hình. so_sao: dự đoán được cắt về [1, 5]."""
    from src.features import ClipRegressor
    if task == "so_sao":
        estimator = ClipRegressor(estimator, lo=1.0, hi=5.0)
    return Pipeline(prep_steps(task, algo, prep) + [("model", estimator)])
