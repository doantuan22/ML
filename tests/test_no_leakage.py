"""Danh sách kiểm tra chống rò rỉ (roadmap mục 3.3). Chạy: pytest -q"""
import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import config
from src.clean import clean_bookings, clean_reviews, load_bookings_raw, load_reviews_raw, split_bookings, split_reviews
from src.features import booking_columns, booking_preprocessor, night_columns


@pytest.fixture(scope="module")
def raw():
    return load_bookings_raw()


@pytest.fixture(scope="module")
def bookings(raw):
    df = clean_bookings(raw)
    df["split"] = split_bookings(df)
    return df


@pytest.fixture(scope="module")
def reviews():
    df = clean_reviews(load_reviews_raw())
    df["split"] = split_reviews(df)
    return df


# 1. Cột rò rỉ không nằm trong danh sách đặc trưng của mô hình nào
def test_leak_columns_not_in_features():
    feats = set()
    for ch in (False, True):
        feats |= set(sum(booking_columns(ch), []))
    for k in config.HORIZONS:
        feats |= set(night_columns(k))
    feats |= {"hotel", "day_of_week", "month", "is_weekend", "year"}
    assert not feats & set(config.LEAK_COLS + ["is_canceled", "cancel_timing", "cancel_gap"])


def test_leak_columns_dropped_from_clean_table(bookings):
    assert not set(config.LEAK_COLS) & set(bookings.columns)


# 2. Bỏ trùng trên dữ liệu thô đủ cột, trước khi chia
def test_dedup_before_split(raw, bookings):
    assert len(bookings) <= len(raw.drop_duplicates())
    assert bookings.index.isin(raw.drop_duplicates().index).all()
    assert set(bookings.split) == {"train", "val", "test"}
    # không dòng nào của val/test trùng nguyên văn (đủ 32 cột thô) với một dòng của train
    key = pd.util.hash_pandas_object(raw.loc[bookings.index], index=False)
    train_keys = set(key[bookings.split == "train"])
    assert not set(key[bookings.split == "test"]) & train_keys
    assert not set(key[bookings.split == "val"]) & train_keys
    share = bookings.split.value_counts(normalize=True)
    assert abs(share["train"] - 0.70) < 0.01 and abs(share["val"] - 0.15) < 0.01


# 3. Mọi biến đổi học thống kê nằm trong Pipeline (fit trên train, áp dụng nguyên vẹn cho val/test)
TRAIN_MODULES = ["dummy", "logistic", "softmax", "decision_tree", "random_forest", "ridge", "lasso"]


def test_models_are_pipelines():
    import importlib

    from src.features import RatioBaseline
    from src.tasks import TASKS
    for task, spec in TASKS.items():
        for algo in spec["algos"]:
            mod = importlib.import_module(f"src.train_{algo}")
            e = mod.build(task)
            assert isinstance(e, (Pipeline, RatioBaseline)), (task, algo, type(e))
            assert set(mod.DEFAULTS) <= set(getattr(mod, "HELP", {})) | {"C"}, (algo, "thiếu giải thích tham số")
    assert set(config.MAIN_ALGO) == set(TASKS)
    assert all(config.MAIN_ALGO[t] in TASKS[t]["algos"] for t in TASKS)


def test_iqr_clipper_fits_on_train_only():
    from src.features import IQRClipper
    a = np.arange(100, dtype=float).reshape(-1, 1)
    c = IQRClipper().fit(a[:50])
    assert c.hi_[0] < 100 and c.transform(np.array([[1000.0]]))[0, 0] == c.hi_[0]


def test_tree_pipeline_has_no_scaler():
    from sklearn.preprocessing import StandardScaler
    ct = booking_preprocessor(linear=False)
    assert not any(isinstance(t, StandardScaler) for _, t, _ in ct.transformers)


# 4. Bản có/không có booking_changes, days_in_waiting_list
def test_changeable_variant_exists():
    main, alt = set(sum(booking_columns(False), [])), set(sum(booking_columns(True), []))
    assert not set(config.CHANGEABLE_FEATURES) & main
    assert set(config.CHANGEABLE_FEATURES) <= alt
    assert {"booking_changes", "days_in_waiting_list", "required_car_parking_spaces"} <= set(config.CHANGEABLE_FEATURES)
    assert {"meal", "reserved_room_type", "has_company"} <= main
    assert "assigned_room_type" not in alt


def test_leaf_risk_matches_xac_suat_huy_thresholds():
    from src.actions import action_for
    base = {"share_group": 0.0, "share_no_deposit": 0.0}
    assert action_for({**base, "cancel_rate": config.HIGH_RISK_PRECISION}) == "Gọi điện xác nhận"
    assert action_for({**base, "cancel_rate": config.LOW_RISK_CANCEL_RATE}) == "Không cần hành động"
    assert action_for({**base, "cancel_rate": 0.5}) == "Gửi email / SMS nhắc xác nhận"


def test_calibrated_timing_keeps_raw_labels():
    from sklearn.frozen import FrozenEstimator
    from sklearn.linear_model import LogisticRegression
    from src.calibrate import CalibratedKeepLabel
    rng = np.random.default_rng(0)
    y = rng.choice(3, 600, p=[0.7, 0.2, 0.1])
    X = rng.normal(size=(600, 2)) + y[:, None]
    raw = LogisticRegression(class_weight="balanced").fit(X, y)
    cal = CalibratedKeepLabel(FrozenEstimator(raw), method="sigmoid").fit(X, y)
    assert (cal.predict(X) == raw.predict(X)).all()
    assert (cal.predict_proba(X).argmax(1) != raw.predict(X)).any()      # xác suất thì đã đổi
    assert np.abs(cal.predict_proba(X).mean(0) - np.bincount(y) / 600).max() < 0.03


def test_margin_covers_under_forecast_days():
    from src.finalize import under_forecast_margin
    y, pred = np.arange(1, 101, dtype=float), np.zeros(100)
    pred[:50] = 200                                                      # 50 đêm đoán thừa: không được tính
    m = under_forecast_margin(y, pred)
    assert np.mean((y - pred)[50:] <= m) == 0.9
    assert under_forecast_margin(pred[:50] * 0, pred[:50]) == 0.0


# 5-6. du_bao_phong chia theo thời gian: mọi đêm validation sau mọi đêm train, mọi đêm test sau mọi đêm validation
def test_du_bao_phong_time_split(raw):
    from src.nightly import build_nightly
    from src.tasks import time_split
    n = build_nightly(raw, lags=[7, 14, 21])
    s = time_split(n.night)
    tr, va, te = n[s == "train"], n[s == "val"], n[s == "test"]
    assert tr.night.max() < va.night.min() and va.night.max() < te.night.min()
    assert va.night.min() == config.DU_BAO_PHONG_VAL_START and te.night.min() == config.DU_BAO_PHONG_TEST_START
    assert te.night.max() == config.NIGHT_END


def test_nightly_built_from_raw_not_dedup(raw):
    from src.nightly import expand_nights
    n = expand_nights(raw)
    assert n.row_id.nunique() == int((raw.stays_in_weekend_nights + raw.stays_in_week_nights > 0).sum())


# 7. PCA giảm chiều (src/pca.py): khớp với scikit-learn, trung bình và thành phần chỉ học từ dữ liệu fit
def test_pca_reduces_dimensions():
    from sklearn.decomposition import PCA

    from src.pca import PrincipalComponents
    X = np.random.default_rng(0).normal(size=(200, 10)) @ np.random.default_rng(1).normal(size=(10, 10))
    ours, ref = PrincipalComponents(n_components=3).fit(X[:150]), PCA(n_components=3).fit(X[:150])
    Z = ours.transform(X[150:])
    assert Z.shape == (50, 3)
    assert np.allclose(np.abs(Z), np.abs(ref.transform(X[150:])))        # dấu của thành phần là tùy ý
    assert np.allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_)


# 8. xac_suat_huy, thoi_diem_huy dùng chung lần chia; nhãn thời điểm hủy đúng ngưỡng
def test_shared_split_and_timing_labels(bookings):
    c = bookings[bookings.is_canceled == 1]
    assert c.cancel_timing.notna().all() and bookings.loc[bookings.is_canceled == 0, "cancel_timing"].isna().all()
    late = c[c.cancel_timing == "Sat_ngay"]
    assert (late.cancel_gap <= config.LATE_DAYS).mean() > 0.9   # phần còn lại là No-Show (gap có thể > 7)
    assert (c.loc[c.cancel_timing == "Som", "cancel_gap"] > config.EARLY_DAYS).all()
    v = c.loc[c.cancel_timing == "Vua", "cancel_gap"]
    assert v.between(config.LATE_DAYS + 1, config.EARLY_DAYS).all()
    # tỷ lệ lớp ở train, val, test gần nhau (phân tầng theo nhãn gộp)
    pt = c.groupby("split").cancel_timing.value_counts(normalize=True).unstack()
    assert (pt.loc["train"] - pt.loc["test"]).abs().max() < 0.01
    assert (pt.loc["train"] - pt.loc["val"]).abs().max() < 0.01


def test_review_split_and_negation(reviews):
    assert reviews.Review.str.count("n't").sum() < 50   # chỉ còn vài dạng dính chữ như "don'ts"
    pt = reviews.groupby("split").Rating.value_counts(normalize=True).unstack()
    assert (pt.loc["train"] - pt.loc["test"]).abs().max() < 0.01
    assert (pt.loc["train"] - pt.loc["val"]).abs().max() < 0.01


# Các quy tắc làm sạch chốt sau EDA (docs/tien_xu_ly.md)
def test_identical_bookings_stay_in_one_split(bookings):
    feats = sum(booking_columns(False), [])
    assert bookings.groupby(feats, dropna=False).split.nunique().max() == 1


def test_cleaning_rules(bookings):
    assert bookings.total_guests.between(1, config.MAX_GUESTS).all() and bookings.adr.between(0, config.ADR_MAX).all()
    assert "Undefined" not in set(bookings.meal) and bookings.country.notna().all()


@pytest.mark.parametrize("text, expected", [
    ("did n't like", "did not like"), ("didn't like", "did not like"), ("didn\u2019t like", "did not like"),
    ("didnt like", "did not like"), ("Didn__Ç_é_ like", "did not like"), ("ca n't go", "can not go"),
    ("wont go", "will not go"), ("hotel__Ç_é_ staff", "hotel staff"), ("i want front cantina", "i want front cantina")])
def test_normalize_text_keeps_negation(text, expected):
    from src.clean import normalize_text
    assert normalize_text(pd.Series([text])).iloc[0] == expected


def test_csv_written_next_to_parquet(tmp_path):
    from src.clean import save_table
    df = pd.DataFrame({"Review": ['phòng "đẹp", sạch\nốt', "ok"], "Rating": [5, 3]})
    save_table(df, tmp_path / "t.parquet")
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "t.csv", encoding="utf-8-sig"), df, check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "t.parquet"), df)


# Đặc trưng thêm (docs/tien_xu_ly.md mục 2.3)
def test_extra_features_match_raw(raw, bookings):
    r = raw.loc[bookings.index]
    extra = set(sum(config.EXTRA_GROUPS.values(), []))
    assert not extra & set(config.LEAK_COLS + ["is_canceled", "cancel_timing", "cancel_gap"] + config.CHANGEABLE_FEATURES)
    assert bookings[sorted(extra)].notna().all().all()
    assert (bookings.agent_id.eq(config.AGENT_NONE) == r.agent.isna()).all()
    has = r.agent.notna()
    assert (bookings.agent_id[has].astype(int) == r.agent[has]).all()
    assert np.allclose(bookings.total_price, r.adr * (r.stays_in_weekend_nights + r.stays_in_week_nights), atol=0.006)
    assert bookings.previous_cancel_rate.between(0, 1).all()


def test_week_number_follows_dataset(raw, bookings):
    from src.clean import week_number
    d = bookings.drop_duplicates("arrival_date")
    assert [week_number(t) for t in d.arrival_date] == d.arrival_date_week_number.tolist()


def test_extra_groups_do_not_change_split_key():
    assert not set(sum(config.EXTRA_GROUPS.values(), [])) & set(sum(booking_columns(True), []))


def test_tree_has_no_empty_node():
    from src.train_decision_tree import DecisionTree
    a, b = 421.2, np.nextafter(421.2, 1e9)          # hai số thực liền kề: điểm giữa bị làm tròn
    t = DecisionTree().fit(np.array([[a]] * 5 + [[b]] * 5), np.array([0] * 5 + [1] * 5))
    assert (t.value_.sum(axis=1) > 0).all()


def test_review_stats_and_scaling_from_train_only():
    from sklearn.feature_extraction.text import TfidfVectorizer

    from src.features import TextFeatures, review_stats
    s = review_stats("the room was not very clean and staff rude")          # 9 từ: khen clean, chê rude, phủ định not
    assert np.isclose(s["ty_le_khen"], 1 / 9) and np.isclose(s["ty_le_che"], 1 / 9) and s["can_bang_khen_che"] == 0
    assert np.isclose(s["ty_le_phu_dinh_tu_khen"], 1 / 9) and set(s) == set(sum(config.TEXT_EXTRA_GROUPS.values(), []))
    f = TextFeatures(TfidfVectorizer(), ["ty_le_khen"]).fit(["good room bad", "clean nice room"])
    scale = f.scale_.copy()
    assert f.transform(["good good good", "???"]).toarray()[:, -1].tolist() == [1.0, 0.0] and (f.scale_ == scale).all()


# 9. Mỗi file một vai trò: train chỉ đọc tập train, validate/finalize chỉ đọc validation, test chỉ đọc test
def _splits_used(source):
    import re
    return set(re.findall(r"""load\([^,()]+,\s*["'](\w+)["']\)""", source)) | \
        set(re.findall(r"""rows\([^,()]+,\s*["'](\w+)["']\)""", source))


def test_each_file_reads_only_its_split():
    import importlib
    for algo in TRAIN_MODULES:
        src_code = inspect.getsource(importlib.import_module(f"src.train_{algo}"))
        assert _splits_used(src_code) <= {"train"} and "fit.fit_and_save" in src_code, algo
    from src import finalize, fit, test, validate
    assert _splits_used(inspect.getsource(fit)) == {"train"}
    assert _splits_used(inspect.getsource(validate)) == {"val"}
    assert _splits_used(inspect.getsource(finalize)) <= {"val", "train"}
    assert "\"test\"" not in inspect.getsource(finalize)
    assert _splits_used(inspect.getsource(test)) == {"test"}


def test_train_ui_has_no_test_button():
    from pathlib import Path
    ui = (Path(config.ROOT) / "app" / "train_ui.py").read_text(encoding="utf-8")
    assert "src.test" not in ui.replace("python -m src.test", "") and "import test" not in ui
