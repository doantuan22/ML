"""Kiểm tra 5 task và hai chức năng ghép model. Chạy: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src import config, runs, tasks
from src.danh_gia import find_conflict, predict_reviews
from src.huy_phong import money_at_risk, predict_bookings, risk_level, suggest_action


# ---------------------------------------------------------------- 5 task
def test_five_tasks_each_with_own_label():
    assert [s["so"] for s in tasks.TASKS.values()] == [1, 2, 3, 4, 5]
    assert len({s["label"] for s in tasks.TASKS.values()}) == 5
    assert sorted(s["kind"] for s in tasks.TASKS.values()) == ["binary", "binary", "multiclass", "multiclass", "regression"]
    assert len(tasks.BOOKING_TASKS) == 2 and len(tasks.REVIEW_TASKS) == 3


def test_urgent_label_differs_from_negative_sentiment():
    from src.labels import add_review_labels
    d = add_review_labels(pd.DataFrame({"Rating": [1, 2, 3, 4, 5]}))
    assert d.urgent.tolist() == [1, 0, 0, 0, 0]
    assert d.sentiment.tolist() == ["Tieu_cuc", "Tieu_cuc", "Trung_lap", "Tich_cuc", "Tich_cuc"]


# ---------------------------------------------------------------- Chức năng 1
def test_risk_money_and_action():
    assert risk_level([0.1, 0.5, 0.9], 0.2, 0.8).tolist() == ["Thấp", "Trung bình", "Cao"]
    assert money_at_risk([0.2, 0.2], [300, 300], ["No Deposit", "Non Refund"]).tolist() == [60.0, 0.0]
    assert suggest_action("Thấp", "Sat_ngay", "No Deposit") == "Không cần hành động"
    assert "đặt cọc" in suggest_action("Cao", "Sat_ngay", "No Deposit")
    assert "đặt cọc" not in suggest_action("Cao", "Som", "Non Refund")


@pytest.fixture(scope="module")
def models():
    missing = [t for t, a in config.MAIN_ALGO.items() if not runs.has_final(t, a)]
    if missing:
        pytest.skip(f"chưa chốt model: {missing}")
    return {t: (runs.load_final(t, a), runs.load_final_meta(t, a)) for t, a in config.MAIN_ALGO.items()}


def test_bookings_combine_two_models(models):
    raw = tasks.rows("xac_suat_huy", "val").index[:200]
    from src.clean import load_bookings_raw
    df = load_bookings_raw().loc[raw].drop(columns=["is_canceled", *config.LEAK_COLS])
    cancel, meta = models["xac_suat_huy"]
    r = predict_bookings(df, cancel, models["thoi_diem_huy"][0], meta["risk_thresholds"])
    p = r[[f"p_{c}" for c in config.TIMING_CLASSES]].to_numpy()
    assert len(r) == 200 and np.allclose(p.sum(axis=1), 1)
    assert np.allclose(r.p_late, r.p_cancel * r.p_Sat_ngay)
    assert (r.will_cancel == (r.p_cancel >= config.CANCEL_THRESHOLD)).all()
    assert [config.TIMING_CLASSES[i] for i in p.argmax(1)] == r.timing.tolist()       # nhãn khớp xác suất hiển thị
    assert r.money_at_risk.is_monotonic_decreasing
    one = predict_bookings(df.loc[[r.index[0]]], cancel, models["thoi_diem_huy"][0], meta["risk_thresholds"])
    assert np.isclose(one.p_cancel.iloc[0], r.p_cancel.iloc[0])                        # một đơn hay cả lô đều như nhau


# ---------------------------------------------------------------- Chức năng 2
def test_conflict_rules():
    assert find_conflict(4.2, "Tieu_cuc", False) and find_conflict(1.8, "Tich_cuc", False)
    assert find_conflict(4.5, "Tich_cuc", True)
    assert not find_conflict(1.4, "Tieu_cuc", True) and not find_conflict(3.6, "Trung_lap", False)


def test_reviews_combine_three_models(models):
    texts = pd.Series(["great hotel, friendly staff, wonderful stay, would stay again",
                       "terrible, dirty room, rude staff, worst hotel ever, never again"], index=[7, 3])
    r = predict_reviews(texts, models["so_sao"][0], models["cam_xuc"][0], models["review_khan"][0],
                        models["review_khan"][1]["threshold"])
    assert r.index.tolist() == [7, 3] and r.stars.between(1, 5).all()
    assert r.sentiment.tolist() == ["Tich_cuc", "Tieu_cuc"] and r.urgent.tolist() == [False, True]
    assert (r.conflict == "").all()
