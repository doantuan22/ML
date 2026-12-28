"""Tầng doanh thu và overbooking (roadmap mục 7). Cài một lần, dùng chung cho ứng dụng và báo cáo.
Giả định: phòng hủy Sớm/Vừa bán lại được; cọc Non Refund bằng toàn bộ giá trị đơn."""
import numpy as np
import pandas as pd

from src.config import HORIZONS, TIMING_CLASSES, USE_CHANGEABLE

RISK_LABELS = ["Thấp", "Trung bình", "Cao"]


def money_at_risk(p_cancel, p_late, adr, nights, deposit_type):
    """p_late = P(Sát ngày | hủy) từ thoi_diem_huy. Trả về (doanh thu danh nghĩa, doanh thu kỳ vọng, tiền có thể mất)."""
    p_cancel, p_late = np.asarray(p_cancel, float), np.asarray(p_late, float)
    value = np.asarray(adr, float) * np.asarray(nights, float)
    non_refund = np.asarray(deposit_type) == "Non Refund"
    expected = np.where(non_refund, value, (1 - p_cancel) * value)
    at_risk = np.where(non_refund, 0.0, p_cancel * p_late * value)
    return value, expected, at_risk


def risk_level(p_cancel, low, high):
    p = np.asarray(p_cancel, float)
    return np.where(p >= high, "Cao", np.where(p <= low, "Thấp", "Trung bình"))


def can_accept(forecast, capacity, margin):
    """Số đơn có thể nhận thêm = max(0, floor(C − dự báo − biên an toàn)); biên đủ che 90% số đêm đoán thiếu trên validation."""
    free = np.asarray(capacity, float) - np.asarray(forecast, float)
    return free, np.maximum(0, np.floor(free - margin)).astype(int)


def horizon_model(h, horizons=HORIZONS):
    """Đêm cách hôm nay h ngày dùng mô hình có k lớn nhất mà k <= h; h < 7 dùng k nhỏ nhất (xấp xỉ)."""
    ok = [k for k in horizons if k <= h]
    return max(ok) if ok else min(horizons)


def score_bookings(df, models, thresholds, leaf_actions):
    """df: đơn sắp đến, cùng cột với hotel_bookings.csv (không cần reservation_status, is_canceled).
    models: dict có 'xac_suat_huy', 'thoi_diem_huy', 'luat_rui_ro_huy'. Trả về bảng xếp theo tiền có thể mất giảm dần."""
    from src.clean import add_derived
    from src.features import booking_X
    from src.actions import leaf_ids

    d = add_derived(df)
    d["country"] = d["country"].astype(object)
    X = booking_X(d, USE_CHANGEABLE)
    p_cancel = models["xac_suat_huy"].predict_proba(X)[:, 1]
    p2 = models["thoi_diem_huy"].predict_proba(X)
    p_late_given = p2[:, list(models["thoi_diem_huy"].classes_).index("Sat_ngay")]
    value, expected, at_risk = money_at_risk(p_cancel, p_late_given, d.adr, d.total_nights, d.deposit_type)
    leaves = leaf_ids(models["luat_rui_ro_huy"], X)
    out = d.assign(p_cancel=p_cancel, p_late_given_cancel=p_late_given, p_late=p_cancel * p_late_given,
                   value=value, expected_revenue=expected, money_at_risk=at_risk,
                   risk=risk_level(p_cancel, thresholds["low"], thresholds["high"]),
                   leaf=leaves,
                   action=[leaf_actions.get(str(int(l)), {}).get("action", "") for l in leaves])
    for c in TIMING_CLASSES:
        out[f"p_{c}_given_cancel"] = p2[:, list(models["thoi_diem_huy"].classes_).index(c)]
    return out.sort_values("money_at_risk", ascending=False)


def upcoming_night_features(scored, today, days=30, lags=(0, 7, 14)):
    """Dựng otb và exp_cancel cho từng (khách sạn, đêm) trong `days` đêm sau `today` từ lô đơn sắp đến.
    holding(t) = số đơn có đêm d và đặt trước/đúng ngày t (lô CSV chỉ gồm đơn còn hiệu lực hôm nay,
    nên đơn đã hủy giữa t và hôm nay không có -> xấp xỉ)."""
    from src.nightly import calendar_features

    today = pd.Timestamp(today)
    b = scored[scored.total_nights > 0].reset_index(drop=True)
    n = b.loc[b.index.repeat(b.total_nights), ["hotel", "arrival_date", "booking_date", "p_cancel"]]
    n["night"] = n.arrival_date + pd.to_timedelta(n.groupby(level=0).cumcount(), unit="D")
    nights = pd.date_range(today + pd.Timedelta(days=1), periods=days, freq="D")
    n = n[n.night.isin(nights)]
    idx = pd.MultiIndex.from_product([sorted(scored.hotel.unique()), nights], names=["hotel", "night"])
    out = pd.DataFrame(index=idx)
    for lag in lags:
        cut = today - pd.Timedelta(days=lag)
        out[f"hold_{lag}"] = n[n.booking_date <= cut].groupby(["hotel", "night"]).size()
    fut = n[(n.booking_date <= today) & (n.arrival_date > today)]
    out["exp_cancel"] = fut.groupby(["hotel", "night"]).p_cancel.sum()
    out = calendar_features(out.fillna(0).reset_index())
    out["h"] = (out.night - today).dt.days
    out["k"] = out.h.map(horizon_model)
    return out


def forecast_upcoming(scored, today, du_bao_phong_models, du_bao_phong_meta, days=30):
    """Dự báo occupied_rooms và số đơn có thể nhận thêm cho từng đêm sắp tới.
    du_bao_phong_models, du_bao_phong_meta: dict theo k (meta đã chốt, có 'margin' và 'capacity')."""
    f = upcoming_night_features(scored, today, days)
    f["forecast"] = np.nan
    f["margin"] = np.nan
    for k, g in f.groupby("k"):
        X = g.assign(**{f"otb_{k}": g.hold_0, f"otb_{k + 7}": g.hold_7, f"otb_{k + 14}": g.hold_14,
                        f"exp_cancel_{k}": g.exp_cancel})
        f.loc[g.index, "forecast"] = du_bao_phong_models[k].predict(X)
        f.loc[g.index, "margin"] = du_bao_phong_meta[k]["margin"]
    f["capacity"] = f.hotel.map(du_bao_phong_meta[min(du_bao_phong_meta)]["capacity"])
    f["free_rooms"], f["can_accept"] = can_accept(f.forecast, f.capacity, f.margin)
    return f
