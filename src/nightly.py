"""Bảng theo đêm cho du_bao_phong (roadmap mục 3.1): mỗi dòng là một cặp (khách sạn, đêm).
Dựng từ dữ liệu CHƯA bỏ trùng: các dòng giống hệt nhau thường là nhiều phòng của một đoàn.
reservation_status, reservation_status_date chỉ dùng để dựng nhãn/otb, không thành đặc trưng."""
import pandas as pd

from src.clean import add_derived
from src.config import ANOMALY_NIGHTS, NIGHT_END, NIGHT_START, OTB_LAGS


def expand_nights(raw):
    """Tách mỗi đơn có total_nights > 0 thành một dòng cho mỗi đêm ở. Giữ row_id = chỉ số dòng gốc."""
    b = raw if "arrival_date" in raw else add_derived(raw)
    b = b.reset_index(drop=False).rename(columns={"index": "row_id"})
    b["reservation_status_date"] = pd.to_datetime(b["reservation_status_date"])
    b = b[b["total_nights"] > 0]
    cols = ["row_id", "hotel", "arrival_date", "booking_date", "is_canceled",
            "reservation_status", "reservation_status_date"]
    n = b.loc[b.index.repeat(b["total_nights"]), cols]
    n["night"] = n["arrival_date"] + pd.to_timedelta(n.groupby(level=0).cumcount(), unit="D")
    return n.reset_index(drop=True)


def _holding(n, k):
    """Mặt nạ: đơn đang giữ đêm d ở mốc k ngày trước (đặt trước/đúng d-k và chưa hủy tại d-k)."""
    cut = n["night"] - pd.Timedelta(days=k)
    cancelled_before = n["reservation_status"].eq("Canceled") & (n["reservation_status_date"] < cut)
    return (n["booking_date"] <= cut) & ~cancelled_before, cut


def occupied(n):
    return n[n["is_canceled"] == 0].groupby(["hotel", "night"]).size()


def otb(n, k):
    m, _ = _holding(n, k)
    return n[m].groupby(["hotel", "night"]).size()


def exp_cancel(n, k, p_cancel):
    """Tổng P(hủy) của các đơn trong otb_k chưa đến tại ngày d-k (đơn đã đến thì không hủy được nữa).
    p_cancel: Series theo row_id (chỉ số dòng gốc), lấy từ xac_suat_huy (xem tasks.nightly)."""
    m, cut = _holding(n, k)
    m &= n["arrival_date"] > cut
    sub = n[m]
    return sub["row_id"].map(p_cancel).fillna(0.0).groupby([sub["hotel"], sub["night"]]).sum()


def calendar_features(df):
    d = df["night"]
    df["day_of_week"] = d.dt.day_name()
    df["is_weekend"] = d.dt.day_of_week.isin([5, 6]).astype(int)   # đêm thứ 7, CN (định nghĩa weekend của bộ dữ liệu)
    df["month"] = d.dt.month_name()
    df["year"] = d.dt.year
    return df


def anomaly_mask(df, ranges=ANOMALY_NIGHTS):
    m = pd.Series(False, index=df.index)
    for hotel, start, end in ranges:
        m |= df["hotel"].eq(hotel) & df["night"].between(pd.Timestamp(start), pd.Timestamp(end))
    return m


def build_nightly(raw, p_cancel=None, lags=OTB_LAGS, drop_anomalies=True, start=NIGHT_START, end=NIGHT_END):
    """Trả về DataFrame: hotel, night, occupied_rooms, otb_k, [exp_cancel_k], đặc trưng lịch."""
    n = expand_nights(raw)
    hotels = sorted(n["hotel"].unique())
    idx = pd.MultiIndex.from_product([hotels, pd.date_range(start, end, freq="D")], names=["hotel", "night"])
    out = pd.DataFrame(index=idx)
    out["occupied_rooms"] = occupied(n)
    for k in lags:
        out[f"otb_{k}"] = otb(n, k)
        if p_cancel is not None:
            out[f"exp_cancel_{k}"] = exp_cancel(n, k, p_cancel)
    out = out.fillna(0).reset_index()
    out = calendar_features(out)
    if drop_anomalies:
        out = out[~anomaly_mask(out)]
    return out.reset_index(drop=True)


if __name__ == "__main__":
    from src.clean import load_bookings_raw
    t = build_nightly(load_bookings_raw())
    print(t.shape)
    print(t.head())
    print(t.groupby("hotel")[["occupied_rooms", "otb_7"]].describe().T)
