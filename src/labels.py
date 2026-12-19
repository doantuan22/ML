"""Tạo nhãn (roadmap mục 2.2). Chỉ quy tắc cố định, không học gì từ dữ liệu."""
import numpy as np
import pandas as pd

from src.config import EARLY_DAYS, LATE_DAYS, URGENT_MAX_RATING


def cancel_gap(df):
    """Số ngày từ lúc hủy (reservation_status_date) đến ngày đến dự kiến."""
    return (df["arrival_date"] - pd.to_datetime(df["reservation_status_date"])).dt.days


def timing_from_gap(gap, is_no_show, late=LATE_DAYS, early=EARLY_DAYS):
    return np.select([is_no_show | (gap <= late), gap <= early], ["Sat_ngay", "Vua"], default="Som")


def add_cancel_timing(df, late=LATE_DAYS, early=EARLY_DAYS):
    """Thêm cột cancel_gap và cancel_timing (Som / Vua / Sat_ngay) cho đơn is_canceled = 1; đơn không hủy để NaN."""
    df = df.copy()
    gap = cancel_gap(df)
    timing = timing_from_gap(gap, df["reservation_status"].eq("No-Show"), late, early)
    mask = df["is_canceled"].eq(1)
    df["cancel_gap"] = gap.where(mask)
    df["cancel_timing"] = pd.Series(timing, index=df.index, dtype=object).where(mask)
    return df


def urgent_label(rating):
    return (rating <= URGENT_MAX_RATING).astype(int)


def sentiment_label(rating):
    return np.select([rating <= 2, rating == 3], ["Tieu_cuc", "Trung_lap"], default="Tich_cuc")


def add_review_labels(df):
    df = df.copy()
    df["urgent"] = urgent_label(df["Rating"])
    df["sentiment"] = sentiment_label(df["Rating"])
    return df
