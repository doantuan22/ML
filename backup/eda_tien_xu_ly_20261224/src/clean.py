"""Làm sạch theo quy tắc (roadmap mục 3.1) và chia cứng train / val / test (mục 4).
Chạy: python -m src.clean  -> data/processed/bookings_clean.parquet, reviews_clean.parquet
Các bước ở đây không học thống kê nào từ dữ liệu, nên làm trước khi chia tập là hợp lệ."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (ADR_MAX, BOOKING_CSV, DROP_AFTER_LABEL, PROCESSED_DIR, RANDOM_STATE,
                        REVIEW_CSV, TEST_SIZE, VAL_SIZE)
from src.labels import add_cancel_timing, add_review_labels

BOOKINGS_CLEAN = PROCESSED_DIR / "bookings_clean.parquet"
REVIEWS_CLEAN = PROCESSED_DIR / "reviews_clean.parquet"


# ---------------------------------------------------------------- Bảng đơn
def load_bookings_raw():
    return pd.read_csv(BOOKING_CSV)


def add_derived(df):
    """Cột suy ra từ cột gốc (bước 2 mục 3.1). Dùng chung cho bảng đơn và bảng theo đêm."""
    df = df.copy()
    df["arrival_date"] = pd.to_datetime(
        df["arrival_date_year"].astype(str) + "-" + df["arrival_date_month"].astype(str) + "-"
        + df["arrival_date_day_of_month"].astype(str), format="%Y-%B-%d")
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    # children thiếu 4 dòng: điền 0 (= trung vị) để tính tổng khách; quy tắc cố định, không học.
    df["total_guests"] = df["adults"] + df["children"].fillna(0) + df["babies"]
    df["has_children"] = ((df["children"].fillna(0) + df["babies"]) > 0).astype(int)
    df["has_agent"] = df["agent"].notna().astype(int)
    df["has_company"] = df["company"].notna().astype(int)
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    return df


def odd_mask(df):
    """Bản ghi phi lý (bước 4 mục 3.1)."""
    return (df["total_guests"] == 0) | (df["adr"] > ADR_MAX)


def clean_bookings(raw, return_log=False):
    """Đúng thứ tự mục 3.1: bỏ trùng trên dữ liệu thô đủ cột -> cột suy ra -> nhãn -> xóa cột -> xóa dòng phi lý."""
    log = {"raw_rows": len(raw)}
    df = raw.drop_duplicates()                     # 1. trước khi xóa agent/company
    log["after_dedup"] = len(df)
    df = add_derived(df)                           # 2.
    df = add_cancel_timing(df)                     # 3. nhãn, rồi xóa cột rò rỉ
    df = df.drop(columns=DROP_AFTER_LABEL)
    odd = odd_mask(df)                             # 4.
    log["odd_removed"] = int(odd.sum())
    df = df[~odd].copy()
    log["final_rows"] = len(df)
    df["country"] = df["country"].astype(object)
    return (df, log) if return_log else df


def three_way_split(index, strat):
    """Chia cứng train / val / test = 70 / 15 / 15, phân tầng theo strat, random_state=42.
    Tách test trước (giống lần chia 85/15 cũ, nên tập test không đổi), rồi tách val từ phần còn lại."""
    rest, te = train_test_split(index, test_size=TEST_SIZE, stratify=strat, random_state=RANDOM_STATE)
    tr, va = train_test_split(rest, test_size=VAL_SIZE / (1 - TEST_SIZE), stratify=strat.loc[rest],
                              random_state=RANDOM_STATE)
    split = pd.Series("train", index=index)
    split.loc[va] = "val"
    split.loc[te] = "test"
    return split


def split_bookings(df):
    """Phân tầng theo nhãn gộp (Khong_huy / Som / Vua / Sat_ngay): giữ tỷ lệ hủy cho xac_suat_huy và tỷ lệ 3 lớp
    cho thoi_diem_huy cùng lúc. xac_suat_huy, thoi_diem_huy, luat_rui_ro_huy dùng chung lần chia này."""
    return three_way_split(df.index, df["cancel_timing"].fillna("Khong_huy"))


# ---------------------------------------------------------------- Bảng review
def load_reviews_raw():
    return pd.read_csv(REVIEW_CSV)


def normalize_text(s):
    """Chữ thường; 'n't' -> ' not'. Bộ dữ liệu tách 'did n't' thành token riêng 'n't' mà token_pattern
    mặc định của sklearn (từ >= 2 ký tự chữ/số) bỏ mất -> mất phủ định (xem EDA review mục 4)."""
    return (s.fillna("").astype(str).str.lower()
            .str.replace(r"n't\b", " not", regex=True)
            .str.replace(r"\s+", " ", regex=True).str.strip())


def clean_reviews(raw):
    df = raw.copy()
    df["Review"] = normalize_text(df["Review"])
    df = df[df["Review"] != ""].reset_index(drop=True)
    return add_review_labels(df)


def split_reviews(df):
    """Phân tầng theo Rating. review_khan, cam_xuc, so_sao, chu_de_phan_nan, luat_chu_de dùng chung lần chia này."""
    return three_way_split(df.index, df["Rating"])


# ---------------------------------------------------------------- Đọc lại bản đã xử lý
def load_bookings():
    if not BOOKINGS_CLEAN.exists():
        main()
    return pd.read_parquet(BOOKINGS_CLEAN)


def load_reviews():
    if not REVIEWS_CLEAN.exists():
        main()
    return pd.read_parquet(REVIEWS_CLEAN)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    b, log = clean_bookings(load_bookings_raw(), return_log=True)
    b["split"] = split_bookings(b)
    b.to_parquet(BOOKINGS_CLEAN)
    print("Bảng đơn:", log, "| chia:", b["split"].value_counts().to_dict())

    r = clean_reviews(load_reviews_raw())
    r["split"] = split_reviews(r)
    r.to_parquet(REVIEWS_CLEAN)
    print(f"Bảng review: {len(r)} dòng | chia:", r["split"].value_counts().to_dict())
    return b, r


if __name__ == "__main__":
    np.random.seed(RANDOM_STATE)
    main()
