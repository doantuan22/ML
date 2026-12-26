"""Làm sạch theo quy tắc (roadmap mục 3.1) và chia cứng train / val / test (mục 4).
Chạy: python -m src.clean  -> data/processed/bookings_clean và reviews_clean, mỗi bảng 2 định dạng:
.parquet (code train đọc, giữ đúng kiểu dữ liệu) và .csv (mở bằng Excel để xem, code không đọc lại).
Các bước ở đây không học thống kê nào từ dữ liệu, nên làm trước khi chia tập là hợp lệ."""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (ADR_MAX, AGENT_COL, AGENT_NONE, BOOKING_CSV, CAT_FEATURES, COUNTRY_COL, COUNTRY_MISSING, DROP_AFTER_LABEL,
                        MAX_GUESTS, MEAL_ALIASES, NIGHTLY_CACHE, NUM_FEATURES, PROCESSED_DIR, RANDOM_STATE,
                        REVIEW_CSV, TEST_SIZE, VAL_SIZE)
from src.labels import add_cancel_timing, add_review_labels

BOOKINGS_CLEAN = PROCESSED_DIR / "bookings_clean.parquet"
REVIEWS_CLEAN = PROCESSED_DIR / "reviews_clean.parquet"


# ---------------------------------------------------------------- Bảng đơn
def load_bookings_raw():
    return pd.read_csv(BOOKING_CSV)


def normalize_categories(df):
    """Thống nhất mã phân loại: gộp mã bữa ăn cùng nghĩa, ghi rõ quốc gia bị thiếu. Quy tắc cố định, không học."""
    df = df.copy()
    df["meal"] = df["meal"].replace(MEAL_ALIASES)
    df[COUNTRY_COL] = df[COUNTRY_COL].astype(object).where(df[COUNTRY_COL].notna(), COUNTRY_MISSING)
    return df


def week_number(date):
    """Tuần trong năm theo cách đánh số của bộ dữ liệu: tuần bắt đầu Chủ nhật, tuần 1 chứa ngày 1/1 (khác ISO)."""
    first = pd.Timestamp(date.year, 1, 1)
    return (date.day_of_year - 1 + (first.day_of_week + 1) % 7) // 7 + 1


def add_derived(df):
    """Chuẩn hóa mã + cột suy ra từ cột gốc (bước 2 mục 3.1). Dùng chung cho bảng đơn, bảng theo đêm và ứng dụng."""
    df = normalize_categories(df)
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
    # Đặc trưng thêm (config.EXTRA_GROUPS): chỉ tính từ các cột của chính dòng đó, đều biết lúc đặt.
    df[AGENT_COL] = [AGENT_NONE if pd.isna(a) else str(int(a)) for a in df["agent"]]
    df["arrival_dow"] = df["arrival_date"].dt.day_of_week          # 0 = thứ Hai ... 6 = Chủ nhật
    df["booking_dow"] = df["booking_date"].dt.day_of_week
    # đơn 0 khách bị odd_mask xóa khỏi bảng sạch; clip chỉ để bảng theo đêm (dùng dữ liệu thô) không chia cho 0
    df["adr_per_guest"] = (df["adr"] / df["total_guests"].clip(lower=1)).round(2)
    df["total_price"] = (df["adr"] * df["total_nights"]).round(2)   # làm tròn để cùng số tiền không thành 2 số thực
    df["previous_bookings"] = df["previous_cancellations"] + df["previous_bookings_not_canceled"]
    # khách chưa đặt lần nào: tỷ lệ = 0, phân biệt với khách chưa từng hủy nhờ previous_bookings = 0
    df["previous_cancel_rate"] = df["previous_cancellations"] / df["previous_bookings"].clip(lower=1)
    return df


def odd_mask(df):
    """Bản ghi phi lý (bước 4 mục 3.1)."""
    return (df["total_guests"] == 0) | (df["total_guests"] > MAX_GUESTS) | (df["adr"] > ADR_MAX) | (df["adr"] < 0)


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
    cho thoi_diem_huy cùng lúc. xac_suat_huy, thoi_diem_huy, luat_rui_ro_huy dùng chung lần chia này.
    Các đơn giống hệt nhau ở mọi đặc trưng của mô hình đi cùng một tập: nếu tách ra, mô hình được chấm trên
    đơn nó đã thấy nguyên văn lúc train. Chia trên đơn đại diện (đầu tiên) của mỗi nhóm rồi áp cho cả nhóm."""
    group = df.groupby(NUM_FEATURES + CAT_FEATURES + [COUNTRY_COL], dropna=False, sort=False).ngroup()
    first = ~group.duplicated()
    split = three_way_split(df.index[first], df.loc[first, "cancel_timing"].fillna("Khong_huy"))
    return group.map(pd.Series(split.to_numpy(), index=group[first].to_numpy()))


# ---------------------------------------------------------------- Bảng review
def load_reviews_raw():
    return pd.read_csv(REVIEW_CSV)


_STEM = r"(?:did|do|does|was|is|were|are|would|could|should|had|has|have|ca|wo)"
BROKEN_NOT = rf"\b({_STEM})n__ç(?:_é_?)?"       # "didn__ç_é_": dấu nháy cong bị lỗi mã hóa
GLUED_NOT = rf"\b({_STEM})nt\b"                # "didnt", "cant": người viết bỏ dấu nháy
TEXT_RULES = [(re.compile(p), r) for p, r in [
    (r"[\u2019\u2018`\u00b4]", "'"),           # nháy cong -> nháy thẳng (review nhập từ ứng dụng)
    (r"\x8f\x91ä", "e"),                       # "caf\x8f\x91ä" = café -> cafe
    (BROKEN_NOT, r"\1 not "),
    (GLUED_NOT, r"\1 not"),
    (r"n't\b", " not"),                        # "did n't" (token riêng trong bộ dữ liệu) và "didn't"
    (r"\bca\s+not\b", "can not"),
    (r"\bwo\s+not\b", "will not"),
    (r"__ç(?:_é(?:_|èe|êl|ö|\x96|\x9de?)?)?", " "),   # phần lỗi mã hóa còn lại ('s, 're, 'll, 've, ...)
    (r"[_\x80-\x9f]", " "),                    # gạch dưới dính vào từ tạo token rác ("hotel_")
    (r"\s+", " "),
]]


def normalize_text(s):
    """Chữ thường, đưa mọi dạng phủ định về 'not', bỏ ký tự lỗi mã hóa. Tokenizer mặc định của sklearn bỏ mất "n't"
    và coi "didnt", "didn__ç_é_" là từ lạ -> mất phủ định (xem EDA review mục 4)."""
    s = s.fillna("").astype(str).str.lower()
    for pattern, repl in TEXT_RULES:
        s = s.str.replace(pattern, repl, regex=True)
    return s.str.strip()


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


def save_table(df, path):
    """Ghi .parquet (cho code) và .csv cùng tên (để xem; utf-8-sig để Excel hiện đúng ký tự)."""
    df.to_parquet(path)
    df.to_csv(path.with_suffix(".csv"), index=False, encoding="utf-8-sig")


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    NIGHTLY_CACHE.unlink(missing_ok=True)      # bảng tạm dựng từ dữ liệu cũ không còn đúng
    b, log = clean_bookings(load_bookings_raw(), return_log=True)
    b["split"] = split_bookings(b)
    save_table(b, BOOKINGS_CLEAN)
    print("Bảng đơn:", log, "| chia:", b["split"].value_counts().to_dict())

    r = clean_reviews(load_reviews_raw())
    r["split"] = split_reviews(r)
    save_table(r, REVIEWS_CLEAN)
    print(f"Bảng review: {len(r)} dòng | chia:", r["split"].value_counts().to_dict())
    return b, r


if __name__ == "__main__":
    np.random.seed(RANDOM_STATE)
    main()
