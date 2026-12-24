"""Tạo file demo cho ứng dụng app/hotel_app.py: data/demo/upcoming_bookings.csv (đơn còn hiệu lực có đêm trong 30 ngày tới),
data/demo/demo_today.txt và data/demo/reviews_batch.csv (300 review tập test, chỉ cột Review). Chạy: python -m src.make_demo"""
import pandas as pd

from src.clean import add_derived, load_bookings_raw, load_reviews
from src.config import ROOT

DROP = ["is_canceled", "reservation_status", "reservation_status_date", "assigned_room_type"]


def make_demo_files(start="2017-08-01", days=30, n_reviews=300):
    demo = ROOT / "data" / "demo"
    demo.mkdir(parents=True, exist_ok=True)
    raw = add_derived(load_bookings_raw())
    today = pd.Timestamp(start) - pd.Timedelta(days=1)
    end = pd.Timestamp(start) + pd.Timedelta(days=days)
    departure = raw.arrival_date + pd.to_timedelta(raw.total_nights, unit="D")
    win = raw[(raw.arrival_date < end) & (departure > pd.Timestamp(start))]
    gone = win.reservation_status.eq("Canceled") & (pd.to_datetime(win.reservation_status_date) <= today)
    keep = win[(~gone) & (win.booking_date <= today)]
    cols = [c for c in load_bookings_raw().columns if c not in DROP]
    keep[cols].to_csv(demo / "upcoming_bookings.csv", index=False)
    (demo / "demo_today.txt").write_text(str(today.date()), encoding="utf-8")
    r = load_reviews()
    r[r.split == "test"].sample(n_reviews, random_state=42)[["Review"]].to_csv(demo / "reviews_batch.csv", index=False)
    print(f"Đã ghi file demo vào {demo} ({len(keep):,} đơn, hôm nay = {today.date()}; {n_reviews} review)")


if __name__ == "__main__":
    make_demo_files()
