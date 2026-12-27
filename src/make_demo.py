"""Tạo file demo cho ứng dụng app/hotel_app.py: data/demo/upcoming_bookings.csv (500 đơn MÔ PHỎNG đến trong 30 ngày
sau 27/12/2026), data/demo/demo_today.txt và data/demo/reviews_batch.csv (300 review tập test, chỉ cột
Review). Chạy sau khi đã chốt du_bao_phong (cần sức chứa): python -m src.make_demo

Đơn demo không lấy nguyên văn từ dữ liệu gốc: khuôn là đơn tập test, đổi ngày đến, xê dịch nhẹ giá và lead_time;
số đơn mỗi ngày theo cùng kỳ 2016.
Đơn được dựng ở mốc 31/8/2017 (ngay sau dữ liệu gốc) rồi chỉ dời ngày đến sang hiện tại; giá, khách giữ kiểu 2015-2017. Không dùng file này để chấm điểm mô hình.
500 đơn chỉ là một phần khách của kỳ đó, nên trang dự báo phòng cho số thấp hơn thực tế nhiều."""
import numpy as np
import pandas as pd

from src import runs
from src.clean import add_derived, load_bookings, load_bookings_raw, load_reviews, week_number
from src.config import COUNTRY_COL, COUNTRY_MISSING, MAIN_ALGO, ROOT

DROP = ["is_canceled", "reservation_status", "reservation_status_date", "assigned_room_type"]
YEAR_SHIFT = pd.Timedelta(days=364)      # lệch đúng 52 tuần để giữ nguyên thứ trong tuần
MAX_INHOUSE_DAYS = 14                    # khách đang ở: đến trong 14 ngày gần nhất


def daily_counts(raw, today, days):
    """Số đơn còn hiệu lực theo (khách sạn, ngày đến) của cùng kỳ năm trước."""
    t = today - YEAR_SHIFT
    gone = raw.reservation_status.eq("Canceled") & (pd.to_datetime(raw.reservation_status_date) <= t)
    departure = raw.arrival_date + pd.to_timedelta(raw.total_nights, unit="D")
    s = raw[(raw.booking_date <= t) & ~gone & (raw.total_nights > 0)
            & (raw.arrival_date <= t + pd.Timedelta(days=days)) & (departure > t + pd.Timedelta(days=1))
            & (raw.arrival_date > t - pd.Timedelta(days=MAX_INHOUSE_DAYS))]
    return s.groupby(["hotel", "arrival_date"]).size()


def templates(raw):
    """Đơn khuôn: chỉ lấy từ tập test, đến trong tháng 8-10."""
    b = load_bookings()
    p = raw.loc[b.index[b.split == "test"]].copy()
    p["gap"] = b.cancel_gap.reindex(p.index)
    return p[p.arrival_date_month.isin(["August", "September", "October"]) & p[COUNTRY_COL].ne(COUNTRY_MISSING)
             & (p.adr > 0) & (p.total_nights > 0) & (p.adults > 0)]


def within_capacity(x, today, days, capacity, rng):
    """Mặt nạ giữ lại: bớt ngẫu nhiên đơn ở những đêm có số đơn giữ vượt sức chứa."""
    d = add_derived(x)
    first = (d.arrival_date - today).dt.days.to_numpy()
    last = first + d.total_nights.to_numpy()
    hotel, keep = d.hotel.to_numpy(), np.ones(len(x), bool)
    for h, cap in capacity.items():
        for n in rng.permutation(np.arange(1, days + 1)):
            on = np.flatnonzero(keep & (hotel == h) & (first <= n) & (last > n))
            if len(on) > cap:
                keep[rng.choice(on, len(on) - int(cap), replace=False)] = False
    return keep


def set_arrival(x, d, nights):
    """Ghi ngày đến mới `d` vào mọi cột ngày; chia lại đêm trong tuần / cuối tuần cho khớp, tổng số đêm không đổi."""
    weekend = [sum((a + pd.Timedelta(days=i)).day_of_week >= 5 for i in range(n)) for a, n in zip(d, nights)]
    return x.assign(arrival_date_year=d.dt.year, arrival_date_month=d.dt.month_name(), arrival_date_day_of_month=d.dt.day,
                    arrival_date_week_number=d.map(week_number), stays_in_weekend_nights=weekend,
                    stays_in_week_nights=nights - weekend)


def simulate_bookings(today, days=30, seed=2017):
    rng = np.random.default_rng(seed)
    cols = [c for c in load_bookings_raw().columns if c not in DROP]
    raw = add_derived(load_bookings_raw())
    pool, parts = templates(raw), []
    for (hotel, day), n in daily_counts(raw, today, days).items():
        arrival = day + YEAR_SHIFT
        wait = (arrival - today).days                    # > 0: chưa đến; <= 0: đang ở
        q = pool[pool.hotel.eq(hotel) & (pool.lead_time >= max(wait, 0))]
        # khuôn phải còn hiệu lực tại `today`: chưa hủy, và nếu đã đến thì còn ở qua đêm đầu tiên
        q = q[q.gap.isna() | (q.gap < wait)] if wait > 0 else q[q.gap.isna() & (q.total_nights > 1 - wait)]
        same_dow = q[q.arrival_dow == arrival.day_of_week]
        q = same_dow if len(same_dow) >= min(n, 40) else q
        x = q.sample(n, replace=n > len(q), random_state=int(rng.integers(1e9))).copy()
        low = max(wait, 0)
        jitter = x.lead_time * (1 + rng.normal(0, .08, n)) + rng.integers(-2, 3, n)
        x["lead_time"] = np.where(x.lead_time <= 1, np.maximum(x.lead_time, low),
                                  np.maximum(jitter.round(), low)).astype(int)
        x["adr"] = (x.adr * (1 + rng.normal(0, .05, n).clip(-.12, .12))).round(2)
        parts.append(x.assign(arrival_date=arrival))
    x = pd.concat(parts)
    x = set_arrival(x, x.arrival_date, x.total_nights)
    x = x.astype({c: "Int64" for c in ["children", "agent", "company"]})
    x = x.sort_values(["arrival_date", "hotel", "lead_time"], kind="stable")[cols].drop_duplicates().reset_index(drop=True)
    capacity = runs.load_final_meta("du_bao_phong_k7", MAIN_ALGO["du_bao_phong_k7"])["capacity"]
    return x[within_capacity(x, today, days, capacity, rng)]


def make_demo_files(today="2026-12-27", base="2017-08-31", days=30, n_bookings=500, n_reviews=300):
    demo = ROOT / "data" / "demo"
    demo.mkdir(parents=True, exist_ok=True)
    today, base = pd.Timestamp(today), pd.Timestamp(base)
    x = simulate_bookings(base, days)
    x = x[add_derived(x).arrival_date > base]              # bỏ khách đang ở: file chỉ gồm đơn sắp đến
    x = x.sample(n_bookings, random_state=42).sort_index()
    d = add_derived(x)
    x = set_arrival(x, d.arrival_date + (today - base), d.total_nights)
    x.to_csv(demo / "upcoming_bookings.csv", index=False)
    (demo / "demo_today.txt").write_text(str(today.date()), encoding="utf-8")
    r = load_reviews()
    r[r.split == "test"].sample(n_reviews, random_state=42)[["Review"]].to_csv(demo / "reviews_batch.csv", index=False)
    print(f"Đã ghi file demo vào {demo} ({len(x):,} đơn mô phỏng, hôm nay = {today.date()}; {n_reviews} review)")


if __name__ == "__main__":
    make_demo_files()
