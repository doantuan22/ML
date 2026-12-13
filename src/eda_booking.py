"""EDA bộ Hotel Booking Demand.
Chạy: python -m src.eda_booking
Chỉ đếm và mô tả, không fit gì, nên chạy trên toàn bộ dữ liệu không gây rò rỉ.
Kết quả: phần 'booking' trong reports/eda_summary.md + biểu đồ trong reports/figures/."""
import numpy as np
import pandas as pd

from src.report_utils import RAW_DIR, md_table, plt, save_fig, write_section

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def main():
    raw = pd.read_csv(RAW_DIR / "hotel_bookings.csv")
    out = ["## 1. Hotel Booking Demand"]

    # 1. Kích thước, giá trị thiếu, dòng trùng
    n_raw = len(raw)
    df = raw.drop_duplicates()  # bỏ trùng trên dữ liệu thô đủ cột, như spec mục 3.1
    n_dup = n_raw - len(df)
    out.append(f"- Dữ liệu gốc: **{n_raw:,} dòng × {raw.shape[1]} cột**")
    out.append(f"- Dòng trùng hoàn toàn: **{n_dup:,}** ({n_dup / n_raw:.1%}); còn lại **{len(df):,} dòng**")
    out.append("- Các số liệu bên dưới tính trên dữ liệu đã bỏ trùng.")

    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    miss_tbl = pd.DataFrame({"so_dong_thieu": miss, "ty_le": miss / len(df)})
    out += ["\n### Giá trị thiếu", md_table(miss_tbl)]

    # 2. Dòng bất thường (spec mục 3.1)
    nights = df.stays_in_weekend_nights + df.stays_in_week_nights
    guests = df.adults + df.children.fillna(0) + df.babies
    odd = pd.Series({
        "tong_khach = 0": int((guests == 0).sum()),
        "adr > 1000": int((df.adr > 1000).sum()),
        "adr < 0": int((df.adr < 0).sum()),
        "adr = 0": int((df.adr == 0).sum()),
        "total_nights = 0": int((nights == 0).sum()),
    }, name="so_dong")
    out += ["\n### Dòng bất thường", md_table(odd.to_frame())]

    # 3. Phân bố nhãn
    cancel = df.is_canceled.value_counts(normalize=True).rename("ty_le")
    out += ["\n### A1: is_canceled", md_table(cancel.to_frame())]

    ct = df.customer_type.value_counts()
    ct_tbl = pd.DataFrame({"so_dong": ct, "ty_le": ct / len(df)})
    out += ["\n### A3: customer_type", md_table(ct_tbl)]

    a2 = df[(df.adr > 0) & (nights > 0) & (df.adr <= 1000)]
    desc = a2.adr.describe(percentiles=[.25, .5, .75, .99]).rename("adr")
    out += [f"\n### A2: adr (lọc adr > 0, total_nights > 0, adr <= 1000: {len(a2):,} dòng)",
            md_table(desc.to_frame()),
            f"- Độ lệch (skew) adr: {a2.adr.skew():.2f}; log1p(adr): {np.log1p(a2.adr).skew():.2f}"]

    years = df.arrival_date_year.value_counts().sort_index()
    out += ["\n### Năm đến (arrival_date_year)", md_table(years.rename("so_dong").to_frame())]

    # 4. Tỷ lệ hủy theo nhóm
    out.append("\n### Tỷ lệ hủy theo nhóm")
    for col in ["deposit_type", "market_segment", "hotel", "customer_type"]:
        g = df.groupby(col).is_canceled.agg(["count", "mean"]).sort_values("mean", ascending=False)
        out += [f"\n**{col}**", md_table(g.rename(columns={"count": "so_dong", "mean": "ty_le_huy"}))]

    bins = [-1, 7, 30, 90, 180, 365, np.inf]
    labels = ["0-7", "8-30", "31-90", "91-180", "181-365", ">365"]
    lt = df.groupby(pd.cut(df.lead_time, bins, labels=labels), observed=False).is_canceled.agg(["count", "mean"])
    out += ["\n**lead_time (ngày)**", md_table(lt.rename(columns={"count": "so_dong", "mean": "ty_le_huy"}))]

    month = df.groupby("arrival_date_month").is_canceled.mean().reindex(MONTHS)
    out += ["\n**arrival_date_month**", md_table(month.rename("ty_le_huy").to_frame())]

    # 5. Nhóm Non Refund (spec mục 7.3)
    nr = df[df.deposit_type == "Non Refund"]
    out += [f"\n### Nhóm Non Refund ({len(nr):,} dòng, tỷ lệ hủy {nr.is_canceled.mean():.1%})",
            f"- lead_time trung vị: {nr.lead_time.median():.0f} ngày (toàn bộ: {df.lead_time.median():.0f})",
            "\n**market_segment**", md_table(nr.market_segment.value_counts(normalize=True).rename("ty_le").to_frame()),
            "\n**Top 5 country**", md_table(nr.country.value_counts(normalize=True).head(5).rename("ty_le").to_frame())]

    # 6. Crosstab cho A3
    cx = pd.crosstab(df.customer_type, df.market_segment)
    out += ["\n### Crosstab customer_type × market_segment (số dòng)", md_table(cx)]
    cxn = pd.crosstab(df.customer_type, df.market_segment, normalize="index")
    out += ["\n### Crosstab customer_type × market_segment (tỷ lệ theo hàng)", md_table(cxn, "{:.2f}")]

    # 7. Giá theo mùa cho A2
    season = a2.pivot_table(index="arrival_date_month", columns="hotel", values="adr", aggfunc="mean").reindex(MONTHS)
    out += ["\n### adr trung bình theo hotel × tháng (EUR)", md_table(season, "{:.1f}")]

    write_section("booking", "\n".join(out))

    # 8. Biểu đồ
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(a2.adr, bins=60)
    ax[0].set(title="adr (EUR)", xlabel="adr")
    ax[1].hist(np.log1p(a2.adr), bins=60)
    ax[1].set(title="log1p(adr)", xlabel="log1p(adr)")
    save_fig(fig, "booking_adr_hist.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    df.groupby("deposit_type").is_canceled.mean().plot.bar(ax=ax)
    ax.set(title="Tỷ lệ hủy theo deposit_type", ylabel="tỷ lệ hủy", xlabel="")
    save_fig(fig, "booking_cancel_by_deposit.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    lt["mean"].plot.bar(ax=ax)
    ax.set(title="Tỷ lệ hủy theo lead_time", ylabel="tỷ lệ hủy", xlabel="lead_time (ngày)")
    save_fig(fig, "booking_cancel_by_leadtime.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    season.plot(ax=ax, marker="o")
    ax.set_xticks(range(12), [m[:3] for m in MONTHS])
    ax.set(title="adr trung bình theo tháng", ylabel="EUR", xlabel="")
    save_fig(fig, "booking_adr_by_month.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ct.plot.bar(ax=ax)
    ax.set(title="Số dòng theo customer_type", ylabel="số dòng", xlabel="")
    save_fig(fig, "booking_customer_type.png")
    print("Đã lưu 5 biểu đồ vào reports/figures/")


if __name__ == "__main__":
    main()
