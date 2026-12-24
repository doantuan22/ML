"""EDA bộ Hotel Booking Demand (roadmap mục 2.3).
Chạy: python -m src.eda_booking
Chỉ đếm và mô tả, không fit mô hình. Ngưỡng IQR được tính trên phần TRAIN của lần chia xac_suat_huy
để khớp với cái IQRClipper sẽ học trong pipeline.
Kết quả: phần 'booking' trong docs/eda_summary.md + biểu đồ booking_*.png trong reports/figures/."""
import numpy as np
import pandas as pd

from src.clean import add_derived, clean_bookings, load_bookings_raw, odd_mask, split_bookings
from src.config import (ANOMALY_RATIO, CAPACITY_QUANTILE, CHANGEABLE_FEATURES, EARLY_DAYS, IQR_K,
                        LATE_DAYS, DU_BAO_PHONG_TEST_START, DU_BAO_PHONG_VAL_START, MONTHS, TIMING_CLASSES)
from src.labels import cancel_gap, timing_from_gap
from src.nightly import build_nightly
from src.report_utils import md_table, pct, plt, save_fig, write_section

IQR_CANDIDATES = ["lead_time", "adr", "total_nights", "days_in_waiting_list"]
LEAD_BINS = [-1, 7, 30, 90, 180, 365, np.inf]
LEAD_LABELS = ["0-7", "8-30", "31-90", "91-180", "181-365", ">365"]


def rate_table(df, col, order=None):
    g = df.groupby(col, observed=False)["is_canceled"].agg(so_don="count", ty_le_huy="mean")
    if order is not None:
        g = g.reindex(order)
    else:
        g = g.sort_values("ty_le_huy", ascending=False)
    g["so_don"] = g["so_don"].astype("Int64")
    return g


def iqr_bounds(s, k=IQR_K):
    q1, q3 = np.percentile(s, [25, 75])
    return q1, q3, q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def anomaly_ranges(night_df, ratio=ANOMALY_RATIO):
    """Đêm có occupied < ratio × trung vị trượt 29 ngày (căn giữa) -> gom thành các khoảng liên tiếp."""
    rows = []
    for hotel, g in night_df.groupby("hotel"):
        g = g.sort_values("night").set_index("night")["occupied_rooms"]
        med = g.rolling(29, center=True, min_periods=10).median()
        bad = g < ratio * med
        if not bad.any():
            continue
        grp = (bad != bad.shift()).cumsum()
        for _, seg in g[bad].groupby(grp[bad]):
            rows.append({"hotel": hotel, "tu": seg.index.min().date(), "den": seg.index.max().date(),
                         "so_dem": len(seg), "occupied_tb": seg.mean(),
                         "trung_vi_quanh": med[seg.index].mean()})
    return pd.DataFrame(rows)


def main():
    raw = load_bookings_raw()
    out = ["## 1. Hotel Booking Demand"]

    # ------------------------------------------------------------ 1. Kích thước, trùng, thiếu
    dedup = raw.drop_duplicates()
    n_raw, n_dup = len(raw), len(raw) - len(dedup)
    clean, log = clean_bookings(raw, return_log=True)
    out += ["### 1.1. Kích thước và bỏ trùng",
            f"- Dữ liệu gốc: **{n_raw:,} dòng × {raw.shape[1]} cột**",
            f"- Dòng trùng hoàn toàn (so trên đủ 32 cột, gồm agent, company): **{n_dup:,}** ({pct(n_dup / n_raw)}); "
            f"còn **{len(dedup):,}** dòng",
            f"- Bỏ thêm bản ghi phi lý (tổng khách = 0 hoặc adr > 1000): **{log['odd_removed']:,}** dòng; "
            f"bảng đơn cuối cùng **{log['final_rows']:,}** dòng",
            f"- Nếu bỏ trùng SAU khi xóa agent, company thì còn {len(raw.drop(columns=['agent', 'company']).drop_duplicates()):,} "
            "dòng (gộp nhầm các đơn chỉ khác đại lý/công ty) -> phải bỏ trùng trước."]

    miss = pd.DataFrame({"thieu_tho": raw.isna().sum(), "ty_le_tho": raw.isna().mean(),
                         "thieu_sau_bo_trung": dedup.isna().sum(), "ty_le_sau_bo_trung": dedup.isna().mean()})
    miss = miss[miss.thieu_tho > 0].sort_values("thieu_tho", ascending=False)
    out += ["\n### 1.2. Tỷ lệ thiếu từng cột (chỉ liệt kê cột có thiếu; các cột khác 0%)", md_table(miss),
            "- agent, company: thiếu nghĩa là không qua đại lý / công ty -> chuyển thành has_agent, has_company rồi xóa cột.",
            "- country: điền bằng SimpleImputer(most_frequent) trong pipeline (fit trên train).",
            "- children: chỉ dùng qua total_guests, has_children; 4 dòng thiếu điền 0 (= trung vị) bằng quy tắc."]

    d = add_derived(dedup)
    odd = pd.Series({
        "tong_khach = 0": int((d.total_guests == 0).sum()),
        "adr > 1000": int((d.adr > 1000).sum()),
        "adr < 0": int((d.adr < 0).sum()),
        "adr = 0": int((d.adr == 0).sum()),
        "total_nights = 0": int((d.total_nights == 0).sum()),
        "bị xóa (tổng khách = 0 hoặc adr > 1000)": int(odd_mask(d).sum()),
    }, name="so_dong")
    out += ["\n### 1.3. Bản ghi bất thường (trên dữ liệu đã bỏ trùng)", md_table(odd),
            "- adr = 0 (phần lớn Complementary) và total_nights = 0 (khách nghỉ trong ngày) vẫn giữ cho xac_suat_huy, thoi_diem_huy; "
            "đơn total_nights = 0 không tạo dòng nào trong bảng theo đêm."]

    # ------------------------------------------------------------ 2. Nhãn is_canceled
    rs = clean.groupby(["is_canceled"]).size()
    out += ["\n### 2.1. Phân bố is_canceled (bảng đơn sạch)",
            md_table(pd.DataFrame({"so_don": rs, "ty_le": rs / rs.sum()})),
            f"- Tỷ lệ hủy {pct(clean.is_canceled.mean())} -> lệch vừa; dùng F1 lớp Hủy, PR-AUC, không dùng accuracy.",
            "\n**reservation_status (bảng đơn sạch, trước khi xóa cột)**"]
    st = d.loc[~odd_mask(d), "reservation_status"].value_counts()
    out.append(md_table(st.rename("so_don")))

    # ------------------------------------------------------------ 3. gap và cancel_timing
    canc = d[(d.is_canceled == 1) & ~odd_mask(d)].copy()
    canc["gap"] = cancel_gap(canc)
    canc["no_show"] = canc.reservation_status.eq("No-Show")
    g = canc.loc[~canc.no_show, "gap"]
    desc = g.describe(percentiles=[.05, .1, .25, .5, .75, .9, .95]).rename("gap (ngày)")
    out += [f"\n### 2.2. gap = ngày đến − reservation_status_date của đơn hủy ({len(canc):,} đơn, "
            f"trong đó {int(canc.no_show.sum()):,} No-Show)",
            "**gap của đơn Canceled (không gồm No-Show)**", md_table(desc, "{:.1f}"),
            f"- gap < 0 (ngày hủy sau ngày đến): {int((g < 0).sum())} đơn",
            f"- gap = 0 (hủy ngay ngày đến): {int((g == 0).sum())} đơn",
            f"- gap > lead_time (vô lý, hủy trước khi đặt): {int((canc.gap > canc.lead_time).sum())} đơn "
            "-> lead_time đúng là chặn trên của gap.",
            f"- gap của No-Show: trung vị {canc.loc[canc.no_show, 'gap'].median():.0f}, "
            f"min {canc.loc[canc.no_show, 'gap'].min():.0f}, max {canc.loc[canc.no_show, 'gap'].max():.0f}"]

    canc["cancel_timing"] = timing_from_gap(canc.gap, canc.no_show)
    tc = canc.cancel_timing.value_counts().reindex(TIMING_CLASSES)
    out += [f"\n**3 lớp thời điểm hủy (ngưỡng Sát ngày ≤ {LATE_DAYS}, Sớm > {EARLY_DAYS})**",
            md_table(pd.DataFrame({"so_don": tc, "ty_le": tc / tc.sum()}))]

    # Độ nhạy theo ngưỡng
    sens = []
    for late in [3, 7, 14]:
        for early in [21, 30, 60]:
            if early <= late:
                continue
            t = pd.Series(timing_from_gap(canc.gap, canc.no_show, late, early)).value_counts(normalize=True)
            sens.append({"late": late, "early": early, **{c: t.get(c, 0.0) for c in TIMING_CLASSES}})
    out += ["\n**Độ nhạy tỷ lệ 3 lớp theo ngưỡng (late, early)**",
            md_table(pd.DataFrame(sens).set_index(["late", "early"]), "{:.3f}")]

    tbh = pd.crosstab(canc.hotel, canc.cancel_timing, normalize="index")[TIMING_CLASSES]
    tbd = pd.crosstab(canc.deposit_type, canc.cancel_timing, normalize="index")[TIMING_CLASSES]
    lt_t = canc.groupby("cancel_timing").lead_time.median().reindex(TIMING_CLASSES)
    out += ["\n**Tỷ lệ 3 lớp theo hotel**", md_table(tbh, "{:.3f}"),
            "\n**Tỷ lệ 3 lớp theo deposit_type**", md_table(tbd, "{:.3f}"),
            "\n**lead_time trung vị theo lớp thời điểm hủy**", md_table(lt_t.rename("lead_time_trung_vi"), "{:.0f}")]

    # ------------------------------------------------------------ 4. IQR
    clean["split"] = split_bookings(clean)
    tr = clean[clean.split == "train"]
    rows = {}
    for c in IQR_CANDIDATES:
        q1, q3, lo, hi = iqr_bounds(tr[c])
        rows[c] = {"Q1": q1, "Q3": q3, "IQR": q3 - q1, "nguong_duoi": lo, "nguong_tren": hi,
                   "min": tr[c].min(), "max": tr[c].max(),
                   "so_duoi": int((tr[c] < lo).sum()), "so_tren": int((tr[c] > hi).sum()),
                   "ty_le_bi_cat": float(((tr[c] < lo) | (tr[c] > hi)).mean()),
                   "ty_le_khac_0": float((tr[c] != 0).mean())}
    iqr = pd.DataFrame(rows).T
    out += [f"\n### 3. Ngoại lệ theo IQR (k = {IQR_K}, tính trên train xac_suat_huy: {len(tr):,} dòng)", md_table(iqr, "{:.2f}")]
    out += ["- Tỷ lệ hủy của nhóm bị cắt (trên ngưỡng trên):"]
    for c in IQR_CANDIDATES:
        hi = rows[c]["nguong_tren"]
        above = tr[tr[c] > hi]
        if len(above):
            out.append(f"  - {c} > {hi:.1f}: {len(above):,} đơn, tỷ lệ hủy {pct(above.is_canceled.mean())} "
                       f"(phần còn lại {pct(tr[tr[c] <= hi].is_canceled.mean())})")

    # ------------------------------------------------------------ 5. Tỷ lệ hủy theo nhóm
    clean["lead_bin"] = pd.cut(clean.lead_time, LEAD_BINS, labels=LEAD_LABELS)
    out.append("\n### 4. Tỷ lệ hủy theo nhóm (bảng đơn sạch)")
    for col, order in [("deposit_type", None), ("market_segment", None), ("lead_bin", LEAD_LABELS),
                       ("arrival_date_month", MONTHS), ("hotel", None), ("customer_type", None),
                       ("distribution_channel", None), ("is_repeated_guest", None)]:
        out += [f"\n**{col}**", md_table(rate_table(clean, col, order))]
    clean["prev_cancel_gt0"] = (clean.previous_cancellations > 0).astype(int)
    clean["special_req"] = clean.total_of_special_requests.clip(upper=3)
    out += ["\n**previous_cancellations > 0**", md_table(rate_table(clean, "prev_cancel_gt0")),
            "\n**total_of_special_requests (3 = từ 3 trở lên)**", md_table(rate_table(clean, "special_req", [0, 1, 2, 3])),
            "\n**required_car_parking_spaces > 0**",
            md_table(rate_table(clean.assign(parking=(clean.required_car_parking_spaces > 0).astype(int)), "parking"))]

    # ------------------------------------------------------------ 6. Non Refund
    nr, nd = clean[clean.deposit_type == "Non Refund"], clean[clean.deposit_type == "No Deposit"]
    comp = pd.DataFrame({
        "Non Refund": [len(nr), nr.is_canceled.mean(), nr.lead_time.median(), nr.has_agent.mean(),
                       (nr.country == "PRT").mean(), nr.is_repeated_guest.mean(), nr.total_of_special_requests.mean()],
        "No Deposit": [len(nd), nd.is_canceled.mean(), nd.lead_time.median(), nd.has_agent.mean(),
                       (nd.country == "PRT").mean(), nd.is_repeated_guest.mean(), nd.total_of_special_requests.mean()]},
        index=["so_don", "ty_le_huy", "lead_time_trung_vi", "ty_le_qua_dai_ly", "ty_le_PRT",
               "ty_le_khach_quen", "yeu_cau_dac_biet_tb"])
    out += [f"\n### 5. Nhóm Non Refund ({len(nr):,} đơn = {pct(len(nr) / len(clean))} bảng đơn sạch)",
            md_table(comp, "{:.3f}"),
            "\n**market_segment trong Non Refund**",
            md_table(nr.market_segment.value_counts(normalize=True).rename("ty_le"), "{:.3f}"),
            "\n**Top 5 country trong Non Refund**",
            md_table(nr.country.value_counts(normalize=True).head(5).rename("ty_le"), "{:.3f}"),
            "\n**customer_type trong Non Refund**",
            md_table(nr.customer_type.value_counts(normalize=True).rename("ty_le"), "{:.3f}"),
            f"\n- Non Refund trước khi bỏ trùng: {int((raw.deposit_type == 'Non Refund').sum()):,} dòng "
            f"-> sau bỏ trùng còn {int((dedup.deposit_type == 'Non Refund').sum()):,} "
            f"({pct(1 - (dedup.deposit_type == 'Non Refund').sum() / (raw.deposit_type == 'Non Refund').sum())} là dòng trùng: "
            "dấu hiệu đặt theo lô)."]

    # ------------------------------------------------------------ 7. Cột có thể đổi sau khi đặt
    out.append(f"\n### 6. Cột ghi ở trạng thái cuối của đơn ({', '.join(CHANGEABLE_FEATURES)})")
    for c in CHANGEABLE_FEATURES:
        if c == "booking_changes":
            b = clean[c].clip(upper=3)
        elif c == "required_car_parking_spaces":
            b = clean[c].clip(upper=1).map({0: "0", 1: ">=1"})
        else:
            b = pd.cut(clean[c], [-1, 0, 30, np.inf], labels=["0", "1-30", ">30"])
        out += [f"\n**{c}**", md_table(rate_table(clean.assign(_b=b), "_b").rename_axis(c))]
    out.append("- booking_changes > 0 có tỷ lệ hủy thấp hơn hẳn: một phần vì đơn càng tồn tại lâu càng có cơ hội "
               "được sửa -> nghi rò rỉ thời gian; chạy hai bản có/không có và ghi chênh lệch (mục 3.3).")
    out.append("- required_car_parking_spaces >= 1 gần như không bao giờ hủy: dấu hiệu cột được ghi khi khách đã đến "
               "-> bỏ khỏi bản chính, chỉ dùng ở bản _alt.")

    # ------------------------------------------------------------ 8. Bảng theo đêm
    night_all = build_nightly(raw, drop_anomalies=False)
    lag_cols = [c for c in night_all.columns if c.startswith("otb_")]
    tr_n = night_all[night_all.night < DU_BAO_PHONG_VAL_START]
    va_n = night_all[(night_all.night >= DU_BAO_PHONG_VAL_START) & (night_all.night < DU_BAO_PHONG_TEST_START)]
    out += ["\n### 7. Bảng theo đêm (từ dữ liệu chưa bỏ trùng)",
            f"- Số dòng: **{len(night_all):,}** (= 2 khách sạn × {night_all.night.nunique()} đêm, "
            f"{night_all.night.min().date()} đến {night_all.night.max().date()})",
            f"- Chia theo thời gian: train (trước {DU_BAO_PHONG_VAL_START.date()}) {len(tr_n):,} dòng; validation "
            f"({DU_BAO_PHONG_VAL_START.date()} đến trước {DU_BAO_PHONG_TEST_START.date()}) {len(va_n):,} dòng; test (từ "
            f"{DU_BAO_PHONG_TEST_START.date()}) {len(night_all) - len(tr_n) - len(va_n):,} dòng. Chưa bỏ các đêm bất thường."]
    desc_n = night_all.groupby("hotel")["occupied_rooms"].describe()
    out += ["\n**occupied_rooms theo khách sạn**", md_table(desc_n, "{:.1f}")]

    # Bảng theo đêm nếu dựng từ dữ liệu đã bỏ trùng (để chứng minh không nên bỏ trùng)
    night_dedup = build_nightly(dedup, lags=[7], drop_anomalies=False)
    ratio = (night_dedup.groupby("hotel").occupied_rooms.mean() / night_all.groupby("hotel").occupied_rooms.mean())
    out += ["\n**Nếu dựng từ dữ liệu đã bỏ trùng: occupied trung bình chỉ bằng**",
            md_table(ratio.rename("ty_le_so_voi_chua_bo_trung"), "{:.3f}")]

    corr = {}
    for h, gg in [("Cả hai", night_all)] + list(night_all.groupby("hotel")):
        corr[h] = {c: gg[c].corr(gg.occupied_rooms) for c in lag_cols}
    out += ["\n**Tương quan Pearson otb_k với occupied_rooms**", md_table(pd.DataFrame(corr).T, "{:.3f}")]
    out += ["\n**Tương quan giữa các cột otb (cả hai khách sạn) -> đa cộng tuyến, lý do dùng Ridge/Lasso**",
            md_table(night_all[lag_cols].corr(), "{:.3f}")]

    show = (tr_n.occupied_rooms.sum() / tr_n.otb_7.sum())
    show_h = tr_n.groupby("hotel").apply(lambda t: t.occupied_rooms.sum() / t.otb_7.sum(), include_groups=False)
    out += [f"\n- Tỷ lệ ở thực tế / otb_7 trên train (mốc nghiệp vụ occupied = otb_7 × tỷ lệ): "
            f"**{show:.3f}**; theo khách sạn: " + ", ".join(f"{h} {v:.3f}" for h, v in show_h.items())]

    dow = night_all.groupby(["hotel", "day_of_week"]).occupied_rooms.mean().unstack(0).reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    out += ["\n**occupied_rooms trung bình theo thứ trong tuần**", md_table(dow, "{:.1f}")]
    mon = night_all.groupby(["hotel", "month"]).occupied_rooms.mean().unstack(0).reindex(MONTHS)
    out += ["\n**occupied_rooms trung bình theo tháng**", md_table(mon, "{:.1f}")]

    anom = anomaly_ranges(night_all)
    out += [f"\n**Khoảng đêm bất thường (occupied < {ANOMALY_RATIO:.0%} trung vị trượt 29 ngày)**",
            md_table(anom.set_index("hotel"), "{:.1f}") if len(anom) else "- Không có."]

    cap = tr_n.groupby("hotel").occupied_rooms.quantile(CAPACITY_QUANTILE)
    cap_tbl = pd.DataFrame({"suc_chua_p99_train": cap, "max_train": tr_n.groupby("hotel").occupied_rooms.max(),
                            "max_toan_bo": night_all.groupby("hotel").occupied_rooms.max(),
                            "so_dem_test_vuot_p99": night_all[night_all.night >= DU_BAO_PHONG_TEST_START]
                            .groupby("hotel").apply(lambda t: int((t.occupied_rooms > cap[t.name]).sum()),
                                                    include_groups=False)})
    out += ["\n**Sức chứa ước tính C (phân vị 99 occupied_rooms trên train)**", md_table(cap_tbl, "{:.1f}")]

    write_section("booking", "\n".join(out))

    # ------------------------------------------------------------ Biểu đồ
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(g.clip(upper=400), bins=80, color="#4C72B0")
    for v, lab, yy in [(LATE_DAYS, f"Sát ngày ≤ {LATE_DAYS}", 0.92), (EARLY_DAYS, f"Sớm > {EARLY_DAYS}", 0.78)]:
        ax.axvline(v, color="crimson", ls="--")
        ax.text(v + 3, ax.get_ylim()[1] * yy, lab, color="crimson")
    ax.set(title="gap của đơn hủy (Canceled; cắt hiển thị ở 400)", xlabel="gap (ngày)", ylabel="số đơn")
    save_fig(fig, "booking_cancel_gap_hist.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    tc.plot.bar(ax=ax, color=["#55A868", "#DD8452", "#C44E52"])
    ax.set(title="3 lớp thời điểm hủy", xlabel="", ylabel="số đơn")
    save_fig(fig, "booking_cancel_timing.png")

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, c in zip(axes, IQR_CANDIDATES):
        ax.boxplot(tr[c], showfliers=True, flierprops={"markersize": 2, "alpha": 0.3})
        ax.axhline(rows[c]["nguong_tren"], color="crimson", ls="--", lw=1, label="ngưỡng trên IQR")
        ax.set(title=c, xticks=[])
    axes[0].legend(fontsize=8)
    save_fig(fig, "booking_iqr_boxplots.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (col, order) in zip(axes.ravel(), [("deposit_type", None), ("market_segment", None),
                                               ("lead_bin", LEAD_LABELS), ("arrival_date_month", MONTHS)]):
        rt = rate_table(clean, col, order)["ty_le_huy"]
        rt.plot.bar(ax=ax, color="#4C72B0")
        ax.axhline(clean.is_canceled.mean(), color="gray", ls="--", lw=1)
        ax.set(title=f"Tỷ lệ hủy theo {col}", xlabel="", ylabel="tỷ lệ hủy", ylim=(0, 1))
        if col == "arrival_date_month":
            ax.set_xticklabels([m[:3] for m in MONTHS])
        ax.tick_params(axis="x", rotation=45)
    save_fig(fig, "booking_cancel_rates.png")

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, (h, gg) in zip(axes, night_all.groupby("hotel")):
        ax.plot(gg.night, gg.occupied_rooms, lw=0.8, label="occupied_rooms")
        ax.plot(gg.night, gg.otb_7, lw=0.6, alpha=0.7, label="otb_7")
        ax.axhline(cap[h], color="crimson", ls="--", lw=1, label=f"C = p99 train = {cap[h]:.0f}")
        ax.axvline(DU_BAO_PHONG_VAL_START, color="gray", ls=":", lw=1, label="bắt đầu validation")
        ax.axvline(DU_BAO_PHONG_TEST_START, color="black", ls=":", lw=1, label="bắt đầu test")
        for _, r in anom[anom.hotel == h].iterrows():
            ax.axvspan(pd.Timestamp(r.tu), pd.Timestamp(r.den), color="orange", alpha=0.3)
        ax.set(title=h, ylabel="số phòng")
        ax.legend(fontsize=8, loc="lower left")
    save_fig(fig, "booking_nightly_occupied.png")

    fig, ax = plt.subplots(figsize=(5, 5))
    for h, gg in night_all.groupby("hotel"):
        ax.scatter(gg.otb_7, gg.occupied_rooms, s=5, alpha=0.5, label=h)
    lim = night_all[["otb_7", "occupied_rooms"]].max().max()
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set(xlabel="otb_7", ylabel="occupied_rooms", title="otb_7 so với occupied_rooms")
    ax.legend()
    save_fig(fig, "booking_otb7_vs_occupied.png")
    print("Đã lưu 7 biểu đồ booking_*.png vào reports/figures/")


if __name__ == "__main__":
    main()
