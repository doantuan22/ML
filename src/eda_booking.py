"""EDA bộ Hotel Booking Demand (roadmap mục 2.3).
Chạy: python -m src.eda_booking
Chỉ đếm và mô tả, không fit mô hình. Hai nguyên tắc:
- Chất lượng dữ liệu (thiếu, trùng, mã lạ) xem trên toàn bộ dữ liệu vì không liên quan đến đáp án.
- Mọi bảng nối đặc trưng với đáp án (tỷ lệ hủy, thời điểm hủy, số phòng có khách) chỉ dùng phần TRAIN;
  riêng bảng theo đêm mô tả train + validation. Tập test không được nhìn tới khi ra quyết định.
Kết quả: phần 'booking' trong docs/eda_summary.md + biểu đồ booking_*.png trong reports/figures/."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.clean import add_derived, clean_bookings, load_bookings_raw, odd_mask, split_bookings
from src.config import (ADR_MAX, ANOMALY_RATIO, CAPACITY_QUANTILE, CAT_FEATURES, CHANGEABLE_FEATURES, COUNTRY_COL,
                        COUNTRY_MISSING, DU_BAO_PHONG_TEST_START, DU_BAO_PHONG_VAL_START, EARLY_DAYS, IQR_K,
                        LATE_DAYS, MAX_GUESTS, MONTHS, NUM_FEATURES, TIMING_CLASSES)
from src.labels import cancel_gap, timing_from_gap
from src.nightly import build_nightly
from src.report_utils import md_table, pct, plt, save_fig, write_section

IQR_CANDIDATES = ["lead_time", "adr", "total_nights", "days_in_waiting_list"]
LEAD_BINS = [-1, 7, 30, 90, 180, 365, np.inf]
LEAD_LABELS = ["0-7", "8-30", "31-90", "91-180", "181-365", ">365"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------- Hàm tính dùng chung
def rate_table(df, col, order=None):
    """Số đơn và tỷ lệ hủy theo từng giá trị của col."""
    g = df.groupby(col, observed=False)["is_canceled"].agg(so_don="count", ty_le_huy="mean")
    g = g.reindex(order) if order is not None else g.sort_values("ty_le_huy", ascending=False)
    g["so_don"] = g["so_don"].astype("Int64")
    return g


def share_table(s, order=None, name="so_don"):
    """Số lượng và tỷ lệ của từng giá trị."""
    n = s.value_counts()
    n = n.reindex(order) if order is not None else n
    return pd.DataFrame({name: n, "ty_le": n / n.sum()})


def iqr_row(s, k=IQR_K):
    q1, q3 = np.percentile(s, [25, 75])
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    return {"Q1": q1, "Q3": q3, "IQR": q3 - q1, "nguong_duoi": lo, "nguong_tren": hi, "min": s.min(), "max": s.max(),
            "so_duoi": int((s < lo).sum()), "so_tren": int((s > hi).sum()),
            "ty_le_bi_cat": float(((s < lo) | (s > hi)).mean()), "ty_le_khac_0": float((s != 0).mean())}


def anomaly_ranges(night_df, ratio=ANOMALY_RATIO):
    """Đêm có occupied < ratio × trung vị trượt 29 ngày (căn giữa) -> gom thành các khoảng liên tiếp."""
    rows = []
    for hotel, g in night_df.groupby("hotel"):
        g = g.set_index("night")["occupied_rooms"].sort_index()
        med = g.rolling(29, center=True, min_periods=10).median()
        bad = g < ratio * med
        for _, seg in g[bad].groupby((bad != bad.shift()).cumsum()[bad]):
            rows.append({"hotel": hotel, "tu": seg.index.min().date(), "den": seg.index.max().date(),
                         "so_dem": len(seg), "occupied_tb": seg.mean(), "trung_vi_quanh": med[seg.index].mean()})
    return pd.DataFrame(rows)


def load_data():
    """Mọi bảng mà các phần bên dưới dùng, tính đúng một lần."""
    raw = load_bookings_raw()
    dedup = raw.drop_duplicates()
    clean, log = clean_bookings(raw, return_log=True)
    clean["split"] = split_bookings(clean)
    train = clean[clean.split == "train"].copy()
    train["lead_bin"] = pd.cut(train.lead_time, LEAD_BINS, labels=LEAD_LABELS)
    cols = ["reservation_status", "reservation_status_date"]
    canceled = train[train.is_canceled == 1].join(raw[cols])
    canceled["gap"] = cancel_gap(canceled)
    canceled["no_show"] = canceled.reservation_status.eq("No-Show")
    before_test = [t[t.night < DU_BAO_PHONG_TEST_START].reset_index(drop=True) for t in
                   (build_nightly(raw, drop_anomalies=False), build_nightly(dedup, lags=[7], drop_anomalies=False))]
    night, night_dedup = before_test
    night_train = night[night.night < DU_BAO_PHONG_VAL_START]
    return SimpleNamespace(raw=raw, dedup=dedup, derived=add_derived(dedup), clean=clean, log=log, train=train,
                           canceled=canceled, night=night, night_dedup=night_dedup, night_train=night_train,
                           iqr=pd.DataFrame({c: iqr_row(train[c]) for c in IQR_CANDIDATES}).T,
                           anomalies=anomaly_ranges(night),
                           capacity=night_train.groupby("hotel").occupied_rooms.quantile(CAPACITY_QUANTILE))


# ---------------------------------------------------------------- 1. Chất lượng dữ liệu
def section_quality(d):
    raw, dedup, log, x = d.raw, d.dedup, d.log, d.derived
    n_dup = len(raw) - len(dedup)
    miss = pd.DataFrame({"thieu_tho": raw.isna().sum(), "ty_le_tho": raw.isna().mean(),
                         "thieu_sau_bo_trung": dedup.isna().sum(), "ty_le_sau_bo_trung": dedup.isna().mean()})
    miss = miss[miss.thieu_tho > 0].sort_values("thieu_tho", ascending=False)
    tr_raw = raw.loc[d.train.index]            # giá trị gốc (chưa chuẩn hóa) của các đơn train
    by_country = tr_raw.country.where(tr_raw.country.isin(["PRT"]) | tr_raw.country.isna(), "nước khác").fillna("(thiếu)")
    odd = pd.Series({
        "tổng khách = 0": int((x.total_guests == 0).sum()),
        f"tổng khách > {MAX_GUESTS}": int((x.total_guests > MAX_GUESTS).sum()),
        f"adr > {ADR_MAX}": int((x.adr > ADR_MAX).sum()),
        "adr < 0": int((x.adr < 0).sum()),
        "BỊ XÓA (một trong bốn dòng trên)": int(odd_mask(x).sum()),
        "giữ: adr = 0": int((x.adr == 0).sum()),
        "giữ: total_nights = 0": int((x.total_nights == 0).sum()),
        "giữ: adults = 0 nhưng có trẻ em": int(((x.adults == 0) & (x.total_guests > 0)).sum()),
    }, name="so_dong")
    big = x[x.total_guests > MAX_GUESTS]
    guests = x.total_guests.astype(int).value_counts().sort_index().rename("so_don").rename_axis("tong_khach")
    meal = tr_raw.groupby(["hotel", "meal"]).is_canceled.agg(so_don="count", ty_le_huy="mean")
    feats = NUM_FEATURES + CAT_FEATURES + [COUNTRY_COL]
    g = d.clean.groupby(feats, dropna=False).size()
    return [
        "### 1.1. Kích thước và bỏ trùng",
        f"- Dữ liệu gốc: **{len(raw):,} dòng × {raw.shape[1]} cột**",
        f"- Dòng trùng hoàn toàn (so trên đủ 32 cột, gồm agent, company): **{n_dup:,}** ({pct(n_dup / len(raw))}); "
        f"còn **{len(dedup):,}** dòng",
        f"- Bỏ thêm bản ghi phi lý (mục 1.3): **{log['odd_removed']:,}** dòng; bảng đơn cuối cùng **{log['final_rows']:,}** dòng",
        f"- Nếu bỏ trùng SAU khi xóa agent, company thì còn "
        f"{len(raw.drop(columns=['agent', 'company']).drop_duplicates()):,} dòng (gộp nhầm các đơn chỉ khác đại lý/công ty) "
        "-> phải bỏ trùng trước.",
        "\n### 1.2. Giá trị thiếu (chỉ liệt kê cột có thiếu; các cột khác 0%)", md_table(miss),
        "- agent, company: thiếu nghĩa là không qua đại lý / công ty -> chuyển thành has_agent, has_company rồi xóa cột.",
        "- children: chỉ dùng qua total_guests, has_children; 4 dòng thiếu điền 0 (= trung vị) bằng quy tắc.",
        "\n**country thiếu so với PRT (giá trị phổ biến nhất), trên train**",
        md_table(rate_table(tr_raw.assign(nhom=by_country), "nhom")),
        f"- Đơn thiếu country hủy ít hơn hẳn đơn PRT -> điền PRT là gán sai đặc điểm; thay bằng nhãn riêng `{COUNTRY_MISSING}`.",
        "\n### 1.3. Bản ghi bất thường (trên dữ liệu đã bỏ trùng)", md_table(odd),
        "\n**Phân bố tổng số khách mỗi đơn**", md_table(guests),
        f"- Một đơn là một phòng. Số khách liền mạch đến {MAX_GUESTS} rồi nhảy vọt; {len(big)} đơn trên {MAX_GUESTS} khách: "
        f"{int((big.adr == 0).sum())} đơn có giá 0 (đơn giữ chỗ cho đoàn), còn lại ghi 9-10 trẻ em/em bé trong một phòng (gõ nhầm) -> xóa.",
        "- adr = 0 (phần lớn Complementary) và total_nights = 0 (khách nghỉ trong ngày) là tình huống có thật -> giữ; "
        "đơn total_nights = 0 không tạo dòng nào trong bảng theo đêm.",
        "\n### 1.4. Mã phân loại trùng nghĩa: meal (trên train)", md_table(meal.reset_index().set_index("hotel")),
        "- Tài liệu của bộ dữ liệu ghi Undefined và SC cùng nghĩa 'không kèm bữa ăn' -> gộp Undefined vào SC. "
        "Mức hủy khác nhau giữa hai khách sạn vẫn giữ được nhờ cột hotel.",
        "\n### 1.5. Đơn khác nhau nhưng giống hệt ở mọi đặc trưng của mô hình",
        f"- {int(g[g > 1].sum()):,} đơn ({pct(g[g > 1].sum() / len(d.clean))}) thuộc {int((g > 1).sum()):,} nhóm giống hệt nhau "
        f"(nhóm lớn nhất {g.max()} đơn).",
        "- Nếu chia ngẫu nhiên từng đơn, một phần nhóm sẽ nằm ở cả train lẫn validation/test: mô hình được chấm trên đơn nó đã thấy "
        "-> khi chia, cả nhóm đi cùng một tập (src/clean.py: split_bookings)."]


# ---------------------------------------------------------------- 2. Nhãn
def section_labels(d):
    clean, canc = d.clean, d.canceled
    status = d.raw.loc[clean.index, "reservation_status"].value_counts().rename("so_don")
    g, ns = canc.loc[~canc.no_show, "gap"], canc.loc[canc.no_show, "gap"]
    desc = g.describe(percentiles=[.05, .1, .25, .5, .75, .9, .95]).rename("gap (ngày)")
    sens = []
    for late in [3, 7, 14]:
        for early in [21, 30, 60]:
            t = pd.Series(timing_from_gap(canc.gap, canc.no_show, late, early)).value_counts(normalize=True)
            sens.append({"late": late, "early": early, **{c: t.get(c, 0.0) for c in TIMING_CLASSES}})
    by = {c: pd.crosstab(canc[c], canc.cancel_timing, normalize="index")[TIMING_CLASSES] for c in ("hotel", "deposit_type")}
    lead = canc.groupby("cancel_timing").lead_time.median().reindex(TIMING_CLASSES)
    return [
        "\n### 2.1. Phân bố is_canceled (toàn bảng đơn sạch, chỉ đếm)", md_table(share_table(clean.is_canceled)),
        f"- Tỷ lệ hủy {pct(clean.is_canceled.mean())} -> lệch vừa; dùng F1 lớp Hủy, PR-AUC, không dùng accuracy.",
        "\n**reservation_status (trước khi xóa cột)**", md_table(status),
        "\n**3 lớp thời điểm hủy (toàn bộ đơn hủy)** "
        f"(ngưỡng Sát ngày ≤ {LATE_DAYS}, Sớm > {EARLY_DAYS})", md_table(share_table(clean.cancel_timing, TIMING_CLASSES)),
        f"\n### 2.2. gap = ngày đến − ngày hủy, trên {len(canc):,} đơn hủy của train ({int(canc.no_show.sum()):,} No-Show)",
        "**gap của đơn Canceled (không gồm No-Show)**", md_table(desc, "{:.1f}"),
        f"- gap < 0 (ngày hủy sau ngày đến): {int((g < 0).sum())} đơn; gap = 0 (hủy ngay ngày đến): {int((g == 0).sum())} đơn",
        f"- gap > lead_time (vô lý, hủy trước khi đặt): {int((canc.gap > canc.lead_time).sum())} đơn "
        "-> lead_time đúng là chặn trên của gap.",
        f"- gap của No-Show: trung vị {ns.median():.0f}, min {ns.min():.0f}, max {ns.max():.0f}",
        "\n**Độ nhạy tỷ lệ 3 lớp theo ngưỡng (late, early)**",
        md_table(pd.DataFrame(sens).set_index(["late", "early"]), "{:.3f}"),
        "\n**Tỷ lệ 3 lớp theo hotel**", md_table(by["hotel"], "{:.3f}"),
        "\n**Tỷ lệ 3 lớp theo deposit_type**", md_table(by["deposit_type"], "{:.3f}"),
        "\n**lead_time trung vị theo lớp thời điểm hủy**", md_table(lead.rename("lead_time_trung_vi"), "{:.0f}")]


# ---------------------------------------------------------------- 3-6. Đặc trưng và tỷ lệ hủy (train)
def section_outliers(d):
    tr = d.train
    out = [f"\n### 3. Ngoại lệ theo IQR (k = {IQR_K}, trên train: {len(tr):,} dòng)", md_table(d.iqr, "{:.2f}"),
           "- Tỷ lệ hủy của nhóm bị cắt (trên ngưỡng trên):"]
    for c, hi in d.iqr.nguong_tren.items():
        above = tr[c] > hi
        if above.any():
            out.append(f"  - {c} > {hi:.1f}: {int(above.sum()):,} đơn, tỷ lệ hủy {pct(tr[above].is_canceled.mean())} "
                       f"(phần còn lại {pct(tr[~above].is_canceled.mean())})")
    return out + ["- days_in_waiting_list có Q1 = Q3 = 0 nên cắt IQR sẽ biến cả cột thành 0 -> không cắt cột này."]


def section_groups(d):
    tr = d.train
    tr = tr.assign(prev_cancel_gt0=(tr.previous_cancellations > 0).astype(int),
                   special_req=tr.total_of_special_requests.clip(upper=3))
    tables = [("deposit_type", None, ""), ("market_segment", None, ""), ("lead_bin", LEAD_LABELS, " (ngày đặt trước)"),
              ("arrival_date_month", MONTHS, ""), ("hotel", None, ""), ("customer_type", None, ""),
              ("distribution_channel", None, ""), ("meal", None, ""), ("is_repeated_guest", None, ""),
              ("prev_cancel_gt0", None, " (từng hủy trước đây)"), ("special_req", [0, 1, 2, 3], " (3 = từ 3 yêu cầu trở lên)")]
    out = ["\n### 4. Tỷ lệ hủy theo nhóm (train)"]
    for col, order, note in tables:
        out += [f"\n**{col}**{note}", md_table(rate_table(tr, col, order))]
    return out


def section_non_refund(d):
    tr, dup = d.train, {k: int((t.deposit_type == "Non Refund").sum()) for k, t in (("raw", d.raw), ("dedup", d.dedup))}
    nr = tr[tr.deposit_type == "Non Refund"]
    comp = {name: {"so_don": len(t), "ty_le_huy": t.is_canceled.mean(), "lead_time_trung_vi": t.lead_time.median(),
                   "ty_le_qua_dai_ly": t.has_agent.mean(), "ty_le_PRT": (t.country == "PRT").mean(),
                   "ty_le_khach_quen": t.is_repeated_guest.mean(), "yeu_cau_dac_biet_tb": t.total_of_special_requests.mean()}
            for name, t in tr.groupby("deposit_type") if name != "Refundable"}
    out = [f"\n### 5. Nhóm Non Refund ({len(nr):,} đơn = {pct(len(nr) / len(tr))} của train)",
           md_table(pd.DataFrame(comp), "{:.3f}")]
    for col, n in [("market_segment", None), ("country", 5), ("customer_type", None)]:
        out += [f"\n**{col} trong Non Refund**" + (f" (top {n})" if n else ""),
                md_table(nr[col].value_counts(normalize=True).head(n or 99).rename("ty_le"), "{:.3f}")]
    return out + [f"\n- Non Refund trước khi bỏ trùng: {dup['raw']:,} dòng -> sau bỏ trùng còn {dup['dedup']:,} "
                  f"({pct(1 - dup['dedup'] / dup['raw'])} là dòng trùng: dấu hiệu đặt theo lô)."]


def section_changeable(d):
    tr = d.train
    bins = {"booking_changes": tr.booking_changes.clip(upper=3),
            "days_in_waiting_list": pd.cut(tr.days_in_waiting_list, [-1, 0, 30, np.inf], labels=["0", "1-30", ">30"]),
            "required_car_parking_spaces": tr.required_car_parking_spaces.clip(upper=1).map({0: "0", 1: ">=1"})}
    out = [f"\n### 6. Cột ghi ở trạng thái cuối của đơn ({', '.join(CHANGEABLE_FEATURES)}), trên train"]
    for c in CHANGEABLE_FEATURES:
        out += [f"\n**{c}**", md_table(rate_table(tr.assign(_b=bins[c]), "_b").rename_axis(c))]
    return out + [
        "- booking_changes > 0 có tỷ lệ hủy thấp hơn hẳn: một phần vì đơn càng tồn tại lâu càng có cơ hội "
        "được sửa -> nghi rò rỉ thời gian; chạy hai bản có/không có và ghi chênh lệch (mục 3.3).",
        "- required_car_parking_spaces >= 1 gần như không bao giờ hủy: dấu hiệu cột được ghi khi khách đã đến "
        "-> bỏ khỏi bản chính, chỉ dùng ở bản _alt."]


# ---------------------------------------------------------------- 7. Bảng theo đêm (train + validation)
def section_nightly(d):
    n, tr = d.night, d.night_train
    lag_cols = [c for c in n.columns if c.startswith("otb_")]
    ratio = d.night_dedup.groupby("hotel").occupied_rooms.mean() / n.groupby("hotel").occupied_rooms.mean()
    corr = {h: g[lag_cols].corrwith(g.occupied_rooms) for h, g in [("Cả hai", n), *n.groupby("hotel")]}
    sums = tr.groupby("hotel")[["occupied_rooms", "otb_7"]].sum()
    show = sums.occupied_rooms / sums.otb_7
    cap = pd.DataFrame({"suc_chua_p99_train": d.capacity, "max_train": tr.groupby("hotel").occupied_rooms.max(),
                        "max_train_val": n.groupby("hotel").occupied_rooms.max()})
    mean_by = lambda col, order: n.groupby(["hotel", col]).occupied_rooms.mean().unstack(0).reindex(order)  # noqa: E731
    return [
        "\n### 7. Bảng theo đêm (từ dữ liệu chưa bỏ trùng; chỉ mô tả train + validation)",
        f"- **{len(n):,}** dòng = 2 khách sạn × {n.night.nunique()} đêm, {n.night.min().date()} đến {n.night.max().date()}: "
        f"train (trước {DU_BAO_PHONG_VAL_START.date()}) {len(tr):,} dòng, validation {len(n) - len(tr):,} dòng. "
        f"Test (từ {DU_BAO_PHONG_TEST_START.date()}) không xem. Chưa bỏ các đêm bất thường.",
        "\n**occupied_rooms theo khách sạn**", md_table(n.groupby("hotel")["occupied_rooms"].describe(), "{:.1f}"),
        "\n**Nếu dựng từ dữ liệu đã bỏ trùng: occupied trung bình chỉ bằng**",
        md_table(ratio.rename("ty_le_so_voi_chua_bo_trung"), "{:.3f}"),
        "\n**Tương quan Pearson otb_k với occupied_rooms**", md_table(pd.DataFrame(corr).T, "{:.3f}"),
        "\n**Tương quan giữa các cột otb (cả hai khách sạn) -> đa cộng tuyến, lý do dùng Ridge/Lasso**",
        md_table(n[lag_cols].corr(), "{:.3f}"),
        f"\n- Tỷ lệ ở thực tế / otb_7 trên train (mốc nghiệp vụ occupied = otb_7 × tỷ lệ): "
        f"**{sums.occupied_rooms.sum() / sums.otb_7.sum():.3f}**; theo khách sạn: "
        + ", ".join(f"{h} {v:.3f}" for h, v in show.items()),
        "\n**occupied_rooms trung bình theo thứ trong tuần**", md_table(mean_by("day_of_week", WEEKDAYS), "{:.1f}"),
        "\n**occupied_rooms trung bình theo tháng**", md_table(mean_by("month", MONTHS), "{:.1f}"),
        f"\n**Khoảng đêm bất thường (occupied < {ANOMALY_RATIO:.0%} trung vị trượt 29 ngày)**",
        md_table(d.anomalies.set_index("hotel"), "{:.1f}") if len(d.anomalies) else "- Không có.",
        "\n**Sức chứa ước tính C (phân vị 99 occupied_rooms trên train)**", md_table(cap, "{:.1f}")]


# ---------------------------------------------------------------- Biểu đồ
def plot_cancellations(d):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(d.canceled.loc[~d.canceled.no_show, "gap"].clip(upper=400), bins=80, color="#4C72B0")
    for v, lab, yy in [(LATE_DAYS, f"Sát ngày ≤ {LATE_DAYS}", 0.92), (EARLY_DAYS, f"Sớm > {EARLY_DAYS}", 0.78)]:
        ax.axvline(v, color="crimson", ls="--")
        ax.text(v + 3, ax.get_ylim()[1] * yy, lab, color="crimson")
    ax.set(title="Số ngày từ lúc hủy đến ngày đến (train; gộp từ 400 ngày)", xlabel="gap (ngày)", ylabel="số đơn")
    save_fig(fig, "booking_cancel_gap_hist.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    d.canceled.cancel_timing.value_counts().reindex(TIMING_CLASSES).plot.bar(
        ax=ax, color=["#55A868", "#DD8452", "#C44E52"], rot=0)
    ax.set(title="3 lớp thời điểm hủy (train)", xlabel="", ylabel="số đơn")
    save_fig(fig, "booking_cancel_timing.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (col, order) in zip(axes.ravel(), [("deposit_type", None), ("market_segment", None),
                                               ("lead_bin", LEAD_LABELS), ("arrival_date_month", MONTHS)]):
        rate_table(d.train, col, order)["ty_le_huy"].plot.bar(ax=ax, color="#4C72B0")
        ax.axhline(d.train.is_canceled.mean(), color="gray", ls="--", lw=1)
        ax.set(title=f"Tỷ lệ hủy theo {col} (train)", xlabel="", ylabel="tỷ lệ hủy", ylim=(0, 1))
        if col == "arrival_date_month":
            ax.set_xticklabels([m[:3] for m in MONTHS])
        ax.tick_params(axis="x", rotation=45)
    save_fig(fig, "booking_cancel_rates.png")


def plot_outliers(d):
    fig, axes = plt.subplots(1, len(IQR_CANDIDATES), figsize=(14, 4))
    for ax, c in zip(axes, IQR_CANDIDATES):
        ax.boxplot(d.train[c], showfliers=True, flierprops={"markersize": 2, "alpha": 0.3})
        ax.axhline(d.iqr.nguong_tren[c], color="crimson", ls="--", lw=1, label="ngưỡng trên IQR")
        ax.set(title=c, xticks=[])
    axes[0].legend(fontsize=8)
    save_fig(fig, "booking_iqr_boxplots.png")


def plot_nightly(d):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, (h, g) in zip(axes, d.night.groupby("hotel")):
        ax.plot(g.night, g.occupied_rooms, lw=0.8, label="occupied_rooms")
        ax.plot(g.night, g.otb_7, lw=0.6, alpha=0.7, label="otb_7")
        ax.axhline(d.capacity[h], color="crimson", ls="--", lw=1, label=f"C = p99 train = {d.capacity[h]:.0f}")
        ax.axvline(DU_BAO_PHONG_VAL_START, color="gray", ls=":", lw=1, label="bắt đầu validation")
        for _, r in d.anomalies[d.anomalies.hotel == h].iterrows():
            ax.axvspan(pd.Timestamp(r.tu), pd.Timestamp(r.den) + pd.Timedelta(days=1), color="orange", alpha=0.3)
        ax.set(title=f"{h} (train + validation)", ylabel="số phòng")
        ax.legend(fontsize=8, loc="lower left")
    save_fig(fig, "booking_nightly_occupied.png")

    fig, ax = plt.subplots(figsize=(5, 5))
    for h, g in d.night.groupby("hotel"):
        ax.scatter(g.otb_7, g.occupied_rooms, s=5, alpha=0.5, label=h)
    lim = d.night[["otb_7", "occupied_rooms"]].max().max()
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set(xlabel="otb_7 (phòng đã đặt trước 7 ngày)", ylabel="occupied_rooms (phòng có khách)",
           title="Đặt trước 7 ngày so với thực tế (train + validation)")
    ax.legend()
    save_fig(fig, "booking_otb7_vs_occupied.png")


SECTIONS = [section_quality, section_labels, section_outliers, section_groups, section_non_refund,
            section_changeable, section_nightly]
PLOTS = [plot_cancellations, plot_outliers, plot_nightly]


def main():
    d = load_data()
    write_section("booking", "\n".join(["## 1. Hotel Booking Demand"] + [line for f in SECTIONS for line in f(d)]))
    for f in PLOTS:
        f(d)


if __name__ == "__main__":
    main()
