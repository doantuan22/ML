"""Ứng dụng hỗ trợ vận hành khách sạn (roadmap mục 9.2), dùng các mô hình đã chốt trong models/final.
Chạy: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import runs  # noqa: E402
from src.clean import normalize_text  # noqa: E402
from src.config import DOCS_DIR, FIG_DIR, HORIZONS, MAIN_ALGO, MONTHS, ROOT, SENTIMENT_CLASSES  # noqa: E402
from src.revenue import forecast_upcoming, score_bookings  # noqa: E402

DEMO = ROOT / "data" / "demo"
st.set_page_config(page_title="Hỗ trợ vận hành khách sạn", layout="wide")


def final(task):
    return runs.load_final(task, MAIN_ALGO[task])


def final_meta(task):
    return runs.load_final_meta(task, MAIN_ALGO[task])


@st.cache_resource
def booking_models():
    tasks4 = {k: f"M4_k{k}" for k in HORIZONS}
    return ({"m1": final("M1"), "m2": final("M2"), "m3": final("M3")},
            final_meta("M1")["risk_thresholds"], final_meta("M3")["leaf_actions"],
            {k: final_meta(t) for k, t in tasks4.items()}, {k: final(t) for k, t in tasks4.items()})


@st.cache_resource
def review_models():
    from src.interpret import feature_names
    from src.train_pca import theme_names
    m8, m9 = final("M8"), final("M9")
    imp = dict(zip(feature_names(m9, "M9"), m9.named_steps["model"].feature_importances_))
    return ({t: final(t) for t in ["M5", "M6", "M7"]} | {"M8": m8}, final_meta("M5")["threshold"],
            theme_names(m8.named_steps["model"].n_components_), imp)


missing = [f"{t}__{a}" for t, a in MAIN_ALGO.items() if not runs.has_final(t, a)]
if missing:
    st.error("Chưa chốt mô hình chính: " + ", ".join(missing) + ". Hãy train, validate và chốt bằng app/train_ui.py.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["1. Điều phối đơn", "2. Chất lượng dịch vụ", "3. So sánh thuật toán"])

# ======================================================================== Tab 1
with tab1:
    models, thr, leaf_actions, meta, m4 = booking_models()
    st.subheader("Bảng điều phối đơn sắp đến")
    up = st.file_uploader("CSV đơn sắp đến (cùng cột với hotel_bookings.csv, nên gồm cả khách đang ở)", type="csv")
    if up is not None:
        df = pd.read_csv(up)
    elif (DEMO / "upcoming_bookings.csv").exists():
        df = pd.read_csv(DEMO / "upcoming_bookings.csv")
        st.caption("Đang dùng file demo data/demo/upcoming_bookings.csv")
    else:
        df = None

    with st.expander("Thử một đơn"):
        c1, c2, c3, c4 = st.columns(4)
        one = {
            "hotel": c1.selectbox("Khách sạn", ["City Hotel", "Resort Hotel"]),
            "lead_time": c1.number_input("lead_time (ngày)", 0, 800, 60),
            "adr": c1.number_input("adr (EUR/đêm)", 0.0, 1000.0, 100.0),
            "stays_in_weekend_nights": c2.number_input("Đêm cuối tuần", 0, 20, 1),
            "stays_in_week_nights": c2.number_input("Đêm trong tuần", 0, 50, 2),
            "adults": c2.number_input("Người lớn", 1, 10, 2),
            "children": c3.number_input("Trẻ em", 0, 10, 0), "babies": 0,
            "deposit_type": c3.selectbox("Đặt cọc", ["No Deposit", "Non Refund", "Refundable"]),
            "market_segment": c3.selectbox("market_segment", ["Online TA", "Offline TA/TO", "Direct", "Groups",
                                                              "Corporate", "Complementary", "Aviation"]),
            "distribution_channel": c4.selectbox("distribution_channel", ["TA/TO", "Direct", "Corporate", "GDS"]),
            "customer_type": c4.selectbox("customer_type", ["Transient", "Transient-Party", "Contract", "Group"]),
            "country": c4.text_input("country (mã ISO 3)", "PRT"),
            "arrival_date_month": c1.selectbox("Tháng đến", MONTHS, index=7),
            "total_of_special_requests": c2.number_input("Yêu cầu đặc biệt", 0, 5, 0),
            "required_car_parking_spaces": c3.number_input("Chỗ đỗ xe", 0, 3, 0),
            "previous_cancellations": c4.number_input("Số lần hủy trước", 0, 30, 0),
            "previous_bookings_not_canceled": 0, "is_repeated_guest": 0, "booking_changes": 0,
            "days_in_waiting_list": 0, "agent": 9.0, "company": np.nan,
            "arrival_date_year": 2017, "arrival_date_day_of_month": 15, "meal": "BB", "reserved_room_type": "A",
        }
        r1 = score_bookings(pd.DataFrame([one]), models, thr, leaf_actions).iloc[0]
        cols = st.columns(5)
        cols[0].metric("P(hủy)", f"{r1.p_cancel:.1%}")
        cols[1].metric("P(sát ngày)", f"{r1.p_late:.1%}")
        cols[2].metric("Tiền có thể mất", f"{r1.money_at_risk:,.0f} EUR")
        cols[3].metric("Mức rủi ro", r1.risk)
        cols[4].write(f"**Hành động:** {r1.action}")

    if df is not None:
        scored = score_bookings(df, models, thr, leaf_actions)
        demo_today = (DEMO / "demo_today.txt").read_text().strip() if up is None and (DEMO / "demo_today.txt").exists() \
            else str((scored.arrival_date.min() - pd.Timedelta(days=1)).date())
        today = pd.Timestamp(st.date_input("Hôm nay", pd.Timestamp(demo_today)))
        future = scored[scored.arrival_date > today]
        st.markdown(f"**{len(future):,} đơn chưa đến**, xếp theo tiền có thể mất (giảm dần). "
                    f"Tổng tiền có thể mất: **{future.money_at_risk.sum():,.0f} EUR**")
        show = ["hotel", "arrival_date", "total_nights", "adr", "deposit_type", "market_segment", "p_cancel",
                "p_late", "value", "money_at_risk", "risk", "action"]
        st.dataframe(future[show].style.format({"p_cancel": "{:.1%}", "p_late": "{:.1%}", "value": "{:,.0f}",
                                                "money_at_risk": "{:,.0f}", "adr": "{:.0f}"}),
                     width="stretch", height=380)
        st.download_button("Tải bảng đơn (CSV)", future[show].to_csv(index=False), "bang_dieu_phoi.csv")

        st.subheader("30 đêm tới")
        f = forecast_upcoming(scored, today, m4, meta)
        for h, g in f.groupby("hotel"):
            st.markdown(f"**{h}** (sức chứa ước tính C = {meta[min(meta)]['capacity'][h]:.0f} phòng)")
            st.line_chart(g.set_index("night")[["hold_0", "forecast", "capacity"]])
        st.dataframe(f[["hotel", "night", "h", "k", "hold_0", "exp_cancel", "forecast", "capacity", "free_rooms",
                        "mae", "can_accept"]].style.format({"forecast": "{:.0f}", "free_rooms": "{:.0f}",
                                                            "exp_cancel": "{:.1f}", "mae": "{:.1f}"}),
                     width="stretch", height=300)
        st.caption("hold_0 = số đơn đang giữ hôm nay; k = mô hình M4 dùng cho đêm đó; "
                   "có thể nhận thêm = max(0, ⌊C − dự báo − MAE⌋). Đêm cách hôm nay < 7 ngày dùng mô hình k = 7 (xấp xỉ).")

# ======================================================================== Tab 2
with tab2:
    rm, urgent_thr, names, imp = review_models()
    st.subheader("Theo dõi chất lượng dịch vụ")
    upr = st.file_uploader("CSV lô review (cột Review)", type="csv", key="rev")
    if upr is not None:
        rv = pd.read_csv(upr)
    elif (DEMO / "reviews_batch.csv").exists():
        rv = pd.read_csv(DEMO / "reviews_batch.csv")
        st.caption("Đang dùng file demo data/demo/reviews_batch.csv")
    else:
        rv = None
    if rv is not None:
        text = normalize_text(rv["Review"])
        p_urg = rm["M5"].predict_proba(text)[:, 1]
        sent = rm["M6"].predict(text)
        stars = rm["M7"].predict(text)
        rv = rv.assign(p_khan=p_urg, khan=p_urg >= urgent_thr, cam_xuc=sent, sao_uoc_tinh=stars)
        c = st.columns(4)
        share = pd.Series(sent).value_counts(normalize=True).reindex(SENTIMENT_CLASSES).fillna(0)
        for col, k in zip(c, SENTIMENT_CLASSES):
            col.metric(k, f"{share[k]:.1%}")
        c[3].metric("Cần phản hồi gấp", f"{int(rv.khan.sum())} / {len(rv)}")
        st.markdown(f"**Danh sách cần phản hồi gấp** (P(khẩn) ≥ {urgent_thr:.3g}, ngưỡng cho recall ≥ 90% trên validation)")
        st.dataframe(rv[rv.khan].sort_values("p_khan", ascending=False)[["Review", "p_khan", "sao_uoc_tinh"]],
                     width="stretch", height=300)
        neg = text[np.asarray(sent) == "Tieu_cuc"]
        if len(neg):
            z = rm["M8"].transform(neg)
            top_theme = pd.Series(np.asarray(names)[z.argmax(1)]).value_counts()
            themes = pd.DataFrame({"so_review": top_theme, "muc_anh_huong_M9": pd.Series(imp)}).fillna(0)
            themes["diem_uu_tien"] = themes.so_review * themes.muc_anh_huong_M9
            st.markdown("**Chủ đề phàn nàn** (review Tiêu cực, chủ đề có điểm PCA lớn nhất; xếp theo số review × mức ảnh hưởng)")
            st.dataframe(themes.sort_values("diem_uu_tien", ascending=False), width="stretch")

    st.markdown("---")
    one = st.text_area("Một review", "the room was dirty and the staff was rude, we did n't sleep because of the noise")
    if one.strip():
        t = normalize_text(pd.Series([one]))
        mnb = rm["M6"]
        p6 = pd.Series(mnb.predict_proba(t)[0], index=mnb.classes_)
        c = st.columns(3)
        c[0].metric("Cảm xúc", p6.idxmax(), f"{p6.max():.1%}")
        c[1].metric("P(khẩn)", f"{rm['M5'].predict_proba(t)[0, 1]:.1%}")
        c[2].metric("Số sao ước tính", f"{rm['M7'].predict(t)[0]:.2f}")
        las = rm["M7"]
        x = las.named_steps["vec"].transform(t).toarray()[0]
        contrib = pd.Series(x * las.named_steps["model"].estimator_.coef_,
                            index=las.named_steps["vec"].get_feature_names_out())
        contrib = contrib[contrib != 0].sort_values()
        st.write("Từ đóng góp mạnh nhất vào số sao (Lasso: hệ số × TF-IDF):")
        st.dataframe(pd.concat([contrib.head(5), contrib.tail(5)]).rename("dong_gop").to_frame())

# ======================================================================== Tab 3
with tab3:
    st.subheader("So sánh thuật toán")
    val = DOCS_DIR / "validation_summary.md"
    if val.exists():
        with st.expander("docs/validation_summary.md (mọi run trên tập validation)"):
            st.markdown(val.read_text(encoding="utf-8"))
    figs = sorted(FIG_DIR.glob("test_*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, fp in zip(cols, figs[i:i + 2]):
            col.image(str(fp), caption=fp.name)
    res = DOCS_DIR / "results_summary.md"
    if res.exists():
        with st.expander("docs/results_summary.md (kết quả tập test, gồm luật của hai cây)", expanded=True):
            st.markdown(res.read_text(encoding="utf-8"))
