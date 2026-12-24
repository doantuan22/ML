"""Ứng dụng desktop hỗ trợ vận hành khách sạn (roadmap mục 9.2), dùng các mô hình chính đã chốt trong models/final.
Chạy: python app/hotel_app.py"""
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ui_common import enable_dpi, fill_tree, make_tree, plain  # noqa: E402

from src import config, runs, tasks  # noqa: E402
from src.clean import normalize_text  # noqa: E402
from src.config import HORIZONS, MAIN_ALGO, MONTHS, ROOT, SENTIMENT_CLASSES, TIMING_CLASSES  # noqa: E402
from src.revenue import forecast_upcoming, score_bookings  # noqa: E402

DEMO = ROOT / "data" / "demo"
PCT, MONEY = "{:.1%}", "{:,.0f}"


def final(task):
    return runs.load_final(task, MAIN_ALGO[task])


def final_meta(task):
    return runs.load_final_meta(task, MAIN_ALGO[task])


def report_paths():
    if tasks.is_smoke():
        return config.MODEL_DIR, config.MODEL_DIR / "figures"
    return config.DOCS_DIR, config.FIG_DIR


class Models:
    def __init__(self):
        from src.interpret import feature_names
        from src.train_pca import theme_names
        self.booking = {t: final(t) for t in ["xac_suat_huy", "thoi_diem_huy", "luat_rui_ro_huy"]}
        self.thresholds = final_meta("xac_suat_huy")["risk_thresholds"]
        self.leaf_actions = final_meta("luat_rui_ro_huy")["leaf_actions"]
        self.du_bao_phong = {k: final(f"du_bao_phong_k{k}") for k in HORIZONS}
        self.du_bao_phong_meta = {k: final_meta(f"du_bao_phong_k{k}") for k in HORIZONS}
        self.review = {t: final(t) for t in ["review_khan", "cam_xuc", "so_sao", "chu_de_phan_nan"]}
        self.urgent_threshold = final_meta("review_khan")["threshold"]
        self.theme_names = theme_names(self.review["chu_de_phan_nan"].named_steps["model"].n_components_)
        luat_chu_de = final("luat_chu_de")
        est = luat_chu_de.named_steps["model"]
        if hasattr(est, "coef_"):      # Logistic: hệ số × độ lệch chuẩn của điểm chủ đề; hệ số âm = không làm tăng P(khẩn) -> 0
            sd = np.sqrt(self.review["chu_de_phan_nan"].named_steps["model"].explained_variance_)
            influence = np.maximum(est.coef_[0] * sd, 0)
            influence = influence / (influence.sum() or 1)
        else:                          # Decision Tree: độ quan trọng đặc trưng
            influence = est.feature_importances_
        self.theme_importance = dict(zip(feature_names(luat_chu_de, "luat_chu_de"), influence))

    def score(self, df):
        return score_bookings(df, self.booking, self.thresholds, self.leaf_actions)


def metric_row(parent, labels):
    row = ttk.Frame(parent, padding=(0, 6))
    row.pack(fill="x")
    out = {}
    for name in labels:
        box = ttk.Frame(row, padding=(0, 0, 28, 0))
        box.pack(side="left")
        ttk.Label(box, text=name, foreground="#555").pack(anchor="w")
        out[name] = ttk.Label(box, text="-", font=("Segoe UI", 15, "bold"))
        out[name].pack(anchor="w")
    return out


class BookingTab(ttk.Frame):
    SHOW = ["hotel", "arrival_date", "total_nights", "adr", "deposit_type", "market_segment", "p_cancel", "p_late",
            "value", "money_at_risk", "risk", "action"]

    def __init__(self, master, models):
        super().__init__(master, padding=8)
        self.models, self.scored, self.future, self.path = models, None, None, None
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Mở CSV đơn sắp đến...", command=self.open_csv).pack(side="left")
        self.file_label = ttk.Label(bar, foreground="#555")
        self.file_label.pack(side="left", padx=8)
        ttk.Button(bar, text="Lưu bảng đơn (CSV)...", command=self.save_csv).pack(side="right")
        ttk.Button(bar, text="Cập nhật", command=self.update_view).pack(side="right", padx=6)
        self.today_var = tk.StringVar()
        ttk.Entry(bar, textvariable=self.today_var, width=12).pack(side="right")
        ttk.Label(bar, text="Hôm nay (YYYY-MM-DD)").pack(side="right", padx=4)
        self.summary = ttk.Label(self, font=("Segoe UI", 10, "bold"), padding=(0, 6))
        self.summary.pack(fill="x")

        pane = ttk.PanedWindow(self, orient="vertical")
        pane.pack(fill="both", expand=True)
        frame, self.tree = make_tree(pane, height=12)
        pane.add(frame, weight=3)
        lower = ttk.Frame(pane)
        ttk.Label(lower, text="30 đêm tới", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(6, 2))
        inner = ttk.PanedWindow(lower, orient="horizontal")
        inner.pack(fill="both", expand=True)
        frame, self.night_tree = make_tree(inner, height=10)
        inner.add(frame, weight=1)
        self.fig = Figure(figsize=(6, 3.6), dpi=90)
        self.canvas = FigureCanvasTkAgg(self.fig, master=inner)
        inner.add(self.canvas.get_tk_widget(), weight=1)
        ttk.Label(lower, foreground="#555", wraplength=1300, justify="left",
                  text="hold_0 = số đơn đang giữ hôm nay; k = mô hình du_bao_phong dùng cho đêm đó; có thể nhận thêm = "
                       "max(0, ⌊C − dự báo − MAE⌋). Đêm cách hôm nay < 7 ngày dùng mô hình k = 7 (xấp xỉ).").pack(
            anchor="w", pady=(4, 0))
        pane.add(lower, weight=2)
        if (DEMO / "upcoming_bookings.csv").exists():
            self.load(DEMO / "upcoming_bookings.csv")

    def open_csv(self):
        path = filedialog.askopenfilename(title="CSV đơn sắp đến (cùng cột với hotel_bookings.csv)",
                                          filetypes=[("CSV", "*.csv")])
        if path:
            self.load(Path(path))

    def load(self, path):
        try:
            self.scored = self.models.score(pd.read_csv(path))
        except Exception as e:
            messagebox.showerror("Không đọc được file", f"{type(e).__name__}: {e}")
            return
        self.path = path
        demo_today = DEMO / "demo_today.txt"
        if path == DEMO / "upcoming_bookings.csv" and demo_today.exists():
            today = demo_today.read_text().strip()
        else:
            today = str((self.scored.arrival_date.min() - pd.Timedelta(days=1)).date())
        self.file_label.config(text=f"Đang dùng: {path}")
        self.today_var.set(today)
        self.update_view()

    def update_view(self):
        if self.scored is None:
            return
        try:
            today = pd.Timestamp(self.today_var.get().strip())
            if pd.isna(today):                     # ô trống -> NaT
                raise ValueError
        except ValueError:
            messagebox.showerror("Ngày sai", "Nhập ngày dạng YYYY-MM-DD")
            return
        self.future = self.scored[self.scored.arrival_date > today]
        self.summary.config(text=f"{len(self.future):,} đơn chưa đến, xếp theo tiền có thể mất (giảm dần). "
                                 f"Tổng tiền có thể mất: {self.future.money_at_risk.sum():,.0f} EUR")
        fill_tree(self.tree, self.future[self.SHOW],
                  {"p_cancel": PCT, "p_late": PCT, "value": MONEY, "money_at_risk": MONEY, "adr": "{:.0f}"},
                  {"hotel": 100, "arrival_date": 95, "total_nights": 80, "adr": 60, "deposit_type": 95,
                   "market_segment": 110, "p_cancel": 70, "p_late": 70, "value": 70, "money_at_risk": 95,
                   "risk": 85, "action": 300})
        f = forecast_upcoming(self.scored, today, self.models.du_bao_phong, self.models.du_bao_phong_meta)
        cols = ["hotel", "night", "h", "k", "hold_0", "exp_cancel", "forecast", "capacity", "free_rooms", "mae",
                "can_accept"]
        fill_tree(self.night_tree, f[cols], {"forecast": "{:.0f}", "free_rooms": "{:.0f}", "exp_cancel": "{:.1f}",
                                             "mae": "{:.1f}", "hold_0": "{:.0f}", "capacity": "{:.0f}"},
                  {"hotel": 95, "night": 90, "h": 40, "k": 40, "hold_0": 60, "exp_cancel": 75, "forecast": 65,
                   "capacity": 65, "free_rooms": 75, "mae": 50, "can_accept": 85})
        self.fig.clear()
        groups = list(f.groupby("hotel"))
        for i, (h, g) in enumerate(groups):
            ax = self.fig.add_subplot(len(groups), 1, i + 1)
            ax.plot(g.night, g.hold_0, label="đang giữ")
            ax.plot(g.night, g.forecast, label="dự báo")
            ax.plot(g.night, g.capacity, "k--", lw=0.8, label="sức chứa C")
            ax.set_title(h, fontsize=9)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7, loc="lower right")
        self.fig.autofmt_xdate()
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def save_csv(self):
        if self.future is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="bang_dieu_phoi.csv",
                                            filetypes=[("CSV", "*.csv")])
        if path:
            self.future[self.SHOW].to_csv(path, index=False)


class OneBookingTab(ttk.Frame):
    FIELDS = [
        ("hotel", "Khách sạn", ["City Hotel", "Resort Hotel"], "City Hotel"),
        ("lead_time", "lead_time (ngày)", int, 60),
        ("adr", "adr (EUR/đêm)", float, 100.0),
        ("arrival_date_month", "Tháng đến", MONTHS, "August"),
        ("stays_in_weekend_nights", "Đêm cuối tuần", int, 1),
        ("stays_in_week_nights", "Đêm trong tuần", int, 2),
        ("adults", "Người lớn", int, 2),
        ("children", "Trẻ em", int, 0),
        ("deposit_type", "Đặt cọc", ["No Deposit", "Non Refund", "Refundable"], "No Deposit"),
        ("market_segment", "market_segment", ["Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate",
                                              "Complementary", "Aviation"], "Online TA"),
        ("distribution_channel", "distribution_channel", ["TA/TO", "Direct", "Corporate", "GDS"], "TA/TO"),
        ("customer_type", "customer_type", ["Transient", "Transient-Party", "Contract", "Group"], "Transient"),
        ("country", "country (mã ISO 3)", str, "PRT"),
        ("total_of_special_requests", "Yêu cầu đặc biệt", int, 0),
        ("meal", "Bữa ăn", ["BB", "HB", "FB", "SC", "Undefined"], "BB"),
        ("reserved_room_type", "Loại phòng đặt", list("ABCDEFGHL"), "A"),
        ("company", "Đặt qua công ty", ["Không", "Có"], "Không"),
        ("previous_cancellations", "Số lần hủy trước", int, 0),
    ]
    FIXED = {"babies": 0, "previous_bookings_not_canceled": 0, "is_repeated_guest": 0, "booking_changes": 0,
             "days_in_waiting_list": 0, "required_car_parking_spaces": 0, "agent": 9.0, "arrival_date_year": 2017,
             "arrival_date_day_of_month": 15}

    def __init__(self, master, models):
        super().__init__(master, padding=12)
        self.models, self.vars = models, {}
        form = ttk.LabelFrame(self, text="Thông tin đơn", padding=10)
        form.pack(fill="x")
        for i, (key, label, kind, default) in enumerate(self.FIELDS):
            r, c = i // 4, (i % 4) * 2
            ttk.Label(form, text=label).grid(row=r, column=c, sticky="e", padx=(12, 4), pady=3)
            var = tk.StringVar(value=str(default))
            if isinstance(kind, list):
                ttk.Combobox(form, textvariable=var, values=kind, state="readonly", width=16).grid(row=r, column=c + 1,
                                                                                                   sticky="w")
            else:
                ttk.Entry(form, textvariable=var, width=18).grid(row=r, column=c + 1, sticky="w")
            self.vars[key] = (var, kind)
        ttk.Button(self, text="Dự đoán", command=self.predict).pack(anchor="w", pady=10)
        self.out = metric_row(self, ["P(hủy)", "P(hủy sát ngày)", "Tiền có thể mất", "Mức rủi ro"])
        self.timing = ttk.Label(self, foreground="#555")
        self.timing.pack(anchor="w")
        self.action = ttk.Label(self, font=("Segoe UI", 11, "bold"), padding=(0, 8))
        self.action.pack(anchor="w")
        self.predict()

    def predict(self):
        try:
            one = {k: (kind(v.get()) if kind in (int, float) else v.get()) for k, (v, kind) in self.vars.items()}
        except ValueError as e:
            messagebox.showerror("Giá trị sai", str(e))
            return
        one["company"] = 1.0 if one["company"] == "Có" else np.nan
        r = self.models.score(pd.DataFrame([{**one, **self.FIXED}])).iloc[0]
        self.out["P(hủy)"].config(text=f"{r.p_cancel:.1%}")
        self.out["P(hủy sát ngày)"].config(text=f"{r.p_late:.1%}")
        self.out["Tiền có thể mất"].config(text=f"{r.money_at_risk:,.0f} EUR")
        self.out["Mức rủi ro"].config(text=r.risk)
        self.timing.config(text="Nếu hủy: " + ", ".join(f"{c} {r[f'p_{c}_given_cancel']:.1%}" for c in TIMING_CLASSES))
        self.action.config(text=f"Hành động gợi ý (luat_rui_ro_huy): {r.action}")


class ReviewTab(ttk.Frame):
    def __init__(self, master, models):
        super().__init__(master, padding=8)
        self.models, self.urgent = models, None
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Mở CSV lô review (cột Review)...", command=self.open_csv).pack(side="left")
        self.file_label = ttk.Label(bar, foreground="#555")
        self.file_label.pack(side="left", padx=8)
        self.out = metric_row(self, SENTIMENT_CLASSES + ["Cần phản hồi gấp"])
        self.caption = ttk.Label(self, font=("Segoe UI", 10, "bold"))
        self.caption.pack(anchor="w", pady=(4, 2))
        pane = ttk.PanedWindow(self, orient="vertical")
        pane.pack(fill="both", expand=True)
        frame, self.urgent_tree = make_tree(pane, height=12)
        self.urgent_tree.bind("<Double-1>", self.show_review)
        pane.add(frame, weight=3)
        lower = ttk.Frame(pane)
        ttk.Label(lower, font=("Segoe UI", 10, "bold"),
                  text="Chủ đề phàn nàn (review Tiêu cực, chủ đề có điểm PCA lớn nhất; "
                       "xếp theo số review × mức ảnh hưởng luat_chu_de)").pack(anchor="w", pady=(6, 2))
        frame, self.theme_tree = make_tree(lower, height=8)
        frame.pack(fill="both", expand=True)
        pane.add(lower, weight=2)
        if (DEMO / "reviews_batch.csv").exists():
            self.load(DEMO / "reviews_batch.csv")

    def open_csv(self):
        path = filedialog.askopenfilename(title="CSV lô review", filetypes=[("CSV", "*.csv")])
        if path:
            self.load(Path(path))

    def load(self, path):
        try:
            rv = pd.read_csv(path)
            text = normalize_text(rv["Review"])
        except Exception as e:
            messagebox.showerror("Không đọc được file", f"{type(e).__name__}: {e}")
            return
        m = self.models
        p_urg = m.review["review_khan"].predict_proba(text)[:, 1]
        sent = m.review["cam_xuc"].predict(text)
        rv = rv.assign(p_khan=p_urg, khan=p_urg >= m.urgent_threshold, cam_xuc=sent,
                       sao_uoc_tinh=m.review["so_sao"].predict(text))
        self.file_label.config(text=f"Đang dùng: {path} ({len(rv)} review)")
        share = pd.Series(sent).value_counts(normalize=True).reindex(SENTIMENT_CLASSES).fillna(0)
        for k in SENTIMENT_CLASSES:
            self.out[k].config(text=f"{share[k]:.1%}")
        self.out["Cần phản hồi gấp"].config(text=f"{int(rv.khan.sum())} / {len(rv)}")
        self.caption.config(text=f"Danh sách cần phản hồi gấp (P(khẩn) ≥ {m.urgent_threshold:.3g}, ngưỡng cho "
                                 "recall ≥ 90% trên validation). Nhấp đúp để xem cả review.")
        self.urgent = rv[rv.khan].sort_values("p_khan", ascending=False)[["Review", "p_khan", "sao_uoc_tinh", "cam_xuc"]]
        fill_tree(self.urgent_tree, self.urgent, {"p_khan": PCT, "sao_uoc_tinh": "{:.2f}"},
                  {"Review": 900, "p_khan": 70, "sao_uoc_tinh": 90, "cam_xuc": 90})
        neg = text[np.asarray(sent) == "Tieu_cuc"]
        if len(neg):
            z = m.review["chu_de_phan_nan"].transform(neg)
            top = pd.Series(np.asarray(m.theme_names)[z.argmax(1)]).value_counts()
            themes = pd.DataFrame({"so_review": top, "muc_anh_huong_luat_chu_de": pd.Series(m.theme_importance)}).fillna(0)
            themes["diem_uu_tien"] = themes.so_review * themes.muc_anh_huong_luat_chu_de
            themes = themes.sort_values("diem_uu_tien", ascending=False).rename_axis("chu_de").reset_index()
            fill_tree(self.theme_tree, themes, {"so_review": "{:.0f}"},
                      {"chu_de": 200, "so_review": 90, "muc_anh_huong_luat_chu_de": 130, "diem_uu_tien": 110})

    def show_review(self, event):
        sel = self.urgent_tree.selection()
        if sel and self.urgent is not None:
            messagebox.showinfo("Review", self.urgent.iloc[int(sel[0])].Review)


class OneReviewTab(ttk.Frame):
    def __init__(self, master, models):
        super().__init__(master, padding=12)
        self.models = models
        ttk.Label(self, text="Một review (tiếng Anh)").pack(anchor="w")
        self.text = tk.Text(self, height=6, wrap="word", font=("Segoe UI", 10))
        self.text.insert("1.0", "the room was dirty and the staff was rude, we did n't sleep because of the noise")
        self.text.pack(fill="x")
        ttk.Button(self, text="Phân tích", command=self.analyze).pack(anchor="w", pady=8)
        self.out = metric_row(self, ["Cảm xúc", "P(khẩn)", "Số sao ước tính"])
        self.probs = ttk.Label(self, foreground="#555")
        self.probs.pack(anchor="w")
        ttk.Label(self, text="Từ đóng góp mạnh nhất vào số sao (Lasso: hệ số × TF-IDF)").pack(anchor="w", pady=(10, 2))
        frame, self.tree = make_tree(self, height=10)
        frame.pack(fill="both", expand=True)
        self.analyze()

    def analyze(self):
        raw = self.text.get("1.0", "end").strip()
        if not raw:
            return
        m, t = self.models.review, normalize_text(pd.Series([raw]))
        if m["cam_xuc"].named_steps["vec"].transform(t).nnz == 0:    # không từ nào có trong từ điển -> dự đoán vô nghĩa
            for label in self.out.values():
                label.config(text="-")
            self.probs.config(text="Không nhận ra từ nào trong review này (mô hình chỉ học tiếng Anh), nên không dự đoán.")
            self.tree.delete(*self.tree.get_children())
            return
        p6 = pd.Series(m["cam_xuc"].predict_proba(t)[0], index=m["cam_xuc"].classes_)
        self.out["Cảm xúc"].config(text=p6.idxmax())
        self.out["P(khẩn)"].config(text=f"{m['review_khan'].predict_proba(t)[0, 1]:.1%}")
        self.out["Số sao ước tính"].config(text=f"{m['so_sao'].predict(t)[0]:.2f}")
        self.probs.config(text="Xác suất cảm xúc: " + ", ".join(f"{c} {p6[c]:.1%}" for c in SENTIMENT_CLASSES))
        las = m["so_sao"]
        x = las.named_steps["vec"].transform(t).toarray()[0]
        contrib = pd.Series(x * las.named_steps["model"].estimator_.coef_,
                            index=las.named_steps["vec"].get_feature_names_out())
        contrib = contrib[contrib != 0].sort_values()
        top = pd.concat([contrib.head(5), contrib.tail(5)]).drop_duplicates()
        fill_tree(self.tree, top.rename("dong_gop").rename_axis("tu").reset_index(), {"dong_gop": "{:+.3f}"},
                  {"tu": 200, "dong_gop": 100})


class ResultsTab(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=8)
        docs, self.fig_dir = report_paths()
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        nb.add(self._models_tab(nb), text="Mô hình đang dùng")
        for name, title in [("results_summary.md", "Kết quả tập test"), ("validation_summary.md", "Validation")]:
            nb.add(self._text_tab(nb, docs / name), text=title)
        nb.add(self._figure_tab(nb), text="Biểu đồ tập test")

    def _models_tab(self, nb):
        frame, tree = make_tree(nb, height=14)
        rows = []
        for t, a in MAIN_ALGO.items():
            meta, metric = final_meta(t), tasks.TASKS[t]["metric"]
            rows.append({"phan": tasks.TASKS[t]["name"], "mo_hinh": a, "chi_so": metric,
                         "validation": (meta.get("val") or {}).get(metric, float("nan")), "run": meta["source_run"]})
        fill_tree(tree, pd.DataFrame(rows), {"validation": "{:.4f}"},
                  {"phan": 260, "mo_hinh": 120, "chi_so": 140, "validation": 90, "run": 280})
        return frame

    def _text_tab(self, nb, path):
        frame = ttk.Frame(nb)
        text = tk.Text(frame, font=("Consolas", 9), wrap="none")
        ys = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        xs = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
        text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        text.pack(fill="both", expand=True)
        text.insert("1.0", plain(path.read_text(encoding="utf-8")) if path.exists()
                    else f"Chưa có {path.name}.")
        return frame

    def _figure_tab(self, nb):
        frame = ttk.Frame(nb)
        self.figs = sorted(self.fig_dir.glob("test_*.png"))
        lb = tk.Listbox(frame, width=32, exportselection=False)
        for fp in self.figs:
            lb.insert("end", fp.name)
        lb.pack(side="left", fill="y")
        lb.bind("<<ListboxSelect>>", lambda e: self.show(lb.curselection()))
        self.image_label = ttk.Label(frame, text="Chưa có biểu đồ (chạy python -m src.test)." if not self.figs else "",
                                     anchor="center")
        self.image_label.pack(side="left", fill="both", expand=True)
        if self.figs:
            lb.selection_set(0)
            self.after(200, lambda: self.show((0,)))
        return frame

    def show(self, sel):
        if not sel:
            return
        from PIL import Image, ImageTk
        img = Image.open(self.figs[sel[0]])
        w, h = max(self.image_label.winfo_width(), 600), max(self.image_label.winfo_height(), 400)
        img.thumbnail((w, h))
        self.photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=self.photo)


class HotelApp(tk.Tk):
    def __init__(self):
        super().__init__()
        demo = "" if (runs.final_dir() / "test_done.json").exists() else "  [mô hình demo, chưa qua tập test]"
        self.title("Hỗ trợ vận hành khách sạn" + demo + (f"  [smoke: {config.MODEL_DIR}]" if tasks.is_smoke() else ""))
        self.geometry("1450x900")
        self.ok = False
        missing = [f"{t}__{a}" for t, a in MAIN_ALGO.items() if not runs.has_final(t, a)]
        if missing:
            self.withdraw()
            messagebox.showerror("Chưa có mô hình", "Chưa chốt mô hình chính: " + ", ".join(missing)
                                 + ".\nHãy train, validate và chốt bằng: python app/train_ui.py")
            self.destroy()
            return
        models = Models()
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        nb.add(BookingTab(nb, models), text="1. Điều phối đơn")
        nb.add(OneBookingTab(nb, models), text="Thử một đơn")
        nb.add(ReviewTab(nb, models), text="2. Chất lượng dịch vụ")
        nb.add(OneReviewTab(nb, models), text="Thử một review")
        nb.add(ResultsTab(nb), text="3. Kết quả mô hình")
        self.ok = True


def main():
    enable_dpi()
    app = HotelApp()
    if app.ok:
        app.mainloop()


if __name__ == "__main__":
    main()
