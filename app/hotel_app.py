"""Ứng dụng desktop hỗ trợ vận hành khách sạn (roadmap mục 9.2), dùng các mô hình chính đã chốt trong models/final.
Chạy: python app/hotel_app.py"""
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.dates import DateFormatter, DayLocator
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ui_common import enable_dpi, fill_tree, make_tree, plain  # noqa: E402

from src import config, runs, tasks  # noqa: E402
from src.clean import normalize_text  # noqa: E402
from src.clean import week_number  # noqa: E402
from src.config import (EARLY_DAYS, HORIZONS, LATE_DAYS, MAIN_ALGO, MONTHS, ROOT,  # noqa: E402
                        SENTIMENT_CLASSES)
from src.revenue import forecast_upcoming, score_bookings  # noqa: E402

DEMO = ROOT / "data" / "demo"
PCT, MONEY = "{:.1%}", "{:,.0f}"
DATE = "%d/%m/%Y"
GREY = "#555"
BOLD = ("Segoe UI", 10, "bold")
TEXT_BORDER = {"relief": "flat", "highlightthickness": 1, "highlightbackground": "#b5b5b5", "highlightcolor": "#7a7a7a"}

# ---------------------------------------------------------------- Tên hiển thị của các mã trong dữ liệu
DEPOSIT = {"No Deposit": "Không đặt cọc", "Non Refund": "Cọc không hoàn lại", "Refundable": "Cọc hoàn lại"}
SEGMENT = {"Online TA": "Đại lý trực tuyến", "Offline TA/TO": "Đại lý truyền thống", "Direct": "Khách đặt trực tiếp",
           "Groups": "Khách đoàn", "Corporate": "Doanh nghiệp", "Complementary": "Miễn phí", "Aviation": "Hàng không"}
CHANNEL = {"TA/TO": "Đại lý / hãng lữ hành", "Direct": "Trực tiếp", "Corporate": "Doanh nghiệp", "GDS": "Hệ thống GDS"}
CUSTOMER = {"Transient": "Khách lẻ", "Transient-Party": "Khách lẻ đi cùng nhóm", "Contract": "Theo hợp đồng",
            "Group": "Khách đoàn"}
MEAL = {"BB": "Bữa sáng", "HB": "Hai bữa", "FB": "Ba bữa", "SC": "Không kèm bữa ăn"}
SENTIMENT = {"Tieu_cuc": "Tiêu cực", "Trung_lap": "Trung lập", "Tich_cuc": "Tích cực"}
ALGO = {"decision_tree": "Cây quyết định", "random_forest": "Rừng ngẫu nhiên",
        "ridge": "Hồi quy Ridge", "lasso": "Hồi quy Lasso",
        "logistic": "Hồi quy Logistic", "softmax": "Hồi quy Softmax", "pca": "PCA"}
TEXT_STATS = {"ty_le_khen": "[Tỷ lệ từ khen]", "ty_le_che": "[Tỷ lệ từ chê]", "lan_lon_khen_che": "[Vừa khen vừa chê]",
              "can_bang_khen_che": "[Cân bằng khen - chê]", "ty_le_phu_dinh": "[Tỷ lệ từ phủ định]",
              "ty_le_phu_dinh_tu_khen": "[Phủ định từ khen]", "log_so_tu": "[Độ dài đánh giá]"}
METRIC = {"f1": "F1", "f1_macro": "F1 trung bình các lớp", "mae": "Sai số tuyệt đối trung bình (MAE)",
          "pr_auc": "PR-AUC", "explained_variance": "Tỷ lệ phương sai giữ lại"}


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
        self.theme_words = self._theme_words()
        luat_chu_de = final("luat_chu_de")
        est = luat_chu_de.named_steps["model"]
        if hasattr(est, "coef_"):      # Logistic: hệ số × độ lệch chuẩn của điểm chủ đề; hệ số âm = không làm tăng P(khẩn) -> 0
            sd = np.sqrt(self.review["chu_de_phan_nan"].named_steps["model"].explained_variance_)
            influence = np.maximum(est.coef_[0] * sd, 0)
            influence = influence / (influence.sum() or 1)
        else:                          # Decision Tree: độ quan trọng đặc trưng
            influence = est.feature_importances_
        self.theme_importance = dict(zip(feature_names(luat_chu_de, "luat_chu_de"), influence))

    def _theme_words(self, n=6):
        """Các từ có trọng số lớn nhất ở đầu dương của mỗi chủ đề."""
        steps = self.review["chu_de_phan_nan"].named_steps
        words = steps["tfidf"].get_feature_names_out()
        comps = steps["model"].components_ * steps["sign"].s_[:, None]
        return {name: ", ".join(words[c.argsort()[::-1][:n]]) for name, c in zip(self.theme_names, comps)}

    def score(self, df):
        return score_bookings(df, self.booking, self.thresholds, self.leaf_actions)


def metric_row(parent, labels):
    """Hàng chỉ số: nhãn nhỏ ở trên, giá trị ở dưới."""
    row = ttk.Frame(parent, padding=(0, 8))
    row.pack(fill="x")
    out = {}
    for name in labels:
        box = ttk.Frame(row, padding=(0, 0, 36, 0))
        box.pack(side="left")
        ttk.Label(box, text=name, foreground=GREY).pack(anchor="w")
        out[name] = ttk.Label(box, text="–", font=("Segoe UI", 14, "bold"))
        out[name].pack(anchor="w")
    return out


def section(parent, text):
    ttk.Label(parent, text=text, font=BOLD).pack(anchor="w", pady=(6, 4))


def note(parent, text="", **pack):
    label = ttk.Label(parent, text=text, foreground=GREY, justify="left")
    label.pack(anchor="w", fill="x", **pack)
    label.bind("<Configure>", lambda e: label.config(wraplength=max(e.width - 8, 200)))
    return label


def set_text(widget, content):
    widget.config(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", content)
    widget.config(state="disabled")


class Page(ttk.Frame):
    """Khung chung của mỗi màn hình: tiêu đề, dòng mô tả, nội dung."""
    TITLE = DESC = ""

    def __init__(self, master, app):
        super().__init__(master, padding=(16, 12))
        self.app, self.models = app, app.models
        ttk.Label(self, text=self.TITLE, font=("Segoe UI", 14, "bold")).pack(anchor="w")
        note(self, self.DESC, pady=(0, 10))


class BookingPage(Page):
    TITLE = "Đơn sắp đến"
    DESC = "Các đơn đặt phòng chưa nhận phòng, đơn có số tiền nguy cơ mất lớn nhất xếp trước. Tiền tính bằng EUR."
    COLUMNS = {
        "hotel": ("Khách sạn", 85, None), "arrival_date": ("Ngày đến", 80, None), "total_nights": ("Số đêm", 60, None),
        "adr": ("Giá/đêm", 70, MONEY), "deposit_type": ("Đặt cọc", 120, None),
        "market_segment": ("Nguồn khách", 125, None), "value": ("Giá trị đơn", 85, MONEY),
        "p_cancel": ("Khả năng hủy", 95, PCT), "p_late": ("Hủy sát ngày", 90, PCT),
        "money_at_risk": ("Nguy cơ mất", 90, MONEY), "risk": ("Mức rủi ro", 75, None),
        "action": ("Việc nên làm", 275, None)}

    def __init__(self, master, app, forecast_page):
        super().__init__(master, app)
        self.forecast_page, self.scored, self.table, self.path = forecast_page, None, None, None
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Mở danh sách đơn...", command=self.open_csv).pack(side="left")
        self.save_button = ttk.Button(bar, text="Xuất ra CSV...", command=self.save_csv, state="disabled")
        self.save_button.pack(side="left", padx=6)
        ttk.Button(bar, text="Áp dụng", command=self.update_view).pack(side="right")
        self.today_var = tk.StringVar()
        entry = ttk.Entry(bar, textvariable=self.today_var, width=12)
        entry.pack(side="right", padx=6)
        entry.bind("<Return>", lambda e: self.update_view())
        ttk.Label(bar, text="Tính từ ngày (ngày/tháng/năm):").pack(side="right")
        self.out = metric_row(self, ["Số đơn", "Đơn rủi ro cao", "Tổng giá trị đơn", "Tổng tiền nguy cơ mất"])
        self.file_label = note(self, "Chưa có dữ liệu. Bấm “Mở danh sách đơn...” để bắt đầu.", side="bottom", pady=(6, 0))
        frame, self.tree = make_tree(self, height=12)
        frame.pack(fill="both", expand=True)
        if (DEMO / "upcoming_bookings.csv").exists():
            self.load(DEMO / "upcoming_bookings.csv")

    def open_csv(self):
        path = filedialog.askopenfilename(title="Chọn danh sách đơn sắp đến", filetypes=[("Tệp CSV", "*.csv")])
        if path:
            self.load(Path(path))

    def load(self, path):
        try:
            scored = self.models.score(pd.read_csv(path))
        except Exception as e:
            messagebox.showerror("Không mở được danh sách đơn",
                                 f"Tệp “{path.name}” không đúng định dạng. Tệp CSV cần có đủ các cột như dữ liệu "
                                 f"đặt phòng hotel_bookings.csv.\n\nChi tiết: {type(e).__name__}: {e}")
            return
        self.scored, self.path = scored, path
        demo_today = DEMO / "demo_today.txt"
        if path == DEMO / "upcoming_bookings.csv" and demo_today.exists():
            today = pd.Timestamp(demo_today.read_text().strip())
        else:
            today = scored.arrival_date.min() - pd.Timedelta(days=1)
        self.today_var.set(today.strftime(DATE))
        self.update_view()

    def update_view(self):
        if self.scored is None:
            return
        try:
            today = pd.to_datetime(self.today_var.get().strip(), format=DATE)
            if pd.isna(today):                     # ô trống -> NaT
                raise ValueError
        except ValueError:
            messagebox.showerror("Ngày không hợp lệ", "Nhập ngày theo dạng ngày/tháng/năm, ví dụ 31/07/2017.")
            return
        future = self.scored[self.scored.arrival_date > today]
        self.table = future[list(self.COLUMNS)].assign(
            deposit_type=future.deposit_type.replace(DEPOSIT), market_segment=future.market_segment.replace(SEGMENT))
        self.out["Số đơn"].config(text=f"{len(future):,}")
        self.out["Đơn rủi ro cao"].config(text=f"{int((future.risk == 'Cao').sum()):,}")
        self.out["Tổng giá trị đơn"].config(text=f"{future.value.sum():,.0f} EUR")
        self.out["Tổng tiền nguy cơ mất"].config(text=f"{future.money_at_risk.sum():,.0f} EUR")
        self.file_label.config(text=f"Tệp dữ liệu: {self.path}")
        self.save_button.config(state="normal")
        fill_tree(self.tree, self.table, self.COLUMNS)
        self.forecast_page.show(self.scored, today)

    def save_csv(self):
        path = filedialog.asksaveasfilename(title="Xuất danh sách đơn", defaultextension=".csv",
                                            initialfile="don_sap_den.csv", filetypes=[("Tệp CSV", "*.csv")])
        if not path:
            return
        out = self.table.rename(columns={c: title + (" (EUR)" if fmt == MONEY else "")
                                         for c, (title, _, fmt) in self.COLUMNS.items()})
        try:
            out.to_csv(path, index=False, encoding="utf-8-sig")      # có BOM để Excel hiện đúng tiếng Việt
        except OSError as e:
            messagebox.showerror("Không lưu được tệp", f"Hãy đóng tệp nếu đang mở ở chương trình khác.\n\nChi tiết: {e}")
            return
        messagebox.showinfo("Đã xuất danh sách", f"Đã lưu {len(out):,} đơn vào:\n{path}")


class ForecastPage(Page):
    TITLE = "Dự báo phòng"
    DESC = "Số phòng có khách dự kiến trong 30 đêm tới và số đơn còn có thể nhận thêm."
    COLUMNS = {
        "hotel": ("Khách sạn", 85, None), "night": ("Đêm", 80, None), "hold_0": ("Đang giữ", 70, "{:.0f}"),
        "exp_cancel": ("Dự kiến hủy", 85, "{:.0f}"), "forecast": ("Dự báo", 65, "{:.0f}"),
        "capacity": ("Sức chứa", 70, "{:.0f}"), "free_rooms": ("Còn trống", 75, "{:.0f}"),
        "margin": ("Trừ hao", 75, "{:.0f}"), "can_accept": ("Nhận thêm được", 110, None)}

    def __init__(self, master, app):
        super().__init__(master, app)
        self.source = ttk.Label(self, font=BOLD, text="Chưa có dữ liệu. Hãy mở danh sách đơn ở mục “Đơn sắp đến”.")
        self.source.pack(anchor="w", pady=(0, 6))
        note(self, "Đang giữ: số đơn hiện có cho đêm đó. Dự báo: số phòng có khách. Còn trống = sức chứa − dự báo; số âm nghĩa là dự báo vượt sức "
                   "chứa. Nhận thêm được = còn trống − trừ hao. Trừ hao là số phòng đủ bù cho khoảng 90% số đêm "
                   "mà dự báo thấp hơn thực tế, để tránh nhận quá số phòng. "
                   "Dự báo cho 6 đêm đầu tiên là gần đúng.", side="bottom", pady=(6, 0))
        pane = ttk.PanedWindow(self, orient="horizontal")
        pane.pack(fill="both", expand=True)
        frame, self.tree = make_tree(pane, height=10)
        pane.add(frame, weight=3)
        self.fig = Figure(figsize=(4.6, 4), dpi=90)
        self.canvas = FigureCanvasTkAgg(self.fig, master=pane)
        pane.add(self.canvas.get_tk_widget(), weight=2)

    def show(self, scored, today):
        f = forecast_upcoming(scored, today, self.models.du_bao_phong, self.models.du_bao_phong_meta)
        self.source.config(text=f"Từ {f.night.min():{DATE}} đến {f.night.max():{DATE}}")
        fill_tree(self.tree, f, self.COLUMNS)
        self.fig.clear()
        groups = list(f.groupby("hotel"))
        for i, (h, g) in enumerate(groups):
            ax = self.fig.add_subplot(len(groups), 1, i + 1)
            ax.plot(g.night, g.hold_0, label="Đang giữ")
            ax.plot(g.night, g.forecast, label="Dự báo có khách")
            ax.plot(g.night, g.capacity, "k--", lw=0.8, label="Sức chứa")
            ax.set_title(h, fontsize=9, loc="left")
            ax.set_ylabel("Số phòng", fontsize=8)
            ax.xaxis.set_major_locator(DayLocator(interval=5))
            ax.xaxis.set_major_formatter(DateFormatter("%d/%m"))
            ax.tick_params(labelsize=8)
        if groups:
            self.fig.legend(*ax.get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=3, frameon=False)
        self.fig.tight_layout(rect=(0, 0.06, 1, 1))
        self.canvas.draw_idle()


class OneBookingPage(Page):
    TITLE = "Kiểm tra một đơn"
    DESC = "Nhập thông tin đơn đặt phòng để ước tính khả năng khách hủy và việc nên làm."
    # (cột dữ liệu, nhãn, kiểu, mặc định); kiểu là dict {mã: tên hiển thị} thì hiện ô chọn
    GROUPS = [
        ("Kỳ lưu trú", [
            ("hotel", "Khách sạn", {h: h for h in ["City Hotel", "Resort Hotel"]}, "City Hotel"),
            ("arrival_date_day_of_month", "Ngày đến", int, 15),
            ("arrival_date_month", "Tháng đến", {m: f"Tháng {i}" for i, m in enumerate(MONTHS, 1)}, "August"),
            ("arrival_date_year", "Năm đến", int, 2017),
            ("stays_in_week_nights", "Số đêm trong tuần", int, 2),
            ("stays_in_weekend_nights", "Số đêm cuối tuần", int, 1),
            ("reserved_room_type", "Loại phòng", {c: c for c in "ABCDEFGHL"}, "A"),
            ("meal", "Bữa ăn", MEAL, "BB")]),
        ("Khách", [
            ("adults", "Người lớn", int, 2),
            ("children", "Trẻ em", int, 0),
            ("country", "Quốc gia (mã 3 chữ cái)", str, "PRT"),
            ("customer_type", "Loại khách", CUSTOMER, "Transient"),
            ("previous_cancellations", "Số lần từng hủy", int, 0),
            ("total_of_special_requests", "Số yêu cầu đặc biệt", int, 0)]),
        ("Đặt phòng", [
            ("lead_time", "Đặt trước (ngày)", int, 60),
            ("adr", "Giá mỗi đêm (EUR)", float, 100),
            ("deposit_type", "Đặt cọc", DEPOSIT, "No Deposit"),
            ("market_segment", "Nguồn khách", SEGMENT, "Online TA"),
            ("distribution_channel", "Kênh đặt", CHANNEL, "TA/TO"),
            ("agent", "Mã đại lý (trống = không có)", str, "9"),
            ("company", "Đặt qua công ty", {"": "Không", "1": "Có"}, "")]),
    ]
    FIXED = {"babies": 0, "previous_bookings_not_canceled": 0, "is_repeated_guest": 0, "booking_changes": 0,
             "days_in_waiting_list": 0, "required_car_parking_spaces": 0}

    def __init__(self, master, app):
        super().__init__(master, app)
        self.vars = {}
        form = ttk.Frame(self)
        form.pack(anchor="w")
        for g, (title, fields) in enumerate(self.GROUPS):
            box = ttk.LabelFrame(form, text=title, padding=(12, 8))
            box.grid(row=0, column=g, sticky="nsew", padx=(0, 12))
            for r, (key, label, kind, default) in enumerate(fields):
                ttk.Label(box, text=label).grid(row=r, column=0, sticky="w", padx=(0, 10), pady=4)
                var = tk.StringVar(value=kind[default] if isinstance(kind, dict) else str(default))
                if isinstance(kind, dict):
                    w = ttk.Combobox(box, textvariable=var, values=list(kind.values()), state="readonly", width=20)
                else:
                    w = ttk.Entry(box, textvariable=var, width=23)
                    w.bind("<Return>", lambda e: self.predict())
                w.grid(row=r, column=1, sticky="ew")
                self.vars[key] = (var, kind, label)
        ttk.Button(self, text="Kiểm tra", command=self.predict).pack(anchor="w", pady=12)
        result = ttk.LabelFrame(self, text="Kết quả", padding=(12, 6))
        result.pack(fill="x")
        self.out = metric_row(result, ["Mức rủi ro", "Khả năng hủy", "Hủy sát ngày", "Tiền nguy cơ mất"])
        self.action = ttk.Label(result, font=BOLD)
        self.action.pack(anchor="w", pady=(0, 6))
        self.timing = note(result)
        self.predict()

    def read_form(self):
        one = {}
        for key, (var, kind, label) in self.vars.items():
            text = var.get().strip()
            if isinstance(kind, dict):
                one[key] = next(code for code, name in kind.items() if name == text)
            elif kind is str:
                one[key] = text.upper()
            else:
                try:
                    one[key] = kind(text.replace(",", ".") if kind is float else text)
                except ValueError:
                    raise ValueError(f"“{label}” phải là {'số nguyên' if kind is int else 'số'}.") from None
                if not 0 <= one[key] < float("inf"):
                    raise ValueError(f"“{label}” phải là số không âm.")
        one["company"] = 1.0 if one["company"] else np.nan
        if one["agent"] and not one["agent"].isdigit():
            raise ValueError("“Mã đại lý” phải là số nguyên, hoặc để trống nếu khách không đặt qua đại lý.")
        one["agent"] = float(one["agent"]) if one["agent"] else np.nan
        try:
            arrival = pd.Timestamp(one["arrival_date_year"], MONTHS.index(one["arrival_date_month"]) + 1,
                                   one["arrival_date_day_of_month"])
        except ValueError:
            raise ValueError("Ngày đến không tồn tại, hãy kiểm tra lại ngày, tháng, năm.") from None
        one["arrival_date_week_number"] = week_number(arrival)
        return one

    def predict(self):
        try:
            one = self.read_form()
        except ValueError as e:
            messagebox.showerror("Thông tin chưa hợp lệ", str(e))
            return
        r = self.models.score(pd.DataFrame([{**one, **self.FIXED}])).iloc[0]
        self.out["Mức rủi ro"].config(text=r.risk)
        self.out["Khả năng hủy"].config(text=f"{r.p_cancel:.1%}")
        self.out["Hủy sát ngày"].config(text=f"{r.p_late:.1%}")
        self.out["Tiền nguy cơ mất"].config(text=f"{r.money_at_risk:,.0f} EUR")
        self.action.config(text=f"Việc nên làm: {r.action}")
        self.timing.config(text=f"Nếu khách hủy, thời điểm hủy có thể là: trước hơn {EARLY_DAYS} ngày "
                                f"({r.p_Som_given_cancel:.1%}); trước {LATE_DAYS + 1}–{EARLY_DAYS} ngày "
                                f"({r.p_Vua_given_cancel:.1%}); trong vòng {LATE_DAYS} ngày hoặc không đến "
                                f"({r.p_Sat_ngay_given_cancel:.1%}).")


class ReviewPage(Page):
    TITLE = "Tổng hợp đánh giá"
    DESC = "Phân loại đánh giá của khách, lọc ra những đánh giá cần phản hồi gấp và các chủ đề bị phàn nàn."
    URGENT = {"p_khan": ("Mức khẩn", 75, PCT), "sao": ("Số sao ước tính", 105, "{:.1f}"),
              "cam_xuc": ("Cảm xúc", 80, None), "Review": ("Nội dung", 700, None)}
    THEMES = {"chu_de": ("Chủ đề", 90, None), "so_review": ("Số đánh giá", 85, "{:.0f}"),
              "anh_huong": ("Mức ảnh hưởng", 100, "{:.0%}"), "tu_khoa": ("Từ khóa chính", 320, None)}

    def __init__(self, master, app):
        super().__init__(master, app)
        self.urgent = None
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Mở tệp đánh giá...", command=self.open_csv).pack(side="left")
        ttk.Label(bar, text="Tệp CSV có cột “Review”, nội dung tiếng Anh", foreground=GREY).pack(side="left", padx=8)
        self.out = metric_row(self, ["Số đánh giá", *SENTIMENT.values(), "Cần phản hồi gấp"])
        self.file_label = note(self, "Chưa có dữ liệu. Bấm “Mở tệp đánh giá...” để bắt đầu.", side="bottom", pady=(6, 0))
        pane = ttk.PanedWindow(self, orient="vertical")
        pane.pack(fill="both", expand=True)
        upper = ttk.Frame(pane)
        section(upper, "Đánh giá cần phản hồi gấp")
        frame, self.urgent_tree = make_tree(upper, height=9)
        frame.pack(fill="both", expand=True)
        self.urgent_tree.bind("<<TreeviewSelect>>", self.show_review)
        pane.add(upper, weight=3)
        lower = ttk.PanedWindow(pane, orient="horizontal")
        pane.add(lower, weight=2)
        detail = ttk.Frame(lower, padding=(0, 0, 8, 0))
        section(detail, "Nội dung đánh giá đang chọn")
        self.detail = tk.Text(detail, height=8, width=50, wrap="word", font=("Segoe UI", 9), state="disabled",
                              **TEXT_BORDER, padx=6, pady=4)
        ys = ttk.Scrollbar(detail, orient="vertical", command=self.detail.yview)
        self.detail.configure(yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        self.detail.pack(fill="both", expand=True)
        lower.add(detail, weight=1)
        themes = ttk.Frame(lower)
        section(themes, "Chủ đề phàn nàn (nên xử lý trước xếp trên)")
        frame, self.theme_tree = make_tree(themes, height=8)
        frame.pack(fill="both", expand=True)
        lower.add(themes, weight=1)
        if (DEMO / "reviews_batch.csv").exists():
            self.load(DEMO / "reviews_batch.csv")

    def open_csv(self):
        path = filedialog.askopenfilename(title="Chọn tệp đánh giá", filetypes=[("Tệp CSV", "*.csv")])
        if path:
            self.load(Path(path))

    def load(self, path):
        try:
            rv = pd.read_csv(path)
            text = normalize_text(rv["Review"])
        except Exception as e:
            messagebox.showerror("Không mở được tệp đánh giá",
                                 f"Tệp “{path.name}” không đúng định dạng. Tệp CSV cần có cột “Review” chứa nội dung "
                                 f"đánh giá.\n\nChi tiết: {type(e).__name__}: {e}")
            return
        m = self.models
        p_urg = m.review["review_khan"].predict_proba(text)[:, 1]
        sent = np.asarray(m.review["cam_xuc"].predict(text))
        rv = rv.assign(p_khan=p_urg, cam_xuc=pd.Series(sent, index=rv.index).map(SENTIMENT),
                       sao=m.review["so_sao"].predict(text))
        self.urgent = rv[p_urg >= m.urgent_threshold].sort_values("p_khan", ascending=False)
        self.file_label.config(text=f"Tệp dữ liệu: {path}")
        self.out["Số đánh giá"].config(text=f"{len(rv):,}")
        for code in SENTIMENT_CLASSES:
            self.out[SENTIMENT[code]].config(text=f"{(sent == code).mean():.1%}")
        self.out["Cần phản hồi gấp"].config(text=f"{len(self.urgent):,}")
        fill_tree(self.urgent_tree, self.urgent, self.URGENT)
        set_text(self.detail, "")
        if len(self.urgent):
            self.urgent_tree.selection_set("0")
        self.show_themes(text[sent == "Tieu_cuc"])

    def show_themes(self, negative):
        """Mỗi đánh giá tiêu cực thuộc chủ đề có điểm PCA lớn nhất; xếp theo số đánh giá × mức ảnh hưởng (luat_chu_de)."""
        self.theme_tree.delete(*self.theme_tree.get_children())
        if not len(negative):
            return
        m = self.models
        z = m.review["chu_de_phan_nan"].transform(negative)
        count = pd.Series(np.asarray(m.theme_names)[z.argmax(1)]).value_counts()
        t = pd.DataFrame({"so_review": count, "anh_huong": pd.Series(m.theme_importance)}).fillna(0)
        t = t.assign(uu_tien=t.so_review * t.anh_huong, tu_khoa=t.index.map(m.theme_words),
                     chu_de=t.index.str.replace(r"^PC(\d+)$", r"Chủ đề \1", regex=True))   # chưa đặt tên ở config.THEME_NAMES
        fill_tree(self.theme_tree, t.sort_values(["uu_tien", "so_review"], ascending=False), self.THEMES)

    def show_review(self, event):
        sel = self.urgent_tree.selection()
        if sel:
            set_text(self.detail, self.urgent.iloc[int(sel[0])].Review)


class OneReviewPage(Page):
    TITLE = "Kiểm tra một đánh giá"
    DESC = "Nhập nội dung một đánh giá bằng tiếng Anh để xem cảm xúc, mức khẩn và số sao ước tính."
    COLUMNS = {"tu": ("Từ khóa", 220, None), "dong_gop": ("Ảnh hưởng (sao)", 120, "{:+.2f}"),
               "chieu": ("Tác động", 160, None)}

    def __init__(self, master, app):
        super().__init__(master, app)
        self.text = tk.Text(self, height=6, wrap="word", font=("Segoe UI", 10), **TEXT_BORDER,
                            padx=6, pady=4)
        self.text.insert("1.0", "the room was dirty and the staff was rude, we did n't sleep because of the noise")
        self.text.pack(fill="x")
        ttk.Button(self, text="Phân tích", command=self.analyze).pack(anchor="w", pady=10)
        self.result = ttk.LabelFrame(self, text="Kết quả", padding=(12, 6))
        self.result.pack(fill="both", expand=True)
        self.out = metric_row(self.result, ["Cảm xúc", "Mức khẩn", "Số sao ước tính"])
        self.probs = note(self.result)
        section(self.result, "Từ khóa và đặc điểm ảnh hưởng nhiều nhất đến số sao")
        frame, self.tree = make_tree(self.result, height=10)
        frame.pack(fill="both", expand=True)
        self.analyze()

    def analyze(self):
        raw = self.text.get("1.0", "end").strip()
        if not raw:
            messagebox.showinfo("Chưa có nội dung", "Hãy nhập nội dung đánh giá trước khi phân tích.")
            return
        m, t = self.models.review, normalize_text(pd.Series([raw]))
        vec = m["cam_xuc"].named_steps["vec"]
        if getattr(vec, "tfidf_", vec).transform(t).nnz == 0:    # không từ nào có trong từ điển -> dự đoán vô nghĩa
            for label in self.out.values():
                label.config(text="–")
            self.probs.config(text="Không phân tích được: phần mềm không nhận ra từ nào. Nội dung cần viết bằng tiếng Anh.")
            self.tree.delete(*self.tree.get_children())
            return
        p6 = pd.Series(m["cam_xuc"].predict_proba(t)[0], index=m["cam_xuc"].classes_)
        self.out["Cảm xúc"].config(text=SENTIMENT[p6.idxmax()])
        self.out["Mức khẩn"].config(text=f"{m['review_khan'].predict_proba(t)[0, 1]:.1%}")
        self.out["Số sao ước tính"].config(text=f"{m['so_sao'].predict(t)[0]:.1f} / 5")
        self.probs.config(text="Khả năng từng loại cảm xúc: "
                               + ", ".join(f"{SENTIMENT[c].lower()} {p6[c]:.1%}" for c in SENTIMENT_CLASSES))
        las = m["so_sao"]
        x = las.named_steps["vec"].transform(t).toarray()[0]
        contrib = pd.Series(x * las.named_steps["model"].estimator_.coef_,     # hệ số Lasso × TF-IDF
                            index=las.named_steps["vec"].get_feature_names_out()).rename(TEXT_STATS)
        contrib = contrib[contrib != 0]
        top = contrib[contrib.abs().sort_values(ascending=False).index[:10]].sort_values()
        table = top.rename("dong_gop").rename_axis("tu").reset_index()
        table["chieu"] = np.where(table.dong_gop < 0, "Kéo số sao xuống", "Đẩy số sao lên")
        fill_tree(self.tree, table, self.COLUMNS)


class ModelPage(Page):
    TITLE = "Thông tin mô hình"
    DESC = "Các mô hình dự đoán phần mềm đang dùng và kết quả đánh giá của chúng."
    COLUMNS = {"phan": ("Chức năng", 270, None), "mo_hinh": ("Thuật toán", 140, None),
               "chi_so": ("Chỉ số đánh giá", 230, None), "validation": ("Kết quả kiểm định", 120, "{:.4f}"),
               "run": ("Mã phiên bản", 280, None)}

    def __init__(self, master, app):
        super().__init__(master, app)
        docs, self.fig_dir = report_paths()
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        nb.add(self._models_tab(nb), text="Mô hình đang dùng")
        nb.add(self._text_tab(nb, docs / "validation_summary.md"), text="Kết quả kiểm định (validation)")
        nb.add(self._text_tab(nb, docs / "results_summary.md"), text="Kết quả kiểm tra cuối (test)")
        nb.add(self._figure_tab(nb), text="Biểu đồ kiểm tra cuối")

    def _models_tab(self, nb):
        frame, tree = make_tree(nb, height=14)
        rows = []
        for t, a in MAIN_ALGO.items():
            meta, metric = final_meta(t), tasks.TASKS[t]["metric"]
            rows.append({"phan": tasks.TASKS[t]["name"], "mo_hinh": ALGO.get(a, a), "chi_so": METRIC.get(metric, metric),
                         "validation": (meta.get("val") or {}).get(metric, float("nan")), "run": meta["source_run"]})
        fill_tree(tree, pd.DataFrame(rows), self.COLUMNS)
        return frame

    def _text_tab(self, nb, path):
        frame = ttk.Frame(nb)
        if not path.exists():
            ttk.Label(frame, text="Chưa có kết quả đánh giá.", foreground=GREY).pack(expand=True)
            return frame
        text = tk.Text(frame, font=("Consolas", 9), wrap="none", padx=8, pady=6)
        ys = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        xs = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
        text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        text.pack(fill="both", expand=True)
        set_text(text, plain(path.read_text(encoding="utf-8")))
        return frame

    def _figure_tab(self, nb):
        frame = ttk.Frame(nb)
        self.figs = sorted(self.fig_dir.glob("test_*.png"))
        if not self.figs:
            ttk.Label(frame, text="Chưa có biểu đồ.", foreground=GREY).pack(expand=True)
            return frame
        lb = tk.Listbox(frame, width=40, exportselection=False)
        for fp in self.figs:
            lb.insert("end", fp.stem.removeprefix("test_"))
        lb.pack(side="left", fill="y")
        lb.bind("<<ListboxSelect>>", lambda e: self.show_figure(lb.curselection()))
        self.image_label = ttk.Label(frame, anchor="center")
        self.image_label.pack(side="left", fill="both", expand=True)
        lb.selection_set(0)
        self.image_label.bind("<Map>", lambda e: self.after_idle(self.show_figure, lb.curselection()))
        return frame

    def show_figure(self, sel):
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
        self.title("Hỗ trợ vận hành khách sạn" + (" - Chế độ chạy thử" if tasks.is_smoke() else ""))
        self.ok = False
        missing = [t for t, a in MAIN_ALGO.items() if not runs.has_final(t, a)]
        if missing:
            self.withdraw()
            messagebox.showerror("Chưa có mô hình dự đoán",
                                 "Phần mềm chưa dùng được vì còn thiếu mô hình cho các chức năng:\n\n"
                                 + "\n".join(f"  •  {tasks.TASKS[t]['name']}" for t in missing)
                                 + "\n\nHãy huấn luyện và chốt các mô hình này trong giao diện huấn luyện "
                                   "(python app/train_ui.py), rồi mở lại phần mềm.")
            self.destroy()
            return
        self.geometry("1480x840")
        self.minsize(1200, 700)
        style = ttk.Style(self)
        style.configure("Treeview", rowheight=tkfont.nametofont("TkDefaultFont").metrics("linespace") + 8)
        self.models = Models()

        if not (runs.final_dir() / "test_done.json").exists():
            ttk.Label(self, padding=(12, 4), foreground=GREY,
                      text="Các mô hình chưa qua bước kiểm tra cuối, kết quả chỉ nên dùng để tham khảo.").pack(
                side="bottom", fill="x")
            ttk.Separator(self).pack(side="bottom", fill="x")
        self.nav = tk.Frame(self, background="#e6e6e6", width=200)
        self.nav.pack(side="left", fill="y")
        self.nav.pack_propagate(False)
        content = ttk.Frame(self)
        content.pack(side="left", fill="both", expand=True)
        content.rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=1)

        forecast = ForecastPage(content, self)
        menu = [("Đặt phòng", [BookingPage(content, self, forecast), forecast, OneBookingPage(content, self)]),
                ("Đánh giá của khách", [ReviewPage(content, self), OneReviewPage(content, self)]),
                ("Hệ thống", [ModelPage(content, self)])]
        self.pages, self.current = [], tk.IntVar(value=0)
        for group, pages in menu:
            tk.Label(self.nav, text=group, background="#e6e6e6", foreground=GREY, anchor="w", padx=14).pack(
                fill="x", pady=(14, 2))
            for page in pages:
                page.grid(row=0, column=0, sticky="nsew")
                tk.Radiobutton(self.nav, text=page.TITLE, variable=self.current, value=len(self.pages),
                               command=self.show_page, indicatoron=False, anchor="w", padx=22, pady=6, borderwidth=0,
                               relief="flat", offrelief="flat", background="#e6e6e6", activebackground="#d6d6d6",
                               selectcolor="#ffffff", font=("Segoe UI", 10)).pack(fill="x")
                self.pages.append(page)
        self.show_page()
        self.ok = True

    def show_page(self):
        for i, page in enumerate(self.pages):        # ẩn hẳn trang khác để phím Tab không nhảy sang
            page.grid() if i == self.current.get() else page.grid_remove()


def main():
    enable_dpi()
    app = HotelApp()
    if app.ok:
        app.mainloop()


if __name__ == "__main__":
    main()
