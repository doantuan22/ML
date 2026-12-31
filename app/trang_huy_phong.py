"""Chức năng 1 - Dự đoán hủy phòng (task 1, 2): kiểm tra một đơn và danh sách đơn sắp đến."""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

from mo_hinh import TIMING, task_rows
from giao_dien import ROW_WARN
from ui_common import Page, ResultTable, card, fill_tree, metric_row, note, table_card

from src.clean import week_number
from src.config import EARLY_DAYS, LATE_DAYS, MONTHS, ROOT, TIMING_CLASSES

DEMO = ROOT / "data" / "demo"
PCT, MONEY, DATE = "{:.1%}", "{:,.0f}", "%d/%m/%Y"

# Tên hiển thị của các mã trong dữ liệu
DEPOSIT = {"No Deposit": "Không đặt cọc", "Non Refund": "Cọc không hoàn lại", "Refundable": "Cọc hoàn lại"}
SEGMENT = {"Online TA": "Đại lý trực tuyến", "Offline TA/TO": "Đại lý truyền thống", "Direct": "Khách đặt trực tiếp",
           "Groups": "Khách đoàn", "Corporate": "Doanh nghiệp", "Complementary": "Miễn phí", "Aviation": "Hàng không"}
CHANNEL = {"TA/TO": "Đại lý / hãng lữ hành", "Direct": "Trực tiếp", "Corporate": "Doanh nghiệp", "GDS": "Hệ thống GDS"}
CUSTOMER = {"Transient": "Khách lẻ", "Transient-Party": "Khách lẻ đi cùng nhóm", "Contract": "Theo hợp đồng",
            "Group": "Khách đoàn"}
MEAL = {"BB": "Bữa sáng", "HB": "Hai bữa", "FB": "Ba bữa", "SC": "Không kèm bữa ăn"}
RISK_TONE = {"Cao": "xau", "Trung bình": "canh_bao", "Thấp": "tot"}
YES_NO = {True: "Có hủy", False: "Không hủy"}


class OneBookingPage(Page):
    TITLE = "Kiểm tra một đơn"
    DESC = "Nhập thông tin một đơn đặt phòng để biết khách có hủy không và nếu hủy thì vào lúc nào."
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

    def __init__(self, master, models):
        super().__init__(master, models)
        self.vars = {}
        form = ttk.Frame(self)
        form.pack(fill="x")
        for g, (title, fields) in enumerate(self.GROUPS):
            outer, box = card(form, title, padding=(14, 6))
            outer.grid(row=0, column=g, sticky="nsew", padx=(0, 12 if g < len(self.GROUPS) - 1 else 0))
            form.columnconfigure(g, weight=1)
            box.columnconfigure(1, weight=1)
            for r, (key, label, kind, default) in enumerate(fields):
                ttk.Label(box, text=label, style="Card.TLabel").grid(row=r, column=0, sticky="w", padx=(0, 12), pady=5)
                var = tk.StringVar(value=kind[default] if isinstance(kind, dict) else str(default))
                if isinstance(kind, dict):
                    w = ttk.Combobox(box, textvariable=var, values=list(kind.values()), state="readonly", width=20)
                else:
                    w = ttk.Entry(box, textvariable=var, width=23)
                    w.bind("<Return>", lambda e: self.predict())
                w.grid(row=r, column=1, sticky="ew", pady=2)
                self.vars[key] = (var, kind, label)
        ttk.Button(self, text="Dự đoán", style="Accent.TButton", command=self.predict).pack(anchor="w", pady=12)
        self.result = ResultTable(self, task_rows("huy_phong"),
                                  [("p_late", "Khả năng hủy sát ngày"), ("money", "Tiền nguy cơ mất"),
                                   ("risk", "Mức rủi ro"), ("action", "Việc nên làm")])
        self.result.pack(fill="x")
        note(self, f"Sớm: hủy trước ngày đến hơn {EARLY_DAYS} ngày. Vừa: trước {LATE_DAYS + 1}–{EARLY_DAYS} ngày. "
                   f"Sát ngày: trong vòng {LATE_DAYS} ngày hoặc không đến. Task 2 trả lời câu hỏi “nếu khách hủy thì hủy lúc nào”.",
             pady=(8, 0))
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
        one["country"] = one["country"] or np.nan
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
        r = self.models.bookings(pd.DataFrame([{**one, **self.FIXED}])).iloc[0]
        show, p_late = self.result.set, r.p_Sat_ngay
        show("xac_suat_huy", YES_NO[bool(r.will_cancel)].upper(), f"xác suất hủy {r.p_cancel:.1%}",
             "xau" if r.will_cancel else "tot")
        show("thoi_diem_huy", f"Nếu hủy: {TIMING[r.timing].lower()}", " / ".join(
            f"{TIMING[c].lower()} {r[f'p_{c}']:.1%}" for c in TIMING_CLASSES))
        show("p_late", f"{r.p_late:.1%}", f"task 1 × task 2 = {r.p_cancel:.1%} × {p_late:.1%}")
        show("money", f"{r.money_at_risk:,.0f} EUR", "khách sạn giữ tiền cọc không hoàn lại" if r.deposit_type == "Non Refund"
             else f"{r.p_late:.1%} × giá trị đơn {r.value:,.0f} EUR")
        show("risk", r.risk, "theo xác suất hủy của task 1", RISK_TONE.get(r.risk, ""))
        show("action", r.action)


class BookingListPage(Page):
    TITLE = "Danh sách đơn sắp đến"
    DESC = "Dự đoán cho cả tệp đơn, đơn có số tiền nguy cơ mất lớn nhất xếp trước, đơn rủi ro cao có nền đỏ nhạt. Tiền tính bằng EUR."
    COLUMNS = {
        "hotel": ("Khách sạn", 85, None), "arrival_date": ("Ngày đến", 80, None), "total_nights": ("Số đêm", 60, None),
        "adr": ("Giá/đêm", 70, MONEY), "deposit_type": ("Đặt cọc", 120, None),
        "market_segment": ("Nguồn khách", 125, None), "value": ("Giá trị đơn", 85, MONEY),
        "will_cancel": ("Task 1: có hủy", 100, None), "p_cancel": ("Xác suất hủy", 90, PCT),
        "timing": ("Task 2: nếu hủy", 105, None), "p_late": ("Hủy sát ngày", 90, PCT),
        "money_at_risk": ("Nguy cơ mất", 90, MONEY), "risk": ("Rủi ro", 75, None),
        "action": ("Việc nên làm", 290, None)}

    def __init__(self, master, models):
        super().__init__(master, models)
        self.scored = self.table = self.path = None
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Mở danh sách đơn...", style="Accent.TButton", command=self.open_csv).pack(side="left")
        self.save_button = ttk.Button(bar, text="Xuất ra CSV...", command=self.save_csv, state="disabled")
        self.save_button.pack(side="left", padx=6)
        ttk.Button(bar, text="Áp dụng", command=self.update_view).pack(side="right")
        self.today_var = tk.StringVar()
        entry = ttk.Entry(bar, textvariable=self.today_var, width=12)
        entry.pack(side="right", padx=6)
        entry.bind("<Return>", lambda e: self.update_view())
        ttk.Label(bar, text="Tính từ ngày (ngày/tháng/năm):").pack(side="right")
        self.out = metric_row(self, ["Số đơn", "Dự đoán có hủy", "Rủi ro cao", "Tổng giá trị đơn", "Tổng tiền nguy cơ mất"])
        self.file_label = note(self, "Chưa có dữ liệu. Bấm “Mở danh sách đơn...” để bắt đầu.", side="bottom", pady=(6, 0))
        frame, self.tree = table_card(self, height=12)
        self.tree.tag_configure("rui_ro_cao", background=ROW_WARN)
        frame.pack(fill="both", expand=True)
        if (DEMO / "upcoming_bookings.csv").exists():
            self.load(DEMO / "upcoming_bookings.csv")

    def open_csv(self):
        path = filedialog.askopenfilename(title="Chọn danh sách đơn sắp đến", filetypes=[("Tệp CSV", "*.csv")])
        if path:
            self.load(Path(path))

    def load(self, path):
        try:
            scored = self.models.bookings(pd.read_csv(path))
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
            deposit_type=future.deposit_type.replace(DEPOSIT), market_segment=future.market_segment.replace(SEGMENT),
            will_cancel=[YES_NO[bool(v)] for v in future.will_cancel], timing=future.timing.map(TIMING))
        self.out["Số đơn"].config(text=f"{len(future):,}")
        self.out["Dự đoán có hủy"].config(text=f"{int(future.will_cancel.sum()):,}")
        self.out["Rủi ro cao"].config(text=f"{int((future.risk == 'Cao').sum()):,}")
        self.out["Tổng giá trị đơn"].config(text=f"{future.value.sum():,.0f} EUR")
        self.out["Tổng tiền nguy cơ mất"].config(text=f"{future.money_at_risk.sum():,.0f} EUR")
        self.file_label.config(text=f"Tệp dữ liệu: {self.path}")
        self.save_button.config(state="normal")
        fill_tree(self.tree, self.table, self.COLUMNS)
        for i in np.flatnonzero(self.table.risk == "Cao"):
            self.tree.item(str(i), tags="rui_ro_cao")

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
