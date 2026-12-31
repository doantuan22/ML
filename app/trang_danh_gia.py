"""Chức năng 2 - Phân tích đánh giá (task 3, 4, 5): kiểm tra một đánh giá và tổng hợp cả tệp."""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

from mo_hinh import SENTIMENT, task_rows
from giao_dien import FONT, TEXT_BORDER
from ui_common import Page, ResultTable, fill_tree, metric_row, note, section, set_text, table_card

from src.config import ROOT, SENTIMENT_CLASSES
from src.danh_gia import has_known_words, star_contributions

DEMO = ROOT / "data" / "demo"
SENTIMENT_TONE = {"Tieu_cuc": "xau", "Trung_lap": "canh_bao", "Tich_cuc": "tot"}
TEXT_STATS = {"ty_le_khen": "[Tỷ lệ từ khen]", "ty_le_che": "[Tỷ lệ từ chê]", "lan_lon_khen_che": "[Vừa khen vừa chê]",
              "can_bang_khen_che": "[Cân bằng khen - chê]", "ty_le_phu_dinh": "[Tỷ lệ từ phủ định]",
              "ty_le_phu_dinh_tu_khen": "[Phủ định từ khen]", "log_so_tu": "[Độ dài đánh giá]"}


class OneReviewPage(Page):
    TITLE = "Kiểm tra một đánh giá"
    DESC = "Nhập một đánh giá bằng tiếng Anh để biết số sao, cảm xúc và có cần phản hồi gấp không."
    COLUMNS = {"tu": ("Từ khóa", 220, None), "dong_gop": ("Ảnh hưởng (sao)", 120, "{:+.2f}"),
               "chieu": ("Tác động", 160, None)}

    def __init__(self, master, models):
        super().__init__(master, models)
        self.text = tk.Text(self, height=5, wrap="word", font=FONT, **TEXT_BORDER, padx=10, pady=8)
        self.text.insert("1.0", "the room was dirty and the staff was rude, we did n't sleep because of the noise")
        self.text.pack(fill="x")
        ttk.Button(self, text="Phân tích", style="Accent.TButton", command=self.analyze).pack(anchor="w", pady=12)
        self.result = ResultTable(self, task_rows("danh_gia"), [("conflict", "Đối chiếu ba kết quả")])
        self.result.pack(fill="x")
        section(self, "Từ khóa và đặc điểm ảnh hưởng nhiều nhất đến số sao (task 3)")
        frame, self.tree = table_card(self, height=5)
        frame.pack(fill="both", expand=True)
        self.analyze()

    def analyze(self):
        raw = self.text.get("1.0", "end").strip()
        if not raw:
            messagebox.showinfo("Chưa có nội dung", "Hãy nhập nội dung đánh giá trước khi phân tích.")
            return
        texts, m = pd.Series([raw]), self.models
        if not has_known_words(texts, m.model["cam_xuc"])[0]:           # không nhận ra từ nào -> dự đoán vô nghĩa
            self.result.clear()
            self.result.set("conflict", "Không phân tích được",
                            "phần mềm không nhận ra từ nào; nội dung cần viết bằng tiếng Anh")
            self.tree.delete(*self.tree.get_children())
            return
        r, show = m.reviews(texts).iloc[0], self.result.set
        show("so_sao", f"{r.stars:.1f} / 5 sao")
        show("cam_xuc", SENTIMENT[r.sentiment], " / ".join(f"{SENTIMENT[c].lower()} {r[f'p_{c}']:.1%}" for c in SENTIMENT_CLASSES),
             SENTIMENT_TONE[r.sentiment])
        show("review_khan", "CÓ" if r.urgent else "KHÔNG",
             f"mức khẩn {r.p_urgent:.1%}, gắn cờ từ {m.meta['review_khan']['threshold']:.1%}",
             "xau" if r.urgent else "tot")
        show("conflict", *(("Mâu thuẫn, cần đọc lại", r.conflict, "canh_bao") if r.conflict else ("Thống nhất", "")))
        contrib = star_contributions(raw, m.model["so_sao"]).rename(TEXT_STATS)
        top = contrib[contrib.abs().sort_values(ascending=False).index[:10]].sort_values()
        table = top.rename("dong_gop").rename_axis("tu").reset_index()
        table["chieu"] = np.where(table.dong_gop < 0, "Kéo số sao xuống", "Đẩy số sao lên")
        fill_tree(self.tree, table, self.COLUMNS)


class ReviewListPage(Page):
    TITLE = "Tổng hợp đánh giá"
    DESC = "Phân tích cả tệp đánh giá, đánh giá cần phản hồi gấp xếp trước. Tệp CSV cần có cột “Review”, nội dung tiếng Anh."
    COLUMNS = {"stars": ("Task 3: số sao", 100, "{:.1f}"), "sentiment": ("Task 4: cảm xúc", 110, None),
               "urgent": ("Task 5: khẩn", 90, None), "p_urgent": ("Mức khẩn", 75, "{:.1%}"),
               "conflict": ("Đối chiếu", 100, None), "Review": ("Nội dung", 700, None)}

    def __init__(self, master, models):
        super().__init__(master, models)
        self.result = None
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Mở tệp đánh giá...", style="Accent.TButton", command=self.open_csv).pack(side="left")
        self.only_urgent = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Chỉ hiện đánh giá cần phản hồi gấp", variable=self.only_urgent,
                        command=self.update_view).pack(side="left", padx=12)
        self.out = metric_row(self, ["Số đánh giá", "Số sao trung bình", *SENTIMENT.values(), "Cần phản hồi gấp", "Mâu thuẫn"])
        self.file_label = note(self, "Chưa có dữ liệu. Bấm “Mở tệp đánh giá...” để bắt đầu.", side="bottom", pady=(6, 0))
        pane = ttk.PanedWindow(self, orient="vertical")
        pane.pack(fill="both", expand=True)
        frame, self.tree = table_card(pane, height=12)
        self.tree.bind("<<TreeviewSelect>>", self.show_review)
        pane.add(frame, weight=3)
        detail = ttk.Frame(pane)
        section(detail, "Nội dung đánh giá đang chọn")
        self.detail = tk.Text(detail, height=8, width=50, wrap="word", font=FONT, state="disabled",
                              **TEXT_BORDER, padx=10, pady=8)
        ys = ttk.Scrollbar(detail, orient="vertical", command=self.detail.yview)
        self.detail.configure(yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        self.detail.pack(fill="both", expand=True)
        pane.add(detail, weight=2)
        if (DEMO / "reviews_batch.csv").exists():
            self.load(DEMO / "reviews_batch.csv")

    def open_csv(self):
        path = filedialog.askopenfilename(title="Chọn tệp đánh giá", filetypes=[("Tệp CSV", "*.csv")])
        if path:
            self.load(Path(path))

    def load(self, path):
        try:
            result = self.models.reviews(pd.read_csv(path)["Review"].fillna("").astype(str))
        except Exception as e:
            messagebox.showerror("Không mở được tệp đánh giá",
                                 f"Tệp “{path.name}” không đúng định dạng. Tệp CSV cần có cột “Review” chứa nội dung "
                                 f"đánh giá.\n\nChi tiết: {type(e).__name__}: {e}")
            return
        self.result = result.sort_values("p_urgent", ascending=False).reset_index(drop=True)
        self.file_label.config(text=f"Tệp dữ liệu: {path}")
        self.out["Số đánh giá"].config(text=f"{len(result):,}")
        self.out["Số sao trung bình"].config(text=f"{result.stars.mean():.2f}")
        for code in SENTIMENT_CLASSES:
            self.out[SENTIMENT[code]].config(text=f"{(result.sentiment == code).mean():.1%}")
        self.out["Cần phản hồi gấp"].config(text=f"{int(result.urgent.sum()):,}")
        self.out["Mâu thuẫn"].config(text=f"{int((result.conflict != '').sum()):,}")
        self.update_view()

    def update_view(self):
        if self.result is None:
            return
        self.shown = self.result[self.result.urgent] if self.only_urgent.get() else self.result
        fill_tree(self.tree, self.shown.assign(
            sentiment=self.shown.sentiment.map(SENTIMENT), urgent=np.where(self.shown.urgent, "Có", "Không"),
            conflict=np.where(self.shown.conflict != "", "Mâu thuẫn", "")), self.COLUMNS)
        set_text(self.detail, "")
        if len(self.shown):
            self.tree.selection_set("0")

    def show_review(self, event):
        sel = self.tree.selection()
        if sel:
            r = self.shown.iloc[int(sel[0])]
            set_text(self.detail, (f"[Mâu thuẫn: {r.conflict}]\n\n" if r.conflict else "") + r.Review)
