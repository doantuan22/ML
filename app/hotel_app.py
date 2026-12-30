"""Ứng dụng khách sạn: 2 chức năng, 5 task. Người dùng nhập một mẫu và nhận kết quả của mọi task thuộc chức năng đó.

    Dự đoán hủy phòng   (trang_huy_phong.py)  task 1 có hủy không, task 2 thời điểm hủy
    Phân tích đánh giá  (trang_danh_gia.py)   task 3 số sao, task 4 cảm xúc, task 5 cần phản hồi gấp

Chạy: python app/hotel_app.py"""
import sys
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont
from tkinter import messagebox, ttk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mo_hinh import Models, missing_models  # noqa: E402
from trang_danh_gia import OneReviewPage, ReviewListPage  # noqa: E402
from trang_huy_phong import BookingListPage, OneBookingPage  # noqa: E402
from trang_mo_hinh import ModelPage  # noqa: E402
from ui_common import GREY, enable_dpi  # noqa: E402

from src import tasks  # noqa: E402

MENU = [("Dự đoán hủy phòng", [OneBookingPage, BookingListPage]),
        ("Phân tích đánh giá", [OneReviewPage, ReviewListPage]),
        ("Hệ thống", [ModelPage])]
NAV = "#e6e6e6"


class HotelApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hỗ trợ khách sạn: dự đoán hủy phòng và phân tích đánh giá")
        self.geometry("1480x840")
        self.minsize(1200, 700)
        ttk.Style(self).configure("Treeview", rowheight=tkfont.nametofont("TkDefaultFont").metrics("linespace") + 8)
        models = Models()
        nav = tk.Frame(self, background=NAV, width=210)
        nav.pack(side="left", fill="y")
        nav.pack_propagate(False)
        content = ttk.Frame(self)
        content.pack(side="left", fill="both", expand=True)
        content.rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=1)
        self.pages, self.current = [], tk.IntVar(value=0)
        for group, classes in MENU:
            tk.Label(nav, text=group, background=NAV, foreground=GREY, anchor="w", padx=14).pack(fill="x", pady=(14, 2))
            for cls in classes:
                page = cls(content, models)
                page.grid(row=0, column=0, sticky="nsew")
                tk.Radiobutton(nav, text=page.TITLE, variable=self.current, value=len(self.pages),
                               command=self.show_page, indicatoron=False, anchor="w", padx=22, pady=6, borderwidth=0,
                               relief="flat", offrelief="flat", background=NAV, activebackground="#d6d6d6",
                               selectcolor="#ffffff", font=("Segoe UI", 10)).pack(fill="x")
                self.pages.append(page)
        self.show_page()

    def show_page(self):
        for i, page in enumerate(self.pages):        # ẩn hẳn trang khác để phím Tab không nhảy sang
            page.grid() if i == self.current.get() else page.grid_remove()


def main():
    enable_dpi()
    missing = missing_models()
    if missing:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Chưa có mô hình dự đoán", "Còn thiếu mô hình cho các task:\n\n"
                             + "\n".join(f"  •  {tasks.TASKS[t]['name']}" for t in missing)
                             + "\n\nHãy huấn luyện và chốt trong giao diện huấn luyện (python app/train_ui.py).")
        root.destroy()
        return
    HotelApp().mainloop()


if __name__ == "__main__":
    main()
