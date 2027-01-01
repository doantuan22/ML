import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import giao_dien as gd
from mo_hinh import Models, missing_models
from trang_danh_gia import OneReviewPage, ReviewListPage
from trang_huy_phong import BookingListPage, OneBookingPage
from trang_mo_hinh import ModelPage
from ui_common import enable_dpi

from src import tasks

MENU = [("Dự đoán hủy phòng", [OneBookingPage, BookingListPage]),
        ("Phân tích đánh giá", [OneReviewPage, ReviewListPage]),
        ("Hệ thống", [ModelPage])]


class NavItem(tk.Frame):

    def __init__(self, master, text, variable, value, command):
        super().__init__(master, background=gd.NAV)
        self.variable, self.value = variable, value
        self.mark = tk.Frame(self, background=gd.NAV, width=4)
        self.mark.pack(side="left", fill="y")
        self.button = tk.Radiobutton(
            self, text=text, variable=variable, value=value, command=command, indicatoron=False, anchor="w", padx=16,
            pady=7, borderwidth=0, relief="flat", offrelief="flat", background=gd.NAV, foreground=gd.NAV_TEXT,
            activebackground=gd.NAV_HOVER, activeforeground="#ffffff", selectcolor=gd.NAV_ON, font=gd.FONT,
            highlightthickness=1, highlightbackground=gd.NAV, highlightcolor=gd.NAV_MARK, cursor="hand2")
        self.button.pack(side="left", fill="x", expand=True)
        self.button.bind("<Enter>", lambda e: self.paint(hover=True))
        self.button.bind("<Leave>", lambda e: self.paint())

    def paint(self, hover=False):
        on = self.variable.get() == self.value
        back = gd.NAV_ON if on else gd.NAV_HOVER if hover else gd.NAV
        self.mark.config(background=gd.NAV_MARK if on else back)
        self.button.config(background=back, highlightbackground=back)


class HotelApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hỗ trợ khách sạn: dự đoán hủy phòng và phân tích đánh giá")
        self.geometry("1480x840")
        self.minsize(1200, 700)
        gd.apply_theme(self)
        self.icon = gd.app_icon(self)
        self.iconphoto(True, self.icon)
        models = Models()
        nav = tk.Frame(self, background=gd.NAV)
        nav.pack(side="left", fill="y")
        tk.Label(nav, text="Hỗ trợ khách sạn", background=gd.NAV, foreground="#ffffff", font=("Segoe UI", 13, "bold"),
                 anchor="w", padx=20).pack(fill="x", pady=(16, 8), ipadx=8)
        content = ttk.Frame(self)
        content.pack(side="left", fill="both", expand=True)
        content.rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=1)
        self.pages, self.items, self.current = [], [], tk.IntVar(value=0)
        for group, classes in MENU:
            tk.Label(nav, text=group, background=gd.NAV, foreground=gd.NAV_MUTED, font=gd.SMALL, anchor="w",
                     padx=20).pack(fill="x", pady=(16, 4))
            for cls in classes:
                page = cls(content, models)
                page.grid(row=0, column=0, sticky="nsew")
                item = NavItem(nav, page.TITLE, self.current, len(self.pages), self.show_page)
                item.pack(fill="x")
                self.pages.append(page)
                self.items.append(item)
        self.show_page()

    def show_page(self):
        for i, (page, item) in enumerate(zip(self.pages, self.items)):
            page.grid() if i == self.current.get() else page.grid_remove()
            item.paint()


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
