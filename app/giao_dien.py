"""Màu, phông chữ và kiểu widget của ứng dụng khách sạn. Muốn đổi giao diện thì sửa ở đây.

Chỉ hotel_app.py gọi apply_theme(); giao diện huấn luyện (train_ui.py) giữ kiểu mặc định của Windows."""
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

# Nền và chữ
BG, CARD, HEAD = "#f3f5f7", "#ffffff", "#f7f8fa"
LINE, INPUT_LINE = "#dce0e5", "#b9c0c9"
TEXT, MUTED = "#1f2933", "#5b6673"
# Một màu nhấn duy nhất, dùng cho nút chính, ô đang nhập và dòng đang chọn
ACCENT, ACCENT_HOVER, ACCENT_PRESS, SELECT = "#1d5a96", "#174a7c", "#123b63", "#dbe8f5"
# Thanh điều hướng
NAV, NAV_ON, NAV_HOVER, NAV_TEXT, NAV_MUTED, NAV_MARK = "#22303f", "#33465a", "#2a3a4b", "#e8edf2", "#9fb0c1", "#6fa8dc"
# Màu chữ theo ý nghĩa của kết quả
TONE = {"": TEXT, "xau": "#b3261e", "canh_bao": "#8f5600", "tot": "#1e7044"}
ROW_WARN = "#fcf0ef"

FONT = ("Segoe UI", 10)
SMALL = ("Segoe UI", 9)
BOLD = ("Segoe UI", 10, "bold")
RESULT = ("Segoe UI", 11, "bold")
NUMBER = ("Segoe UI", 15, "bold")
TITLE = ("Segoe UI", 16, "bold")
TEXT_BORDER = {"relief": "flat", "highlightthickness": 1, "highlightbackground": INPUT_LINE, "highlightcolor": ACCENT,
               "background": CARD, "foreground": TEXT, "selectbackground": ACCENT, "selectforeground": "#ffffff"}


def apply_theme(root):
    root.configure(background=BG)
    for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont"):
        tkfont.nametofont(name).configure(family="Segoe UI", size=9)
    s = ttk.Style(root)
    s.theme_use("clam")                    # theme của Windows không cho đổi màu nút, bảng, ô nhập
    s.configure(".", background=BG, foreground=TEXT, bordercolor=LINE, lightcolor=CARD, darkcolor=CARD,
                troughcolor=HEAD, focuscolor=ACCENT, selectbackground=ACCENT, selectforeground="#ffffff")
    s.configure("Muted.TLabel", foreground=MUTED)
    s.configure("Title.TLabel", font=TITLE)
    s.configure("Section.TLabel", font=BOLD)
    s.configure("Card.TFrame", background=CARD)
    s.configure("Card.TLabel", background=CARD)
    s.configure("CardMuted.TLabel", background=CARD, foreground=MUTED)
    s.configure("CardTitle.TLabel", background=CARD, font=BOLD)
    s.configure("Number.TLabel", background=CARD, font=NUMBER)
    s.configure("Result.TLabel", background=CARD, font=RESULT)
    s.configure("Head.TLabel", background=HEAD, foreground=MUTED, padding=(14, 5))

    s.configure("TButton", background=CARD, bordercolor=INPUT_LINE, padding=(14, 5), relief="raised", borderwidth=1)
    s.map("TButton", background=[("disabled", BG), ("pressed", "#e3e7ec"), ("active", "#eef1f4")],
          foreground=[("disabled", "#929ba5")], bordercolor=[("disabled", LINE)],
          lightcolor=[("disabled", BG), ("pressed", "#e3e7ec"), ("active", "#eef1f4")],
          darkcolor=[("disabled", BG), ("pressed", "#e3e7ec"), ("active", "#eef1f4")])
    states = [("pressed", ACCENT_PRESS), ("active", ACCENT_HOVER)]
    s.configure("Accent.TButton", background=ACCENT, foreground="#ffffff", bordercolor=ACCENT, lightcolor=ACCENT,
                darkcolor=ACCENT, focuscolor="#ffffff", font=("Segoe UI", 9, "bold"), padding=(20, 5))
    s.map("Accent.TButton", background=states, lightcolor=states, darkcolor=states, bordercolor=states,
          foreground=[("disabled", "#ffffff")])

    for name in ("TEntry", "TCombobox"):
        s.configure(name, fieldbackground=CARD, background=CARD, bordercolor=INPUT_LINE, lightcolor=CARD, darkcolor=CARD,
                    arrowcolor=MUTED, padding=(6, 3), insertcolor=TEXT)
        s.map(name, bordercolor=[("focus", ACCENT)], lightcolor=[("focus", CARD)], darkcolor=[("focus", CARD)],
              fieldbackground=[("readonly", CARD)], background=[("active", HEAD)],
              selectbackground=[("readonly", CARD)], selectforeground=[("readonly", TEXT)])
    for option, value in {"background": CARD, "foreground": TEXT, "selectBackground": ACCENT,
                          "selectForeground": "#ffffff"}.items():
        root.option_add(f"*TCombobox*Listbox.{option}", value)

    s.configure("Treeview", background=CARD, fieldbackground=CARD, borderwidth=0, relief="flat",
                rowheight=tkfont.nametofont("TkDefaultFont").metrics("linespace") + 12)
    s.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])          # bỏ viền kép, khung ngoài đã có viền
    s.map("Treeview", background=[("selected", SELECT)], foreground=[("selected", TEXT)])
    s.configure("Treeview.Heading", background=HEAD, foreground=MUTED, bordercolor=LINE, lightcolor=HEAD, darkcolor=HEAD,
                relief="flat", padding=(2, 6))
    s.map("Treeview.Heading", background=[("active", HEAD)])

    for side, sticky in (("Vertical", "ns"), ("Horizontal", "ew")):            # thanh cuộn mảnh, không có mũi tên
        s.layout(f"{side}.TScrollbar", [(f"{side}.Scrollbar.trough", {"sticky": sticky, "children": [
            (f"{side}.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
    s.configure("TScrollbar", background="#c3cad2", troughcolor=HEAD, bordercolor=HEAD, lightcolor="#c3cad2",
                darkcolor="#c3cad2", arrowsize=11, gripcount=0, gripsize=0)
    hover = [("disabled", HEAD), ("pressed", "#8793a0"), ("active", "#a3adb8")]
    s.map("TScrollbar", background=hover, lightcolor=hover, darkcolor=hover, bordercolor=[("disabled", HEAD)])

    s.map("TCheckbutton", background=[("active", BG)])
    try:                                   # dấu tích của Windows rõ hơn dấu của theme clam
        s.element_create("Win.Checkbutton.indicator", "from", "vista", "Checkbutton.indicator")
        s.layout("TCheckbutton", [("Checkbutton.padding", {"sticky": "nswe", "children": [
            ("Win.Checkbutton.indicator", {"side": "left", "sticky": ""}),
            ("Checkbutton.focus", {"side": "left", "sticky": "w", "children": [
                ("Checkbutton.label", {"sticky": "nswe"})]})]})])
    except tk.TclError:
        pass                               # không phải Windows thì dùng dấu của clam


def app_icon(root):
    """Biểu tượng cửa sổ 32x32: tòa nhà trắng trên nền màu nhấn."""
    icon = tk.PhotoImage(master=root, width=32, height=32)
    icon.put(ACCENT, to=(0, 0, 32, 32))
    icon.put("#ffffff", to=(8, 5, 24, 28))
    for y in (9, 14, 19):
        for x in (11, 18):
            icon.put(ACCENT, to=(x, y, x + 3, y + 3))
    icon.put(ACCENT, to=(14, 24, 18, 28))
    return icon
