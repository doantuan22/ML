"""Hàm và widget dùng chung cho hai giao diện desktop: khung trang, bảng kết quả, bảng Treeview, bật DPI cho Windows."""
import tkinter as tk
from tkinter import ttk

import pandas as pd

GREY = "#555"
BOLD = ("Segoe UI", 10, "bold")
TEXT_BORDER = {"relief": "flat", "highlightthickness": 1, "highlightbackground": "#b5b5b5", "highlightcolor": "#7a7a7a"}


def enable_dpi():
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def plain(markdown):
    """Đổi bảng markdown thành bảng chữ thẳng cột để hiện trong ô Text."""
    out, block = [], []

    def flush():
        if block:
            rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in block
                    if not set(line.replace("|", "").strip()) <= set("-: ")]
            widths = [max(len(r[i]) for r in rows if i < len(r)) for i in range(max(map(len, rows)))]
            for j, r in enumerate(rows):
                out.append("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
                if j == 0:
                    out.append("  ".join("-" * w for w in widths))
            block.clear()

    for line in markdown.replace("**", "").splitlines():
        if line.lstrip().startswith("|"):
            block.append(line)
        else:
            flush()
            out.append(line)
    flush()
    return "\n".join(out)


def make_tree(parent, columns=("",), height=10):
    frame = ttk.Frame(parent)
    tree = ttk.Treeview(frame, columns=list(columns), show="headings", height=height, selectmode="browse")
    ys = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    xs = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
    tree.grid(row=0, column=0, sticky="nsew")
    ys.grid(row=0, column=1, sticky="ns")
    xs.grid(row=1, column=0, sticky="ew")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    return frame, tree


def cell(v, f=None):
    if f is not None:
        return f(v) if callable(f) else f.format(v)
    if isinstance(v, pd.Timestamp):
        return v.strftime("%d/%m/%Y")
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def fill_tree(tree, df, columns):
    """Hiện DataFrame trong Treeview. columns: {tên cột: (tiêu đề, độ rộng, định dạng)}, theo thứ tự hiển thị.
    Cột số canh phải; cột cuối giãn theo chiều rộng bảng."""
    tree.delete(*tree.get_children())
    cols = list(columns)
    tree["columns"] = cols
    numeric = {c for c in cols if pd.api.types.is_numeric_dtype(df[c])}
    pad = {c: "  " if c in numeric else "" for c in cols}      # chừa khoảng giữa cột số và cột chữ kế bên
    for c in cols:
        title, width, _ = columns[c]
        anchor = "e" if c in numeric else "w"
        tree.heading(c, text=title + pad[c], anchor=anchor)
        tree.column(c, width=width, minwidth=40, anchor=anchor, stretch=c == cols[-1])
    for i, row in enumerate(df[cols].itertuples(index=False)):
        tree.insert("", "end", iid=str(i), values=[cell(v, columns[c][2]) + pad[c] for c, v in zip(cols, row)])


class Tooltip:
    """Hiện lời giải thích khi rê chuột lên một widget."""

    def __init__(self, widget, text):
        self.widget, self.text, self.tip = widget, text, None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _):
        if self.tip or not self.text:
            return
        x, y = self.widget.winfo_rootx() + 10, self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, background="#ffffe0", relief="solid", borderwidth=1, justify="left",
                 wraplength=420, padx=6, pady=3).pack()

    def hide(self, _):
        if self.tip:
            self.tip.destroy()
            self.tip = None


# ---------------------------------------------------------------- Khung trang và bảng kết quả của ứng dụng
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


class Page(ttk.Frame):
    """Khung chung của mỗi màn hình: tiêu đề, dòng mô tả, nội dung."""
    TITLE = DESC = ""

    def __init__(self, master, models):
        super().__init__(master, padding=(16, 12))
        self.models = models
        ttk.Label(self, text=self.TITLE, font=("Segoe UI", 14, "bold")).pack(anchor="w")
        note(self, self.DESC, pady=(0, 10))


class ResultTable(ttk.LabelFrame):
    """Bảng kết quả của một mẫu: mỗi dòng một task, ghi rõ model nào cho ra kết quả; phần ghép các model nằm bên dưới.
    tasks: [(khóa, tên task, tên model)], combined: [(khóa, tên)]."""

    def __init__(self, master, tasks, combined):
        super().__init__(master, text="Kết quả", padding=(12, 8))
        self.value, self.detail = {}, {}
        for c, title in enumerate(["Task", "Kết quả", "Chi tiết", "Model"]):
            ttk.Label(self, text=title, foreground=GREY).grid(row=0, column=c, sticky="w", padx=(0, 28), pady=(0, 4))
        for r, (key, name, model) in enumerate(tasks, 1):
            self._row(r, key, name)
            ttk.Label(self, text=model).grid(row=r, column=3, sticky="w", pady=3)
        r = len(tasks) + 1
        ttk.Separator(self).grid(row=r, column=0, columnspan=4, sticky="ew", pady=8)
        ttk.Label(self, text="Ghép kết quả các model", foreground=GREY).grid(row=r + 1, column=0, columnspan=4, sticky="w")
        for i, (key, name) in enumerate(combined, r + 2):
            self._row(i, key, name)
        self.columnconfigure(3, weight=1)

    def _row(self, r, key, name):
        ttk.Label(self, text=name).grid(row=r, column=0, sticky="w", padx=(0, 28), pady=3)
        self.value[key] = ttk.Label(self, text="–", font=("Segoe UI", 11, "bold"))
        self.value[key].grid(row=r, column=1, sticky="w", padx=(0, 28))
        self.detail[key] = ttk.Label(self, foreground=GREY)
        self.detail[key].grid(row=r, column=2, sticky="w", padx=(0, 28))

    def set(self, key, value, detail=""):
        self.value[key].config(text=value)
        self.detail[key].config(text=detail)

    def clear(self):
        for key in self.value:
            self.set(key, "–")
