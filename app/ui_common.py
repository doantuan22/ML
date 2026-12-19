"""Hàm dùng chung cho hai giao diện desktop: bảng Treeview, đổi markdown thành chữ thường, bật DPI cho Windows."""
from tkinter import ttk

import pandas as pd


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
        return str(v.date())
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def fill_tree(tree, df, formats=None, widths=None):
    """Hiện DataFrame trong Treeview; formats, widths: dict theo tên cột."""
    formats, widths = formats or {}, widths or {}
    tree.delete(*tree.get_children())
    cols = list(df.columns)
    tree["columns"] = cols
    for c in cols:
        tree.heading(c, text=c)
        tree.column(c, width=widths.get(c, 100), anchor="w", stretch=False)
    for i, row in enumerate(df.itertuples(index=False)):
        tree.insert("", "end", iid=str(i), values=[cell(v, formats.get(c)) for c, v in zip(cols, row)])


class Tooltip:
    """Hiện lời giải thích khi rê chuột lên một widget."""

    def __init__(self, widget, text):
        self.widget, self.text, self.tip = widget, text, None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _):
        if self.tip or not self.text:
            return
        import tkinter as tk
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
