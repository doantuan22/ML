"""Tiện ích ghi báo cáo: bảng markdown, ghi từng phần vào eda_summary.md, lưu biểu đồ."""
import matplotlib

matplotlib.use("Agg")  # không mở cửa sổ, chỉ savefig
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import DOCS_DIR, FIG_DIR  # noqa: E402

SUMMARY = DOCS_DIR / "eda_summary.md"
DPI = 150


def md_table(df, float_fmt="{:.4f}"):
    """DataFrame/Series -> bảng markdown. float_fmt là chuỗi format kiểu '{:.2f}'."""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    df = df.copy()
    if df.index.name is None:
        df.index.name = "muc"
    df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = [float_fmt.format(v) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pct(x):
    return f"{x:.1%}"


def write_section(name, text, path=SUMMARY, title="# Tóm tắt EDA (sinh tự động, không sửa tay)"):
    """Ghi/thay khối <!-- BEGIN name --> ... <!-- END name --> trong file markdown."""
    path.parent.mkdir(parents=True, exist_ok=True)
    begin, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
    block = f"{begin}\n{text.strip()}\n{end}\n"
    old = path.read_text(encoding="utf-8") if path.exists() else f"{title}\n\n"
    if begin in old and end in old:
        head, rest = old.split(begin, 1)
        tail = rest.split(end, 1)[1].lstrip("\n")
        new = head + block + ("\n" + tail if tail else "")
    else:
        new = old.rstrip("\n") + "\n\n" + block
    path.write_text(new, encoding="utf-8")
    print(f"Đã ghi phần '{name}' vào {path}")


def save_fig(fig, filename):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=DPI)
    plt.close(fig)
    print(f"Đã lưu biểu đồ {filename}")
