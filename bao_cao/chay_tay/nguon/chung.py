"""Phần dùng chung của các bản chạy tay mục 3.3: nơi lấy dữ liệu, cách viết số, dựng file .md và đối chiếu.
Mỗi bản chạy tay là một file .py cùng thư mục: tự tính từng bước theo công thức, so với lớp mô hình trong src/,
chỉ khi khớp mới ghi ra file .md. dung.py đổi .md thành Word."""
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

NGUON = Path(__file__).resolve().parent
GOC = NGUON.parents[2]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def thu_muc_du_lieu():
    """data/ không nằm trong git: worktree không có bảng đã xử lý thì lấy ở thư mục gốc của repo."""
    ung_vien = [Path(os.environ["CHAY_TAY_DATA"])] if "CHAY_TAY_DATA" in os.environ else []
    ung_vien.append(GOC / "data")
    chung = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=GOC,
                           capture_output=True, text=True, encoding="utf-8").stdout.strip()
    if chung:
        ung_vien.append(Path(chung).parent / "data")
    for d in ung_vien:
        if (d / "processed" / "bookings_clean.parquet").exists():
            return d
    raise FileNotFoundError("Không thấy data/processed/bookings_clean.parquet; đặt biến CHAY_TAY_DATA")


def doc_bang(ten):
    """ten: 'bookings' | 'reviews' - bảng đã tiền xử lý, giữ nguyên chỉ số dòng."""
    import pandas as pd
    d = thu_muc_du_lieu()
    return pd.read_parquet({"bookings": d / "processed" / "bookings_clean.parquet",
                            "reviews": d / "processed" / "reviews_clean.parquet"}[ten])


def mo_hinh_chot(ten):
    """Mô hình trong models/final, ví dụ 'so_sao__lasso'."""
    import joblib
    return joblib.load(GOC / "models" / "final" / f"{ten}.pkl")


# ---------------------------------------------------------------- viết số
def _tron(x, d):
    s = f"{float(x):.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s           # không để "-0,0000"


def so(x, d=4):
    """Số trong câu văn và ô bảng: 0,4688; -0,25 viết với dấu trừ thật."""
    return _tron(x, d).replace("-", "−").replace(".", ",")


def nguyen(n):
    """Số đếm lớn trong câu văn: 61.051."""
    return f"{int(n):,}".replace(",", ".")


def tex(x, d=4, ngoac=False):
    """Số trong công thức LaTeX: 0{,}4688. ngoac=True: số âm đặt trong ngoặc, dùng sau dấu nhân / cộng."""
    s = _tron(x, d).replace(".", "{,}")
    return f"({s})" if ngoac and s.startswith("-") else s


def vec(v, d=4):
    """Vector hàng trong công thức: [0{,}10;\\; -0{,}20]."""
    return "[" + r";\; ".join(tex(x, d) for x in np.ravel(v)) + "]"


def mat(A, d=4):
    """Ma trận LaTeX."""
    A = np.atleast_2d(A)
    return r"\left[\begin{matrix}" + r" \\ ".join(" & ".join(tex(x, d) for x in r) for r in A) + r"\end{matrix}\right]"


# ---------------------------------------------------------------- đối chiếu
def khop(ten, tay, ma_nguon, sai_so=1e-10):
    """So kết quả tính tay với kết quả của src/. Lệch thì dừng, không ghi file."""
    a, b = np.asarray(tay, float), np.asarray(ma_nguon, float)
    if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=sai_so, equal_nan=True):
        raise AssertionError(f"LỆCH ở '{ten}': tính tay {a!r}, src {b!r}")
    lech = float(np.max(np.abs(a - b))) if a.size and np.isfinite(a).all() else 0.0
    print(f"  khớp  {ten} (lệch lớn nhất {lech:.1e})")
    return lech


# ---------------------------------------------------------------- dựng file .md
class TaiLieu:
    """Ghép nội dung theo cú pháp của bao_cao/nguon/QUY_UOC.md mục 4."""

    def __init__(self, tieu_de):
        self.dong = [f"### {tieu_de}", ""]

    def muc(self, ten):
        self.dong += [f"#### {ten}", ""]

    def doan(self, *cau):
        for c in cau:
            self.dong += [" ".join(c.split()), ""]

    def y(self, *muc):
        self.dong += [f"- {' '.join(m.split())}" for m in muc] + [""]

    def ct(self, *cong_thuc):
        """Mỗi công thức một dòng riêng."""
        for c in cong_thuc:
            self.dong += [f"$${c}$$", ""]

    def bang(self, ten, ma, cot, dong, rong=None, can=None):
        """can: chuỗi l / r / c theo cột, ví dụ 'lrr'. rong: tỷ lệ độ rộng, ví dụ '2,3,3'."""
        can = can or "l" * len(cot)
        assert len(can) == len(cot) and all(len(r) == len(cot) for r in dong), f"bảng {ma} lệch số cột"
        vach = {"l": "---", "r": "---:", "c": ":---:"}
        self.dong += [f"Bảng: {ten} {{#bang-{ma}{f' cot={rong}' if rong else ''}}}",
                      "| " + " | ".join(cot) + " |", "|" + "|".join(vach[c] for c in can) + "|"]
        self.dong += ["| " + " | ".join(str(o) for o in r) + " |" for r in dong] + [""]

    def ghi(self, ten):
        f = NGUON / f"{ten}.md"
        # dấu phẩy thập phân trong công thức viết {,} để Word không chèn khoảng trắng sau dấu phẩy
        self.dong = [re.sub(r"\$[^$]+\$", lambda k: re.sub(r"(?<=\d),(?=\d)", "{,}", k[0]), d) for d in self.dong]
        f.write_text("\n".join(self.dong).rstrip() + "\n", encoding="utf-8", newline="\n")
        print(f"Đã ghi {f.relative_to(GOC)}")
