"""Vẽ 19 sơ đồ minh họa cho báo cáo bằng matplotlib.

Mỗi sơ đồ tuân theo quy ước tại bao_cao/nguon/QUY_UOC.md (mục 5 và 6):
- Kích thước figure khớp với kích thước in thực tế (15,0 cm bề rộng; in rộng 16 cm).
- Cỡ chữ khi in rộng 16 cm không dưới 8,5 pt (riêng cay_luat tối thiểu 7,0 pt).
- Hệ hình dạng và màu sắc thống nhất, an toàn khi in đen trắng.
- Tự động kiểm tra: chữ cách viền ô >= 0,15 cm, nhãn nhánh không đè đầu mũi tên,
  mỗi đầu mũi tên chạm đúng một ô hoặc hình thoi (<= 0,15 cm), đoạn thẳng của
  mũi tên phải ngang hoặc dọc (trừ nhánh cây), không chồng lấn hoặc cắt xuyên ô.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.transforms import Bbox

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False

DPI = 250
CM_TO_IN = 1.0 / 2.54
MIN_PAD_CM = 0.15
MAX_ENDPOINT_DIST_CM = 0.15
OUT_DIR = Path(__file__).resolve().parent / "hinh"

# Bảng màu thống nhất theo loại khối (phân biệt được cả khi in xám)
STYLES: dict[str, dict[str, object]] = {
    "data": {
        "fc": "#FFF6D6",
        "ec": "#8C6D1F",
        "lw": 1.2,
        "rounding": 0.18,
        "label": "Dữ liệu",
    },
    "proc": {
        "fc": "#DCEEFF",
        "ec": "#2B6194",
        "lw": 1.2,
        "rounding": 0.0,
        "label": "Xử lý",
    },
    "split": {
        "fc": "#DCEEFF",
        "ec": "#2B6194",
        "lw": 1.2,
        "rounding": 0.0,
        "label": "Nút chia",
    },
    "model": {
        "fc": "#CBEAD6",
        "ec": "#1E6B43",
        "lw": 1.6,
        "rounding": 0.0,
        "label": "Mô hình",
    },
    "decision": {
        "fc": "#FADAD4",
        "ec": "#A33B2E",
        "lw": 1.3,
        "rounding": 0.0,
        "label": "Rẽ nhánh",
    },
    "result": {
        "fc": "#FFFFFF",
        "ec": "#1A1A1A",
        "lw": 2.1,
        "rounding": 0.0,
        "label": "Kết quả",
    },
    "leaf_low": {
        "fc": "#D5F0DF",
        "ec": "#1E6B43",
        "lw": 1.3,
        "rounding": 0.08,
        "label": "Rủi ro Thấp",
    },
    "leaf_med": {
        "fc": "#FFE8A3",
        "ec": "#9A6B10",
        "lw": 1.3,
        "rounding": 0.08,
        "label": "Rủi ro Trung bình",
    },
    "leaf_high": {
        "fc": "#F5C2BE",
        "ec": "#99261E",
        "lw": 2.1,
        "rounding": 0.08,
        "label": "Rủi ro Cao",
    },
}


def _rect_intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 0.0) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 + pad <= bx0 or bx1 + pad <= ax0 or ay1 + pad <= by0 or by1 + pad <= ay0)


def _dist_point_to_segment(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    px, py = pt
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _dist_to_box_boundary(pt: tuple[float, float], box: dict[str, object]) -> float:
    """Khoảng cách Euclid (cm) từ điểm pt tới đường viền của ô chữ nhật hoặc hình thoi."""
    px, py = pt
    if box["is_diamond"]:
        cx, cy, hw, hh = box["diamond_geom"]  # type: ignore[misc]
        verts = [(cx, cy + hh), (cx + hw, cy), (cx, cy - hh), (cx - hw, cy)]
        return min(_dist_point_to_segment(pt, verts[i], verts[(i + 1) % 4]) for i in range(4))
    x0, y0, x1, y1 = box["rect"]  # type: ignore[misc]
    if x0 <= px <= x1 and y0 <= py <= y1:
        return min(px - x0, x1 - px, py - y0, y1 - py)
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def _segments_intersect_rect(
    p0: tuple[float, float],
    p1: tuple[float, float],
    rect: tuple[float, float, float, float],
) -> bool:
    """Kiểm tra đoạn thẳng p0-p1 có đi vào phần bên trong hình chữ nhật rect không."""
    x0, y0 = p0
    x1, y1 = p1
    rx0, ry0, rx1, ry1 = rect
    if max(x0, x1) <= rx0 or min(x0, x1) >= rx1 or max(y0, y1) <= ry0 or min(y0, y1) >= ry1:
        return False
    # Liang-Barsky
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - rx0), (dx, rx1 - x0), (-dy, y0 - ry0), (dy, ry1 - y0)):
        if abs(p) < 1e-12:
            if q <= 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 < t1 - 1e-4


class BoxRef:
    """Tham chiếu tới một ô đã vẽ để nối mũi tên theo cạnh."""

    def __init__(self, x: float, y: float, w: float, h: float, is_diamond: bool = False) -> None:
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.is_diamond = is_diamond

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def left(self) -> tuple[float, float]:
        return (self.x, self.cy)

    @property
    def right(self) -> tuple[float, float]:
        return (self.x + self.w, self.cy)

    @property
    def top(self) -> tuple[float, float]:
        return (self.cx, self.y + self.h)

    @property
    def bottom(self) -> tuple[float, float]:
        return (self.cx, self.y)

    def port(self, side: str, frac: float = 0.5) -> tuple[float, float]:
        """Điểm neo trên cạnh ('left', 'right', 'top', 'bottom') với tỉ lệ frac trong [0, 1]."""
        if self.is_diamond:
            hw, hh = self.w / 2.0, self.h / 2.0
            if side == "left":
                return (self.cx - hw, self.cy)
            if side == "right":
                return (self.cx + hw, self.cy)
            if side == "top":
                return (self.cx, self.cy + hh)
            if side == "bottom":
                return (self.cx, self.cy - hh)
            raise ValueError(f"Cạnh không hợp lệ: {side}")
        if side == "left":
            return (self.x, self.y + self.h * frac)
        if side == "right":
            return (self.x + self.w, self.y + self.h * frac)
        if side == "top":
            return (self.x + self.w * frac, self.y + self.h)
        if side == "bottom":
            return (self.x + self.w * frac, self.y)
        raise ValueError(f"Cạnh không hợp lệ: {side}")


class Diagram:
    """Khung vẽ chuẩn cm với kiểm tra tự động bố cục và quy ước."""

    def __init__(self, name: str, width_cm: float = 15.0, height_cm: float = 10.0, dpi: int = DPI) -> None:
        self.name = name
        self.width_cm = width_cm
        self.height_cm = height_cm
        self.dpi = dpi
        self.fig = plt.figure(figsize=(width_cm * CM_TO_IN, height_cm * CM_TO_IN), dpi=dpi)
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0.0, width_cm)
        self.ax.set_ylim(0.0, height_cm)
        self.ax.axis("off")
        self.fig.patch.set_facecolor("#FFFFFF")
        self.ax.set_facecolor("#FFFFFF")

        self._boxes: list[dict[str, object]] = []
        self._edge_labels: list[tuple[plt.Text, str, Sequence[tuple[float, float]]]] = []
        self._arrow_segments: list[tuple[tuple[float, float], tuple[float, float], set[int]]] = []
        self._arrows_meta: list[dict[str, object]] = []
        self._free_texts: list[tuple[plt.Text, str]] = []
        self._font_sizes: list[tuple[float, str]] = []

    def _find_endpoint_boxes(self, pt: tuple[float, float], tol: float = MAX_ENDPOINT_DIST_CM) -> set[int]:
        hits: set[int] = set()
        for idx, b in enumerate(self._boxes):
            if _dist_to_box_boundary(pt, b) <= tol:
                hits.add(idx)
        return hits

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        kind: str = "proc",
        fontsize: float = 9.5,
        bold_first_line: bool = True,
        linespacing: float = 1.25,
        zorder: int = 3,
    ) -> BoxRef:
        """Vẽ ô chữ nhật hoặc bo tròn theo loại ngữ nghĩa với cách dòng đều nhau."""
        st = STYLES[kind]
        rounding = float(st["rounding"])
        boxstyle = f"round,pad=0,rounding_size={rounding}" if rounding > 0 else "square,pad=0"
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=boxstyle,
            facecolor=st["fc"],
            edgecolor=st["ec"],
            linewidth=float(st["lw"]),
            zorder=zorder,
        )
        self.ax.add_patch(patch)

        text_artists: list[plt.Text] = []
        lines = text.split("\n")
        n_lines = len(lines)
        cx, cy = x + w / 2.0, y + h / 2.0
        step_cm = fontsize * 0.03528 * linespacing
        cap_offset = fontsize * 0.03528 * 0.28
        y_first = cy + ((n_lines - 1) / 2.0) * step_cm - cap_offset
        for idx_line, line in enumerate(lines):
            is_bold = bold_first_line and idx_line == 0
            t = self.ax.text(
                cx,
                y_first - idx_line * step_cm,
                line,
                ha="center",
                va="baseline",
                fontsize=fontsize,
                fontweight="bold" if is_bold else "normal",
                color="#111827" if is_bold else "#1F2937",
                zorder=zorder + 1,
            )
            text_artists.append(t)

        self._font_sizes.append((fontsize, text.replace("\n", " | ")))
        self._boxes.append(
            {
                "patch": patch,
                "texts": text_artists,
                "rect": (x, y, x + w, y + h),
                "is_diamond": False,
                "label": text.replace("\n", " | "),
            }
        )
        return BoxRef(x, y, w, h, is_diamond=False)

    def diamond(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        text: str,
        fontsize: float = 9.3,
        linespacing: float = 1.2,
        zorder: int = 3,
    ) -> BoxRef:
        """Vẽ hình thoi rẽ nhánh và đăng ký kiểm tra vừa khít trong phần nội tiếp."""
        st = STYLES["decision"]
        hw, hh = w / 2.0, h / 2.0
        verts = [(cx, cy + hh), (cx + hw, cy), (cx, cy - hh), (cx - hw, cy)]
        patch = Polygon(
            verts,
            closed=True,
            facecolor=st["fc"],
            edgecolor=st["ec"],
            linewidth=float(st["lw"]),
            zorder=zorder,
        )
        self.ax.add_patch(patch)

        text_artists: list[plt.Text] = []
        lines = text.split("\n")
        n_lines = len(lines)
        step_cm = fontsize * 0.03528 * linespacing * 1.10
        cap_offset = fontsize * 0.03528 * 0.34
        y_first = cy + ((n_lines - 1) / 2.0) * step_cm - cap_offset
        for idx_line, line in enumerate(lines):
            t = self.ax.text(
                cx,
                y_first - idx_line * step_cm,
                line,
                ha="center",
                va="baseline",
                fontsize=fontsize,
                fontweight="bold",
                color="#111827",
                zorder=zorder + 1,
            )
            text_artists.append(t)

        self._font_sizes.append((fontsize, text.replace("\n", " | ")))
        self._boxes.append(
            {
                "patch": patch,
                "texts": text_artists,
                "rect": (cx - hw, cy - hh, cx + hw, cy + hh),
                "is_diamond": True,
                "diamond_geom": (cx, cy, hw, hh),
                "label": text.replace("\n", " | "),
            }
        )
        return BoxRef(cx - hw, cy - hh, w, h, is_diamond=True)

    def arrow(
        self,
        pts: Sequence[tuple[float, float]],
        label: str | None = None,
        label_pos: tuple[float, float] | None = None,
        fontsize: float = 9.2,
        color: str = "#334155",
        lw: float = 1.2,
        ls: str = "-",
        rad: float = 0.0,
        ha: str = "center",
        va: str = "center",
        zorder: int = 2,
        is_tree_branch: bool = False,
        check_endpoints: bool = True,
    ) -> None:
        """Vẽ mũi tên thẳng, cong hoặc gấp khúc nhiều đoạn."""
        if len(pts) < 2:
            raise ValueError("Mũi tên cần ít nhất 2 điểm")
        if len(pts) == 4 and pts[0][1] == pts[1][1] and pts[2][1] == pts[3][1] and abs(pts[0][1] - pts[3][1]) < 0.35:
            # Bậc gấp quá ngắn nhìn như lỗi vẽ: trượt điểm xuất phát dọc cạnh ô để mũi tên thẳng.
            pts = [(pts[0][0], pts[3][1]), pts[3]]
        end_boxes = self._find_endpoint_boxes(pts[0]) | self._find_endpoint_boxes(pts[-1])

        if len(pts) > 2:
            xs = [p[0] for p in pts[:-1]]
            ys = [p[1] for p in pts[:-1]]
            line = Line2D(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)
            self.ax.add_line(line)
            for p0, p1 in zip(pts[:-1], pts[1:]):
                self._arrow_segments.append((p0, p1, end_boxes))
            head = FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>,head_length=5,head_width=3",
                color=color,
                linewidth=lw,
                linestyle=ls,
                mutation_scale=1.0,
                shrinkA=0,
                shrinkB=1,
                zorder=zorder,
            )
            self.ax.add_patch(head)
        else:
            conn = f"arc3,rad={rad}" if abs(rad) > 1e-6 else "arc3,rad=0.0"
            patch = FancyArrowPatch(
                pts[0],
                pts[1],
                arrowstyle="-|>,head_length=5,head_width=3",
                connectionstyle=conn,
                color=color,
                linewidth=lw,
                linestyle=ls,
                mutation_scale=1.0,
                shrinkA=0,
                shrinkB=1,
                zorder=zorder,
            )
            self.ax.add_patch(patch)
            if abs(rad) < 1e-6:
                self._arrow_segments.append((pts[0], pts[1], end_boxes))

        self._arrows_meta.append(
            {
                "pts": list(pts),
                "rad": rad,
                "is_tree_branch": is_tree_branch,
                "check_endpoints": check_endpoints,
            }
        )

        if label:
            if label_pos is None:
                mid = len(pts) // 2
                p_a, p_b = pts[mid - 1], pts[mid]
                lx, ly = (p_a[0] + p_b[0]) / 2.0, (p_a[1] + p_b[1]) / 2.0
            else:
                lx, ly = label_pos
            t = self.ax.text(
                lx,
                ly,
                label,
                ha=ha,
                va=va,
                fontsize=fontsize,
                color="#1E293B",
                bbox={"boxstyle": "round,pad=0.08", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.92},
                zorder=zorder + 3,
            )
            self._font_sizes.append((fontsize, f"edge:{label}"))
            self._edge_labels.append((t, label, list(pts)))

    def legend(self, kinds: Sequence[str], y: float = 0.28, fontsize: float = 9.2, x_center: float | None = None) -> None:
        """Vẽ hàng chú giải màu và hình dạng gọn, tự căn khoảng cách theo độ dài nhãn."""
        if x_center is None:
            x_center = self.width_cm / 2.0
        sw, sh = 0.42, 0.26
        widths = [sw + 0.12 + max(1.15, len(str(STYLES[k]["label"])) * (fontsize * 0.0185)) + 0.42 for k in kinds]
        total_w = sum(widths) - 0.42
        x_cur = x_center - total_w / 2.0
        for k, iw in zip(kinds, widths):
            st = STYLES[k]
            ix = x_cur
            if k == "decision":
                verts = [
                    (ix + sw / 2.0, y + sh / 2.0 + 0.03),
                    (ix + sw, y),
                    (ix + sw / 2.0, y - sh / 2.0 - 0.03),
                    (ix, y),
                ]
                p = Polygon(verts, closed=True, facecolor=st["fc"], edgecolor=st["ec"], linewidth=float(st["lw"]), zorder=4)
            else:
                rounding = 0.08 if float(st["rounding"]) > 0 else 0.0
                bs = f"round,pad=0,rounding_size={rounding}" if rounding > 0 else "square,pad=0"
                p = FancyBboxPatch(
                    (ix, y - sh / 2.0),
                    sw,
                    sh,
                    boxstyle=bs,
                    facecolor=st["fc"],
                    edgecolor=st["ec"],
                    linewidth=float(st["lw"]),
                    zorder=4,
                )
            self.ax.add_patch(p)
            t = self.ax.text(
                ix + sw + 0.12,
                y,
                str(st["label"]),
                ha="left",
                va="center",
                fontsize=fontsize,
                color="#1F2937",
                zorder=4,
            )
            self._font_sizes.append((fontsize, f"legend:{k}"))
            self._free_texts.append((t, f"legend:{k}"))
            x_cur += iw

    def note(self, x: float, y: float, text: str, fontsize: float = 9.2, ha: str = "center", va: str = "center", color: str = "#334155") -> plt.Text:
        t = self.ax.text(x, y, text, ha=ha, va=va, fontsize=fontsize, color=color, zorder=4)
        self._font_sizes.append((fontsize, text))
        self._free_texts.append((t, text))
        return t

    def validate_and_save(self, out_dir: Path = OUT_DIR) -> tuple[Path, int, int]:
        """Kiểm tra tự động mọi quy tắc về chữ, lề, mũi tên và nhãn rồi xuất PNG."""
        out_dir.mkdir(parents=True, exist_ok=True)
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        px_per_cm = self.dpi * CM_TO_IN
        pad_px = MIN_PAD_CM * px_per_cm

        errs: list[str] = []

        # 1. Kiểm tra cỡ chữ tối thiểu khi in rộng 16 cm & từ cấm
        min_print_fs = 7.0 if self.name == "cay_luat" else 8.5
        for fs, lbl in self._font_sizes:
            eff_fs = fs * 16.0 / self.width_cm
            if eff_fs + 1e-6 < min_print_fs:
                errs.append(f"Cỡ chữ quá nhỏ ({eff_fs:.2f} pt < {min_print_fs:.1f} pt khi in 16 cm) ở '{lbl}'")

        forbidden = ("pca", "chủ đề", "bài 1", "bài 2", "quốc tịch")
        all_texts: list[tuple[plt.Text, str]] = []
        for b in self._boxes:
            for t in b["texts"]:  # type: ignore[attr-defined]
                all_texts.append((t, str(b["label"])))
        for t, lbl, _ in self._edge_labels:
            all_texts.append((t, lbl))
        all_texts.extend(self._free_texts)
        for t, lbl in all_texts:
            txt_s = t.get_text()
            low = txt_s.lower()
            for fw in forbidden:
                if fw in low:
                    errs.append(f"Chứa từ cấm '{fw}' trong '{txt_s}'")
            if "&" in txt_s:
                errs.append(f"Chứa ký hiệu '&' trong '{txt_s}' (dùng 'và')")

        # 2. Kiểm tra chữ cách viền ô/hình thoi tối thiểu 0,15 cm
        box_bboxes_px: list[Bbox] = []
        for b in self._boxes:
            patch = b["patch"]
            pb = patch.get_window_extent(renderer)  # type: ignore[attr-defined]
            box_bboxes_px.append(pb)
            for t in b["texts"]:  # type: ignore[attr-defined]
                if not t.get_text().strip():
                    continue
                tb = t.get_window_extent(renderer)
                if b["is_diamond"]:
                    cx, cy, hw, hh = b["diamond_geom"]  # type: ignore[misc]
                    norm_len = math.hypot(hw, hh)
                    min_edge_dist = float("inf")
                    for vx_px, vy_px in ((tb.x0, tb.y0), (tb.x1, tb.y0), (tb.x0, tb.y1), (tb.x1, tb.y1)):
                        vx = vx_px / px_per_cm
                        vy = vy_px / px_per_cm
                        d_edge = (1.0 - (abs(vx - cx) / hw + abs(vy - cy) / hh)) * (hw * hh) / norm_len
                        min_edge_dist = min(min_edge_dist, d_edge)
                    if min_edge_dist + 1e-6 < MIN_PAD_CM:
                        errs.append(
                            f"Chữ cách viền hình thoi < {MIN_PAD_CM:.2f} cm ({min_edge_dist:.3f} cm) ở '{b['label']}'"
                        )
                else:
                    left_cm = (tb.x0 - pb.x0) / px_per_cm
                    right_cm = (pb.x1 - tb.x1) / px_per_cm
                    bot_cm = (tb.y0 - pb.y0) / px_per_cm
                    top_cm = (pb.y1 - tb.y1) / px_per_cm
                    min_d = min(left_cm, right_cm, bot_cm, top_cm)
                    if tb.x0 < pb.x0 + pad_px - 1e-6 or tb.x1 > pb.x1 - pad_px + 1e-6 or tb.y0 < pb.y0 + pad_px - 1e-6 or tb.y1 > pb.y1 - pad_px + 1e-6:
                        errs.append(
                            f"Chữ cách viền ô < {MIN_PAD_CM:.2f} cm (min={min_d:.3f} cm; "
                            f"L={left_cm:.2f}, R={right_cm:.2f}, B={bot_cm:.2f}, T={top_cm:.2f}) ở '{b['label']}'"
                        )

        # 3. Kiểm tra hai ô chồng lấn
        for i in range(len(box_bboxes_px)):
            for j in range(i + 1, len(box_bboxes_px)):
                bi = box_bboxes_px[i]
                bj = box_bboxes_px[j]
                ri = (bi.x0, bi.y0, bi.x1, bi.y1)
                rj = (bj.x0, bj.y0, bj.x1, bj.y1)
                if _rect_intersects(ri, rj, pad=-1.0):
                    errs.append(f"Hai ô chồng lấn: '{self._boxes[i]['label']}' và '{self._boxes[j]['label']}'")

        # 4. Kiểm tra hình học mũi tên: đoạn thẳng ngang/dọc (trừ nhánh cây) & đầu mũi tên chạm đúng 1 ô/hình thoi
        for am in self._arrows_meta:
            pts = am["pts"]  # type: ignore[assignment]
            if not am["is_tree_branch"]:
                if abs(float(am["rad"])) > 1e-6:  # type: ignore[arg-type]
                    errs.append(f"Mũi tên cong không phải nhánh cây: {pts}")
                for p0, p1 in zip(pts[:-1], pts[1:]):
                    if abs(p0[0] - p1[0]) > 1e-6 and abs(p0[1] - p1[1]) > 1e-6:
                        errs.append(f"Đoạn mũi tên bị xiên (không ngang/dọc): {p0} -> {p1}")
            if am["check_endpoints"]:
                for end_name, pt in (("đầu", pts[0]), ("cuối", pts[-1])):
                    hits = self._find_endpoint_boxes(pt, tol=MAX_ENDPOINT_DIST_CM)
                    if len(hits) != 1:
                        dists = [round(_dist_to_box_boundary(pt, b), 3) for b in self._boxes]
                        min_d = min(dists) if dists else float("inf")
                        errs.append(
                            f"Điểm {end_name} mũi tên {pt} chạm {len(hits)} ô/hình thoi "
                            f"(yêu cầu đúng 1, khoảng cách gần nhất={min_d:.3f} cm)"
                        )

        # 5. Kiểm tra nhãn mũi tên không đè ô, không đè nhau, và không đè đầu mũi tên
        label_bboxes: list[tuple[tuple[float, float, float, float], str]] = []
        for t, lbl, pts in self._edge_labels:
            tb = t.get_window_extent(renderer)
            rb = (tb.x0, tb.y0, tb.x1, tb.y1)
            rb_cm = (tb.x0 / px_per_cm, tb.y0 / px_per_cm, tb.x1 / px_per_cm, tb.y1 / px_per_cm)

            # Kiểm tra vùng đầu mũi tên thực tế (head_length=5 pt ~ 0,18 cm, half_width=0,06 cm)
            p_prev, p_tip = pts[-2], pts[-1]
            dx, dy = p_tip[0] - p_prev[0], p_tip[1] - p_prev[1]
            seg_len = math.hypot(dx, dy)
            if seg_len > 1e-9:
                ux, uy = dx / seg_len, dy / seg_len
                tail_x = p_tip[0] - min(0.20, seg_len) * ux
                tail_y = p_tip[1] - min(0.20, seg_len) * uy
                ah_pad = 0.07
                ah_rect = (
                    min(tail_x, p_tip[0]) - ah_pad,
                    min(tail_y, p_tip[1]) - ah_pad,
                    max(tail_x, p_tip[0]) + ah_pad,
                    max(tail_y, p_tip[1]) + ah_pad,
                )
                if _rect_intersects(rb_cm, ah_rect, pad=0.02):
                    errs.append(f"Nhãn nhánh '{lbl}' đè hoặc quá sát đầu mũi tên tại {p_tip}")

            for idx, pb in enumerate(box_bboxes_px):
                b = self._boxes[idx]
                if b["is_diamond"]:
                    cx, cy, hw, hh = b["diamond_geom"]  # type: ignore[misc]
                    cx_px, cy_px = cx * px_per_cm, cy * px_per_cm
                    hw_px, hh_px = hw * px_per_cm, hh * px_per_cm
                    nx = min(max(cx_px, tb.x0), tb.x1)
                    ny = min(max(cy_px, tb.y0), tb.y1)
                    if abs(nx - cx_px) / hw_px + abs(ny - cy_px) / hh_px < 1.0:
                        errs.append(f"Nhãn mũi tên '{lbl}' đè lên hình thoi '{b['label']}'")
                else:
                    rp = (pb.x0, pb.y0, pb.x1, pb.y1)
                    if _rect_intersects(rb, rp, pad=-1.0):
                        errs.append(f"Nhãn mũi tên '{lbl}' đè lên ô '{b['label']}'")
            for prev_rb, prev_lbl in label_bboxes:
                if _rect_intersects(rb, prev_rb, pad=0.0):
                    errs.append(f"Hai nhãn mũi tên đè nhau: '{lbl}' và '{prev_lbl}'")
            label_bboxes.append((rb, lbl))

        # 6. Kiểm tra đoạn thẳng mũi tên không cắt xuyên ô khác
        shrink = 0.04
        for p0, p1, endpoints in self._arrow_segments:
            for idx, b in enumerate(self._boxes):
                if idx in endpoints:
                    continue
                x0, y0, x1, y1 = b["rect"]  # type: ignore[misc]
                if x1 - x0 > 2 * shrink and y1 - y0 > 2 * shrink:
                    inner = (x0 + shrink, y0 + shrink, x1 - shrink, y1 - shrink)
                    if _segments_intersect_rect(p0, p1, inner):
                        errs.append(f"Mũi tên {p0}->{p1} đi xuyên ô '{b['label']}'")

        # 7. Kiểm tra chữ tự do (chú thích, chú giải) không vượt mép hình và không đè nhau/đè ô
        w_px = self.width_cm * px_per_cm
        h_px = self.height_cm * px_per_cm
        free_bboxes: list[tuple[tuple[float, float, float, float], str]] = []
        for t, lbl in self._free_texts:
            tb = t.get_window_extent(renderer)
            rb = (tb.x0, tb.y0, tb.x1, tb.y1)
            if tb.x0 < 3.0 or tb.x1 > w_px - 3.0 or tb.y0 < 2.0 or tb.y1 > h_px - 2.0:
                errs.append(f"Chữ '{lbl}' vượt mép hình: ({tb.x0:.1f},{tb.y0:.1f},{tb.x1:.1f},{tb.y1:.1f}) vs ({w_px:.1f}x{h_px:.1f})")
            for idx, pb in enumerate(box_bboxes_px):
                rp = (pb.x0, pb.y0, pb.x1, pb.y1)
                if _rect_intersects(rb, rp, pad=-1.0):
                    errs.append(f"Chữ '{lbl}' đè lên ô '{self._boxes[idx]['label']}'")
            for prev_rb, prev_lbl in free_bboxes:
                if _rect_intersects(rb, prev_rb, pad=0.0):
                    errs.append(f"Hai nhãn tự do đè nhau: '{lbl}' và '{prev_lbl}'")
            free_bboxes.append((rb, lbl))

        if errs:
            raise RuntimeError(f"[{self.name}]\n  - " + "\n  - ".join(errs))

        out_path = out_dir / f"{self.name}.png"
        self.fig.savefig(out_path, dpi=self.dpi, facecolor="#FFFFFF")
        w_px = int(round(self.width_cm * CM_TO_IN * self.dpi))
        h_px = int(round(self.height_cm * CM_TO_IN * self.dpi))
        plt.close(self.fig)
        return out_path, w_px, h_px


# ==============================================================================
# 19 SƠ ĐỒ
# ==============================================================================


def draw_tong_quan() -> tuple[Path, int, int]:
    d = Diagram("tong_quan", width_cm=15.0, height_cm=12.4)

    # Cột 1: Nguồn dữ liệu (khe sang cột 2 = 4.95 - 4.13 = 0.82 cm >= 0.8 cm)
    b_book = d.box(
        0.18,
        8.00,
        3.95,
        3.70,
        "Dữ liệu đơn đặt phòng\n87.211 đơn sạch (44 cột)\nCity 53.271 · Resort 33.940\n61.051 / 13.090 / 13.070",
        kind="data",
        fontsize=9.2,
    )
    b_night = d.box(
        0.18,
        4.95,
        3.95,
        1.50,
        "Bảng dữ liệu theo đêm\n1.537 dòng × 22 cột\n807 / 362 / 368",
        kind="data",
        fontsize=9.2,
    )
    b_rev = d.box(
        0.18,
        0.95,
        3.95,
        3.40,
        "Dữ liệu đánh giá\n150.000 dòng × 5 cột\n105.000 / 22.500 / 22.500",
        kind="data",
        fontsize=9.2,
    )

    # Cột 2: 7 bài toán -> 9 mô hình (khe sang cột 3 = 10.80 - 9.95 = 0.85 cm >= 0.8 cm)
    m_time = d.box(
        4.95,
        10.45,
        5.00,
        1.55,
        "Phân loại thời điểm hủy\nRandom Forest · 16.792 đơn hủy\nSớm / Vừa / Sát ngày",
        kind="model",
        fontsize=9.2,
    )
    m_rule = d.box(
        4.95,
        8.75,
        5.00,
        1.55,
        "Xây dựng luật rủi ro hủy\nDecision Tree · 16 lá\nPhân nhóm hành động giữ khách",
        kind="model",
        fontsize=9.2,
    )
    m_prob = d.box(
        4.95,
        7.05,
        5.00,
        1.55,
        "Dự đoán xác suất hủy đơn\nRandom Forest · 61.051 đơn train\nXác suất hủy và mức rủi ro",
        kind="model",
        fontsize=9.2,
    )
    m_occ = d.box(
        4.95,
        4.95,
        5.00,
        1.50,
        "Dự báo số phòng có khách\n3 × Ridge Regression\nỞ mốc 7, 14 và 30 ngày",
        kind="model",
        fontsize=9.2,
    )
    m_urg = d.box(
        4.95,
        3.40,
        5.00,
        1.25,
        "Nhận diện đánh giá khẩn\nLogistic · đánh giá ≤ 2 sao",
        kind="model",
        fontsize=9.2,
    )
    m_sent = d.box(
        4.95,
        2.025,
        5.00,
        1.25,
        "Phân loại cảm xúc\nSoftmax · 3 mức cảm xúc",
        kind="model",
        fontsize=9.2,
    )
    m_star = d.box(
        4.95,
        0.65,
        5.00,
        1.25,
        "Dự đoán số sao\nLasso · thang 1 đến 5",
        kind="model",
        fontsize=9.2,
    )

    # Cột 3: Quyết định người dùng (3 ô kết quả)
    r_book = d.box(
        10.80,
        7.75,
        4.02,
        3.55,
        "Quản lý đơn sắp đến\nXếp theo tiền có thể mất\nHành động: liên hệ đoàn,\ngửi email/SMS, bỏ qua",
        kind="result",
        fontsize=9.2,
    )
    r_occ = d.box(
        10.80,
        4.95,
        4.02,
        1.50,
        "Quản lý công suất phòng\nTính số đơn có thể nhận\nthêm cho 30 đêm tới",
        kind="result",
        fontsize=9.2,
    )
    r_rev = d.box(
        10.80,
        0.85,
        4.02,
        3.60,
        "Xử lý phản hồi khách\nLọc đánh giá cần gấp\n(xác suất khẩn ≥ 0,2016)\nTheo dõi cảm xúc\nvà số sao",
        kind="result",
        fontsize=9.2,
    )

    # Mũi tên nguồn -> mô hình (vuông góc tuyệt đối)
    d.arrow([b_book.port("right", 0.84), (4.54, b_book.port("right", 0.84)[1]), (4.54, m_time.cy), m_time.left])
    d.arrow([b_book.port("right", 0.50), (4.54, b_book.port("right", 0.50)[1]), (4.54, m_rule.cy), m_rule.left])
    d.arrow([b_book.port("right", 0.16), (4.54, b_book.port("right", 0.16)[1]), (4.54, m_prob.cy), m_prob.left])

    # Dữ liệu đơn gốc -> bảng đêm + xác suất hủy từ m_prob -> bảng đêm
    p_drop = b_book.port("bottom", 0.30)
    p_night_in = b_night.port("right", 0.78)
    p_prob_out = m_prob.port("bottom", 0.15)
    d.arrow([p_drop, (p_drop[0], b_night.y + b_night.h)], label="đơn gốc", label_pos=(p_drop[0] - 0.14, 7.35), ha="right")
    d.arrow(
        [p_prob_out, (p_prob_out[0], 6.76), (4.52, 6.76), (4.52, p_night_in[1]), p_night_in],
        label="xác suất hủy",
        label_pos=(6.72, 6.76),
    )

    d.arrow([b_night.right, m_occ.left])

    d.arrow([b_rev.port("right", 0.85), (4.54, b_rev.port("right", 0.85)[1]), (4.54, m_urg.cy), m_urg.left])
    d.arrow([b_rev.right, m_sent.left])
    d.arrow([b_rev.port("right", 0.15), (4.54, b_rev.port("right", 0.15)[1]), (4.54, m_star.cy), m_star.left])

    # Mũi tên mô hình -> kết quả
    d.arrow([m_time.right, (10.38, m_time.cy), (10.38, r_book.port("left", 0.82)[1]), r_book.port("left", 0.82)])
    d.arrow([m_rule.right, (10.38, m_rule.cy), (10.38, r_book.port("left", 0.50)[1]), r_book.port("left", 0.50)])
    d.arrow([m_prob.right, (10.38, m_prob.cy), (10.38, r_book.port("left", 0.18)[1]), r_book.port("left", 0.18)])

    d.arrow([m_occ.right, r_occ.left])

    d.arrow([m_urg.right, (10.38, m_urg.cy), (10.38, r_rev.port("left", 0.84)[1]), r_rev.port("left", 0.84)])
    d.arrow([m_sent.right, r_rev.left])
    d.arrow([m_star.right, (10.38, m_star.cy), (10.38, r_rev.port("left", 0.16)[1]), r_rev.port("left", 0.16)])

    d.legend(["data", "model", "result"], y=0.25, fontsize=9.2)
    return d.validate_and_save()


def draw_ho_tuyen_tinh() -> tuple[Path, int, int]:
    d = Diagram("ho_tuyen_tinh", width_cm=15.0, height_cm=8.4)

    b_x = d.box(4.60, 7.15, 5.80, 0.95, "Đầu vào đặc trưng x", kind="data", fontsize=9.8)
    b_z = d.box(
        3.90,
        5.45,
        7.20,
        1.20,
        "Tổ hợp tuyến tính (phần chung)\nz = wᵀx + b   (hoặc Z = XW + b)",
        kind="proc",
        fontsize=9.5,
    )

    xs = [0.25, 3.90, 7.55, 11.20]
    w_m = 3.55
    specs = [
        ("Ridge Regression\nĐầu ra: ŷ = z\nMất mát: MSE + L2\nPhạt: (α/2)‖w‖₂²", "model"),
        ("Lasso Regression\nĐầu ra: ŷ = z\nMất mát: MSE + L1\nPhạt: α‖w‖₁", "model"),
        ("Logistic Regression\nĐầu ra: p = σ(z)\nMất mát: BCE\nPhạt: L2 / L1", "model"),
        ("Softmax Regression\nĐầu ra: P = softmax(Z)\nMất mát: Cross-entropy\nPhạt: L2 / L1", "model"),
    ]
    models: list[BoxRef] = []
    for x, (txt, k) in zip(xs, specs):
        models.append(d.box(x, 2.45, w_m, 2.30, txt, kind=k, fontsize=9.2, linespacing=1.3))

    b_opt = d.box(
        1.40,
        0.65,
        12.20,
        1.25,
        "Tối ưu chung: Mini-batch Gradient Descent + Momentum\nRiêng nhánh L1 áp dụng thêm Soft-thresholding cho w sau bước Momentum",
        kind="proc",
        fontsize=9.4,
    )

    d.arrow([b_x.bottom, b_z.top])
    bus_y = 5.10
    d.arrow([b_z.bottom, (7.50, bus_y), (xs[0] + w_m / 2, bus_y), models[0].top])
    d.arrow([b_z.bottom, (7.50, bus_y), (xs[1] + w_m / 2, bus_y), models[1].top])
    d.arrow([b_z.bottom, (7.50, bus_y), (xs[2] + w_m / 2, bus_y), models[2].top])
    d.arrow([b_z.bottom, (7.50, bus_y), (xs[3] + w_m / 2, bus_y), models[3].top])

    for idx, m in enumerate(models):
        d.arrow([m.bottom, b_opt.port("top", (m.cx - b_opt.x) / b_opt.w)])

    d.legend(["data", "proc", "model"], y=0.24, fontsize=9.2)
    return d.validate_and_save()


def draw_cay_tong_quat() -> tuple[Path, int, int]:
    d = Diagram("cay_tong_quat", width_cm=15.0, height_cm=11.6)

    # Tầng 0: Nút gốc (#0) - tất cả nút chia dùng cùng kiểu "Nút chia"
    n0 = d.box(
        4.60,
        9.60,
        5.80,
        1.70,
        "Nút gốc (#0)\nĐặt trước ≤ 14,5 ngày?\nn = 61.051 · hủy 27,50% · Gini = 0,3988",
        kind="split",
        fontsize=9.2,
    )

    # Tầng 1: 2 nút trong (#1, #2)
    n1 = d.box(
        0.95,
        6.75,
        5.80,
        1.70,
        "Nút trong (#1)\nĐặt trước ≤ 7,5 ngày?\nn = 17.021 · hủy 11,37% · Gini = 0,2016",
        kind="split",
        fontsize=9.2,
    )
    n2 = d.box(
        8.25,
        6.75,
        5.80,
        1.70,
        "Nút trong (#2)\nPhân khúc Online TA?\nn = 44.030 · hủy 33,74% · Gini = 0,4471",
        kind="split",
        fontsize=9.2,
    )

    # Tầng 2: 4 nút chia tiếp tới lá ở tầng 4 (#3, #4, #17, #18)
    l_xs = [0.16, 3.86, 7.56, 11.26]
    l_w = 3.58
    l_texts = [
        "Nút trong (#3)\nKhách từ PRT?\nn = 12.644 · hủy 8,23%\nGini = 0,1511\n→ chia tiếp tới lá",
        "Nút trong (#4)\nCó yêu cầu đặc biệt?\nn = 4.377 · hủy 20,45%\nGini = 0,3253\n→ chia tiếp tới lá",
        "Nút trong (#17)\nKhách từ PRT?\nn = 16.111 · hủy 20,00%\nGini = 0,3200\n→ chia tiếp tới lá",
        "Nút trong (#18)\nCó yêu cầu đặc biệt?\nn = 27.919 · hủy 41,67%\nGini = 0,4861\n→ chia tiếp tới lá",
    ]
    l2_boxes: list[BoxRef] = []
    for x, txt in zip(l_xs, l_texts):
        l2_boxes.append(d.box(x, 2.85, l_w, 2.60, txt, kind="split", fontsize=9.2, linespacing=1.18))

    # Ô giải thích lá cuối cây (dòng đầu in đậm hoàn chỉnh)
    leaf_ex = d.box(
        0.70,
        0.75,
        13.60,
        1.35,
        "Lá (dừng chia ở tầng 4)\nLưu phân bố lớp tại lá, tính tỷ lệ hủy và chọn nhãn chiếm đa số",
        kind="result",
        fontsize=9.2,
    )

    d.arrow([n0.port("bottom", 0.28), n1.top], label="Có", label_pos=(4.45, 9.20), is_tree_branch=True)
    d.arrow([n0.port("bottom", 0.72), n2.top], label="Không", label_pos=(10.75, 9.20), is_tree_branch=True)

    d.arrow([n1.port("bottom", 0.28), l2_boxes[0].top], label="Có", label_pos=(1.88, 6.25), is_tree_branch=True)
    d.arrow([n1.port("bottom", 0.72), l2_boxes[1].top], label="Không", label_pos=(6.05, 6.25), is_tree_branch=True)

    d.arrow([n2.port("bottom", 0.28), l2_boxes[2].top], label="Không", label_pos=(8.98, 6.25), is_tree_branch=True)
    d.arrow([n2.port("bottom", 0.72), l2_boxes[3].top], label="Có", label_pos=(13.15, 6.25), is_tree_branch=True)

    for b in l2_boxes:
        d.arrow([b.bottom, (b.cx, leaf_ex.y + leaf_ex.h)], ls="--", color="#64748B")

    d.legend(["split", "result"], y=0.28, fontsize=9.2)
    return d.validate_and_save()


def draw_bagging() -> tuple[Path, int, int]:
    d = Diagram("bagging", width_cm=15.0, height_cm=8.4)

    b_train = d.box(
        0.14,
        3.10,
        2.96,
        2.50,
        "Dữ liệu huấn luyện\nN mẫu, d đặc trưng",
        kind="data",
        fontsize=9.2,
    )

    # Căn giữa hàng giữa với b_train (cy = 4.35); khe cột gấp >= 0.80 cm
    ys = [6.00, 3.55, 0.85]
    labels_b = ["Bootstrap 1\nRút N mẫu có hoàn lại", "Bootstrap 2\nRút N mẫu có hoàn lại", "Bootstrap T\nRút N mẫu có hoàn lại"]
    labels_t = [
        "Decision Tree 1\nChọn m cột mỗi nút\nChia nhánh theo Gini",
        "Decision Tree 2\nChọn m cột mỗi nút\nChia nhánh theo Gini",
        "Decision Tree T\nChọn m cột mỗi nút\nChia nhánh theo Gini",
    ]
    b_boots: list[BoxRef] = []
    b_trees: list[BoxRef] = []
    for y, lb, lt in zip(ys, labels_b, labels_t):
        bb = d.box(3.92, y, 3.25, 1.60, lb, kind="data", fontsize=9.2)
        bt = d.box(7.45, y, 3.25, 1.60, lt, kind="model", fontsize=9.2)
        b_boots.append(bb)
        b_trees.append(bt)

    for dy in (2.82, 2.98, 3.14):
        d.ax.scatter([5.54, 9.07], [dy, dy], s=8, color="#475569", zorder=4)

    b_agg = d.box(
        11.52,
        2.75,
        3.34,
        3.20,
        "Gộp kết quả T cây\nHard Voting: phiếu bầu\nSoft Voting: trung bình\nxác suất ở lá\n→ Nhãn và xác suất",
        kind="result",
        fontsize=9.2,
    )

    for idx, (bb, bt) in enumerate(zip(b_boots, b_trees)):
        if idx == 1:
            d.arrow([b_train.right, bb.left])
            d.arrow([bb.right, bt.left])
            d.arrow([bt.right, b_agg.left])
        else:
            d.arrow([b_train.right, (3.51, b_train.cy), (3.51, bb.cy), bb.left])
            d.arrow([bb.right, bt.left])
            d.arrow([bt.right, (11.11, bt.cy), (11.11, b_agg.cy), b_agg.left])

    d.legend(["data", "model", "result"], y=0.28, fontsize=9.2)
    return d.validate_and_save()


def draw_kien_truc() -> tuple[Path, int, int]:
    d = Diagram("kien_truc", width_cm=15.0, height_cm=9.9)

    xs = [0.15, 3.38, 6.96, 11.45]
    ws = [2.95, 3.30, 4.22, 3.40]

    rows_y = [7.15, 4.00, 0.90]
    rh = 2.40

    data_txt = [
        "Đơn đặt phòng\n87.211 đơn (44 cột)\nChia 70 / 15 / 15",
        "Bảng theo đêm\n1.537 dòng × 22 cột\nĐơn gốc và dự báo\nxác suất hủy",
        "Dữ liệu đánh giá\n150.000 × 5 cột\n105.000 / 22.500\n/ 22.500",
    ]
    feat_txt = [
        "Đặc trưng bảng đơn\n94 cột (xác suất hủy)\n69 cột (thời điểm,\nluật rủi ro hủy)",
        "Đặc trưng bảng đêm\n27 cột: chuẩn hóa 6 số\nvà One-hot 3 cột lịch,\nkhách sạn",
        "Đặc trưng văn bản\nTF-IDF 10.000 từ và\ncụm hai từ; 4 từ điển\ncho mô hình số sao",
    ]
    model_txt = [
        "2 Random Forest, Cây luật\nSigmoid, 2 ngưỡng rủi ro\n16 lá → hành động",
        "3 Ridge (mốc 7, 14, 30)\nÁp sức chứa C (99%)\nvà biên an toàn B (90%)",
        "Logistic, Softmax, Lasso\nNgưỡng khẩn 0,2016\nCắt số sao về [1; 5]",
    ]
    app_txt = [
        "Quản lý đơn đặt\nĐơn sắp đến và\nKiểm tra một đơn",
        "Công suất phòng\nSố đơn có thể\nnhận thêm (30 đêm)",
        "Phân tích đánh giá\nTổng hợp đánh giá và\nKiểm tra một đánh giá",
    ]

    grid: list[list[BoxRef]] = []
    for r_idx, y in enumerate(rows_y):
        b0 = d.box(xs[0], y, ws[0], rh, data_txt[r_idx], kind="data", fontsize=9.2)
        b1 = d.box(xs[1], y, ws[1], rh, feat_txt[r_idx], kind="proc", fontsize=9.2)
        b2 = d.box(xs[2], y, ws[2], rh, model_txt[r_idx], kind="model", fontsize=9.2)
        b3 = d.box(xs[3], y, ws[3], rh, app_txt[r_idx], kind="result", fontsize=9.2)
        grid.append([b0, b1, b2, b3])
        d.arrow([b0.right, b1.left])
        d.arrow([b1.right, b2.left])
        d.arrow([b2.right, b3.left])

    # Nhánh phụ: xác suất hủy từ mô hình đơn đi vào bảng theo đêm qua khe trống giữa hàng 1 và hàng 2
    p_src = grid[0][2].port("bottom", 0.25)
    p_dst = grid[1][0].top
    d.arrow(
        [p_src, (p_src[0], 6.78), (p_dst[0], 6.78), p_dst],
        label="xác suất hủy",
        label_pos=(4.85, 6.78),
        ls="--",
    )

    d.legend(["data", "proc", "model", "result"], y=0.28, fontsize=9.2)
    return d.validate_and_save()


def draw_phu_thuoc() -> tuple[Path, int, int]:
    d = Diagram("phu_thuoc", width_cm=15.0, height_cm=11.0)

    # Nhánh đơn và đêm (trên); căn m_time.cy == p_risk.cy = 6.90
    m_prob = d.box(0.18, 8.70, 3.60, 1.70, "Mô hình xác suất hủy\nRandom Forest\n→ xác suất hủy, rủi ro", kind="model", fontsize=9.2)
    m_time = d.box(0.18, 6.05, 3.60, 1.70, "Mô hình thời điểm hủy\nRandom Forest\n→ P(Sát ngày | hủy)", kind="model", fontsize=9.2)
    m_rule = d.box(0.18, 4.00, 3.60, 1.60, "Cây luật rủi ro hủy\nDecision Tree\n→ chỉ số lá, hành động", kind="model", fontsize=9.2)

    m_ridge = d.box(5.30, 8.70, 4.30, 1.70, "3 mô hình Ridge (7, 14, 30)\nNhận số hủy dự kiến\n→ dự báo phòng có khách", kind="model", fontsize=9.2)
    p_risk = d.box(
        5.30,
        5.90,
        4.30,
        2.00,
        "Tính tiền và doanh thu\nDoanh thu kỳ vọng = (1 − p)V\nĐơn cọc không hoàn lại:\ntiền có thể mất = 0",
        kind="proc",
        fontsize=9.2,
    )

    r_occ = d.box(10.50, 8.70, 4.32, 1.70, "Số đơn có thể nhận thêm\nSức chứa C, biên an toàn B\ncho 30 đêm tới", kind="result", fontsize=9.2)
    r_book = d.box(10.50, 4.70, 4.32, 2.75, "Bảng đơn sắp đến\nXếp giảm dần theo\ntiền có thể mất và\nhành động giữ khách", kind="result", fontsize=9.2)

    # Nhánh đánh giá (độc lập, dưới)
    m_urg = d.box(0.18, 2.05, 4.20, 1.60, "Mô hình đánh giá khẩn\nLogistic Regression\n→ xác suất khẩn", kind="model", fontsize=9.2)
    m_sent = d.box(4.68, 2.05, 5.02, 1.60, "Mô hình cảm xúc\nSoftmax Regression\n→ nhãn cảm xúc", kind="model", fontsize=9.2)
    m_star = d.box(10.00, 2.05, 4.82, 1.60, "Mô hình số sao\nLasso Regression\n→ số sao ước tính [1; 5]", kind="model", fontsize=9.2)

    r_rev = d.box(
        0.75,
        0.65,
        13.50,
        1.05,
        "Trang Tổng hợp đánh giá: danh sách cần phản hồi gấp (≥ 0,2016), tỷ lệ cảm xúc và số sao",
        kind="result",
        fontsize=9.2,
    )

    # Mũi tên nhánh đơn/đêm (vuông góc tuyệt đối, khe cột gấp >= 0.8 cm)
    d.arrow([m_prob.right, m_ridge.left], label="số hủy\ndự kiến", label_pos=(4.54, 9.68), va="bottom")
    p_prob_bot = m_prob.port("bottom", 0.72)
    p_risk_top = p_risk.port("top", 0.20)
    d.arrow([p_prob_bot, (p_prob_bot[0], 8.28), (p_risk_top[0], 8.28), p_risk_top])
    d.arrow([m_time.right, p_risk.left])
    d.arrow([m_ridge.right, r_occ.left])
    d.arrow([p_risk.right, (10.06, p_risk.cy), (10.06, r_book.port("left", 0.80)[1]), r_book.port("left", 0.80)])
    d.arrow([m_rule.right, (10.06, m_rule.cy), (10.06, r_book.port("left", 0.20)[1]), r_book.port("left", 0.20)])

    # Mũi tên nhánh đánh giá
    d.arrow([m_urg.bottom, (m_urg.cx, r_rev.y + r_rev.h)])
    d.arrow([m_sent.bottom, (m_sent.cx, r_rev.y + r_rev.h)])
    d.arrow([m_star.bottom, (m_star.cx, r_rev.y + r_rev.h)])

    d.legend(["proc", "model", "result"], y=0.25, fontsize=9.2)
    return d.validate_and_save()


def draw_vong_doi() -> tuple[Path, int, int]:
    d = Diagram("vong_doi", width_cm=15.0, height_cm=9.6)

    # Hàng trên (trái -> phải): Train -> Validate -> Chọn cấu hình
    b_split = d.box(0.15, 6.55, 3.15, 2.00, "Dữ liệu đã chia tập\nTrain và Validation\n(không dùng tập test)", kind="data", fontsize=9.2)
    b_fit = d.box(3.58, 6.55, 3.45, 2.00, "Huấn luyện ứng viên\nTiền xử lý, mô hình;\nlưu bản chạy", kind="proc", fontsize=9.2)
    b_val = d.box(7.30, 6.55, 3.35, 2.00, "Chấm validation\nTính chỉ số chính\nCảnh báo overfitting", kind="proc", fontsize=9.2)
    d_pick = d.diamond(12.90, 7.55, 3.90, 2.45, "Chọn cấu hình\ntốt nhất?", fontsize=9.2)

    # Hàng dưới: khe b_final -> b_cache/b_app = 10.22 - 9.35 = 0.87 cm >= 0.8 cm
    b_post = d.box(
        0.18,
        2.35,
        5.25,
        2.35,
        "Hậu xử lý (mô hình chính)\nSigmoid, 2 ngưỡng rủi ro, 16 lá,\nngưỡng khẩn, sức chứa C,\nbiên an toàn B",
        kind="proc",
        fontsize=9.2,
    )
    b_final = d.box(
        5.75,
        2.55,
        3.60,
        1.95,
        "Chốt mô hình cuối\nLưu mô hình và tham số\nvận hành",
        kind="model",
        fontsize=9.2,
    )
    b_cache = d.box(
        10.22,
        3.60,
        4.62,
        1.55,
        "Xóa đệm bảng đêm\nChỉ xóa khi chốt lại xác suất hủy\nđể dựng lại bảng",
        kind="proc",
        fontsize=9.2,
    )
    b_app = d.box(
        10.22,
        1.30,
        4.62,
        1.45,
        "Sẵn sàng suy luận\nNạp vào ứng dụng vận hành",
        kind="result",
        fontsize=9.2,
    )

    d.arrow([b_split.right, b_fit.left])
    d.arrow([b_fit.right, b_val.left])
    d.arrow([b_val.right, d_pick.left])

    # Vòng lặp thử cấu hình khác (đi lên trên hàng 1)
    d.arrow([d_pick.top, (d_pick.cx, 9.15), (b_fit.cx, 9.15), b_fit.top], label="Thử tiếp", label_pos=(9.10, 9.15))

    # Đã chọn -> xuống hàng dưới, thẳng đứng vào b_post.top
    d.arrow(
        [d_pick.bottom, (d_pick.cx, 5.65), (b_post.cx, 5.65), b_post.top],
        label="Đã chọn",
        label_pos=(8.20, 5.65),
    )

    d.arrow([b_post.right, b_final.left])
    p_fin_top = b_final.port("right", 0.72)
    p_fin_bot = b_final.port("right", 0.28)
    d.arrow([p_fin_top, (9.78, p_fin_top[1]), (9.78, b_cache.cy), b_cache.left])
    d.arrow([p_fin_bot, (9.78, p_fin_bot[1]), (9.78, b_app.cy), b_app.left])
    d.arrow([b_cache.bottom, b_app.top], ls="--", color="#64748B")

    d.legend(["data", "proc", "model", "decision", "result"], y=0.30, fontsize=9.2)
    return d.validate_and_save()


def draw_rf_xac_suat_huy() -> tuple[Path, int, int]:
    d = Diagram("rf_xac_suat_huy", width_cm=15.0, height_cm=7.6)

    b_in = d.box(
        0.15,
        4.50,
        3.50,
        2.80,
        "Đơn đặt phòng train\n61.051 đơn · 25 cột\n44.259 giữ / 16.792 hủy\n(tỷ lệ hủy 27,50%)",
        kind="data",
        fontsize=9.2,
    )
    b_prep = d.box(
        3.95,
        4.50,
        3.10,
        2.80,
        "Mã hóa đặc trưng\n15 cột số giữ nguyên\n79 cột One-hot\n= 94 đặc trưng",
        kind="proc",
        fontsize=9.2,
    )
    b_rf = d.box(
        7.35,
        4.50,
        3.85,
        2.80,
        "Random Forest (100 cây)\n31/94 cột mỗi nút\nKhông giới hạn độ sâu\nCân bằng lớp\nHard Voting",
        kind="model",
        fontsize=9.2,
    )
    b_cal = d.box(
        11.50,
        4.50,
        3.35,
        2.80,
        "Sigmoid Calibration\nHiệu chỉnh trên\n13.090 đơn validation\nXác suất trung bình\n0,3515 → 0,2750",
        kind="proc",
        fontsize=9.2,
    )

    d_thr = d.diamond(5.20, 2.20, 5.60, 2.55, "So sánh xác suất hủy\nvới 2 ngưỡng rủi ro", fontsize=9.2)

    r_low = d.box(10.15, 3.05, 4.67, 0.90, "≤ 0,2557 → Rủi ro Thấp", kind="result", fontsize=9.2)
    r_mid = d.box(10.15, 1.625, 4.67, 1.15, "0,2557 < p < 0,6538\n→ Rủi ro Trung bình", kind="result", fontsize=9.2)
    r_high = d.box(10.15, 0.50, 4.67, 0.90, "≥ 0,6538 → Rủi ro Cao", kind="result", fontsize=9.2)

    d.arrow([b_in.right, b_prep.left])
    d.arrow([b_prep.right, b_rf.left])
    d.arrow([b_rf.right, b_cal.left])

    # Từ b_cal xuống d_thr qua khoảng trống giữa 2 hàng (thẳng tuyệt đối)
    d.arrow(
        [b_cal.bottom, (b_cal.cx, 4.02), (d_thr.cx, 4.02), d_thr.top],
        label="xác suất hủy",
        label_pos=(9.20, 4.02),
    )

    d.arrow([d_thr.right, (9.10, 2.20), (9.10, 3.50), r_low.left])
    d.arrow([d_thr.right, r_mid.left])
    d.arrow([d_thr.right, (9.10, 2.20), (9.10, 0.95), r_high.left])

    d.legend(["data", "proc", "model", "decision", "result"], y=0.24, fontsize=9.2)
    return d.validate_and_save()


def draw_rf_thoi_diem_huy() -> tuple[Path, int, int]:
    d = Diagram("rf_thoi_diem_huy", width_cm=15.0, height_cm=8.1)

    b_in = d.box(
        0.15,
        2.80,
        3.40,
        2.90,
        "Đơn đã hủy (train)\n16.792 đơn · 20 cột\nSớm 8.985 · Vừa 4.493\nSát ngày 3.314",
        kind="data",
        fontsize=9.2,
    )
    b_prep = d.box(
        3.82,
        2.80,
        2.85,
        2.90,
        "Mã hóa đặc trưng\n11 cột số và\n58 cột One-hot\n= 69 đặc trưng",
        kind="proc",
        fontsize=9.2,
    )
    b_rf = d.box(
        6.94,
        2.80,
        3.15,
        2.90,
        "Random Forest\n100 cây · 22/69 cột\nĐộ sâu ≤ 12\nCân bằng lớp\nSoft Voting (3 lớp)",
        kind="model",
        fontsize=9.2,
    )

    # Khe b_rf -> cột phải = 10.92 - 10.09 = 0.83 cm >= 0.8 cm
    r_lbl = d.box(
        10.92,
        5.05,
        3.93,
        2.75,
        "Nhãn thời điểm hủy\nLấy theo xác suất thô\nlớn nhất (chưa hiệu chỉnh)\nSớm / Vừa / Sát ngày\nmacro-F1\nvalidation = 0,6985",
        kind="result",
        fontsize=9.2,
    )

    b_cal = d.box(
        10.92,
        2.75,
        3.93,
        1.85,
        "Sigmoid Calibration 3 lớp\nHiệu chỉnh 3.600 đơn\nvalidation · tổng = 1",
        kind="proc",
        fontsize=9.2,
    )
    r_money = d.box(
        10.92,
        0.55,
        3.93,
        1.90,
        "P(Sát ngày | hủy)\nDùng tính tiền có thể mất\nđơn cọc không hoàn lại:\ntiền có thể mất = 0",
        kind="result",
        fontsize=9.2,
    )

    d.arrow([b_in.right, b_prep.left])
    d.arrow([b_prep.right, b_rf.left])

    p_rf_top = b_rf.port("right", 0.72)
    p_rf_bot = b_rf.port("right", 0.28)
    d.arrow([p_rf_top, (10.50, p_rf_top[1]), (10.50, r_lbl.cy), r_lbl.left])
    d.arrow([p_rf_bot, (10.50, p_rf_bot[1]), (10.50, b_cal.cy), b_cal.left])
    d.arrow([b_cal.bottom, r_money.top])

    d.legend(["data", "proc", "model", "result"], y=0.26, x_center=5.2, fontsize=9.2)
    return d.validate_and_save()


def draw_cay_luat() -> tuple[Path, int, int]:
    """Cây luật rủi ro hủy đầy đủ 15 nút chia và 16 lá (trái -> phải)."""
    d = Diagram("cay_luat", width_cm=15.0, height_cm=27.8)

    # 16 lá theo đúng thứ tự trái->phải của cây nhị phân trong A.md
    leaves_spec = [
        (7, "4.542", "3,96%", "leaf_low", "Thấp"),
        (8, "1.557", "9,96%", "leaf_med", "Trung bình"),
        (9, "5.173", "12,68%", "leaf_med", "Trung bình"),
        (10, "1.372", "3,64%", "leaf_low", "Thấp"),
        (13, "1.202", "16,31%", "leaf_med", "Trung bình"),
        (14, "846", "41,37%", "leaf_med", "Trung bình"),
        (15, "1.997", "13,47%", "leaf_med", "Trung bình"),
        (16, "332", "24,10%", "leaf_med", "Trung bình"),
        (21, "7.537", "0,73%", "leaf_low", "Thấp"),
        (22, "2.672", "15,87%", "leaf_med", "Trung bình"),
        (23, "5.240", "40,00%", "leaf_med", "Trung bình"),
        (24, "662", "97,73%", "leaf_high", "Cao"),
        (27, "579", "23,83%", "leaf_med", "Trung bình"),
        (28, "9.505", "64,88%", "leaf_med", "Trung bình"),
        (29, "14.531", "25,30%", "leaf_med", "Trung bình"),
        (30, "3.304", "50,00%", "leaf_med", "Trung bình"),
    ]

    # 15 nút chia: node_id -> (cond, n_str, rate_str, left_id, right_id, top_lbl, bot_lbl)
    # Nhánh trên = <= ngưỡng, nhánh dưới = > ngưỡng
    splits_spec = {
        0: ("Đặt trước\n≤ 14,5 ngày?", "61.051", "27,50%", 1, 2, "Có", "Không"),
        1: ("Đặt trước\n≤ 7,5 ngày?", "17.021", "11,37%", 3, 4, "Có", "Không"),
        2: ("Phân khúc\nOnline TA?", "44.030", "33,74%", 17, 18, "Không", "Có"),
        3: ("Khách từ PRT?", "12.644", "8,23%", 5, 6, "Không", "Có"),
        4: ("Có yêu cầu\nđặc biệt?", "4.377", "20,45%", 11, 12, "Không", "Có"),
        5: ("Đặt trước\n≤ 4,5 ngày?", "6.099", "5,49%", 7, 8, "Có", "Không"),
        6: ("Từng có đơn\nkhông hủy?", "6.545", "10,79%", 9, 10, "Không", "Có"),
        11: ("Phân khúc\nOnline TA?", "2.048", "26,66%", 13, 14, "Không", "Có"),
        12: ("Gói ăn SC?", "2.329", "14,98%", 15, 16, "Không", "Có"),
        17: ("Khách từ PRT?", "16.111", "20,00%", 19, 20, "Không", "Có"),
        18: ("Có yêu cầu\nđặc biệt?", "27.919", "41,67%", 25, 26, "Không", "Có"),
        19: ("Phân khúc\nDirect?", "10.209", "4,69%", 21, 22, "Không", "Có"),
        20: ("Cọc không\nhoàn lại?", "5.902", "46,48%", 23, 24, "Không", "Có"),
        25: ("Khách lẻ\n(Transient)?", "10.084", "62,52%", 27, 28, "Không", "Có"),
        26: ("Khách từ PRT?", "17.835", "29,88%", 29, 30, "Không", "Có"),
    }

    col_x = [0.14, 2.94, 5.74, 8.54, 11.78]
    col_w = [2.20, 2.20, 2.20, 2.20, 3.08]

    y_top = 26.55
    row_step = 1.62
    leaf_h = 1.15

    node_refs: dict[int, BoxRef] = {}
    node_cy: dict[int, float] = {}

    for idx, (nid, n_str, rate_str, rkind, rtxt) in enumerate(leaves_spec):
        cy = y_top - idx * row_step
        node_cy[nid] = cy
        txt = f"Lá #{nid} · {rtxt}\nn = {n_str} · hủy {rate_str}"
        node_refs[nid] = d.box(
            col_x[4],
            cy - leaf_h / 2.0,
            col_w[4],
            leaf_h,
            txt,
            kind=rkind,
            fontsize=7.6,
            linespacing=1.18,
        )

    depth_nodes = [
        (3, [5, 6, 11, 12, 19, 20, 25, 26]),
        (2, [3, 4, 17, 18]),
        (1, [1, 2]),
        (0, [0]),
    ]
    for depth, nids in depth_nodes:
        for nid in nids:
            cond, n_str, rate_str, lid, rid, _, _ = splits_spec[nid]
            cy = (node_cy[lid] + node_cy[rid]) / 2.0
            node_cy[nid] = cy
            h_cur = 1.92 if "\n" in cond else 1.62
            txt = f"Nút #{nid}\n{cond}\nn = {n_str}\nhủy {rate_str}"
            node_refs[nid] = d.box(
                col_x[depth],
                cy - h_cur / 2.0,
                col_w[depth],
                h_cur,
                txt,
                kind="split",
                fontsize=7.6,
                linespacing=1.15,
            )

    # Vẽ nhánh nối vuông góc và đặt nhãn Có / Không cạnh đường, cách đầu mũi tên >= 0,32 cm
    for depth, nids in depth_nodes:
        x_mid = (col_x[depth] + col_w[depth] + col_x[depth + 1]) / 2.0
        for nid in nids:
            _, _, _, lid, rid, top_lbl, bot_lbl = splits_spec[nid]
            p_ref = node_refs[nid]
            l_ref = node_refs[lid]
            r_ref = node_refs[rid]

            if depth == 3:
                lx = col_x[depth + 1] - 0.34
                ly_pos = (lx, max(l_ref.cy + 0.25, p_ref.y + p_ref.h + 0.16))
                ry_pos = (lx, min(r_ref.cy - 0.25, p_ref.y - 0.16))
            else:
                lx = col_x[depth + 1] - 0.34
                ly_pos = (lx, l_ref.cy + 0.25)
                ry_pos = (lx, r_ref.cy - 0.25)

            d.arrow(
                [p_ref.port("right", 0.66), (x_mid, p_ref.port("right", 0.66)[1]), (x_mid, l_ref.cy), l_ref.left],
                label=top_lbl,
                label_pos=ly_pos,
                ha="right",
                fontsize=7.6,
            )
            d.arrow(
                [p_ref.port("right", 0.34), (x_mid, p_ref.port("right", 0.34)[1]), (x_mid, r_ref.cy), r_ref.left],
                label=bot_lbl,
                label_pos=ry_pos,
                ha="right",
                fontsize=7.6,
            )

    d.legend(["leaf_low", "leaf_med", "leaf_high", "split"], y=1.35, fontsize=8.0)
    d.note(
        7.50,
        0.58,
        "Thấp (≤ 7%): Không cần hành động  |  Trung bình: Gửi email / SMS nhắc xác nhận\nCao (≥ 80%): Liên hệ trưởng đoàn / đại lý  |  Hủy: tỷ lệ đơn hủy trong tập train",
        fontsize=7.6,
        color="#1F2937",
    )
    return d.validate_and_save()


def draw_moc_thoi_gian() -> tuple[Path, int, int]:
    d = Diagram("moc_thoi_gian", width_cm=15.0, height_cm=12.4)

    t_x0, t_x1 = 0.45, 7.95
    d_start = 0  # 2016-06-01
    d_end = 43   # 2016-07-14

    def day_to_x(day_idx: float) -> float:
        return t_x0 + (day_idx - d_start) / (d_end - d_start) * (t_x1 - t_x0)

    x_cut = day_to_x(32)
    x_d = day_to_x(39)

    y_axis = 2.65
    y_top_line = 11.40

    d.ax.axvspan(day_to_x(39), day_to_x(40), ymin=y_axis / d.height_cm, ymax=y_top_line / d.height_cm, color="#FEF3C7", zorder=1)
    d.ax.plot([x_cut, x_cut], [y_axis, y_top_line], color="#B91C1C", linestyle="--", linewidth=1.4, zorder=2)
    d.ax.plot([x_d, x_d], [y_axis, y_top_line], color="#1D4ED8", linestyle="-", linewidth=1.5, zorder=2)

    d.note(x_cut - 0.14, 11.80, "Mốc xét t = d − 7\n(03/07/2016)", fontsize=9.2, ha="right", color="#991B1B")
    d.note(x_d + 0.14, 11.80, "Đêm mục tiêu d\n(10/07/2016)", fontsize=9.2, ha="left", color="#1E40AF")

    # Trục thời gian đáy (không phải mũi tên nối ô)
    d.arrow([(t_x0 - 0.15, y_axis), (t_x1 + 0.15, y_axis)], color="#1F2937", lw=1.3, check_endpoints=False)
    for tick_day, lbl in [(0, "01/06"), (14, "15/06"), (24, "25/06"), (32, "03/07"), (39, "10/07")]:
        tx = day_to_x(tick_day)
        d.ax.plot([tx, tx], [y_axis - 0.08, y_axis + 0.08], color="#1F2937", lw=1.1, zorder=2)
        d.note(tx, y_axis - 0.30, lbl, fontsize=9.2, color="#334155")

    examples = [
        {
            "title": "Đơn 1 (ví dụ minh họa)",
            "book": 19,
            "arr": 38,
            "dep": 41,
            "cancel": None,
            "res": "Số phòng đang giữ: Có (+1)\nSố hủy dự kiến: Có (+0,25)\nĐặt ≤ 03/07, chưa hủy, đến sau 03/07",
            "kind": "model",
        },
        {
            "title": "Đơn 2 (ví dụ minh họa)",
            "book": 0,
            "arr": 39,
            "dep": 41,
            "cancel": 30,
            "res": "Số phòng đang giữ: Không (0)\nSố hủy dự kiến: Không (0)\nĐã hủy trước mốc 03/07 (ngày 01/07)",
            "kind": "data",
        },
        {
            "title": "Đơn 3 (ví dụ minh họa)",
            "book": 14,
            "arr": 39,
            "dep": 40,
            "cancel": 32,
            "res": "Số phòng đang giữ: Có (+1)\nSố hủy dự kiến: Có (+0,60)\nHủy đúng ngày 03/07 (không < mốc t)",
            "kind": "model",
        },
        {
            "title": "Đơn 4 (ví dụ minh họa)",
            "book": 24,
            "arr": 32,
            "dep": 42,
            "cancel": None,
            "res": "Số phòng đang giữ: Có (+1)\nSố hủy dự kiến: Không (0)\nGiữ đêm 10/07 nhưng đã đến từ 03/07",
            "kind": "proc",
        },
        {
            "title": "Đơn 5 (ví dụ minh họa)",
            "book": 35,
            "arr": 39,
            "dep": 41,
            "cancel": None,
            "res": "Số phòng đang giữ: Không (0)\nSố hủy dự kiến: Không (0)\nĐặt ngày 06/07, sau mốc xét 03/07",
            "kind": "data",
        },
    ]

    row_ys = [10.45, 8.72, 6.99, 5.26, 3.53]
    for y_row, ex in zip(row_ys, examples):
        bx = day_to_x(ex["book"])
        ax_ = day_to_x(ex["arr"])
        dx_ = day_to_x(ex["dep"])
        d.ax.plot([bx, ax_], [y_row, y_row], color="#64748B", lw=1.4, linestyle=":", zorder=2)
        d.ax.plot([ax_, dx_], [y_row, y_row], color="#1E40AF", lw=4.5, solid_capstyle="butt", zorder=3)
        d.ax.scatter([bx], [y_row], s=28, color="#0F172A", zorder=4)
        if ex["cancel"] is not None:
            cx_ = day_to_x(ex["cancel"])
            d.ax.scatter([cx_], [y_row], s=55, marker="x", color="#DC2626", linewidths=1.8, zorder=5)

        d.note(t_x0, y_row + 0.34, ex["title"], fontsize=9.2, ha="left", color="#111827")
        d.box(8.20, y_row - 0.68, 6.62, 1.52, ex["res"], kind=str(ex["kind"]), fontsize=9.2, bold_first_line=True)

    d.ax.scatter([1.55], [1.95], s=28, color="#0F172A", zorder=4)
    d.note(1.78, 1.95, "Ngày đặt", fontsize=9.2, ha="left", color="#334155")
    d.ax.plot([3.20, 3.75], [1.95, 1.95], color="#1E40AF", lw=4.0, solid_capstyle="butt", zorder=3)
    d.note(3.90, 1.95, "Lưu trú", fontsize=9.2, ha="left", color="#334155")
    d.ax.scatter([5.25], [1.95], s=50, marker="x", color="#DC2626", linewidths=1.8, zorder=5)
    d.note(5.52, 1.95, "Ngày hủy (ví dụ minh họa)", fontsize=9.2, ha="left", color="#334155")
    d.box(
        0.22,
        0.18,
        14.58,
        1.48,
        "Tổng ví dụ đêm 10/07 (k = 7): số phòng đang giữ = 3 (Đơn 1, 3, 4) · số hủy dự kiến = 0,85\nĐơn đã hủy trước mốc t không được đếm. Khách đã đến từ mốc t trở về trước\nvẫn được đếm là đang giữ phòng nhưng không tính vào số hủy dự kiến.",
        kind="result",
        fontsize=9.2,
        bold_first_line=True,
        linespacing=1.18,
    )
    return d.validate_and_save()


def draw_ridge_du_bao() -> tuple[Path, int, int]:
    d = Diagram("ridge_du_bao", width_cm=15.0, height_cm=7.8)

    b_in = d.box(
        0.15,
        2.75,
        3.02,
        3.20,
        "Dữ liệu theo đêm\n807 mẫu train\n362 mẫu validation\nSố phòng đang giữ\nSố hủy dự kiến\nLịch và khách sạn",
        kind="data",
        fontsize=9.2,
        linespacing=1.16,
    )
    b_prep = d.box(
        3.38,
        2.75,
        2.64,
        3.20,
        "Tiền xử lý đêm\nChuẩn hóa 6 cột\nOne-hot 21 cột\n= 27 đặc trưng",
        kind="proc",
        fontsize=9.2,
    )

    # Khe gấp hai bên >= 0.80 cm; căn giữa m14 với b_prep (cy = 4.35)
    m7 = d.box(6.82, 5.55, 3.85, 1.95, "Ridge k = 7 (h = 1..13)\nα = 0,03 · 93 epoch\nMAE validation = 7,5915\nbiên an toàn B = 18,78", kind="model", fontsize=9.2, linespacing=1.18)
    m14 = d.box(6.82, 3.375, 3.85, 1.95, "Ridge k = 14 (h = 14..29)\nα = 0,03 · 93 epoch\nMAE validation = 9,9171\nbiên an toàn B = 23,67", kind="model", fontsize=9.2, linespacing=1.18)
    m30 = d.box(6.82, 1.20, 3.85, 1.95, "Ridge k = 30 (h = 30)\nα = 0,1 · 43 epoch\nMAE validation = 14,3926\nbiên an toàn B = 35,94", kind="model", fontsize=9.2, linespacing=1.18)

    b_cap = d.box(
        11.47,
        4.55,
        3.38,
        2.75,
        "Áp sức chứa và biên\nSức chứa C (99%):\nCity 225 · Resort 184\nBiên an toàn B (90%)",
        kind="proc",
        fontsize=9.2,
    )
    b_out = d.box(
        11.47,
        1.30,
        3.38,
        2.75,
        "Kết quả mỗi đêm\nSố đơn có thể nhận\nthêm = C − dự báo − B\n(làm tròn xuống, ≥ 0)\ncho 30 đêm tới",
        kind="result",
        fontsize=9.2,
        linespacing=1.18,
    )

    d.arrow([b_in.right, b_prep.left])
    d.arrow([b_prep.right, (6.47, b_prep.cy), (6.47, m7.cy), m7.left])
    d.arrow([b_prep.right, m14.left])
    d.arrow([b_prep.right, (6.47, b_prep.cy), (6.47, m30.cy), m30.left])

    d.arrow([m7.right, (11.07, m7.cy), (11.07, b_cap.port("left", 0.78)[1]), b_cap.port("left", 0.78)])
    d.arrow([m14.right, (11.07, m14.cy), (11.07, b_cap.port("left", 0.50)[1]), b_cap.port("left", 0.50)])
    d.arrow([m30.right, (11.07, m30.cy), (11.07, b_cap.port("left", 0.22)[1]), b_cap.port("left", 0.22)])

    d.arrow([b_cap.bottom, b_out.top])

    d.note(7.50, 0.75, "Lưu ý: Với tầm h < 7 ngày, hệ thống dùng mô hình k = 7 kết hợp số phòng đang giữ ở ngày xét", fontsize=9.2, color="#334155")
    d.legend(["data", "proc", "model", "result"], y=0.25, fontsize=9.2)
    return d.validate_and_save()


def draw_logistic_khan() -> tuple[Path, int, int]:
    d = Diagram("logistic_khan", width_cm=15.0, height_cm=7.75)

    b_in = d.box(
        0.15,
        4.70,
        3.45,
        2.75,
        "Đánh giá khách hàng\n105.000 train\n22.500 validation\nKhẩn ≤ 2 sao (13,41%)",
        kind="data",
        fontsize=9.2,
    )
    b_norm = d.box(
        3.86,
        4.70,
        3.15,
        2.75,
        "Chuẩn hóa văn bản\nChữ thường, sửa mã,\nquy chuẩn phủ định,\nbỏ ký tự rác",
        kind="proc",
        fontsize=9.2,
    )
    b_tfidf = d.box(
        7.27,
        4.70,
        3.48,
        2.75,
        "Biểu diễn TF-IDF\n10.000 từ và cụm hai từ\nTần suất tối thiểu 2\nCo log tần suất · L2",
        kind="proc",
        fontsize=9.2,
    )
    b_mod = d.box(
        11.01,
        4.70,
        3.84,
        2.75,
        "Logistic Regression\nPhạt L2 (α = 10⁻⁵)\nLearning rate thích ứng\n0,5 · 103 epoch",
        kind="model",
        fontsize=9.2,
    )

    d_thr = d.diamond(
        4.45,
        2.00,
        5.50,
        2.50,
        "xác suất khẩn\n≥ 0,2016?\n(recall 0,90)",
        fontsize=9.2,
    )
    r_yes = d.box(
        10.00,
        2.15,
        4.82,
        1.55,
        "Cần phản hồi gấp\nValidation: recall 0,9002\nprecision 0,6722 · cờ 17,95%",
        kind="result",
        fontsize=9.2,
    )
    r_no = d.box(
        10.00,
        0.68,
        4.82,
        1.15,
        "Đánh giá bình thường\nKhông đưa vào danh sách gấp",
        kind="result",
        fontsize=9.2,
    )

    d.arrow([b_in.right, b_norm.left])
    d.arrow([b_norm.right, b_tfidf.left])
    d.arrow([b_tfidf.right, b_mod.left])
    d.arrow([b_mod.bottom, (b_mod.cx, 4.20), (d_thr.cx, 4.20), d_thr.top], label="xác suất khẩn", label_pos=(8.80, 4.20))

    d.arrow([d_thr.right, (8.10, d_thr.cy), (8.10, r_yes.cy), r_yes.left], label="Có", label_pos=(8.85, r_yes.cy + 0.25))
    d.arrow([d_thr.right, (8.10, d_thr.cy), (8.10, r_no.cy), r_no.left], label="Không", label_pos=(8.85, r_no.cy - 0.25))

    d.legend(["data", "proc", "model", "decision", "result"], y=0.25, fontsize=9.2)
    return d.validate_and_save()


def draw_softmax_cam_xuc() -> tuple[Path, int, int]:
    d = Diagram("softmax_cam_xuc", width_cm=15.0, height_cm=7.0)

    # Cùng y=3.45, h=3.20 -> cy=5.05 thẳng hàng tuyệt đối
    b_in = d.box(
        0.15,
        3.45,
        3.30,
        3.20,
        "Đánh giá và cảm xúc\n105.000 train\n22.500 validation\nTiêu cực (≤ 2)\nTrung lập (= 3)\nTích cực (≥ 4)",
        kind="data",
        fontsize=9.2,
        linespacing=1.18,
    )
    b_prep = d.box(
        3.70,
        3.45,
        3.42,
        3.20,
        "Chuẩn hóa và TF-IDF\n10.000 từ và cụm hai từ\nTần suất tối thiểu 2\nCo log tần suất · L2",
        kind="proc",
        fontsize=9.2,
    )
    b_mod = d.box(
        7.37,
        3.45,
        4.18,
        3.20,
        "Softmax Regression\nPhạt L2 (α = 10⁻⁵) · 89 epoch\nCân bằng trọng số lớp\nLearning rate thích ứng 0,5",
        kind="model",
        fontsize=9.2,
    )
    b_ord = d.box(
        11.80,
        3.45,
        3.05,
        3.20,
        "Tính xác suất 3 lớp\nThứ tự nội bộ:\nTích cực, Tiêu cực,\nTrung lập",
        kind="proc",
        fontsize=9.2,
    )
    r_out = d.box(
        2.50,
        0.75,
        10.00,
        1.70,
        "Nhãn cảm xúc dự đoán: Tiêu cực / Trung lập / Tích cực\nChọn lớp có xác suất lớn nhất · macro-F1 trên validation = 0,7325",
        kind="result",
        fontsize=9.4,
    )

    d.arrow([b_in.right, b_prep.left])
    d.arrow([b_prep.right, b_mod.left])
    d.arrow([b_mod.right, b_ord.left])
    d.arrow([b_ord.bottom, (b_ord.cx, 2.95), (r_out.cx, 2.95), r_out.top])

    d.legend(["data", "proc", "model", "result"], y=0.26, fontsize=9.2)
    return d.validate_and_save()


def draw_lasso_so_sao() -> tuple[Path, int, int]:
    d = Diagram("lasso_so_sao", width_cm=15.0, height_cm=7.7)

    b_in = d.box(
        0.15,
        2.95,
        2.90,
        2.70,
        "Đánh giá và số sao\n105.000 train\n22.500 validation\nSố sao 1 đến 5",
        kind="data",
        fontsize=9.2,
    )
    b_norm = d.box(
        3.25,
        2.95,
        3.15,
        2.70,
        "Chuẩn hóa văn bản\nTách từ theo\nmẫu chữ-số",
        kind="proc",
        fontsize=9.2,
    )

    # Khe gấp hai bên >= 0.80 cm
    b_tfidf = d.box(
        7.20,
        4.65,
        3.46,
        2.65,
        "Nhánh TF-IDF\n10.000 từ, cụm hai từ\nTần suất ≥ 2 · L2\nKhông co log tần suất",
        kind="proc",
        fontsize=9.2,
    )
    b_lex = d.box(
        7.20,
        1.45,
        3.46,
        2.85,
        "4 đặc trưng từ điển\n2.006 khen / 4.783 chê:\ntỷ lệ khen, chê, lẫn lộn,\ncân bằng · P99, [-1; 1]",
        kind="proc",
        fontsize=9.2,
    )

    b_mod = d.box(
        11.46,
        3.25,
        3.40,
        3.75,
        "Lasso Regression\nGhép 10.004 đặc trưng\nPhạt L1 (α = 10⁻⁶)\n37 epoch\nSoft-thresholding\nCả 10.004 hệ số ≠ 0",
        kind="model",
        fontsize=9.2,
        linespacing=1.16,
    )
    r_out = d.box(
        11.46,
        0.75,
        3.40,
        1.95,
        "Số sao dự đoán\nCắt đầu ra về [1; 5]\nMAE validation\n= 0,4805",
        kind="result",
        fontsize=9.2,
    )

    d.arrow([b_in.right, b_norm.left])
    d.arrow([b_norm.right, (6.81, b_norm.cy), (6.81, b_tfidf.cy), b_tfidf.left])
    d.arrow([b_norm.right, (6.81, b_norm.cy), (6.81, b_lex.cy), b_lex.left])

    d.arrow([b_tfidf.right, (10.94, b_tfidf.cy), (10.94, b_mod.port("left", 0.72)[1]), b_mod.port("left", 0.72)])
    d.arrow([b_lex.right, (10.94, b_lex.cy), (10.94, b_mod.port("left", 0.28)[1]), b_mod.port("left", 0.28)])
    d.arrow([b_mod.bottom, r_out.top])

    d.legend(["data", "proc", "model", "result"], y=0.25, x_center=5.5, fontsize=9.2)
    return d.validate_and_save()


def draw_luu_do_cay() -> tuple[Path, int, int]:
    d = Diagram("luu_do_cay", width_cm=15.0, height_cm=13.9)

    b_init = d.box(
        3.30,
        12.35,
        8.40,
        1.25,
        "Khởi tạo nút gốc #0\nTính trọng số lớp (nếu cân bằng); đẩy gốc vào ngăn xếp",
        kind="proc",
        fontsize=9.2,
    )
    d_stack = d.diamond(7.50, 10.50, 4.30, 1.90, "Ngăn xếp\ncòn nút?", fontsize=9.2)
    r_done = d.box(
        10.65,
        9.875,
        3.65,
        1.25,
        "Kết thúc dựng cây\nChuẩn hóa độ quan trọng",
        kind="result",
        fontsize=9.2,
    )

    b_pop = d.box(4.55, 8.10, 5.90, 1.00, "Lấy cặp (nút, tập chỉ số) từ ngăn xếp", kind="proc", fontsize=9.2)
    d_stop = d.diamond(
        7.50,
        6.30,
        6.90,
        2.60,
        "Đạt điều kiện dừng?\n(thuần nhất, đủ sâu,\nhoặc quá ít mẫu)",
        fontsize=9.2,
    )
    b_leaf = d.box(0.15, 5.625, 3.10, 1.35, "Giữ nút làm lá\nLưu phân bố trọng số", kind="proc", fontsize=9.2)

    b_cand = d.box(
        3.40,
        3.35,
        8.20,
        1.20,
        "Chọn đặc trưng ứng viên và tìm ngưỡng chia tốt nhất\n(Gini/Entropy Gain, đảm bảo đủ mẫu mỗi lá)",
        kind="proc",
        fontsize=9.2,
    )
    d_gain = d.diamond(
        7.50,
        1.80,
        6.50,
        1.95,
        "Có ngưỡng chia đạt\nmức giảm tối thiểu?",
        fontsize=9.2,
    )
    b_split = d.box(
        11.40,
        1.05,
        3.05,
        1.50,
        "Tạo 2 nút con\n≤ ngưỡng sang trái;\nđẩy phải rồi trái",
        kind="proc",
        fontsize=9.2,
    )

    d.arrow([b_init.bottom, d_stack.top])
    d.arrow([d_stack.right, r_done.left], label="Không", label_pos=(10.13, 10.80))
    d.arrow([d_stack.bottom, b_pop.top], label="Có", label_pos=(7.72, 9.33), ha="left")
    d.arrow([b_pop.bottom, d_stop.top])

    d.arrow([d_stop.left, b_leaf.right], label="Có", label_pos=(3.65, 6.57))
    d.arrow([d_stop.bottom, b_cand.top], label="Không", label_pos=(7.72, 4.78), ha="left")

    d.arrow([b_cand.bottom, d_gain.top])
    d.arrow([d_gain.left, (1.70, 1.80), b_leaf.bottom], label="Không", label_pos=(3.40, 2.08))
    d.arrow([d_gain.right, b_split.left], label="Có", label_pos=(11.03, 2.10))

    # Đường quay lại vòng lặp ngăn xếp: nhánh lá vào cạnh trái, nhánh Tạo 2 nút con đi biên phải vào cạnh trên d_stack
    d.arrow([b_leaf.top, (1.70, d_stack.cy), d_stack.left])
    d.arrow([b_split.right, (14.68, b_split.cy), (14.68, 11.90), (7.50, 11.90), d_stack.top])

    d.legend(["proc", "decision", "result"], y=0.30, fontsize=9.2)
    return d.validate_and_save()


def draw_luu_do_gd() -> tuple[Path, int, int]:
    d = Diagram("luu_do_gd", width_cm=15.0, height_cm=18.0)

    b_init = d.box(
        3.15,
        16.45,
        8.70,
        1.25,
        "Khởi tạo tham số (w = 0, b = 0, vận tốc v = 0)\nChuẩn hóa nhãn y nếu là hồi quy (Ridge / Lasso)",
        kind="proc",
        fontsize=9.2,
    )
    b_ep = d.box(
        2.75,
        14.65,
        9.50,
        1.30,
        "Bắt đầu epoch: xáo trộn và chia batch (≤ 256 mẫu)\nCập nhật Momentum mỗi batch; áp Soft-thresholding nếu có L1",
        kind="proc",
        fontsize=9.2,
    )
    b_obj = d.box(
        3.50,
        13.05,
        8.00,
        1.05,
        "Tính hàm mất mát và hàm mục tiêu cuối epoch",
        kind="proc",
        fontsize=9.2,
    )

    d_div = d.diamond(7.50, 11.35, 5.70, 2.00, "Phân kỳ?\n(> 10¹² / vô hạn)", fontsize=9.2)
    r_div = d.box(11.15, 10.70, 3.65, 1.30, "Dừng sớm do phân kỳ\nKhôi phục bộ tốt nhất", kind="result", fontsize=9.2)

    d_imp = d.diamond(7.50, 8.80, 5.80, 2.10, "Mục tiêu giảm\nhơn ngưỡng tol?", fontsize=9.2)
    b_best = d.box(
        0.70,
        8.15,
        3.15,
        1.30,
        "Lưu bộ tốt nhất\nĐặt lại đếm chờ = 0",
        kind="proc",
        fontsize=9.2,
    )

    d_wait = d.diamond(6.10, 6.10, 5.70, 2.05, "Đủ số lần chờ\nkhông cải thiện?", fontsize=9.2)
    d_adap = d.diamond(
        11.85,
        6.10,
        4.90,
        2.35,
        "Adaptive và\nlearning rate / 5\n> 10⁻⁶?",
        fontsize=9.2,
    )
    b_lr = d.box(9.875, 2.55, 3.95, 1.25, "Giảm learning rate / 5\nĐặt lại đếm chờ = 0", kind="proc", fontsize=9.2)

    d_epoch = d.diamond(6.10, 3.175, 5.60, 2.30, "Còn epoch?\n(< số epoch tối đa)", fontsize=9.2)
    r_conv = d.box(
        3.00,
        0.55,
        8.80,
        1.15,
        "Kết thúc\nGiữ trọng số epoch cuối; quy đổi thang y nếu hồi quy",
        kind="result",
        fontsize=9.2,
    )

    d.arrow([b_init.bottom, b_ep.top])
    d.arrow([b_ep.bottom, b_obj.top])
    d.arrow([b_obj.bottom, d_div.top])

    d.arrow([d_div.right, r_div.left], label="Có", label_pos=(10.68, 11.62))
    d.arrow([d_div.bottom, d_imp.top], label="Không", label_pos=(7.72, 10.10), ha="left")

    d.arrow([d_imp.left, b_best.right], label="Có", label_pos=(4.22, 9.08))
    d.arrow([d_imp.bottom, (7.50, 7.44), (6.10, 7.44), d_wait.top], label="Không", label_pos=(7.72, 7.56), ha="left")

    d.arrow([d_wait.right, d_adap.left], label="Có", label_pos=(9.18, 6.38))
    d.arrow([d_adap.bottom, b_lr.top], label="Có", label_pos=(12.08, 4.38), ha="left")
    d.arrow([d_adap.right, (14.68, d_adap.cy), (14.68, r_conv.cy), r_conv.right], label="Không", label_pos=(14.56, 1.85), ha="right")

    # Cả 3 nhánh quay lại đều đi qua câu hỏi "Còn epoch?"
    d.arrow([b_best.bottom, (b_best.cx, 4.52), (d_epoch.cx, 4.52), d_epoch.top])
    d.arrow([d_wait.bottom, d_epoch.top], label="Không", label_pos=(6.35, 4.82), ha="left")
    d.arrow([b_lr.left, d_epoch.right])

    # Từ "Còn epoch?": Có -> epoch tiếp theo; Không -> Kết thúc
    d.arrow([d_epoch.left, (0.32, d_epoch.cy), (0.32, b_ep.cy), b_ep.left], label="Có", label_pos=(1.90, d_epoch.cy - 0.25))
    d.arrow([d_epoch.bottom, r_conv.port("top", (d_epoch.cx - r_conv.x) / r_conv.w)], label="Không", label_pos=(6.32, 1.88), ha="left")

    d.legend(["proc", "decision", "result"], y=0.22, fontsize=9.2)
    return d.validate_and_save()


def draw_suy_luan_don() -> tuple[Path, int, int]:
    d = Diagram("suy_luan_don", width_cm=15.0, height_cm=8.35)

    b_csv = d.box(
        0.10,
        3.65,
        2.82,
        2.55,
        "Lô đơn đặt phòng\nTạo cột dẫn xuất\n32 cột đầu vào",
        kind="data",
        fontsize=9.2,
    )

    # Khe gấp >= 0.80 cm; căn thẳng hàng giữa và kết quả
    m_prob = d.box(3.72, 6.35, 3.58, 1.65, "Mô hình xác suất hủy\n→ xác suất hủy\nvà mức rủi ro", kind="model", fontsize=9.2)
    m_time = d.box(3.72, 4.10, 3.58, 1.65, "Mô hình thời điểm hủy\n→ P(Sát ngày | hủy)", kind="model", fontsize=9.2)
    m_rule = d.box(3.72, 1.85, 3.58, 1.65, "Cây luật rủi ro hủy\n→ chỉ số lá và\nhành động giữ khách", kind="model", fontsize=9.2)

    b_risk = d.box(
        8.10,
        4.55,
        3.48,
        3.25,
        "Chấm điểm từng đơn\nTiền có thể mất =\np × q × giá trị\nđơn cọc không hoàn lại:\ntiền có thể mất = 0\nXếp giảm dần",
        kind="proc",
        fontsize=9.2,
        linespacing=1.18,
    )

    r_book = d.box(
        11.90,
        4.925,
        3.00,
        2.50,
        "Trang Đơn sắp đến\nLọc đơn đến sau\nngày xét; 4 thẻ,\nbảng và xuất CSV",
        kind="result",
        fontsize=9.2,
    )
    b_night = d.box(
        8.10,
        1.00,
        3.48,
        2.55,
        "Tổng hợp 30 đêm tới\nSố phòng đang giữ (0,\n7, 14), số hủy dự kiến;\nchọn Ridge theo tầm h",
        kind="proc",
        fontsize=9.2,
    )
    r_fore = d.box(
        11.90,
        1.00,
        3.00,
        2.55,
        "Trang Dự báo\nSố đơn có thể\nnhận thêm, biểu đồ\ntheo khách sạn",
        kind="result",
        fontsize=9.2,
    )

    d.arrow([b_csv.right, (3.32, b_csv.cy), (3.32, m_prob.cy), m_prob.left])
    d.arrow([b_csv.right, m_time.left])
    d.arrow([b_csv.right, (3.32, b_csv.cy), (3.32, m_rule.cy), m_rule.left])

    d.arrow([m_prob.right, (7.70, m_prob.cy), (7.70, b_risk.port("left", 0.78)[1]), b_risk.port("left", 0.78)])
    d.arrow([m_time.right, (7.70, m_time.cy), (7.70, b_risk.port("left", 0.48)[1]), b_risk.port("left", 0.48)])
    d.arrow([m_rule.right, (7.70, m_rule.cy), (7.70, b_risk.port("left", 0.18)[1]), b_risk.port("left", 0.18)])

    d.arrow([b_risk.right, r_book.left])
    d.arrow([b_risk.bottom, b_night.top], label="toàn bộ lô đã chấm", label_pos=(b_risk.cx, 4.10))
    d.arrow([b_night.right, r_fore.left])

    d.legend(["data", "proc", "model", "result"], y=0.30, fontsize=9.2)
    return d.validate_and_save()


def draw_suy_luan_nhan_xet() -> tuple[Path, int, int]:
    d = Diagram("suy_luan_nhan_xet", width_cm=15.0, height_cm=6.9)

    b_csv = d.box(
        0.12,
        2.55,
        2.58,
        2.50,
        "Lô đánh giá\nCột nội dung\nđánh giá",
        kind="data",
        fontsize=9.2,
    )
    b_norm = d.box(
        2.92,
        2.55,
        3.12,
        2.50,
        "Chuẩn hóa văn bản\nChạy toàn bộ lô\n(không lọc từ vựng)",
        kind="proc",
        fontsize=9.2,
    )

    # Khe gấp >= 0.80 cm; căn giữa m_sent với b_norm (cy = 3.80)
    m_urg = d.box(6.84, 4.90, 3.62, 1.65, "Mô hình đánh giá khẩn\n→ xác suất khẩn", kind="model", fontsize=9.2)
    m_sent = d.box(6.84, 2.975, 3.62, 1.65, "Mô hình cảm xúc\n→ Tiêu cực / Trung lập\n/ Tích cực", kind="model", fontsize=9.2)
    m_star = d.box(6.84, 1.05, 3.62, 1.65, "Mô hình số sao\n→ số sao ước tính [1; 5]", kind="model", fontsize=9.2)

    b_stat = d.box(
        11.26,
        4.10,
        3.62,
        2.40,
        "Thống kê và lọc khẩn\nTính % cảm xúc toàn lô\nLọc xác suất ≥ 0,2016\nvà sắp giảm dần",
        kind="proc",
        fontsize=9.2,
    )
    r_out = d.box(
        11.26,
        1.00,
        3.62,
        2.55,
        "Tổng hợp đánh giá\n5 thẻ chỉ số, bảng\nphản hồi gấp và xem\nnguyên văn đánh giá",
        kind="result",
        fontsize=9.2,
    )

    d.arrow([b_csv.right, b_norm.left])
    d.arrow([b_norm.right, (6.44, b_norm.cy), (6.44, m_urg.cy), m_urg.left])
    d.arrow([b_norm.right, m_sent.left])
    d.arrow([b_norm.right, (6.44, b_norm.cy), (6.44, m_star.cy), m_star.left])

    d.arrow([m_urg.right, (10.86, m_urg.cy), (10.86, b_stat.port("left", 0.78)[1]), b_stat.port("left", 0.78)])
    d.arrow([m_sent.right, (10.86, m_sent.cy), (10.86, b_stat.port("left", 0.50)[1]), b_stat.port("left", 0.50)])
    d.arrow([m_star.right, (10.86, m_star.cy), (10.86, b_stat.port("left", 0.22)[1]), b_stat.port("left", 0.22)])

    d.arrow([b_stat.bottom, r_out.top])

    d.legend(["data", "proc", "model", "result"], y=0.30, fontsize=9.2)
    return d.validate_and_save()


DRAWERS = [
    draw_tong_quan,
    draw_ho_tuyen_tinh,
    draw_cay_tong_quat,
    draw_bagging,
    draw_kien_truc,
    draw_phu_thuoc,
    draw_vong_doi,
    draw_rf_xac_suat_huy,
    draw_rf_thoi_diem_huy,
    draw_cay_luat,
    draw_moc_thoi_gian,
    draw_ridge_du_bao,
    draw_logistic_khan,
    draw_softmax_cam_xuc,
    draw_lasso_so_sao,
    draw_luu_do_cay,
    draw_luu_do_gd,
    draw_suy_luan_don,
    draw_suy_luan_nhan_xet,
]


def main() -> None:
    print(f"Xuất 19 sơ đồ vào: {OUT_DIR}")
    errors: list[str] = []
    for fn in DRAWERS:
        try:
            out_path, w_px, h_px = fn()
            print(f"[OK] {out_path.name}: {w_px}x{h_px} px")
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {fn.__name__}: {exc}")
            errors.append(f"{fn.__name__}: {exc}")
            plt.close("all")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
