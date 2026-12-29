#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Công cụ dựng file Word (.docx) từ nguồn Markdown cho báo cáo.

Đọc các file nguồn Markdown trong ``bao_cao/nguon/`` theo quy ước tại
``bao_cao/nguon/QUY_UOC.md`` (mục 4) và sinh các file ``.docx`` trong
``bao_cao/`` dựa trên mẫu ``bao_cao/nguon/mau.docx``.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import latex2mathml.converter
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt
from lxml import etree

# Đảm bảo in tiếng Việt UTF-8 trên console Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = Path(__file__).resolve().parent
BAO_CAO_DIR = SCRIPT_DIR.parent
REPO_ROOT = BAO_CAO_DIR.parent
DEFAULT_TEMPLATE = SCRIPT_DIR / "mau.docx"
DEFAULT_PDF_DIR = REPO_ROOT / "pdf"
MML2OMML_XSL = Path("C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL")

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
XML_NS = "http://www.w3.org/XML/1998/namespace"

# Chiều rộng vùng nội dung A4 (21 cm - 3 cm trái - 2 cm phải = 16 cm = 9071 dxa)
CONTENT_WIDTH_DXA = 9071
CONTENT_WIDTH_CM = 16.0
SHORT_CODE_MAX_LINES = 25

# Bảng ánh xạ tên nguồn -> (file đầu ra, số chương hoặc "PL"/None)
CHAPTER_SPECS: list[tuple[str, str, int | str | None]] = [
    ("trang_bia", "00_Trang_bia.docx", None),
    ("chuong_1", "01_Chuong_1_Gioi_thieu_bai_toan.docx", 1),
    ("chuong_2", "02_Chuong_2_Co_so_ly_thuyet.docx", 2),
    ("chuong_3", "03_Chuong_3_Mo_hinh_trien_khai.docx", 3),
    ("chuong_4", "04_Chuong_4_Thuc_nghiem_danh_gia.docx", 4),
    ("chuong_5", "05_Chuong_5_Ket_luan.docx", 5),
    ("tai_lieu_phu_luc", "06_Tai_lieu_tham_khao_Phu_luc.docx", "PL"),
]
CHAPTER_MAP = {key: (out_name, chap) for key, out_name, chap in CHAPTER_SPECS}
FULL_REPORT_FILENAME = "Bao_cao_day_du.docx"


class BuildError(Exception):
    """Lỗi cú pháp, tham chiếu hoặc thiếu tài nguyên kèm file và số dòng."""

    def __init__(self, file_path: Path | str, line_no: int, message: str) -> None:
        self.file_path = str(file_path)
        self.line_no = line_no
        self.message = message
        super().__init__(f"{self.file_path}:{self.line_no}: {self.message}")


@dataclass
class SourceLine:
    """Một dòng nguồn kèm đường dẫn file gốc và số dòng 1-based."""

    file: Path
    line: int
    text: str


@dataclass
class RefEntry:
    """Mục đăng ký ID để giải quyết tham chiếu chéo."""

    ref_id: str
    kind: str  # "bang" | "hinh" | "muc"
    label: str  # Ví dụ: "Bảng 3.1", "Hình 3.1", "mục 3.2.1"
    caption_num: str  # Ví dụ: "3.1", "PL.1"
    file: Path
    line: int


@dataclass
class HeadingBlock:
    level: int
    text: str
    ref_id: str | None
    file: Path
    line: int


@dataclass
class ParagraphBlock:
    text: str
    file: Path
    line: int


@dataclass
class BibItemBlock:
    label: str
    text: str
    file: Path
    line: int


@dataclass
class ListItem:
    level: int
    text: str
    file: Path
    line: int


@dataclass
class ListBlock:
    ordered: bool
    items: list[ListItem]
    file: Path
    line: int


@dataclass
class DisplayMathBlock:
    latex: str
    file: Path
    line: int


@dataclass
class CodeBlock:
    lines: list[str]
    lang: str
    file: Path
    line: int


@dataclass
class TableBlock:
    title: str
    ref_id: str | None
    col_weights: list[float] | None
    headers: list[str]
    alignments: list[WD_ALIGN_PARAGRAPH]
    rows: list[list[str]]
    file: Path
    line: int
    header_line: int = 0
    row_lines: list[int] = field(default_factory=list)


@dataclass
class FigureBlock:
    title: str
    img_raw: str
    img_path: Path
    ref_id: str | None
    width_cm: float
    file: Path
    line: int


# ---------------------------------------------------------------------------
# Khám phá và đọc file nguồn
# ---------------------------------------------------------------------------


def find_chapter_sources(nguon_dir: Path, key: str) -> list[Path]:
    """Tìm các file nguồn của một chương, hỗ trợ tách chuong_3a.md, chuong_3b.md..."""
    if not nguon_dir.exists():
        return []
    found: list[Path] = []
    exact = nguon_dir / f"{key}.md"
    if exact.is_file():
        found.append(exact)

    split_re = re.compile(rf"^{re.escape(key)}(?:[a-z]+|_[a-z0-9]+)\.md$", re.IGNORECASE)
    parts = [p for p in nguon_dir.iterdir() if p.is_file() and split_re.match(p.name)]
    parts.sort(key=lambda p: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)])
    found.extend(parts)
    return found


def load_source_lines(files: list[Path]) -> list[SourceLine]:
    """Đọc và ghép nội dung nhiều file nguồn theo thứ tự, giữ nguyên số dòng gốc."""
    result: list[SourceLine] = []
    for fpath in files:
        text = fpath.read_text(encoding="utf-8-sig")
        for idx, raw_line in enumerate(text.splitlines(), start=1):
            result.append(SourceLine(file=fpath, line=idx, text=raw_line.rstrip("\r")))
    return result


# ---------------------------------------------------------------------------
# Phân tích cú pháp Markdown theo QUY_UOC.md mục 4
# ---------------------------------------------------------------------------

RE_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
RE_ATTR_BLOCK = re.compile(r"\{([^{}]+)\}\s*$")
RE_TABLE_CAPTION = re.compile(r"^Bảng:\s*(.+?)\s*$")
RE_FIGURE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*(?:\{([^{}]+)\})?\s*$")
RE_ORDERED_ITEM = re.compile(r"^(\s*)\d+\.\s+(.*)$")
RE_BULLET_ITEM = re.compile(r"^(\s*)[-*]\s+(.*)$")
RE_BIB_ITEM = re.compile(r"^\[(\d+)\]\s+(.+)$")


def _parse_attrs(attr_str: str, file: Path, line: int) -> tuple[str | None, dict[str, str]]:
    """Phân tích phần `{#id khoa=gia_tri}`."""
    ref_id: str | None = None
    kv: dict[str, str] = {}
    for tok in attr_str.strip().split():
        if tok.startswith("#"):
            cand = tok[1:]
            if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_-]*$", cand):
                raise BuildError(file, line, f"ID không hợp lệ: '{tok}'")
            if ref_id is not None:
                raise BuildError(file, line, f"Khai báo nhiều ID trên cùng dòng: '{attr_str}'")
            ref_id = cand
        elif "=" in tok:
            k, v = tok.split("=", 1)
            kv[k.lower()] = v
        else:
            raise BuildError(file, line, f"Thuộc tính không hợp lệ trong '{{{attr_str}}}': '{tok}'")
    return ref_id, kv


def _split_pipe_row(line_text: str, file: Path, line: int) -> list[str]:
    """Tách một dòng bảng Markdown dạng ống thành danh sách ô (bỏ qua | trong `...` hoặc $...$)."""
    s = line_text.strip()
    if not (s.startswith("|") and s.endswith("|")):
        raise BuildError(file, line, f"Dòng bảng Markdown không hợp lệ: {line_text}")
    cells: list[str] = []
    cur: list[str] = []
    i = 1
    end = len(s) - 1
    in_code = False
    in_math = False
    while i < end:
        ch = s[i]
        if ch == "\\" and i + 1 < end and s[i + 1] in ("|", "$", "`"):
            # trong $...$ giữ nguyên \| (ký hiệu chuẩn), ngoài toán thì \| là dấu | thường
            cur.append(s[i + 1] if s[i + 1] == "|" and not in_math else ch + s[i + 1])
            i += 2
            continue
        if ch == "`" and not in_math:
            in_code = not in_code
        elif ch == "$" and not in_code:
            in_math = not in_math
        if ch == "|" and not in_code and not in_math:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def _is_separator_row(cells: list[str]) -> list[WD_ALIGN_PARAGRAPH] | None:
    """Kiểm tra dòng ngăn cách `|---|:---:|---:|` và trả về căn lề các cột."""
    aligns: list[WD_ALIGN_PARAGRAPH] = []
    for c in cells:
        s = c.strip()
        if not re.match(r"^:?-{2,}:?$", s):
            return None
        if s.startswith(":") and s.endswith(":"):
            aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
        elif s.endswith(":"):
            aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
        else:
            aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
    return aligns


def _resolve_image_path(raw_path: str, src_file: Path, nguon_dir: Path) -> Path | None:
    """Tìm file ảnh theo thứ tự: thư mục file nguồn, nguon_dir, bao_cao, repo root."""
    p = Path(raw_path)
    if p.is_absolute():
        return p if p.is_file() else None
    candidates = [
        src_file.parent / p,
        nguon_dir / p,
        BAO_CAO_DIR / p,
        REPO_ROOT / p,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def parse_markdown_blocks(
    lines: list[SourceLine],
    nguon_dir: Path,
    chapter_id: int | str | None,
) -> list[Any]:
    """Chuyển danh sách SourceLine thành danh sách block có cấu trúc."""
    blocks: list[Any] = []
    n = len(lines)
    i = 0

    while i < n:
        sl = lines[i]
        raw = sl.text
        stripped = raw.strip()

        if not stripped:
            i += 1
            continue

        # 1. Khối giả mã ```
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            start_file, start_line = sl.file, sl.line
            code_lines: list[str] = []
            i += 1
            closed = False
            while i < n:
                if lines[i].text.strip().startswith("```"):
                    closed = True
                    i += 1
                    break
                code_lines.append(lines[i].text)
                i += 1
            if not closed:
                raise BuildError(start_file, start_line, "Khối mã '```' chưa được đóng")
            blocks.append(CodeBlock(lines=code_lines, lang=lang, file=start_file, line=start_line))
            continue

        # 2. Công thức riêng dòng $$...$$
        if stripped.startswith("$$"):
            start_file, start_line = sl.file, sl.line
            if len(stripped) > 2 and stripped.endswith("$$") and len(stripped) >= 4:
                latex = stripped[2:-2].strip()
                if not latex:
                    raise BuildError(start_file, start_line, "Công thức '$$' rỗng")
                blocks.append(DisplayMathBlock(latex=latex, file=start_file, line=start_line))
                i += 1
                continue
            math_lines: list[str] = []
            first_rest = stripped[2:].strip()
            if first_rest:
                math_lines.append(first_rest)
            i += 1
            closed = False
            while i < n:
                cur_s = lines[i].text.strip()
                if cur_s == "$$":
                    closed = True
                    i += 1
                    break
                if cur_s.endswith("$$"):
                    tail = cur_s[:-2].strip()
                    if tail:
                        math_lines.append(tail)
                    closed = True
                    i += 1
                    break
                math_lines.append(lines[i].text)
                i += 1
            if not closed:
                raise BuildError(start_file, start_line, "Khối công thức '$$' chưa được đóng")
            latex = "\n".join(math_lines).strip()
            if not latex:
                raise BuildError(start_file, start_line, "Công thức '$$' rỗng")
            blocks.append(DisplayMathBlock(latex=latex, file=start_file, line=start_line))
            continue

        # 3. Tiêu đề #..####
        m_h = RE_HEADING.match(stripped)
        if m_h:
            level = len(m_h.group(1))
            content = m_h.group(2).strip()
            ref_id: str | None = None
            m_attr = RE_ATTR_BLOCK.search(content)
            if m_attr:
                ref_id, kv = _parse_attrs(m_attr.group(1), sl.file, sl.line)
                if kv:
                    raise BuildError(sl.file, sl.line, f"Tiêu đề không hỗ trợ thuộc tính '{kv}'")
                content = content[: m_attr.start()].strip()
            if not content:
                raise BuildError(sl.file, sl.line, "Tiêu đề rỗng")
            blocks.append(HeadingBlock(level=level, text=content, ref_id=ref_id, file=sl.file, line=sl.line))
            i += 1
            continue

        # 4. Bảng: Bảng: Tên bảng {#bang-x cot=3,5,8}
        m_tbl = RE_TABLE_CAPTION.match(stripped)
        if m_tbl:
            cap_text = m_tbl.group(1).strip()
            ref_id = None
            col_weights: list[float] | None = None
            m_attr = RE_ATTR_BLOCK.search(cap_text)
            if m_attr:
                ref_id, kv = _parse_attrs(m_attr.group(1), sl.file, sl.line)
                cap_text = cap_text[: m_attr.start()].strip()
                if "cot" in kv:
                    try:
                        col_weights = [float(x.replace(",", ".")) for x in kv["cot"].split(",") if x.strip()]
                    except ValueError as exc:
                        raise BuildError(sl.file, sl.line, f"Giá trị cot= không hợp lệ: {kv['cot']}") from exc
                    if not col_weights or any(w <= 0 for w in col_weights):
                        raise BuildError(sl.file, sl.line, f"Tỷ lệ cột phải > 0: {kv['cot']}")
                extra_keys = set(kv.keys()) - {"cot"}
                if extra_keys:
                    raise BuildError(sl.file, sl.line, f"Thuộc tính bảng không hỗ trợ: {sorted(extra_keys)}")
            if not cap_text:
                raise BuildError(sl.file, sl.line, "Thiếu tên bảng sau 'Bảng:'")

            j = i + 1
            while j < n and not lines[j].text.strip():
                j += 1
            if j >= n or not lines[j].text.strip().startswith("|"):
                raise BuildError(sl.file, sl.line, "Thiếu bảng Markdown sau dòng 'Bảng:'")

            headers = _split_pipe_row(lines[j].text, lines[j].file, lines[j].line)
            header_line = lines[j].line
            j += 1
            if j >= n or not lines[j].text.strip().startswith("|"):
                raise BuildError(sl.file, sl.line, "Thiếu dòng phân cách tiêu đề bảng (|---|---|)")
            sep_cells = _split_pipe_row(lines[j].text, lines[j].file, lines[j].line)
            alignments = _is_separator_row(sep_cells)
            if alignments is None or len(alignments) != len(headers):
                raise BuildError(lines[j].file, lines[j].line, "Dòng phân cách bảng không khớp số cột")
            if col_weights is not None and len(col_weights) != len(headers):
                raise BuildError(
                    sl.file,
                    sl.line,
                    f"Số tỷ lệ cot= ({len(col_weights)}) không khớp số cột bảng ({len(headers)})",
                )
            j += 1
            rows: list[list[str]] = []
            row_lines: list[int] = []
            while j < n and lines[j].text.strip().startswith("|"):
                row_cells = _split_pipe_row(lines[j].text, lines[j].file, lines[j].line)
                if len(row_cells) != len(headers):
                    raise BuildError(
                        lines[j].file,
                        lines[j].line,
                        f"Dòng bảng có {len(row_cells)} cột, mong đợi {len(headers)}",
                    )
                rows.append(row_cells)
                row_lines.append(lines[j].line)
                j += 1

            blocks.append(
                TableBlock(
                    title=cap_text,
                    ref_id=ref_id,
                    col_weights=col_weights,
                    headers=headers,
                    alignments=alignments,
                    rows=rows,
                    file=sl.file,
                    line=sl.line,
                    header_line=header_line,
                    row_lines=row_lines,
                )
            )
            i = j
            continue

        # Bảng Markdown đứng trơ không có dòng "Bảng:" phía trên -> báo lỗi rõ ràng
        if stripped.startswith("|") and stripped.endswith("|") and i + 1 < n:
            next_s = lines[i + 1].text.strip()
            if next_s.startswith("|") and _is_separator_row(_split_pipe_row(next_s, lines[i + 1].file, lines[i + 1].line)):
                raise BuildError(sl.file, sl.line, "Bảng Markdown thiếu dòng tiêu đề 'Bảng: Tên bảng {#bang-...}' phía trên")

        # 5. Hình ảnh ![Tên hình](path){#hinh-x rong=16}
        m_fig = RE_FIGURE.match(stripped)
        if m_fig:
            fig_title = m_fig.group(1).strip()
            img_raw = m_fig.group(2).strip()
            attr_str = m_fig.group(3)
            ref_id = None
            width_cm = 15.0
            if attr_str:
                ref_id, kv = _parse_attrs(attr_str, sl.file, sl.line)
                if "rong" in kv:
                    try:
                        width_cm = float(kv["rong"].replace(",", "."))
                    except ValueError as exc:
                        raise BuildError(sl.file, sl.line, f"Giá trị rong= không hợp lệ: {kv['rong']}") from exc
                    if not (0.5 <= width_cm <= CONTENT_WIDTH_CM + 0.5):
                        raise BuildError(
                            sl.file,
                            sl.line,
                            f"Chiều rộng hình rong={width_cm} cm vượt phạm vi cho phép (0.5..{CONTENT_WIDTH_CM})",
                        )
                extra_keys = set(kv.keys()) - {"rong"}
                if extra_keys:
                    raise BuildError(sl.file, sl.line, f"Thuộc tính hình không hỗ trợ: {sorted(extra_keys)}")
            resolved = _resolve_image_path(img_raw, sl.file, nguon_dir)
            if resolved is None:
                raise BuildError(sl.file, sl.line, f"Không tìm thấy file ảnh '{img_raw}'")
            blocks.append(
                FigureBlock(
                    title=fig_title,
                    img_raw=img_raw,
                    img_path=resolved,
                    ref_id=ref_id,
                    width_cm=width_cm,
                    file=sl.file,
                    line=sl.line,
                )
            )
            i += 1
            continue

        # Phát hiện cú pháp ảnh bị gõ sai dạng ![...] nhưng không khớp trọn vẹn
        if stripped.startswith("!["):
            raise BuildError(sl.file, sl.line, f"Cú pháp chèn hình không hợp lệ: {stripped}")

        # 6. Danh sách gạch đầu dòng hoặc đánh số
        m_ul = RE_BULLET_ITEM.match(raw)
        m_ol = RE_ORDERED_ITEM.match(raw)
        if m_ul or m_ol:
            is_ordered = m_ol is not None
            items: list[ListItem] = []
            start_file, start_line = sl.file, sl.line
            while i < n:
                cur_raw = lines[i].text
                cur_stripped = cur_raw.strip()
                if not cur_stripped:
                    break
                cur_match = RE_ORDERED_ITEM.match(cur_raw) if is_ordered else RE_BULLET_ITEM.match(cur_raw)
                if not cur_match:
                    break
                indent_spaces = len(cur_match.group(1).replace("\t", "    "))
                lvl = min(indent_spaces // 2, 4)
                items.append(ListItem(level=lvl, text=cur_match.group(2).strip(), file=lines[i].file, line=lines[i].line))
                i += 1
            blocks.append(ListBlock(ordered=is_ordered, items=items, file=start_file, line=start_line))
            continue

        # 7. Mục tài liệu tham khảo [1] ... trong tai_lieu_phu_luc
        if chapter_id == "PL":
            m_bib = RE_BIB_ITEM.match(stripped)
            if m_bib:
                blocks.append(
                    BibItemBlock(label=f"[{m_bib.group(1)}]", text=m_bib.group(2).strip(), file=sl.file, line=sl.line)
                )
                i += 1
                continue

        # 8. Đoạn văn thông thường (gom các dòng liên tiếp không phải block đặc biệt)
        if re.match(r"^#{5,}", stripped):
            raise BuildError(sl.file, sl.line, "Chỉ hỗ trợ tiêu đề từ # đến ####")
        para_parts: list[str] = [stripped]
        start_file, start_line = sl.file, sl.line
        i += 1
        while i < n:
            nxt = lines[i].text
            nxt_s = nxt.strip()
            if (
                not nxt_s
                or nxt_s.startswith("```")
                or nxt_s.startswith("$$")
                or RE_HEADING.match(nxt_s)
                or RE_TABLE_CAPTION.match(nxt_s)
                or RE_FIGURE.match(nxt_s)
                or nxt_s.startswith("![")
                or RE_BULLET_ITEM.match(nxt)
                or RE_ORDERED_ITEM.match(nxt)
                or (chapter_id == "PL" and RE_BIB_ITEM.match(nxt_s))
            ):
                break
            para_parts.append(nxt_s)
            i += 1
        blocks.append(ParagraphBlock(text=" ".join(para_parts), file=start_file, line=start_line))

    return blocks


# ---------------------------------------------------------------------------
# Lập chỉ mục nhãn & tham chiếu chéo (Pass 1)
# ---------------------------------------------------------------------------

RE_APPENDIX_PREFIX = re.compile(r"^([A-Z]\.\d+(?:\.\d+)?)\b")
RE_APPENDIX_H1 = re.compile(r"^PHỤ\s+LỤC\s+([A-Z])\b", re.IGNORECASE)


def register_chapter_refs(
    blocks: list[Any],
    chapter_id: int | str | None,
    registry: dict[str, RefEntry],
) -> tuple[dict[int, str], dict[int, str]]:
    """Đăng ký mọi {#bang-}, {#hinh-}, {#muc-} và trả về số hiệu caption theo id(block)."""
    table_nums: dict[int, str] = {}
    figure_nums: dict[int, str] = {}
    if chapter_id is None:
        return table_nums, figure_nums

    prefix = "PL" if chapter_id == "PL" else str(chapter_id)
    h2 = 0
    h3 = 0
    tbl_cnt = 0
    fig_cnt = 0
    cur_app_letter = ""

    def _add_ref(ref_id: str, kind: str, label: str, cap_num: str, file: Path, line: int) -> None:
        if not ref_id.startswith(f"{kind}-"):
            raise BuildError(
                file,
                line,
                f"ID '{ref_id}' không đúng tiền tố '{kind}-' cho đối tượng loại {kind}",
            )
        if ref_id in registry:
            prev = registry[ref_id]
            raise BuildError(
                file,
                line,
                f"Trùng ID '{ref_id}' (đã khai báo tại {prev.file}:{prev.line})",
            )
        registry[ref_id] = RefEntry(
            ref_id=ref_id,
            kind=kind,
            label=label,
            caption_num=cap_num,
            file=file,
            line=line,
        )

    for blk in blocks:
        if isinstance(blk, HeadingBlock):
            if chapter_id == "PL":
                if blk.level == 1:
                    m_app = RE_APPENDIX_H1.match(blk.text)
                    cur_app_letter = m_app.group(1).upper() if m_app else ""
                    lbl = f"Phụ lục {cur_app_letter}" if cur_app_letter else blk.text
                else:
                    m_sub = RE_APPENDIX_PREFIX.match(blk.text)
                    lbl = f"mục {m_sub.group(1)}" if m_sub else f"mục {blk.text}"
            else:
                if blk.level == 1:
                    h2 = 0
                    h3 = 0
                    lbl = f"Chương {chapter_id}"
                elif blk.level == 2:
                    h2 += 1
                    h3 = 0
                    lbl = f"mục {chapter_id}.{h2}"
                elif blk.level == 3:
                    h3 += 1
                    lbl = f"mục {chapter_id}.{h2}.{h3}"
                else:
                    lbl = f"mục {blk.text}"
            if blk.ref_id:
                _add_ref(blk.ref_id, "muc", lbl, lbl, blk.file, blk.line)

        elif isinstance(blk, TableBlock):
            tbl_cnt += 1
            cap_num = f"{prefix}.{tbl_cnt}"
            table_nums[id(blk)] = cap_num
            if blk.ref_id:
                _add_ref(blk.ref_id, "bang", f"Bảng {cap_num}", cap_num, blk.file, blk.line)

        elif isinstance(blk, FigureBlock):
            fig_cnt += 1
            cap_num = f"{prefix}.{fig_cnt}"
            figure_nums[id(blk)] = cap_num
            if blk.ref_id:
                _add_ref(blk.ref_id, "hinh", f"Hình {cap_num}", cap_num, blk.file, blk.line)

    return table_nums, figure_nums


# ---------------------------------------------------------------------------
# Chuyển đổi LaTeX -> OMML (Cambria Math)
# ---------------------------------------------------------------------------


class MathConverter:
    """Chuyển đổi biểu thức LaTeX sang OMML của Word bằng latex2mathml + MML2OMML.XSL."""

    def __init__(self, xsl_path: Path = MML2OMML_XSL) -> None:
        if not xsl_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy MML2OMML.XSL tại: {xsl_path}")
        self._xslt = etree.XSLT(etree.parse(str(xsl_path)))

    @staticmethod
    def _chinh_mathml(root: etree._Element) -> None:
        """Giữ khoảng trắng nhỏ và in đứng tên toán tử min, max, lim khi sang Word."""
        ns = "{http://www.w3.org/1998/Math/MathML}"
        for mo in list(root.iter(f"{ns}mo")):
            ten = mo.text or ""
            if ten == "\u2016" or (len(ten) > 1 and ten.isalpha()):
                # dấu chuẩn ‖ để dạng mo sẽ bị XSL nuốt mất phần bên trong; tên hàm phải in đứng
                mo.attrib.clear()
                mo.tag = f"{ns}mi"
                mo.set("mathvariant", "normal")
            if ten in ("min", "max", "lim"):
                cha = mo.getparent()
                if cha is not None and cha.tag == f"{ns}msub" and cha[0] is mo:
                    cha.tag = f"{ns}munder"
        for sp in list(root.iter(f"{ns}mspace")):
            m = re.match(r"(-?[0-9.]+)em$", sp.get("width", ""))
            rong = float(m.group(1)) if m else 0.167
            if rong <= 0:                       # \! : khoảng âm, Word không có -> bỏ
                sp.getparent().remove(sp)
                continue
            sp.tag = f"{ns}mtext"
            sp.attrib.clear()
            sp.text = "\u2003" * round(rong) if rong >= 0.75 else "\u2009"

        # "ln p", "max p": chèn khoảng mỏng giữa tên hàm và đối số không có ngoặc
        for ham in list(root.iter(f"{ns}mi")):
            if len(ham.text or "") < 2 or not ham.text.isalpha():
                continue
            nut = ham
            cha = nut.getparent()
            if cha is not None and cha.tag in (f"{ns}munder", f"{ns}msub") and cha[0] is nut:
                nut = cha
            ke = nut.getnext()
            if ke is not None and ke.tag in (f"{ns}mi", f"{ns}mn", f"{ns}msub", f"{ns}msup", f"{ns}msubsup", f"{ns}mfrac", f"{ns}mover"):
                kh = etree.Element(f"{ns}mtext")
                kh.text = "\u2009"
                nut.addnext(kh)

    def to_omml(self, latex: str, display: bool, font_half_pt: int, file: Path, line: int) -> etree._Element:
        try:
            mml = latex2mathml.converter.convert(re.sub(r"\\arg(?![A-Za-z])", r"\\operatorname{arg}\\,", latex), display="block" if display else "inline")
            mml_tree = etree.fromstring(mml.encode("utf-8"))
            self._chinh_mathml(mml_tree)
            omml_doc = self._xslt(mml_tree)
            root = omml_doc.getroot()
        except Exception as exc:
            raise BuildError(file, line, f"Không thể chuyển đổi công thức LaTeX '{latex}': {exc}") from exc

        if root is None:
            raise BuildError(file, line, f"Kết quả OMML rỗng cho công thức: {latex}")
        la = next((m for t in root.itertext() if (m := re.search(r"\\[A-Za-z]+", t))), None)
        if la:
            raise BuildError(file, line, f"Lệnh LaTeX không được hỗ trợ: {la.group(0)}")

        # Gắn font Cambria Math và cỡ chữ cho mọi run toán học <m:r>
        for m_r in root.xpath(".//m:r", namespaces={"m": M_NS}):
            w_rpr = m_r.find(f"{{{W_NS}}}rPr")
            if w_rpr is None:
                w_rpr = etree.Element(f"{{{W_NS}}}rPr")
                # Theo lược đồ OMML, <m:rPr> (nếu có) đứng trước <m:rPr> không, <m:rPr> -> <w:rPr> -> <m:t>
                insert_idx = 1 if (len(m_r) > 0 and m_r[0].tag == f"{{{M_NS}}}rPr") else 0
                m_r.insert(insert_idx, w_rpr)

            rfonts = w_rpr.find(f"{{{W_NS}}}rFonts")
            if rfonts is None:
                rfonts = etree.SubElement(w_rpr, f"{{{W_NS}}}rFonts")
            rfonts.set(f"{{{W_NS}}}ascii", "Cambria Math")
            rfonts.set(f"{{{W_NS}}}hAnsi", "Cambria Math")
            rfonts.set(f"{{{W_NS}}}cs", "Cambria Math")

            for sz_tag in ("sz", "szCs"):
                sz_el = w_rpr.find(f"{{{W_NS}}}{sz_tag}")
                if sz_el is None:
                    sz_el = etree.SubElement(w_rpr, f"{{{W_NS}}}{sz_tag}")
                sz_el.set(f"{{{W_NS}}}val", str(font_half_pt))

        return parse_xml(etree.tostring(root, encoding="unicode"))


# ---------------------------------------------------------------------------
# Phân tích inline & kiểm tra markup còn sót
# ---------------------------------------------------------------------------

RE_INLINE_TOKEN = re.compile(
    r"(`[^`\n]+`)"
    r"|(\$(?!\$)(?:\\\$|[^$\n])+\$)"
    r"|(\*\*\*[^*\n]+?\*\*\*)"
    r"|(\*\*[^*\n]+?\*\*)"
    r"|(\*[^*\n]+?\*)"
)
RE_REF = re.compile(r"@(bang|hinh|muc)-([A-Za-z0-9][A-Za-z0-9_-]*[A-Za-z0-9]|[A-Za-z0-9])(?![A-Za-z0-9_-])")
RE_SUSPECT_REF = re.compile(r"@[A-Za-z0-9_-]+")
RE_LEFTOVER = re.compile(r"(\*\*|\*|\{#|!\[|\$)")


def resolve_refs_in_text(
    text: str,
    registry: dict[str, RefEntry],
    file: Path,
    line: int,
    dau_doan: bool = False,
) -> str:
    """Thay thế @bang-, @hinh-, @muc- trong một đoạn văn bản không phải mã/toán.

    Nhãn đứng đầu đoạn (dau_doan) hoặc ngay sau dấu kết câu được viết hoa chữ đầu.
    """

    def _repl(m: re.Match[str]) -> str:
        kind = m.group(1)
        slug = m.group(2)
        key = f"{kind}-{slug}"
        if key not in registry:
            raise BuildError(file, line, f"Tham chiếu không xác định '@{key}'")
        label = registry[key].label
        truoc = text[: m.start()]
        dau_cau = (dau_doan and not truoc.strip()) or re.search(r"[.!?]\s+$", truoc)
        return label[0].upper() + label[1:] if dau_cau else label

    resolved = RE_REF.sub(_repl, text)
    # Kiểm tra @... còn sót sau khi thay (tránh bắt email như a@b.com nếu có, chỉ bắt @tiền_tố-)
    m_bad = re.search(r"(?<![A-Za-z0-9.])@[A-Za-z]+-[A-Za-z0-9_-]*|@(?:bang|hinh|muc)\b", resolved)
    if m_bad:
        raise BuildError(file, line, f"Tham chiếu sai cú pháp hoặc không tồn tại: '{m_bad.group(0)}'")
    return resolved


def _check_plain_leftover(plain: str, file: Path, line: int) -> None:
    if "`" in plain:
        raise BuildError(file, line, "Dấu backtick '`' chưa đóng hoặc thừa")
    m = RE_LEFTOVER.search(plain)
    if m:
        raise BuildError(file, line, f"Còn sót ký hiệu markup chưa được xử lý: '{m.group(1)}' trong '{plain}'")


def append_inline_runs(
    paragraph: Any,
    text: str,
    registry: dict[str, RefEntry],
    math_conv: MathConverter,
    file: Path,
    line: int,
    base_bold: bool = False,
    base_italic: bool = False,
    font_pt: float = 13.0,
    font_name: str = "Times New Roman",
) -> None:
    """Phân tích định dạng inline (`mã`, $toán$, **đậm**, *nghiêng*, @tham-chieu) vào paragraph."""
    pos = 0
    font_half_pt = int(round(font_pt * 2))

    def _add_text_run(raw_segment: str, bold: bool, italic: bool) -> None:
        if not raw_segment:
            return
        resolved = resolve_refs_in_text(raw_segment, registry, file, line, dau_doan=not paragraph.runs)
        # Xử lý \$ thoát thành $
        resolved_unescaped = resolved.replace(r"\$", "\u0000DOLLAR\u0000")
        _check_plain_leftover(resolved_unescaped, file, line)
        final_txt = resolved_unescaped.replace("\u0000DOLLAR\u0000", "$")
        run = paragraph.add_run(final_txt)
        run.font.name = font_name
        run.font.size = Pt(font_pt)
        if bold:
            run.bold = True
        if italic:
            run.italic = True

    for m in RE_INLINE_TOKEN.finditer(text):
        if m.start() > pos:
            _add_text_run(text[pos : m.start()], base_bold, base_italic)
        tok = m.group(0)
        if tok.startswith("`"):
            code_txt = tok[1:-1]
            run = paragraph.add_run(code_txt)
            run.font.name = "Consolas"
            run.font.size = Pt(max(font_pt - 1.5, 10.0))
            _set_run_all_fonts(run, "Consolas")
            if base_bold:
                run.bold = True
            if base_italic:
                run.italic = True
        elif tok.startswith("$"):
            latex = tok[1:-1].strip()
            if not latex:
                raise BuildError(file, line, "Công thức nội dòng '$' rỗng")
            omml_el = math_conv.to_omml(latex, display=False, font_half_pt=font_half_pt, file=file, line=line)
            paragraph._p.append(omml_el)
        elif tok.startswith("***"):
            append_inline_runs(
                paragraph,
                tok[3:-3],
                registry,
                math_conv,
                file,
                line,
                base_bold=True,
                base_italic=True,
                font_pt=font_pt,
                font_name=font_name,
            )
        elif tok.startswith("**"):
            append_inline_runs(
                paragraph,
                tok[2:-2],
                registry,
                math_conv,
                file,
                line,
                base_bold=True,
                base_italic=base_italic,
                font_pt=font_pt,
                font_name=font_name,
            )
        elif tok.startswith("*"):
            append_inline_runs(
                paragraph,
                tok[1:-1],
                registry,
                math_conv,
                file,
                line,
                base_bold=base_bold,
                base_italic=True,
                font_pt=font_pt,
                font_name=font_name,
            )
        pos = m.end()

    if pos < len(text):
        _add_text_run(text[pos:], base_bold, base_italic)


# ---------------------------------------------------------------------------
# Tiện ích XML cho python-docx
# ---------------------------------------------------------------------------


def _set_run_all_fonts(run: Any, font_name: str) -> None:
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rFonts.set(qn(attr), font_name)


def _set_p_numpr(paragraph: Any, num_id: int, ilvl: int = 0) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    numPr = pPr.find(qn("w:numPr"))
    if numPr is None:
        numPr = OxmlElement("w:numPr")
        pPr.append(numPr)
    else:
        numPr.clear()
    ilvl_el = OxmlElement("w:ilvl")
    ilvl_el.set(qn("w:val"), str(ilvl))
    numid_el = OxmlElement("w:numId")
    numid_el.set(qn("w:val"), str(num_id))
    numPr.append(ilvl_el)
    numPr.append(numid_el)


def _ensure_chapter_num_id(doc: Document, chapter_num: int) -> int:
    """Tạo hoặc lấy numId riêng cho chương `chapter_num` dựa trên abstractNumId=9."""
    num_id = 100 + chapter_num
    numbering = doc.part.numbering_part.numbering_definitions._numbering
    for num in numbering.findall(qn("w:num")):
        if num.get(qn("w:numId")) == str(num_id):
            return num_id
    num_xml = (
        f'<w:num {nsdecls("w")} w:numId="{num_id}">'
        f'<w:abstractNumId w:val="9"/>'
        f'<w:lvlOverride w:ilvl="0"><w:startOverride w:val="{chapter_num}"/></w:lvlOverride>'
        f'<w:lvlOverride w:ilvl="1"><w:startOverride w:val="1"/></w:lvlOverride>'
        f'<w:lvlOverride w:ilvl="2"><w:startOverride w:val="1"/></w:lvlOverride>'
        f"</w:num>"
    )
    numbering.append(parse_xml(num_xml))
    return num_id


def _create_ordered_list_num_id(doc: Document, counter: list[int]) -> int:
    """Tạo một numId đánh số danh sách mới bắt đầu từ 1."""
    counter[0] += 1
    num_id = counter[0]
    numbering = doc.part.numbering_part.numbering_definitions._numbering

    # Đảm bảo tồn tại abstractNumId=12 kiểu đa cấp decimal 1., 1., ...
    abs_id = 12
    exists = any(
        an.get(qn("w:abstractNumId")) == str(abs_id) for an in numbering.findall(qn("w:abstractNum"))
    )
    if not exists:
        lvls = []
        for lvl in range(5):
            left = 360 * (lvl + 1)
            lvls.append(
                f'<w:lvl w:ilvl="{lvl}">'
                f'<w:start w:val="1"/><w:numFmt w:val="decimal"/><w:suff w:val="space"/>'
                f'<w:lvlText w:val="%{lvl + 1}."/><w:lvlJc w:val="left"/>'
                f'<w:pPr><w:ind w:left="{left}" w:hanging="360"/></w:pPr>'
                f"</w:lvl>"
            )
        abs_xml = (
            f'<w:abstractNum {nsdecls("w")} w:abstractNumId="{abs_id}">'
            f'<w:multiLevelType w:val="multilevel"/>{"".join(lvls)}</w:abstractNum>'
        )
        # Đặt abstractNum trước mọi <w:num> để hợp chuẩn OOXML
        first_num = numbering.find(qn("w:num"))
        if first_num is not None:
            first_num.addprevious(parse_xml(abs_xml))
        else:
            numbering.append(parse_xml(abs_xml))

    num_xml = (
        f'<w:num {nsdecls("w")} w:numId="{num_id}">'
        f'<w:abstractNumId w:val="{abs_id}"/>'
        f'<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride>'
        f"</w:num>"
    )
    numbering.append(parse_xml(num_xml))
    return num_id


def _configure_section_geometry(section: Any) -> None:
    """Thiết lập khổ A4 và lề trái/phải/trên/dưới = 3/2/2,5/2,5 cm."""
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.header_distance = Cm(1.27)
    section.footer_distance = Cm(1.27)


def _set_section_page_numbering(section: Any, fmt: str = "decimal", start: int | None = None) -> None:
    sectPr = section._sectPr
    pgNum = sectPr.find(qn("w:pgNumType"))
    if pgNum is None:
        pgNum = OxmlElement("w:pgNumType")
        sectPr.append(pgNum)
    pgNum.set(qn("w:fmt"), fmt)
    if start is not None:
        pgNum.set(qn("w:start"), str(start))
    elif qn("w:start") in pgNum.attrib:
        del pgNum.attrib[qn("w:start")]


def _add_centered_page_footer(section: Any) -> None:
    """Gắn số trang căn giữa ở footer."""
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.style = "Footer"
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    for child in list(p._p):
        if child.tag != qn("w:pPr"):
            p._p.remove(child)

    for tag_type, txt in [("begin", None), ("instr", " PAGE "), ("separate", None), ("text", "1"), ("end", None)]:
        r = OxmlElement("w:r")
        rPr = OxmlElement("w:rPr")
        rFonts = OxmlElement("w:rFonts")
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rFonts.set(qn(a), "Times New Roman")
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), "22")
        rPr.append(rFonts)
        rPr.append(sz)
        r.append(rPr)
        if tag_type in ("begin", "separate", "end"):
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), tag_type)
            if tag_type == "begin":
                fc.set(qn("w:dirty"), "true")
            r.append(fc)
        elif tag_type == "instr":
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = txt
            r.append(it)
        else:
            t = OxmlElement("w:t")
            t.text = txt
            r.append(t)
        p._p.append(r)


def _clear_footer(section: Any) -> None:
    footer = section.footer
    footer.is_linked_to_previous = False
    for p in footer.paragraphs:
        for child in list(p._p):
            if child.tag != qn("w:pPr"):
                p._p.remove(child)


# ---------------------------------------------------------------------------
# Dựng từng phần tử vào python-docx Document
# ---------------------------------------------------------------------------


def render_cover_into_doc(doc: Document, lines: list[SourceLine], registry: dict[str, RefEntry], math_conv: MathConverter) -> None:
    """Dựng trang bìa từ trang_bia.md theo đúng bố cục trang 1 của demo.docx."""
    # Chuẩn hóa thành danh sách các dòng/rule không rỗng
    items: list[str] = []
    for sl in lines:
        s = sl.text.strip()
        if s:
            items.append(s)

    if len(items) < 2:
        raise BuildError(lines[0].file if lines else "trang_bia.md", 1, "Nội dung trang bìa quá ngắn")

    # Tìm vị trí đường kẻ ngang ---
    rule_idx = next((idx for idx, txt in enumerate(items) if re.match(r"^-{3,}$", txt)), -1)

    def _add_cover_p(
        raw_txt: str,
        style_name: str,
        font_pt: float,
        bold: bool,
        before_dxa: int,
        after_dxa: int,
        keep_next: bool = False,
        file: Path | str = lines[0].file,
        line: int = 1,
    ) -> None:
        # Bỏ **...** ngoài cùng nếu người viết dùng markdown đậm trên trang bìa
        clean_txt = raw_txt.strip()
        if clean_txt.startswith("**") and clean_txt.endswith("**") and len(clean_txt) > 4:
            clean_txt = clean_txt[2:-2].strip()
            bold = True
        p = doc.add_paragraph(style=style_name)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.first_line_indent = Pt(0)
        pf.line_spacing = 1.0
        pf.space_before = Pt(before_dxa / 20.0)
        pf.space_after = Pt(after_dxa / 20.0)
        pf.keep_with_next = keep_next
        append_inline_runs(
            p,
            clean_txt,
            registry,
            math_conv,
            Path(file),
            line,
            base_bold=bold,
            font_pt=font_pt,
        )

    def _add_rule_p() -> None:
        p = doc.add_paragraph()
        pPr = p._p.get_or_add_pPr()
        pPr.append(
            parse_xml(
                f'<w:spacing {nsdecls("w")} w:before="60" w:after="0" w:line="240" w:lineRule="auto"/>'
            )
        )
        pPr.append(parse_xml(f'<w:ind {nsdecls("w")} w:firstLine="0" w:left="3976" w:right="3976"/>'))
        pPr.append(
            parse_xml(
                f'<w:rPr {nsdecls("w")}><w:sz w:val="4"/><w:szCs w:val="4"/></w:rPr>'
            )
        )
        pPr.append(
            parse_xml(
                f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="1" w:color="000000"/></w:pBdr>'
            )
        )

    # Phần đầu trước đường kẻ: Trường (0), Khoa (1)
    head_items = items[:rule_idx] if rule_idx != -1 else items[:2]
    tail_items = items[rule_idx + 1 :] if rule_idx != -1 else items[2:]

    for idx, txt in enumerate(head_items):
        is_last_head = idx == len(head_items) - 1
        _add_cover_p(
            txt,
            "CoverMeta",
            14.0 if idx == 0 else 13.0,
            True,
            0 if idx == 0 else 60,
            0,
            keep_next=is_last_head,
        )
    _add_rule_p()

    # Phần thân bìa (khớp chính xác 9 dòng của demo.docx trang 1)
    # 0: BÁO CÁO CUỐI KỲ (before 2200, after 120, bold 14pt)
    # 1: Môn học (before 120, after 60, 14pt)
    # 2: ĐỀ TÀI (before 120, after 60, bold 14pt)
    # 3: Tên đề tài (before 200, after 960, bold 20pt)
    # 4..n-2: GVHD, SVTH, MSSV, Lớp (before 120, after 60, 14pt)
    # n-1: Địa điểm, thời gian (before 1600, after 0, bold 14pt)
    for idx, txt in enumerate(tail_items):
        is_last = idx == len(tail_items) - 1
        if idx == 0:
            _add_cover_p(txt, "CoverTitle", 14.0, True, 2200, 120)
        elif idx == 1:
            _add_cover_p(txt, "Normal", 14.0, False, 120, 60)
        elif idx == 2:
            _add_cover_p(txt, "Normal", 14.0, True, 120, 60)
        elif idx == 3:
            _add_cover_p(txt, "Normal", 20.0, True, 200, 960)
        elif is_last:
            _add_cover_p(txt, "Normal", 14.0, True, 1600, 0)
        else:
            _add_cover_p(txt, "Normal", 14.0, False, 120, 60)


def add_toc_section(doc: Document) -> None:
    """Chèn mục lục tự động Word SDT (TOC \\o "1-3" \\h \\z \\u) để Word COM cập nhật số trang."""
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.first_line_indent = Pt(0)
    title_p.paragraph_format.keep_with_next = True
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(6)
    r = title_p.add_run("MỤC LỤC")
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)

    toc_p = doc.add_paragraph(style="TOC 1")
    toc_p.paragraph_format.first_line_indent = Pt(0)
    toc_xml = (
        f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
        f'<w:r {nsdecls("w")}><w:instrText xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText></w:r>'
        f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="separate"/></w:r>'
        f'<w:r {nsdecls("w")}><w:t>Nhấn cập nhật trường để hiển thị mục lục.</w:t></w:r>'
        f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="end"/></w:r>'
    )
    for node in list(parse_xml(f'<w:p {nsdecls("w")}>{toc_xml}</w:p>')):
        toc_p._p.append(node)


def _compute_col_widths(
    col_count: int,
    col_weights: list[float] | None,
    headers: list[str],
    rows: list[list[str]],
) -> list[int]:
    if col_weights is not None:
        total_w = sum(col_weights)
        widths = [max(450, int(round(CONTENT_WIDTH_DXA * (w / total_w)))) for w in col_weights]
    else:
        # Ước lượng độ rộng hợp lý theo độ dài chữ tối đa mỗi cột (có chặn biên)
        scores = []
        for c in range(col_count):
            max_len = len(headers[c])
            for row in rows:
                max_len = max(max_len, len(row[c]))
            scores.append(max(6.0, min(float(max_len), 45.0)))
        total_s = sum(scores)
        widths = [max(600, int(round(CONTENT_WIDTH_DXA * (s / total_s)))) for s in scores]

    diff = CONTENT_WIDTH_DXA - sum(widths)
    widths[-1] += diff
    return widths


def _render_table(
    doc: Document,
    blk: TableBlock,
    caption_num: str,
    registry: dict[str, RefEntry],
    math_conv: MathConverter,
) -> None:
    # Caption phía trên bảng, giữ liền với bảng
    cap_p = doc.add_paragraph(style="Caption")
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.first_line_indent = Pt(0)
    cap_p.paragraph_format.keep_with_next = True
    cap_p.paragraph_format.space_before = Pt(6)
    cap_p.paragraph_format.space_after = Pt(4)
    append_inline_runs(
        cap_p,
        f"Bảng {caption_num}: {blk.title}",
        registry,
        math_conv,
        blk.file,
        blk.line,
        base_bold=True,
        font_pt=12.0,
    )

    col_count = len(blk.headers)
    widths = _compute_col_widths(col_count, blk.col_weights, blk.headers, blk.rows)

    tbl = doc.add_table(rows=1 + len(blk.rows), cols=col_count)
    tbl_el = tbl._tbl

    # Thiết lập tblPr: tổng rộng 9071 dxa, viền đen, layout fixed, cell margin
    tblPr = tbl_el.tblPr
    for child in list(tblPr):
        tblPr.remove(child)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{CONTENT_WIDTH_DXA}" w:type="dxa"/>'))
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:left w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:right w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:insideH w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:insideV w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            "</w:tblBorders>"
        )
    )
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tblPr.append(
        parse_xml(
            f'<w:tblCellMar {nsdecls("w")}>'
            '<w:top w:w="40" w:type="dxa"/>'
            '<w:left w:w="70" w:type="dxa"/>'
            '<w:bottom w:w="40" w:type="dxa"/>'
            '<w:right w:w="70" w:type="dxa"/>'
            "</w:tblCellMar>"
        )
    )

    tblGrid = tbl_el.tblGrid
    for child in list(tblGrid):
        tblGrid.remove(child)
    for w in widths:
        tblGrid.append(parse_xml(f'<w:gridCol {nsdecls("w")} w:w="{w}"/>'))

    def _fill_row(tr_idx: int, cells_txt: list[str], is_header: bool, src_line: int) -> None:
        tr = tbl.rows[tr_idx]._tr
        trPr = tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        if is_header:
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

        for c_idx, txt in enumerate(cells_txt):
            cell = tbl.rows[tr_idx].cells[c_idx]
            tcPr = cell._tc.get_or_add_tcPr()
            for old in list(tcPr):
                if old.tag in (qn("w:tcW"), qn("w:shd"), qn("w:vAlign")):
                    tcPr.remove(old)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{widths[c_idx]}" w:type="dxa"/>'))
            if is_header:
                tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="D9D9D9"/>'))
            tcPr.append(parse_xml(f'<w:vAlign {nsdecls("w")} w:val="center"/>'))

            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if is_header else blk.alignments[c_idx]
            pf = p.paragraph_format
            pf.first_line_indent = Pt(0)
            pf.line_spacing = 1.15
            pf.space_before = Pt(1.5)
            pf.space_after = Pt(1.5)
            if is_header:
                pf.keep_with_next = True
            append_inline_runs(
                p,
                txt,
                registry,
                math_conv,
                blk.file,
                src_line,
                base_bold=is_header,
                font_pt=11.0,
            )
            if p.alignment != WD_ALIGN_PARAGRAPH.CENTER and len(p.runs) == 0:
                p.add_run("")

    _fill_row(0, blk.headers, is_header=True, src_line=blk.header_line)
    for r_idx, row_cells in enumerate(blk.rows, start=1):
        _fill_row(r_idx, row_cells, is_header=False, src_line=blk.row_lines[r_idx - 1])

    # Khoảng đệm nhẹ sau bảng
    spacer = doc.add_paragraph()
    spacer.paragraph_format.first_line_indent = Pt(0)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(3)
    spacer.paragraph_format.line_spacing = 1.0


def _render_figure(
    doc: Document,
    blk: FigureBlock,
    caption_num: str,
    registry: dict[str, RefEntry],
    math_conv: MathConverter,
) -> None:
    img_p = doc.add_paragraph()
    img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_p.paragraph_format.first_line_indent = Pt(0)
    img_p.paragraph_format.line_spacing = 1.0
    img_p.paragraph_format.space_before = Pt(6)
    img_p.paragraph_format.space_after = Pt(3)
    img_p.paragraph_format.keep_with_next = True
    run = img_p.add_run()
    run.add_picture(str(blk.img_path), width=Cm(blk.width_cm))

    cap_p = doc.add_paragraph(style="Caption")
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.first_line_indent = Pt(0)
    cap_p.paragraph_format.space_before = Pt(0)
    cap_p.paragraph_format.space_after = Pt(6)
    append_inline_runs(
        cap_p,
        f"Hình {caption_num}: {blk.title}",
        registry,
        math_conv,
        blk.file,
        blk.line,
        base_bold=True,
        font_pt=12.0,
    )


def _render_code_block(doc: Document, blk: CodeBlock) -> None:
    keep_block = len(blk.lines) <= SHORT_CODE_MAX_LINES
    total = len(blk.lines)
    for idx, code_line in enumerate(blk.lines):
        expanded = code_line.replace("\t", "    ")
        leading_spaces = len(expanded) - len(expanded.lstrip(" "))
        body_txt = expanded.lstrip(" ")

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.first_line_indent = Pt(0)
        pf.left_indent = Pt(leading_spaces * 5.7)
        pf.line_spacing = 1.1
        pf.space_before = Pt(3 if idx == 0 else 0)
        pf.space_after = Pt(6 if idx == total - 1 else 0)
        pf.keep_together = True
        if keep_block and idx < total - 1:
            pf.keep_with_next = True

        run = p.add_run(body_txt if body_txt else " ")
        run.font.name = "Consolas"
        run.font.size = Pt(10.5)
        _set_run_all_fonts(run, "Consolas")


def render_chapter_into_doc(
    doc: Document,
    blocks: list[Any],
    chapter_id: int | str,
    table_nums: dict[int, str],
    figure_nums: dict[int, str],
    registry: dict[str, RefEntry],
    math_conv: MathConverter,
    ordered_list_counter: list[int],
    page_break_first_h1: bool,
) -> None:
    """Dựng toàn bộ block của một chương vào tài liệu Word."""
    chap_num_id = _ensure_chapter_num_id(doc, chapter_id) if isinstance(chapter_id, int) else 0
    first_h1_seen = False

    for blk in blocks:
        if isinstance(blk, HeadingBlock):
            style_name = f"Heading {blk.level}"
            p = doc.add_paragraph(style=style_name)
            pf = p.paragraph_format
            pf.first_line_indent = Pt(0)
            pf.keep_with_next = True

            if blk.level == 1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                if not first_h1_seen:
                    first_h1_seen = True
                    pf.page_break_before = page_break_first_h1
                else:
                    pf.page_break_before = True
                if isinstance(chapter_id, int):
                    _set_p_numpr(p, chap_num_id, ilvl=0)
                else:
                    _set_p_numpr(p, 0, ilvl=0)
                append_inline_runs(
                    p,
                    blk.text.upper() if "$" not in blk.text and "`" not in blk.text and "@" not in blk.text else blk.text,
                    registry,
                    math_conv,
                    blk.file,
                    blk.line,
                    base_bold=True,
                    font_pt=16.0,
                )
            elif blk.level in (2, 3):
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                if isinstance(chapter_id, int):
                    _set_p_numpr(p, chap_num_id, ilvl=blk.level - 1)
                else:
                    _set_p_numpr(p, 0, ilvl=blk.level - 1)
                append_inline_runs(
                    p,
                    blk.text,
                    registry,
                    math_conv,
                    blk.file,
                    blk.line,
                    base_bold=(blk.level in (2, 3)),
                    font_pt=14.0 if blk.level == 2 else 13.0,
                )
            else:
                # Heading 4: in nghiêng, không đánh số
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                _set_p_numpr(p, 0, ilvl=3)
                append_inline_runs(
                    p,
                    blk.text,
                    registry,
                    math_conv,
                    blk.file,
                    blk.line,
                    base_bold=True,
                    base_italic=False,
                    font_pt=13.0,
                )

        elif isinstance(blk, ParagraphBlock):
            p = doc.add_paragraph(style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pf = p.paragraph_format
            pf.first_line_indent = Cm(1.0)
            pf.line_spacing = 1.5
            pf.space_after = Pt(6)
            if blk.text.rstrip().endswith(":"):     # câu dẫn đi cùng công thức, danh sách, bảng phía sau
                pf.keep_with_next = True
            append_inline_runs(p, blk.text, registry, math_conv, blk.file, blk.line, font_pt=13.0)

        elif isinstance(blk, BibItemBlock):
            p = doc.add_paragraph(style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pPr = p._p.get_or_add_pPr()
            pPr.append(parse_xml(f'<w:tabs {nsdecls("w")}><w:tab w:val="left" w:pos="720"/></w:tabs>'))
            pPr.append(parse_xml(f'<w:ind {nsdecls("w")} w:left="720" w:hanging="720"/>'))
            p.paragraph_format.line_spacing = 1.3
            p.paragraph_format.space_after = Pt(4)
            r_lbl = p.add_run(blk.label)
            r_lbl.font.name = "Times New Roman"
            r_lbl.font.size = Pt(13.0)
            r_lbl.add_tab()
            append_inline_runs(p, blk.text, registry, math_conv, blk.file, blk.line, font_pt=13.0)

        elif isinstance(blk, ListBlock):
            num_id = _create_ordered_list_num_id(doc, ordered_list_counter) if blk.ordered else 11
            for item in blk.items:
                p = doc.add_paragraph(style="Normal")
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pf = p.paragraph_format
                pf.first_line_indent = Pt(0)
                pf.line_spacing = 1.5
                pf.space_after = Pt(4)
                _set_p_numpr(p, num_id, ilvl=item.level)
                append_inline_runs(p, item.text, registry, math_conv, item.file, item.line, font_pt=13.0)

        elif isinstance(blk, DisplayMathBlock):
            p = doc.add_paragraph(style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf = p.paragraph_format
            pf.first_line_indent = Pt(0)
            pf.line_spacing = 1.15
            pf.space_before = Pt(4)
            pf.space_after = Pt(6)
            omml_el = math_conv.to_omml(blk.latex, display=True, font_half_pt=26, file=blk.file, line=blk.line)
            p._p.append(omml_el)

        elif isinstance(blk, TableBlock):
            _render_table(doc, blk, table_nums[id(blk)], registry, math_conv)

        elif isinstance(blk, FigureBlock):
            _render_figure(doc, blk, figure_nums[id(blk)], registry, math_conv)

        elif isinstance(blk, CodeBlock):
            _render_code_block(doc, blk)


# ---------------------------------------------------------------------------
# Cập nhật trường & xuất PDF bằng Word COM qua PowerShell
# ---------------------------------------------------------------------------


def run_word_com_update(tasks: list[tuple[Path, Path | None]]) -> None:
    """Mở một tiến trình Word riêng, cập nhật TOC/fields và xuất PDF nếu được yêu cầu.

    Luôn đóng tài liệu và thoát Word trong khối finally; không chạm tới cửa sổ
    Word mà người dùng đang mở.
    """
    if not tasks:
        return

    lines_ps = [
        "$ErrorActionPreference = 'Stop'",
        "$word = $null",
        "try {",
        "    $word = New-Object -ComObject Word.Application",
        "    $word.Visible = $false",
        "    $word.DisplayAlerts = 0",
    ]
    for docx_path, pdf_path in tasks:
        d_str = str(docx_path.resolve()).replace("'", "''")
        lines_ps.append(f"    $doc = $null")
        lines_ps.append("    try {")
        lines_ps.append(f"        $doc = $word.Documents.Open('{d_str}', $false, $false)")
        lines_ps.append("        foreach ($toc in $doc.TablesOfContents) { $toc.Update() | Out-Null }")
        lines_ps.append("        $doc.Fields.Update() | Out-Null")
        lines_ps.append(
            "        foreach ($sec in $doc.Sections) { foreach ($ftr in $sec.Footers) { $ftr.Range.Fields.Update() | Out-Null } }"
        )
        lines_ps.append("        $doc.Repaginate()")
        lines_ps.append("        $doc.Save()")
        if pdf_path is not None:
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
            p_str = str(pdf_path.resolve()).replace("'", "''")
            lines_ps.append(f"        $doc.ExportAsFixedFormat('{p_str}', 17)")
        lines_ps.append("    } finally {")
        lines_ps.append("        if ($null -ne $doc) {")
        lines_ps.append("            try { $doc.Close([ref]$false) } catch {}")
        lines_ps.append("            [System.Runtime.Interopservices.Marshal]::ReleaseComObject($doc) | Out-Null")
        lines_ps.append("        }")
        lines_ps.append("    }")

    lines_ps.extend(
        [
            "} finally {",
            "    if ($null -ne $word) {",
            "        try { $word.Quit([ref]$false) } catch {}",
            "        [System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null",
            "    }",
            "    [GC]::Collect()",
            "    [GC]::WaitForPendingFinalizers()",
            "}",
        ]
    )

    with tempfile.NamedTemporaryFile("w", suffix=".ps1", encoding="utf-8-sig", delete=False) as tf:
        tf.write("\n".join(lines_ps))
        ps_path = Path(tf.name)

    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_path)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Word COM thất bại (mã {proc.returncode}):\n{proc.stdout}\n{proc.stderr}".strip()
            )
    finally:
        try:
            ps_path.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Quy trình dựng file đơn lẻ và bản đầy đủ
# ---------------------------------------------------------------------------


def build_all(
    targets: list[str] | None,
    build_full: bool,
    nguon_dir: Path,
    xuat_dir: Path,
    template_path: Path,
    pdf_dir: Path | None,
) -> int:
    if not template_path.is_file():
        print(f"LỖI: Không tìm thấy file mẫu '{template_path}'", file=sys.stderr)
        return 1

    math_conv = MathConverter()
    xuat_dir.mkdir(parents=True, exist_ok=True)

    # Quét TẤT CẢ nguồn hiện có để đăng ký nhãn và kiểm tra trùng ID (kể cả tham chiếu chéo chương)
    parsed_chapters: dict[str, tuple[list[SourceLine], list[Any], dict[int, str], dict[int, str]]] = {}
    registry: dict[str, RefEntry] = {}

    for key, _out_name, chap_id in CHAPTER_SPECS:
        files = find_chapter_sources(nguon_dir, key)
        if not files:
            continue
        src_lines = load_source_lines(files)
        if key == "trang_bia":
            parsed_chapters[key] = (src_lines, [], {}, {})
        else:
            blocks = parse_markdown_blocks(src_lines, nguon_dir, chap_id)
            t_nums, f_nums = register_chapter_refs(blocks, chap_id, registry)
            parsed_chapters[key] = (src_lines, blocks, t_nums, f_nums)

    target_keys = [k for k, _, _ in CHAPTER_SPECS] if build_full else (targets or [])
    com_tasks: list[tuple[Path, Path | None]] = []

    # 1. Dựng từng file chương được yêu cầu
    for key in target_keys:
        if key not in CHAPTER_MAP:
            print(f"LỖI: Không rõ mục tiêu '{key}'. Hợp lệ: {', '.join(CHAPTER_MAP)}", file=sys.stderr)
            return 1
        out_name, chap_id = CHAPTER_MAP[key]
        if key not in parsed_chapters:
            print(f"[BỎ QUA] {key}: không tìm thấy nguồn trong {nguon_dir}")
            continue

        out_path = xuat_dir / out_name
        doc = Document(str(template_path))
        _configure_section_geometry(doc.sections[0])

        src_lines, blocks, t_nums, f_nums = parsed_chapters[key]
        if key == "trang_bia":
            doc.sections[0].different_first_page_header_footer = True
            _clear_footer(doc.sections[0])
            render_cover_into_doc(doc, src_lines, registry, math_conv)
        else:
            _set_section_page_numbering(doc.sections[0], fmt="decimal", start=1)
            _add_centered_page_footer(doc.sections[0])
            ordered_counter = [200]
            render_chapter_into_doc(
                doc,
                blocks,
                chap_id,
                t_nums,
                f_nums,
                registry,
                math_conv,
                ordered_counter,
                page_break_first_h1=False,
            )

        doc.save(str(out_path))
        print(f"[OK] Đã tạo {out_path}")
        if pdf_dir is not None:
            com_tasks.append((out_path, pdf_dir / f"{out_path.stem}.pdf"))

    # 2. Dựng Bao_cao_day_du.docx khi có --tat-ca
    if build_full:
        full_path = xuat_dir / FULL_REPORT_FILENAME
        doc = Document(str(template_path))
        ordered_counter = [200]

        has_cover = "trang_bia" in parsed_chapters
        content_keys = [k for k, _, _ in CHAPTER_SPECS if k != "trang_bia" and k in parsed_chapters]

        if not has_cover and not content_keys:
            print(f"[BỎ QUA] Không có nguồn nào trong {nguon_dir} để dựng {FULL_REPORT_FILENAME}")
        else:
            # Section 0: Trang bìa (nếu có)
            sec0 = doc.sections[0]
            _configure_section_geometry(sec0)
            if has_cover:
                sec0.different_first_page_header_footer = True
                _clear_footer(sec0)
                render_cover_into_doc(doc, parsed_chapters["trang_bia"][0], registry, math_conv)
                sec_toc = doc.add_section(WD_SECTION.NEW_PAGE)
            else:
                sec_toc = sec0

            # Section 1: Mục lục (đánh số La Mã thường i, ii...)
            _configure_section_geometry(sec_toc)
            sec_toc.different_first_page_header_footer = False
            _set_section_page_numbering(sec_toc, fmt="lowerRoman", start=1)
            _add_centered_page_footer(sec_toc)
            add_toc_section(doc)

            # Section 2: Các chương + Tài liệu tham khảo + Phụ lục (đánh số 1, 2, ...)
            if content_keys:
                sec_body = doc.add_section(WD_SECTION.NEW_PAGE)
                _configure_section_geometry(sec_body)
                sec_body.different_first_page_header_footer = False
                _set_section_page_numbering(sec_body, fmt="decimal", start=1)
                _add_centered_page_footer(sec_body)

                for c_idx, key in enumerate(content_keys):
                    _, chap_id = CHAPTER_MAP[key]
                    _, blocks, t_nums, f_nums = parsed_chapters[key]
                    render_chapter_into_doc(
                        doc,
                        blocks,
                        chap_id,
                        t_nums,
                        f_nums,
                        registry,
                        math_conv,
                        ordered_counter,
                        page_break_first_h1=(c_idx > 0),
                    )

            doc.save(str(full_path))
            print(f"[OK] Đã tạo {full_path}")
            # Luôn cập nhật mục lục cho Bao_cao_day_du.docx qua Word COM
            full_pdf = (pdf_dir / f"{full_path.stem}.pdf") if pdf_dir is not None else None
            com_tasks.append((full_path, full_pdf))

    if com_tasks:
        print(f"[Word COM] Đang cập nhật trường / xuất PDF ({len(com_tasks)} file)...")
        run_word_com_update(com_tasks)
        for docx_p, pdf_p in com_tasks:
            if pdf_p is not None:
                print(f"[PDF] Đã xuất {pdf_p}")

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dung_docx.py",
        description="Dựng các file Word báo cáo từ nguồn Markdown trong bao_cao/nguon/.",
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help="Tên mục tiêu (ví dụ: chuong_3, trang_bia, tai_lieu_phu_luc)",
    )
    parser.add_argument(
        "--tat-ca",
        action="store_true",
        help="Dựng toàn bộ từng chương và Bao_cao_day_du.docx",
    )
    parser.add_argument(
        "--pdf",
        nargs="?",
        const=str(DEFAULT_PDF_DIR),
        default=None,
        help="Xuất thêm file PDF qua Word COM tới thư mục ngoài bao_cao/ (mặc định: ./pdf)",
    )
    parser.add_argument(
        "--nguon",
        default=str(SCRIPT_DIR),
        help="Thư mục chứa các file .md nguồn (mặc định: bao_cao/nguon)",
    )
    parser.add_argument(
        "--xuat",
        default=str(BAO_CAO_DIR),
        help="Thư mục xuất file .docx (mặc định: bao_cao)",
    )
    parser.add_argument(
        "--mau",
        default=str(DEFAULT_TEMPLATE),
        help="Đường dẫn tới file mẫu mau.docx",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.tat_ca and not args.targets:
        print("LỖI: Cần chỉ định tên chương (ví dụ: chuong_3) hoặc --tat-ca.", file=sys.stderr)
        return 1

    nguon_dir = Path(args.nguon).resolve()
    xuat_dir = Path(args.xuat).resolve()
    template_path = Path(args.mau).resolve()
    pdf_dir = Path(args.pdf).resolve() if args.pdf is not None else None

    if pdf_dir is not None:
        try:
            pdf_dir.relative_to(BAO_CAO_DIR.resolve())
            print(
                f"LỖI: Thư mục --pdf ({pdf_dir}) phải nằm ngoài bao_cao/.",
                file=sys.stderr,
            )
            return 1
        except ValueError:
            pass

    try:
        return build_all(
            targets=args.targets,
            build_full=args.tat_ca,
            nguon_dir=nguon_dir,
            xuat_dir=xuat_dir,
            template_path=template_path,
            pdf_dir=pdf_dir,
        )
    except BuildError as exc:
        print(f"LỖI [{exc.file_path}:{exc.line_no}]: {exc.message}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
