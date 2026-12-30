"""Đổi các file .md chạy tay thành Word, mỗi bài toán một file trong bao_cao/chay_tay/.
Dùng lại bộ dựng của báo cáo (bao_cao/nguon/dung_docx.py) nên phông, cỡ chữ, bảng, công thức giống báo cáo.
Chạy (không cần cài thêm gì vào Python của dự án):
    uv run --no-project --python 3.12 --with python-docx --with latex2mathml --with lxml \\
        python bao_cao/chay_tay/nguon/dung.py luat_rui_ro_huy [--pdf <thư mục>]
Bỏ tên bài toán: dựng mọi file .md đang có."""
import argparse
import copy
import shutil
import sys
from pathlib import Path

NGUON = Path(__file__).resolve().parent
BAO_CAO = NGUON.parents[1]
sys.path.insert(0, str(BAO_CAO / "nguon"))

import dung_docx as dd  # noqa: E402
from docx import Document  # noqa: E402
from docx.oxml import parse_xml  # noqa: E402
from docx.oxml.ns import nsdecls, qn  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402

# bài toán -> (số thứ tự trong mục 3.3, tên file Word); thứ tự theo mục "Triển khai từng mô hình" của báo cáo
BAI = {
    "xac_suat_huy": (1, "3.3.1_Xac_suat_huy_Random_Forest.docx"),
    "thoi_diem_huy": (2, "3.3.2_Thoi_diem_huy_Random_Forest.docx"),
    "luat_rui_ro_huy": (3, "3.3.3_Luat_rui_ro_huy_Decision_Tree.docx"),
    "du_bao_phong": (4, "3.3.4_Du_bao_phong_Ridge_Regression.docx"),
    "review_khan": (5, "3.3.5_Danh_gia_khan_Logistic_Regression.docx"),
    "cam_xuc": (6, "3.3.6_Cam_xuc_Softmax_Regression.docx"),
    "so_sao": (7, "3.3.7_So_sao_Lasso_Regression.docx"),
}


def _danh_so(doc, thu_tu):
    """Bộ đánh số tiêu đề bắt đầu ở 3.3.<thứ tự>. File không có Heading 1, 2 nên Word lấy số chương và số mục từ giá trị
    start của kiểu đánh số, vì vậy chép kiểu của mẫu ra và đổi start. numId 103 là số render_chapter_into_doc dùng cho chương 3."""
    numbering = doc.part.numbering_part.numbering_definitions._numbering
    goc = next(a for a in numbering.findall(qn("w:abstractNum")) if a.get(qn("w:abstractNumId")) == "9")
    moi = copy.deepcopy(goc)
    moi.set(qn("w:abstractNumId"), "93")
    for the in ("w:nsid", "w:tmpl", "w:styleLink", "w:numStyleLink"):
        for e in moi.findall(qn(the)):
            moi.remove(e)
    for lvl in moi.findall(qn("w:lvl")):
        i = int(lvl.get(qn("w:ilvl")))
        if i < 3:
            lvl.find(qn("w:start")).set(qn("w:val"), str((3, 3, thu_tu)[i]))
    goc.addnext(moi)
    numbering.append(parse_xml(f'<w:num {nsdecls("w")} w:numId="103"><w:abstractNumId w:val="93"/></w:num>'))


def _gon_trang(doc, co_chu=9.5, co_bang=8.5, le_doc=1.1, pad_doc=18):
    """Định dạng gọn gàng riêng cho các file chạy tay để mỗi file nằm trong khoảng 3-4 trang mà giữ nguyên 100% công thức và số liệu."""
    sec = doc.sections[0]
    sec.top_margin = Cm(le_doc)
    sec.bottom_margin = Cm(le_doc)
    sec.left_margin = Cm(1.3)
    sec.right_margin = Cm(1.3)
    sec.footer_distance = Cm(0.55)
    sz_body = str(int(co_chu * 2))
    sz_tbl = str(int(co_bang * 2))

    for p in doc.paragraphs:
        st = p.style.name if p.style else ""
        pf = p.paragraph_format
        pf.line_spacing = 1.03
        if st.startswith("Heading 3"):
            pf.space_before, pf.space_after = Pt(1.5), Pt(1.5)
            for r in p.runs:
                r.font.size = Pt(co_chu + 1.5)
        elif st.startswith("Heading 4"):
            pf.space_before, pf.space_after = Pt(3.5), Pt(1.0)
            for r in p.runs:
                r.font.size = Pt(co_chu + 0.5)
        else:
            pf.space_before, pf.space_after = Pt(0.5), Pt(1.0)
            for r in p.runs:
                r.font.size = Pt(co_chu)
        # Đặt lại cỡ chữ cho công thức OMML (m:r/w:rPr/w:sz)
        for mr in p._p.findall(".//" + qn("m:r")):
            rpr = mr.find(qn("w:rPr"))
            if rpr is None:
                rpr = parse_xml(f'<w:rPr {nsdecls("w")}/>')
                mr.insert(0, rpr)
            for tag in ("w:sz", "w:szCs"):
                el = rpr.find(qn(tag))
                if el is None:
                    el = parse_xml(f'<{tag} {nsdecls("w")} w:val="{sz_body}"/>')
                    rpr.append(el)
                else:
                    el.set(qn("w:val"), sz_body)

    rong_bang_dxa = int((21.0 - 2.6) / 2.54 * 1440)
    for tbl in doc.tables:
        tblPr = tbl._tbl.tblPr
        tblW = tblPr.find(qn("w:tblW"))
        if tblW is not None:
            tblW.set(qn("w:w"), str(rong_bang_dxa))
            tblW.set(qn("w:type"), "dxa")
        # Thu gọn padding ô bảng
        tblCellMar = tblPr.find(qn("w:tblCellMar"))
        if tblCellMar is not None:
            tblPr.remove(tblCellMar)
        tblPr.append(parse_xml(
            f'<w:tblCellMar {nsdecls("w")}>'
            f'<w:top w:w="{pad_doc}" w:type="dxa"/><w:bottom w:w="{pad_doc}" w:type="dxa"/>'
            '<w:left w:w="40" w:type="dxa"/><w:right w:w="40" w:type="dxa"/>'
            '</w:tblCellMar>'
        ))
        for row in tbl.rows:
            for cell in row.cells:
                tcPr = cell._tc.tcPr
                tcMar = tcPr.find(qn("w:tcMar")) if tcPr is not None else None
                if tcMar is not None:
                    tcPr.remove(tcMar)
                for p in cell.paragraphs:
                    pf = p.paragraph_format
                    pf.line_spacing = 1.0
                    pf.space_before, pf.space_after = Pt(0), Pt(0)
                    pf.keep_with_next = False
                    for r in p.runs:
                        r.font.size = Pt(co_bang)
                    for mr in p._p.findall(".//" + qn("m:r")):
                        rpr = mr.find(qn("w:rPr"))
                        if rpr is None:
                            rpr = parse_xml(f'<w:rPr {nsdecls("w")}/>')
                            mr.insert(0, rpr)
                        for tag in ("w:sz", "w:szCs"):
                            el = rpr.find(qn(tag))
                            if el is None:
                                el = parse_xml(f'<{tag} {nsdecls("w")} w:val="{sz_tbl}"/>')
                                rpr.append(el)
                            else:
                                el.set(qn("w:val"), sz_tbl)


def dung(bai, math_conv):
    thu_tu, ten_file = BAI[bai]
    nguon = dd.load_source_lines([NGUON / f"{bai}.md"])
    blocks = dd.parse_markdown_blocks(nguon, NGUON, 3)
    registry = {}
    so_bang, so_hinh = dd.register_chapter_refs(blocks, f"3.3.{thu_tu}", registry)      # Bảng 3.3.<bài>.1, .2 ...
    doc = Document(str(dd.DEFAULT_TEMPLATE))
    dd._configure_section_geometry(doc.sections[0])
    dd._set_section_page_numbering(doc.sections[0], fmt="decimal", start=1)
    dd._add_centered_page_footer(doc.sections[0])
    _danh_so(doc, thu_tu)
    dd.render_chapter_into_doc(doc, blocks, 3, so_bang, so_hinh, registry, math_conv, [200], False)
    if bai in ("thoi_diem_huy", "cam_xuc"):
        _gon_trang(doc, co_chu=8.5, co_bang=7.5, le_doc=0.95, pad_doc=10)
    else:
        _gon_trang(doc)
    out = NGUON.parent / ten_file
    doc.save(str(out))
    print(f"Đã tạo {out.relative_to(BAO_CAO.parent)}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bai", nargs="*", help="tên bài toán: " + ", ".join(BAI))
    p.add_argument("--pdf", help="xuất thêm PDF vào thư mục này (ngoài bao_cao/) để xem lại bản dựng")
    a = p.parse_args()
    if sai := [b for b in a.bai if b not in BAI]:
        p.error(f"không có bài toán {sai}")
    math_conv = dd.MathConverter()
    files = [dung(b, math_conv) for b in (a.bai or [b for b in BAI if (NGUON / f"{b}.md").exists()])]
    if a.pdf:
        thu_muc = Path(a.pdf).resolve()
        thu_muc.mkdir(parents=True, exist_ok=True)
        ban_sao = [Path(shutil.copy2(f, thu_muc / f.name)) for f in files]        # Word mở bản sao, không ghi lại file gốc
        dd.run_word_com_update([(f, f.with_suffix(".pdf")) for f in ban_sao])
        print(f"Đã xuất PDF vào {a.pdf}")


if __name__ == "__main__":
    main()
