"""Dựng các mục của báo cáo thành Word, mỗi mục một file trong bao_cao/viet_lai/ (mục 3.3 nằm ở bao_cao/chay_tay/).
Dùng lại bộ dựng bao_cao/nguon/dung_docx.py nên phông, bảng, công thức giống nhau.
    uv run --no-project --python 3.12 --with python-docx --with latex2mathml --with lxml \\
        python bao_cao/viet_lai/nguon/dung.py [muc_2_1 ...] [--pdf <thư mục ngoài repo>]
Bỏ tên mục: dựng mọi file .md đang có. Bảng và hình đánh số liên tục trong cả chương, @muc-/@bang-/@hinh- dùng được giữa các file."""
import argparse
import copy
import shutil
import sys
import time
from pathlib import Path

NGUON = Path(__file__).resolve().parent
BAO_CAO = NGUON.parents[1]
sys.path.insert(0, str(BAO_CAO / "nguon"))

import dung_docx as dd  # noqa: E402
from docx import Document  # noqa: E402
from docx.oxml import parse_xml  # noqa: E402
from docx.oxml.ns import nsdecls, qn  # noqa: E402

# tên file nguồn -> (chương, số mục đầu tiên trong file, tên file Word)
MUC = {
    "muc_1": (1, 1, "Chuong_1_Gioi_thieu_bai_toan.docx"),
    "muc_2_1": (2, 1, "2.1_Kien_thuc_nen_tang.docx"),
    "muc_2_2": (2, 2, "2.2_Cac_mo_hinh_lien_quan.docx"),
    "muc_2_3": (2, 3, "2.3_Lua_chon_mo_hinh.docx"),
    "muc_3_1": (3, 1, "3.1_Kien_truc_tong_the.docx"),
    "muc_3_2": (3, 2, "3.2_Cac_buoc_trien_khai.docx"),
    "muc_3_4": (3, 4, "3.4_Thuat_toan.docx"),
    "muc_4_1": (4, 1, "4.1_Du_lieu_thuc_nghiem.docx"),
    "muc_4_2": (4, 2, "4.2_Cau_hinh_va_moi_truong.docx"),
    "muc_4_3": (4, 3, "4.3_Phuong_phap_danh_gia.docx"),
    "muc_4_4": (4, 4, "4.4_Ket_qua_thuc_nghiem.docx"),
    "muc_4_5": (4, 5, "4.5_Phan_tich_va_so_sanh.docx"),
    "muc_4_6": (4, 6, "4.6_Thao_luan.docx"),
    "muc_5": (5, 1, "Chuong_5_Ket_luan_va_huong_phat_trien.docx"),
    "phu_luc": ("PL", 1, "References_va_Appendix.docx"),
}


def _danh_so(doc, chuong, muc):
    """Tiêu đề bắt đầu ở <chương>.<mục>: chép kiểu đánh số của mẫu và đổi start. numId 100 + chương là số bộ dựng dùng."""
    numbering = doc.part.numbering_part.numbering_definitions._numbering
    goc = next(a for a in numbering.findall(qn("w:abstractNum")) if a.get(qn("w:abstractNumId")) == "9")
    moi = copy.deepcopy(goc)
    moi.set(qn("w:abstractNumId"), "93")
    for the in ("w:nsid", "w:tmpl", "w:styleLink", "w:numStyleLink"):
        for e in moi.findall(qn(the)):
            moi.remove(e)
    for lvl in moi.findall(qn("w:lvl")):
        i = int(lvl.get(qn("w:ilvl")))
        if i < 2:
            lvl.find(qn("w:start")).set(qn("w:val"), str((chuong, muc)[i]))
    goc.addnext(moi)
    numbering.append(parse_xml(f'<w:num {nsdecls("w")} w:numId="{100 + chuong}"><w:abstractNumId w:val="93"/></w:num>'))


def doc_nguon():
    """Đọc mọi mục, đăng ký tham chiếu theo chương. Trả về {mục: block}, số bảng, số hình, bảng tham chiếu."""
    khoi, so_bang, so_hinh, registry = {}, {}, {}, {}
    for chuong in dict.fromkeys(c for c, _, _ in MUC.values()):
        ca_chuong, dem = [], 0
        for ten, (c, muc, _) in MUC.items():
            f = NGUON / f"{ten}.md"
            if c != chuong or not f.exists():
                continue
            khoi[ten] = dd.parse_markdown_blocks(dd.load_source_lines([f]), NGUON, chuong)
            h1 = [b for b in khoi[ten] if isinstance(b, dd.HeadingBlock) and b.level == 1]
            con_lai = [b for b in khoi[ten] if b not in h1]
            if chuong == "PL":
                ca_chuong += khoi[ten]
                continue
            ca_chuong += h1
            while dem < muc - 1:                  # mục viết ở file khác (3.3): giữ chỗ để số không lệch
                ca_chuong.append(dd.HeadingBlock(2, "giữ chỗ", None, f, 0))
                dem += 1
            ca_chuong += con_lai
            dem += sum(isinstance(b, dd.HeadingBlock) and b.level == 2 for b in con_lai)
        b, h = dd.register_chapter_refs(ca_chuong, chuong, registry)
        so_bang |= b
        so_hinh |= h
    return khoi, so_bang, so_hinh, registry


def dung(ten, khoi, so_bang, so_hinh, registry, math_conv):
    chuong, muc, ten_file = MUC[ten]
    doc = Document(str(dd.DEFAULT_TEMPLATE))
    dd._configure_section_geometry(doc.sections[0])
    dd._set_section_page_numbering(doc.sections[0], fmt="decimal", start=1)
    dd._add_centered_page_footer(doc.sections[0])
    if chuong != "PL":
        _danh_so(doc, chuong, muc)
    dd.render_chapter_into_doc(doc, khoi[ten], chuong, so_bang, so_hinh, registry, math_conv, [200], False)
    for p in doc.paragraphs:                       # giãn dòng 1,3 cho phần chữ
        if p.style.name == "Normal" and p.paragraph_format.line_spacing == 1.5:
            p.paragraph_format.line_spacing = 1.3
        if p.style.name == "Heading 1" and p.text.startswith("PHỤ LỤC B"):      # phụ lục B chỉ một dòng: không sang trang
            p.paragraph_format.page_break_before = False
    for p in doc.paragraphs:                       # giả mã: in đậm tên thuật toán, nhãn đầu vào, đầu ra và tên nhóm bước
        if len(p.runs) == 1 and p.runs[0].font.name == "Consolas":
            r, chu = p.runs[0], p.text
            nhan = next((n for n in ("Đầu vào:", "Đầu ra:") if chu.startswith(n)), None)
            if nhan:
                sau = copy.deepcopy(r._r)
                r._r.addnext(sau)
                r.text, r.bold = nhan, True
                p.runs[1].text = chu[len(nhan):]
            elif not chu[:1].isdigit() and not p.paragraph_format.left_indent:
                r.bold = True
    for t in doc.tables:                           # bảng ngắn không bị cắt qua hai trang
        if 1 < len(t.rows) <= 14:
            for r in t.rows[:-1]:
                for o in r.cells:
                    for p in o.paragraphs:
                        p.paragraph_format.keep_with_next = True
    out = NGUON.parent / ten_file
    for lan in range(10):                          # Windows có thể khóa file trong chốc lát khi quét
        try:
            doc.save(str(out))
            break
        except OSError:
            if lan == 9:
                raise
            time.sleep(0.5)
    print(f"Đã tạo {out.relative_to(BAO_CAO.parent)}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("muc", nargs="*", help="tên mục: " + ", ".join(MUC))
    p.add_argument("--pdf", help="xuất thêm PDF vào thư mục này (ngoài bao_cao/) để xem lại")
    a = p.parse_args()
    if sai := [m for m in a.muc if m not in MUC]:
        p.error(f"không có mục {sai}")
    try:
        kq = doc_nguon()
        math_conv = dd.MathConverter()
        files = [dung(m, *kq, math_conv) for m in (a.muc or list(kq[0]))]
    except dd.BuildError as e:
        sys.exit(f"LỖI {e}")
    if a.pdf:
        thu_muc = Path(a.pdf).resolve()
        thu_muc.mkdir(parents=True, exist_ok=True)
        ban_sao = [Path(shutil.copy2(f, thu_muc / f.name)) for f in files]
        dd.run_word_com_update([(f, f.with_suffix(".pdf")) for f in ban_sao])
        print(f"Đã xuất PDF vào {a.pdf}")


if __name__ == "__main__":
    main()
