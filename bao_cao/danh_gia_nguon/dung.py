# Dựng file Word đánh giá từ các file .md cùng thư mục (bỏ QUY_UOC.md)
import glob, os, re
import docx
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Pt, Cm

D = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(D, '..', 'Danh_gia_bao_cao_Nhom05.docx')
RONG = [1.0, 1.2, 4.5, 4.5, 4.5, 1.6, 8.4]  # cm, bảng 7 cột


TEX = {'alpha': 'α', 'eta': 'η', 'mu': 'μ', 'theta': 'θ', 'tau': 'τ', 'sum': 'Σ', 'le': '≤', 'ge': '≥', 'in': '∈', 'cdot': '·', 'times': '×'}


def tex(m):  # đổi công thức LaTeX ngắn thành chữ Unicode để dán được vào Word
    s = re.sub(r'\\hat\{(\w+)\}', lambda g: g[1] + '\u0302', m[1])
    s = re.sub(r'\\mathrm\{([^{}]*)\}', r'\1', s)
    while re.search(r'\\frac\{((?:[^{}]|\{[^{}]*\})*)\}\{((?:[^{}]|\{[^{}]*\})*)\}', s):
        s = re.sub(r'\\frac\{((?:[^{}]|\{[^{}]*\})*)\}\{((?:[^{}]|\{[^{}]*\})*)\}', r'(\1)/(\2)', s)
    s = re.sub(r'\\([a-zA-Z]+)', lambda g: TEX.get(g[1], g[1]), s)
    return s.replace('\\{', '{').replace('\\}', '}')


def chu(p, s):
    s = re.sub(r'\$([^$]+)\$', tex, s)
    for i, x in enumerate(re.split(r'(\*\*.+?\*\*|`[^`]+`)', s)):
        if x.startswith('**'):
            p.add_run(x[2:-2]).bold = True
        elif x.startswith('`'):
            p.add_run(x[1:-1]).font.name = 'Consolas'
        elif x:
            p.add_run(x)


def bang(d, rows):
    t = d.add_table(rows=len(rows), cols=len(rows[0]), style='Table Grid')
    for i, r in enumerate(rows):
        for j, v in enumerate(r[:len(rows[0])]):
            c = t.cell(i, j)
            if len(rows[0]) == len(RONG):
                c.width = Cm(RONG[j])
            p = c.paragraphs[0]
            chu(p, v)
            for run in p.runs:
                run.font.size = Pt(9)
                run.bold = run.bold or i == 0
    h = OxmlElement('w:tblHeader')
    t.rows[0]._tr.get_or_add_trPr().append(h)


d = docx.Document()
s = d.sections[0]
s.orientation = WD_ORIENT.LANDSCAPE
s.page_width, s.page_height = Cm(29.7), Cm(21)
s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2)
for name in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'Heading 3']:
    st = d.styles[name]
    st.font.name = 'Times New Roman'
    rf = st.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'):
        rf.set(qn(a), 'Times New Roman')
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:cstheme', 'w:eastAsiaTheme'):
        rf.attrib.pop(qn(a), None)
d.styles['Normal'].font.size = Pt(12)
d.add_paragraph('Đánh giá báo cáo Học máy – Nhóm 05', style='Title')

for f in sorted(glob.glob(os.path.join(D, '*.md'))):
    if f.endswith('QUY_UOC.md'):
        continue
    rows = []
    bo = False  # bỏ mục 'Phạm vi đã kiểm' (ghi chú quá trình rà soát)
    for line in open(f, encoding='utf-8').read().split('\n') + ['']:
        line = line.rstrip()
        if line.startswith('#'):
            bo = 'Phạm vi đã kiểm' in line
        if bo:
            continue
        if line.startswith('|'):
            cells = [c.strip() for c in line.strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?', c) for c in cells):
                rows.append(cells)
            continue
        if len(rows) == 1:
            rows = []
        if rows:
            bang(d, rows)
            rows = []
        m = re.match(r'(#+) (.*)', line)
        if m:
            d.add_heading(m[2], level=min(len(m[1]), 3))
        elif re.match(r'\s*[-*] ', line):
            chu(d.add_paragraph(style='List Bullet'), re.sub(r'^\s*[-*] ', '', line))
        elif line.strip():
            chu(d.add_paragraph(), line.lstrip('> '))

d.save(OUT)
print(OUT)
