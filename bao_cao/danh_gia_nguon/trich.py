# Trích văn bản báo cáo (kể cả công thức OMML) ra từng file theo chương
import sys, zipfile, re, os
from lxml import etree
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
M='{http://schemas.openxmlformats.org/officeDocument/2006/math}'
def kids(e,n): c=e.find(M+n); return tx(c) if c is not None else ''
def val(e,path,d):
    c=e.find(path)
    return d if c is None else c.get(M+'val','')
def tx(e):
    t=e.tag
    if t in (W+'t',M+'t'): return e.text or ''
    if t==M+'f': return f"({kids(e,'num')})/({kids(e,'den')})"
    if t==M+'sSub': return f"{kids(e,'e')}_{{{kids(e,'sub')}}}"
    if t==M+'sSup': return f"{kids(e,'e')}^{{{kids(e,'sup')}}}"
    if t==M+'sSubSup': return f"{kids(e,'e')}_{{{kids(e,'sub')}}}^{{{kids(e,'sup')}}}"
    if t==M+'nary': return f"{val(e,M+'naryPr/'+M+'chr','∫')}_{{{kids(e,'sub')}}}^{{{kids(e,'sup')}}} {kids(e,'e')}"
    if t==M+'d':
        b=val(e,M+'dPr/'+M+'begChr','('); en=val(e,M+'dPr/'+M+'endChr',')'); sp=val(e,M+'dPr/'+M+'sepChr','|')
        return b+sp.join(tx(c) for c in e.findall(M+'e'))+en
    if t==M+'rad': return f"sqrt({kids(e,'e')})"
    if t==M+'bar': return f"bar({kids(e,'e')})"
    if t==M+'acc': return f"{val(e,M+'accPr/'+M+'chr','^')}({kids(e,'e')})"
    if t==M+'limLow': return f"{kids(e,'e')}_{{{kids(e,'lim')}}}"
    if t==M+'m': return '['+'; '.join(', '.join(tx(c) for c in r.findall(M+'e')) for r in e.findall(M+'mr'))+']'
    if t==M+'eqArr': return ' ;; '.join(tx(c) for c in e.findall(M+'e'))
    if t in (W+'drawing',W+'pict'): return '[HINH]'
    if t==W+'br': return ' / '
    if t==W+'tab': return ' '
    if t in (W+'instrText',W+'delText',W+'pPr',W+'rPr'): return ''
    return ''.join(tx(c) for c in e)
def main(src,out):
    z=zipfile.ZipFile(src)
    body=etree.fromstring(z.read('word/document.xml')).find(W+'body')
    os.makedirs(out,exist_ok=True)
    name='00_dau'; buf={name:[]}; ch=0; nt=0; np_=0
    for el in body:
        if el.tag==W+'p':
            st=el.find(W+'pPr/'+W+'pStyle'); st=st.get(W+'val') if st is not None else ''
            s=tx(el)
            if st in('Heading1','u1') and s.strip():
                ch+=1; name=f'{ch:02d}'; buf[name]=[]
            if s.strip():
                lv=re.search(r'(\d)$',st)
                pre='#'*int(lv.group(1))+' ' if st.startswith(('Heading','u')) and lv else ''
                buf[name].append(f'{pre}[P{np_}] {s}')
            np_+=1
        elif el.tag==W+'tbl':
            buf[name].append(f'[TABLE {nt}]'); nt+=1
            for r in el.findall(W+'tr'):
                buf[name].append('| '+' | '.join(tx(c) for c in r.findall(W+'tc'))+' |')
        elif el.tag==W+'sdt':
            for p in el.iter(W+'p'): buf[name].append(tx(p))
    for k,v in buf.items():
        open(os.path.join(out,k+'.txt'),'w',encoding='utf-8').write('\n'.join(v))
    if len(sys.argv)>3:
        os.makedirs(sys.argv[3],exist_ok=True)
        for n in z.namelist():
            if n.startswith('word/media/'):
                open(os.path.join(sys.argv[3],os.path.basename(n)),'wb').write(z.read(n))
main(sys.argv[1],sys.argv[2])
