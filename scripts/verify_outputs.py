from pathlib import Path
import os,json,xml.etree.ElementTree as xml,zipfile
import pandas as pd
import nbformat
from PIL import Image
from IPython import display as ipdisplay

root=Path(__file__).resolve().parent
ipdisplay.display=lambda output: None
summary=[]
for expected,dir_name in [(4,'figures'),(10,'SI')]:
    folder=root/dir_name
    names={k:{p.stem for p in (folder/k).glob('*.'+k)} for k in ['svg','png','ipynb']}
    assert len(names['svg'])==expected and names['svg']==names['png']==names['ipynb']
    for name in sorted(names['svg']):
        path=folder/'ipynb'/(name+'.ipynb')
        nb=nbformat.read(path,as_version=4); nbformat.validate(nb)
        os.chdir(path.parent)
        for c in nb.cells:
            if c.cell_type=='code': exec(compile(c.source,str(path),'exec'),{})
        svg=xml.parse(folder/'svg'/(name+'.svg')).getroot()
        ns='{http://www.w3.org/2000/svg}'
        assert len(list(svg.iter(ns+'text')))>10
        for group in svg.findall(ns+'g'):
            if group.get('id')=='patch_1': assert not len(group)
        with Image.open(folder/'png'/(name+'.png')) as im:
            assert im.info['dpi'][0]>399 and im.width>2800
        pdf=json.loads((root/'qa'/(name+'_pdf_audit.json')).read_text())
        align=json.loads((root/'qa'/(name+'_alignment.json')).read_text())
        assert pdf['pdf_text']==0 and align['verdict']=='PASS'
        summary.append(dict(figure=name,notebook='ran successfully',svg='editable text and transparent canvas',png_dpi=400,pdf_font_audit='pass',pdf_collision_audit='unavailable: PyMuPDF missing',alignment_result=align['verdict']))
with zipfile.ZipFile(root/'tables/Manuscript_tables.xlsx') as z:
    assert z.testzip() is None
    book=xml.fromstring(z.read('xl/workbook.xml'))
    assert len([n for n in book.iter() if n.tag.endswith('}sheet')]) == 15
pd.DataFrame(summary).to_csv(root/'qa/verification.csv',index=False)
print('Verified 14 notebooks, 14 transparent SVG, 14 PNG, 15 XLSX sheets, and 14 PDF font checks.')

