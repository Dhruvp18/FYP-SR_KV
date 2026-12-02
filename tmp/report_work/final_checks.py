import sys,json,re,zipfile,xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0,str(Path('tmp/report_deps').resolve()))
import pymupdf as fitz
from PIL import Image,ImageDraw,ImageFont
from content import PAGES
W=Path('tmp/report_work');pdf=fitz.open(W/'rendered.pdf')
assert len(pdf)==113,len(pdf)
def norm(t):return ' '.join(t.split()).replace('−','-')
for n,item in PAGES.items():
 assert norm(item['title']) in norm(pdf[n+17].get_text()),(n,item['title'])
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
docx=Path('output/SR_KV_Final_Report_113_Pages.docx')
with zipfile.ZipFile(docx) as z:
 assert z.testzip() is None
 xml=ET.fromstring(z.read('word/document.xml'))
 bookmarks={e.attrib['{'+ns['w']+'}name'] for e in xml.findall('.//w:bookmarkStart',ns)}
 links=[e.attrib.get('{'+ns['w']+'}anchor') for e in xml.findall('.//w:hyperlink',ns)]
 assert all(a in bookmarks for a in links if a)
 assert len(xml.findall('.//w:tbl',ns))==9
 app=z.read('docProps/app.xml').decode()
 assert '<Pages>113</Pages>' in app
 suspicious=[]
 for i,p in enumerate(pdf):
  text=p.get_text()
  assert '\ufffd' not in text,(i,'replacement glyph')
  if i>=18:assert f'Page {i-17}' in text,(i,'wrong page field')
  for b in p.get_text('dict')['blocks']:
   if 'lines' not in b:continue
   for line in b['lines']:
    for s in line['spans']:
     x0,y0,x1,y1=s['bbox']
     if x0<40 or x1>573 or y0<22 or y1>765:suspicious.append((i+1,s['text'],s['bbox']))
 assert not suspicious,suspicious[:10]
 for i in range(105,113):
  assert len(pdf[i].get_images())>=1,('missing paper page',i+1)

# Render final images for all pages, and enlarged source-code and front-matter panels.
out=W/'final_render';out.mkdir(exist_ok=True)
for i,p in enumerate(pdf):p.get_pixmap(matrix=fitz.Matrix(1.25,1.25),alpha=False).save(out/f'page-{i+1}.png')
for start in [1,5,9,49,53,57,75,79]:
 sheet=Image.new('RGB',(1530,2050),'#dddddd');d=ImageDraw.Draw(sheet)
 for j in range(4):
  page=start+j;im=Image.open(out/f'page-{page}.png')
  x=j%2*765;y=j//2*1025
  sheet.paste(im,(x,y+25));d.text((x+10,y+5),f'Page {page}',fill='black',font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18))
 sheet.save(out/f'review-{start}.png')
print(json.dumps({'pages':len(pdf),'all_body_headings_at_planned_pages':True,'toc_and_list_links':len(links),'tables':9,'paper_pages':8,'package_valid':True,'out_of_bounds_text':len(suspicious),'file_bytes':docx.stat().st_size},indent=2))
(W/'final_quality_checks.json').write_text(json.dumps({'pages':113,'all_body_headings_at_planned_pages':True,'toc_and_list_links':len(links),'tables':9,'paper_pages':8,'package_valid':True,'out_of_bounds_text':len(suspicious)},indent=2))
