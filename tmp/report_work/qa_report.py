import sys,json,re
from pathlib import Path
sys.path.insert(0,str(Path('tmp/report_deps').resolve()))
import pymupdf as fitz
from PIL import Image,ImageDraw,ImageFont
root=Path('tmp/report_work');pdf=fitz.open(root/'rendered.pdf');out=root/'render';out.mkdir(exist_ok=True)
report=[]
for i,p in enumerate(pdf):
 text=p.get_text()
 headings=[l.strip() for l in text.splitlines() if re.match(r'^\d\.\d+\s',l.strip())]
 body=[b for b in p.get_text('blocks') if b[1]>65 and b[3]<716]
 report.append(dict(physical=i+1,headings=headings[:2],words=len(text.split()),bottom=max((b[3] for b in body),default=0),preview=text[:140].replace('\n',' | ')))
 p.get_pixmap(matrix=fitz.Matrix(1.25,1.25),alpha=False).save(out/f'page-{i+1}.png')
(root/'pagination.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('PDF pages',len(pdf))
for r in report:
 if r['physical']>18 and (r['headings'] or r['words']<30):print(r['physical'],r['headings'],r['words'],r['preview'][:70])
# Contact sheets retain every page for a complete visual sweep.
for start in range(0,len(pdf),12):
 sheet=Image.new('RGB',(2040,4*900),'#dddddd');d=ImageDraw.Draw(sheet)
 for j in range(start,min(start+12,len(pdf))):
  im=Image.open(out/f'page-{j+1}.png');im.thumbnail((660,855))
  x=(j-start)%3*680;y=(j-start)//3*900
  sheet.paste(im,(x,y+30));d.text((x+15,y+7),f'Physical page {j+1}',fill='black',font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20))
 sheet.save(out/f'contact-{start+1}.png')
