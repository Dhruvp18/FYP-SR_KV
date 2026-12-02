import sys,json,math,textwrap,hashlib
from pathlib import Path
ROOT=Path.cwd(); WORK=ROOT/'tmp/report_work'; ASSETS=WORK/'assets'
sys.path.insert(0,str(ROOT/'tmp/report_deps'))
from PIL import Image,ImageDraw,ImageFont
import pymupdf as fitz
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_BREAK,WD_LINE_SPACING,WD_TAB_ALIGNMENT
from docx.enum.section import WD_SECTION_START
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from content import PAGES,REFERENCES

OUT=ROOT/'output'; OUT.mkdir(exist_ok=True)
audit={}
def records(path):return [json.loads(x) for x in (ROOT/path).read_text(encoding='utf-8').splitlines() if x.strip()]
def grouped(rows,keys):
 d={}
 for r in rows:d.setdefault(tuple(r.get(k) for k in keys),[]).append(r)
 return d
for directory in ['conversation_pilot_v1','conversation_pilot_30_40_v1','consensus_update_30_40_v1']:
 path=f'results/{directory}/pilot.jsonl'; rows=records(path)
 groups=grouped(rows,['method','budget','variant'] if directory.startswith('consensus') else ['method','budget'])
 cells={str(k):dict(n=len(v),accuracy=sum(r['accuracy'] for r in v)/len(v)) for k,v in groups.items()}
 assert not any(r.get('error') for r in rows)
 assert all(r.get('conservation_ok',True) and r.get('pre_question_conservation_ok',True) for r in rows)
 audit[directory]=dict(path=path,records=len(rows),cells=cells,sha256=hashlib.sha256((ROOT/path).read_bytes()).hexdigest())
 expected=1650 if directory.startswith('consensus') else 900
 assert len(rows)==expected,(directory,len(rows))
 checks=grouped(rows,['method','budget','variant','sample_idx'])
 assert len(checks)==len(rows),'duplicate records'
 # Confirm that all compared methods used one context for a paired sample.
 contexts={}
 for r in rows:contexts.setdefault((r['variant'],r['sample_idx']),set()).add(r.get('context_sha256'))
 assert all(len(v)==1 for v in contexts.values())

attr=records('results/phase8_gist_attr_qwen2.5-1.5b.jsonl')
fullattr=records('results/phase8_gist_attr_full_qwen2.5-1.5b.jsonl')
ag=grouped(attr,['method','budget']); assert len(attr)==300 and len(fullattr)==50
audit['attribution']={str(k):{'n':len(v),'accuracy':sum(r['accuracy'] for r in v)/len(v)} for k,v in ag.items()}
assert sum(r['accuracy'] for r in fullattr)==42
incident=json.loads((ROOT/'results/incident_stream_v1/sanity_analysis.json').read_text())
assert incident['n_records']==72
incident_rows=records('results/incident_stream_v1/sanity_part0.jsonl')+records('results/incident_stream_v1/sanity_part1.jsonl')
assert len(incident_rows)==72
for method,rows in grouped(incident_rows,['method']).items():
 assert len(rows)==12
 assert abs(sum(r['accuracy'] for r in rows)/12-incident['summary'][method[0]]['accuracy'])<1e-12
assert not json.loads((ROOT/'results/incident_stream_v1/sanity_gate.json').read_text())['pass']
audit['incident']=incident['summary']
(WORK/'evidence_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')

# Local figures use high-resolution type and simple shapes, with values from raw records.
FONTS=Path('C:/Windows/Fonts')
def font(n,bold=False):return ImageFont.truetype(str(FONTS/('arialbd.ttf' if bold else 'arial.ttf')),n)
def canvas(w=1500,h=600):
 im=Image.new('RGB',(w,h),'white');return im,ImageDraw.Draw(im)
def centered(draw,xy,s,size=30,bold=False,fill='#151515'):
 draw.multiline_text(xy,s,font=font(size,bold),fill=fill,anchor='mm',align='center',spacing=8)
def box(draw,rect,label,fill='#f3f3f3',size=29):
 draw.rounded_rectangle(rect,radius=12,fill=fill,outline='#555555',width=3)
 centered(draw,((rect[0]+rect[2])/2,(rect[1]+rect[3])/2),label,size,True)
def arrow(draw,a,b):
 draw.line([a,b],fill='#777777',width=4)
 ang=math.atan2(b[1]-a[1],b[0]-a[0]); size=15
 draw.polygon([b,(b[0]-size*math.cos(ang-.5),b[1]-size*math.sin(ang-.5)),(b[0]-size*math.cos(ang+.5),b[1]-size*math.sin(ang+.5))],fill='#777777')
def save(im,name):im.save(ASSETS/f'{name}.png')
im,d=canvas(h=540)
for rect,label in [((35,50,430,185),'Protocol and task'),((550,50,945,185),'Model and attention'),((1065,50,1460,185),'Cache policy'),((35,325,430,460),'Records and analysis'),((550,325,945,460),'Scoring and centroids'),((1065,325,1460,460),'Rotary alignment')]:box(d,rect,label)
for a,b in [((430,118),(550,118)),((945,118),(1065,118)),((1260,185),(1260,325)),((1065,393),(945,393)),((550,393),(430,393))]:arrow(d,a,b)
save(im,'architecture')
im,d=canvas(h=590)
box(d,(25,200,270,360),'Researcher',fill='#f8e7e9')
for y,s in [(40,'Freeze protocol'),(185,'Run sanity stage'),(330,'Execute or resume pilot'),(475,'Audit and interpret')]:
 box(d,(520,y,1370,y+100),s);arrow(d,(270,280),(520,y+50))
save(im,'usecase')
im,d=canvas(h=590)
xs=[140,530,930,1340]
for x,t in zip(xs,['Evaluator','Model','Cache','Record writer']):
 centered(d,(x,35),t,28,True);d.line([(x,70),(x,570)],fill='#c9c9c9',width=3)
for y,a,b,label in [(130,0,1,'Load context and forward'),(230,1,2,'Attention then compress'),(330,0,1,'Append delayed question'),(430,1,0,'Generate answer'),(530,0,3,'Save answer and statistics')]:
 arrow(d,(xs[a],y),(xs[b],y));centered(d,((xs[a]+xs[b])/2,y-26),label,24)
save(im,'sequence')
im,d=canvas(h=600)
for rect,t in [((20,40,450,155),'Freeze setup'),((535,40,965,155),'Sanity and accounting'),((1050,40,1480,155),'Full reference passes'),((20,390,450,530),'Preserve failed diagnostics'),((535,390,965,530),'Interpret paired effects'),((1050,390,1480,530),'Run matched pilot')]:box(d,rect,t,size=25)
for a,b in [((450,100),(535,100)),((965,100),(1050,100)),((1265,155),(1265,390)),((1050,460),(965,460)),((1080,155),(235,390))]:arrow(d,a,b)
centered(d,(1320,275),'Yes',24);centered(d,(610,275),'No',24)
save(im,'activity')
im,d=canvas(h=580)
for rect,t in [((30,40,450,185),'Evaluation and metrics'),((540,40,960,185),'Attention integration'),((1050,40,1470,185),'Cache base and policies'),((30,360,450,505),'Records and analysis'),((540,360,960,505),'Scoring and clustering'),((1050,360,1470,505),'Position metadata')]:box(d,rect,t,size=25)
for a,b in [((450,110),(540,110)),((960,110),(1050,110)),((240,185),(240,360)),((1150,185),(850,360)),((1260,185),(1260,360))]:arrow(d,a,b)
save(im,'components')
im,d=canvas(h=430);parts=[(100,'Sinks','#dedede'),(610,'Exact historical picks','#f1f1f1'),(250,'Centroids','#f8e7e9'),(380,'Recent window','#e5e5e5')];x=80
for w,t,c in parts:
 d.rectangle((x,115,x+w,265),fill=c,outline='#555555',width=3);centered(d,(x+w/2,190),t,22,True);x+=w
centered(d,(750,335),'The four regions share one retained entry budget',30)
save(im,'budget')
im,d=canvas(h=510)
for i in range(8):box(d,(50+i*170,40,180+i*170,145),f'Entry {i+1}',size=22)
box(d,(300,335,660,465),'Representative A',fill='#f8e7e9',size=27)
box(d,(850,335,1210,465),'Representative B',fill='#eeeeee',size=27)
for i in range(8):arrow(d,(115+i*170,145),(480 if i%2==0 else 1030,335))
centered(d,(750,248),'Similarity grouping then position alignment and weighted aggregation',25)
save(im,'merge')
im,d=canvas(h=470)
labels=['Contracts','Sanity','Ablations','Task pilots','Analysis']
for i,s in enumerate(labels):
 x=25+i*298;box(d,(x,150,x+250,310),s,fill='#f8e7e9' if i==2 else '#f2f2f2',size=28)
 if i<4:arrow(d,(x+250,230),(x+298,230))
centered(d,(750,65),'Development stages and evidence dependencies',32,True)
centered(d,(750,390),'A valid negative result is an outcome of the analysis stage',27)
save(im,'stages')

def chart(name,groups,series,title,reference=None):
 im,d=canvas(1500,690); left=120;right=1440;top=110;bottom=520
 centered(d,(750,42),title,34,True)
 for val in [0,20,40,60,80,100]:
  y=bottom-(bottom-top)*val/100;d.line([(left,y),(right,y)],fill='#dddddd',width=2);d.text((55,y-16),str(val),font=font(23),fill='#555555')
 d.text((20,80),'%',font=font(24),fill='black')
 colors=['#353535','#999999','#d7d7d7','#bb1730']
 width=(right-left)/len(groups);bar=min(105,width/(len(series)+1.4))
 for j,(label,values) in enumerate(series):
  col=colors[j%4]
  for i,v in enumerate(values):
   x=left+width*(i+.5)+(j-(len(series)-1)/2)*bar*1.15
   y=bottom-(bottom-top)*v/100
   d.rectangle((x-bar/2,y,x+bar/2,bottom),fill=col,outline='#444444',width=1)
   centered(d,(x,y-22),f'{v:.1f}'.rstrip('0').rstrip('.') if v%1 else str(int(v)),23,True)
 for i,g in enumerate(groups):centered(d,(left+width*(i+.5),565),g,26,True)
 for j,(label,_) in enumerate(series):
  x=125+j*330;d.rectangle((x,620,x+25,645),fill=colors[j%4]);d.text((x+36,616),label,font=font(23),fill='#151515')
 if reference is not None:
  y=bottom-(bottom-top)*reference/100
  for x in range(left,right,22):d.line((x,y,min(x+12,right),y),fill='#a11226',width=3)
  d.text((left+10,y-32),f'Full cache {reference:g}%',font=font(23),fill='#a11226')
 save(im,name)
chart('attribution',['10% budget','15% budget'],[(label,[round(sum(r['accuracy'] for r in ag[(m,b)])/len(ag[(m,b)])*100) for b in [.1,.15]]) for m,label in [('snapkv_unified','SnapKV style'),('centroid_merge','Centroid merge'),('sr_kv','SR-KV')]],'Attribution accuracy with 50 questions per cell',84)
for name,directory,bs in [('conversation_low','conversation_pilot_v1',[.1,.2]),('conversation_high','conversation_pilot_30_40_v1',[.3,.4])]:
 rows=records(f'results/{directory}/pilot.jsonl');gs=grouped(rows,['method','budget'])
 series=[]
 for m,l in [('streaming_llm','Streaming'),('snapkv_unified','SnapKV style'),('recency_hard_evict','Recency only'),('sr_kv','SR-KV')]:
  series.append((l,[round(sum(r['accuracy'] for r in gs[(m,b)])/len(gs[(m,b)])*100) for b in bs]))
 chart(name,[f'{int(b*100)}% budget' for b in bs],series,'Conversation answer accuracy with 50 paired conversations')
# A one-series chart avoids implying independence among the twelve stream checkpoints.
chart('incident',['Full','Stream','Attention','Recency','Centroid','SR-KV'],[('Sanity stage accuracy',[50,25,25,100*5/12,100*4/12,100*5/12])],'Incident sanity diagnostic with a failed full cache gate')

# Crop the original institute emblem and selected presentation diagrams directly.
d=fitz.open(ROOT/'Final Report.pdf');p=d[0]
p.get_pixmap(matrix=fitz.Matrix(3,3),clip=fitz.Rect(250,435,365,548)).save(ASSETS/'vjti_logo.png')
deck=fitz.open(ROOT/'Red Black Bold Pitch Deck Presentation.pdf')
for i,name,rect in [(5,'slide_6',None),(8,'slide_9',(0.51,.13,.95,.95)),(10,'slide_11',None),(14,'slide_15',None),(4,'slide_5',None)]:
 p=deck[i];r=p.rect
 clip=fitz.Rect(rect[0]*r.width,rect[1]*r.height,rect[2]*r.width,rect[3]*r.height) if rect else r
 p.get_pixmap(matrix=fitz.Matrix(1.8,1.8),clip=clip).save(ASSETS/f'{name}.png')

doc=Document()
styles=doc.styles
for name in ['Normal','Title','Heading 1','Heading 2','Heading 3','Caption']:
 st=styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
 st.font.size=Pt(12)
 st.paragraph_format.space_after=Pt(9)
styles['Normal'].paragraph_format.line_spacing=1.5
styles['Normal'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
styles['Title'].font.size=Pt(22);styles['Title'].font.bold=True
styles['Heading 1'].font.size=Pt(20);styles['Heading 1'].font.bold=True
styles['Heading 2'].font.size=Pt(16);styles['Heading 2'].font.bold=True
styles['Heading 2'].paragraph_format.space_after=Pt(14)
styles['Heading 2'].paragraph_format.space_before=Pt(0)
styles['Caption'].font.size=Pt(10);styles['Caption'].font.italic=False
styles['Caption'].paragraph_format.line_spacing=1.1
styles['Caption'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
doc.core_properties.title='SR KV Cache Management in Large Language Models'
doc.core_properties.subject='Final Year Bachelor of Technology Project Report'
doc.core_properties.author='Chaitra Samant; Dhruv Panchal; Kevin Shah; Vidhi Rohira'
doc.core_properties.keywords='KV cache, SR-KV, cache eviction, centroid merging, RoPE'

def border(p,edge='bottom',size='6',color='777777'):
 pp=p._p.get_or_add_pPr();bs=OxmlElement('w:pBdr');b=OxmlElement('w:'+edge)
 for k,v in [('val','single'),('sz',size),('color',color),('space','5')]:b.set(qn('w:'+k),v)
 bs.append(b);pp.append(bs)
def field(p,instr):
 r=OxmlElement('w:r');f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),instr);r.append(f);p._p.append(r)
def setup(sec,number=None,header=True):
 sec.page_width=Inches(8.5);sec.page_height=Inches(11)
 sec.top_margin=Inches(1);sec.bottom_margin=Inches(.92)
 sec.left_margin=Inches(1);sec.right_margin=Inches(1)
 sec.header_distance=Inches(.45);sec.footer_distance=Inches(.42)
 props=sec._sectPr
 pg=OxmlElement('w:pgBorders');pg.set(qn('w:offsetFrom'),'page')
 for edge in ['top','left','bottom','right']:
  b=OxmlElement('w:'+edge)
  for k,v in [('val','single'),('sz','4'),('space','22'),('color','666666')]:b.set(qn('w:'+k),v)
  pg.append(b)
 props.append(pg)
 if number:
  pn=OxmlElement('w:pgNumType');pn.set(qn('w:fmt'),number);pn.set(qn('w:start'),'1');props.append(pn)
 sec.header.is_linked_to_previous=False;sec.footer.is_linked_to_previous=False
 if header:
  p=sec.header.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
  r=p.add_run('SR-KV Cache Management in LLMs    |    2026');r.font.name='Cambria';r.font.size=Pt(10);border(p)
  p=sec.footer.paragraphs[0];p.style='Normal';p.alignment=WD_ALIGN_PARAGRAPH.LEFT;p.paragraph_format.tab_stops.add_tab_stop(Inches(6.5),WD_TAB_ALIGNMENT.RIGHT);p.add_run('VJTI, Mumbai\tPage ');field(p,'PAGE');border(p,'top','10','6B3038')
  for r in p.runs:r.font.name='Cambria';r.font.size=Pt(10)

def para(text='',center=False,bold=False,size=None,after=None):
 p=doc.add_paragraph();r=p.add_run(text);r.bold=bold
 if center:p.alignment=WD_ALIGN_PARAGRAPH.CENTER
 elif '\n' in text:p.alignment=WD_ALIGN_PARAGRAPH.LEFT
 if size:r.font.size=Pt(size)
 if after is not None:p.paragraph_format.space_after=Pt(after)
 return p
def bookmark(p,name):
 num=str(len(bookmarks)+1);bookmarks.append(name)
 a=OxmlElement('w:bookmarkStart');a.set(qn('w:id'),num);a.set(qn('w:name'),name)
 b=OxmlElement('w:bookmarkEnd');b.set(qn('w:id'),num);p._p.insert(0,a);p._p.append(b)
def heading(text,name=None):
 p=doc.add_paragraph(text,'Heading 2')
 if name:bookmark(p,name)
 return p
def pagebreak():doc.add_page_break()
def gap(points):
 p=para('',after=0);p.paragraph_format.line_spacing=1;p.paragraph_format.space_after=Pt(points);p.paragraph_format.space_before=Pt(0);p.paragraph_format.line_spacing=Pt(1);p.add_run(' ').font.size=Pt(1)
def linkrow(label,num,target,small=False):
 p=doc.add_paragraph();p.paragraph_format.line_spacing=1.15;p.paragraph_format.space_after=Pt(10 if not small else 8)
 p.paragraph_format.tab_stops.add_tab_stop(Inches(6.1),WD_ALIGN_PARAGRAPH.RIGHT)
 h=OxmlElement('w:hyperlink');h.set(qn('w:anchor'),target)
 r=OxmlElement('w:r');pr=OxmlElement('w:rPr');c=OxmlElement('w:color');c.set(qn('w:val'),'000000');pr.append(c);r.append(pr)
 t=OxmlElement('w:t');t.text=label;r.append(t);h.append(r);p._p.append(h);p.add_run('\t'+str(num))
 for r in p.runs:r.font.size=Pt(11 if small else 12)
 return p

bookmarks=[];figures=[];snapshots=[];tables=[];page_elements={}
setup(doc.sections[0],header=False)
gap(5);para('Final Year Project Report',True,size=13,after=17)
p=doc.add_paragraph('SR KV CACHE MANAGEMENT\nIN LARGE LANGUAGE MODELS','Title');p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.line_spacing=1.25;p.paragraph_format.space_after=Pt(25)
para('Submitted in partial fulfilment of the requirements for the degree of\nBachelor of Technology in Computer Engineering',True,size=12,after=12)
para('By',True,after=6)
for name,roll in [('Chaitra Samant','231070055'),('Dhruv Panchal','231070038'),('Kevin Shah','231070060'),('Vidhi Rohira','231071052')]:
 p=para(name.upper()+'    '+roll,True,bold=True,size=12,after=3);p.paragraph_format.line_spacing=1.15
gap(13);para('Under the guidance of',True,after=3);para('Prof. Pramila M. Chawan',True,bold=True,after=12)
p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run().add_picture(str(ASSETS/'vjti_logo.png'),height=Inches(1.08));p.paragraph_format.space_after=Pt(10)
for text in ['Department of Computer Engineering and Information Technology','Veermata Jijabai Technological Institute','Mumbai 400019','October 2026']:
 p=para(text,True,size=12,after=4);p.paragraph_format.line_spacing=1.15

sec=doc.add_section(WD_SECTION_START.NEW_PAGE);setup(sec,'lowerRoman')
front={
2:('STATEMENT OF CANDIDATES',[
'We declare that the work embodied in this project report entitled SR-KV Cache Management in Large Language Models represents our contribution carried out under the guidance of Prof. Pramila M. Chawan in the Department of Computer Engineering and Information Technology at Veermata Jijabai Technological Institute, Mumbai.',
'The report presents the project background, implementation, experimental comparisons and conclusions. Material from published research and software sources is acknowledged through citations and references. Our published survey is reproduced in the appendix with its original publication details.',
'This declaration is submitted for the academic project record.']),
3:('APPROVAL SHEET',[
'The project report entitled SR-KV Cache Management in Large Language Models is submitted by Chaitra Samant (231070055), Dhruv Panchal (231070038), Kevin Shah (231070060) and Vidhi Rohira (231071052) toward the requirements of the Bachelor of Technology degree in Computer Engineering.',
'The following spaces are reserved for examination and institutional approval.']),
4:('CERTIFICATE',[
'This is to certify that Chaitra Samant (231070055), Dhruv Panchal (231070038), Kevin Shah (231070060) and Vidhi Rohira (231071052), students of Computer Engineering at Veermata Jijabai Technological Institute, Mumbai, have carried out the project entitled SR-KV Cache Management in Large Language Models under the guidance of Prof. Pramila M. Chawan.',
'This report is submitted in partial fulfilment of the requirements for the Bachelor of Technology degree in Computer Engineering.']),
5:('ACKNOWLEDGEMENT',[
'We express our gratitude to our project guide, Prof. Pramila M. Chawan, for her guidance during the study of KV cache management and the development of the SR-KV project. Her academic supervision helped us organize the literature, formulate the proposed framework and communicate the work through our survey and final-year presentation.',
'We thank the Department of Computer Engineering and Information Technology at Veermata Jijabai Technological Institute, Mumbai, for the academic setting in which this project was undertaken.',
'We acknowledge the researchers and open-source contributors whose publications, model checkpoints and software libraries made this study possible. The literature on attention sinks, observation-window selection, cache merging and rotary positional embeddings provided the basis for our design and comparisons.',
'We also acknowledge the collective work of our team in reviewing the literature, implementing the framework, preserving experimental records and preparing the project documentation.']),
6:('SYNOPSIS',[
'Large language models use a KV cache to avoid recomputing historical key and value projections during generation. This request-specific state grows with the number of tokens and can become a memory bottleneck in long-context inference.',
'The project investigates whether selected lower-priority entries can be represented through centroid summaries instead of being removed completely. SR-KV combines observation-window attention scoring, an exponential recency prior and explicit position handling for merged keys.',
'The research follows a training-free implementation and a controlled evaluation. A shared cache class exposes recency and clustering switches. Full retention, structural streaming, attention-only selection, centroid-only and recency-only conditions provide the necessary references.',
'Saved experiments show conditional benefits rather than universal superiority. Attribution and conversation tasks contain favourable comparisons, while retrieval and consensus studies constrain the broader hypothesis. Practical task pilots are stopped when full cache fails a predefined solvability gate.']),
7:('REPORT ORIENTATION',[
'Chapter 1 introduces the KV cache bottleneck, the motivation for retaining aggregate historical state, the problem statement and the scope of the project.',
'Chapter 2 reviews transformer inference and the principal families of cache optimization. It explains attention-based selection, recency, centroid merging, rotary positions, task alignment and statistical interpretation.',
'Chapter 3 presents functional requirements, the software architecture, cache metadata, workflow diagrams, data design and experiment protocols. The emphasis is on maintaining valid attention behavior and reviewable comparisons.',
'Chapter 4 describes the implementation and source extracts, then compares saved retrieval, attribution, conversation and consensus experiments. It also explains failed practical-task sanity stages and the memory-time-quality trade-off.',
'Chapter 5 states the conclusions, issues, lessons and future scope. References identify the publication, presentation, repository and reviewed research. The appendix reproduces the team’s published survey.']),
8:('RESEARCH QUESTIONS',[
'Question 1   Does centroid merging preserve useful information beyond attention-only hard eviction when both methods use the same retained-entry budget?',
'Question 2   Does an explicit recency prior improve current-state retention, and what happens when useful evidence is old or uniformly distributed through the context?',
'Question 3   Do earliest, latest and attention-weighted representative positions yield distinguishable outcomes after rotary alignment?',
'Question 4   Is any quality benefit large enough to justify the additional clustering time under the recorded resource setting?',
'These questions are interpreted through matched experimental conditions. A favourable comparison against one control does not establish a win over every baseline. A stopped sanity stage does not establish a completed application benchmark.']),
9:('ABSTRACT',[
'The key-value cache reduces repeated computation during autoregressive language-model inference but grows with sequence length. This project develops SR-KV, a training-free cache-management framework that combines observation-window attention scoring, a recency prior and centroid-based compression of selected historical states. The framework explicitly aligns merged keys for rotary positional embeddings and uses one scored-cache implementation to isolate recency and clustering.',
'The evaluation uses saved long-context retrieval, synthetic attribution, conversation-state and consensus-update experiments. At a 10% attribution budget, SR-KV achieves 28% accuracy compared with 18% for the two reported scored alternatives, with a supported secondary paired advantage. At 15%, its observed accuracy is 30%, but the paired interval against attention-only selection includes zero. Conversation pilots show gains over recency-only at several budgets while attention-only selection remains competitive or better. The consensus-update prediction is not supported.',
'Practical incident, daily-notes and semantic-corroboration stages fail their full-cache solvability gates and do not proceed as validated main pilots. Clustering also increases runtime. The results support a bounded conclusion: aggregate cache representations can help selected tasks, but their benefit depends on evidence structure, capacity and computational cost. The project contributes an auditable implementation and controlled evaluation rather than a general superiority claim.',
'Keywords   Large language models, KV cache, SR-KV, token eviction, centroid merging, recency, rotary positional embeddings.']),
10:('ARRANGEMENT OF THE REPORT',[
'The preliminary pages identify the project, its authors, the academic declarations and the report contents. Roman numbering is used for this front matter, followed by Arabic numbering for the main chapters, references and publication appendix.',
'Title sheet\nStatement of candidates\nApproval sheet\nCertificate\nAcknowledgement\nSynopsis\nReport orientation and research questions\nAbstract\nTable of contents\nList of figures\nList of snapshots\nList of tables\nFive main chapters\nReferences\nAppendix with the published research paper'])}

chapter_names={1:'Introduction and Background',9:'Literature Review',29:'System Analysis and Design',49:'Implementation and Comparison',81:'Conclusion'}
figure_caps={'architecture':'System architecture and evaluation path','usecase':'Research workflow use case model','sequence':'Inference and delayed question sequence','activity':'Sanity gate and pilot activity','components':'Software component dependencies','budget':'Fixed budget partition','merge':'Representative construction from source entries','stages':'Development stages and evidence dependencies','attribution':'Attribution accuracy at 10 and 15 percent','conversation_low':'Conversation accuracy at 10 and 20 percent','conversation_high':'Conversation accuracy at 30 and 40 percent','incident':'Incident sanity accuracy with a failed gate'}
snap_caps={'slide_11':'Distributed attribution passage from presentation slide 11','slide_6':'Shared method switches from presentation slide 6','slide_9':'Scoring and merging illustration from presentation slide 9','slide_15':'Memory and time discussion from presentation slide 15','slide_5':'Retention alternatives from presentation slide 5'}
for n,item in sorted(PAGES.items()):
 if item['figure']:
  k=item['figure'];dest=snapshots if k.startswith('slide') else figures
  dest.append((len(dest)+1,snap_caps.get(k,figure_caps.get(k)),n,k))
 if item['table']:tables.append((len(tables)+1,item['table'][0],n))

toc=[]
for n in range(1,88):
 if n in chapter_names:toc.append((f'{list(chapter_names).index(n)+1}  {chapter_names[n]}',n))
 elif n in PAGES:toc.append((PAGES[n]['title'],n))
 elif n in [86,87] and n==86:toc.append(('References',86))
toc.append(('Appendix  Published research paper',88))
for physical in range(2,19):
 if physical>2:pagebreak()
 if physical in front:
  title,paras=front[physical];p=heading(title,'front'+str(physical));p.alignment=WD_ALIGN_PARAGRAPH.CENTER
  gap(10)
  for t in paras:para(t)
  if physical==2:
   gap(35)
   for name,roll in [('Chaitra Samant','231070055'),('Dhruv Panchal','231070038'),('Kevin Shah','231070060'),('Vidhi Rohira','231071052')]:para(f'{name}    {roll}    Signature __________________',after=10)
   para('Date __________________')
  if physical==3:
   gap(55)
   for s in ['Examiner 1 __________________','Examiner 2 __________________','Project guide  Prof. Pramila M. Chawan __________________','Date __________________','Place  VJTI, Mumbai']:para(s,after=24)
  if physical==4:
   gap(65)
   for s in ['Prof. Pramila M. Chawan\nProject Guide __________________','Examiner __________________','Head of Department __________________','Date __________________']:para(s,after=25)
  if physical==5:gap(25);para('Chaitra Samant   Dhruv Panchal\nKevin Shah   Vidhi Rohira',True)
 elif 11<=physical<=14:
  heading('TABLE OF CONTENTS' if physical==11 else 'TABLE OF CONTENTS CONTINUED')
  chunk=toc[(physical-11)*22:(physical-10)*22]
  for text,n in chunk:linkrow(text,n,f'body{n}',True)
 elif physical in [15,16]:
  heading('LIST OF FIGURES' if physical==15 else 'LIST OF FIGURES CONTINUED')
  for no,cap,n,k in figures[(physical-15)*6:(physical-14)*6]:linkrow(f'Figure {no}  {cap}',n,f'body{n}')
  if physical==16:
   gap(25);para('Figures show the implemented architecture, research workflow and results. Numerical charts are regenerated from saved experiment records. Source paths are identified with their captions.',size=11)
 elif physical==17:
  heading('LIST OF SNAPSHOTS')
  for no,cap,n,k in snapshots:linkrow(f'Snapshot {no}  {cap}',n,f'body{n}')
 elif physical==18:
  heading('LIST OF TABLES')
  for no,cap,n in tables:linkrow(f'Table {no}  {cap}',n,f'body{n}')

sec=doc.add_section(WD_SECTION_START.NEW_PAGE);setup(sec,'decimal')
def add_table(item,n):
 cap,heads,rows=item;no=next(x[0] for x in tables if x[2]==n)
 p=doc.add_paragraph(f'Table {no}  {cap}','Caption');p.paragraph_format.keep_with_next=True
 table=doc.add_table(rows=1,cols=len(heads));table.autofit=False
 for i,h in enumerate(heads):table.rows[0].cells[i].text=h
 for row in rows:
  cells=table.add_row().cells
  for c,t in zip(cells,row):c.text=str(t)
 for ri,row in enumerate(table.rows):
  trpr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trpr.append(cant)
  if ri==0:repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
  for ci,cell in enumerate(row.cells):
   tcpr=cell._tc.get_or_add_tcPr();sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E0E0E0' if ri==0 else ('F6F6F6' if ri%2==0 else 'FFFFFF'));tcpr.append(sh)
   bd=OxmlElement('w:tcBorders')
   for e in ['top','left','bottom','right']:
    b=OxmlElement('w:'+e);b.set(qn('w:val'),'single');b.set(qn('w:sz'),'5');b.set(qn('w:color'),'D9D9D9');bd.append(b)
   tcpr.append(bd)
   marg=OxmlElement('w:tcMar')
   for e in ['top','left','bottom','right']:
    v=OxmlElement('w:'+e);v.set(qn('w:w'),'90');v.set(qn('w:type'),'dxa');marg.append(v)
   tcpr.append(marg)
   valign=OxmlElement('w:vAlign');valign.set(qn('w:val'),'center');tcpr.append(valign)
   for p in cell.paragraphs:
    p.paragraph_format.line_spacing=1.08;p.paragraph_format.space_after=Pt(4);p.paragraph_format.space_before=Pt(4)
    p.alignment=WD_ALIGN_PARAGRAPH.LEFT if ci==0 or len(heads)==2 else WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs:r.font.size=Pt(10 if len(heads)>4 else 10.5);r.bold=ri==0
 # Deliberate widths for descriptive and numeric columns.
 widths=([1.5]+[5/(len(heads)-1)]*(len(heads)-1)) if len(heads)>4 else ([2.0,4.5] if len(heads)==2 else [1.8,1.8,2.9])
 for row in table.rows:
  for cell,w in zip(row.cells,widths):cell.width=Inches(w)
 return table

manifest=[]
for n in range(1,96):
 if n>1:pagebreak()
 start=len(doc.element.body)
 if n in chapter_names:
  gap(160);p=doc.add_paragraph(f'{list(chapter_names).index(n)+1}\n{chapter_names[n]}','Heading 1');p.alignment=WD_ALIGN_PARAGRAPH.CENTER;bookmark(p,f'body{n}')
  p.paragraph_format.line_spacing=1.6
 elif n in PAGES:
  item=PAGES[n];heading(item['title'],f'body{n}')
  for t in item['text'].split('\n\n'):
   p=para(t)
   if item['figure'] or item['table']:
    p.paragraph_format.line_spacing=1.25;p.paragraph_format.space_after=Pt(7)
    for r in p.runs:r.font.size=Pt(11.5)
  if item['source']:
   path,a,b=item['source'];lines=(ROOT/path).read_text(encoding='utf-8').splitlines()[a-1:b]
   p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.LEFT;p.paragraph_format.line_spacing=Pt(10.2);p.paragraph_format.space_after=Pt(0)
   for i,line in enumerate(lines,a):
    wraps=textwrap.wrap(line,86,replace_whitespace=False,drop_whitespace=False) or ['']
    for j,line2 in enumerate(wraps):
     r=p.add_run((f'{i:3} ' if j==0 else '    ')+line2+'\n');r.font.name='Consolas';r.font.size=Pt(8.5)
   doc.add_paragraph(f'Source  {path}  lines {a} to {b}','Caption')
  if item['figure']:
   k=item['figure'];im=Image.open(ASSETS/f'{k}.png');w,h=im.size
   maxh=2.4 if k=='slide_9' else 2.55
   fw=min(6.3,maxh*w/h)
   p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(5);p.paragraph_format.line_spacing=1;p.paragraph_format.keep_with_next=True
   r=p.add_run();r.add_picture(str(ASSETS/f'{k}.png'),width=Inches(fw))
   # Accessibility title and description in the picture properties.
   drawing=r._r.xpath('.//wp:docPr')
   if drawing:drawing[0].set('descr',snap_caps.get(k,figure_caps.get(k,'')))
   li=snapshots if k.startswith('slide') else figures;num=next(x[0] for x in li if x[3]==k)
   cap=f'{"Snapshot" if k.startswith("slide") else "Figure"} {num}  '+snap_caps.get(k,figure_caps.get(k,''))
   p=doc.add_paragraph(cap,'Caption')
   source='Source  Presentation [2].' if k.startswith('slide') else ('Source  Saved results in '+{'attribution':'results/phase8_gist_attr_qwen2.5-1.5b.jsonl','conversation_low':'results/conversation_pilot_v1/pilot.jsonl','conversation_high':'results/conversation_pilot_30_40_v1/pilot.jsonl','incident':'results/incident_stream_v1/sanity_analysis.json'}.get(k,'')+' [3].' if k in ['attribution','conversation_low','conversation_high','incident'] else 'Source  Project design derived from repository modules [3].')
   p=doc.add_paragraph(source,'Caption');p.paragraph_format.space_after=Pt(0)
   for r in p.runs:r.font.size=Pt(8.5)
  if item['table']:add_table(item['table'],n)
 elif n in [86,87]:
  heading('REFERENCES' if n==86 else 'REFERENCES CONTINUED',f'body{n}')
  for text in (REFERENCES[:11] if n==86 else REFERENCES[11:]):
   p=para(text,after=10);p.paragraph_format.line_spacing=1.1
   for r in p.runs:r.font.size=Pt(10.5)
 elif n>=88:
  idx=n-87
  p=doc.add_paragraph('APPENDIX  PUBLISHED RESEARCH PAPER' if idx==1 else f'PUBLISHED RESEARCH PAPER CONTINUED  {idx} OF 8','Heading 2');bookmark(p,f'body{n}')
  p.paragraph_format.space_after=Pt(5)
  if idx==1:
   p=para('Reproduced from the team’s IJCSE survey [1]. Original authors and publication details retained. CC BY 4.0.',size=9,after=5);p.paragraph_format.line_spacing=1.05
  p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.line_spacing=1;p.paragraph_format.space_after=Pt(0)
  p.add_run().add_picture(str(ASSETS/f'paper_{idx}.png'),height=Inches(7.8 if idx==1 else 8.0))
 page_elements[n]=list(doc.element.body)[start:]
 manifest.append({'body_page':n,'physical_page':n+18,'title':chapter_names.get(n,PAGES.get(n,{}).get('title','References' if n<88 else f'Published paper {n-87}'))})

# Apply page-specific fit overrides after visual pagination review, without changing content.
overrides_path=WORK/'fit_overrides.json'
if overrides_path.exists():
 overrides=json.loads(overrides_path.read_text())
 for key,params in overrides.items():
  for element in page_elements[int(key)]:
   for p in element.iter(qn('w:p')):
    pp=p.find(qn('w:pPr'))
    if pp is None:pp=OxmlElement('w:pPr');p.insert(0,pp)
    spacing=pp.find(qn('w:spacing'))
    if spacing is None:spacing=OxmlElement('w:spacing');pp.append(spacing)
    spacing.set(qn('w:line'),str(int(params.get('line',1.15)*240)));spacing.set(qn('w:lineRule'),'auto');spacing.set(qn('w:after'),str(params.get('after',5)*20))
    for r in p.findall(qn('w:r')):
     rp=r.find(qn('w:rPr'))
     if rp is None:rp=OxmlElement('w:rPr');r.insert(0,rp)
     sz=rp.find(qn('w:sz'))
     if sz is None:sz=OxmlElement('w:sz');rp.append(sz)
     sz.set(qn('w:val'),str(int(params.get('size',11)*2)))

# Remove theme font overrides and inherited title rules from the document template.
for st in styles:
 if st.type==1:
  for border_element in st.element.xpath('.//w:pBdr'):
   border_element.getparent().remove(border_element)
  rf=st.element.xpath('.//w:rFonts')
  for el in rf:
   for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme','csTheme']:
    el.attrib.pop(qn('w:'+attr),None)
for p in doc.paragraphs:
 for border_element in p._p.xpath('./w:pPr/w:pBdr'):
  border_element.getparent().remove(border_element)
 for r in p.runs:
  r.font.name='Consolas' if r.font.name=='Consolas' else 'Times New Roman'
  rf=r._r.get_or_add_rPr().rFonts
  if rf is not None:
   for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme','csTheme']:
    rf.attrib.pop(qn('w:'+attr),None)
  r.font.color.rgb=RGBColor(0,0,0)

# Front-matter content and page layout are editable. Paper pages retain the supplied publication image.
settings=doc.settings.element
up=OxmlElement('w:updateFields');up.set(qn('w:val'),'true');settings.append(up)
doc.save(OUT/'SR_KV_Final_Report_113_Pages.docx')
(WORK/'page_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps({'output':str(OUT/'SR_KV_Final_Report_113_Pages.docx'),'planned_pages':113,'body_pages':95,'main_words':sum(len(v['text'].split()) for v in PAGES.values()),'figures':len(figures),'snapshots':len(snapshots),'tables':len(tables),'audited_records':900+900+1650+300+50+72},indent=2))
