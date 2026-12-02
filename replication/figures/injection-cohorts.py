"""Liveliness and manmade injection sensitivity on THINGS-EEG2 and THINGS-EEG.

Curves show conditional participant-bootstrap detection rates after injecting
category-orthogonal residual rating signal at 208–224 ms. Thresholds over four
windows, planted latencies and signal-duration experiments use the EEG2 archive.
"""
import argparse
import json
from pathlib import Path

import fitz

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('eeg2', type=Path)
parser.add_argument('eeg1', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--preview', type=Path)
parser.add_argument('--font-dir', type=Path, default=Path('/System/Library/Fonts/Supplemental'))
args = parser.parse_args()
archive = Path(__file__).resolve().parent / 'archive_injection'
ref = json.loads((archive/'x8-210.json').read_text())
cohorts = [json.loads(p.read_text()) for p in [args.eeg2, args.eeg1]]
props = ['liveliness', 'manmade']
assert [c['n_subjects'] for c in cohorts] == [10,46]
assert all(c['properties']==props and c['window_ms']==[208,212,216,220,224]
           and c['directions_per_strength']==ref['n_dir']==3
           and c['n_subject_resamples']==4000 and c['strengths']==ref['strengths'] for c in cohorts)
for prop in props:
    current = cohorts[0]['curves'][prop]['archived_scaling']
    old = ref['curves'][prop]
    assert round(current['r80'],3) == round(old['r80'],3)
    assert max(abs(a-b) for a,b in zip(current['detect_curve'],old['detect_curve'])) < .001

doc=fitz.open()
page=doc.new_page(width=360,height=290)
ink=(.12,.18,.22); muted=(.31,.38,.43); grid=(.85,.89,.91)
blue=(.28,.47,.62); rose=(.63,.31,.45); white=(1,1,1)
fonts={}
for name, style, fallback in [('regular','Regular','tiro'),('bold','Bold','tibo')]:
    family='Times New Roman' + (' Bold.ttf' if name=='bold' else '.ttf')
    candidates=[args.font_dir/family,args.font_dir/f'LiberationSerif-{style}.ttf',
                Path('/usr/share/fonts/truetype/liberation2')/f'LiberationSerif-{style}.ttf',
                Path('/usr/share/fonts/truetype/dejavu')/('DejaVuSerif.ttf' if name=='regular' else 'DejaVuSerif-Bold.ttf'),
                Path('C:/Windows/Fonts')/('times.ttf' if name=='regular' else 'timesbd.ttf')]
    src=next((p for p in candidates if p.is_file()),None)
    if src:
        page.insert_font(fontname=name,fontfile=str(src))
        fonts[name]=(name,fitz.Font(fontfile=str(src)))
    else:
        page.insert_font(fontname=fallback)
        fonts[name]=(fallback,fitz.Font(fallback))


def text(x,y,s,fs=7.6,face='regular',anchor='left',c=ink):
    fn,font=fonts[face]
    w=font.text_length(s,fontsize=fs)
    if anchor=='right':
        x-=w
    if anchor=='center':
        x-=w/2
    page.insert_text((x,y),s,fontsize=fs,fontname=fn,color=c)


def line(x,y,x2,y2,c=grid,w=.45,dash=None):
    page.draw_line((x,y),(x2,y2),color=c,width=w,dashes=dash)


def point(x,y,k,r=1.5):
    if k==0:
        page.draw_circle((x,y),r,color=blue,fill=blue,width=.35)
    else:
        page.draw_rect(fitz.Rect(x-r,y-r,x+r,y+r),color=rose,fill=white,width=.8)


# Both cohort curves use matched decoder fold scaling. The original six-property
# summary and two timing controls retain the original archived vector marks.
text(2,9,'Both cohorts · 208–224 ms',8.2,'bold',c=muted)
text(188,9,'THINGS-EEG2 · archived',8.2,'bold',c=muted)
line(96,6.2,176,6.2)
line(282,6.2,358,6.2)
for x,title in [(21,'(a1) Liveliness'),(100,'(a2) Manmade')]:
    text(x,24,title,9.3,'bold')
text(188,24,'(b) Four-window thresholds',9.3,'bold')
for x,j,lab in [(13,0,'THINGS-EEG2 (10)'),(96,1,'THINGS-EEG (46)')]:
    line(x-7,33,x+2,33,blue if j==0 else rose,.85,None if j==0 else '[2 2] 0')
    point(x-2.5,33,j,1.5)
    text(x+4.5,35.4,lab,7.3)

right_start = 188
page.draw_circle((right_start+2,33),1.7,color=(.72,.41,.51),fill=(.72,.41,.51),width=.25)
text(right_start+6,35.4,'Image reference',7.1)
page.draw_rect(fitz.Rect(249,30,255,35),color=blue,width=.22,fill=(.47,.61,.74))
text(258,35.4,'Threshold below reference',7.1)
page.draw_rect(fitz.Rect(249,39,255,44),color=(.55,.58,.60),width=.25,fill=(.82,.83,.84))
for i in (0,2.6):
    line(249+i,44,253+i,39,(.51,.52,.53),.37)
text(258,44,'Threshold above reference',7.1)

for j,prop in enumerate(props):
    l,r=[(22,89),(104,171)][j]
    top,bot=53.,120.
    xx=lambda x:l+(r-l)*x
    yy=lambda y:bot-(bot-top)*y
    for tick in [0,.5,.8,1.]:
        y=yy(tick)
        line(l,y,r,y,muted if tick in (0,.8) else grid,
             .65 if tick==.8 else .4, '[2 2] 0' if tick==.8 else None)
        if j==0:
            text(l-4,y+2.3,f'{tick:g}',6.9,anchor='right',c=muted)
    line(l,top,l,bot,muted,.4)
    for t in [0,.5,1.]:
        x=xx(t)
        line(x,bot,x,bot+2,muted,.45)
        text(x,bot+10,f'{t:g}',6.9,anchor='center',c=muted)
    for k,c in enumerate(cohorts):
        pts=[(xx(s),yy(v)) for s,v in zip(c['strengths'],c['curves'][prop]['training_fold_scaling']['detect_curve'])]
        for (x,y),(X,Y) in zip(pts,pts[1:]):
            line(x,y,X,Y,blue if k==0 else rose,1.0,None if k==0 else '[2 2] 0')
        for x,y in pts:
            point(x,y,k,1.20)
text(2,47,'Detection rate',7.1,c=muted)
text(95,143,'Injected strength α',8.0,anchor='center',c=muted)
source=fitz.open(archive/'Injection-EEG2.pdf')
# PyMuPDF preserves source graphic paths, fonts and image references. The clips
# exclude the original EEG2-only panel (a) as well as its separate legend.
s=fitz.Rect(180,18.5,360,130)
page.show_pdf_page(fitz.Rect(180,48.5,360,160),source,0,clip=s)
text(2,166,'THINGS-EEG2 · archived',8.2,'bold',c=muted)
line(96,163,358,163)
s=fitz.Rect(0,132,360,source[0].rect.height)
page.show_pdf_page(fitz.Rect(0,168,360,168+s.height),source,0,clip=s)
doc.subset_fonts()
args.output.parent.mkdir(exist_ok=True,parents=True)
doc.save(args.output,deflate=True,garbage=4)
with fitz.open(args.output) as check:
    p = check[0]
    assert not p.get_images()
    if args.preview:
        p.get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False).save(args.preview)
print('Amplitudes at 80% detection:',{prop:[c['curves'][prop]['training_fold_scaling']['a80'] for c in cohorts] for prop in props})
