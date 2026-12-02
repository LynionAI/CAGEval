"""Archived projection/null checks and two-cohort four-window selection calibration.

Panels (e,f) compare held-out rejection rates against a fixed-window or a
selection-matched null in the two independently recorded cohorts.
"""
import argparse
import json
from pathlib import Path

import fitz

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',type=Path,required=True)
parser.add_argument('--archived',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
data=[json.loads((args.results/(name+'.json')).read_text()) for name in ('eeg2','eeg1')]
for rec in data:
    assert rec['nominal_windows']==[210,114,314,450]
    assert rec['mean_rates'][0][0]==rec['mean_rates'][0][1]
palette=[(.28,.47,.62),(.63,.31,.45)]
ink=(.11,.12,.13); grid=(.83,.84,.85); muted=(.35,.37,.39)
doc=fitz.open(); p=doc.new_page(width=360,height=380)
with fitz.open(args.archived) as src:
    rect=fitz.Rect(0,14,360,14+src[0].rect.height)
    p.show_pdf_page(rect,src,0)

fonts={}
for name,filename,fallback in [('R','Times New Roman.ttf','tiro'),('B','Times New Roman Bold.ttf','tibo')]:
    source=Path('/System/Library/Fonts/Supplemental')/filename
    if source.is_file():
        p.insert_font(fontname=name,fontfile=str(source))
        fonts[name]=(name,fitz.Font(fontfile=str(source)))
    else:
        p.insert_font(fontname=fallback)
        fonts[name]=(fallback,fitz.Font(fontname=fallback))

def label(text,x,y,sz=8,align='left',bold=False,color=ink):
    font,face=fonts['B' if bold else 'R']
    width=face.text_length(text,fontsize=sz)
    start=x-{'left':0,'center':width/2,'right':width}[align]
    assert 0 <= start and start+width<=360.05
    p.insert_text((start,y),text,fontname=font,fontsize=sz,color=color)

def line(x,y,u,v,color,width=.65,dashes=None):
    p.draw_line((x,y),(u,v),color=color,width=width,dashes=dashes)

def marker(i,x,y):
    if i==0:
        p.draw_circle((x,y),1.7,color=palette[i],fill=palette[i],width=.55)
    else:
        p.draw_rect(fitz.Rect(x-1.55,y-1.55,x+1.55,y+1.55),color=palette[i],fill=(1,1,1),width=.7)

label('THINGS-EEG2 archive',3,9.3,9.5,bold=True)
label('Two-cohort refit',3,277.9,9.5,bold=True)
for i,(key,x) in enumerate([('THINGS-EEG2 (10)',192),('THINGS-EEG (46)',277)]):
    marker(i,x,275.1);label(key,x+4,277.7,7.4)
for mode,title in enumerate(['(e) Fixed-window reference','(f) Selection-matched reference']):
    x0=24+177*mode; x1=x0+131; y0=351; y1=301
    label(title,x0-7,293.3,8.6,bold=True)
    for u in (0,.05,.1,.15,.2):
        y=y0-(y0-y1)*u/.2
        if u==.05:line(x0,y,x1,y,muted,.6,'[2 1.8]')
        else:line(x0,y,x1,y,grid,.35)
        label('0' if u==0 else f'{u:.2f}',x0-4,y+2.2,6.9,align='right',color=muted)
    for m in range(4):
        x=x0+4+(x1-x0-8)*m/3
        label(str(m+1),x,360,7.2,align='center')
    for i,rec in enumerate(data):
        points=[]
        for j,row in enumerate(rec['mean_rates']):
            x=x0+4+(x1-x0-8)*j/3; y=y0-(y0-y1)*row[mode]/.2
            points.append((x,y))
        for a,b in zip(points,points[1:]):
            line(*a,*b,palette[i],.9, None if i==0 else '[3 1.7]')
        for a in points:marker(i,*a)
    line(x0,y0,x1,y0,ink,.5)
p.insert_text((5.5,349.7),'False-positive rate',fontname=fonts['R'][0],fontsize=6.4,color=muted,rotate=90)
label('Number of windows searched',180,375.0,8.3,align='center')
doc.set_metadata({'title':'Selection calibration in independent EEG cohorts'})
doc.subset_fonts()
tmp=args.output.with_suffix('.partial.pdf')
doc.save(tmp,deflate=True,garbage=4)
doc.close();tmp.replace(args.output)
with fitz.open(args.output) as final:
    final[0].get_pixmap(matrix=fitz.Matrix(2.3,2.3),alpha=False).save(args.output.with_suffix('.png'))
