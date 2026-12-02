"""Archived fusion controls and the property-wise effects of category removal in two cohorts.

The paired symbols show category-aligned removal minus fold-rank-matched relabelling.
Whiskers give pointwise 95% participant-bootstrap intervals. The original EEG2
controls use the archived image vectors. The two-cohort contrast uses the same
ViT-H/14 image encoder and pre-processing across datasets.
"""
import argparse
import json
from math import log2
from pathlib import Path
from statistics import mean
import fitz

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("eeg2", type=Path)
parser.add_argument("eeg1", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--preview", type=Path)
parser.add_argument("--font-dir", type=Path, default=Path("/System/Library/Fonts/Supplemental"))
args = parser.parse_args()
archive = Path(__file__).resolve().parent / "archive_fusion"
fusion = json.loads((archive / "fusion.json").read_text())
late = json.loads((archive / "late_fusion.json").read_text())
controls = json.loads((archive / "fusion_control.json").read_text())
cohorts = [json.loads(f.read_text()) for f in (args.eeg2, args.eeg1)]
contrast = "category_minus_matched_within_fold"

arms = fusion['arms']
names = fusion['names']
stronger = [max(i,e) for i,e in zip(arms['img'],arms['eeg'])]
gains = [f-s for f,s in zip(arms['concat'],stronger)]
changes = [p-f for p,f in zip(arms['concat_cat'],arms['concat'])]
matched = [mean(arms[f'concat_cat_random_{j}'][i] for j in range(5))-f
           for i,f in enumerate(arms['concat'])]
ranked = sorted(range(len(names)),key=lambda i:-gains[i])
p95 = fusion['gain_null']['p95']
assert [names[i] for i in ranked[:3]]==['manmade','liveliness','natural']
assert [g>p95 for g in gains]==[c<0 for c in changes] and sum(c>0 for c in changes)==9

doc=fitz.open()
page=doc.new_page(width=344,height=319)
fonts={}
face_names={}
for key, file, fallback in [('Roman','Times New Roman.ttf','tiro'),('Bold','Times New Roman Bold.ttf','tibo')]:
    style = 'Regular' if key == 'Roman' else 'Bold'
    candidates = [args.font_dir/file, args.font_dir/f'LiberationSerif-{style}.ttf',
                  Path('/usr/share/fonts/truetype/liberation2')/f'LiberationSerif-{style}.ttf',
                  Path('/usr/share/fonts/truetype/dejavu')/('DejaVuSerif.ttf' if key=='Roman' else 'DejaVuSerif-Bold.ttf'),
                  Path('C:/Windows/Fonts')/('times.ttf' if key=='Roman' else 'timesbd.ttf')]
    path = next((p for p in candidates if p.is_file()), None)
    if path:
        fonts[key]=fitz.Font(fontfile=str(path))
        face_names[key]=key
        page.insert_font(fontname=key,fontfile=str(path))
    else:
        fonts[key]=fitz.Font(fallback)
        face_names[key]=fallback
        page.insert_font(fontname=fallback)
def color(s):
    return tuple(int(s[i:i+2],16)/255 for i in (0,2,4))
ink=color('25374A'); muted=color('4E606D'); grid=color('DCE2E7'); light=color('F3F6F8')
blue=color('527CA5'); rose=color('A94E78'); teal=color('327B70'); gray=color('687B8A'); white=(1,1,1)
def text(x,y,msg,size=7.9,face='Roman',col=ink,anchor='left'):
    w=fonts[face].text_length(msg,fontsize=size)
    if anchor=='right': x-=w
    if anchor=='center': x-=w/2
    page.insert_text((x,y),msg,fontname=face_names[face],fontsize=size,color=col)
def line(x,y,X,Y,col=grid,width=.45,dashes=None):
    page.draw_line((x,y),(X,Y),color=col,width=width,dashes=dashes)
def square(x,y,col,r=1.8):
    page.draw_rect(fitz.Rect(x-r,y-r,x+r,y+r),color=col,width=.8,fill=white)
def diamond(x,y,col,r=2.35):
    sh=page.new_shape();sh.draw_polyline([(x,y-r),(x+r,y),(x,y+r),(x-r,y)])
    sh.finish(color=col,fill=col,width=.4,closePath=True);sh.commit()
def dot(x,y,col,r=2.3):
    page.draw_circle((x,y),r,color=col,fill=col,width=.35)
def value(n):
    return f'{n:+.3f}'.replace('-','−')
def axisval(n):
    return '0' if n==0 else f'{n:+.2f}'.replace('-','−')
def pos(v,lo,hi,left,right):
    return left+(right-left)*(v-lo)/(hi-lo)
def mark_axes(xaxis, ticks, ytop, ybot):
    for t in ticks:
        x=xaxis(t)
        line(x,ytop,x,ybot,muted if t==0 else grid,.60 if t==0 else .38)
        text(x,ybot+10,axisval(t),7.4,col=muted,anchor='center')

# All analytic panels in the first row share one ordering of the 12 properties.
# Group headers distinguish the archived image branch from the new common encoder.
text(3,8,'THINGS-EEG2 · archived',7.8,'Bold',muted)
line(98,5.5,229,5.5,grid,.6)
text(237,8,'Both cohorts · shared ViT-H/14',7.8,'Bold',muted)
text(3,22,'(a) Fusion gain',9.1,'Bold')
text(139,22,'(b1) After removal',9.1,'Bold')
text(237,22,'(b2) Category contrast',9.1,'Bold')

line(4,33.5,11,33.5,rose,.8,'[2 2] 0')
text(14,35.7,'Confound-only 95th percentile',7.0,col=muted)
diamond(142,32.5,rose,1.7);text(147,34.6,'Category',7.0)
square(142,40.6,gray,1.5);text(147,42.6,'Global relabelling',7.0)
for row, (label, c) in enumerate(zip(['THINGS-EEG2', 'THINGS-EEG'], cohorts)):
    assert c['properties'] == names and c['strict_equal_training_rank_out_of_25'] == 25
    assert c['n_subjects'] == [10,46][row]
    y=32.5+row*8.1
    if row==0: dot(240,y,blue,1.8)
    else: square(240,y,rose,1.55)
    text(245,y+2.1,f"{label} ({c['n_subjects']})",7.0)

xa=lambda v:pos(v,-.20,.075,51,128)
xb=lambda v:pos(v,-.04,.06,145,225)
xz=lambda v:pos(v,-.050,.070,240,336)
top,bottom=48,185
page.draw_rect(fitz.Rect(2,top,342,top+33.9),color=None,fill=light)
mark_axes(xa,[-.20,-.10,0],top,bottom)
mark_axes(xb,[-.04,0,.04],top,bottom)
mark_axes(xz,[-.04,0,.04],top,bottom)
line(xa(p95),top,xa(p95),bottom,rose,.9,'[2 2] 0')
for rank,i in enumerate(ranked):
    y=54+rank*11.35
    text(47,y+2.45,names[i].capitalize(),7.6,face='Bold' if rank<3 else 'Roman',anchor='right')
    line(xa(0),y,xa(gains[i]),y,blue,.9)
    dot(xa(gains[i]),y,blue,1.95)
    line(xb(0),y-1.55,xb(changes[i]),y-1.55,rose,.9)
    diamond(xb(changes[i]),y-1.55,rose,1.9)
    square(xb(matched[i]),y+1.7,gray,1.55)
    for ix,c in enumerate(cohorts):
        v=c['per_property_gains'][contrast][i]
        low,high=c['per_property_gain_ci95'][contrast][i]
        assert -.050<min(low,v) and max(high,v)<.070
        random_mean = mean(c['arm_scores'][f'within_fold_matched_{seed}'][i]
                           for seed in c['within_fold_shuffle_seeds'])
        assert abs(c['arm_scores']['category'][i]-random_mean-v)<1e-9
        yy=y+(-2.15 if ix==0 else 2.15)
        line(xz(low),yy,xz(high),yy,blue if ix==0 else rose,.72)
        if ix==0: dot(xz(v),yy,blue,1.65)
        else: square(xz(v),yy,rose,1.55)
text(90,206,'Gain over stronger branch',7.6,col=muted,anchor='center')
text(183,206,'Change in gain',7.6,col=muted,anchor='center')
text(289,206,'Category − within-fold shuffle',7.6,col=muted,anchor='center')

text(3,217,'THINGS-EEG2 · archived',7.8,'Bold',muted)
line(98,214.5,341,214.5,grid,.6)
text(3,229,'(c) Mean gain by combiner',9.4,'Bold')
text(188,229,'(d) Mean gain under signal injection',9.4,'Bold')
models=[('Shared penalty','concat'),('Separate penalties','cp2'),('Late, unconstrained','ls'),('Late, convex','cvx')]
xc=lambda g:pos(g,-.047,.016,80,151)
for v in [-.04,-.02,0]:
    line(xc(v),242,xc(v),298,muted if v==0 else grid,.6 if v==0 else .39)
    text(xc(v),308,axisval(v),7.4,col=muted,anchor='center')
for j,(name,k) in enumerate(models):
    g=late['mean_gain'][k];y=245+j*15.7
    text(74,y+2.5,name,7.6,anchor='right')
    line(xc(0),y,xc(g),y,blue,1.15);dot(xc(g),y,blue)
    text(177,y+2.25,value(g),7.7,anchor='right')

for x,col,lab in [(191,teal,'Both branches'),(268,gray,'EEG only')]:
    line(x,238,x+10,238,col,.95,'[3 2] 0' if col==gray else None)
    if col==teal:dot(x+5,238,col,1.6)
    else:square(x+5,238,col,1.6)
    text(x+13,240.5,lab,7.6)
xd=lambda v:pos(log2(v),0,4,214,334)
yd=lambda v:pos(v,-.55,.35,297,247)
for v in [-.50,-.25,0,.25]:
    y=yd(v);line(xd(1),y,xd(16),y,muted if v==0 else grid,.58 if v==0 else .38)
    text(209,y+2.1,axisval(v),7.0,col=muted,anchor='right')
for gamma in controls['gammas']:
    x=xd(gamma);text(x,307,str(int(gamma)),7.5,col=muted,anchor='center')
for prefix,col in [('both',teal),('eeg',gray)]:
    points=[]
    for gamma in controls['gammas']:
        cell=controls['cells'][f'{prefix}|{gamma:.1f}']
        assert cell['n_draws']==25
        points.append((xd(gamma),yd(cell['gain_mean'])))
    for (x,y),(X,Y) in zip(points,points[1:]):
        line(x,y,X,Y,col,1.1,'[3 2] 0' if prefix=='eeg' else None)
    for x,y in points:
        if prefix=='eeg':square(x,y,col,1.8)
        else:dot(x,y,col,2)
text(275,316,'Injection strength γ',8,col=muted,anchor='center')
doc.subset_fonts()
dest=args.output
dest.parent.mkdir(parents=True,exist_ok=True)
doc.save(dest,deflate=True,garbage=4)
with fitz.open(dest) as check:
    assert not check[0].get_images()
    page_text = check[0].get_text().replace("\u00ad", "-").replace("\xa0", " ")
    for label in ('(a)', '(b1)', '(b2)', '(c)', '(d)', 'THINGS-EEG2 (10)', 'THINGS-EEG (46)'):
        assert label in page_text
    if args.preview:
        check[0].get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False).save(args.preview)
print('Twelve-property aligned-minus-shuffled contrasts:',
      [(c['n_subjects'], c['mean_gains'][contrast], c['mean_gain_ci95'][contrast]) for c in cohorts])
