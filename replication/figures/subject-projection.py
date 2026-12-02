"""Participant-level EEG decoding contrasts under aligned and relabelled nuisance removal.

The upper heatmaps preserve the original THINGS-EEG2 analysis. Dots in the lower
panels summarize twelve raw property ratings per participant under common fold-wise
refits. Bars mark cohort means. The colour scale and horizontal axes both measure
relabelled minus aligned signed decoding scores.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors, patches
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--archived', type=Path, required=True)
parser.add_argument('--refits', type=Path, required=True)
parser.add_argument('--output',type=Path,required=True)
args = parser.parse_args()
archive = json.loads(args.archived.read_text())
data = []
for cohort in ['eeg2','eeg1']:
    with np.load(args.refits/(cohort+'.npz'), allow_pickle=False) as result:
        assert result['arm_names'].tolist() == ['raw','category','cat_random','visual','vis_random']
        props = result['properties'].tolist()
        scores = result['scores']
        data.append([scores[:, k+1, :].mean(1)-scores[:, k, :].mean(1) for k in (1,3)])
matrices = [np.array([np.subtract(archive[p][control]['per_subject_obs'],
                                  archive[p][aligned]['per_subject_obs']) for p in props])
            for aligned,control in [('category','cat_random'),('visual','vis_random')]]
for m in matrices:
    assert np.array_equal(np.argwhere(m<0), [[11,8]])
    assert m.shape == (12,10) and abs(m).max() <= .6
assert list(map(len, [data[0][0],data[1][0]])) == [10,46]
font='DejaVu Serif'
for name in ('Times New Roman','Liberation Serif'):
    if any(f.name==name for f in font_manager.fontManager.ttflist):
        font=name
        break
mpl.rcParams.update({'font.family':font,'font.size':7.8,'axes.labelsize':8,
                     'pdf.fonttype':42,'axes.unicode_minus':True,'axes.linewidth':.5,
                     'xtick.major.width':.45,'ytick.major.width':.45})
blue, rose = '#48779e','#a14f72'
ramp=colors.LinearSegmentedColormap.from_list('projection',[
    (0,'#994451'),(1/6,'#be737d'),(2/6,'#e1b4b7'),(.5,'#f5f3ee'),
    (.625,'#c5d9df'),(.75,'#83acbd'),(.875,'#487c94'),(1,'#214960')])
norm=colors.Normalize(-.6,.6)
fig=plt.figure(figsize=(344/72,292/72))
lefts=[.166,.602]
width=.371
for k,(m,title) in enumerate(zip(matrices,['(a) Category removal','(b) Image removal'])):
    ax=fig.add_axes([lefts[k],.529,width,.341])
    a=np.concatenate([m,np.full((1,10),np.nan),m.mean(0,keepdims=True)])
    x=np.arange(11)-.5
    y=np.arange(15)-.5
    ax.pcolormesh(x,y,a,cmap=ramp,norm=norm,edgecolors='white',linewidth=.33,rasterized=False)
    ax.set_xlim(-.5,9.5)
    ax.set_ylim(13.6,-.5)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(10),[f'{n:02}' for n in range(1,11)])
    ax.tick_params(length=0,pad=1.8,labelsize=6.7)
    ax.set_yticks([*range(12),13],[p.capitalize() for p in props]+['Mean'] if k==0 else [])
    for spine in ax.spines.values():spine.set_visible(False)
    ax.add_patch(patches.Rectangle((7.54,10.54),.92,.92,fill=False,lw=.75,edgecolor='#9f4055'))
    ax.text(8,12.0,f'−{abs(m[11,8]):.3f}',ha='center',va='center',color='#9f4055',fontsize=6.5)
    ax.set_title(title,loc='left',fontsize=8.3,pad=10.3,fontweight='bold')
fig.text(.015,.973,'THINGS-EEG2 archive',fontsize=9,fontweight='bold',va='center')
fig.text(.99,.973,'Participants 01–10',fontsize=7.6,ha='right',va='center',color='#4c5863')
cax=fig.add_axes([.568,.484,.38,.018])
bar=mpl.colorbar.ColorbarBase(cax,cmap=ramp,norm=norm,orientation='horizontal',ticks=[-.6,-.3,0,.3,.6])
bar.outline.set_visible(False)
bar.ax.tick_params(length=1.5,pad=1.3,labelsize=6.4)
fig.text(.017,.487,'Decoding difference (relabelled − aligned)',fontsize=7.35,va='center')
fig.text(.015,.398,'Two-cohort refit',fontsize=9,fontweight='bold',va='center')
fig.text(.99,.398,'Points show participants and bars show cohort means',fontsize=7.1,
         ha='right',va='center',color='#4c5863')

def spread(values, xstep=.0083):
    occupied=[]
    y=np.empty_like(values)
    for idx in np.argsort(values):
        for step in [0]+[sign*i for i in range(1,len(values)+1) for sign in (-1,1)]:
            if all(abs(values[idx]-x)>=xstep or step!=s for x,s in occupied):
                occupied.append((values[idx],step)); y[idx]=step*.086
                break
    return y

for k,title in enumerate(['(c) Category removal','(d) Image removal']):
    ax=fig.add_axes([lefts[k],.113,width,.215])
    ax.axvline(0,color='#8a8a8a',linewidth=.65,dashes=(2,2),zorder=0)
    for i,(shade,marker) in enumerate(((blue,'o'),(rose,'s'))):
        values=data[i][k]
        base=1-i
        jitter=spread(values)
        # Fixed deterministic placement leaves the score on the x-axis unchanged.
        ax.scatter(values,base+jitter,s=6.5,marker=marker,color=shade if i==0 else 'white',
                   edgecolors=shade,linewidths=.52,zorder=2,clip_on=False)
        ax.vlines(values.mean(),base-.35,base+.35,color='#242424',linewidth=.9,zorder=3)
        ax.text(values.mean(),base+.40,f'{values.mean():.3f}',fontsize=6.7,
                ha='center',va='bottom',color='#272727')
    ax.set_yticks([1,0],['THINGS-EEG2','THINGS-EEG'] if k==0 else [])
    ax.tick_params(axis='y',length=0,pad=2.6,labelsize=7.5)
    ax.set_yticks([],minor=True)
    ax.set_ylim(-.57,1.75);ax.set_xlim(-.027,.383)
    ax.set_xticks(np.arange(0,.31,.1),['0','0.1','0.2','0.3'])
    ax.tick_params(axis='x',length=2,pad=1.6,labelsize=7)
    ax.set_title(title,loc='left',fontsize=8.3,pad=.5,fontweight='bold')
    for spine in ('left','right','top'):ax.spines[spine].set_visible(False)
fig.text(.56,.021,'Mean decoding difference across 12 properties',fontsize=8,ha='center')
fig.savefig(args.output,transparent=True)
fig.savefig(args.output.with_suffix('.png'),dpi=240)
print('Category/image contrast averages by cohort:',[[float(v.mean()) for v in d] for d in data])
