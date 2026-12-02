"""Two-cohort feature-removal contrasts, fixed-latency decoding losses and image–category geometry."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from cohort_plot_style import BLUE, ROSE, INK, GRID, LABELS, set_style

cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
cli.add_argument('--output',type=Path,required=True)
args=cli.parse_args()
data=json.loads((args.root/'figure_data/shared_structure_stats.json').read_text())
geometry=json.loads((args.root/'image_geometry/summary.json').read_text())
set_style()
fig,axs=plt.subplots(2,2,figsize=(344/72,302/72),layout='constrained',gridspec_kw={'height_ratios':[1.9,1]})
keys=['eeg2','eeg1']; colors=[BLUE,ROSE]; markers=['o','s']
names=[p.capitalize() for p in data['eeg2']['properties']]
def point(ax,x,y,idx):
    ax.scatter(x,y,s=10,marker=markers[idx],facecolor=colors[idx] if idx==0 else 'white',edgecolor=colors[idx],linewidth=.75,zorder=3)
def forest(ax,measure,labels,title,xlabel):
    n=len(labels);ax.set_title(title,loc='left',pad=3)
    for j in range(0,n,2):ax.axhspan(j-.5,j+.5,color='#f1f3f4',lw=0,zorder=0)
    ax.axvline(0,color='#83888b',lw=.5,dashes=(2,2))
    for idx,key in enumerate(keys):
        y=np.arange(n)+(-.16 if idx==0 else .16)
        record=data[key][measure];v=np.array(record['mean']);lo,hi=np.array(record['ci95']).T
        ax.hlines(y,lo,hi,color=colors[idx],lw=.65,zorder=2)
        point(ax,v,y,idx)
    ax.set(yticks=range(n),yticklabels=labels,ylim=(n-.5,-.5),xlabel=xlabel)
    ax.tick_params(axis='y',length=0,pad=2);ax.spines['left'].set_visible(False)
forest(axs[0,0],'category',names,'(a) Category removal','Shuffled − aligned (Spearman)')
forest(axs[0,1],'image',names,'(b) Image removal','Shuffled − aligned (Spearman)')
bound=max(axs[0,0].get_xlim()[1],axs[0,1].get_xlim()[1])
for ax in axs[0]:
    ax.set_xlim(-.055,bound);ax.set_xticks([0,.15,.3,.45],['0','.15','.30','.45'])
forest(axs[1,0],'sequential',['Category','Image','Both'],'(c) Fixed-window EEG loss','Loss in squared Pearson correlation')
ax=axs[1,1];ax.set_title('(d) Image–category alignment',loc='left',pad=3)
for j,rep in enumerate(['rgb64','clip_h14','cornet_s']):
    for i,key in enumerate(keys):
        options=geometry['cohorts'][key]['representations']
        tag=rep if rep in options else next(n for n in options if 'cornet' in n)
        r=options[tag];y=j+(-.16 if i==0 else .16)
        cutoff=r['perm_first_cos2_p95'];est=r['first_cos2']
        ax.plot([cutoff,est],[y,y],color=colors[i],linewidth=.8)
        ax.plot(cutoff,y,marker='|',ms=5,mew=.9,color=colors[i])
        point(ax,est,y,i)
ax.set(yticks=range(3),yticklabels=['RGB pixels','CLIP','CORnet-S'],ylim=(2.5,-.5),xlim=(.45,1.0),xlabel='Leading squared cosine')
ax.tick_params(axis='y',length=0,pad=2)
ax.set_xticks([.5,.7,.9],['.50','.70','.90']);ax.grid(axis='x',color=GRID,lw=.4);ax.spines['left'].set_visible(False)
handles=[Line2D([],[],marker=m,ls='',ms=4,mfc=c if i==0 else 'white',mec=c,label=label) for i,(m,c,label) in enumerate(zip(markers,colors,LABELS))]
handles.append(Line2D([],[],marker='|',ls='',color='#6e7378',ms=6,label='Relabelled 95th percentile (d)'))
fig.legend(handles=handles,loc='outside upper center',ncol=3,handletextpad=.15,columnspacing=.75,fontsize=7.2)
fig.savefig(args.output,transparent=True);fig.savefig(args.output.with_suffix('.png'),dpi=215)
