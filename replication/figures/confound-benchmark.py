"""Unplanted confound sweeps in both cohorts and archived planted-signal controls in THINGS-EEG2."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from cohort_plot_style import BLUE, ROSE, INK, GRID, set_style

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'figure_data')
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
def load(file):
    return json.loads((args.data/file).read_text())
comp=load('confound_sweep.json'); arc=load('benchmark_archive.json')['cells']; controls=load('residual_archive.json')['res']
set_style()
fig,axs=plt.subplots(2,2,figsize=(344/72,227/72),layout='constrained')
weights=np.array(comp['weights'])
modes=[('naive','Uncontrolled','#59646f','o','solid'),('resid','Target residual',BLUE,'^','solid'),('proj','Category removal',ROSE,'s','dashed')]
def wilson(rate,n):
    z=1.96; center=(rate+z*z/(2*n))/(1+z*z/n)
    error=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
    return center-error, center+error
handles=[]
for ax,key,title in [(axs[0,0],'eeg2','(a1) THINGS-EEG2'),(axs[0,1],'eeg1','(a2) THINGS-EEG'),(axs[1,0],'planted','(b) THINGS-EEG2')]:
    ax.set_title(title,loc='left',pad=3)
    ax.axhline(.05,linewidth=.55,color='#787878',dashes=(2,2))
    ax.grid(axis='y',linewidth=.35,color=GRID);ax.set_axisbelow(True)
    ax.set_ylim(-.035,1.05);ax.set_yticks([0,.25,.5,.75,1],['0','.25','.50','.75','1'])
    for mode,name,color,mark,ls in modes:
        if key=='planted':
            cells=sorted([v for v in arc.values() if v['tag']=='B'],key=lambda v:v['gamma'])
            x=np.array([v['gamma'] for v in cells]);y=np.array([v[mode]['detect'] for v in cells])
            lo,hi=np.array([v[mode]['ci'] for v in cells]).T
        else:
            x=weights;y=np.array(comp['cohorts'][key]['methods'][mode]['detect'])
            lo,hi=wilson(y,comp['n_draws'])
            if key=='eeg2':
                original=[arc[f'A|{a:.1f}|0.2|0.0'][mode]['detect'] for a in weights]
                np.testing.assert_array_equal(original,y)
        ln,=ax.plot(x,y,marker=mark,linestyle=ls,color=color,linewidth=1.1,markersize=3.25,
                    markeredgewidth=.45,markeredgecolor='white',label=name)
        ax.fill_between(x,lo,hi,color=color,alpha=.11,linewidth=0)
        if key=='eeg2':handles.append(ln)
    ax.set_xticks(x, [f'{v:g}' for v in x]);ax.set_xlabel('Injection strength' if key=='planted' else 'Confound weight')
    if ax in (axs[0,0],axs[1,0]):ax.set_ylabel('Detection rate')
ax=axs[1,1]
metrics=['naive','resid_in','resid_oof','proj']
values=np.array([[controls[k]['detect'][m] for k in ['fpr','pure']] for m in metrics])
ax.imshow(values,aspect='auto',vmin=0,vmax=1,cmap=LinearSegmentedColormap.from_list('rates',['#f7f8fa','#87a9c1','#325b7c']))
ax.set_title('THINGS-EEG2 controls',loc='left',pad=3)
ax.xaxis.tick_bottom();ax.set_xticks([0,1],['(c) Confound\nonly','(d) Signal\nonly'])
ax.set_yticks(range(4),['Raw','In-sample','Out-of-fold','Cat. removal'])
ax.tick_params(length=0);[sp.set_visible(False) for sp in ax.spines.values()]
for i,row in enumerate(values):
    for j,val in enumerate(row):
        ax.text(j,i,f'{val:.3f}',ha='center',va='center',color='white' if val>.58 else INK,fontsize=8.1)
fig.legend(handles=handles,loc='outside upper center',ncol=3,fontsize=7.25,handlelength=1.7,columnspacing=1.5)
fig.savefig(args.output,transparent=True);fig.savefig(args.output.with_suffix('.png'),dpi=200)
