"""Category predictability and unadjusted EEG decoding across twelve properties in each cohort."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from cohort_plot_style import LABELS, BLUE, ROSE, GRID, set_style

cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('--data', type=Path,default=Path(__file__).resolve().parents[1]/'figure_data/shared_structure_stats.json')
cli.add_argument('--output',type=Path,required=True)
args=cli.parse_args();samples=json.loads(args.data.read_text());set_style()
fig,axes=plt.subplots(1,2,figsize=(344/72,144/72),layout='constrained',sharey=True)
for i,(ax,key,color) in enumerate(zip(axes,['eeg2','eeg1'],[BLUE,ROSE])):
    d=samples[key];x=np.array(d['category_r2']);y=np.array(d['raw_decoding'])
    ax.scatter(x,y,marker=['o','s'][i],color=color,s=13,edgecolor='white',linewidth=.35,zorder=3)
    line=np.polyfit(x,y,1);ends=np.array([min(x),max(x)]);ax.plot(ends,np.polyval(line,ends),color=color,linewidth=.8)
    ax.set(title=LABELS[i],xlim=(.09,1.03),ylim=(-.028,.515))
    ax.text(.04,.94,f"Pearson r = {d['category_association_r']:.2f}",va='top',transform=ax.transAxes,fontsize=8.3)
    ax.grid(axis='y',color=GRID,lw=.4);ax.set_axisbelow(True)
    anchors={'liveliness':(-2,7,'right'),'arousal':(-3,-7,'right')}
    if i:anchors={'liveliness':(-1,7,'right'),'arousal':(0,-11,'center')}
    for label,(dx,dy,ha) in anchors.items():
        j=d['properties'].index(label)
        ax.annotate(label.capitalize(),(x[j],y[j]),xytext=(dx,dy),textcoords='offset points',ha=ha,fontsize=6.7,color=color)
    ax.set_xticks([.2,.4,.6,.8,1],['.2','.4','.6','.8','1'])
axes[0].set_ylabel('Raw EEG decoding (Spearman)')
fig.supxlabel('Category predictability of the property rating (leave-one-concept-out R²)',fontsize=8.1)
fig.savefig(args.output,transparent=True);fig.savefig(args.output.with_suffix('.png'),dpi=215)
