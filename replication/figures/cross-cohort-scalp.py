"""Signed ridge weights on 63 electrodes and rating–category map agreement in two independent EEG recordings."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib import font_manager
from matplotlib.lines import Line2D
import mne
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('weights', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
with np.load(args.weights, allow_pickle=False) as weights:
    channels = weights['channel_names'].tolist()
    fields = [weights[name+'_mean']*1000 for name in ('eeg2','eeg1')]
    n_subjects = [len(weights[name+'_participants']) for name in ('eeg2','eeg1')]
    assert weights['targets'].tolist() == ['rating','category','residual','shuffled']
    assert weights['window_labels_ms'].tolist() == [114,210,314,450]
    assert len(channels) == 63 and all(f.shape==(4,4,63) for f in fields)
vlim = float(np.percentile(np.abs(np.stack(fields)),99))
info = mne.create_info(channels,sfreq=250,ch_types='eeg')
montage = ('colin27_1020' if 'colin27_1020' in mne.channels.get_builtin_montages() else 'standard_1020')
info.set_montage(mne.channels.make_standard_montage(montage))
fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ('Times New Roman','Liberation Serif','DejaVu Serif') if f in fonts), 'serif')
mpl.rcParams.update({'font.family':font, 'font.size':7.7, 'axes.unicode_minus':True, 'pdf.fonttype':42, 'mathtext.fontset':'stix'})
ink = '#202229'
muted = '#535a62'
rule = '#c1c7ce'
colors = ['#416e90','#a24970']
cmap = 'RdBu_r'
W,H=344,424
fig=plt.figure(figsize=(W/72,H/72))
def label(x, y, text, size=8.2, *, ha='left', weight='normal', color=ink, style='normal'):
    return fig.text(x/W, 1-y/H, text, ha=ha, va='center', fontweight=weight,
                    fontsize=size, color=color, fontstyle=style)
def axis(x,y,w,h):
    return fig.add_axes((x/W, (H-y-h)/H, w/W,h/H))
def rule_at(y):
    fig.add_artist(Line2D([.006,.994],[1-y/H,1-y/H],transform=fig.transFigure,lw=.42,c=rule))

centres = np.array([95,163,231,299])
labels = ('112–128 ms','208–224 ms','312–328 ms','448–464 ms')
names = ('Property rating','Category component','Residual rating','Shuffled residual')
cohorts = ('THINGS-EEG2','THINGS-EEG')
# Quantiles are computed from the combined 2 × 4 × 4 × 63 coefficients.
label(211,6, r'Weight ($\times 10^{-3}$)',7.5)
bar=axis(273,3.3,63,4.1)
cb=fig.colorbar(ScalarMappable(norm=Normalize(-vlim,vlim),cmap=cmap), cax=bar,
                orientation='horizontal', ticks=[-vlim,0,vlim])
cb.ax.set_xticklabels([f'−{vlim:.1f}','0',f'+{vlim:.1f}'])
cb.ax.tick_params(labelsize=6.8,length=0,pad=.7)
cb.outline.set_visible(False)

for cohort,(field,header_y) in enumerate(zip(fields,(7,172))):
    label(2,header_y,f"({'ab'[cohort]})  {cohorts[cohort]} ({n_subjects[cohort]} participants)",
          10.0,weight='bold')
    for x,txt in zip(centres,labels):
        label(x,header_y+15,txt,8.0,ha='center',weight='bold')
    for row in range(4):
        row_y = header_y+20+row*34
        label(3,row_y+15,names[row],7.9)
        for col,x in enumerate(centres):
            ax=axis(x-16.5,row_y,33,33)
            mne.viz.plot_topomap(field[row,col],info,axes=ax,show=False,cmap=cmap,vlim=(-vlim,vlim),
                                 sensors=True,contours=5,outlines='head',extrapolate='head',
                                 sphere=(0,0,0,.095),image_interp='cubic',res=72)
            for artist in ax.lines:
                artist.set_linewidth(.42)
                if artist.get_marker() not in ('None','',None):
                    artist.set_markersize(.8)
            for collection in ax.collections:
                collection.set_linewidth(.22)
                if hasattr(collection,'get_sizes') and len(collection.get_sizes()):
                    collection.set_sizes([.50])
            for annotation in ax.texts:
                annotation.set_visible(False)
    rule_at(header_y+158)

label(2,340,'(c)  Rating–category agreement across electrodes',9.6,weight='bold')
for c,x in enumerate((186.5,268)):
    mark=Line2D([x/W],[1-351/H], marker=('o','s')[c], markersize=3.1,linestyle='',
                markeredgewidth=.75,markerfacecolor=(colors[0],'white')[c],
                markeredgecolor=colors[c],transform=fig.transFigure)
    fig.add_artist(mark)
    label(x+4,351,cohorts[c],7.3)
cap = np.ceil(max(np.abs(f[:2]).max() for f in fields)*2)/2
label(2,376,'Category',7.6); label(2,385,'weight',7.6);label(2,394,r'($\times 10^{-3}$)',7.2)
for j,x in enumerate(centres):
    ax = axis(x-21,364,42,40)
    ax.axhline(0,color=rule,lw=.35)
    ax.axvline(0,color=rule,lw=.35)
    for c,field in enumerate(fields):
        p,q=field[0,j],field[1,j]
        ax.scatter(p,q,s=3.5,marker=('o','s')[c],facecolors=(colors[0],'none')[c],edgecolors=colors[c],
                   linewidths=(.05,.42)[c],alpha=(.62,.74)[c],label=cohorts[c],zorder=3)
        rr=np.corrcoef(p,q)[0,1]
        label(x+(-14 if c==0 else 14),359,f'{rr:.2f}',7.7,ha='center',color=colors[c])
    ax.set(xlim=(-cap,cap),ylim=(-cap,cap),xticks=[-4,0,4],yticks=[-4,0,4])
    ax.tick_params(axis='both',labelsize=6.4,length=1.5,pad=.4,width=.35)
    if j: ax.tick_params(axis='y',labelleft=False,left=False)
    for side,s in ax.spines.items():
        s.set_visible(side in ('left','bottom'))
        s.set_color(rule);s.set_linewidth(.45)
label(3,359,'Pearson r',7.4,style='italic')
label(201,419,r'Property-rating weight ($\times 10^{-3}$)',8.0,ha='center')
fig.savefig(args.output,dpi=450,metadata={'Title':'Signed ridge weights across two EEG cohorts'})
fig.savefig(args.output.with_suffix('.png'),dpi=200)
print('Spatial agreement, by cohort and window:',[np.round([np.corrcoef(x,y)[0,1] for x,y in zip(f[0],f[1])],3).tolist() for f in fields])
