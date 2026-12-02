"""Generate the paired detection and sensitivity tables from the numerical results."""
import argparse
import json
from math import sqrt
from pathlib import Path

COHORTS = ['eeg2', 'eeg1']
MODES = ['naive', 'resid', 'proj']
ORDER = ['liveliness', 'manmade', 'size', 'graspability', 'pleasantness', 'movability']
LATENCIES = [114, 210, 314, 450]


def load(path):
    return json.loads(path.read_text())


def val(x, digits=3):
    return f'{x:.{digits}f}'.replace('-0.', '-.').removeprefix('0') if abs(x)<1 else f'{x:.{digits}f}'


def wilson(k,n):
    z=1.96
    mid=(k/n+z*z/(2*n))/(1+z*z/n)
    spread=z*sqrt((k/n)*(1-k/n)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0.,mid-spread),min(1.,mid+spread)


def rate_cell(rate,n):
    k=round(n*rate)
    assert abs(k-n*rate)<1e-8
    lo,hi=wilson(k,n)
    return rf'\rateci{{{val(rate)}}}{{{val(lo)}}}{{{val(hi)}}}'


def benchmark(root):
    unplanted=load(root/'figure_data/confound_sweep.json')
    planted=load(root/'figure_data/largest_planted.json')
    n=unplanted['n_draws']
    assert n==planted['n_draws']==200 and unplanted['weights']==[0.,.4,.7,1.]
    rows=[]
    for i,label in enumerate(['0','0.4','0.7','1.0']):
        nums=[unplanted['cohorts'][cohort]['methods'][mode]['detect'][i] for cohort in COHORTS for mode in MODES]
        rows.append(label+' & '+' & '.join(rate_cell(x,n) for x in nums)+r' \\')
    nums=[planted['cohorts'][c]['methods'][m]['rate'] for c in COHORTS for m in MODES]
    rows.append(r'0.7, planted$^{a}$ & '+' & '.join(rate_cell(x,n) for x in nums)+r' \\')
    return r'''\begin{table}[!htbp]\centering
\caption{Detection rates and 95\% Wilson intervals in the two recording cohorts.}
\label{tab:benchmark}
\setlength{\tabcolsep}{2.5pt}
\newcommand{\rateci}[3]{\shortstack{$#1$\\{\scriptsize[$#2$, $#3$]}}}
\begin{tabular}{@{}l*{6}{c}@{}}\toprule
& \multicolumn{3}{c}{THINGS-EEG2 ($n=10$)} & \multicolumn{3}{c}{THINGS-EEG ($n=46$)}\\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Weight & Raw & Residual & Removal & Raw & Residual & Removal\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize
Residual denotes target residualisation and removal denotes category projection.
$^{a}$Only this row plants the category-orthogonal signal ($\gamma=0.5$). Each condition comprises 200 draws.
\end{minipage}
\end{table}
'''


def sensitivity(root):
    data={c:load(root/'injection_grid'/(c+'.json')) for c in COHORTS}
    rows=[]
    for index,prop in enumerate(ORDER):
        for group,c in enumerate(COHORTS):
            d=data[c]; assert d['nominal_windows']==LATENCIES and len(d['subjects'])==(10 if c=='eeg2' else 46)
            image=d['signed_image_reference'][prop]
            cells=[d['curves'][prop][str(w)]['training_fold_scaling'] for w in LATENCIES]
            thresholds=[v['r80'] for v in cells]
            assert all(r is not None for r in thresholds)
            values=[]
            for ix,x in enumerate(thresholds):
                if x<0:
                    assert c=='eeg1' and prop=='size' and LATENCIES[ix]==210
                    cell=cells[ix];first=next(i for i,rate in enumerate(cell['detect_curve']) if rate>=.8)
                    assert round(cell['r_curve'][first],4)==.0035
                    values.append(r'$\dagger$')
                else:
                    values.append('$'+val(x)+'$')
            cohort_label='THINGS-EEG2' if group==0 else 'THINGS-EEG'
            label=prop.title() if group==0 else ''
            rows.append(' & '.join([label,cohort_label,'$'+val(image)+'$',*values,'$'+val(max(thresholds))+'$'])+r' \\')
        if index<len(ORDER)-1:
            rows.append(r'\addlinespace[1pt]')
    return r'''\begin{table}[!htbp]\centering
\caption{Recovered correlations at 80\% detection and signed image-only scores.}
\label{tab:sensitivity}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llrrrrrr@{}}\toprule
&&&\multicolumn{5}{c}{Recovered Spearman correlation}\\
\cmidrule(l){4-8}
Property & Cohort & Image & 114\,ms & 210\,ms & 314\,ms & 450\,ms & Max.\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize
Image denotes held-out CLIP-only prediction of the adjusted rating.
$\dagger$ Interpolation straddled the positive-score requirement ($r\approx-.001$). The first qualifying tested score was $+.0035$.
\end{minipage}
\end{table}
'''


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--tables',choices=['benchmark','sensitivity'],nargs='+',default=['benchmark','sensitivity'])
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for name in args.tables:
        render={'benchmark':benchmark,'sensitivity':sensitivity}[name]
        (args.output/f'table_{name}.tex').write_text(render(args.root))
