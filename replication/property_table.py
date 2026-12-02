"""Write the paired property table from the two harmonized H/14 refit summaries."""
from argparse import ArgumentParser
import json
from pathlib import Path

parser=ArgumentParser(description=__doc__)
parser.add_argument('eeg2', type=Path)
parser.add_argument('eeg1', type=Path)
parser.add_argument('output', type=Path)
args=parser.parse_args()
cohorts=[json.loads(f.read_text()) for f in [args.eeg2,args.eeg1]]
assert [j['n_subjects'] for j in cohorts]==[10,46]
props=cohorts[0]['properties']
assert props==cohorts[1]['properties'] and len(props)==12
lines=[r'\begin{table}[!htbp]\centering',r'\caption{Unimodal scores and fusion gains for twelve properties in both cohorts.}',
       r'\label{tab:fusion}',r'\small\setlength{\tabcolsep}{1.9pt}',
       r'\begin{tabular}{@{}lrrrrrr@{\hspace{6pt}}rrrrrr@{}}\toprule',
       r' & \multicolumn{6}{c}{THINGS-EEG2 ($n=10$)} & \multicolumn{6}{c}{THINGS-EEG ($n=46$)}\\',
       r'\cmidrule(lr){2-7}\cmidrule(l){8-13}',
       'Property & '+ ' & '.join([r'EEG & Image & Fused & $\Delta$ & $\Delta_C$ & $\Delta_S$']*2)+r'\\\midrule']
def compact(x,signed=False):
    s=f'{x:+.3f}' if signed else f'{x:.3f}'
    return '$'+s.replace('0.','.').replace('-.000','.000').replace('+.000','.000')+'$'
for i,prop in enumerate(props+['Mean']):
    if i==len(props):lines.append(r'\midrule')
    cells=[]
    for data in cohorts:
        measures=[data['arm_scores'][k] for k in ('eeg','image','fusion')]+[data['per_property_gains'][k] for k in ('unprojected','category','matched_within_fold')]
        for j,values in enumerate(measures):
            value=sum(values)/len(values) if i==len(props) else values[i]
            cells.append(compact(value,j>=3))
        if i<len(props):
            gain=measures[2][i]-max(measures[0][i],measures[1][i])
            assert abs(gain-measures[3][i])<1e-10
    lines.append(prop.capitalize()+' & '+' & '.join(cells)+r'\\')
lines.extend([r'\bottomrule\end{tabular}',r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize',
              r'$\Delta$ is the gain over the stronger unimodal score. $\Delta_C$ and $\Delta_S$ use aligned and shuffled category removal, respectively, with the same unimodal reference.',
              r'\end{minipage}',r'\end{table}'])
args.output.write_text('\n'.join(lines)+'\n')
