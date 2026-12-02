"""Property-wise fusion gains on the two recording cohorts. Intervals use participant resampling with stimuli and folds fixed."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('eeg2', type=Path)
parser.add_argument('eeg1', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
results = [json.loads(f.read_text()) for f in [args.eeg2, args.eeg1]]
assert results[0]['properties'] == results[1]['properties']
font = 'DejaVu Serif'
for family in ['Times New Roman', 'Liberation Serif']:
    if any(f.name == family for f in font_manager.fontManager.ttflist):
        font = family
        break
mpl.rcParams.update({'font.family': font, 'font.size': 7.7, 'axes.labelsize': 8.3,
                     'pdf.fonttype': 42, 'axes.unicode_minus': True,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'axes.linewidth': 0.45,
                     'xtick.major.width': 0.4})
fig, ax = plt.subplots(figsize=(344/72, 205/72), layout='constrained')
for y in range(0, len(results[0]['properties']), 2):
    ax.axhspan(y-0.5, y+0.5, color='#f3f4f5', linewidth=0, zorder=0)
ax.axvline(0, color='#55585a', linewidth=.65, linestyle='--', zorder=1)
labels = ['THINGS-EEG2', 'THINGS-EEG']
for i, (data, color, marker) in enumerate(zip(results, ['#48779e', '#a14f72'], ['o', 's'])):
    values = np.array(data['per_property_gains']['unprojected'])
    bounds = np.array(data['per_property_gain_ci95']['unprojected'])
    ys = np.arange(len(values)) + (i-.5)*.31
    assert len(values) == 12 and bounds.shape == (12, 2)
    # Bootstrap percentile limits need not enclose the point estimator.
    ax.hlines(ys, bounds[:, 0], bounds[:, 1], color=color, linewidth=.8, zorder=2)
    ax.scatter(values, ys, s=10, facecolors=color if i == 0 else 'white', edgecolors=color,
               linewidths=.85, marker=marker, label=labels[i] + f" ({data['n_subjects']} participants)", zorder=3)
names = {'moves': 'Moves (self-motion)', 'liveliness': 'Liveliness (animacy)'}
ax.set_yticks(range(len(values)), [names.get(x, x.capitalize()) for x in results[0]['properties']])
ax.set_ylim(len(values)-.5, -.5)
ax.tick_params(axis='y', length=0, pad=3)
ax.tick_params(axis='x', length=2)
ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.set_xlabel('Fusion gain over the stronger unimodal branch (Δ Spearman correlation)')
ax.legend(loc='lower center', bbox_to_anchor=(.50, 1.005), ncol=2, frameon=False,
          borderaxespad=0, handletextpad=.25, columnspacing=1.25, fontsize=7.4)
fig.savefig(args.output, transparent=True)
fig.savefig(args.output.with_suffix('.png'), dpi=220)
print('Twelve-property means', {k: d['mean_gains']['unprojected'] for k, d in zip(labels, results)})
