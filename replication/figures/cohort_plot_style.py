"""Typography and cohort marks shared by the manuscript's paired analyses."""
import matplotlib as mpl
from matplotlib import font_manager

BLUE, ROSE, INK, GRID = '#49799e', '#a75074', '#253a48', '#dde4e8'
LABELS = ['THINGS-EEG2', 'THINGS-EEG']


def set_style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ['Times New Roman','Liberation Serif'] if f in available), 'DejaVu Serif')
    mpl.rcParams.update({'font.family':family,'font.size':7.6,'axes.titlesize':8.6,'axes.titleweight':'bold',
                         'axes.labelsize':7.5,'axes.linewidth':.55,'pdf.fonttype':42,'axes.labelcolor':INK,
                         'xtick.color':INK,'ytick.color':INK,'text.color':INK,'xtick.major.size':2.2,
                         'ytick.major.size':2.2,'xtick.major.width':.5,'ytick.major.width':.5,
                         'axes.spines.right':False,'axes.spines.top':False,'legend.frameon':False})
