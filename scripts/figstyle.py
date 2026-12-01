
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
def style():
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8,'axes.labelsize':8,
      'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,
      'savefig.dpi':300,'savefig.bbox':'tight','axes.titlelocation':'left','axes.linewidth':0.6})
def letter(ax,t):
    ax.text(-0.02,1.04,t,transform=ax.transAxes,fontsize=10,fontweight='bold',ha='right',va='bottom')
