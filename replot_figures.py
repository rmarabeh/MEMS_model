"""Regenerate every manuscript figure from the CSV files (no ODE solves).
Run from any directory: python replot_figures.py [--tiff]
PDF is vector artwork; --tiff additionally exports 1000 dpi line art.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator, FormatStrFormatter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
FIGURES = ROOT / 'figures'
MM = 1 / 25.4  # Convert millimetres to inches for journal-sized figures.

# Use a consistent Arial-compatible font, embedded TrueType PDF fonts, and
# distinct line styles/markers so the curves are distinguishable in grayscale.
def set_style():
    plt.rcParams.update({'font.family': 'Liberation Sans', 'mathtext.fontset': 'stixsans',
        'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 10,
        'legend.fontsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'axes.linewidth': .8, 'lines.linewidth': 1.4, 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'savefig.facecolor': 'white', 'figure.facecolor': 'white',
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.direction': 'out', 'ytick.direction': 'out', 'axes.grid': False})

STYLES = {
    'exact': dict(color='#171717', linestyle='-', linewidth=1.7, zorder=5),
    'numerical': dict(color='#0072B2', linestyle='None', marker='o', markersize=3.0,
                      markerfacecolor='none', markeredgewidth=.85, markevery=175, zorder=6),
    'full': dict(color='#009E73', linestyle=(0,(6,2)), linewidth=1.4, zorder=4),
    'linear': dict(color='#D55E00', linestyle='-.', linewidth=1.5, zorder=2),
    'order2': dict(color='#0072B2', linestyle=(0,(3,2)), linewidth=1.3, zorder=3),
    'order3': dict(color='#8B4C92', linestyle=(0,(1,2)), linewidth=1.5, zorder=4),
}
LABELS = {'exact':'Exact cubic', 'numerical':'Numerical cubic', 'full':'Full electrostatic',
          'linear':'Linear model', 'order2':'Second order', 'order3':'Third order'}

def curve(ax, x, y, kind, **extra):
    # Allow a panel-specific marker spacing or z-order without changing the data.
    style = {**STYLES[kind], **extra}
    return ax.plot(x, y, label=LABELS[kind], **style)[0]

def panel(ax, letter):
    ax.text(.02, .96, f'({letter})', transform=ax.transAxes, va='top', ha='left',
            fontweight='bold', fontsize=10)

def export(fig, name, tiff=False, show=False):
    FIGURES.mkdir(exist_ok=True)
    # PDF retains vector lines and text; PNG is for convenient preview only.
    fig.savefig(FIGURES / f'{name}.pdf')
    fig.savefig(FIGURES / f'{name}.png', dpi=300)
    if tiff:
        # LZW compression is lossless. 1000 dpi is for raster line-art submission.
        fig.savefig(FIGURES / f'{name}.tiff', dpi=1000, pil_kwargs={'compression':'tiff_lzw'})
    if show:
        from IPython.display import display
        display(fig)
    plt.close(fig)


def schematic(tiff=False, show=False):
    # The schematic is not experimental data; its curve coordinates are saved in CSV.
    df = pd.read_csv(DATA/'schematic_coordinates.csv')
    fig, axes = plt.subplots(1, 2, figsize=(165*MM, 63*MM), layout='constrained')
    for ax in axes:
        ax.set(xlim=(0,10), ylim=(0,6)); ax.set_axis_off()
    ax = axes[0]
    ax.add_patch(Rectangle((.45,3.65),.75,1.5,fc='.75',ec='.25',hatch='///'))
    ax.add_patch(Rectangle((8.8,3.65),.75,1.5,fc='.75',ec='.25',hatch='///'))
    ax.plot(df.position, df.undeflected, '--', color='.4', lw=1)
    ax.plot(df.position, df.deflected, color='#0072B2', lw=2.7)
    ax.add_patch(Rectangle((1.2,1.05),7.6,.25,fc='.6',ec='.25'))
    ax.annotate('', xy=(5,3.6), xytext=(5,4.5), arrowprops={'arrowstyle':'->','lw':1})
    ax.text(5.25,4.12,r'$y$',va='center')
    ax.annotate('', xy=(5,1.3), xytext=(5,3.6), arrowprops={'arrowstyle':'<->','lw':1})
    ax.text(5.2,2.38,r'$g_0-y$',va='center')
    ax.text(5,5.5,'Clamped microbeam',ha='center',weight='bold')
    ax.text(5,.45,r'Fixed electrode, $V(t)$',ha='center')
    panel(ax,'a')
    ax=axes[1]
    ax.add_patch(Rectangle((2,4),6,.8,fc='.87',ec='.2')); ax.text(5,4.4,r'$m$',ha='center',va='center')
    ax.plot([1,9],[1,1],color='.2',lw=1.3)
    for xx in np.linspace(1.2,8.8,13): ax.plot([xx,xx-.25],[1,.78],color='.4',lw=.7)
    ax.plot([3,3,2.6,3.4,2.6,3.4,3,3],[4,3.6,3.3,3,2.7,2.4,2.1,1],color='.2')
    ax.plot([7,7],[4,2.9],color='.2'); ax.plot([6.6,7.4],[2.9,2.9],color='.2')
    ax.plot([6.5,6.5,7.5,7.5],[3.2,2,2,3.2],color='.2'); ax.plot([7,7],[2,1],color='.2')
    ax.text(1.2,2.8,r'$k_1,k_3$'); ax.text(7.7,2.8,r'$c(y)$')
    # The electrostatic force points towards the electrode (positive displacement).
    ax.annotate('',xy=(5,2.5),xytext=(5,4),arrowprops={'arrowstyle':'->','lw':1.4,'color':'#0072B2'})
    ax.text(5.18,3.15,r'$F_{\mathrm{el}}$',color='#0072B2')
    ax.text(5,5.5,'Equivalent oscillator',ha='center',weight='bold'); panel(ax,'b')
    export(fig,'schematic',tiff,show)


def dc_cases(tiff=False, show=False):
    data=pd.read_csv(DATA/'dc_cases_curves.csv')
    fig, axes=plt.subplots(3,1,figsize=(155*MM,174*MM),sharex=True)
    for i,ax in enumerate(axes,1):
        df=data[data.case==i]
        # Exact and numerical cubic coincide at this scale; markers show their overlap.
        for kind in ['linear','full','exact','numerical']:
            curve(ax,df.time_us,df[f'{kind}_q_nm'],kind)
        ax.set_ylabel(r'$q$ (nm)')
        ax.set_title(f'({"abc"[i-1]}) Case {i}',loc='left',pad=3,fontsize=10,fontweight='bold')
        ax.margins(x=0,y=.15); ax.axhline(0,color='.72',lw=.55,zorder=0)
    axes[-1].set_xlabel(r'Time, $t$ ($\mu$s)')
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',bbox_to_anchor=(.54,.995),ncol=2,frameon=False)
    fig.subplots_adjust(left=.125,right=.98,bottom=.08,top=.855,hspace=.38)
    export(fig,'dc_cases',tiff,show)


def dc_errors(tiff=False, show=False):
    # Supplementary plot: show small model differences separately, not magnified on the trajectories.
    df=pd.read_csv(DATA/'dc_cases_curves.csv')
    fig,axes=plt.subplots(3,2,figsize=(175*MM,142*MM),sharex=True,layout='constrained')
    for i in range(1,4):
        dat=df[df.case==i]; x=dat.time_us
        for j,(column,title) in enumerate([('linear_error_signed_nm','Linear − exact'),('full_error_signed_nm','Full − exact')]):
            ax=axes[i-1,j]; ax.plot(x,dat[column],color=['#D55E00','#009E73'][j],lw=1.25)
            ax.axhline(0,color='.65',lw=.6); ax.set_ylabel(r'$\Delta q$ (nm)'); ax.margins(x=0,y=.14)
            ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,3),useMathText=True)
            panel(ax,'abcdef'[(i-1)*2+j]); ax.text(.98,.96,f'Case {i}',transform=ax.transAxes,ha='right',va='top')
            if i==1: ax.set_title(title,pad=6)
            if i==3: ax.set_xlabel(r'Time, $t$ ($\mu$s)')
    export(fig,'dc_model_differences',tiff,show)


def force_error(tiff=False,show=False):
    df=pd.read_csv(DATA/'force_error.csv')
    fig,ax=plt.subplots(figsize=(100*MM,74*MM),layout='constrained')
    ax.plot(df.x,df.relative_error_percent,color='#0072B2',lw=1.7)
    ax.set(xlabel=r'Normalized displacement, $q/g_s$',ylabel='Relative force error (%)',xlim=(-.5,.5),ylim=(0,None))
    export(fig,'force_error',tiff,show)


def amplitude_error(tiff=False,show=False):
    df=pd.read_csv(DATA/'amplitude.csv')
    fig,ax=plt.subplots(figsize=(100*MM,78*MM),layout='constrained')
    ax.loglog(df.max_abs_x,df.error_nm,'o-',color='#0072B2',markersize=3.6,lw=1.4)
    ax.set(xlabel=r'Maximum $|q|/g_s$ (cubic)',ylabel='Maximum displacement difference (nm)')
    ax.xaxis.set_major_locator(FixedLocator([.005,.01,.02,.05,.08]))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.3g'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10,numticks=7))
    ax.grid(which='major',color='.88',lw=.55)
    export(fig,'amplitude_error',tiff,show)


def large_amplitude(tiff=False,show=False):
    data=pd.read_csv(DATA/'large_amplitude_curves.csv')
    fig,axes=plt.subplots(2,2,figsize=(175*MM,130*MM),sharex=True)
    for i,(e,ax) in enumerate(zip(sorted(data.initial_x.unique()),axes.flat)):
        df=data[data.initial_x==e]
        # Draw the exact curve first; dashed alternatives remain visible even when close.
        for kind,order in [('exact',2),('full',3),('order3',4),('order2',5),('linear',6)]:
            curve(ax,df.s,df[f'{kind}_x'],kind,zorder=order,linewidth=1.8 if kind=='exact' else 1.15)
        ax.axhline(df.zero_damping_x.iloc[0],color='.45',lw=.9,linestyle=(0,(7,3,1,3)),label='Zero damping',zorder=1)
        ax.axhline(0,color='.8',lw=.5,zorder=0)
        ax.set_title(rf'$e={e:.3f}$',pad=5)
        ax.set_title(f'({"abcd"[i]})',loc='left',pad=5,fontweight='bold')
        ax.margins(x=0,y=.13)
        if i%2==0: ax.set_ylabel(r'$q/g_s$')
        if i>=2: ax.set_xlabel(r'Dimensionless time, $s$')
    h,l=axes[0,0].get_legend_handles_labels()
    # One shared legend outside the panels, in manuscript order.
    order=[l.index(name) for name in ['Exact cubic','Full electrostatic','Linear model','Second order','Third order','Zero damping']]
    fig.legend([h[i] for i in order],[l[i] for i in order],loc='upper center',bbox_to_anchor=(.54,.995),ncol=3,frameon=False)
    fig.subplots_adjust(left=.10,right=.98,bottom=.10,top=.82,wspace=.30,hspace=.29)
    export(fig,'large_amplitude',tiff,show)


def damping(tiff=False,show=False):
    df=pd.read_csv(DATA/'damping.csv'); meta=pd.read_csv(DATA/'parameters.csv').set_index('Quantity').Value
    ys=float(meta['ys (nm)']); yc=float(meta['zero damping y (nm)'])
    fig,ax=plt.subplots(figsize=(100*MM,78*MM),layout='constrained')
    ax.plot(df.y_nm,df.damping_micro_Ns_per_m,color='#0072B2',lw=1.8)
    ax.axhline(0,color='.3',lw=.8); ax.axvline(ys,color='.35',ls='--',lw=1,label='Biased equilibrium')
    ax.axvline(yc,color='#D55E00',ls=':',lw=1.2,label='Zero damping')
    ax.plot([yc],[0],'o',color='#D55E00',markersize=4)
    ax.set(xlabel=r'Displacement, $y$ (nm)',ylabel=r'$c(y)$ ($10^{-6}$ N s/m)',xlim=(0,220))
    ax.legend(loc='lower left',frameon=False,fontsize=8.5)
    export(fig,'damping',tiff,show)


def replot_all(tiff=False,show=False):
    set_style()
    for fn in [schematic,dc_cases,force_error,amplitude_error,large_amplitude,damping,dc_errors]:
        fn(tiff=tiff,show=show)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tiff',action='store_true',help='also export 1000 dpi TIFFs')
    args=parser.parse_args()
    replot_all(tiff=args.tiff)
    print(f'Figures saved to {FIGURES}')
