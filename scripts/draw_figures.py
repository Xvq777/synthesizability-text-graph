from pathlib import Path
import argparse, os, sys, tempfile, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Patch
from matplotlib import ticker as mticker
import nbformat

ROOT=Path(__file__).resolve().parent
for style_dir in (ROOT/'style',ROOT.parent/'paper-figures-skill'/'scripts'):
    if (style_dir/'paper_style.py').is_file():
        sys.path.insert(0,str(style_dir))
        break
import paper_style as ps

BLUE='#17688B'
LIGHTBLUE='#B9D9E8'
GRAY='#626B75'
LIGHTGRAY='#D9DDE1'
TEAL='#2A826C'
ORANGE='#BC5B31'
INK='#26343E'
COLORS={'Decision':BLUE,'BERT':GRAY,'Text fusion':BLUE,'PU calibrated':TEAL,
        'Final fusion':ORANGE,'Text-only refit':GRAY,'PU raw':GRAY,
        'Best single':GRAY,'Equal-weight mean':TEAL,'BERT fusion':GRAY}
reps=['composition','atom_sequences_plusplus','cif_symmetrized','zmatrix','slices','cif_p1']
short=['Comp.','Atom seq.','Sym. CIF','Z-matrix','SLICES','CIF P1']
rlabels=dict(zip(reps,short))
markers=['o','s','^','D','v','P']
repc=['#4C6570','#5F7988','#527A66','#A35C44','#8D6972',BLUE]
data=lambda name: pd.read_csv(ROOT/'data'/f'{name}.csv')
table=lambda name: pd.read_csv(ROOT/'tables'/f'{name}.csv')

def grid(n=3,m=2):
    ps.apply_style(strict=True)
    plt.rcParams.update({'axes.grid':False,'svg.fonttype':'none','figure.facecolor':'none',
                         'axes.facecolor':'none','savefig.transparent':True,'savefig.bbox':None})
    height=6.05*n+0.5
    fig=plt.figure(figsize=(18.3/2.54,height/2.54))
    x=[2.35,11.10] if m==2 else [2.35]
    axes=[ps.add_axes_cm(fig,x[c],.95+6.05*r,6.35 if m==2 else 14.4,4.0)
          for r in range(n) for c in range(m)]
    for ax in axes:
        box_frame(ax)
    return fig,axes

def legend(ax,**options):
    options.setdefault("fontsize",8)
    ax.legend(frameon=False,**options)

def error(ax,x,y,lo,hi,color=BLUE,label=None,horizontal=False):
    kw=dict(fmt='o',color=color,ms=4,lw=1,capsize=2,label=label)
    bounds=np.vstack((np.maximum(0,y-lo),np.maximum(0,hi-y)))
    if horizontal: ax.errorbar(y,x,xerr=bounds,**kw)
    else: ax.errorbar(x,y,yerr=bounds,**kw)

def diag(ax,a=0,b=1):
    ax.plot([a,b],[a,b],ls='--',lw=.7,color='#9FA9B3',zorder=0)

def rep_ticks(ax):
    ax.set_xticks(range(6),short,rotation=30,ha='right',rotation_mode='anchor')
    ax.set_xlim(-.55,5.55)

def model_ticks(ax,names):
    ax.set_xticks(range(len(names)),[n.replace(' ','\n') for n in names])
    ax.set_xlim(-.55,len(names)-.45)

def compact_grid(rows, *, square_left=False):
    ps.apply_style(strict=True)
    plt.rcParams.update({'axes.grid':False,'svg.fonttype':'none','figure.facecolor':'none',
                         'axes.facecolor':'none','savefig.transparent':True,'savefig.bbox':None})
    top=.57
    height=5.28 if square_left else 4.62
    gap=1.48
    bottom=1.22
    fig=plt.figure(figsize=(18.3/2.54,(top+rows*height+(rows-1)*gap+bottom)/2.54))
    x=(2.03,9.32) if square_left else (1.53,10.39)
    widths=(height,7.82) if square_left else (6.29,7.04)
    axes=[ps.add_axes_cm(fig,x[col],top+row*(height+gap),widths[col],height)
          for row in range(rows) for col in range(2)]
    for ax in axes:
        box_frame(ax)
    return fig,axes

def box_frame(ax):
    for spine in ax.spines.values():
        spine.set(visible=True,linewidth=.88,color='#39444C')
    ax.tick_params(direction='out',width=.88,length=2.6,pad=2.3)

def box_frame_3d(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor('#C5CBD0')
        axis.set_tick_params(pad=0, labelsize=7)

def small_inset(ax, bounds):
    child=ax.inset_axes(bounds)
    box_frame(child)
    child.tick_params(labelsize=7,length=2,pad=1.3)
    return child

def fig2():
    fig,a=compact_grid(2)
    s=table('Table_2_single_models').set_index('rep').loc[reps]
    x=np.arange(6)
    twin=a[0].twinx()
    for spine in twin.spines.values():
        spine.set_visible(False)
    twin.tick_params(direction='out',width=.88,length=2.6,pad=2.3)
    auc_error=np.array([s.auc-s.auc_low,s.auc_high-s.auc])
    a[0].bar(x-.14,s.auc-.89,.29,bottom=.89,facecolor=LIGHTBLUE,edgecolor=BLUE,linewidth=.75,
             yerr=auc_error,error_kw={'color':BLUE,'elinewidth':.8,'capsize':2},zorder=1)
    nll_error=np.array([s.nll-s.nll_low,s.nll_high-s.nll])
    twin.errorbar(x+.14,s.nll,yerr=nll_error,fmt='D--',color=ORANGE,ms=3,lw=.9,capsize=2)
    a[0].set(ylim=(.89,.99),ylabel='ROC AUC')
    a[0].set_yticks([.90,.92,.94,.96,.98])
    twin.set(ylim=(.17,.44),ylabel='Raw NLL')
    twin.set_yticks([.20,.25,.30,.35,.40])
    a[0].yaxis.label.set_color(BLUE); a[0].tick_params(axis='y',labelcolor=BLUE)
    twin.yaxis.label.set_color(ORANGE); twin.tick_params(axis='y',labelcolor=ORANGE)
    rep_ticks(a[0])

    q=data('09_single_pooled_reliability')
    diag(a[1],.5,1)
    for model in ['Decision','BERT']:
        g=q[q.family==model].sort_values('stated')
        color=COLORS[model]
        a[1].fill_between(g.stated,g.low,g.high,color=color,alpha=.15,linewidth=0)
        a[1].plot(g.stated,g.observed,color=color,lw=1.40,ls='-' if model=='Decision' else '--',marker='o' if model=='Decision' else 's',
                  markersize=3.7,markerfacecolor=color if model=='Decision' else LIGHTGRAY,
                  markeredgecolor=color,markeredgewidth=.75,label=model)
    a[1].set(xlim=(.50,1.02),ylim=(.46,1.02),xlabel='Mean stated confidence',ylabel='Observed accuracy')
    legend(a[1],loc='upper left')

    q=data('11_single_risk_coverage').query("family=='Decision'")
    styles=['-','--','-.',':',(0,(4,1.5,1,1.5)),(0,(6,1.6))]
    for r,c,ls in zip(reps,repc,styles):
        g=q[q.rep==r]
        a[2].step(g.coverage,g.risk,where='post',color=c,lw=1.05,label=rlabels[r],ls=ls)
    a[2].set(xlim=(0,1.02),xlabel='Retained fraction',ylabel='Error rate')
    legend(a[2],loc='upper left',ncols=2,columnspacing=.7,handlelength=1.8)

    q=data('13_single_BERT_minus_decision_NLL').query("state=='Raw'").set_index('rep').loc[reps]
    a[3].axvline(0,color='#7C858E',ls='--',lw=.7,zorder=0)
    for row,estimate in enumerate(q.itertuples()):
        c=BLUE if estimate.low>0 else GRAY
        a[3].hlines(row,estimate.low,estimate.high,color=c,alpha=.31,lw=4,zorder=1)
        a[3].plot(estimate.value,row,'o',ms=4.6,mfc=c if estimate.low>0 else 'none',mec=c,mew=1.0,zorder=2)
        a[3].text(.555,row,f'{estimate.value:+.3f}',ha='right',va='center',color=c,fontsize=7.5)
    a[3].set_yticks(x,short)
    a[3].set_xticks([0,.1,.2,.3,.4])
    a[3].set(xlim=(-.035,.575),ylim=(5.65,-.65),xlabel='Raw NLL difference (BERT − decision)')
    return fig,a

def add_text_roc(parent):
    inset=small_inset(parent,[.235,.43,.53,.43])
    q=data('26_text_fusion_curves').query("curve=='ROC'")
    auc=table('Table_3_text_fusion').set_index('model')['auc']
    for name,label in [('Best single','CIF P1'),('Text fusion','Text LR')]:
        g=q[q.family==name]
        inset.plot(g.x,g.y,color=COLORS[name],lw=.95,ls='-' if name=='Text fusion' else '--',label=f'{label}  {auc.at[name]:.4f}')
    inset.set(xlim=(0,.18),ylim=(.76,1.01),xticks=[0,.08,.16],yticks=[.8,.9,1.0])
    inset.set_xlabel('False-positive rate',fontsize=7,labelpad=1)
    inset.set_ylabel('True-positive rate',fontsize=7,labelpad=1)
    inset.legend(loc='lower right',frameon=False,fontsize=7,handlelength=1.35,borderpad=.18,labelspacing=.22)

def fig3():
    fig,a=compact_grid(2,square_left=True)
    q=data('19_text_paired_corrections')
    for j,(outcome,c,face) in enumerate([('Corrected',BLUE,LIGHTBLUE),('New error',GRAY,LIGHTGRAY)]):
        g=q[q.outcome==outcome].sort_values('label')
        a[0].bar(np.arange(2)+(j-.5)*.37,g.n,.32,fc=face,ec=c,lw=.7,label=outcome)
    a[0].set_xticks([0,1],['Negative','Positive']); a[0].set_ylabel('Structures')
    a[0].set_ylim(0,q.n.max()*1.43); legend(a[0],loc='upper center',ncols=2,columnspacing=.72)
    confusion_inset(a[0],'Text fusion',[.60,.43,.35,.36])
    q=data('17_text_vote_histogram')
    for j,(state,c,light) in enumerate([('Negative',GRAY,LIGHTGRAY),('Positive',TEAL,'#C6E0D6')]):
        a[1].bar(q.votes+(j-.5)*.37,q[state],.32,fc=light,ec=c,lw=.75,label=state)
    a[1].set(xlabel='Positive votes among six representations',ylabel='Structures',ylim=(0,1070))
    legend(a[1],loc='upper center',ncols=2)
    add_text_roc(a[1])
    q=data('18_text_error_overlap').pivot(index='rep_a',columns='rep_b',values='jaccard').loc[reps,reps]
    palette=LinearSegmentedColormap.from_list('overlap',['#F2F6F8',BLUE])
    a[2].imshow(q.to_numpy(),cmap=palette,vmin=0,vmax=1,aspect='equal')
    a[2].set_xticks(range(6),short,rotation=34,ha='right',rotation_mode='anchor')
    a[2].set_yticks(range(6),short)
    for i in range(6):
        for j in range(6):
            z=q.iat[i,j]
            a[2].text(j,i,f'{z:.2f}',ha='center',va='center',color='white' if z>.67 else INK,fontsize=8)
    a[2].set(xlabel='Error-set Jaccard similarity')
    q=data('16_text_fusion_deltas')
    for j,(name,c) in enumerate([('Best single',GRAY),('Equal-weight mean',TEAL)]):
        g=q[q.base==name].set_index('metric').loc[['nll','auc','ap','f1']]
        error(a[3],np.arange(4)+(j-.5)*.23,g.value,g.low,g.high,c,name,True)
    a[3].set_yticks(range(4),['NLL','ROC AUC','AP','F1'])
    a[3].set_ylim(4.15,-.55); a[3].axvline(0,color='#A0A8B0',ls='--',lw=.7,zorder=0)
    a[3].set_xlabel('Improvement from text fusion')
    legend(a[3],loc='lower right')
    return fig,a

def confusion_inset(parent, model, bounds, *, show_heading=True):
    x,y,w,h=bounds
    rect=parent.get_position()
    parent_w=rect.width*parent.figure.get_figwidth()
    parent_h=rect.height*parent.figure.get_figheight()
    side=min(w*parent_w,h*parent_h)
    inset_w,inset_h=side/parent_w,side/parent_h
    inset=small_inset(parent,[x+(w-inset_w)/2,y+h-inset_h,inset_w,inset_h])
    z=table('Table_S10_main_confusion_matrices').set_index('model').loc[model]
    mat=np.array([[z.tn,z.fp],[z.fn,z.tp]],dtype=int)
    frac=mat/mat.sum(axis=1,keepdims=True)
    color=COLORS[model]
    cmap=LinearSegmentedColormap.from_list('cm_'+model,['#F1F5F7',color])
    inset.imshow(frac,cmap=cmap,vmin=0,vmax=1,aspect='equal')
    inset.set_xticks([0,1],['N','P'])
    inset.set_yticks([0,1],['N','P'])
    inset.set_xlabel('Pred.',fontsize=7,labelpad=.8)
    inset.set_ylabel('True',fontsize=7,labelpad=.8)
    for row in range(2):
        for col in range(2):
            inset.text(col,row,str(mat[row,col]),ha='center',va='center',
                       color='white' if frac[row,col]>.66 else INK,fontsize=7.2)
    if show_heading:
        parent.text(x+w/2,y+h+.022,model,transform=parent.transAxes,ha='center',va='bottom',fontsize=7.1)

def precision_plot(ax,models):
    q=data('23_second_level_precision_coverage')
    w=table('Table_5_frozen_screening').set_index('model')
    zoom=small_inset(ax,[.11,.10,.47,.45])
    dash={'Text fusion':'--','PU calibrated':'-.','Final fusion':'-'}
    for model in models:
        g=q[q.model==model]
        for target in [ax,zoom]:
            target.plot(g.coverage,g.precision,color=COLORS[model],lw=1.1,ls=dash[model],label=model)
            if w.at[model,'n']>0:
                target.plot(w.at[model,'coverage'],w.at[model,'precision'],'o',color=COLORS[model],ms=3.6)
    ax.set(xlabel='Candidate coverage',ylabel='Precision',xlim=(0,1.02),ylim=(.44,1.04))
    zoom.set(xlim=(.27,.49),ylim=(.955,1.0),xticks=[.3,.4],yticks=[.96,.98,1.0])
    ax.indicate_inset_zoom(zoom,edgecolor='#7F8992',lw=.55,alpha=.48)
    legend(ax,loc='upper right',fontsize=7.5)

def fig4_wide_grid():
    ps.apply_style(strict=True)
    plt.rcParams.update({'axes.grid':False,'svg.fonttype':'none','figure.facecolor':'none',
                         'axes.facecolor':'none','savefig.transparent':True,'savefig.bbox':None})
    width,height=23.60,13.75
    fig=plt.figure(figsize=(width/2.54,height/2.54))
    # The final column spans two grid cells to make the requested wider axes explicit.
    gs=fig.add_gridspec(2,6,left=2.03/width,right=22.55/width,
                       top=1-.57/height,bottom=1-12.80/height,
                       wspace=0,hspace=1.47/5.38,width_ratios=[5.38,1.79,5.38,1.79,3.09,3.09])
    axes=[fig.add_subplot(gs[r,slot]) for r in range(2) for slot in [0,2,slice(4,6)]]
    for ax in axes:
        box_frame(ax)
    return fig,axes

DELTA_CMAP = LinearSegmentedColormap.from_list(
    'DeltaTextPU', ['#BE6368', '#FFFFFF', '#5BA1C3'])

def text_pu_delta_panel(ax, q, *, n_grid=25, clim=(-.5, .5), min_count=2,
                        conflict_ref=1.0, s_min=3.0, s_ref=32.0,
                        single_size=2.5, cmap=DELTA_CMAP):
    """Fig. 4b: 25x25 grid; n>=2 bubbles encode mean conflict and mean Delta, n=1 gray dots."""
    x = q['Text fusion'].to_numpy(dtype=float)
    y = q['PU calibrated'].to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    delta = y - x
    n = x.size

    edges = np.linspace(0, 1, n_grid + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    counts, _, _ = np.histogram2d(x, y, bins=[edges, edges])
    sums, _, _ = np.histogram2d(x, y, bins=[edges, edges], weights=delta)
    abs_sums, _, _ = np.histogram2d(x, y, bins=[edges, edges], weights=np.abs(delta))
    valid = counts >= min_count
    cell_mean = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=valid)
    cell_conflict = np.divide(abs_sums, counts, out=np.full_like(abs_sums, np.nan), where=valid)

    grid_x, grid_y = np.meshgrid(centers, centers, indexing='ij')
    ii, jj = np.nonzero(valid)
    areas = s_min + (s_ref - s_min) * np.clip(cell_conflict[ii, jj] / conflict_ref, 0, None)
    bubbles = ax.scatter(grid_x[ii, jj], grid_y[ii, jj], s=areas,
                         c=cell_mean[ii, jj], cmap=cmap, norm=Normalize(*clim),
                         edgecolors='none', zorder=2)
    si, sj = np.nonzero(counts == 1)
    ax.scatter(grid_x[si, sj], grid_y[si, sj], s=single_size,
               c=LIGHTGRAY, edgecolors='none', zorder=1)

    ax.plot([0, 1], [0, 1], ls='--', lw=.7, color='#A0A8B0', zorder=3)
    ax.axvline(.5, color='#9AA2AA', ls=':', lw=.65, zorder=3)
    ax.axhline(.5, color='#9AA2AA', ls=':', lw=.65, zorder=3)

    disagree = np.mean((x >= .5) != (y >= .5))
    ax.text(.035, .965,
            f'N = {n:,}\nMean Delta = {delta.mean():+.4f}\n'
            f'Text-PU disagreement = {disagree:.1%}\n'
            f'Gray dot = 1 structure',
            transform=ax.transAxes, ha='left', va='top', fontsize=ps.FONT['annotation'],
            color=INK, linespacing=1.32, zorder=4)

    cax = ax.inset_axes([.60, .10, .33, .038])
    cb = ax.figure.colorbar(bubbles, cax=cax, orientation='horizontal',
                            ticks=[clim[0], 0, clim[1]])
    cb.ax.tick_params(labelsize=7, length=2, pad=1.2)
    cb.ax.set_title('Mean Delta', fontsize=ps.FONT['annotation'], pad=1.5)
    cb.outline.set_linewidth(.5)
    cb.outline.set_edgecolor('#8C949B')

    sizes = (0, .5, 1.0)
    handles = [ax.scatter([], [], s=0)] + [
        ax.scatter([], [], s=s_min + (s_ref - s_min) * v / conflict_ref,
                   facecolors='none', edgecolors='#626B75', linewidths=.6)
        for v in sizes]
    labels = ['Mean conflict'] + [f'{v:.2f}' for v in sizes]
    ax.legend(handles, labels, frameon=False, fontsize=7,
              loc='lower center', bbox_to_anchor=(.50, 1.006),
              ncol=4, handletextpad=.25, columnspacing=.35,
              handlelength=.7, borderpad=0)

def text_pu_waterfall_panel(ax, q, *, n_grid=25, layer_gap=1.0, relief=0.78,
                            bandwidth=2.2, cmap=DELTA_CMAP):
    """Fig. 4b copy only: per-class 3-D density waterfall over (Text, PU)."""
    from scipy.ndimage import gaussian_filter
    from matplotlib.colors import to_rgb
    x = q['Text fusion'].to_numpy(dtype=float)
    y = q['PU calibrated'].to_numpy(dtype=float)
    labels = q['label'].to_numpy(dtype=int)

    edges = np.linspace(0, 1, n_grid + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    xx, yy = np.meshgrid(centers, centers)
    densities = {}
    dense_ref = 0.0
    for k in (0, 1):
        g = q[q.label == k]
        h, _, _ = np.histogram2d(g['Text fusion'].to_numpy(float),
                                 g['PU calibrated'].to_numpy(float), bins=[edges, edges])
        d = gaussian_filter(h, sigma=bandwidth, mode='constant')
        densities[k] = d
        dense_ref = max(dense_ref, float(d.max()))
    dense_ref = dense_ref or 1.0

    for k, base, color in [(0, 0., GRAY), (1, layer_gap, TEAL)]:
        ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], np.full(5, base),
                color='#D8DCDE', linewidth=.55, zorder=1)
        d = densities[k]
        zz = base + relief * d / dense_ref
        face = (d[:-1, :-1] + d[:-1, 1:] + d[1:, :-1] + d[1:, 1:]) / 4
        ratio = np.clip(face / dense_ref, 0, 1)
        rgb = np.array(to_rgb(color))
        light = 1 - (1 - rgb) * (.12 + .88 * np.sqrt(ratio)[..., None])
        alpha = .82 * np.power(ratio, .85)
        faces = np.dstack([light, np.where(face > 0, alpha, 0)])
        ax.plot_surface(xx, yy, zz, facecolors=faces, linewidth=0,
                        antialiased=True, shade=False, zorder=2)
        for fun in (ax.plot,):
            fun([0, 1], [0, 1], np.full(2, base + .012),
                ls='--', lw=.6, color='#A0A8B0', zorder=3)
        ax.plot([.5, .5], [0, 1], np.full(2, base + .012),
                ls=':', lw=.6, color='#9AA2AA', zorder=3)
        ax.plot([0, 1], [.5, .5], np.full(2, base + .012),
                ls=':', lw=.6, color='#9AA2AA', zorder=3)

    ax.set(xlim=(0, 1), ylim=(0, 1), zlim=(-.04, layer_gap + relief + .06))
    ax.set(xticks=[0, .5, 1], yticks=[0, .5, 1], zticks=[0, layer_gap])
    ax.set_zticklabels(['Negative', 'Positive'])
    ax.set_xlabel('Text fusion probability', labelpad=-2, fontsize=7)
    ax.set_ylabel('Calibrated PU probability', labelpad=-3, fontsize=7)
    ax.set_zlabel('')
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor('#C5CBD0')
        axis.set_tick_params(pad=0, labelsize=7)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
    ax.set_box_aspect((1, 1, 1.15), zoom=.92)
    ax.view_init(elev=24, azim=-62)
    ax.grid(False)

    delta = y - x
    disagree = np.mean((x >= .5) != (y >= .5))
    ax.text2D(.035, .91,
              f'N = {len(x):,}\nMean Delta = {delta.mean():+.4f}\n'
              f'Text-PU disagreement = {disagree:.1%}',
              transform=ax.transAxes, fontsize=ps.FONT['annotation'],
              color=INK, linespacing=1.3, ha='left', va='top')

def fig4_waterfall():
    """Fig. 4 copy: same panels as the wide bar-e layout but b is a 3-D density waterfall."""
    fig, a = fig4_wide_grid()
    q = data('22_second_level_roc_pr').query("curve=='ROC' and family=='PU calibrated'")
    auc = table('Table_4_second_level').set_index('model').at['PU calibrated', 'auc']
    diag(a[0])
    a[0].plot(q.x, q.y, color=TEAL, lw=2.25)
    a[0].set(xlim=(0, 1.015), ylim=(0, 1.025), xlabel='False-positive rate', ylabel='True-positive rate')
    a[0].text(.71, .59, f'ROC AUC = {auc:.4f}', transform=a[0].transAxes,
              color='black', fontsize=7.1, ha='center', va='bottom',
              bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': .5})
    confusion_inset(a[0], 'PU calibrated', [.49, .14, .44, .37])

    bounds = a[1].get_position().bounds
    a[1].remove()
    a[1] = fig.add_axes(bounds, projection='3d', proj_type='ortho', computed_zorder=False)
    box_frame_3d(a[1])
    text_pu_waterfall_panel(a[1], data('15_evaluation_predictions').query("set=='test'"))
    legend(a[1], handles=[Patch(facecolor=GRAY, edgecolor=GRAY, label='Negative'),
                          Patch(facecolor=TEAL, edgecolor=TEAL, label='Positive')],
           loc='lower center', bbox_to_anchor=(.50, 1.006), ncols=2, columnspacing=.86)

    q = data('24_second_level_paired_agreement')
    a[2].barh(q.group, q.n, color=LIGHTGRAY, height=.54, label='All structures')
    a[2].barh(q.group, q.final_correct, color=ORANGE, height=.54, label='Final fusion correct')
    a[2].set(xlabel='Structures', yticks=np.arange(4), xlim=(0, 2575))
    a[2].set_yticklabels(q.group)
    a[2].invert_yaxis()
    legend(a[2], loc='lower center', bbox_to_anchor=(.75, .59), ncols=1,
           fontsize=7.2, labelspacing=.18, columnspacing=.25,
           handlelength=1.0, handletextpad=.3, borderpad=.12)
    confusion_inset(a[2], 'Final fusion', [.55, .14, .40, .37])

    q = table('Table_4_second_level').set_index('model')
    names = ['Text fusion', 'PU calibrated', 'Final fusion', 'Text-only refit']
    for j, n in enumerate(names):
        g = q.loc[n]
        error(a[3], np.array([j]), np.array([g.nll]), np.array([g.nll_low]),
              np.array([g.nll_high]), COLORS[n])
    model_ticks(a[3], names)
    a[3].set_ylabel('Test negative log-likelihood')

    centers = np.arange(3)
    offsets = np.array([-.24, 0, .24])
    baseline = .91
    metrics = ['auc', 'ap', 'f1']
    for j, n in enumerate(names[:3]):
        g = q.loc[n]
        values = np.array([g[k] for k in metrics], dtype=float)
        lows = np.array([g[k + '_low'] for k in metrics], dtype=float)
        highs = np.array([g[k + '_high'] for k in metrics], dtype=float)
        xpos = centers + offsets[j]
        a[4].bar(xpos, values - baseline, bottom=baseline, width=.215,
                 color=COLORS[n], edgecolor=COLORS[n], linewidth=.55, label=n, zorder=2)
        a[4].errorbar(xpos, values, yerr=np.vstack((values - lows, highs - values)),
                      fmt='none', ecolor=COLORS[n], elinewidth=.75, capsize=1.8, zorder=3)
    a[4].set_ylim(.91, 1.008)
    legend(a[4], loc='lower center', bbox_to_anchor=(.5, 1.015), ncols=3,
           fontsize=5.8, columnspacing=.35, labelspacing=.18, handlelength=.9,
           handletextpad=.22, borderpad=.12)
    a[4].set_xticks(range(3), ['ROC AUC', 'AP', 'F1'])
    a[4].set_ylabel('Test performance')
    precision_plot(a[5], names[:3])
    return fig, a

def fig4(wide=False, bar_e=False):
    fig,a=fig4_wide_grid() if wide else compact_grid(3,square_left=True)
    q=data('22_second_level_roc_pr').query("curve=='ROC' and family=='PU calibrated'")
    auc=table('Table_4_second_level').set_index('model').at['PU calibrated','auc']
    diag(a[0])
    a[0].plot(q.x,q.y,color=TEAL,lw=2.25 if wide else 1.6)
    a[0].set(xlim=(0,1.015),ylim=(0,1.025),xlabel='False-positive rate',ylabel='True-positive rate')
    a[0].text(.71,.59,f'ROC AUC = {auc:.4f}',transform=a[0].transAxes,
              color='black',fontsize=7.1,ha='center',va='bottom',
              bbox={'facecolor':'white','edgecolor':'none','pad':.5})
    confusion_inset(a[0],'PU calibrated',[.49,.14,.44,.37])

    q=data('15_evaluation_predictions').query("set=='test'")
    a[1].set(xlim=(0,1),ylim=(0,1),aspect='equal',adjustable='box')
    text_pu_delta_panel(a[1],q)
    a[1].set(xlabel='Text fusion probability',ylabel='Calibrated PU probability')

    q=data('24_second_level_paired_agreement')
    a[2].barh(q.group,q.n,color=LIGHTGRAY,height=.54,label='All structures')
    a[2].barh(q.group,q.final_correct,color=ORANGE,height=.54,label='Final fusion correct')
    a[2].set(xlabel='Structures',yticks=np.arange(4),xlim=(0,2575))
    a[2].set_yticklabels(q.group)
    a[2].invert_yaxis()
    legend(a[2],loc='lower center',bbox_to_anchor=(.75,.59),ncols=1,
           fontsize=7.2,labelspacing=.18,columnspacing=.25,
           handlelength=1.0,handletextpad=.3,borderpad=.12)
    confusion_inset(a[2],'Final fusion',[.55,.14,.40,.37])

    q=table('Table_4_second_level').set_index('model')
    names=['Text fusion','PU calibrated','Final fusion','Text-only refit']
    for j,n in enumerate(names):
        g=q.loc[n]
        error(a[3],np.array([j]),np.array([g.nll]),np.array([g.nll_low]),np.array([g.nll_high]),COLORS[n])
    model_ticks(a[3],names); a[3].set_ylabel('Test negative log-likelihood')
    metrics=['auc','ap','f1']
    if bar_e:
        centers=np.arange(3)
        offsets=np.array([-.24,0,.24])
        baseline=.91
        for j,n in enumerate(names[:3]):
            g=q.loc[n]
            values=np.array([g[k] for k in metrics],dtype=float)
            lows=np.array([g[k+'_low'] for k in metrics],dtype=float)
            highs=np.array([g[k+'_high'] for k in metrics],dtype=float)
            xpos=centers+offsets[j]
            a[4].bar(xpos,values-baseline,bottom=baseline,width=.215,
                     color=COLORS[n],edgecolor=COLORS[n],linewidth=.55,label=n,zorder=2)
            a[4].errorbar(xpos,values,yerr=np.vstack((values-lows,highs-values)),
                          fmt='none',ecolor=COLORS[n],elinewidth=.75,capsize=1.8,zorder=3)
        for i,k in enumerate(metrics):
            best=max(names[:3],key=lambda n:q.loc[n,k])
            j=names[:3].index(best)
            a[4].plot(centers[i]+offsets[j],q.loc[best,k+'_high']+.0012,
                      marker='*',ms=8,mfc=INK,mec=INK,ls='none',zorder=4)
        a[4].set_ylim(.91,1.008)
        legend(a[4],loc='lower center',bbox_to_anchor=(.5,1.015),ncols=3,
               fontsize=5.8,columnspacing=.35,labelspacing=.18,handlelength=.9,
               handletextpad=.22,borderpad=.12)
    else:
        for j,n in enumerate(names[:3]):
            g=q.loc[n]
            error(a[4],np.arange(3)+(j-1)*.21,np.array([g[k] for k in metrics]),
                  np.array([g[k+'_low'] for k in metrics]),np.array([g[k+'_high'] for k in metrics]),COLORS[n],n)
        a[4].set_ylim(float(q.f1_low.min()-.013),1.001)
        legend(a[4],loc='lower left')
    a[4].set_xticks(range(3),['ROC AUC','AP','F1']); a[4].set_ylabel('Test performance')
    precision_plot(a[5],names[:3])
    return fig,a

def si1():
    fig,a=grid(1)
    q=data('05_elements')
    m=q.groupby('element').n.sum().nlargest(10).index
    for k,name,c in [(0,'Negative',GRAY),(1,'Positive',TEAL)]:
        g=q[q.label==k].set_index('element').reindex(m,fill_value=0)
        a[0].plot(m,g.frequency,'o-',color=c,ms=3,lw=1,label=name)
    a[0].set(xlabel='Ten most frequent elements',ylabel='Within-class frequency')
    legend(a[0],loc='upper right')
    q=data('04_spacegroups')
    for k,name,c in [(0,'Negative',GRAY),(1,'Positive',TEAL)]:
        g=q[q.label==k]
        a[1].plot(g.spacegroup,g.frequency,color=c,lw=.85,label=name)
    a[1].set(xlabel='Space-group number',ylabel='Within-class frequency',xlim=(1,230))
    legend(a[1],loc='upper left')
    return fig,a

def si2():
    fig,a=grid(1)
    q=data('06_representation_availability')
    for j,(split,c) in enumerate([('train',GRAY),('val',TEAL),('test',BLUE)]):
        g=q[q.set==split].set_index('rep').loc[reps]
        for k,name in enumerate(['median_chars','missing']):
            a[k].plot(np.arange(6)+(j-1)*.12,g[name],'o',ms=4,color=c,label=split.capitalize())
    for ax in a: rep_ticks(ax)
    a[0].set_ylabel('Median representation length (characters)')
    a[0].set_yscale('log')
    a[0].set_yticks([10,100,1000,10000],['10','100','1,000','10,000'])
    a[1].set_ylabel('Unavailable representations')
    legend(a[1],loc='upper left')
    return fig,a

def si_curves(kind):
    fig,a=grid()
    q=data('12_single_roc_pr').query('curve==@kind')
    for ax,r in zip(a,reps):
        for f in ['Decision','BERT']:
            g=q[(q.rep==r)&(q.family==f)]
            ax.plot(g.x,g.y,color=COLORS[f],lw=1,label=f)
        ax.set(xlabel='False-positive rate' if kind=='ROC' else 'Recall',
               ylabel=('True-positive rate' if kind=='ROC' else 'Precision')+'\n'+rlabels[r])
        legend(ax,loc='lower right' if kind=='ROC' else 'lower left')
    return fig,a

def si5():
    fig,a=grid()
    q=data('10_single_reliability_by_rep')
    for ax,r in zip(a,reps):
        for f in ['Decision','BERT']:
            g=q[(q.rep==r)&(q.family==f)]
            ax.plot(g.stated,g.observed,'o-',color=COLORS[f],ms=3,lw=1,label=f)
        diag(ax,.5,1)
        ax.set(xlabel='Mean stated confidence',ylabel='Observed accuracy\n'+rlabels[r],xlim=(.5,1.02),ylim=(.44,1.02))
    legend(a[0],loc='upper left')
    return fig,a

def si6():
    fig,a=grid(2)
    for axial,filename,names in [(a[:2],'26_text_fusion_curves',['Best single','Text fusion','Equal-weight mean','BERT fusion']),
                                (a[2:],'22_second_level_roc_pr',['Text fusion','PU calibrated','Final fusion'])]:
        q=data(filename)
        for ax,kind in zip(axial,['ROC','PR']):
            for n in names:
                g=q[(q.family==n)&(q.curve==kind)]
                ax.plot(g.x,g.y,color=COLORS[n],lw=.9,ls='--' if n=='BERT fusion' else '-',label=n)
            ax.set(xlabel='False-positive rate' if kind=='ROC' else 'Recall',
                   ylabel='True-positive rate' if kind=='ROC' else 'Precision')
            legend(ax,loc='lower right' if kind=='ROC' else 'lower left')
    return fig,a

def si7():
    fig,a=grid(2)
    q=data('21_second_level_reliability')
    for ax,names in [(a[0],['PU raw','PU calibrated']),(a[1],['Text fusion','PU calibrated','Final fusion','Text-only refit'])]:
        for n in names:
            g=q[q.model==n]
            ax.plot(g.stated,g.observed,'o-',ms=3,lw=.85,color=COLORS[n],label=n)
        diag(ax); ax.set(xlabel='Mean positive-class probability',ylabel='Observed positive fraction')
        legend(ax,loc='upper left')
    b=table('Table_S4_PU_30_bag_metrics')
    a[2].plot(b.bag,b.auc,color=GRAY,marker='o',ms=2.6,lw=.65)
    a[2].set(xlabel='Original PU bag index',ylabel='ROC AUC')
    q=data('25_pu_score_distribution').query("model=='PU calibrated'")
    for k,label,c in [(0,'Negative',GRAY),(1,'Positive',TEAL)]:
        g=q[q.label==k]
        a[3].stairs(g.fraction,np.r_[g.lo,g.hi.iloc[-1]],color=c,lw=1.25,label=label)
    a[3].set(xlabel='Calibrated PU probability',ylabel='Within-class fraction',xlim=(0,1))
    legend(a[3],loc='upper center',ncols=2)
    return fig,a

def si8():
    fig,a=grid(2)
    q=data('23_second_level_precision_coverage')
    w=table('Table_5_frozen_screening').set_index('model')
    names=['Text fusion','PU calibrated','Final fusion']
    for ax,x,y in [(a[0],'threshold','coverage'),(a[1],'threshold','precision'),(a[2],'threshold','recall')]:
        for n in names:
            g=q[q.model==n]; ax.plot(g[x],g[y],color=COLORS[n],lw=1,label=n)
            if w.at[n,'n']>0:
                ax.plot(w.at[n,x],w.at[n,y],'o',color=COLORS[n],ms=3.5)
        ax.set(xlabel='Candidate selection threshold',ylabel=y.capitalize(),xlim=(0,1.02))
    legend(a[0],loc='lower left')
    tab=table('Table_S6_source_stratification')
    for j,n in enumerate(names):
        g=tab[tab.model==n].set_index('negative_source').loc[['Ehull_5500','CSPD','phonon_structures']]
        a[3].plot(np.arange(3)+(j-1)*.16,g.auc,'o',color=COLORS[n],ms=4,label=n)
    a[3].set_xticks(range(3),['Ehull 5500','CSPD','Phonon']); a[3].set_ylabel('Source-stratified ROC AUC')
    return fig,a

def si9():
    fig,a=grid(2)
    q=pd.concat([table('Table_3_text_fusion').query("model in ['Best single','Equal-weight mean']"),
                 table('Table_4_second_level'),table('Table_S9_PU_reference')]).set_index('model')
    for ax,n in zip(a,['Best single','Equal-weight mean','PU raw','Text-only refit']):
        z=q.loc[n]
        mat=np.array([[z.tn,z.fp],[z.fn,z.tp]],dtype=int)
        fill=mat/mat.sum(axis=1,keepdims=True)
        cmap=LinearSegmentedColormap.from_list('cm_'+n,['#F5F8FA',COLORS[n]])
        ax.imshow(fill,cmap=cmap,vmin=0,vmax=1,aspect='auto')
        ax.set_xticks([0,1],['Negative','Positive'])
        ax.set_yticks([0,1],['Negative','Positive'])
        ax.set(xlabel='Predicted class',ylabel='Actual class\n'+n)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if fill[i,j]>.7 else INK,fontsize=9)
    return fig,a

def si10():
    fig,a=grid(1)
    s=table('Table_S8_BERT_comparison')
    for j,f in enumerate(['Decision','BERT']):
        q=s[s.family==f].set_index('rep').loc[reps]
        x=np.arange(6)+(j-.5)*.35
        c=COLORS[f]
        light=LIGHTBLUE if f=='Decision' else LIGHTGRAY
        a[0].bar(x,q.wrong_low,.30,fc=light,ec=c,lw=.6,label=f+' <0.99')
        a[0].bar(x,q.wrong_high,.30,bottom=q.wrong_low,fc=c,ec=c,lw=.6,label=f+' ≥0.99')
    rep_ticks(a[0]); a[0].set(ylabel='Incorrect predictions',ylim=(0,510))
    legend(a[0],loc='upper right',ncols=2,columnspacing=.7,handlelength=.85)
    q=data('13_single_BERT_minus_decision_NLL').query("state=='Calibrated'").set_index('rep').loc[reps]
    error(a[1],np.arange(6),q.value,q.low,q.high,GRAY,horizontal=True)
    a[1].set_yticks(range(6),short)
    a[1].set(xlabel='Calibrated NLL difference (BERT − decision)',xlim=(-.09,.045),ylim=(5.65,-.65))
    a[1].axvline(0,color='#A0A8B0',ls='--',lw=.7,zorder=0)
    return fig,a

BUILDERS={'Fig2_single_models':fig2,'Fig3_text_fusion':fig3,'Fig4_text_PU_fusion':fig4,
          'Fig4_text_PU_fusion_bar_e':lambda:fig4(bar_e=True),
          'Fig4_text_PU_fusion_2rows_3cols_bar_e':lambda:fig4(wide=True,bar_e=True),
          'Fig4_text_PU_fusion_2rows_3cols':lambda:fig4(wide=True),
          'Fig4_text_PU_fusion_2rows_3cols_bar_e_copy':fig4_waterfall,
          'FigS1_structure_distributions':si1,'FigS2_representation_availability':si2,
          'FigS3_single_model_ROC':lambda:si_curves('ROC'),'FigS4_single_model_PR':lambda:si_curves('PR'),
          'FigS5_single_model_reliability':si5,'FigS6_fusion_ROC_PR':si6,
          'FigS7_PU_calibration_and_bags':si7,'FigS8_thresholds_and_sources':si8,
          'FigS9_confusion_matrices':si9,'FigS10_single_model_diagnostics':si10}

def render(name,destination=None,audit=False):
    folder=Path(destination) if destination else ROOT/('SI' if name.startswith('FigS') else 'figures')
    fig,axes=BUILDERS[name]()
    labels=list('abcdefgh')[:len(axes)]
    # Fixed letter anchors preserve cross-panel coordinates even when tick labels differ.
    for ax,label in zip(axes,labels):
        bbox=ax.get_position()
        if name.startswith(('Fig3','Fig4')):
            width_cm,height_cm=fig.get_size_inches()*2.54
            x,y=bbox.x0-1.53/width_cm,bbox.y1+.12/height_cm
        else:
            x,y=max(.017,bbox.x0-.089),bbox.y1+.013
        fig.text(x,y,label,fontweight='bold',fontsize=10,va='bottom')
    for kind in ['svg','png','ipynb']:
        (folder/kind).mkdir(parents=True,exist_ok=True)
    if audit:
        audit_folder=ROOT/'qa'
        audit_folder.mkdir(exist_ok=True)
        columns=3 if '_2rows_3cols' in name else 2
        groups=[labels[i:i+columns] for i in range(0,len(labels),columns)]
        ps.check_alignment(fig,axes=axes,panel_ids=labels,row_groups=groups,
                           column_groups=[labels[i::columns] for i in range(columns) if len(labels[i::columns])>1],
                           json_out=audit_folder/(name+'_alignment.json'))
        with tempfile.TemporaryDirectory() as temp:
            pdf=Path(temp)/(name+'.pdf')
            fig.savefig(pdf,transparent=True)
            try:
                results=ps.audit_exported(pdf,min_pt=7,overlay=False,quiet=True)
                import json
                (audit_folder/(name+'_pdf_audit.json')).write_text(json.dumps(results,default=str,indent=2),encoding='utf-8')
            except Exception as exc:
                warnings.warn(f'{name}: PDF audit could not run: {exc}')
    fig.savefig(folder/'svg'/(name+'.svg'),transparent=True)
    fig.savefig(folder/'png'/(name+'.png'),dpi=400,transparent=False,facecolor='white')
    plt.close(fig)
    return folder/'png'/(name+'.png')

def notebook(name):
    folder=ROOT/('SI' if name.startswith('FigS') else 'figures')
    nb=nbformat.v4.new_notebook()
    nb.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
    nb.cells=[
        nbformat.v4.new_markdown_cell(f'# {name}\nRun from this notebook directory or the manuscript root. The plot reads the frozen manuscript CSV tables.'),
        nbformat.v4.new_code_cell('from pathlib import Path\nimport sys\nfrom IPython.display import display, Image\n'
            "here = Path.cwd().resolve()\nroot = next(p for p in [here, *here.parents] if (p / 'draw_figures.py').is_file())\n"
            f"sys.path.insert(0, str(root))\nfrom draw_figures import render\noutput = render({name!r})\n"
            "display(Image(filename=str(output), width=850))")]
    nbformat.write(nb,folder/'ipynb'/(name+'.ipynb'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--audit',action='store_true')
    p.add_argument('name',nargs='*',metavar='FIGURE')
    opts=p.parse_args()
    for name in opts.name or BUILDERS:
        print(render(name,audit=opts.audit),flush=True)
        notebook(name)

