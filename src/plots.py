"""Plots are regenerated from CSV outputs; no scores are hardcoded."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import numpy as np
from .data import OUT,LABELS

def draw():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    cmap=LinearSegmentedColormap.from_list('blue',['#f6f9fb','#87c8d2','#063e60'])
    c=pd.read_csv(OUT/'confusion.csv')
    for task,labs in LABELS.items():
        fig,axes=plt.subplots(1,4,figsize=(10.5,3.2),layout='constrained')
        for ax,method in zip(axes,['NB','LR','P1','LEM']):
            rows=c[(c.task==task)&(c.method==method)]
            counts=rows.pivot_table(index='actual',columns='predicted',values='n',aggfunc='sum').loc[labs,labs].to_numpy()
            mat=100*counts/counts.sum(axis=1,keepdims=True)
            ax.imshow(mat,cmap=cmap,vmin=0,vmax=100)
            ax.set_xticks(range(len(labs)),labs,rotation=48,ha='right',rotation_mode='anchor')
            ax.set_yticks(range(len(labs)),labs if ax==axes[0] else [])
            ax.tick_params(length=0)
            for (i,j),value in np.ndenumerate(mat):
                ax.text(j,i,f'{value:.0f}%' if task=='Emotion' else f'{value:.1f}%',ha='center',va='center',
                        color='white' if value>=65 else '#102a40',fontsize=10,weight='bold' if i==j else 'normal')
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(method,fontweight='bold',fontsize=11)
        fig.supxlabel('Prediksi')
        fig.supylabel('Aktual')
        fig.savefig(OUT/f'cm_{task}.pdf',bbox_inches='tight',pad_inches=.02)
        fig.savefig(OUT/f'cm_{task}.png',dpi=185,bbox_inches='tight',pad_inches=.02)
        plt.close(fig)
    dist=pd.read_csv(OUT/'distribution.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,3),layout='constrained')
    for task,ax,title in zip(LABELS,axes,['Emosi','Sentimen']):
        v=dist[(dist.subset=='clean')&(dist.task==task)].sort_values('n',ascending=True)
        bars=ax.barh(v.label,v.n,color='#126778',height=.6)
        ax.bar_label(bars,labels=[f'{a:,} ({b:.1f}%)' for a,b in zip(v.n,v.pct)],padding=4)
        ax.set_xlim(0,v.n.max()*1.52)
        ax.set_title(title,loc='left',fontweight='bold')
        ax.set_xlabel('Jumlah ulasan')
        ax.spines[['left','bottom']].set_color('#b3cad0')
        ax.tick_params(length=0)
    fig.savefig(OUT/'distribution.png',dpi=180,bbox_inches='tight')
    plt.close(fig)
    boot=pd.read_csv(OUT/'paired_bootstrap.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,2.7),layout='constrained')
    for ax,task,title in zip(axes,LABELS,['Emosi','Sentimen']):
        a=boot[boot.task==task]
        pos=list(range(len(a)-1,-1,-1))
        ax.axvline(0,color='#516573',linestyle='--',lw=1)
        ax.errorbar(a.delta*100,pos,xerr=[(a.delta-a.low95)*100,(a.high95-a.delta)*100],
                    fmt='o',color='#126778',capsize=4,lw=1.7)
        ax.set_yticks(pos,a.left+' − '+a.right)
        ax.set_title(title,loc='left',fontweight='bold')
        ax.set_ylim(-.6,len(a)-.4)
        ax.set_xlabel('Selisih macro-F1 (poin persentase)')
    fig.savefig(OUT/'delta.png',dpi=180,bbox_inches='tight')
    plt.close(fig)
