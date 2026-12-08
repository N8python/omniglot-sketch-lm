"""Paper figure: pretraining loss of the language model against tokens seen, from the trainer's log.

Training loss is one step's loss over both ranks, logged every 50 steps, drawn as a running mean over --smooth records
(--raw adds every logged value). Only training is drawn by default: the run is one pass, so every training batch is unseen data.
--validation adds the trainer's mixed validation loss (every 2,500 steps) and --kinds its three document kinds; note that the
validation documents hold far fewer kanji than the training ones, so the two are not the same mix. All in nats per code token.

  python figure_loss.py ~/omniglotProject/spark-gpt/logs/sketch50m_10b_r0.log --out ~/omniglotProject/sheets/figure_pretraining_loss.png"""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('log',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--smooth',type=int,default=20);p.add_argument('--ylim',type=float,nargs=2,default=[3.3,4.5]);p.add_argument('--dpi',type=int,default=300);p.add_argument('--raw',action='store_true',help='also draw every logged training loss');p.add_argument('--validation',action='store_true',help='also draw the mixed validation loss');p.add_argument('--kinds',action='store_true',help='also draw validation by document kind (implies --validation)');a=p.parse_args();a.validation|=a.kinds
    tr=[];va=[]
    for l in a.log.read_text().splitlines():
        if not l.startswith('{"'):continue
        try:d=json.loads(l)
        except ValueError:continue
        if d.get('event')=='validation':va.append(d)
        elif 'loss' in d and 'step' in d and 'event' not in d:tr.append(d)
    step=np.array([d['step'] for d in tr]);tok=np.array([d['global_total_tokens'] for d in tr])/1e9;loss=np.array([d['loss'] for d in tr]);assert (np.diff(step)>0).all() and len(va)>1
    k=a.smooth;sm=np.convolve(loss,np.ones(k)/k,'valid');st=np.convolve(tok,np.ones(k)/k,'valid');vt=np.interp([d['step'] for d in va],step,tok);V=lambda n:np.array([d[n] for d in va])
    plt.rcParams.update({'font.size':8,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6});fig,ax=plt.subplots(figsize=(5.5,3.3))
    if a.raw:ax.plot(tok,loss,color='#0072B2',alpha=.3,lw=.5,zorder=1)
    ax.plot(st,sm,color='#0072B2',lw=1.2,label=f'Training (running mean of {k*int(step[2]-step[1]):,} steps)',zorder=2)
    for n,c,t in (('val_loss_random','#56B4E9','random documents'),('val_loss_classes_cross','#009E73','cross-source class documents'),('val_loss_classes','#D55E00','single-source class documents'))*a.kinds:ax.plot(vt,V(n),color=c,lw=.9,label=f'Validation, {t} ({V(n)[-1]:.3f})',zorder=3)
    if a.validation:ax.plot(vt,V('val_loss_mixed'),color='black',lw=1.3,marker='o',ms=2.2,label='Validation'+f", mixed ({V('val_loss_mixed')[-1]:.3f})"*a.kinds,zorder=4)
    ax.set_xlim(0,tok[-1]);ax.set_ylim(*a.ylim);ax.set_xlabel('Tokens seen (billions)');ax.set_ylabel(('Loss' if a.validation else 'Training loss')+' (nats per code token)');ax.grid(True,color='#e6e6e6',lw=.5);ax.set_axisbelow(True)
    for s in ('top','right'):ax.spines[s].set_visible(False)
    h,l=ax.get_legend_handles_labels();o=[0,4,1,2,3] if a.kinds else [0,1]
    if a.validation:ax.legend([h[i] for i in o],[l[i] for i in o],frameon=False,loc='upper right',fontsize=8,title='Final value in parentheses' if a.kinds else None,title_fontsize=7,alignment='left')
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=a.dpi,bbox_inches='tight',pad_inches=.03,facecolor='white');print('saved',a.out,len(tr),'training records',len(va),'validations; first training loss',loss[0],'last smoothed',sm[-1],'tokens',tok[-1])
if __name__=='__main__':main()
