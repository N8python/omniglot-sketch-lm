"""Paper figure: Omniglot one-shot error against the number of position orders K the scores are averaged over.

Read from a one-shot result of eval_omniglot.py (ensemble_error_by_draws: each log-probability is its mean over the first K
draws, then the rule is applied). The points are nested, the first K of the same draws, not separate runs. One trial is
100/trials percent. Colours are the Okabe-Ito blue, orange and green; the rules also differ in marker.
--bpl 3.3 adds a dashed line at the error Lake et al. (2015) report for BPL on the same trials.

  python figure_orders.py ~/omniglotProject/data/heldout/lm_eval/sketch50m_10b_sft_pairs/oneshot_matched_256draws.json --out ~/omniglotProject/sheets/figure_orders.png"""
import argparse,json
from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

RULES=(('two_way','Two-way score','#0072B2','o',1.7),('forward','Forward only, log P(Q | R)','#E69F00','s',1.1),('reverse','Reverse only, log P(R | Q) − log P(R)','#009E73','^',1.1))
def main():
    p=argparse.ArgumentParser();p.add_argument('result',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--rules',nargs='+',default=[r[0] for r in RULES],choices=[r[0] for r in RULES]);p.add_argument('--ylim',type=float,nargs=2,default=[0,20]);p.add_argument('--dpi',type=int,default=300);p.add_argument('--bpl',type=float,default=None,help='draw a dashed line at this error (%), labelled BPL, e.g. 3.3');a=p.parse_args()
    r=json.loads(a.result.read_text())['oneshot'];n=r['trials'];plt.rcParams.update({'font.size':8,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6});fig,ax=plt.subplots(figsize=(5.5,3.3))
    for key,label,c,m,lw in RULES:
        if key not in a.rules:continue
        e=r[key]['ensemble_error_by_draws'];ks=sorted(int(k) for k in e);y=[100*e[str(k)] for k in ks];ax.plot(ks,y,color=c,lw=lw,marker=m,ms=4.5,mec='white',mew=.7,label=label,zorder=3 if key=='two_way' else 2,clip_on=False)
        print(key,dict(zip(ks,y)))
        if key=='two_way':ax.annotate(f'{y[-1]:.1f}%',(ks[-1],y[-1]),xytext=(0,-11),textcoords='offset points',ha='center',fontsize=8,color='#222222')
    ax.set_xscale('log',base=2);ax.set_xticks(ks);ax.set_xticklabels([str(k) for k in ks]);ax.minorticks_off();ax.set_xlim(ks[0]/1.15,ks[-1]*1.15);ax.set_ylim(*a.ylim);ax.set_yticks(range(int(a.ylim[0]),int(a.ylim[1])+1,5));ax.set_xlabel('Number of position orders averaged, $K$');ax.set_ylabel(f'One-shot error (%, {n} trials)')
    if a.bpl is not None:ax.axhline(a.bpl,color='#555555',lw=.9,ls=(0,(4,3)),zorder=1);ax.text(ks[0],a.bpl-.35,f'BPL, {a.bpl:g}%',fontsize=8,color='#222222',ha='left',va='top')
    ax.grid(True,axis='y',color='#e6e6e6',lw=.5);ax.set_axisbelow(True)
    for s in ('top','right'):ax.spines[s].set_visible(False)
    if len(a.rules)>1:ax.legend(frameon=False,loc='upper right',fontsize=8)
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=a.dpi,bbox_inches='tight',pad_inches=.03,facecolor='white');print('saved',a.out,'trials',n,'draws',r['draws'])
if __name__=='__main__':main()
