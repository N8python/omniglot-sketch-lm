"""Does a longer context help? Loss of a real character of a script, not shown to the model, after k other characters of it.

A trial is one Omniglot EVALUATION alphabet (never trained on), one target character and a random sequence of its other
characters, one drawing of each, every image in its own random position order. For every k of --context the stream is BOS,
the first k characters of that sequence, then the target; the target's 64 codes are scored (nats per code, as in training).
The contexts are nested and the target, its drawing and all orders are the same for every k, so the differences between
context lengths are paired. An alphabet takes part at k only if it has more than k characters (Angelic has 20, so it is out
at k = 20); every difference from --reference is over the trials scored at both lengths, and its standard error is over the
alphabets' mean differences. This is the plain model's likelihood, without the guidance used when generating.

  python eval_context_length.py ~/omniglotProject/spark-gpt/checkpoints/sketch50m_10b_sft_families ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/data/heldout/lm_eval/sketch50m_10b_sft_families/context_length.json"""
import argparse,json
from pathlib import Path
import numpy as np
import docs as D
from eval_omniglot import LM,load_ae,encode,stream,orders,code_cols
from build_sft_omniglot import alphabets

def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('ae',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--context',type=int,nargs='+',default=[0,5,10,13,20]);p.add_argument('--reference',type=int,default=13);p.add_argument('--trials',type=int,default=128,help='per alphabet')
    p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz');p.add_argument('--raw',type=Path,default=home/'data/raw/omniglot')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--device',default='cuda');a=p.parse_args()
    lm=LM(a.run,a.device);ae=load_ae(a.ae,a.root,a.device);og=np.load(a.omniglot);labels=og['labels'];classes=[str(c) for c in og['classes']];alph=np.array([c.split('/')[0] for c in classes])
    names=sorted(alphabets(a.raw/'images_evaluation.zip'));assert all((alph==v).any() for v in names);rng=np.random.default_rng([a.seed,23]);Ks=sorted(set(a.context)|{a.reference});M=max(Ks)+1;P=D.POSITIONS;A,T=len(names),a.trials
    by=[np.flatnonzero(labels==k) for k in range(len(classes))];size=np.array([(alph==v).sum() for v in names]);img=np.full((A*T,M),-1,np.int64);cls=np.full((A*T,M),-1,np.int64)       # column 0 the target, then the context sequence
    for g,v in enumerate(names):
        ks=np.flatnonzero(alph==v)
        for t in range(T):s=rng.permutation(ks)[:M];cls[g*T+t,:len(s)]=s;img[g*T+t,:len(s)]=[rng.choice(by[k]) for k in s]
    assert all(len(set(r[r>=0]))==(r>=0).sum() for r in cls),'a character twice in a trial';script=np.repeat(np.arange(A),T);order=orders(rng,A*T,M)
    u,inv=np.unique(img[img>=0],return_inverse=True);codes=np.zeros((A*T,M,P),np.int64);codes[img>=0]=encode(ae,og['images'][u],a.device)[inv];loss=np.full((A*T,len(Ks)),np.nan)
    for i,k in enumerate(Ks):
        sel=np.flatnonzero(size[script]>k);col=list(range(1,k+1))+[0];assert (img[sel][:,col]>=0).all()                                                                   # k context characters, then the target
        loss[sel,i]=-lm.logp(stream(codes[sel][:,col],order[sel][:,col],False),code_cols(k+1)[-P:]).astype(np.float64).mean(1);print(f'context {k}: {len(sel)} trials scored',flush=True)
    per=np.stack([loss[script==g].mean(0) for g in range(A)]);ref=Ks.index(a.reference);res=[]                                                                           # [A,len(Ks)], NaN where the alphabet is too short
    print(f'\n{a.run.name}: loss of an unseen character of the script, nats per code; {T} trials per alphabet\ncontext  alphabets  loss     minus loss at {a.reference} (same trials)')
    for i,k in enumerate(Ks):
        ok=~np.isnan(per[:,i]);d=(per[:,i]-per[:,ref])[ok];se=float(d.std(ddof=1)/np.sqrt(len(d)));r=dict(context=k,alphabets=int(ok.sum()),loss=float(per[ok,i].mean()),reference_loss_same_alphabets=float(per[ok,ref].mean()),
            difference=float(d.mean()),difference_se=se,alphabets_lower=int((d<0).sum()),alphabets_higher=int((d>0).sum()));res.append(r)
        print(f"{k:7d}  {r['alphabets']:9d}  {r['loss']:.4f}   "+('' if i==ref else f"{r['difference']:+.4f} +- {se:.4f}   lower for {r['alphabets_lower']} of {r['alphabets']} alphabets"))
    print('\nby alphabet (characters): '+' '.join(f'k={k}' for k in Ks))
    for g,v in enumerate(names):print(f'  {v:28s} ({size[g]:2d})  '+' '.join('  -   ' if np.isnan(x) else f'{x:.3f} ' for x in per[g]))
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(dict(run=a.run.name,context=Ks,reference=a.reference,trials_per_alphabet=T,seed=a.seed,results=res,
        alphabets=[dict(name=v,characters=int(size[g]),loss=[None if np.isnan(x) else float(x) for x in per[g]]) for g,v in enumerate(names)]),indent=1));print('saved',a.out)
if __name__=='__main__':main()
