"""Does the image language model continue an alternating pattern across the images of a document?

Context: --pairs (3) repetitions of (a, b), e.g. 6 7 6 7 6 7, every image a different held-out drawing (the corpus TEST split,
which the language model never trained on; as drawn, own random position orders). The pattern says the next image is an a.
Control: the SAME six drawings in the order b a b a b a, where the pattern says b. The two contexts hold the same images, so
any difference between them is about order, not about which drawings or how many of each class are in context. Note the
pretraining documents never contained such a pattern on purpose: class documents were shuffled.

Two measurements over --trials contexts:
1. Likelihood. A fresh drawing of a (xa) and of b (xb) are each scored as the next image after both contexts
   (sum of the 64 code log-probabilities, mean over --draws position orders). Reported: how often the context raises the
   likelihood of the drawing the pattern predicts, i.e. log p(xa | abab..) > log p(xa | baba..) and likewise for xb, and the
   mean log-odds shift D = [log p(xa|ab..) - log p(xb|ab..)] - [log p(xa|ba..) - log p(xb|ba..)]. No classifier involved.
2. Generation. The next image is sampled after each context (one code per step, random order, --temperature) and decoded;
   it is classified by 5-nearest-neighbours in pixel space among autoencoder reconstructions of --refs training images of
   every class of the source (62 for emnist). Reported: share of samples classified a, b, other, for each context, and the
   classifier's accuracy on held-out a and b drawings.

  python pattern_icl.py ~/omniglotProject/spark-gpt/checkpoints/sketch50m_10b ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/sheets/pattern_6_7.png"""
import argparse,json
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw
import docs as D,build_corpus as B
from eval_omniglot import LM,load_ae,stream,orders,code_cols
from complete_image import next_code_logits

def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('ae',type=Path);p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--source',default='emnist')
    p.add_argument('--a',default='6');p.add_argument('--b',default='7');p.add_argument('--pairs',type=int,default=3);p.add_argument('--trials',type=int,default=200);p.add_argument('--draws',type=int,default=4);p.add_argument('--refs',type=int,default=300)
    p.add_argument('--temperature',type=float,default=1.);p.add_argument('--seed',type=int,default=0);p.add_argument('--out',type=Path,default=None);p.add_argument('--device',default='cuda');a=p.parse_args()
    lm=LM(a.run,a.device);ae=load_ae(a.ae,a.root,a.device);ix=np.load(a.root/'index.npz');cls=json.loads((a.root/'classes.json').read_text());toks=np.load(a.root/'tokens.npy',mmap_mode='r');rng=np.random.default_rng([a.seed,23]);gen=torch.Generator().manual_seed(a.seed)
    src=[c for c in cls if c['source']==a.source];cid={c['name']:c['id'] for c in src};pool=lambda name,split:np.flatnonzero((ix['class_id']==cid[name])&(ix['split']==D.SPLITS[split]));code=lambda i:np.asarray(toks[np.sort(i),0]).astype(np.int64)[np.argsort(np.argsort(i))]
    N,K,P=a.trials,a.pairs,D.POSITIONS;pa,pb=pool(a.a,'test'),pool(a.b,'test');ia=np.stack([rng.choice(pa,K+1,replace=False) for _ in range(N)]);ib=np.stack([rng.choice(pb,K+1,replace=False) for _ in range(N)])        # [N,K+1]: K context drawings, then the candidate
    ca,cb=code(ia.reshape(-1)).reshape(N,K+1,P),code(ib.reshape(-1)).reshape(N,K+1,P);M=2*K
    ab=np.stack([ca[:,:K],cb[:,:K]],2).reshape(N,M,P);ba=np.stack([cb[:,:K],ca[:,:K]],2).reshape(N,M,P)                                                       # contexts a b a b .. and b a b a .., same drawings
    # ---- 1. likelihood of a fresh a and a fresh b after each context
    cols=code_cols(M+1)[-P:];L=np.zeros((2,2,N))                                                                                                                # [context ab/ba, candidate a/b, trial]
    for _ in range(a.draws):
        oa,ob=orders(rng,N,K+1),orders(rng,N,K+1);o_ab=np.stack([oa[:,:K],ob[:,:K]],2).reshape(N,M,P);o_ba=np.stack([ob[:,:K],oa[:,:K]],2).reshape(N,M,P)     # one order per drawing, used wherever it appears
        for i,(ctx,oc) in enumerate(((ab,o_ab),(ba,o_ba))):
            for j,(x,ox) in enumerate(((ca[:,K],oa[:,K]),(cb[:,K],ob[:,K]))):L[i,j]+=lm.logp(stream(np.concatenate([ctx,x[:,None]],1),np.concatenate([oc,ox[:,None]],1),False),cols).sum(1)/a.draws
    se=lambda v:v.std(ddof=1)/np.sqrt(len(v));ga=L[0,0]-L[1,0];gb=L[1,1]-L[0,1];Dd=ga+gb;f=lambda v:f'{(v>0).mean()*100:.1f}% of {len(v)} (mean {v.mean():+.2f} nats, s.e. {se(v):.2f})'
    A,Bn=a.a,a.b;pat=' '.join([A,Bn]*K);rev=' '.join([Bn,A]*K);print(f'contexts "{pat}" (pattern says {A}) and "{rev}" (pattern says {Bn}), {N} trials, {a.draws} position-order draws, nats per image')
    print(f'  a fresh {A} is likelier after "{pat}" than after "{rev}": {f(ga)}');print(f'  a fresh {Bn} is likelier after "{rev}" than after "{pat}": {f(gb)}');print(f'  log-odds shift toward the pattern\'s class, D > 0: {f(Dd)}')
    print(f'  raw: log p({A}) - log p({Bn}) after "{pat}" {np.mean(L[0,0]-L[0,1]):+.2f}, after "{rev}" {np.mean(L[1,0]-L[1,1]):+.2f}; the fresh {A} beats the fresh {Bn} in {((L[0,0]>L[0,1]).mean())*100:.1f}% / {((L[1,0]>L[1,1]).mean())*100:.1f}% of trials')
    # ---- 2. sample the next image after each context, classify it
    ctx=np.concatenate([ab,ba]);S=2*N;seqs=torch.from_numpy(np.concatenate([stream(ctx,orders(rng,S,M),False).astype(np.int64),np.full((S,1),D.IMG_START,np.int64)],1)).to(a.device);order=torch.from_numpy(orders(rng,S));out=torch.full((S,P),-1,dtype=torch.int64);rows=torch.arange(S)
    for j in range(P):
        pos=order[:,j];pt=(D.POS0+pos).to(a.device)[:,None];lg=torch.cat([next_code_logits(lm,torch.cat([seqs[i:i+40],pt[i:i+40]],1)).cpu() for i in range(0,S,40)])
        k=torch.multinomial(torch.softmax(lg/a.temperature,-1),1,generator=gen)[:,0];out[rows,pos]=k;seqs=torch.cat([seqs,pt,k.to(a.device)[:,None]],1)
    def dec(c):
        with torch.no_grad():return torch.cat([ae.decode_tokens(torch.as_tensor(c[i:i+1024]).to(a.device)).clamp(0,1)[:,0] for i in range(0,len(c),1024)])
    names=[c['name'] for c in src];ref=[];lab=[]
    for n,c in enumerate(src):q=pool(c['name'],'train');q=rng.choice(q,min(a.refs,len(q)),replace=False);ref.append(code(q));lab+=[n]*len(q)
    R=dec(np.concatenate(ref)).reshape(len(lab),-1);lab=torch.tensor(lab,device=a.device)
    def knn(img,k=5):d=torch.cdist(img.reshape(len(img),-1),R);nb=lab[d.topk(k,largest=False).indices];return torch.nn.functional.one_hot(nb,len(names)).sum(1).argmax(-1).cpu().numpy()
    img=dec(out.numpy());pred=knn(img);na,nb_=names.index(A),names.index(Bn);va,vb=knn(dec(ca[:,K])),knn(dec(cb[:,K]))
    print(f'classifier (5 nearest neighbours among {len(lab)} training images of {len(names)} {a.source} classes) on held-out drawings: {A} called {A} {(va==na).mean()*100:.1f}%, {Bn} called {Bn} {(vb==nb_).mean()*100:.1f}%')
    for name,pr,want in ((pat,pred[:N],A),(rev,pred[N:],Bn)):
        sa,sb=(pr==na).mean(),(pr==nb_).mean();oth=[names[i] for i in pr if i not in (na,nb_)];top=sorted(set(oth),key=lambda v:-oth.count(v))[:6];two=(pr==na).sum()+(pr==nb_).sum()
        print(f'  after "{name}" (pattern says {want}): sampled next image classified {A} {sa*100:.1f}%, {Bn} {sb*100:.1f}%, other {(1-sa-sb)*100:.1f}% ({", ".join(f"{v} x{oth.count(v)}" for v in top)}); among the {two} that are {A} or {Bn}: {A} {(pr==na).sum()/max(two,1)*100:.1f}%')
    if a.out:                                                                                                                                                  # first 10 trials: context, then the sampled next image
        s=3;cell=32*s;gap=6;top=20;n=10;W=gap+(M+1)*(cell+gap)+10;H=top+2*n*(cell+gap);sheet=Image.new('L',(W,H),24);dr=ImageDraw.Draw(sheet);dr.text((gap,4),'context (held-out drawings)',fill=200);dr.text((gap+M*(cell+gap)+10,4),'sampled next',fill=200)
        cimg=(dec(ctx.reshape(-1,P)).reshape(S,M,32,32).cpu().numpy()*255).astype(np.uint8);g=(img.cpu().numpy()*255).astype(np.uint8);up=lambda v:Image.fromarray(v).resize((cell,cell),Image.NEAREST)
        for r in range(2*n):
            t=r//2+(N if r%2 else 0);y=top+r*(cell+gap)
            for c in range(M):sheet.paste(up(cimg[t,c]),(gap+c*(cell+gap),y))
            sheet.paste(up(g[t]),(gap+M*(cell+gap)+10,y));dr.text((gap+M*(cell+gap)+12,y+2),names[pred[t]],fill=160)
        a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size)
if __name__=='__main__':main()
