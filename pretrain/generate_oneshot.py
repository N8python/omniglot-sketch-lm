"""One-shot generation with the image language model: one drawing of a character is in context, the model draws another.

The stream is the one the pair fine-tuning set trains (build_sft_pairs.py): BOS, the example image, then IMG_START and the new
image's 64 (position, code) pairs. Both images use the same random position order, drawn once per generated sample. Positions
are fed one at a time; the model's distribution over the 4,375 codes comes out, a code is drawn at --temperature and appended.
--cfg w (classifier-free guidance) also runs the new image alone, without the example (BOS, IMG_START, the pairs so far), and
samples from log p(code | no example) + w * (log p(code | example) - log p(code | no example)); min-p and temperature apply to that.
--min-p first drops every code whose probability is below that fraction of the most likely code's (measured at temperature 1).
The finished 64 codes are decoded to pixels by the corpus autoencoder. Nothing of the new image is given.

Characters come from the Omniglot EVALUATION set (20 alphabets, never trained on, also not in the pair fine-tuning set), one
character from each of --glyphs alphabets, one randomly chosen drawing of it as the example.

Sheet, one row per character: the example in context, --samples generated drawings, then --real drawings of the same character
by other people for comparison (the model never sees those). --gif animates the generated drawings, one code per frame.

  python generate_oneshot.py ~/omniglotProject/spark-gpt/checkpoints/sketch50m_10b_sft_pairs ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/sheets/oneshot_generation.png"""
import argparse
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw
import docs as D,build_corpus as B
from eval_omniglot import LM,load_ae,encode,stream,orders
from build_sft_omniglot import alphabets
from complete_image import next_code_logits

def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('ae',type=Path);p.add_argument('--out',type=Path,default=None);p.add_argument('--gif',type=Path,default=None)
    p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz');p.add_argument('--raw',type=Path,default=home/'data/raw/omniglot');p.add_argument('--glyphs',type=int,default=6)
    p.add_argument('--samples',type=int,default=6);p.add_argument('--real',type=int,default=3);p.add_argument('--temperature',type=float,default=1.);p.add_argument('--cfg',type=float,default=1.,help='classifier-free guidance scale w: log p = log p(code | no example) + w * (log p(code | example) - log p(code | no example)); 1 = off');p.add_argument('--min-p',type=float,default=0.,help='drop codes whose probability (at temperature 1) is below this fraction of the most likely code, before the temperature is applied');p.add_argument('--seed',type=int,default=0);p.add_argument('--device',default='cuda');a=p.parse_args()
    lm=LM(a.run,a.device);ae=load_ae(a.ae,a.root,a.device);og=np.load(a.omniglot);labels=og['labels'];classes=[str(c) for c in og['classes']];rng=np.random.default_rng([a.seed,11]);gen=torch.Generator().manual_seed(a.seed)
    ev=alphabets(a.raw/'images_evaluation.zip');assert len(ev)==20;alph=np.array([c.split('/')[0] for c in classes])
    cls=[int(rng.choice(np.flatnonzero(alph==v))) for v in rng.choice(sorted(ev),a.glyphs,replace=False)];mem=[rng.permutation(np.flatnonzero(labels==k)) for k in cls]                 # per character: example first, then real drawings by others
    ex=np.array([m[0] for m in mem]);real=np.stack([m[1:1+a.real] for m in mem]);x=og['images'][ex];G,V=a.glyphs,a.samples;N=G*V;P=D.POSITIONS
    codes=encode(ae,x,a.device).repeat(V,0);order=orders(rng,N)                                                                                                                       # row g*V+i: character g, sample i, its own order
    seqs=torch.from_numpy(np.concatenate([stream(codes[:,None],order[:,None],False).astype(np.int64),np.full((N,1),D.IMG_START,np.int64)],1)).to(a.device);order=torch.from_numpy(order)
    out=torch.full((N,P),-1,dtype=torch.int64);rows=torch.arange(N);kept=[];shift=[];useq=torch.tensor([[B.BOS,D.IMG_START]],dtype=torch.int64).repeat(N,1).to(a.device)                    # useq: the new image alone, without the example (for --cfg)
    for j in range(P):
        pos=order[:,j];lg=next_code_logits(lm,torch.cat([seqs,(D.POS0+pos).to(a.device)[:,None]],1)).cpu()
        if a.cfg!=1:lc=torch.log_softmax(lg,-1);lu=torch.log_softmax(next_code_logits(lm,torch.cat([useq,(D.POS0+pos).to(a.device)[:,None]],1)).cpu(),-1);lg=lu+a.cfg*(lc-lu);shift.append((torch.softmax(lg,-1)*(lc-lu)).sum(-1))
        lg=lg.masked_fill(lg<lg.max(-1,keepdim=True).values+np.log(a.min_p),float('-inf')) if a.min_p>0 else lg;kept.append((lg>float('-inf')).sum(-1));k=torch.multinomial(torch.softmax(lg/a.temperature,-1),1,generator=gen)[:,0]
        out[rows,pos]=k;new=torch.stack([D.POS0+pos,k],1).to(a.device);seqs=torch.cat([seqs,new],1);useq=torch.cat([useq,new],1)
    assert (out>=0).all() and seqs.shape[1]==2*D.IMAGE_TOKENS
    same=(out==torch.from_numpy(codes)).float().mean().item();kept=torch.stack(kept).float()
    if shift:print(f'guided mean of log p(code | example) - log p(code | no example): {torch.stack(shift).mean():.2f} nats per code')
    print(f'codes left to choose from per step: mean {kept.mean():.1f}, median {kept.median():.0f}, steps with one choice {(kept==1).float().mean():.3f}');print('characters:',[classes[k] for k in cls]);print(f'generated codes equal to the example\'s code at the same position: {same:.3f}')
    with torch.no_grad():img=(ae.decode_tokens(out.to(a.device)).clamp(0,1)[:,0].cpu().numpy()*255).astype(np.uint8).reshape(G,V,32,32)
    s=4;cell=32*s;gap=8;top=22;sep=14;H=top+G*(cell+gap);up=lambda v:Image.fromarray(v).resize((cell,cell),Image.NEAREST);col=lambda c:gap+c*(cell+gap)+(sep if c>=1 else 0)+(sep if c>=1+V else 0)
    if a.out:
        sheet=Image.new('L',(col(1+V+a.real),H),24);dr=ImageDraw.Draw(sheet)
        for c,name in enumerate(['in context']+[f'generated {i+1}' for i in range(V)]+[f'real, other drawer' for _ in range(a.real)]):dr.text((col(c)+4,5),name,fill=200)
        for g in range(G):
            for c,v in enumerate([x[g]]+[img[g,i] for i in range(V)]+[og['images'][i] for i in real[g]]):sheet.paste(up(v),(col(c),top+g*(cell+gap)))
        a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size)
    if a.gif:                                                                                                           # example + the generated drawings; a frame per committed code, cells not yet drawn grey, the new cell outlined
        shown=torch.zeros((N,P),dtype=torch.bool);frames=[];dur=[];cs=4*s
        for j in range(P+2):
            if 0<j<=P:shown[rows,order[:,j-1]]=True
            with torch.no_grad():m=ae.pixel_mask(shown.to(a.device));im=(ae.decode_tokens(out.clamp(min=0).to(a.device),shown.to(a.device)).clamp(0,1)*m)[:,0].cpu().numpy()
            fr=(im*255).astype(np.uint8);fr[m[:,0].cpu().numpy()==0]=56;fr=fr.reshape(G,V,32,32);f=Image.new('L',(col(1+V),H),24);d=ImageDraw.Draw(f)
            for c,name in enumerate(['in context']+[f'generated {i+1}' for i in range(V)]):d.text((col(c)+4,5),name,fill=200)
            for g in range(G):
                f.paste(up(x[g]),(col(0),top+g*(cell+gap)))
                for i in range(V):
                    x0,y0=col(1+i),top+g*(cell+gap);f.paste(up(fr[g,i]),(x0,y0))
                    if 0<j<=P:q=int(order[g*V+i,j-1]);d.rectangle((x0+(q%8)*cs,y0+(q//8)*cs,x0+(q%8)*cs+cs-1,y0+(q//8)*cs+cs-1),outline=170)
            frames.append(f);dur.append(1200 if j==0 else 4000 if j==P+1 else 130)
        a.gif.parent.mkdir(parents=True,exist_ok=True);frames[0].save(a.gif,save_all=True,append_images=frames[1:],duration=dur,loop=0);print('saved',a.gif,frames[0].size,len(frames),'frames')
if __name__=='__main__':main()
