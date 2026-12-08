"""Paper figure: one-shot generation with the pair fine-tuned model, plain sampling next to guided sampling.

One row per character (Omniglot EVALUATION set, the same choice of characters and example drawings as generate_oneshot.py at the
same --seed): the reference drawing, --samples new drawings sampled from the model as is (temperature 1, nothing else), and
--samples drawn with classifier-free guidance --cfg and --min-p (guidance first, min-p on the guided distribution, then
temperature 1), as generate_oneshot.py does. Column i of both groups uses the same random position order (shared with the
reference, as in the fine-tuning documents), and both groups start from the same sampling seed.

  python figure_oneshot.py ~/omniglotProject/spark-gpt/checkpoints/sketch50m_10b_sft_pairs ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/sheets/figure_oneshot_generation.png"""
import argparse,glob
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
import docs as D,build_corpus as B
from eval_omniglot import LM,load_ae,encode,stream,orders
from build_sft_omniglot import alphabets
from complete_image import next_code_logits

@torch.no_grad()
def draw(lm,codes,order,cfg,min_p,temperature,seed,device):
    """codes, order [N,64] of the reference -> int64 [N,64] codes of a new image sampled after it, in the same position order."""
    N,P=codes.shape;gen=torch.Generator().manual_seed(seed);o=torch.from_numpy(order);out=torch.full((N,P),-1,dtype=torch.int64);rows=torch.arange(N)
    seqs=torch.from_numpy(np.concatenate([stream(codes[:,None],order[:,None],False).astype(np.int64),np.full((N,1),D.IMG_START,np.int64)],1)).to(device)
    useq=torch.tensor([[B.BOS,D.IMG_START]],dtype=torch.int64).repeat(N,1).to(device)                                   # the new image alone, without the reference (for guidance)
    for j in range(P):
        pos=o[:,j];tok=(D.POS0+pos).to(device)[:,None];lg=next_code_logits(lm,torch.cat([seqs,tok],1)).cpu()
        if cfg!=1:lc=torch.log_softmax(lg,-1);lu=torch.log_softmax(next_code_logits(lm,torch.cat([useq,tok],1)).cpu(),-1);lg=lu+cfg*(lc-lu)
        if min_p>0:lg=lg.masked_fill(lg<lg.max(-1,keepdim=True).values+np.log(min_p),float('-inf'))
        k=torch.multinomial(torch.softmax(lg/temperature,-1),1,generator=gen)[:,0];out[rows,pos]=k;new=torch.stack([D.POS0+pos,k],1).to(device);seqs=torch.cat([seqs,new],1);useq=torch.cat([useq,new],1)
    assert (out>=0).all();return out
def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('ae',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz');p.add_argument('--raw',type=Path,default=home/'data/raw/omniglot');p.add_argument('--glyphs',type=int,default=6)
    p.add_argument('--samples',type=int,default=5);p.add_argument('--cfg',type=float,default=3.);p.add_argument('--min-p',type=float,default=.05);p.add_argument('--seed',type=int,default=0);p.add_argument('--scale',type=int,default=3);p.add_argument('--device',default='cuda');a=p.parse_args()
    lm=LM(a.run,a.device);ae=load_ae(a.ae,a.root,a.device);og=np.load(a.omniglot);labels=og['labels'];classes=[str(c) for c in og['classes']];rng=np.random.default_rng([a.seed,11])
    ev=alphabets(a.raw/'images_evaluation.zip');assert len(ev)==20;alph=np.array([c.split('/')[0] for c in classes])
    cls=[int(rng.choice(np.flatnonzero(alph==v))) for v in rng.choice(sorted(ev),a.glyphs,replace=False)];ex=np.array([rng.permutation(np.flatnonzero(labels==k))[0] for k in cls]);x=og['images'][ex];G,V=a.glyphs,a.samples
    codes=encode(ae,x,a.device).repeat(V,0);order=orders(rng,G*V);groups=[('Plain sampling (temperature 1)',1.,0.),(f'Guidance {a.cfg:g}, min-p {a.min_p:g} (temperature 1)',a.cfg,a.min_p)];pics=[]
    for name,cfg,mp in groups:
        out=draw(lm,codes,order,cfg,mp,1.,a.seed,a.device);print(f"{name}: generated codes equal to the reference's code at the same position {(out==torch.from_numpy(codes)).float().mean():.3f}")
        with torch.no_grad():pics.append((ae.decode_tokens(out.to(a.device)).clamp(0,1)[:,0].cpu().numpy()*255).round().astype(np.uint8).reshape(G,V,32,32))
    print('characters:',[classes[k] for k in cls])
    f=glob.glob('/usr/share/fonts/**/DejaVuSans.ttf',recursive=True);font=ImageFont.truetype(f[0],20) if f else ImageFont.load_default(size=20)
    t=32*a.scale;gap=6;sep=30;head=40;left=8;wg=V*(t+gap)-gap;xs=[left,left+t+sep,left+t+sep+wg+sep];W=xs[2]+wg+left;H=head+G*(t+gap)-gap+left;sheet=Image.new('RGB',(W,H),'white');dr=ImageDraw.Draw(sheet);up=lambda v:Image.fromarray(v).resize((t,t),Image.NEAREST)
    for x0,w,text in ((xs[0],t,'Reference'),(xs[1],wg,groups[0][0]),(xs[2],wg,groups[1][0])):
        dr.text((max(0,x0+w/2-dr.textlength(text,font=font)/2),4),text,fill='black',font=font);dr.line([x0,head-8,x0+w-1,head-8],fill='#888888',width=2)
    for g in range(G):
        y=head+g*(t+gap);sheet.paste(up(x[g]),(xs[0],y))
        for n in range(2):
            for i in range(V):sheet.paste(up(pics[n][g,i]),(xs[1+n]+i*(t+gap),y))
    a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size)
if __name__=='__main__':main()
