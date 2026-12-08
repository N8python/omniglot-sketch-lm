"""Unconditional generation with the image language model: nothing in context, the model draws an image from scratch.

The stream is BOS, IMG_START, then the 64 (position, code) pairs. Every sample fills the 64 positions in its own random order:
the position token goes in, the model's distribution over the 4,375 codes comes out, a code is drawn at --temperature
(--min-p as in generate_oneshot.py, off by default) and appended. The finished codes are decoded by the corpus autoencoder.
This is the first image of a document, so the samples follow whatever the model's training documents start with.

Sheet: --rows x --cols samples. --gif animates them, one code per frame.

  python generate_unconditional.py ~/omniglotProject/spark-gpt/checkpoints/sketch50m_10b ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/sheets/unconditional.png"""
import argparse
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw
import docs as D,build_corpus as B
from eval_omniglot import LM,load_ae,orders
from complete_image import next_code_logits

def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('ae',type=Path);p.add_argument('--out',type=Path,default=None);p.add_argument('--gif',type=Path,default=None)
    p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--rows',type=int,default=6);p.add_argument('--cols',type=int,default=10);p.add_argument('--temperature',type=float,default=1.);p.add_argument('--min-p',type=float,default=0.)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--device',default='cuda');a=p.parse_args()
    lm=LM(a.run,a.device);ae=load_ae(a.ae,a.root,a.device);rng=np.random.default_rng([a.seed,13]);gen=torch.Generator().manual_seed(a.seed);N=a.rows*a.cols;P=D.POSITIONS
    order=torch.from_numpy(orders(rng,N));seqs=torch.tensor([[B.BOS,D.IMG_START]],dtype=torch.int64).repeat(N,1).to(a.device);out=torch.full((N,P),-1,dtype=torch.int64);rows=torch.arange(N);ent=[];lps=[]
    for j in range(P):
        pos=order[:,j];lp=torch.log_softmax(next_code_logits(lm,torch.cat([seqs,(D.POS0+pos).to(a.device)[:,None]],1)).cpu(),-1);ent.append(-(lp.exp()*lp).sum(-1));lg=lp
        if a.min_p>0:lg=lg.masked_fill(lg<lg.max(-1,keepdim=True).values+np.log(a.min_p),float('-inf'))
        k=torch.multinomial(torch.softmax(lg/a.temperature,-1),1,generator=gen)[:,0];lps.append(lp[rows,k]);out[rows,pos]=k;seqs=torch.cat([seqs,torch.stack([D.POS0+pos,k],1).to(a.device)],1)
    assert (out>=0).all();ent=torch.stack(ent);nll=-torch.stack(lps).sum(0)
    print(f'model log-likelihood of its own samples: mean {nll.mean()/P:.3f} nats per code ({nll.mean()/np.log(2):.0f} bits per image), range {nll.min()/P:.2f} to {nll.max()/P:.2f}')
    print('entropy of the code distribution by step (nats), mean over samples, steps 1,8,16,32,48,64:',[round(ent[i].mean().item(),2) for i in (0,7,15,31,47,63)])
    with torch.no_grad():img=(ae.decode_tokens(out.to(a.device)).clamp(0,1)[:,0].cpu().numpy()*255).astype(np.uint8)
    print(f'ink (mean pixel value / 255): {img.mean()/255:.3f}; samples with almost no ink (<0.5%): {int(((img/255).mean((1,2))<0.005).sum())} of {N}')
    s=4;cell=32*s;gap=8;W=gap+a.cols*(cell+gap);H=gap+a.rows*(cell+gap);up=lambda v:Image.fromarray(v).resize((cell,cell),Image.NEAREST);at=lambda i:(gap+(i%a.cols)*(cell+gap),gap+(i//a.cols)*(cell+gap))
    if a.out:
        sheet=Image.new('L',(W,H),24)
        for i in range(N):sheet.paste(up(img[i]),at(i))
        a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size)
    if a.gif:                                                                                                           # a frame per committed code, cells not yet drawn grey, the new cell outlined
        shown=torch.zeros((N,P),dtype=torch.bool);frames=[];dur=[];cs=4*s
        for j in range(P+2):
            if 0<j<=P:shown[rows,order[:,j-1]]=True
            with torch.no_grad():m=ae.pixel_mask(shown.to(a.device));im=(ae.decode_tokens(out.to(a.device),shown.to(a.device)).clamp(0,1)*m)[:,0].cpu().numpy()
            fr=(im*255).astype(np.uint8);fr[m[:,0].cpu().numpy()==0]=56;f=Image.new('L',(W,H),24);d=ImageDraw.Draw(f)
            for i in range(N):
                x0,y0=at(i);f.paste(up(fr[i]),(x0,y0))
                if 0<j<=P:q=int(order[i,j-1]);d.rectangle((x0+(q%8)*cs,y0+(q//8)*cs,x0+(q%8)*cs+cs-1,y0+(q//8)*cs+cs-1),outline=170)
            frames.append(f);dur.append(1200 if j==0 else 4000 if j==P+1 else 130)
        a.gif.parent.mkdir(parents=True,exist_ok=True);frames[0].save(a.gif,save_all=True,append_images=frames[1:],duration=dur,loop=0);print('saved',a.gif,frames[0].size,len(frames),'frames')
if __name__=='__main__':main()
