"""Paper figure: three ways of sampling images from the pretrained language model with no other image in context.

(a) Unconditional: BOS, IMG_START, then all 64 codes sampled, every sample in its own random position order.
(b) Completion: the codes of the top four rows of cells are given, the bottom four rows are sampled.
(c) Inpainting: the codes of the central 4x4 block of cells (or, --hole band, of rows 3 and 4) are hidden and sampled, the other 48 are given.
In (b) and (c) the given (position, code) pairs are fed first, in a random order, then the hidden positions are filled in a
random order, one code per step; every sample has its own orders. Codes are drawn at --temperature after --min-p (codes below
that fraction of the most likely code's probability are dropped); no guidance. The finished 64 codes are decoded by the
autoencoder. Images for (b) and (c) are Omniglot EVALUATION drawings (never trained on), one from each of 2 x --glyphs alphabets.

The given codes come from encoding the whole image (--encode whole, the default and the paper figure). A code's receptive
field (40 px) reaches far past its own 4x4-pixel cell, so those codes carry information about the hidden strokes and the
inpainting samples come out close to the original (they match its codes at 11.6% of hidden positions). --encode blanked takes
them from the image with the hidden cells set to black, so they hold nothing about the hidden pixels; the centre hole is then
left mostly empty (0.3%), and --hole band is the case where strokes are reconnected.

  python figure_generation_modes.py ~/omniglotProject/spark-gpt/checkpoints/sketch50m_10b ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/sheets/figure_generation_modes.png"""
import argparse,glob
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
import docs as D,build_corpus as B
from eval_omniglot import LM,load_ae,encode
from build_sft_omniglot import alphabets
from complete_image import next_code_logits

@torch.no_grad()
def fill(lm,codes,known,min_p,temperature,rng,gen,device):
    """codes int [N,64], known bool [N,64] (the same number known in every row) -> int64 [N,64]: the known codes kept, the others sampled."""
    N,P=known.shape;nk=int(known[0].sum());assert (known.sum(1)==nk).all();order=torch.from_numpy((rng.random((N,P))+~known).argsort(1));out=torch.from_numpy(codes.astype(np.int64)).clone();rows=torch.arange(N)   # known positions first, each part in a random order
    seqs=torch.cat([torch.tensor([[B.BOS,D.IMG_START]],dtype=torch.int64).repeat(N,1),torch.stack([D.POS0+order[:,:nk],out.gather(1,order[:,:nk])],2).reshape(N,-1)],1).to(device)
    for j in range(nk,P):
        pos=order[:,j];tok=(D.POS0+pos).to(device)[:,None];lg=torch.log_softmax(next_code_logits(lm,torch.cat([seqs,tok],1)).cpu(),-1)
        if min_p>0:lg=lg.masked_fill(lg<lg.max(-1,keepdim=True).values+np.log(min_p),float('-inf'))
        k=torch.multinomial(torch.softmax(lg/temperature,-1),1,generator=gen)[:,0];out[rows,pos]=k;seqs=torch.cat([seqs,tok,k.to(device)[:,None]],1)
    assert seqs.shape[1]==D.IMAGE_TOKENS;return out
def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('ae',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz');p.add_argument('--raw',type=Path,default=home/'data/raw/omniglot')
    p.add_argument('--unconditional',type=int,nargs=2,default=[2,12],help='rows and columns of panel (a)');p.add_argument('--glyphs',type=int,default=5);p.add_argument('--samples',type=int,default=4);p.add_argument('--temperature',type=float,default=1.);p.add_argument('--min-p',type=float,default=.05)
    p.add_argument('--hole',choices=('centre','band'),default='centre',help='hidden cells of panel (c): the central 4x4 block, or rows 3 and 4 across the whole width');p.add_argument('--encode',choices=('whole','blanked'),default='whole',help='given codes from the whole image (default, the paper figure), or from the image with the hidden cells set to black');p.add_argument('--seed',type=int,default=0);p.add_argument('--scale',type=int,default=3);p.add_argument('--device',default='cuda');a=p.parse_args()
    lm=LM(a.run,a.device);ae=load_ae(a.ae,a.root,a.device);og=np.load(a.omniglot);labels=og['labels'];classes=[str(c) for c in og['classes']];rng=np.random.default_rng([a.seed,23]);gen=torch.Generator().manual_seed(a.seed)
    ev=alphabets(a.raw/'images_evaluation.zip');assert len(ev)==20;alph=np.array([c.split('/')[0] for c in classes]);G,S,P=a.glyphs,a.samples,D.POSITIONS;R,C=a.unconditional
    pick=[int(rng.choice(np.flatnonzero(labels==int(rng.choice(np.flatnonzero(alph==v)))))) for v in rng.choice(sorted(ev),2*G,replace=False)];x=og['images'][pick];codes=encode(ae,x,a.device);print('images:',[classes[labels[i]] for i in pick])
    cell=np.arange(P).reshape(8,8);top=np.zeros(P,bool);top[cell[:4].ravel()]=True;ring=np.ones(P,bool);ring[(cell[2:6,2:6] if a.hole=='centre' else cell[3:5]).ravel()]=False;masks=[top,ring]
    def decode(c):
        with torch.no_grad():return (ae.decode_tokens(c.to(a.device)).clamp(0,1)[:,0].cpu().numpy()*255).round().astype(np.uint8)
    un=decode(fill(lm,np.zeros((R*C,P),np.int64),np.zeros((R*C,P),bool),a.min_p,a.temperature,rng,gen,a.device));done=[]
    for n,known in enumerate(masks):
        px=np.kron(known.reshape(8,8),np.ones((4,4),bool));xn=x[n*G:(n+1)*G];whole=torch.from_numpy(codes[n*G:(n+1)*G].astype(np.int64)).repeat_interleave(S,0)
        c=(encode(ae,np.where(px,xn,0).astype(xn.dtype),a.device) if a.encode=='blanked' else codes[n*G:(n+1)*G]).repeat(S,0);o=fill(lm,c,np.tile(known,(G*S,1)),a.min_p,a.temperature,rng,gen,a.device);c=torch.from_numpy(c.astype(np.int64));kn=torch.from_numpy(known);assert (o[:,kn]==c[:,kn]).all()
        print(f"panel {'bc'[n]}: {int((~known).sum())} codes sampled per image, given codes from the {a.encode} image; sampled codes equal to the whole image's {(o[:,~kn]==whole[:,~kn]).float().mean():.3f}, given codes equal to the whole image's {(c[:,kn]==whole[:,kn]).float().mean():.3f}");done.append(decode(o).reshape(G,S,32,32))
    f=glob.glob('/usr/share/fonts/**/DejaVuSans.ttf',recursive=True);F=lambda s:ImageFont.truetype(f[0],s) if f else ImageFont.load_default(size=s);font,small=F(20),F(15)
    t=32*a.scale;gap=6;m=8;head=40;sub=24;inner=14;psep=40;wp=2*(t+gap)+inner+S*(t+gap)-gap;W=2*m+2*wp+psep;xa=[m+round(i*(W-2*m-t)/(C-1)) for i in range(C)];ga=xa[1]-xa[0]-t;ya=head;yb=ya+R*(t+ga)-ga+26
    H=yb+head+sub+G*(t+gap)-gap+m;sheet=Image.new('RGB',(W,H),'white');dr=ImageDraw.Draw(sheet);up=lambda v:Image.fromarray(v).resize((t,t),Image.NEAREST)
    def title(x0,w,y,text):dr.text((x0,y+4),text,fill='black',font=font);dr.line([x0,y+head-8,x0+w-1,y+head-8],fill='#888888',width=2)
    title(m,W-2*m,0,'(a) Unconditional generation')
    for i in range(R*C):sheet.paste(up(un[i]),(xa[i%C],ya+(i//C)*(t+ga)))
    for n,(known,name) in enumerate(zip(masks,('(b) Completion: top half given','(c) Inpainting: centre hidden' if a.hole=='centre' else '(c) Inpainting: middle band hidden'))):
        x0=m+n*(wp+psep);xs=x0+2*(t+gap)+inner;title(x0,wp,yb,name)
        for xx,w,text in ((x0,t,'Original'),(x0+t+gap,t,'Given'),(xs,S*(t+gap)-gap,'Samples')):dr.text((xx+w/2-dr.textlength(text,font=small)/2,yb+head),text,fill='#444444',font=small)
        for g in range(G):
            y=yb+head+sub+g*(t+gap);orig=x[n*G+g];given=np.where(np.kron(known.reshape(8,8),np.ones((4,4),bool)),orig,96).astype(np.uint8);sheet.paste(up(orig),(x0,y));sheet.paste(up(given),(x0+t+gap,y))
            for i in range(S):sheet.paste(up(done[n][g,i]),(xs+i*(t+gap),y))
    a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size)
if __name__=='__main__':main()
