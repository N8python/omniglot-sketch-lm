"""Pixel-level augmentation for the pretraining corpus: one smooth warp per image, applied before tokenization.

Each image gets a random affine map (rotation, scale, aspect, shear, shift) plus a small smooth elastic displacement, all folded
into a single bicubic resampling so the strokes are only interpolated once. No flips, and nothing that changes ink level.
  rotation  uniform +-10 degrees            shear  uniform +-0.12
  scale     log-uniform 0.80..1.05          shift  uniform +-1.5 px each way
  aspect    log-uniform +-8%                elastic  4x4 grid of Gaussian offsets, sd 0.7 px, bicubically interpolated
A warp that pushes more than `max_lost` (0.1%) of the ink out of the frame is redrawn, up to `tries` (8) times; an image that
still fails is returned unchanged. With probability `identity` (.2) an image is left unchanged on purpose, so the original
drawings stay in the mix. Scale leans towards shrinking because many sources fit the glyph to the frame.
Hard-edged images stay hard-edged: if fewer than 5% of an image's ink pixels are grey (0.1..0.9), which is all of HASY and AHCD
and nothing else, the warped image is thresholded at 0.5. Resampling would otherwise give them soft edges that no original of
that kind has, and the autoencoder reconstructs those poorly (HASY loss 0.023 above its originals, 0.004 after thresholding).

  python augment.py --out sheets/augment.png        # contact sheet: original then 9 augmentations, per source"""
import argparse,json,math
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F

DEFAULT=dict(rotation=10.,scale=(.80,1.05),aspect=.08,shear=.12,shift=1.5,elastic=.7,identity=.2,max_lost=.001,tries=8,hard=.05)
def _warp(x,gen,rotation,scale,aspect,shear,shift,elastic):
    """One random warp of x [B,1,32,32] -> (warped [B,1,32,32], fraction of the warped ink that fell outside the frame [B])."""
    B=len(x);u=lambda lo,hi:torch.rand(B,generator=gen)*(hi-lo)+lo
    th=u(-rotation,rotation)*math.pi/180;s=torch.exp(u(math.log(scale[0]),math.log(scale[1])));a=torch.exp(u(-aspect,aspect));sh=u(-shear,shear);t=torch.stack([u(-shift,shift),u(-shift,shift)],1)*2/32
    R=torch.stack([torch.stack([th.cos(),-th.sin()],1),torch.stack([th.sin(),th.cos()],1)],1);K=torch.stack([torch.stack([torch.ones(B),sh],1),torch.stack([torch.zeros(B),torch.ones(B)],1)],1)
    D=torch.stack([torch.stack([s*a,torch.zeros(B)],1),torch.stack([torch.zeros(B),s/a],1)],1);A=torch.linalg.inv(R@K@D)               # output -> input coordinates
    c=(torch.arange(48)+.5)/48*3-1.5;gy,gx=torch.meshgrid(c,c,indexing='ij');g=torch.stack([gx,gy],-1).reshape(1,-1,2)                 # 48x48 canvas over [-1.5,1.5]
    g=(g-t[:,None])@A.transpose(1,2);g=g.reshape(B,48,48,2)+F.interpolate(torch.randn(B,2,4,4,generator=gen)*elastic*2/32,size=48,mode='bicubic',align_corners=False).permute(0,2,3,1)
    big=F.grid_sample(x,g.to(x),mode='bicubic',padding_mode='zeros',align_corners=False).clamp(0,1);out=big[:,:,8:40,8:40]
    return out,1-out.sum((1,2,3))/big.sum((1,2,3)).clamp_min(1e-6)
def augment(x,gen,identity=DEFAULT['identity'],max_lost=DEFAULT['max_lost'],tries=DEFAULT['tries'],hard=DEFAULT['hard'],**kw):
    """x: float [B,1,32,32] in 0..1, on any device (random numbers are drawn on CPU from gen). -> (augmented, changed [B] bool on CPU)."""
    kw={k:kw.get(k,DEFAULT[k]) for k in ('rotation','scale','aspect','shear','shift','elastic')};out=x.clone();todo=torch.rand(len(x),generator=gen)>=identity;changed=torch.zeros(len(x),dtype=torch.bool)
    for _ in range(tries):
        i=todo.nonzero()[:,0]
        if not len(i):break
        w,lost=_warp(x[i.to(x.device)],gen,**kw);ok=(lost<=max_lost).cpu();j=i[ok];out[j.to(x.device)]=w[ok.to(x.device)];changed[j]=True;todo[j]=False
    ink=(x>.1).flatten(1);crisp=changed.to(x.device)&(((x>.1)&(x<.9)).flatten(1).sum(1)<hard*ink.sum(1).clamp_min(1));out[crisp]=(out[crisp]>.5).to(out.dtype)
    return out,changed

def main():
    from PIL import Image,ImageDraw,ImageFont
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--corpus',type=Path,default=Path.home()/'omniglotProject/data/corpus32');p.add_argument('--per-source',type=int,default=2);p.add_argument('--versions',type=int,default=9)
    p.add_argument('--scale',type=int,default=3);p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    meta=json.loads((a.corpus/'meta.json').read_text());src=np.load(a.corpus/'source.npy');images=np.load(a.corpus/'images.npy',mmap_mode='r');rng=np.random.default_rng(a.seed);gen=torch.Generator().manual_seed(a.seed)
    rows=[(s['source'],int(i)) for s in meta['sources'] for i in rng.choice(np.flatnonzero(src==s['source_id']),a.per_source,replace=False)]
    x=torch.from_numpy(np.stack([images[i] for _,i in rows]))[:,None].float()/255;vers=[augment(x,gen,identity=0.)[0] for _ in range(a.versions)]
    c=32*a.scale+4;W=96+(a.versions+1)*c+10;sheet=Image.new('L',(W,len(rows)*c+4),20);d=ImageDraw.Draw(sheet);font=ImageFont.load_default(size=12)
    for r,(name,_) in enumerate(rows):
        d.text((6,r*c+c//2-6),name,fill=220,font=font)
        for v,t in enumerate([x]+vers):sheet.paste(Image.fromarray((t[r,0].numpy()*255).round().astype(np.uint8)).resize((32*a.scale,)*2,Image.NEAREST),(96+v*c+(10 if v else 0),r*c+4))
    a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print(a.out,sheet.size)
if __name__=='__main__':main()
