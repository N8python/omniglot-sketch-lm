"""Out-of-distribution probe for a trained autoencoder: flat images, filled shapes, inverted polarity, patterns, noise.
Runs on CPU (a few dozen images). Writes sheet.png (original | reconstruction | abs error), results.json and images.npz.

  python ood_test.py artifacts/muon_ssim_seed0 --out ood/muon_ssim_seed0"""
import argparse,json,math
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
from model import Autoencoder
from ssim import ssim

S=4  # shapes with curved or slanted edges are drawn at 128 px and bicubic-resized, like the corpus's stroke sources

def drawn(kind,pts,fill=255,bg=0,width=0):
    im=Image.new('L',(32*S,32*S),bg);d=ImageDraw.Draw(im);pts=[v*S for v in pts]
    kw=dict(outline=fill,width=round(width*S)) if width else dict(fill=fill)
    if kind=='ellipse':d.ellipse(pts,**kw)
    elif kind=='rect':d.rectangle(pts,**kw)
    else:d.polygon(list(zip(pts[::2],pts[1::2])),**kw)
    return np.asarray(im.resize((32,32),Image.BICUBIC),dtype=np.float32)/255

def flat(v):return np.full((32,32),v,np.float32)
def box(x0,y0,x1,y1,fill=1.,bg=0.):
    a=flat(bg);a[y0:y1,x0:x1]=fill;return a
def star(cx,cy,r,n=5):
    return [c for i in range(2*n) for c in (cx+(r if i%2==0 else r*.42)*math.sin(i*math.pi/n),cy-(r if i%2==0 else r*.42)*math.cos(i*math.pi/n))]

def probes(rng):
    yy,xx=np.mgrid[:32,:32].astype(np.float32)
    p=[('all black',flat(0)),('all white',flat(1)),('gray 0.5',flat(.5)),('gray 0.25',flat(.25)),
       ('filled square 8',box(12,12,20,20)),('filled square 16',box(8,8,24,24)),('filled square 24',box(4,4,28,28)),('filled square 30',box(1,1,31,31)),
       ('filled circle r4',drawn('ellipse',[12,12,20,20])),('filled circle r8',drawn('ellipse',[8,8,24,24])),('filled circle r12',drawn('ellipse',[4,4,28,28])),('filled ellipse',drawn('ellipse',[3,10,29,22])),
       ('filled triangle small',drawn('poly',[16,10,22,22,10,22])),('filled triangle large',drawn('poly',[16,4,29,27,3,27])),('filled diamond',drawn('poly',[16,3,29,16,16,29,3,16])),('filled star',drawn('poly',star(16,16.5,13))),
       ('filled rect at corner',box(0,0,18,12)),('filled bar at edge',box(0,24,32,32)),('two filled blobs',np.maximum(drawn('ellipse',[3,4,15,16]),box(18,17,29,28))),('ring (thick)',drawn('ellipse',[4,4,28,28],width=5)),
       ('outline square',drawn('rect',[6,6,26,26],width=1.8)),('outline circle',drawn('ellipse',[5,5,27,27],width=1.8)),('outline triangle',drawn('poly',[16,5,28,26,4,26],width=1.8)),('border frame 1px',box(1,1,31,31,0.,1.)),
       ('black square on white',box(8,8,24,24,0.,1.)),('black circle on white',1-drawn('ellipse',[8,8,24,24])),('black triangle on white',1-drawn('poly',[16,4,29,27,3,27])),('black outline circle on white',1-drawn('ellipse',[5,5,27,27],width=1.8)),
       ('left half white',box(0,0,16,32)),('top half white',box(0,0,32,16)),('diagonal half',(xx+yy<31).astype(np.float32)),('quadrants',((xx<16)^(yy<16)).astype(np.float32)),
       ('checker 1px',((xx+yy)%2).astype(np.float32)),('checker 2px',((xx//2+yy//2)%2).astype(np.float32)),('checker 4px',((xx//4+yy//4)%2).astype(np.float32)),('checker 8px',((xx//8+yy//8)%2).astype(np.float32)),
       ('stripes 1px',(xx%2).astype(np.float32)),('stripes 2px',((xx//2)%2).astype(np.float32)),('horizontal ramp',xx/31),('radial gradient',np.clip(1-np.hypot(xx-15.5,yy-15.5)/16,0,1)),
       ('uniform noise',rng.random((32,32),dtype=np.float32)),('binary noise',(rng.random((32,32))<.5).astype(np.float32)),('sparse dots',(rng.random((32,32))<.04).astype(np.float32)),('single pixel',box(16,16,17,17))]
    return p

def corpus_probes(run,corpus,rng):
    cfg=json.loads((run/'config.json').read_text());names=cfg['corpus_sources'];test=np.load(run/'split.npz')['test']
    images=np.load(corpus/'images.npy',mmap_mode='r');source=np.load(corpus/'source.npy');out=[]
    for name in ('emnist','quickdraw','kanjivg','mmah'):
        ids=test[source[test]==names.index(name)];x=np.asarray(images[int(rng.choice(ids))],dtype=np.float32)/255
        out+=[(f'{name} test image',x),(f'{name} inverted',1-x)]
    return out

def sheet(rows,path,cols=4,k=3):
    t=32*k;gap=2;cw=3*t+2*gap;ch=t+30;pad=10;font=ImageFont.load_default(size=11)
    n=len(rows);R=-(-n//cols);im=Image.new('RGB',(pad+cols*(cw+pad),pad+R*(ch+pad)),(46,52,72));d=ImageDraw.Draw(im)
    for i,r in enumerate(rows):
        x0=pad+(i%cols)*(cw+pad);y0=pad+(i//cols)*(ch+pad)
        for j,a in enumerate((r['x'],r['y'],np.abs(r['x']-r['y']))):
            tile=Image.fromarray(np.round(np.clip(a,0,1)*255).astype(np.uint8)).resize((t,t),Image.NEAREST);im.paste(tile,(x0+j*(t+gap),y0))
        d.text((x0,y0+t+2),r['name'],fill=(235,235,235),font=font)
        d.text((x0,y0+t+15),f"SSIM {r['ssim']:.4f}   MSE {r['mse']:.5f}   max err {r['max_err']:.2f}",fill=(170,190,230),font=font)
    im.save(path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--corpus',type=Path,default=Path.home()/'omniglotProject/data/corpus32');ap.add_argument('--seed',type=int,default=0);a=ap.parse_args()
    cfg=json.loads((a.run/'config.json').read_text());grid=cfg['latent_grid'][0];rng=np.random.default_rng(a.seed)
    model=Autoencoder(grid);model.load_state_dict(torch.load(a.run/'best.pt',map_location='cpu',weights_only=True)['model']);model.eval()
    items=probes(rng)+corpus_probes(a.run,a.corpus,rng);x=torch.from_numpy(np.stack([v for _,v in items]))[:,None]
    assert x.shape[1:]==(1,32,32) and 0<=x.min() and x.max()<=1
    with torch.no_grad():
        tokens=model.encode_tokens(x);y=model.decode_tokens(tokens);assert torch.allclose(y,model(x)[0],atol=1e-5)
        s=ssim(y,x).numpy();mse=((y-x)**2).flatten(1).mean(1).numpy();mx=(y-x).abs().flatten(1).amax(1).numpy()
    rows=[dict(name=n,x=x[i,0].numpy(),y=y[i,0].numpy(),ssim=float(s[i]),mse=float(mse[i]),max_err=float(mx[i]),distinct_tokens=int(tokens[i].unique().numel())) for i,(n,_) in enumerate(items)]
    a.out.mkdir(parents=True,exist_ok=True);sheet(rows,a.out/'sheet.png')
    np.savez_compressed(a.out/'images.npz',names=np.array([r['name'] for r in rows]),original=x[:,0].numpy(),reconstructed=y[:,0].numpy(),tokens=tokens.numpy())
    table=[{k:v for k,v in r.items() if k not in ('x','y')} for r in rows]
    (a.out/'results.json').write_text(json.dumps(dict(run=str(a.run),grid=grid,loss=cfg.get('loss_name','mse'),ssim='padded, as in training',probes=table),indent=1))
    for r in table:print(f"{r['name']:32s} ssim {r['ssim']:.4f}  mse {r['mse']:.5f}  max_err {r['max_err']:.2f}  distinct_tokens {r['distinct_tokens']}")

if __name__=='__main__':main()
