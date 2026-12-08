"""Paper figure: new characters in the style of an alphabet, sampled by the language model from characters in context.

The generation is generate_style.py's independent-sample mode with the same random draws, so at the same --seed, --context,
--samples and --heldout it shows the same context drawings and the same samples as that script's sheet: per alphabet, one
drawing each of --context different characters (every image in its own random position order), then --samples new images,
each sampled given only those real characters, with classifier-free guidance --cfg against the new image with no context,
--min-p on the guided distribution, temperature 1. Alphabets default to the seven invented scripts of the Omniglot
EVALUATION set. One row per alphabet: the context drawings (small, two rows), then the samples.

  python figure_style.py ~/omniglotProject/spark-gpt/checkpoints/sketch50m_10b ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/sheets/figure_style_generation.png"""
import argparse,glob
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
import docs as D
from eval_omniglot import LM,load_ae,encode,stream,orders
from build_sft_omniglot import alphabets
from generate_style import INVENTED,draw

def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('ae',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--alphabets',nargs='*',default=INVENTED)
    p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz');p.add_argument('--raw',type=Path,default=home/'data/raw/omniglot');p.add_argument('--context',type=int,default=20)
    p.add_argument('--samples',type=int,default=6);p.add_argument('--heldout',type=int,default=6,help='not drawn; only keeps the random draws those of generate_style.py --heldout');p.add_argument('--temperature',type=float,default=1.);p.add_argument('--min-p',type=float,default=.05);p.add_argument('--cfg',type=float,default=3.)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--device',default='cuda');a=p.parse_args()
    lm=LM(a.run,a.device);ae=load_ae(a.ae,a.root,a.device);og=np.load(a.omniglot);labels=og['labels'];classes=[str(c) for c in og['classes']];rng=np.random.default_rng([a.seed,17]);gen=torch.Generator().manual_seed(a.seed)
    ev=alphabets(a.raw/'images_evaluation.zip');assert set(a.alphabets)<=ev,'evaluation alphabets only';alph=np.array([c.split('/')[0] for c in classes]);A,K,V,P=len(a.alphabets),a.context,a.samples,D.POSITIONS
    one=lambda k:int(rng.choice(np.flatnonzero(labels==k)));ctx=[]
    for v in a.alphabets:ks=rng.permutation(np.flatnonzero(alph==v));assert len(ks)>=K;ctx.append([one(k) for k in ks[:K]]);[one(k) for k in ks[K:K+a.heldout]]            # the held-out draws are made and dropped, as generate_style.py makes them
    ctx=np.array(ctx);codes=encode(ae,og['images'][ctx.reshape(-1)],a.device).reshape(A,K,P);c=codes.repeat(V,0)
    seqs=torch.cat([torch.from_numpy(stream(c,orders(rng,len(c),K),False).astype(np.int64)).to(a.device),torch.full((len(c),1),D.IMG_START,dtype=torch.int64,device=a.device)],1)
    out,_,gain=draw(lm,a,seqs,rng,gen);out=out.reshape(A,V,P);same=(out[:,:,None]==torch.from_numpy(codes)[:,None]).float().mean(-1)
    print('alphabets, top to bottom:',a.alphabets);print('share of positions where a generated image has the same code as a context image: mean %.3f'%same.mean())
    if gain:print(f'guided mean of log p(code | context) - log p(code | no context): {torch.stack(gain).mean():.2f} nats per code')
    with torch.no_grad():img=(ae.decode_tokens(out.reshape(A*V,P).to(a.device)).clamp(0,1)[:,0].cpu().numpy()*255).round().astype(np.uint8).reshape(A,V,32,32)
    f=glob.glob('/usr/share/fonts/**/DejaVuSans.ttf',recursive=True);font=ImageFont.truetype(f[0],20) if f else ImageFont.load_default(size=20)
    sm=64;sg=4;big=128;gap=8;sep=30;head=40;m=8;rg=16;half=(K+1)//2;bw=half*(sm+sg)-sg;bh=2*sm+sg;wg=V*(big+gap)-gap;x1=m+bw+sep;W=x1+wg+m;H=head+A*(bh+rg)-rg+m
    sheet=Image.new('RGB',(W,H),'white');dr=ImageDraw.Draw(sheet);up=lambda v,s:Image.fromarray(v).resize((s,s),Image.NEAREST)
    for x0,w,text in ((m,bw,f'Context: {K} characters of the alphabet'),(x1,wg,'New characters sampled by the model')):
        dr.text((x0+w/2-dr.textlength(text,font=font)/2,4),text,fill='black',font=font);dr.line([x0,head-8,x0+w-1,head-8],fill='#888888',width=2)
    for g in range(A):
        y=head+g*(bh+rg)
        for i,k in enumerate(ctx[g]):sheet.paste(up(og['images'][k],sm),(m+(i%half)*(sm+sg),y+(i//half)*(sm+sg)))
        for i in range(V):sheet.paste(up(img[g,i],big),(x1+i*(big+gap),y+(bh-big)//2))
    a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size)
if __name__=='__main__':main()
