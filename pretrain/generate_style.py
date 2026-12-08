"""New characters in the style of a script: several characters of one Omniglot alphabet are in context, the model draws the next image.

The stream is a document like the pretraining ones: BOS, --context whole images (one drawing each of --context DIFFERENT
characters of the alphabet, every image in its own random position order), then IMG_START and the new image's 64 (position,
code) pairs, filled in a random order, one code per step, drawn at --temperature (--min-p and --cfg as in generate_oneshot.py;
the no-context side of --cfg is BOS, IMG_START alone). Nothing tells the pretrained model to draw a character that is not in
context: its documents held several classes of one source, each repeated, so it may also redraw one of the characters shown.
The alphabet SFT model (build_sft_alphabets.py) was trained on documents of up to 14 different characters, never a repeat.

Default: the --samples images of an alphabet are INDEPENDENT, each sees only the real context images.
--sequential: one document per alphabet; every finished image is closed with IMG_END and stays in context, so image i sees
the real context images and generated images 1..i-1. Keep --context + --samples <= 14 for the alphabet SFT model.

Alphabets default to the seven invented scripts of the Omniglot EVALUATION set (never trained on). The alphabet's other
characters are kept out of the context; up to --heldout of them are shown on the sheet for comparison (none are left when
--context is the whole alphabet, e.g. 20 for Angelic). More than 13 context images is longer than any SFT document.

Sheet, one row per alphabet: the context drawings (small), --samples generated images, real characters the model was not shown (small).

  python generate_style.py ~/omniglotProject/spark-gpt/checkpoints/sketch50m_10b ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/sheets/style_generation.png"""
import argparse
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw
import docs as D,build_corpus as B
from eval_omniglot import LM,load_ae,encode,stream,orders
from build_sft_omniglot import alphabets
from complete_image import next_code_logits

INVENTED=['Angelic','Atemayar_Qelisayer','Atlantean','Aurek-Besh','Keble','Tengwar','ULOG']
def logits(lm,seqs,pos,chunk=16):return torch.cat([next_code_logits(lm,torch.cat([seqs[i:i+chunk],pos[i:i+chunk,None]],1)).cpu() for i in range(0,len(seqs),chunk)])
def draw(lm,a,seqs,rng,gen):
    """seqs int64 [n,L] on the device, each ending in IMG_START -> the new image's codes [n,64], seqs with its 128 tokens appended, guidance gain per step."""
    n,P=len(seqs),D.POSITIONS;order=torch.from_numpy(orders(rng,n));useq=torch.tensor([[B.BOS,D.IMG_START]],dtype=torch.int64).repeat(n,1).to(a.device);out=torch.full((n,P),-1,dtype=torch.int64);rows=torch.arange(n);gain=[]
    for j in range(P):
        pos=order[:,j];pt=(D.POS0+pos).to(a.device);lg=torch.log_softmax(logits(lm,seqs,pt),-1)
        if a.cfg!=1:lu=torch.log_softmax(logits(lm,useq,pt),-1);gain.append((torch.softmax(lu+a.cfg*(lg-lu),-1)*(lg-lu)).sum(-1));lg=lu+a.cfg*(lg-lu)
        if a.min_p>0:lg=lg.masked_fill(lg<lg.max(-1,keepdim=True).values+np.log(a.min_p),float('-inf'))
        k=torch.multinomial(torch.softmax(lg/a.temperature,-1),1,generator=gen)[:,0];out[rows,pos]=k;new=torch.stack([D.POS0+pos,k],1).to(a.device);seqs=torch.cat([seqs,new],1);useq=torch.cat([useq,new],1)
    assert (out>=0).all();return out,seqs,gain
def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('ae',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--alphabets',nargs='*',default=INVENTED)
    p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz');p.add_argument('--raw',type=Path,default=home/'data/raw/omniglot');p.add_argument('--context',type=int,default=10)
    p.add_argument('--samples',type=int,default=6);p.add_argument('--heldout',type=int,default=10);p.add_argument('--temperature',type=float,default=1.);p.add_argument('--min-p',type=float,default=0.);p.add_argument('--cfg',type=float,default=1.)
    p.add_argument('--sequential',action='store_true',help='every generated image stays in context for the next ones');p.add_argument('--seed',type=int,default=0);p.add_argument('--device',default='cuda');a=p.parse_args()
    lm=LM(a.run,a.device);ae=load_ae(a.ae,a.root,a.device);og=np.load(a.omniglot);labels=og['labels'];classes=[str(c) for c in og['classes']];rng=np.random.default_rng([a.seed,17]);gen=torch.Generator().manual_seed(a.seed)
    ev=alphabets(a.raw/'images_evaluation.zip');assert set(a.alphabets)<=ev,'evaluation alphabets only';alph=np.array([c.split('/')[0] for c in classes]);A,K,V,P=len(a.alphabets),a.context,a.samples,D.POSITIONS
    one=lambda k:int(rng.choice(np.flatnonzero(labels==k)));ctx=[];held=[]
    for v in a.alphabets:ks=rng.permutation(np.flatnonzero(alph==v));assert len(ks)>=K;ctx.append([one(k) for k in ks[:K]]);held.append([one(k) for k in ks[K:K+a.heldout]])
    ctx=np.array(ctx);codes=encode(ae,og['images'][ctx.reshape(-1)],a.device).reshape(A,K,P);col=lambda n,t:torch.full((n,1),t,dtype=torch.int64,device=a.device);start=lambda c:torch.cat([torch.from_numpy(stream(c,orders(rng,len(c),K),False).astype(np.int64)).to(a.device),col(len(c),D.IMG_START)],1)
    if a.sequential:                                                                                                                                        # one growing document per alphabet
        seqs=start(codes);out=[];gain=[]
        for i in range(V):o,seqs,g=draw(lm,a,seqs,rng,gen);out.append(o);gain+=g;seqs=torch.cat([seqs,col(A,D.IMG_END),col(A,D.IMG_START)],1)
        out=torch.stack(out,1);assert seqs.shape[1]==1+(K+V)*D.IMAGE_TOKENS+1
    else:out,seqs,gain=draw(lm,a,start(codes.repeat(V,0)),rng,gen);out=out.reshape(A,V,P);assert seqs.shape[1]==1+K*D.IMAGE_TOKENS+D.IMAGE_TOKENS-1                    # row g*V+i: alphabet g, sample i
    same=(out[:,:,None]==torch.from_numpy(codes)[:,None]).float().mean(-1)                                                                                     # [A,V,K]: share of positions with the same code as a context image
    print('share of positions where a generated image has the same code as a context image: mean %.3f; highest per sample, by alphabet:'%same.mean())
    for g,v in enumerate(a.alphabets):print(f'  {v}: '+' '.join(f'{x:.2f}' for x in same[g].max(-1).values.tolist()))
    pair=(out[:,:,None]==out[:,None]).float().mean(-1);off=~torch.eye(V,dtype=torch.bool);print('share of positions where two generated images of an alphabet have the same code: mean %.3f, highest by alphabet: %s'%(pair[:,off].mean(),' '.join(f'{pair[g][off].max():.2f}' for g in range(A))))
    if gain:print(f'guided mean of log p(code | context) - log p(code | no context): {torch.stack(gain).mean():.2f} nats per code')
    with torch.no_grad():img=(ae.decode_tokens(out.reshape(A*V,P).to(a.device)).clamp(0,1)[:,0].cpu().numpy()*255).astype(np.uint8).reshape(A,V,32,32)
    sm=64;sg=4;big=128;gap=8;sep=18;top=20;lab=14;bh=2*sm+sg;half=lambda n:(n+1)//2;bw=lambda n:half(n)*(sm+sg)-sg;up=lambda v,s:Image.fromarray(v).resize((s,s),Image.NEAREST)
    x1=gap+bw(K)+sep;x2=x1+V*(big+gap)-gap+sep;W=x2+bw(a.heldout)+gap;pitch=lab+bh+gap;H=top+A*pitch;sheet=Image.new('L',(W,H),24);dr=ImageDraw.Draw(sheet)
    dr.text((gap,4),f'in context: {K} characters',fill=200);dr.text((x1,4),'generated, left to right, each sees the ones before it' if a.sequential else 'generated, independent samples',fill=200);dr.text((x2,4),'real characters of the script, not shown to the model',fill=200)
    for g,v in enumerate(a.alphabets):
        y=top+g*pitch;dr.text((gap,y),v.replace('_',' '),fill=150);y+=lab
        for i,m in enumerate(ctx[g]):sheet.paste(up(og['images'][m],sm),(gap+(i%half(K))*(sm+sg),y+(i//half(K))*(sm+sg)))
        for i in range(V):sheet.paste(up(img[g,i],big),(x1+i*(big+gap),y+(bh-big)//2))
        for i,m in enumerate(held[g]):sheet.paste(up(og['images'][m],sm),(x2+(i%half(a.heldout))*(sm+sg),y+(i//half(a.heldout))*(sm+sg)))
    a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size)
if __name__=='__main__':main()
