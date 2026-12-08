"""Image completion with the image language model: the top half of a glyph is given, the model fills in the rest.

A glyph is tokenized by the corpus autoencoder (8x8 codes). The stream starts BOS, IMG_START, then the (position, code) pairs
of the top --rows rows (32 codes for 4 rows) in raster order. The remaining positions are then fed one at a time: the position
token goes in, the model's distribution over the 4,375 codes comes out, a code is drawn (or the most likely one taken) and
appended. The finished 64 codes are decoded to pixels by the autoencoder.

Sheet, one row per glyph: the original image, the given part (hidden half greyed), the greedy completion (most likely code at
every step, remaining positions in raster order), then --samples completions drawn at --temperature, each filling the hidden
positions in its own random order. Glyphs are Omniglot images (never seen in pretraining), one from each of --glyphs alphabets.

--order confident replaces those fixed orders: at every step the model is asked about each position still hidden, and the
one whose code distribution has the lowest entropy is committed next (greedy takes its most likely code, samples draw from it).

Note: the given codes come from encoding the whole image, and a code's receptive field reaches past its own 4x4 cell, so the
last given row carries some information about the pixels just below it.

  python complete_image.py ~/omniglotProject/spark-gpt/checkpoints/sketch50m_10b ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/sheets/completion.png"""
import argparse,sys
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw
import docs as D,build_corpus as B
from eval_omniglot import LM,load_ae,encode

@torch.no_grad()
def next_code_logits(lm,seqs):
    """seqs int64 [b,L] on the device, each ending in a position token -> float [b,4375] logits of the code that follows."""
    b,L=seqs.shape;pos=torch.arange(L,device=seqs.device).repeat(b);cu=torch.arange(b+1,dtype=torch.int32,device=seqs.device)*L
    with torch.amp.autocast(device_type='cuda',dtype=torch.bfloat16):h=lm.model(seqs.reshape(-1).contiguous(),pos,cu,L)
    return (h.view(b,L,-1)[:,-1].float()@lm.W)[:,:D.CODES]

def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('ae',type=Path);p.add_argument('--out',type=Path,default=None);p.add_argument('--gif',type=Path,default=None,help='animation of the samples being filled in, one code per frame')
    p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz');p.add_argument('--glyphs',type=int,default=10)
    p.add_argument('--samples',type=int,default=5);p.add_argument('--rows',type=int,default=4);p.add_argument('--temperature',type=float,default=1.);p.add_argument('--seed',type=int,default=0);p.add_argument('--device',default='cuda');p.add_argument('--order',choices=('fixed','confident'),default='fixed');a=p.parse_args()
    lm=LM(a.run,a.device);ae=load_ae(a.ae,a.root,a.device);og=np.load(a.omniglot);rng=np.random.default_rng([a.seed,7]);gen=torch.Generator().manual_seed(a.seed)
    alph=np.array([str(c).split('/')[0] for c in og['classes']])[og['labels']];pick=np.array([rng.choice(np.flatnonzero(alph==v)) for v in rng.choice(np.unique(alph),a.glyphs,replace=False)])
    x=og['images'][pick];codes=torch.from_numpy(encode(ae,x,a.device));G,V=a.glyphs,1+a.samples;given=a.rows*8;hidden=D.POSITIONS-given                     # V completions per glyph: greedy, then samples
    order=np.stack([np.stack([np.arange(given,D.POSITIONS)]+[given+rng.permutation(hidden) for _ in range(a.samples)]) for _ in range(G)]).reshape(G*V,hidden)   # the order the hidden positions are filled in
    greedy=(np.arange(G*V)%V==0);out=codes.repeat_interleave(V,0).clone();out[:,given:]=-1
    head=torch.empty((G*V,2+2*given),dtype=torch.int64);head[:,0]=B.BOS;head[:,1]=D.IMG_START;head[:,2::2]=D.POS0+torch.arange(given);head[:,3::2]=out[:,:given];seqs=head.to(a.device)
    N=G*V;rows=torch.arange(N);left=torch.zeros((N,D.POSITIONS),dtype=torch.bool);left[:,given:]=True;filled=[];ents=[]
    for j in range(hidden):
        if a.order=='confident':                                                                                        # ask about every position still hidden, commit the one with the sharpest distribution
            idx=left.nonzero();cand=torch.cat([seqs[idx[:,0].to(a.device)],(D.POS0+idx[:,1]).to(a.device)[:,None]],1);lg=torch.cat([next_code_logits(lm,cand[i:i+384]).cpu() for i in range(0,len(cand),384)])
            lp=torch.log_softmax(lg,-1);ent=-(lp.exp()*lp).sum(-1);E=torch.full((N,D.POSITIONS),float('inf'));E[idx[:,0],idx[:,1]]=ent;pos=E.argmin(1)
            R=torch.full((N,D.POSITIONS),-1,dtype=torch.int64);R[idx[:,0],idx[:,1]]=torch.arange(len(idx));lg=lg[R[rows,pos]];ents.append(E[rows,pos])
        else:pos=torch.from_numpy(order[:,j]);lg=next_code_logits(lm,torch.cat([seqs,(D.POS0+pos).to(a.device)[:,None]],1)).cpu()
        k=torch.multinomial(torch.softmax(lg/a.temperature,-1),1,generator=gen)[:,0];k[greedy]=lg.argmax(-1)[greedy];out[rows,pos]=k;left[rows,pos]=False;filled.append(pos)
        seqs=torch.cat([seqs,(D.POS0+pos).to(a.device)[:,None],k.to(a.device)[:,None]],1)
    filled=torch.stack(filled,1)
    if ents:
        ents=torch.stack(ents,1);r=(filled//8).float();print('row of the position filled at each step, mean over all completions:',[round(v,1) for v in r.mean(0).tolist()])
        print('entropy (nats) of the committed position at each step, mean:',[round(v,2) for v in ents.mean(0).tolist()]);print('fill order of the first greedy completion (row,col):',[(int(v)//8,int(v)%8) for v in filled[0]])
    assert (out>=0).all() and (out[:,:given]==codes.repeat_interleave(V,0)[:,:given]).all()
    with torch.no_grad():img=(ae.decode_tokens(out.to(a.device)).clamp(0,1)[:,0].cpu().numpy()*255).astype(np.uint8).reshape(G,V,32,32)
    half=x.copy();half[:,a.rows*4:]=56                                                                                                                       # hidden half greyed
    s=4;cell=32*s;gap=8;top=22;cols=2+V;W=gap+cols*(cell+gap);H=top+G*(cell+gap);sheet=Image.new('L',(W,H),24);dr=ImageDraw.Draw(sheet)
    for c,name in enumerate(['original','given','greedy']+[f'sample {i+1}' for i in range(a.samples)]):dr.text((gap+c*(cell+gap)+4,5),name,fill=200)
    up=lambda v:Image.fromarray(v).resize((cell,cell),Image.NEAREST)
    for g in range(G):
        for c,v in enumerate([x[g],half[g]]+[img[g,i] for i in range(V)]):sheet.paste(up(v),(gap+c*(cell+gap),top+g*(cell+gap)))
    print('glyphs:',[str(og['classes'][og['labels'][i]]) for i in pick])
    if a.out:a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size)
    if a.gif:                                                                                                           # original + the samples; a frame per committed code, hidden cells grey, the new cell outlined
        shown=torch.zeros((N,D.POSITIONS),dtype=torch.bool);shown[:,:given]=True;frames=[];dur=[];Wg=gap+(1+a.samples)*(cell+gap);cs=4*s
        for j in range(hidden+2):
            if 0<j<=hidden:shown[rows,filled[:,j-1]]=True
            with torch.no_grad():m=ae.pixel_mask(shown.to(a.device));im=(ae.decode_tokens(out.to(a.device),shown.to(a.device)).clamp(0,1)*m)[:,0].cpu().numpy()
            fr=(im*255).astype(np.uint8);fr[m[:,0].cpu().numpy()==0]=56;fr=fr.reshape(G,V,32,32);f=Image.new('L',(Wg,H),24);d=ImageDraw.Draw(f)
            for c,name in enumerate(['original']+[f'sample {i+1}' for i in range(a.samples)]):d.text((gap+c*(cell+gap)+4,5),name,fill=200)
            for g in range(G):
                f.paste(up(x[g]),(gap,top+g*(cell+gap)))
                for i in range(1,V):
                    x0,y0=gap+i*(cell+gap),top+g*(cell+gap);f.paste(up(fr[g,i]),(x0,y0))
                    if 0<j<=hidden:q=int(filled[g*V+i,j-1]);d.rectangle((x0+(q%8)*cs,y0+(q//8)*cs,x0+(q%8)*cs+cs-1,y0+(q//8)*cs+cs-1),outline=170)
            frames.append(f);dur.append(1200 if j==0 else 3500 if j==hidden+1 else 160)
        a.gif.parent.mkdir(parents=True,exist_ok=True);frames[0].save(a.gif,save_all=True,append_images=frames[1:],duration=dur,loop=0);print('saved',a.gif,frames[0].size,len(frames),'frames')
if __name__=='__main__':main()
