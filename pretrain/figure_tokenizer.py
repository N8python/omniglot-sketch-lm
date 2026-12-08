"""Paper figure: (a) the FSQ autoencoder, (b) one corpus image as the language model's token sequence.

The image is a real training image; its codes are the autoencoder's (checked against the corpus token table), the
reconstruction is decoded from those codes, and the sequence is docs.tokens() for one random position order (--seed).

  python figure_tokenizer.py ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/sheets/figure_tokenizer.png"""
import argparse,json
from pathlib import Path
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch
import docs as D
from eval_omniglot import load_ae,encode

INK='#222222';ENC='#c9daf0';DEC='#cfe8cf';FSQ='#f8cf9c';POS='#cfe2f3';CODE='#fde3c3';SPEC='#dddddd';HI='#d62728'
def box(ax,x,y,w,h,fc,lw=.6,ec=INK):ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.35',fc=fc,ec=ec,lw=lw))
def arrow(ax,x0,x1,y):ax.annotate('',xy=(x1,y),xytext=(x0,y),arrowprops=dict(arrowstyle='-|>',lw=.7,color=INK,shrinkA=0,shrinkB=0,mutation_scale=6))
def picture(ax,im,x,y,s):ax.imshow(im,cmap='gray',vmin=0,vmax=1,extent=[x,x+s,y,y+s],interpolation='nearest',zorder=1);ax.add_patch(Rectangle((x,y),s,s,fc='none',ec=INK,lw=.6,zorder=3))
def cell(x,y,s,p):return x+(p%8)*s/8,y+s-(p//8+1)*s/8                                                  # lower-left corner of position p (row*8+col, row 0 at the top)
def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('ae',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,default=home/'data/pretrain_v1')
    p.add_argument('--corpus',type=Path,default=home/'data/corpus32');p.add_argument('--source',default='kanjivg');p.add_argument('--name',default='あ');p.add_argument('--pick',type=int,default=0);p.add_argument('--seed',type=int,default=0);p.add_argument('--dpi',type=int,default=300);a=p.parse_args()
    classes=json.loads((a.root/'classes.json').read_text());ix=np.load(a.root/'index.npz');cid=[c['id'] for c in classes if c['source']==a.source and c['name']==a.name];assert len(cid)==1,cid
    idx=int(np.flatnonzero((ix['class_id']==cid[0])&(ix['split']==D.SPLITS['train']))[a.pick]);img=np.asarray(np.load(a.corpus/'images.npy',mmap_mode='r')[idx]);ae=load_ae(a.ae,a.root,'cpu');codes=encode(ae,img[None],'cpu')[0]
    assert (codes==np.load(a.root/'tokens.npy',mmap_mode='r')[idx,0]).all(),'not the codes in the corpus token table'
    with torch.inference_mode():rec=ae.decode_tokens(torch.from_numpy(codes[None]))[0,0].clamp(0,1).numpy()
    order=np.random.default_rng(a.seed).permutation(D.POSITIONS);s=D.tokens(dict(order=order[None],images=[0],version=[0]),codes[None]).astype(int);c2,o2=D.parse(s);assert (c2[0]==codes).all() and (o2[0]==order).all() and len(s)==D.IMAGE_TOKENS
    pairs=[(s[1+2*j]-D.POS0,s[2+2*j]) for j in range(D.POSITIONS)];img=img/255.
    fig=plt.figure(figsize=(7.2,5.04));ax=fig.add_axes([0,0,1,1]);ax.set_axis_off();T=lambda x,y,t,size=6.5,ha='center',va='center',**k:ax.text(x,y,t,fontsize=size,ha=ha,va=va,color=k.pop('color',INK),**k)
    # (a) the autoencoder
    yc=54;T(0,68.3,'(a) Autoencoder',8.5,'left',weight='bold');picture(ax,img,0,yc-5,10);T(5,yc-6.6,'input, 32×32');x=10
    def stage(x,w,h,fc,top,bottom,inside=''):
        arrow(ax,x+.4,x+1.9,yc);box(ax,x+2.3,yc-h/2,w,h,fc);T(x+2.3+w/2,yc+h/2+1.3,top);T(x+2.3+w/2,yc-h/2-1.4,bottom);T(x+2.3+w/2,yc,inside,6.5,weight='bold');return x+2.3+w
    e0=x+2.3;x=stage(x,6,17,ENC,'128','32×32');x=stage(x,6,11.5,ENC,'256','16×16');x=stage(x,6,7.5,ENC,'512','8×8');x=stage(x,2.2,7.5,ENC,'5','');T((e0+x)/2,66,'Encoder (8.8M parameters)',7)
    x=stage(x,6,7.5,FSQ,'','','FSQ');arrow(ax,x+.4,x+1.9,yc);g=x+2.3;ax.imshow(codes.reshape(8,8),cmap='YlGnBu',extent=[g,g+8,yc-4,yc+4],interpolation='nearest',alpha=.75,zorder=1)
    for k in range(9):ax.plot([g+k,g+k],[yc-4,yc+4],color=INK,lw=.3,zorder=2);ax.plot([g,g+8],[yc-4+k,yc-4+k],color=INK,lw=.3,zorder=2)
    T(g+4,yc+5.3,'8×8 codes');T(g+4,yc-5.4,'4,375 values each');x=g+8;d0=x+2.3;x=stage(x,6,7.5,DEC,'512','8×8');x=stage(x,6,11.5,DEC,'256','16×16');x=stage(x,6,17,DEC,'128','32×32');T((d0+x)/2,66,'Decoder (7.7M parameters)',7)
    arrow(ax,x+.4,x+1.9,yc);picture(ax,rec,x+2.3,yc-5,10);T(x+7.3,yc-6.6,'reconstruction');W=x+12.3
    T(0,42.4,'Numbers above the blocks are channels. Encoder stages: a 3×3 convolution (first stage) or a 4×4 stride-2 convolution, then a residual block; a 1×1 convolution gives the',5.6,'left')
    T(0,40.4,'5 latent channels. Decoder stages: 2× nearest-neighbour upsampling (after the first), a 3×3 convolution, a residual block. FSQ rounds the 5 channels to 7, 5, 5, 5, 5 levels.',5.6,'left')
    # (b) one image as tokens
    S=22;y0=8.5;T(0,35.6,'(b) One image as a token sequence',8.5,'left',weight='bold');picture(ax,img,0,y0,S);gx=28
    for k in range(1,8):ax.plot([k*S/8,k*S/8],[y0,y0+S],color='#8a8a8a',lw=.35,zorder=2);ax.plot([0,S],[y0+k*S/8,y0+k*S/8],color='#8a8a8a',lw=.35,zorder=2)
    arrow(ax,S+.8,gx-.8,y0+S/2);T(S/2,y0-1.6,'image, with its 8×8 grid of cells');T(gx+S/2,y0-1.6,'code at each position (0 to 4,374)');ax.add_patch(Rectangle((gx,y0),S,S,fc='white',ec=INK,lw=.6,zorder=1))
    for k in range(1,8):ax.plot([gx+k*S/8,gx+k*S/8],[y0,y0+S],color='#b0b0b0',lw=.35,zorder=2);ax.plot([gx,gx+S],[y0+k*S/8,y0+k*S/8],color='#b0b0b0',lw=.35,zorder=2)
    for q in range(D.POSITIONS):cx,cy=cell(gx,y0,S,q);T(cx+S/16,cy+S/16-.15,str(codes[q]),4.6,zorder=4)
    for j,(q,_) in enumerate(pairs[:3]):
        for bx in (0,gx):cx,cy=cell(bx,y0,S,q);ax.add_patch(Rectangle((cx,cy),S/8,S/8,fc='none',ec=HI,lw=1.1,zorder=5))
        cx,cy=cell(gx,y0,S,q);T(cx+.45,cy+S/8-.55,str(j+1),3.8,color=HI,weight='bold',zorder=6)
    tx=55.5;wp,wc,ws,gap,h=4.2,5.0,6.8,.8,3.2;T(tx,y0+S+1.6,'token sequence: 130 tokens',6.5,'left')
    def tok(x,y,w,t,fc):box(ax,x,y-h/2,w,h,fc,.5);T(x+w/2,y-.1,t,5.6);return x+w
    def row(y,items,x=tx,first=None):
        for j,it in enumerate(items):
            if it in ('<img>','</img>'):x=tok(x,y,ws,it,SPEC)+gap
            else:
                if first is not None and first+j<=3:T(x+(wp+wc)/2,y+h/2+.9,str(first+j),4.4,color=HI,weight='bold')
                x=tok(tok(x,y,wp,f'p{it[0]}',POS),y,wc,str(it[1]),CODE)+gap
    rows=[y0+S-1.9,y0+S-6.3,y0+S-13.5];row(rows[0],['<img>']+pairs[:3],first=0);row(rows[1],pairs[3:7]);T(tx+19.6,y0+S-9.9,f'⋯   {D.POSITIONS-10} more pairs   ⋯',6.2);row(rows[2],pairs[-3:]+['</img>'])
    for k,(fc,t) in enumerate([(SPEC,'image start and end'),(POS,'position token: which of the 64 cells (row × 8 + column)'),(CODE,'code token: the code at that cell; the loss is computed on these only')]):
        yy=y0+3.9-k*2.7;box(ax,tx,yy-.9,1.8,1.8,fc,.5);T(tx+2.6,yy-.05,t,5.4,'left')
    ax.set_xlim(-.6,W+.6);ax.set_ylim(5.2,70);ax.set_aspect('equal');a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=a.dpi,bbox_inches='tight',pad_inches=.03,facecolor='white');print('saved',a.out,'image',idx,'first pairs',pairs[:3],'width',W)
if __name__=='__main__':main()
