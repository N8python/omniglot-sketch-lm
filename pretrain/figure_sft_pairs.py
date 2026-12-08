"""Paper figure: documents of the Omniglot pair fine-tuning set, two drawings of one character each.

The first --docs documents are read from the set's token file (the set is in random document order, so these are not chosen),
checked (BOS, two images, EOS; both images in the same position order; different drawings) and decoded with the autoencoder.
Each grey panel is one document: first image on the left, second on the right.

  python figure_sft_pairs.py ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/sheets/figure_sft_pairs.png"""
import argparse,json
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw
import docs as D,build_corpus as B
from eval_omniglot import load_ae

def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('ae',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--set',type=Path,default=home/'data/sft_omniglot_pairs/train')
    p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--docs',type=int,default=12);p.add_argument('--first',type=int,default=0);p.add_argument('--cols',type=int,default=6);p.add_argument('--scale',type=int,default=3);a=p.parse_args()
    man=json.loads((a.set/'manifest.json').read_text());L=2+2*D.IMAGE_TOKENS;assert man['tokens']==man['docs']*L and len(man['shards'])==1
    t=np.asarray(np.memmap(a.set/man['shards'][0]['tokens'],np.uint16,'r').reshape(-1,L)[a.first:a.first+a.docs]);assert (t[:,0]==B.BOS).all() and (t[:,-1]==B.EOS).all()
    codes,order=D.parse(t[:,1:-1].reshape(-1));codes=codes.reshape(a.docs,2,-1);order=order.reshape(a.docs,2,-1);assert (order[:,0]==order[:,1]).all(),'the two images of a document share one order';assert (codes[:,0]!=codes[:,1]).any(1).all()
    ae=load_ae(a.ae,a.root,'cpu')
    with torch.inference_mode():pic=(ae.decode_tokens(torch.from_numpy(codes.reshape(-1,D.POSITIONS).astype(np.int64))).clamp(0,1)[:,0]*255).round().byte().numpy().reshape(a.docs,2,32,32)
    tile=32*a.scale;pad=8;mid=6;gap=20;w=2*tile+mid+2*pad;h=tile+2*pad;rows=-(-a.docs//a.cols);sheet=Image.new('RGB',(a.cols*(w+gap)-gap,rows*(h+gap)-gap),'white');dr=ImageDraw.Draw(sheet)
    for i in range(a.docs):
        x=(i%a.cols)*(w+gap);y=(i//a.cols)*(h+gap);dr.rounded_rectangle([x,y,x+w-1,y+h-1],radius=8,fill='#d9d9d9')
        for j in range(2):sheet.paste(Image.fromarray(pic[i,j]).resize((tile,tile),Image.NEAREST),(x+pad+j*(tile+mid),y+pad))
    a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size,'documents',a.first,'to',a.first+a.docs-1)
if __name__=='__main__':main()
