"""Sheet of documents read back from an SFT document cache (build_sft_families.py / build_sft_alphabets.py): the token file is
parsed and every image decoded with the autoencoder (CPU), so the sheet shows what the tokens contain. One row per document.

  python show_sft_docs.py ~/omniglotProject/data/sft_families/train ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --per-block 2 --out ~/omniglotProject/sheets/sft_families_docs.png"""
import argparse
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw
import docs as D,build_corpus as B
from eval_omniglot import load_ae
from show_docs import font
def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('ae',type=Path);p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--per-block',type=int,default=2)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rng=np.random.default_rng(a.seed)
    z=np.load(a.cache/'documents.npz');fam=z['family'];names=z['family_names'];block=z['family_block'];M=z['characters'].shape[1];L=2+M*D.IMAGE_TOKENS;toks=np.memmap(a.cache/B.names(0)['tokens'],np.uint16,'r').reshape(-1,L)
    pick=[int(i) for b in dict.fromkeys(block.tolist()) for i in rng.choice(np.flatnonzero(block[fam]==b),a.per_block,replace=False)];ae=load_ae(a.ae,a.root,'cpu')
    codes,_=D.parse(np.asarray(toks[pick,1:-1]).reshape(-1).astype(np.int64))
    with torch.no_grad():img=(ae.decode_tokens(torch.as_tensor(codes)).clamp(0,1)[:,0].numpy()*255).astype(np.uint8).reshape(len(pick),M,32,32)
    s=2;cell=32*s;gap=4;lab=18;W=gap+M*(cell+gap);H=len(pick)*(lab+cell+gap)+gap;sheet=Image.new('L',(W,H),24);dr=ImageDraw.Draw(sheet)
    for r,i in enumerate(pick):
        y=gap+r*(lab+cell+gap);t=f'{block[fam[i]]}: {names[fam[i]]}   (document {i})';dr.text((gap,y),t,fill=215,font=font(t,13))
        for j in range(M):sheet.paste(Image.fromarray(img[r,j]).resize((cell,cell),Image.NEAREST),(gap+j*(cell+gap),y+lab))
    a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size)
if __name__=='__main__':main()
