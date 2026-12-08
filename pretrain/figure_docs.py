"""Paper figure: a few documents of the pretraining corpus, as the model saw them.

Each document is read from the corpus's token file (so the warps are the ones trained on), checked against the generator
(same position orders as docs.Documents.document(i)), and its 31 images are decoded from their codes with the autoencoder.
Images are in document order, left to right, top to bottom. A class that occurs more than once in a document gets a coloured
frame, one colour per class; images of classes that occur once have no frame.

  python figure_docs.py ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --docs 1 0 4 5 --out ~/omniglotProject/sheets/figure_pretraining_documents.png"""
import argparse,glob,json
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
import docs as D,build_corpus as B
from eval_omniglot import load_ae

NAMES=dict(emnist='EMNIST',hasy='HASYv2',dhcd='DHCD',kannada='Kannada-MNIST',ahcd='AHCD',banglalekha='BanglaLekha-Isolated',quickdraw='Quick, Draw!',kanjivg='KanjiVG',mmah='Make Me a Hanzi',crohme='CROHME',detexify='Detexify',uji='UJI Pen Characters',pendigits='Pendigits')
PALETTE=['#e6194b','#3cb44b','#4363d8','#f58231','#911eb4','#42d4f4','#f032e6','#bfef45','#ffe119','#469990','#9a6324','#800000','#808000','#000075','#fabed4','#aaffc3']
def title(d,sources):
    k=len(set(d['class_id'].tolist()));s=sorted({sources[v] for v in d['source']});c='1 class' if k==1 else f'{k} classes'
    return dict(random='Random: 31 images drawn from the whole corpus',classes=f'Single source ({NAMES[s[0]]}): {c}',classes_cross=f'Cross-source: {c} from {len(s)} sources')[d['kind']]
def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('ae',type=Path);p.add_argument('--docs',type=int,nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--corpus',type=Path,default=home/'data/pretrain_10b/train');p.add_argument('--cols',type=int,default=16);p.add_argument('--scale',type=int,default=3);a=p.parse_args()
    man=json.loads((a.corpus/'manifest.json').read_text());sel=man['selection'];per=sel['shard_docs'];g=D.Documents(a.root,sel['split'],seed=sel['seed']);sources=json.loads((a.root/'meta.json').read_text())['sources'];ae=load_ae(a.ae,a.root,'cpu')
    f=glob.glob('/usr/share/fonts/**/DejaVuSans.ttf',recursive=True);font=ImageFont.truetype(f[0],26) if f else ImageFont.load_default(size=26)
    fr=4;tile=32*a.scale;cell=tile+2*fr;gap=4;head=44;sep=22;rows=-(-B.IMAGES//a.cols);W=a.cols*(cell+gap)-gap;H=len(a.docs)*(head+rows*(cell+gap)-gap+sep)-sep;sheet=Image.new('RGB',(W,H),'white');dr=ImageDraw.Draw(sheet)
    for n,i in enumerate(a.docs):
        d=g.document(i);row=np.asarray(np.memmap(a.corpus/man['shards'][i//per]['tokens'],np.uint16,'r').reshape(-1,B.DOC_TOKENS)[i%per]);assert row[0]==B.BOS and row[-1]==B.EOS
        codes,order=D.parse(row[1:-1]);assert (order==d['order']).all(),'not the document the generator describes'
        with torch.inference_mode():pic=(ae.decode_tokens(torch.from_numpy(codes.astype(np.int64))).clamp(0,1)[:,0]*255).round().byte().numpy()
        cid=d['class_id'].tolist();rep=[c for c in dict.fromkeys(cid) if cid.count(c)>1];colour={c:PALETTE[j%len(PALETTE)] for j,c in enumerate(rep)};y0=n*(head+rows*(cell+gap)-gap+sep)
        dr.text((0,y0+4),f'({chr(97+n)}) {title(d,sources)}',fill='black',font=font);print(i,d['kind'],title(d,sources),'repeated classes',len(rep))
        for j,c in enumerate(cid):
            x=(j%a.cols)*(cell+gap);y=y0+head+(j//a.cols)*(cell+gap)
            if c in colour:dr.rectangle([x,y,x+cell-1,y+cell-1],fill=colour[c])
            sheet.paste(Image.fromarray(pic[j]).resize((tile,tile),Image.NEAREST),(x+fr,y+fr))
    a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size)
if __name__=='__main__':main()
