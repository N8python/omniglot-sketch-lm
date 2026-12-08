"""Draw documents as contact sheets: the corpus images of a document in reading order (left to right, top to bottom), each
labelled with its source and class. Classes that occur more than once in the document get a coloured frame, one colour per class;
classes that occur once get a grey frame. By default it draws the raw corpus images, so no autoencoder is needed. With --decode it
instead builds each document's real token stream (drawn or warped version per image, as the language model will see it), parses
it back and decodes it with the autoencoder, so the sheet shows exactly what the tokens contain.

  python show_docs.py ~/omniglotProject/data/pretrain_v1 --docs 0 1 2 3 --out sheet.png
  python show_docs.py ~/omniglotProject/data/pretrain_v1 --docs 0 4 --decode ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out sheet.png"""
import argparse,colorsys,glob,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from docs import Documents,tokens,parse

def font(text,size):
    cjk=any(ord(ch)>=0x2E80 for ch in text);paths=glob.glob('/usr/share/fonts/**/NotoSansCJK-Regular.ttc',recursive=True)+glob.glob('/usr/share/fonts/**/NotoSerifCJK-*.ttc',recursive=True) if cjk else glob.glob('/usr/share/fonts/**/DejaVuSans.ttf',recursive=True)
    return ImageFont.truetype(paths[0],size) if paths else ImageFont.load_default(size=size)
def panel(doc,i,pics,classes,sources,scale=3,cols=8,note=''):
    cell=32*scale+8;lab=30;n=len(doc['images']);rows=-(-n//cols);W=cols*(cell+6)+6;H=34+rows*(cell+lab);im=Image.new('RGB',(W,H),(18,18,18));d=ImageDraw.Draw(im)
    ids,counts=np.unique(doc['class_id'],return_counts=True);rep=[c for c,k in zip(ids,counts) if k>1];colour={c:tuple(int(255*v) for v in colorsys.hsv_to_rgb(j/max(len(rep),1),.75,1.)) for j,c in enumerate(rep)}
    srcs=sorted({sources[s] for s in doc['source']});head=f"doc {i}   {doc['kind']}   {len(ids)} classes, {len(rep)} repeated{note}   sources: {', '.join(srcs)}"
    d.text((8,8),head if len(head)<125 else head[:122]+'...',fill=(235,235,235),font=font(head,15))
    for j,(g,c) in enumerate(zip(doc['images'],doc['class_id'])):
        x=6+(j%cols)*(cell+6);y=34+(j//cols)*(cell+lab);d.rectangle([x,y,x+cell-1,y+cell-1],fill=colour.get(c,(70,70,70)))
        im.paste(Image.fromarray(pics[j]).resize((32*scale,)*2,Image.NEAREST),(x+4,y+4))
        name=classes[c]['name'];name=name if len(name)<=11 else name[:10]+'…';t=f"{classes[c]['source'][:7]} {name}"+('' if not note else ' ·' if doc['version'][j]==0 else f" w{doc['version'][j]}");d.text((x+1,y+cell+2),t,fill=colour.get(c,(150,150,150)),font=font(t,11))
    return im
def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--docs',type=int,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--split',default='train')
    p.add_argument('--corpus',type=Path,default=Path.home()/'omniglotProject/data/corpus32');p.add_argument('--across',type=int,default=2);p.add_argument('--decode',type=Path,default=None,help='autoencoder run: draw the decoded token stream');p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    docs=Documents(a.root,a.split,seed=a.seed);images=np.load(a.corpus/'images.npy',mmap_mode='r');classes=json.loads((a.root/'classes.json').read_text());sources=json.loads((a.root/'meta.json').read_text())['sources']
    if a.decode:
        import torch;sys.path.insert(0,str(a.decode.resolve().parents[1]));from model import RevealAutoencoder
        cfg=json.loads((a.decode/'config.json').read_text());model=RevealAutoencoder(cfg['latent_grid'][0],cfg.get('width',1));model.load_state_dict(torch.load(a.decode/'best.pt',map_location='cpu',weights_only=True)['model']);model.eval()
        table=np.load(a.root/'tokens.npy',mmap_mode='r');assert json.loads((a.root/'tokens_meta.json').read_text())['autoencoder']==a.decode.name,'decode with the autoencoder that made the tokens'
        def pics(d):
            with torch.inference_mode():return list((model.decode_tokens(torch.from_numpy(parse(tokens(d,table))[0].astype(np.int64)))[:,0]*255).round().byte().numpy())
    else:pics=lambda d:[np.asarray(images[int(g)]) for g in d['images']]
    ds=[docs.document(i) for i in a.docs];ps=[panel(d,i,pics(d),classes,sources,note='   decoded from tokens (· as drawn, wN warped version)' if a.decode else '') for d,i in zip(ds,a.docs)];w=max(q.width for q in ps);h=max(q.height for q in ps);rows=-(-len(ps)//a.across)
    sheet=Image.new('RGB',(a.across*(w+14)-14,rows*(h+14)-14),(0,0,0))
    for j,q in enumerate(ps):sheet.paste(q,((j%a.across)*(w+14),(j//a.across)*(h+14)))
    a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print(a.out,sheet.size)
if __name__=='__main__':main()
