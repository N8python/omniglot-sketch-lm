"""Build the class index and split for the pretraining documents. Metadata only: no autoencoder, no GPU, a few seconds.

Writes into --out:
  index.npz     class_id int32 [N] (one id per (source, label)), source uint8 [N], split uint8 [N]
  classes.json  per class id: source, name
  meta.json     what was used and the resulting counts

Split (value in index.npz):
  0 train   everything else
  1 val     the autoencoder's validation split: images the language model never trains on, for monitoring
  2 test    the autoencoder's test split, reserved
The image-level split is the autoencoder's (--split, a run's split.npz), so no autoencoder ever trained on val or test images.
No classes are held out: Omniglot is the held-out set. It is not in the corpus and is never read here. (For the synthetic kanji
sources the autoencoder's split is by glyph, so their val and test glyphs happen to be absent from train.)

  python build_index.py --split ../fsq_ae/artifacts/masked_w4_e10_seed0/split.npz --out ~/omniglotProject/data/pretrain_v1"""
import argparse,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--corpus',type=Path,default=Path.home()/'omniglotProject/data/corpus32');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);meta=json.loads((a.corpus/'meta.json').read_text());assert 'omniglot' in meta['excluded'] and all(s['source']!='omniglot' for s in meta['sources'])
    source=np.load(a.corpus/'source.npy');label=np.load(a.corpus/'label.npy');N=len(source)
    classes=[];class_id=np.empty(N,np.int32)
    for s in meta['sources']:
        m=source==s['source_id'];class_id[m]=len(classes)+label[m];assert label[m].min()>=0 and label[m].max()<len(s['classes'])
        classes+=[dict(id=len(classes)+j,source=s['source'],name=n) for j,n in enumerate(s['classes'])]
    sp=np.load(a.split);split=np.zeros(N,np.uint8);split[sp['validation']]=1;split[sp['test']]=2
    assert len(sp['train'])+len(sp['validation'])+len(sp['test'])==N
    np.savez(a.out/'index.npz',class_id=class_id,source=source,split=split);(a.out/'classes.json').write_text(json.dumps(classes,ensure_ascii=False)+'\n')
    names=[s['source'] for s in meta['sources']];per={}
    for s in meta['sources']:
        m=source==s['source_id'];per[s['source']]=dict(classes=len(s['classes']),images={k:int((split[m]==v).sum()) for k,v in dict(train=0,val=1,test=2).items()},
            train_classes=int(len(np.unique(class_id[m&(split==0)]))))
    out=dict(corpus=str(a.corpus),image_split=str(a.split),images=N,sources=names,classes=len(classes),
        split_images={k:int((split==v).sum()) for k,v in dict(train=0,val=1,test=2).items()},per_source=per)
    (a.out/'meta.json').write_text(json.dumps(out,indent=1,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ('per_source','sources')},indent=1));[print(f'{k:12s}',v) for k,v in per.items()]
if __name__=='__main__':main()
