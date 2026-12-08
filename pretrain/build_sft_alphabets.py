"""Omniglot alphabet fine-tuning (SFT) set for the image language model, as a spark-gpt document cache. No GPU.

One document is --images (14) DIFFERENT characters of ONE background alphabet, one drawing each: BOS, the 14 images, EOS =
1,822 tokens. Every image has its own random position order, as in the pretraining documents. No character repeats inside a
document, so every image after the first is "a character of this script that has not been shown yet": the stream
generate_style.py samples from. 14 is the size of the smallest background alphabets (Blackfoot, Ojibwe), which therefore
always show all their characters.

Per document: the alphabet is drawn with probability proportional to its number of characters (so every character is used
about equally often), then 14 of its characters without replacement in a random order, then one of each character's 20
drawings uniformly. --docs 52,000 documents: 728,000 image slots, about 38 per drawing (the pair set also uses each drawing
38 times), 94,744,000 tokens, 46,592,000 scored code tokens. Images as drawn (no warps).

Only the Omniglot BACKGROUND set is used; see build_sft_omniglot.py for the split and the check against the one-shot trials.

  python build_sft_alphabets.py            # -> ~/omniglotProject/data/sft_omniglot_alphabets/train"""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import docs as D,build_corpus as B
from eval_omniglot import stream
from build_sft_omniglot import alphabets

def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=home/'data/sft_omniglot_alphabets/train');p.add_argument('--docs',type=int,default=52000);p.add_argument('--images',type=int,default=14)
    p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz');p.add_argument('--codes',type=Path,default=home/'data/heldout/lm_eval/sketch50m_10b/omniglot_codes.npy');p.add_argument('--raw',type=Path,default=home/'data/raw/omniglot')
    p.add_argument('--oneshot',type=Path,default=home/'data/heldout/oneshot/all_runs.zip');p.add_argument('--autoencoder',default='masked_w4_aug_ft2_seed0');p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    og=np.load(a.omniglot);labels=og['labels'].astype(np.int64);classes=[str(c) for c in og['classes']];codes=np.load(a.codes).astype(np.int64);assert codes.shape==(len(labels),D.POSITIONS) and codes.max()<D.CODES
    bg=alphabets(a.raw/'images_background.zip');ev=alphabets(a.raw/'images_evaluation.zip');assert len(bg)==30 and len(ev)==20 and not bg&ev and {c.split('/')[0] for c in classes}==bg|ev
    alph=np.array([c.split('/')[0] for c in classes]);names=sorted(bg);chars=[np.flatnonzero(alph==v) for v in names];size=np.array([len(c) for c in chars]);assert size.sum()==964 and size.min()>=a.images
    members=np.full((len(classes),20),-1);n,M=a.docs,a.images
    for c in chars:
        for k in c:members[k]=np.flatnonzero(labels==k)
    rng=np.random.default_rng([a.seed,n,M,3]);which=rng.choice(len(names),n,p=size/size.sum());cls=np.stack([rng.choice(chars[w],M,replace=False) for w in which]);img=members[cls,rng.integers(0,20,(n,M))]
    order=rng.random((n,M,D.POSITIONS)).argsort(-1);toks=stream(codes[img],order,True);L=toks.shape[1];assert L==2+M*D.IMAGE_TOKENS
    # checks: one alphabet per document, no character twice, background only, reads back to the same codes and orders
    assert (img>=0).all() and (labels[img]==cls).all() and (alph[cls]==np.array(names)[which][:,None]).all() and all(len(set(r))==M for r in cls.tolist())
    back,ob=D.parse(toks[:,1:-1].reshape(-1));assert (back.reshape(n,M,-1)==codes[img]).all() and (ob.reshape(order.shape)==order).all() and (toks[:,0]==B.BOS).all() and (toks[:,-1]==B.EOS).all()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fsq_ae'));from omniglot_oneshot import load_runs,to32            # the 800 one-shot trial images, converted like the held-out set
    trial={to32(v).tobytes() for tr,te,_ in load_runs(a.oneshot) for v in np.concatenate([tr,te])};used={v.tobytes() for v in og['images'][np.unique(img)]};assert not trial&used,'a one-shot trial image is in the SFT set'
    a.out.mkdir(parents=True,exist_ok=True);nm=B.names(0);raw=toks.tobytes();(a.out/nm['tokens']).write_bytes(raw);(np.arange(n+1,dtype=np.int64)*L).tofile(a.out/nm['offsets']);np.zeros(n,np.int32).tofile(a.out/nm['bytes'])
    np.savez(a.out/'documents.npz',alphabet=which,alphabet_names=np.array(names),characters=cls,images=img,order=order.astype(np.uint8));sha=hashlib.sha256(raw).hexdigest();uses=np.bincount(img.reshape(-1),minlength=len(labels))[np.isin(labels,np.concatenate(chars))]
    sel=dict(kind='omniglot background, different characters of one alphabet per document, one drawing each',documents=n,characters_per_document=M,alphabet_weight='number of characters',seed=a.seed,warps='none, every image as drawn',
        position_order='one per image',alphabets=names,excluded_alphabets=sorted(ev),autoencoder=a.autoencoder,codes_file=str(a.codes),codes_sha256=hashlib.sha256(a.codes.read_bytes()).hexdigest(),omniglot_sha256=hashlib.sha256(a.omniglot.read_bytes()).hexdigest())
    man=dict(format=B.FORMAT,tokenizer=B.TOKENIZER,source=dict(kind='image documents',files=[dict(name=nm['tokens'],bytes=len(raw),sha256=sha)]),selection=sel,
        filter_stats=dict(image_slots=n*M,slots_as_drawn=n*M,slots_warped=0),docs=n,tokens=n*L,loss_tokens=n*(L-1),text_bytes=0,shards=[dict(tokens=nm['tokens'],offsets=nm['offsets'],bytes=nm['bytes'],docs=n,tokens_count=n*L,text_bytes=0)])
    (a.out/nm['info']).write_text(json.dumps(dict(shard=0,docs=n,tokens_count=n*L,sha256=sha),indent=1)+'\n');(a.out/'manifest.json').write_text(json.dumps(man,indent=1)+'\n')
    print(json.dumps(dict(out=str(a.out),docs=n,tokens_per_doc=L,tokens=n*L,scored_tokens=n*M*D.POSITIONS,alphabets=len(names),images_used=int((uses>0).sum()),uses_per_drawing=dict(mean=round(float(uses.mean()),1),min=int(uses.min()),max=int(uses.max())),
        documents_per_alphabet=dict(min=int(np.bincount(which,minlength=len(names)).min()),max=int(np.bincount(which,minlength=len(names)).max())),oneshot_trial_images_in_set=len(trial&used),sha256=sha),indent=1))
if __name__=='__main__':main()
