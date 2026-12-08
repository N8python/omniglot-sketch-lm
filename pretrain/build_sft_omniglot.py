"""Omniglot fine-tuning (SFT) set for the image language model, as a spark-gpt document cache. No GPU.

Only the Omniglot BACKGROUND set is used (30 alphabets, 964 characters, 20 drawings each), the official training set of
Lake et al. 2015. The evaluation set (20 alphabets, 659 characters), which holds every image of the one-shot trials, is never
read into a document; the split is taken from the alphabet folders of the two official zips, not from a list in this file.

One document is one character: BOS, its 20 drawings as drawn (no warps), EOS = 2,602 tokens, in the token stream of docs.py
(each image is IMG_START + 64 (position, code) pairs in a random position order + IMG_END; only code tokens are scored).
Every character gets --copies (4) documents; each copy shuffles the 20 drawings anew and redraws every image's position
order. Copy k of all characters comes before copy k+1, with the characters in a new random order in each copy, so the
file is --copies passes over the 964 characters: 3,856 documents, 10,033,312 tokens, 4,935,680 scored.

The codes are the ones eval_omniglot.py saved (all 32,460 Omniglot images as drawn, corpus autoencoder).

  python build_sft_omniglot.py            # -> ~/omniglotProject/data/sft_omniglot/train"""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import docs as D,build_corpus as B
from eval_omniglot import stream

def alphabets(z):return {n.split('/')[1] for n in zipfile.ZipFile(z).namelist() if n.endswith('.png')}
def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=home/'data/sft_omniglot/train');p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz')
    p.add_argument('--codes',type=Path,default=home/'data/heldout/lm_eval/sketch50m_10b/omniglot_codes.npy');p.add_argument('--raw',type=Path,default=home/'data/raw/omniglot');p.add_argument('--oneshot',type=Path,default=home/'data/heldout/oneshot/all_runs.zip')
    p.add_argument('--autoencoder',default='masked_w4_aug_ft2_seed0');p.add_argument('--copies',type=int,default=4);p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    og=np.load(a.omniglot);labels=og['labels'].astype(np.int64);classes=[str(c) for c in og['classes']];codes=np.load(a.codes).astype(np.int64);assert codes.shape==(len(labels),D.POSITIONS) and codes.max()<D.CODES
    bg=alphabets(a.raw/'images_background.zip');ev=alphabets(a.raw/'images_evaluation.zip');assert len(bg)==30 and len(ev)==20 and not bg&ev and {c.split('/')[0] for c in classes}==bg|ev
    cls=[k for k,c in enumerate(classes) if c.split('/')[0] in bg];members=[np.flatnonzero(labels==k) for k in cls];n_img=len(members[0]);assert len(cls)==964 and all(len(m)==20 for m in members)
    rng=np.random.default_rng([a.seed,len(cls),a.copies]);rows=[(k,c,rng.permutation(members[k])) for c in range(a.copies) for k in rng.permutation(len(cls))]
    img=np.stack([r[2] for r in rows]);order=rng.random((len(rows),n_img,D.POSITIONS)).argsort(-1);toks=stream(codes[img],order,True);n,L=toks.shape
    # checks: every document is one background character's 20 drawings, each exactly once, and reads back to the same codes
    assert all(classes[int(labels[i])].split('/')[0] in bg for i in img.reshape(-1)) and all((np.sort(r[2])==members[r[0]]).all() for r in rows)
    back,o=D.parse(toks[:,1:-1].reshape(-1));assert (back.reshape(n,n_img,-1)==codes[img]).all() and (o.reshape(order.shape)==order).all() and (toks[:,0]==B.BOS).all() and (toks[:,-1]==B.EOS).all()
    import sys;sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fsq_ae'));from omniglot_oneshot import load_runs,to32            # the 800 one-shot trial images, converted like the held-out set
    trial={to32(v).tobytes() for tr,te,_ in load_runs(a.oneshot) for v in np.concatenate([tr,te])};used={v.tobytes() for v in og['images'][np.unique(img)]};everything={v.tobytes() for v in og['images']}
    assert len(trial&everything)==len(trial),'trial images should all be in the Omniglot file';assert not trial&used,'a one-shot trial image is in the SFT set'
    a.out.mkdir(parents=True,exist_ok=True);nm=B.names(0);raw=toks.tobytes();(a.out/nm['tokens']).write_bytes(raw);(np.arange(n+1,dtype=np.int64)*L).tofile(a.out/nm['offsets']);np.zeros(n,np.int32).tofile(a.out/nm['bytes'])
    np.savez(a.out/'documents.npz',character=np.array([cls[r[0]] for r in rows]),copy=np.array([r[1] for r in rows]),images=img,order=order.astype(np.uint8));sha=hashlib.sha256(raw).hexdigest()
    sel=dict(kind='omniglot background, one character per document',characters=len(cls),drawings_per_document=n_img,copies=a.copies,seed=a.seed,warps='none, every image as drawn',alphabets=sorted(bg),
        excluded_alphabets=sorted(ev),autoencoder=a.autoencoder,codes_file=str(a.codes),codes_sha256=hashlib.sha256(a.codes.read_bytes()).hexdigest(),omniglot_sha256=hashlib.sha256(a.omniglot.read_bytes()).hexdigest())
    man=dict(format=B.FORMAT,tokenizer=B.TOKENIZER,source=dict(kind='image documents',files=[dict(name=nm['tokens'],bytes=len(raw),sha256=sha)]),selection=sel,
        filter_stats=dict(image_slots=n*n_img,slots_as_drawn=n*n_img,slots_warped=0),docs=n,tokens=n*L,loss_tokens=n*(L-1),text_bytes=0,shards=[dict(tokens=nm['tokens'],offsets=nm['offsets'],bytes=nm['bytes'],docs=n,tokens_count=n*L,text_bytes=0)])
    (a.out/nm['info']).write_text(json.dumps(dict(shard=0,docs=n,tokens_count=n*L,sha256=sha),indent=1)+'\n');(a.out/'manifest.json').write_text(json.dumps(man,indent=1)+'\n')
    print(json.dumps(dict(out=str(a.out),docs=n,tokens_per_doc=L,tokens=n*L,scored_tokens=n*n_img*D.POSITIONS,characters=len(cls),images_used=int(len(np.unique(img))),background_alphabets=len(bg),
        oneshot_trial_images=len(trial),oneshot_trial_images_in_set=len(trial&used),sha256=sha),indent=1))
if __name__=='__main__':main()
