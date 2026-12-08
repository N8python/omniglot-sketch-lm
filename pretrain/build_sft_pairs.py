"""Omniglot pair fine-tuning (SFT) set for the image language model, as a spark-gpt document cache. No GPU.

One document is two drawings of the SAME background character, by construction from two different drawers (each of an
alphabet's 20 drawers drew every character once): BOS, drawing a, drawing b, EOS = 262 tokens. This is the stream the
one-shot evaluation scores (example, then test image), so every document trains the one-example case. Both images of a
document use the same position order, drawn once per document (the evaluation's --orders matched), so the first image's
code for a position sits exactly 130 tokens before the second image's code for it.

Every ordered pair (a, b), a != b, of every character is one document: 964 characters x 20 x 19 = 366,320 documents,
95,975,840 tokens, 46,888,960 scored code tokens; both orders of a pair appear, so the model is trained on each image
given the other. Documents are in one random order. Images as drawn (no warps).

Only the Omniglot BACKGROUND set is used; see build_sft_omniglot.py for the split and the check against the one-shot trials.

--raster writes the same documents with every image in row-major order (positions 0..63), a single fixed order.

  python build_sft_pairs.py            # -> ~/omniglotProject/data/sft_omniglot_pairs/train
  python build_sft_pairs.py --raster   # -> ~/omniglotProject/data/sft_omniglot_pairs_raster/train"""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import docs as D,build_corpus as B
from eval_omniglot import stream
from build_sft_omniglot import alphabets

def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=None);p.add_argument('--raster',action='store_true',help='every image in row-major position order instead of one random order per document');p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz')
    p.add_argument('--codes',type=Path,default=home/'data/heldout/lm_eval/sketch50m_10b/omniglot_codes.npy');p.add_argument('--raw',type=Path,default=home/'data/raw/omniglot');p.add_argument('--oneshot',type=Path,default=home/'data/heldout/oneshot/all_runs.zip')
    p.add_argument('--autoencoder',default='masked_w4_aug_ft2_seed0');p.add_argument('--seed',type=int,default=0);a=p.parse_args();a.out=a.out or home/('data/sft_omniglot_pairs_raster/train' if a.raster else 'data/sft_omniglot_pairs/train')
    og=np.load(a.omniglot);labels=og['labels'].astype(np.int64);classes=[str(c) for c in og['classes']];codes=np.load(a.codes).astype(np.int64);assert codes.shape==(len(labels),D.POSITIONS) and codes.max()<D.CODES
    bg=alphabets(a.raw/'images_background.zip');ev=alphabets(a.raw/'images_evaluation.zip');assert len(bg)==30 and len(ev)==20 and not bg&ev and {c.split('/')[0] for c in classes}==bg|ev
    cls=[k for k,c in enumerate(classes) if c.split('/')[0] in bg];members=np.stack([np.flatnonzero(labels==k) for k in cls]);assert members.shape==(964,20)
    i,j=[v.reshape(-1) for v in np.meshgrid(np.arange(20),np.arange(20),indexing='ij')];keep=i!=j;img=np.stack([members[:,i[keep]],members[:,j[keep]]],-1).reshape(-1,2)      # every ordered pair of every character
    rng=np.random.default_rng([a.seed,len(img),2]);img=img[rng.permutation(len(img))];n=len(img);o=rng.random((n,D.POSITIONS)).argsort(-1);o=np.tile(np.arange(D.POSITIONS),(n,1)) if a.raster else o;order=np.repeat(o[:,None],2,1)       # one position order per document
    toks=stream(codes[img],order,True);L=toks.shape[1]
    # checks: same character, two different drawings, every ordered pair exactly once, background only, reads back, same order twice
    assert (labels[img[:,0]]==labels[img[:,1]]).all() and (img[:,0]!=img[:,1]).all() and len(np.unique(img[:,0]*len(labels)+img[:,1]))==n==964*380 and all(classes[k].split('/')[0] in bg for k in np.unique(labels[img]))
    back,ob=D.parse(toks[:,1:-1].reshape(-1));assert (back.reshape(n,2,-1)==codes[img]).all() and (ob.reshape(n,2,-1)==order).all() and (toks[:,0]==B.BOS).all() and (toks[:,-1]==B.EOS).all()
    assert (toks[:,2:130:2]==toks[:,132:260:2]).all(),'both images of a document list the positions in the same sequence'
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fsq_ae'));from omniglot_oneshot import load_runs,to32            # the 800 one-shot trial images, converted like the held-out set
    trial={to32(v).tobytes() for tr,te,_ in load_runs(a.oneshot) for v in np.concatenate([tr,te])};used={v.tobytes() for v in og['images'][np.unique(img)]};assert not trial&used,'a one-shot trial image is in the SFT set'
    a.out.mkdir(parents=True,exist_ok=True);nm=B.names(0);raw=toks.tobytes();(a.out/nm['tokens']).write_bytes(raw);(np.arange(n+1,dtype=np.int64)*L).tofile(a.out/nm['offsets']);np.zeros(n,np.int32).tofile(a.out/nm['bytes'])
    np.savez(a.out/'documents.npz',character=labels[img[:,0]],images=img,order=o.astype(np.uint8));sha=hashlib.sha256(raw).hexdigest()
    sel=dict(kind='omniglot background, two drawings of one character per document, every ordered pair',characters=len(cls),drawings_per_document=2,ordered_pairs_per_character=380,seed=a.seed,warps='none, every image as drawn',
        position_order='raster (row-major) for every image' if a.raster else 'one per document, shared by both images',alphabets=sorted(bg),excluded_alphabets=sorted(ev),autoencoder=a.autoencoder,codes_file=str(a.codes),codes_sha256=hashlib.sha256(a.codes.read_bytes()).hexdigest(),
        omniglot_sha256=hashlib.sha256(a.omniglot.read_bytes()).hexdigest())
    man=dict(format=B.FORMAT,tokenizer=B.TOKENIZER,source=dict(kind='image documents',files=[dict(name=nm['tokens'],bytes=len(raw),sha256=sha)]),selection=sel,
        filter_stats=dict(image_slots=2*n,slots_as_drawn=2*n,slots_warped=0),docs=n,tokens=n*L,loss_tokens=n*(L-1),text_bytes=0,shards=[dict(tokens=nm['tokens'],offsets=nm['offsets'],bytes=nm['bytes'],docs=n,tokens_count=n*L,text_bytes=0)])
    (a.out/nm['info']).write_text(json.dumps(dict(shard=0,docs=n,tokens_count=n*L,sha256=sha),indent=1)+'\n');(a.out/'manifest.json').write_text(json.dumps(man,indent=1)+'\n')
    print(json.dumps(dict(out=str(a.out),docs=n,tokens_per_doc=L,tokens=n*L,scored_tokens=2*n*D.POSITIONS,characters=len(cls),images_used=int(len(np.unique(img))),oneshot_trial_images_in_set=len(trial&used),sha256=sha),indent=1))
if __name__=='__main__':main()
