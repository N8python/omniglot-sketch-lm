"""Character-family fine-tuning (SFT) set for the image language model, as a spark-gpt document cache. No GPU.

Same document as build_sft_alphabets.py: --images (14) DIFFERENT characters of ONE family, one drawing each, every image with
its own random position order: BOS, 14 images, EOS = 1,822 tokens. What is new is the number of families: the 30 Omniglot
background alphabets plus several hundred families made from the pretraining corpus (TRAIN split only, images as drawn,
token-table version 0), so that "a new character of this family" is learned over many more families than 30.

Families, in four blocks; --shares gives each block's share of the documents (inside a block a family is drawn with
probability proportional to the square root of its number of characters):
  cjk       0.50  mmah and kanjivg characters that share a top-level component (Make Me a Hanzi dictionary.txt, one-level
                  decomposition, joined on the character); one family per source and component with >= 14 characters.
                  The two sources are kept apart, so no character appears twice in a document.
  omniglot  0.25  the 30 Omniglot BACKGROUND alphabets (all 20 drawings of each character).
  scripts   0.15  handwritten scripts and syllabaries: banglalekha, dhcd, ahcd; Latin capitals and Latin small letters of
                  emnist, uji, kanjivg, hasy, crohme (one family per source and case); kanjivg hiragana and katakana.
  symbols   0.10  detexify, hasy, crohme symbol families: letters in one style (mathcal, mathscr, mathfrak capitals / small,
                  mathds, mathbb), Greek letters, arrows, detexify's upright Greek (upgreek) and IPA (tipa).
Families with fewer than 14 characters that have a train image are dropped. Digits, punctuation, quickdraw, kannada,
pendigits and all other symbols are in no family. Omniglot's evaluation alphabets are not used.
Left out because they look like another member of their family at 32x32, which would read as a repeated character: small kana;
"long" arrows; the detexify packages textcomp, wasysym and marvosym (they repeat latex2e / amssymb symbols).

  python build_sft_families.py            # -> ~/omniglotProject/data/sft_families/train (+ families.json, documents.npz)"""
import argparse,hashlib,json,re,sys,unicodedata
from pathlib import Path
import numpy as np
import docs as D,build_corpus as B
from eval_omniglot import stream
from build_sft_omniglot import alphabets

IDC=set('⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻？')
GREEK=set('alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa varkappa lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega digamma Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega'.split())

def corpus_families(classes,dictionary,ok,M):
    """classes: [{id, source, name}]; ok[id]: the class has a train image. -> [(block, family name, sorted class ids)], families of >= M classes."""
    by={};fam=[]
    for x in classes:
        if ok[x['id']]:by.setdefault(x['source'],{})[x['name']]=x['id']
    def add(block,name,ids):
        ids=sorted(set(ids))
        if len(ids)>=M:fam.append((block,name,ids))
    for s in ('mmah','kanjivg'):
        g={}
        for ch,i in by[s].items():
            if ch in dictionary:
                for t in set(dictionary[ch]['decomposition'])-IDC-{ch}:g.setdefault(t,[]).append(i)
        for t in sorted(g):add('cjk',f'{s}/component U+{ord(t):04X} {t}',g[t])
    for s in ('banglalekha','dhcd','ahcd'):add('scripts',s,by[s].values())
    for s in ('emnist','uji','kanjivg','hasy','crohme'):
        add('scripts',f'{s}/Latin capitals',[i for n,i in by[s].items() if len(n)==1 and n.isascii() and n.isupper()]);add('scripts',f'{s}/Latin small',[i for n,i in by[s].items() if len(n)==1 and n.isascii() and n.islower()])
    for pre in ('HIRAGANA','KATAKANA'):add('scripts',f'kanjivg/{pre.lower()}',[i for n,i in by['kanjivg'].items() if len(n)==1 and unicodedata.name(n,'').startswith(pre+' ') and ' SMALL ' not in unicodedata.name(n,'')])   # small kana look like the full-size ones at 32x32
    for s in ('detexify','hasy','crohme'):
        c={(n.split('-',2)[2] if s=='detexify' else n).lstrip('_\\'):i for n,i in by[s].items() if n.split('-')[0] not in ('textcomp','wasysym','marvosym')}                       # command without package, encoding, backslash
        for w in ('mathcal','mathscr','mathds','mathbb'):add('symbols',f'{s}/{w}',[i for v,i in c.items() if v.startswith(w+'{')])
        add('symbols',f'{s}/mathfrak capitals',[i for v,i in c.items() if re.fullmatch(r'mathfrak\{[A-Z]\}',v)]);add('symbols',f'{s}/mathfrak small',[i for v,i in c.items() if re.fullmatch(r'mathfrak\{[a-z]\}',v)])
        add('symbols',f'{s}/Greek',[i for v,i in c.items() if v in GREEK]);add('symbols',f'{s}/arrows',[i for v,i in c.items() if re.search('arrow|harpoon|mapsto|leadsto',v,re.I) and not v.lower().startswith('long')])
    for pk,label in (('upgreek','upright Greek'),('tipa','IPA')):add('symbols',f'detexify/{label} ({pk})',[i for n,i in by['detexify'].items() if n.startswith(pk+'-')])
    return fam

def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=home/'data/sft_families/train');p.add_argument('--docs',type=int,default=104000);p.add_argument('--images',type=int,default=14)
    p.add_argument('--shares',type=float,nargs=4,default=[.5,.25,.15,.1],metavar=('CJK','OMNIGLOT','SCRIPTS','SYMBOLS'));p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--dictionary',type=Path,default=home/'data/raw/mmah/dictionary.txt')
    p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz');p.add_argument('--codes',type=Path,default=home/'data/heldout/lm_eval/sketch50m_10b/omniglot_codes.npy');p.add_argument('--raw',type=Path,default=home/'data/raw/omniglot')
    p.add_argument('--oneshot',type=Path,default=home/'data/heldout/oneshot/all_runs.zip');p.add_argument('--autoencoder',default='masked_w4_aug_ft2_seed0');p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    n,M,P=a.docs,a.images,D.POSITIONS;shares=dict(zip(('cjk','omniglot','scripts','symbols'),a.shares));assert abs(sum(a.shares)-1)<1e-9
    # ---- corpus: classes, train images, families
    ix=np.load(a.root/'index.npz');cid=ix['class_id'].astype(np.int64);train=ix['split']==D.SPLITS['train'];NC=len(cid);classes=json.loads((a.root/'classes.json').read_text());NK=len(classes);assert [x['id'] for x in classes]==list(range(NK))
    dic={}
    for l in open(a.dictionary,encoding='utf-8'):
        if l.strip():r=json.loads(l);dic[r['character']]=r
    ccount=np.bincount(cid[train],minlength=NK);fam=corpus_families(classes,dic,ccount>0,M)
    # ---- Omniglot background alphabets; its classes follow the corpus classes (NK + k), its images the corpus images (NC + j)
    og=np.load(a.omniglot);labels=og['labels'].astype(np.int64);ocl=[str(c) for c in og['classes']];ocodes=np.load(a.codes).astype(np.int64);assert ocodes.shape==(len(labels),P) and ocodes.max()<D.CODES
    bg=alphabets(a.raw/'images_background.zip');ev=alphabets(a.raw/'images_evaluation.zip');alph=np.array([c.split('/')[0] for c in ocl]);assert len(bg)==30 and len(ev)==20 and not bg&ev and set(alph)==bg|ev
    for v in sorted(bg):fam.append(('omniglot',f'omniglot/{v}',(NK+np.flatnonzero(alph==v)).tolist()))
    tr=np.flatnonzero(train);pool=np.concatenate([tr[np.argsort(cid[tr],kind='stable')],NC+np.argsort(labels,kind='stable')]);count=np.concatenate([ccount,np.bincount(labels,minlength=len(ocl))]);start=np.concatenate([[0],np.cumsum(count)[:-1]])
    # ---- documents
    block=np.array([f[0] for f in fam]);size=np.array([len(f[2]) for f in fam]);mem=[np.array(f[2]) for f in fam];prob=np.zeros(len(fam));assert size.min()>=M
    for b,s in shares.items():m=block==b;assert m.any(),b;w=np.sqrt(size[m]);prob[m]=s*w/w.sum()
    rng=np.random.default_rng([a.seed,n,M,5]);which=rng.choice(len(fam),n,p=prob);cls=np.stack([rng.choice(mem[w],M,replace=False) for w in which]);img=pool[start[cls]+(rng.random((n,M))*count[cls]).astype(np.int64)]
    order=rng.random((n,M,P)).argsort(-1).astype(np.uint8);flat=img.reshape(-1);isc=flat<NC;codes=np.empty((n*M,P),np.int64);t0=np.load(a.root/'tokens.npy',mmap_mode='r');u,inv=np.unique(flat[isc],return_inverse=True)
    codes[isc]=np.ascontiguousarray(t0[:,0])[u].astype(np.int64)[inv];codes[~isc]=ocodes[flat[~isc]-NC];codes=codes.reshape(n,M,P);assert codes.max()<D.CODES
    toks=np.concatenate([stream(codes[i:i+4000],order[i:i+4000].astype(np.int64),True) for i in range(0,n,4000)]);L=toks.shape[1];assert L==2+M*D.IMAGE_TOKENS
    # ---- checks: one family per document, no character twice, corpus images from the train split and of the right class,
    #      Omniglot images from background alphabets only, the token file reads back to the same codes and orders
    assert all(np.isin(cls[which==f],mem[f]).all() for f in range(len(fam))) and (np.diff(np.sort(cls,1),axis=1)>0).all()
    cdoc=img<NC;assert (cid[img[cdoc]]==cls[cdoc]).all() and train[img[cdoc]].all() and (cls[cdoc]<NK).all() and (labels[img[~cdoc]-NC]==cls[~cdoc]-NK).all() and np.isin(alph[cls[~cdoc]-NK],sorted(bg)).all() and (block[which]=='omniglot')[:,None].repeat(M,1)[~cdoc].all() and not (block[which]=='omniglot')[:,None].repeat(M,1)[cdoc].any()
    back,ob=D.parse(toks[:,1:-1].reshape(-1));assert (back.reshape(n,M,-1)==codes).all() and (ob.reshape(order.shape)==order).all() and (toks[:,0]==B.BOS).all() and (toks[:,-1]==B.EOS).all()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fsq_ae'));from omniglot_oneshot import load_runs,to32            # the 800 one-shot trial images, converted like the held-out set
    trial={to32(v).tobytes() for tr_,te,_ in load_runs(a.oneshot) for v in np.concatenate([tr_,te])};used={v.tobytes() for v in og['images'][np.unique(img[~cdoc])-NC]};assert not trial&used,'a one-shot trial image is in the SFT set'
    # ---- write
    a.out.mkdir(parents=True,exist_ok=True);nm=B.names(0);raw=toks.tobytes();(a.out/nm['tokens']).write_bytes(raw);(np.arange(n+1,dtype=np.int64)*L).tofile(a.out/nm['offsets']);np.zeros(n,np.int32).tofile(a.out/nm['bytes']);sha=hashlib.sha256(raw).hexdigest()
    ndoc=np.bincount(which,minlength=len(fam));cname=lambda k:f"{classes[k]['source']}/{classes[k]['name']}" if k<NK else ocl[k-NK]
    (a.out/'families.json').write_text(json.dumps([dict(block=b,name=nme,characters=len(ids),documents=int(ndoc[f]),probability=float(prob[f]),members=[cname(k) for k in ids]) for f,(b,nme,ids) in enumerate(fam)],ensure_ascii=False,indent=0)+'\n')
    np.savez(a.out/'documents.npz',family=which.astype(np.int32),family_names=np.array([f[1] for f in fam]),family_block=block,characters=cls.astype(np.int32),images=img,order=order)
    stats={}
    for b in shares:
        m=block==b;d=np.isin(which,np.flatnonzero(m));ui,uc=np.unique(img[d],return_counts=True);chars=np.unique(np.concatenate([mem[f] for f in np.flatnonzero(m)]))
        stats[b]=dict(families=int(m.sum()),characters=int(len(chars)),family_size=dict(min=int(size[m].min()),median=int(np.median(size[m])),max=int(size[m].max())),documents=int(d.sum()),share=round(float(d.mean()),4),documents_per_family=dict(min=int(ndoc[m].min()),median=int(np.median(ndoc[m])),max=int(ndoc[m].max())),
            drawings_available=int(count[chars].sum()),drawings_used=int(len(ui)),uses_per_used_drawing=round(float(uc.mean()),1),characters_used=int(len(np.unique(cls[d]))))
    sel=dict(kind='character families: different characters of one family per document, one drawing each',documents=n,characters_per_document=M,blocks=shares,family_weight_within_block='square root of the number of characters',seed=a.seed,warps='none, every image as drawn (corpus token-table version 0)',
        position_order='one per image',corpus_split='train only',families=len(fam),block_stats=stats,omniglot='background alphabets only',excluded_omniglot_alphabets=sorted(ev),autoencoder=a.autoencoder,dictionary_sha256=hashlib.sha256(a.dictionary.read_bytes()).hexdigest(),
        codes_file=str(a.codes),codes_sha256=hashlib.sha256(a.codes.read_bytes()).hexdigest(),omniglot_sha256=hashlib.sha256(a.omniglot.read_bytes()).hexdigest())
    man=dict(format=B.FORMAT,tokenizer=B.TOKENIZER,source=dict(kind='image documents',files=[dict(name=nm['tokens'],bytes=len(raw),sha256=sha)]),selection=sel,
        filter_stats=dict(image_slots=n*M,slots_as_drawn=n*M,slots_warped=0),docs=n,tokens=n*L,loss_tokens=n*(L-1),text_bytes=0,shards=[dict(tokens=nm['tokens'],offsets=nm['offsets'],bytes=nm['bytes'],docs=n,tokens_count=n*L,text_bytes=0)])
    (a.out/nm['info']).write_text(json.dumps(dict(shard=0,docs=n,tokens_count=n*L,sha256=sha),indent=1)+'\n');(a.out/'manifest.json').write_text(json.dumps(man,indent=1)+'\n')
    print(json.dumps(dict(out=str(a.out),docs=n,tokens_per_doc=L,tokens=n*L,scored_tokens=n*M*P,families=len(fam),blocks=stats,oneshot_trial_images_in_set=len(trial&used),sha256=sha),indent=1))
    for b in ('scripts','symbols'):print(b+':',', '.join(f'{nme} ({len(ids)})' for bb,nme,ids in fam if bb==b))
if __name__=='__main__':main()
