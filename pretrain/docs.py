"""Pretraining documents: which corpus images go into a document, in what order, and how a document becomes a token stream.

Composing a document needs only the class index (build_index.py), not an autoencoder. Tokens enter in one place, tokens(), which
looks up each image's 64 codes in whatever table it is given, so the autoencoder can be chosen or changed later.

Token stream. Vocabulary of 4,441:
  0..4374      code       the FSQ code index at one position
  4375..4438   position   POS0 + p, p = row*8+col
  4439, 4440   IMG_START, IMG_END
One image is IMG_START, then 64 (position, code) pairs in a uniformly random order of the positions, then IMG_END: 130 tokens.
A document is `images` (31) whole images back to back, 4,030 tokens, never cut mid-image. Only code tokens are meant to be
scored (scored()); position tokens are input. Every image has its own permutation, redrawn for every document.

Augmentation. The token table holds each image as drawn (version 0) and `versions`-1 warped copies (tokenize_corpus.py). Every
image in a document independently uses version 0 with probability drawn_frac (.2), else one of the warped versions uniformly,
the same mix the autoencoder was trained on. So repeats of a class in a document are different warps of different drawings.

Document kinds, drawn per document:
  random         (random_frac, .5)  images drawn uniformly from the split, so sources appear in their corpus proportions
  classes        a few classes of ONE source, each repeated, shuffled
  classes_cross  (cross_frac, .2 of the non-random ones)  the same, but every class is drawn from an independently drawn source
For the two class kinds: the number of classes is uniform on 1..max_classes (16). A source is drawn with probability proportional
to (its number of classes)**source_power (.5): between weighting by image count, which would be 41% EMNIST with 62 classes, and
by class count, which would be 88% kanji. Within the source a class is drawn with probability proportional to (its number of
images)**class_power (.5), so a class with 6 images is not drawn as often as one with 2,000. Every class gets one image and the rest are
shared out unevenly (weights from a flat Dirichlet), never more than the class has; if the chosen classes cannot fill the
document (kanji have 8 images each), more classes are added. Images are drawn without replacement and the order is shuffled.

Documents are a pure function of (seed, split, index), so any worker can build document i and an epoch is just a range.

  docs=Documents(root,'train');d=docs.document(0);stream=tokens(d,np.load(root/'tokens.npy',mmap_mode='r'))"""
from pathlib import Path
import numpy as np

CODES=4375;POSITIONS=64;POS0=CODES;IMG_START=POS0+POSITIONS;IMG_END=IMG_START+1;VOCAB=IMG_END+1;IMAGE_TOKENS=2+2*POSITIONS
SPLITS=dict(train=0,val=1,test=2)

class Documents:
    def __init__(self,root,split='train',images=31,random_frac=.5,cross_frac=.2,max_classes=16,source_power=.5,class_power=.5,versions=9,drawn_frac=.2,seed=0):
        ix=np.load(Path(root)/'index.npz');self.class_id=ix['class_id'];self.source=ix['source'];self.split=split;self.images=images
        self.random_frac=random_frac;self.cross_frac=cross_frac;self.max_classes=max_classes;self.versions=versions;self.drawn_frac=drawn_frac;self.seed=seed
        self.pool=np.flatnonzero(ix['split']==SPLITS[split]);assert len(self.pool)>=images
        self.order=self.pool[np.argsort(self.class_id[self.pool],kind='stable')]                  # the split's images grouped by class
        self.classes,self.start,self.count=np.unique(self.class_id[self.order],return_index=True,return_counts=True)
        of=self.source[self.order[self.start]];self.by_source=[np.flatnonzero(of==s) for s in range(int(self.source.max())+1)]   # rows of self.classes
        w=np.array([len(b)**source_power if len(b) else 0. for b in self.by_source]);self.source_p=w/w.sum()
        self.class_p=[(lambda v:v/v.sum())(self.count[b].astype(float)**class_power) for b in self.by_source];self.class_cdf=[np.cumsum(v) for v in self.class_p]
    def _class(self,rng,source=None):
        s=int(rng.choice(len(self.source_p),p=self.source_p)) if source is None else source;b=self.by_source[s];return int(b[min(np.searchsorted(self.class_cdf[s],rng.random()),len(b)-1)])
    def _structured(self,rng):
        cross=bool(rng.random()<self.cross_frac);want=int(rng.integers(1,self.max_classes+1));source=None if cross else int(rng.choice(len(self.source_p),p=self.source_p))
        if cross:
            rows=[]
            while len(rows)<want:
                c=self._class(rng)
                if c not in rows:rows.append(c)
        else:b=self.by_source[source];rows=rng.choice(b,min(want,len(b)),replace=False,p=self.class_p[source]).tolist()
        while self.count[rows].sum()<self.images:                                                  # not enough images: add classes
            c=self._class(rng,None if cross or len(rows)>=len(self.by_source[source]) else source)
            if c not in rows:rows.append(c)
        cap=self.count[rows];n=np.ones(len(rows),int);p=rng.dirichlet(np.ones(len(rows)))+1e-9
        for _ in range(self.images-len(rows)):
            q=p*(n<cap);n[rng.choice(len(rows),p=q/q.sum())]+=1
        img=np.concatenate([self.order[self.start[c]+rng.choice(self.count[c],k,replace=False)] for c,k in zip(rows,n)])
        return ('classes_cross' if cross else 'classes'),rng.permutation(img)
    def document(self,i):
        """-> kind, images [n] corpus indices in document order, class_id [n], source [n], order [n,64] position order per image, version [n]."""
        rng=np.random.default_rng([self.seed,SPLITS[self.split],i])
        kind,img=('random',rng.choice(self.pool,self.images,replace=False)) if rng.random()<self.random_frac else self._structured(rng)
        order=rng.random((self.images,POSITIONS)).argsort(1);version=np.where(rng.random(self.images)<self.drawn_frac,0,rng.integers(1,max(self.versions,2),self.images)) if self.versions>1 else np.zeros(self.images,int)
        return dict(kind=kind,images=img,class_id=self.class_id[img],source=self.source[img],order=order,version=version)

def tokens(doc,codes):
    """codes: [N,V,64] code index of every version of every corpus image (row-major positions), or [N,64] for a table without
    versions. -> int16 [images*130] token stream."""
    o=doc['order'];c=np.stack([np.asarray(codes[int(i),int(v)] if codes.ndim==3 else codes[int(i)]) for i,v in zip(doc['images'],doc['version'])]);out=np.empty((len(o),IMAGE_TOKENS),np.int16)
    out[:,0]=IMG_START;out[:,-1]=IMG_END;out[:,1:-1:2]=POS0+o;out[:,2:-1:2]=np.take_along_axis(c,o,1);return out.reshape(-1)
def scored(stream):return stream<CODES
def parse(stream):
    """Inverse of tokens(): -> codes [images,64] in row-major order, order [images,64]."""
    t=np.asarray(stream).reshape(-1,IMAGE_TOKENS);assert (t[:,0]==IMG_START).all() and (t[:,-1]==IMG_END).all();o=t[:,1:-1:2]-POS0;c=t[:,2:-1:2]
    assert (np.sort(o,1)==np.arange(POSITIONS)).all() and c.min()>=0 and c.max()<CODES;out=np.empty_like(c);np.put_along_axis(out,o,c,1);return out,o
