"""Held-out Omniglot evaluation of the image language model. Evaluation only: nothing is trained, and everything is written
under --out (default data/heldout/lm_eval/<run>/), never where training reads.

Omniglot images are tokenized with the corpus autoencoder and put into the same token stream as training documents
(BOS, images of IMG_START + 64 (position, code) pairs in a random position order + IMG_END). All losses are nats per code
token under the model's full softmax, the quantity the trainer logs (uniform = ln 4375 = 8.38).

1. corpus_val: the corpus validation caches re-scored here, to check this script against the trainer's own numbers and to
   split the loss by how many earlier images of the same class the document holds.
2. omniglot_docs: Omniglot documents from the same generator (docs.Documents, an alphabet playing the role of a source):
   random, classes (one alphabet) and classes_cross, each scored as drawn and with the corpus warp mix (the slots the
   generator marks as warped get a fresh warp), with the same split by earlier same-class images.
3. oneshot: the 20-way within-alphabet one-shot task of Lake et al. 2015 (official all_runs.zip, 20 runs, 400 trials).
   The model sees BOS, one image, then another, and the second image's 64 codes are scored. For test image t and the
   training image of class c:
     forward   log p(t | c)                      the test image after the class's one example
     reverse   log p(c | t) - log p(c)           the example after the test image, minus the example alone
     two_way   forward + reverse
   The class with the highest score wins. Within a draw every image has one random position order, shared by all the
   streams it appears in, so classes are compared on the same order of the test image and log p(c) uses the same order
   as log p(c | t). --draws repeats this with new orders. Two ways of combining draws are reported: the mean of the
   log-likelihoods (ensemble_*, the training objective, a lower bound on the next) and the log of the mean likelihood
   (marginal_*, the Monte Carlo estimate of the likelihood with the order marginalized out). Single-draw errors are
   reported too, and the per-draw scores are saved in oneshot_<orders>_scores.npz. --orders matched gives the example the test image's order in every stream (one order per
   test image per draw, used for the test image and for all 20 examples it is compared with), so the two images of a
   stream are revealed position by position in the same sequence. --only-oneshot skips parts 1 and 2 and writes
   oneshot_<orders>.json. --checkpoint scores another weights file of the run (a resumable ckpt_step*.pt) and adds its
   name to the output files. --part P --parts K scores only the runs with index % K == P (one part per machine);
   --merge <the parts' *_scores.npz> then combines them without a GPU into oneshot_<orders>_<draws>draws.json.
   --orders raster reveals every image row by row (positions 0..63), one fixed order, so there is a single draw.

  python eval_omniglot.py ~/omniglotProject/spark-gpt/checkpoints/sketch50m_10b ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0"""
import argparse,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent
for d in ('spark-gpt','fsq_ae'):sys.path.insert(0,str(HERE.parent/d))
import docs as D,build_corpus as B,augment as aug

BUCKETS=((0,0),(1,1),(2,2),(3,3),(4,7),(8,15),(16,30))
def stream(codes,order,eos):
    """codes, order [n,m,64] -> uint16 [n,1+130m(+1)]: BOS, m images, EOS if asked."""
    n,m=codes.shape[:2];img=np.empty((n,m,D.IMAGE_TOKENS),np.uint16);img[...,0]=D.IMG_START;img[...,-1]=D.IMG_END
    img[...,1:-1:2]=D.POS0+order;img[...,2:-1:2]=np.take_along_axis(codes,order,2);out=np.empty((n,1+m*D.IMAGE_TOKENS+int(eos)),np.uint16)
    out[:,0]=B.BOS;out[:,1:1+m*D.IMAGE_TOKENS]=img.reshape(n,-1);out[:,-1]=B.EOS if eos else out[:,-1];return out
def code_cols(m):
    """Target indices (stream index - 1) of the code tokens of m images, in stream order: [m*64]."""
    return (D.IMAGE_TOKENS*np.arange(m)[:,None]+2*np.arange(D.POSITIONS)[None]+2).reshape(-1)
def orders(rng,*shape):return rng.random((*shape,D.POSITIONS)).argsort(-1)

class LM:
    """The trained spark-gpt model. logp(streams, cols) -> log-probability of the target token at each of cols, per stream."""
    def __init__(self,run,device,weights=None,window=48000):
        import train as T
        cfg=json.loads((run/'config.json').read_text());mc=dict(cfg['model_config']);mc['mlp_only_layers']=tuple(mc['mlp_only_layers']);assert cfg['args']['fp8_mlp'] is False and not T.FP8_MLP
        self.model=T.ByteLM(T.ModelConfig(**mc)).to(device);sd=torch.load(weights or run/'model_final.pt',map_location=device,weights_only=True);self.model.load_state_dict(sd['model'] if 'model' in sd else sd);del sd;self.model.eval()
        self.W=self.model.lm_head.weight.detach().float().t().contiguous();self.model.lm_head=torch.nn.Identity()      # forward now returns the final hidden state
        self.device=device;self.window=window;self.tokens=0;self.seconds=0.;assert mc['vocab_size']==B.VOCAB
    @torch.no_grad()
    def logp(self,streams,cols):
        streams=np.asarray(streams);n,L=streams.shape;S=L-1;per=max(1,self.window//S);out=np.empty((n,len(cols)),np.float32);col=torch.as_tensor(np.asarray(cols),device=self.device)
        pos=torch.arange(S,device=self.device).repeat(per);t0=time.monotonic()
        for i in range(0,n,per):
            s=torch.from_numpy(streams[i:i+per].astype(np.int64)).to(self.device);b=len(s);cu=torch.arange(b+1,dtype=torch.int32,device=self.device)*S
            with torch.amp.autocast(device_type='cuda',dtype=torch.bfloat16):h=self.model(s[:,:-1].reshape(-1).contiguous(),pos[:b*S],cu,S)
            lg=h.view(b,S,-1)[:,col].float()@self.W                                                                     # logits in fp32, only where scored
            out[i:i+b]=torch.log_softmax(lg,-1).gather(-1,s[:,1:][:,col][...,None])[...,0].cpu().numpy()
        torch.cuda.synchronize();self.tokens+=n*S;self.seconds+=time.monotonic()-t0;return out

def load_ae(run,root,device):
    from model import RevealAutoencoder
    cfg=json.loads((run/'config.json').read_text());tm=json.loads((root/'tokens_meta.json').read_text());assert tm['autoencoder']==run.name,'not the autoencoder that tokenized the corpus'
    assert hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()==tm['autoencoder_checkpoint_sha256'];m=RevealAutoencoder(cfg['latent_grid'][0],cfg.get('width',1)).to(device)
    m.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=True)['model']);return m.eval()
@torch.no_grad()
def encode(ae,x,device,gen=None,batch=4096):
    """x uint8 [n,32,32] white-on-black -> int64 [n,64] codes; with gen every image gets a fresh warp first (augment.py, identity 0)."""
    out=[]
    for i in range(0,len(x),batch):
        v=torch.from_numpy(np.ascontiguousarray(x[i:i+batch])).to(device)[:,None].float()/255
        if gen is not None:v,_=aug.augment(v,gen,identity=0.)
        out.append(ae.encode_tokens(v).cpu().numpy())
    k=np.concatenate(out).astype(np.int64) if out else np.zeros((0,D.POSITIONS),np.int64);assert k.size==0 or k.max()<D.CODES;return k

def summarize(lp,cid):
    """lp [n,m,64] log-probability of each code in stream order, cid [n,m] class of each image -> loss statistics."""
    nll=-lp.astype(np.float64);img=nll.mean(2);m=cid.shape[1];k=((cid[:,:,None]==cid[:,None,:])&np.tri(m,k=-1,dtype=bool)[None]).sum(2);doc=img.mean(1)
    by={(str(a) if a==b else f'{a}-{b}'):dict(loss=float(img[s].mean()),images=int(s.sum())) for a,b in BUCKETS for s in [(k>=a)&(k<=b)] if s.any()}
    return dict(docs=len(nll),loss=float(nll.mean()),loss_se=float(doc.std(ddof=1)/math.sqrt(len(doc))) if len(doc)>1 else None,bits_per_image=float(nll.mean()*D.POSITIONS/math.log(2)),
        by_earlier_same_class=by,by_slot=img.mean(0).tolist(),by_reveal=nll.mean((0,1)).tolist())
def pick(gen,kind,first,n):
    ids=[];i=first
    while len(ids)<n:
        if not kind or gen.document(i)['kind']==kind:ids.append(i)
        i+=1
    return ids

def corpus_val(lm,data,root,logged,limit):
    res={}
    for name in ('val_mixed','val_random','val_classes','val_classes_cross'):
        man=json.loads((data/name/'manifest.json').read_text());sel=man['selection'];g=D.Documents(root,sel['split'],seed=sel['seed'])
        toks=np.fromfile(data/name/man['shards'][0]['tokens'],np.uint16).reshape(-1,B.DOC_TOKENS);assert len(man['shards'])==1 and len(toks)==man['docs']
        dd=[g.document(i) for i in pick(g,'' if sel['kind']=='all' else sel['kind'],sel['first'],man['docs'])];_,o=D.parse(toks[:,1:-1].reshape(-1))
        assert (o.reshape(len(toks),B.IMAGES,-1)==np.stack([d['order'] for d in dd])).all(),'cache and generator disagree';n=limit or len(toks)
        r=summarize(lm.logp(toks[:n],code_cols(B.IMAGES)).reshape(n,B.IMAGES,-1),np.stack([d['class_id'] for d in dd])[:n]);r['trainer_logged_loss']=logged.get(name[4:]);res[name]=r
        print(f"{name:18s} loss {r['loss']:.4f} (trainer logged {r['trainer_logged_loss']})  by earlier same-class images "+' '.join(f"{k}:{v['loss']:.3f}" for k,v in r['by_earlier_same_class'].items()),flush=True)
    return res

def omniglot_docs(lm,ae,og,codes,out,n,seed,device):
    labels=og['labels'].astype(np.int64);alph=np.unique([c.split('/')[0] for c in og['classes']],return_inverse=True)[1];root=out/'omniglot_index';root.mkdir(parents=True,exist_ok=True)
    np.savez(root/'index.npz',class_id=labels,source=alph[labels].astype(np.int64),split=np.ones(len(labels),np.int8));g=D.Documents(root,'val',seed=seed);res={}
    tg=torch.Generator().manual_seed(seed)
    for kind in ('random','classes','classes_cross'):
        dd=[g.document(i) for i in pick(g,kind,0,n)];img=np.stack([d['images'] for d in dd]);o=np.stack([d['order'] for d in dd]);cid=np.stack([d['class_id'] for d in dd]);w=np.stack([d['version'] for d in dd])>0
        mix=codes[img].copy();mix[w]=encode(ae,og['images'][img[w]],device,tg);res[kind]={}
        for how,c in (('as_drawn',codes[img]),('corpus_warp_mix',mix)):
            r=summarize(lm.logp(stream(c,o,True),code_cols(B.IMAGES)).reshape(n,B.IMAGES,-1),cid);r['classes_per_doc']=float(np.mean([len(set(v)) for v in cid.tolist()]));res[kind][how]=r
            print(f"omniglot {kind:14s} {how:16s} loss {r['loss']:.4f} +- {r['loss_se']:.4f}  by earlier same-class images "+' '.join(f"{k}:{v['loss']:.3f}" for k,v in r['by_earlier_same_class'].items()),flush=True)
    return res

def pair_scores(lm,sup,qry,draws,rng,mode='independent'):
    """sup [C,64], qry [T,64] codes -> F, R, Us, Uq [draws,T,C]: log p(qry t | sup c), log p(sup c | qry t), and the log-probability
    of sup c and of qry t as the first image of those two streams (nothing before them)."""
    T,C=len(qry),len(sup);t,c=[v.reshape(-1) for v in np.meshgrid(np.arange(T),np.arange(C),indexing='ij')];cols=code_cols(2);res=[]
    for _ in range(draws):
        qo=np.tile(np.arange(D.POSITIONS),(T*C,1)) if mode=='raster' else orders(rng,T)[t];so=orders(rng,C)[c] if mode=='independent' else qo                                                      # [T*C,64] order of the test image and of the example in each stream
        f=lm.logp(stream(np.stack([sup[c],qry[t]],1),np.stack([so,qo],1),False),cols);r=lm.logp(stream(np.stack([qry[t],sup[c]],1),np.stack([qo,so],1),False),cols)
        res.append([v.astype(np.float64).sum(1).reshape(T,C) for v in (f[:,64:],r[:,64:],f[:,:64],r[:,:64])])
    return [np.stack(v) for v in zip(*res)]
RULES=('forward','reverse','two_way')
def lme(x):
    """log of the mean of exp(x) over the first axis: the log of the likelihood averaged over draws."""
    m=x.max(0);return m+np.log(np.exp(x-m).mean(0))
def rule_scores(F,R,Us):
    """[...,T,C] -> rule -> score [...,T,C]; Us is the example alone in the same position order it has in the reverse stream."""
    return dict(forward=F,reverse=R-Us,two_way=F+R-Us)
class Tally:
    """Errors of each rule over many 20-way runs: per single draw, and for the scores averaged over the first K draws."""
    def __init__(self,draws):
        self.draws=draws;self.ks=[k for k in (1,2,4,8,16,32,64,128,256,512,1024) if k<draws]+[draws];self.single={r:np.zeros(draws,int) for r in RULES};self.ens={r:{k:[] for k in self.ks} for r in RULES};self.marg={r:{k:[] for k in self.ks} for r in RULES};self.trials=0;self.gain=[[],[]];self.raw=[]
    def add(self,F,R,Us,Uq,ans):
        self.trials+=len(ans);one=rule_scores(F,R,Us);self.raw.append((F,R,Us,Uq,ans))
        for r in RULES:
            self.single[r]+=(one[r].argmax(-1)!=ans).sum(-1)
            for k in self.ks:
                self.ens[r][k].append(int((rule_scores(F[:k].mean(0),R[:k].mean(0),Us[:k].mean(0))[r].argmax(-1)!=ans).sum()))        # mean of log-likelihoods
                self.marg[r][k].append(int((rule_scores(lme(F[:k]),lme(R[:k]),lme(Us[:k]))[r].argmax(-1)!=ans).sum()))                # log of the mean likelihood
        g=F.mean(0)-Uq.mean((0,2))[:,None];ok=np.arange(g.shape[1])[None]==ans[:,None];self.gain[0]+=g[ok].tolist();self.gain[1]+=g[~ok].tolist()
    def result(self):
        n=self.trials;res=dict(trials=n,draws=self.draws,chance_error=.95)
        for r in RULES:
            e=self.single[r]/n;k=self.ks[-1];res[r]=dict(single_draw_error=float(e.mean()),single_draw_error_min_max=[float(e.min()),float(e.max())],ensemble_error=sum(self.ens[r][k])/n,ensemble_errors=sum(self.ens[r][k]),
                ensemble_error_by_draws={str(j):sum(v)/n for j,v in self.ens[r].items()},ensemble_errors_per_run=self.ens[r][k],
                marginal_error=sum(self.marg[r][k])/n,marginal_errors=sum(self.marg[r][k]),marginal_error_by_draws={str(j):sum(v)/n for j,v in self.marg[r].items()},marginal_errors_per_run=self.marg[r][k])
        res['gain_nats_per_image']=dict(note='log p(test | example) - log p(test alone); positive means the example made the test image cheaper',same_class=float(np.mean(self.gain[0])),other_class=float(np.mean(self.gain[1])))
        return res
def show(name,r):
    print(f"{name}: {r['trials']} trials, {r['draws']} draws; an example of the same class makes the test image {r['gain_nats_per_image']['same_class']:.1f} nats cheaper, of another class {r['gain_nats_per_image']['other_class']:.1f}")
    for k in RULES:
        print(f"  {k:8s} error: single draw {100*r[k]['single_draw_error']:5.2f}%   mean of log-likelihoods over draws "+'  '.join(f"{j}: {100*e:5.2f}%" for j,e in r[k]['ensemble_error_by_draws'].items()))
        print(f"  {'':8s}                            log of mean likelihood over draws  "+'  '.join(f"{j}: {100*e:5.2f}%" for j,e in r[k]['marginal_error_by_draws'].items()),flush=True)

def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('ae',type=Path);p.add_argument('--out',type=Path,default=None)
    p.add_argument('--root',type=Path,default=home/'data/pretrain_v1');p.add_argument('--data',type=Path,default=home/'data/pretrain_10b');p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz')
    p.add_argument('--oneshot',type=Path,default=home/'data/heldout/oneshot/all_runs.zip');p.add_argument('--docs',type=int,default=360);p.add_argument('--val-limit',type=int,default=0);p.add_argument('--draws',type=int,default=8)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--device',default='cuda');p.add_argument('--orders',choices=('independent','matched','raster'),default='independent');p.add_argument('--only-oneshot',action='store_true');p.add_argument('--checkpoint',default='',help='a weights file in the run directory instead of model_final.pt, e.g. ckpt_step0000215.pt')
    p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);p.add_argument('--merge',type=Path,nargs='*',default=[],help='score files of the parts: merge them, no GPU');a=p.parse_args()
    out=a.out or home/'data/heldout/lm_eval'/a.run.name;out.mkdir(parents=True,exist_ok=True);t0=time.monotonic();torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    KEYS=('forward','reverse','example_alone','test_alone','answer','run');a.draws=1 if a.orders=='raster' else a.draws                # raster is one fixed order: nothing to average
    if a.merge:                                                                                                         # the parts' per-draw scores -> one result, runs in their official order
        z=[np.load(f) for f in a.merge];arr={k:np.concatenate([v[k] for v in z]) for k in KEYS};o=np.argsort(arr['run']);arr={k:v[o] for k,v in arr.items()};assert arr['run'].tolist()==list(range(20)),'every run exactly once'
        tally=Tally(arr['forward'].shape[1])
        for i in range(20):tally.add(*[arr[k][i] for k in KEYS[:5]])
        res=dict(model=str(a.run),task='Omniglot 20-way within-alphabet one-shot, official all_runs.zip, 20 runs',orders=a.orders,merged_from=[str(f) for f in a.merge],seed=a.seed,oneshot=tally.result())
        tag=f'_{Path(a.checkpoint).stem}' if a.checkpoint else '';name=f'oneshot_{a.orders}{tag}_{tally.draws}draws';show(f'one-shot (official 400 trials, {a.orders} orders)',res['oneshot'])
        np.savez(out/f'{name}_scores.npz',**arr);(out/f'{name}.json').write_text(json.dumps(res,indent=1)+'\n');print(f'merged into {out/name}.json');return
    w=a.run/(a.checkpoint or 'model_final.pt');tag=(f'_{Path(a.checkpoint).stem}' if a.checkpoint else '')+(f'_part{a.part}of{a.parts}' if a.parts>1 else '');lm=LM(a.run,a.device,w);ae=load_ae(a.ae,a.root,a.device);og=np.load(a.omniglot)
    summ=json.loads((a.run/'summary.json').read_text()) if (a.run/'summary.json').exists() and not a.checkpoint else {}
    res=dict(model=str(a.run),weights=w.name,weights_sha256=hashlib.sha256(w.read_bytes()).hexdigest(),autoencoder=a.ae.name,unit='nats per code token, full softmax; uniform over codes = %.4f'%math.log(D.CODES),seed=a.seed)
    codes=encode(ae,og['images'],a.device);name=f'results{tag}.json' if not a.only_oneshot else f'oneshot_{a.orders}{tag}.json'
    if not a.only_oneshot:
        res['corpus_val']=corpus_val(lm,a.data,a.root,summ.get('final_val_loss_by_set',{}),a.val_limit);np.save(out/'omniglot_codes.npy',codes.astype(np.uint16));res['omniglot_docs']=omniglot_docs(lm,ae,og,codes,out,a.docs,a.seed,a.device)
    print(f'omniglot: {len(codes)} images tokenized, {len(np.unique(codes))} of {D.CODES} codes used',flush=True)

    from omniglot_oneshot import load_runs,to32
    runs=load_runs(a.oneshot);tally=Tally(a.draws);flat=og['images'].reshape(len(codes),-1);found=0;mine=[i for i in range(len(runs)) if i%a.parts==a.part]
    for i in mine:
        tr,te,ans=runs[i];rng=np.random.default_rng([a.seed,1,i])                                                       # orders depend on the run only, not on how runs are split over machines
        s32=np.stack([to32(v) for v in tr]);q32=np.stack([to32(v) for v in te]);found+=sum(bool((flat==v.reshape(-1)).all(1).any()) for v in np.concatenate([s32,q32]))
        tally.add(*pair_scores(lm,encode(ae,s32,a.device),encode(ae,q32,a.device),a.draws,rng,a.orders),ans)
    res['oneshot']=dict(task='Omniglot 20-way within-alphabet one-shot, official all_runs.zip, 20 runs',orders=a.orders,runs=mine,images_found_in_heldout_set=f'{found}/{40*len(mine)}',**tally.result());show(f'one-shot ({20*len(mine)} official trials, {a.orders} orders)',res['oneshot'])
    np.savez(out/f'oneshot_{a.orders}{tag}_scores.npz',**{k:np.stack(v) for k,v in zip(KEYS,zip(*tally.raw))},run=np.array(mine))        # [runs,draws,test,class] log-probabilities
    res['seconds']=round(time.monotonic()-t0,1);res['model_tokens_per_second']=round(lm.tokens/max(lm.seconds,1e-9));(out/name).write_text(json.dumps(res,indent=1)+'\n')
    print(f"done in {res['seconds']:.0f}s, {res['model_tokens_per_second']} tokens/s through the model, results in {out/name}",flush=True)
if __name__=='__main__':main()
