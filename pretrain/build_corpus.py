"""Materialize pretraining documents as a spark-gpt document cache, with a fresh warp for every warped image slot.

GPU step. Documents come from docs.Documents (a pure function of seed, split, index). An image slot the generator marks as drawn
(version 0, 20%) takes its codes from the token table (tokens.npy[:,0], the image as drawn); every other slot is warped anew by
augment.py and encoded here, so no (image, warp) pair is ever shown twice. Omniglot is not in the corpus and is never read here.

Token ids: the 4,441 of docs.py, then BOS 4441, EOS 4442, PAD 4443 (vocabulary 4,444). One document is
BOS + 31 images * 130 tokens + EOS = 4,032 tokens; only code tokens (id < 4375) are meant to be scored.

Output (--out) is spark-gpt's cache format, one shard per --shard-docs documents:
  shard_00000.tokens.u16   uint16 tokens of the shard's documents, back to back
  shard_00000.offsets.i64  document boundaries
  shard_00000.bytes.i32    zeros (no text)
  shard_00000.json         written last: sha256 of the tokens, counts by kind, reconstruction SSIM of a sample
  manifest.json            written by --finalize once every shard is present
Shard s is a pure function of (--seed, split, s) on a given machine, and a finished shard is skipped, so the build can be stopped
and restarted, and split across machines with --part/--parts (shards with s % parts == part); copy the shards together, then
--finalize on each machine. --kind keeps only documents of one kind (for validation sets), scanning indices from --first.

  python build_corpus.py ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/data/pretrain_10b --docs 2481390 --part 0 --parts 2
  python build_corpus.py ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/data/pretrain_10b --docs 2481390 --finalize"""
import argparse,hashlib,json,socket,sys,time
from pathlib import Path
import numpy as np
import docs as D

BOS=D.VOCAB;EOS=BOS+1;PAD=BOS+2;VOCAB=BOS+3;IMAGES=31;DOC_TOKENS=2+IMAGES*D.IMAGE_TOKENS
FORMAT='sparkgpt-doc-cache-v1'
TOKENIZER=dict(type='image-tokens-v1',vocab_size=VOCAB,bos=BOS,eos=EOS,pad=PAD,loss_below=D.CODES,codes=D.CODES,positions=D.POSITIONS,
    position_base=D.POS0,image_start=D.IMG_START,image_end=D.IMG_END,image_tokens=D.IMAGE_TOKENS)

def names(s):return {k:f'shard_{s:05d}.{e}' for k,e in (('tokens','tokens.u16'),('offsets','offsets.i64'),('bytes','bytes.i32'),('info','json'))}

def assemble(codes,order):
    """codes [n,31,64] row-major code index, order [n,31,64] position order -> uint16 [n,4032] documents."""
    n=len(codes);img=np.empty((n,IMAGES,D.IMAGE_TOKENS),np.uint16);img[...,0]=D.IMG_START;img[...,-1]=D.IMG_END
    img[...,1:-1:2]=D.POS0+order;img[...,2:-1:2]=np.take_along_axis(codes,order,2)
    out=np.empty((n,DOC_TOKENS),np.uint16);out[:,0]=BOS;out[:,-1]=EOS;out[:,1:-1]=img.reshape(n,-1);return out

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,default=Path.home()/'omniglotProject/data/pretrain_v1')
    p.add_argument('--corpus',type=Path,default=Path.home()/'omniglotProject/data/corpus32');p.add_argument('--split',default='train');p.add_argument('--docs',type=int,required=True)
    p.add_argument('--shard-docs',type=int,default=10000);p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);p.add_argument('--kind',default='')
    p.add_argument('--first',type=int,default=0);p.add_argument('--seed',type=int,default=0);p.add_argument('--batch',type=int,default=8192);p.add_argument('--device',default='cuda')
    p.add_argument('--finalize',action='store_true');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);shards=-(-a.docs//a.shard_docs);tm=json.loads((a.root/'tokens_meta.json').read_text());cfg=json.loads((a.run/'config.json').read_text())
    meta=json.loads((a.corpus/'meta.json').read_text());assert 'omniglot' in meta['excluded'] and all(s['source']!='omniglot' for s in meta['sources'])
    assert tm['autoencoder']==a.run.name,'the token table was made with a different autoencoder';assert not a.kind or shards==1,'--kind needs a single shard'
    if a.finalize:return finalize(a,shards,tm)
    import torch;import augment as aug
    sys.path.insert(0,str(a.run.resolve().parents[1]));from model import RevealAutoencoder;from ssim import ssim
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    assert hashlib.sha256((a.run/'best.pt').read_bytes()).hexdigest()==tm['autoencoder_checkpoint_sha256'],'best.pt differs from the one that made the token table'
    model=RevealAutoencoder(cfg['latent_grid'][0],cfg.get('width',1)).to(a.device);model.load_state_dict(torch.load(a.run/'best.pt',map_location=a.device,weights_only=True)['model']);model.eval()
    images=np.load(a.corpus/'images.npy');drawn=np.ascontiguousarray(np.load(a.root/'tokens.npy',mmap_mode='r')[:,0]);gen_docs=D.Documents(a.root,a.split,seed=a.seed)
    assert gen_docs.images==IMAGES and len(images)==len(drawn);host=socket.gethostname();t0=time.monotonic()
    for s in range(shards):
        nm=names(s)
        if s%a.parts!=a.part or (a.out/nm['info']).exists():continue
        t=time.monotonic()
        if a.kind:
            ids=[];i=a.first
            while len(ids)<a.docs:
                if gen_docs.document(i)['kind']==a.kind:ids.append(i)
                i+=1
        else:ids=range(a.first+s*a.shard_docs,a.first+min(a.docs,(s+1)*a.shard_docs))
        dd=[gen_docs.document(i) for i in ids];n=len(dd);img=np.stack([d['images'] for d in dd]).reshape(-1);ver=np.stack([d['version'] for d in dd]).reshape(-1);order=np.stack([d['order'] for d in dd])
        kinds={k:sum(d['kind']==k for d in dd) for k in ('random','classes','classes_cross')};codes=np.empty((n*IMAGES,D.POSITIONS),np.uint16);w=np.flatnonzero(ver>0);codes[ver==0]=drawn[img[ver==0]]
        gen=torch.Generator().manual_seed(int(np.random.SeedSequence([a.seed,D.SPLITS[a.split],int(bool(a.kind)),a.first,s]).generate_state(1)[0]));changed=0;q=None
        with torch.inference_mode():
            for j in range(0,len(w),a.batch):
                x=torch.from_numpy(images[img[w[j:j+a.batch]]]).to(a.device)[:,None].float()/255;x,ch=aug.augment(x,gen,identity=0.);changed+=int(ch.sum())
                k=model.encode_tokens(x);codes[w[j:j+a.batch]]=k.cpu().numpy()
                if j==0:q=ssim(model.decode_tokens(k),x).double().mean().item()
        assert int(codes.max())<D.CODES;out=assemble(codes.reshape(n,IMAGES,D.POSITIONS).astype(np.int64),order);raw=out.tobytes()
        (a.out/(nm['tokens']+'.tmp')).write_bytes(raw);(a.out/(nm['tokens']+'.tmp')).rename(a.out/nm['tokens'])
        (np.arange(n+1,dtype=np.int64)*DOC_TOKENS).tofile(a.out/nm['offsets']);np.zeros(n,np.int32).tofile(a.out/nm['bytes'])
        info=dict(shard=s,docs=n,tokens_count=n*DOC_TOKENS,sha256=hashlib.sha256(raw).hexdigest(),first_index=int(ids[0]),last_index=int(ids[-1]),kinds=kinds,image_slots=n*IMAGES,
            slots_as_drawn=int((ver==0).sum()),slots_warped=int(changed),slots_warp_left_as_drawn=int(len(w)-changed),sample_reconstruction_ssim=q,host=host,seconds=round(time.monotonic()-t,1))
        (a.out/nm['info']).write_text(json.dumps(info,indent=1)+'\n')
        print(f'shard {s}/{shards}: {n} docs, {len(w)} slots encoded, ssim {q:.4f}, {info["seconds"]:.0f}s (total {time.monotonic()-t0:.0f}s)',flush=True)

def finalize(a,shards,tm):
    infos=[];missing=[s for s in range(shards) if not (a.out/names(s)['info']).exists()];assert not missing,f'missing shards {missing[:20]}'
    for s in range(shards):
        nm=names(s);i=json.loads((a.out/nm['info']).read_text());assert (a.out/nm['tokens']).stat().st_size==2*i['tokens_count'];infos.append((nm,i))
    docs=sum(i['docs'] for _,i in infos);assert docs==a.docs,(docs,a.docs);tokens=sum(i['tokens_count'] for _,i in infos);g=D.Documents(a.root,a.split,seed=a.seed)
    sel=dict(split=a.split,seed=a.seed,docs=a.docs,shard_docs=a.shard_docs,kind=a.kind or 'all',first=a.first,images_per_document=IMAGES,random_frac=g.random_frac,cross_frac=g.cross_frac,
        max_classes=g.max_classes,drawn_frac=g.drawn_frac,warps='a fresh warp per warped image slot (augment.py defaults, identity 0)',autoencoder=tm['autoencoder'],
        autoencoder_checkpoint_sha256=tm['autoencoder_checkpoint_sha256'])
    stats={k:sum(i[k] for _,i in infos) for k in ('image_slots','slots_as_drawn','slots_warped','slots_warp_left_as_drawn')};stats['kinds']={k:sum(i['kinds'][k] for _,i in infos) for k in infos[0][1]['kinds']}
    stats['sample_reconstruction_ssim']=float(np.mean([i['sample_reconstruction_ssim'] for _,i in infos if i['sample_reconstruction_ssim'] is not None]))
    man=dict(format=FORMAT,tokenizer=TOKENIZER,source=dict(kind='image documents',files=[dict(name=nm['tokens'],bytes=2*i['tokens_count'],sha256=i['sha256']) for nm,i in infos]),selection=sel,
        filter_stats=stats,docs=docs,tokens=tokens,loss_tokens=tokens-docs,text_bytes=0,
        shards=[dict(tokens=nm['tokens'],offsets=nm['offsets'],bytes=nm['bytes'],docs=i['docs'],tokens_count=i['tokens_count'],text_bytes=0) for nm,i in infos])
    (a.out/'manifest.json').write_text(json.dumps(man,indent=1)+'\n');print(json.dumps(dict(out=str(a.out),docs=docs,tokens=tokens,**stats),indent=1))
if __name__=='__main__':main()
