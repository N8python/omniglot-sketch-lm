"""Train the FSQ autoencoder from scratch, end to end, with token masking mixed in from the first step.

Same data, split, seed, optimizer split, schedule and padded 1 - SSIM loss as train_ae.py --loss ssim. The difference: for each
training image a reveal count k is drawn (uniform over 0..T, with --full-frac of images forced to k=T) and a uniformly random
k-subset of latent positions is kept; the decoder (model.RevealAutoencoder) sees the other positions as hidden, and the target is
the image with the pixel cells of hidden tokens set to 0. Unlike train_reveal.py the encoder trains too, so it can learn tokens
that each describe their own cell. Held-out Omniglot is never read here.

--augment trains on warped images (../pretrain/augment.py: a random affine + elastic warp per image per step, 20% left as drawn),
which is what the pretraining corpus is tokenized from. Checkpoint selection then uses validation images warped the same way,
and results are reported separately on images as drawn and on warped images. --init starts from an existing checkpoint and
--lr-scale lowers the whole learning-rate schedule, for fine-tuning.
"""
import argparse,json,math,shutil,socket,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pretrain'))
import numpy as np
import torch
from model import RevealAutoencoder
from hybrid_optimizer import HybridOptimizer,optimizer_metadata
from ssim import ssim
from train_ae import emit,sha,save_atomic,make_split,lr_at,to_float,by_source
from train_reveal import ranks,sample_reveal,progress_sheet,FRACTIONS
import augment as aug

SOURCES=['model.py','train_masked.py','train_reveal.py','train_ae.py','hybrid_optimizer.py','batched_muon.py','vendor/muon_reference.py','ssim.py','../pretrain/augment.py']

@torch.inference_mode()
def measure(model,x,ids,reveal,hard=False,batch=2048):
    """Encode, hide, decode. SSIM against the masked target, MSE inside revealed cells, output inside hidden cells (target 0)."""
    s=torch.zeros(5,dtype=torch.float64,device='cuda');sims=[]
    for f in range(0,len(ids),batch):
        img=to_float(x,ids[f:f+batch]);r=reveal[f:f+batch];m=model.pixel_mask(r);target=img*m;pred=model.decode_tokens(model.encode_tokens(img),r)
        if hard:pred=pred*m
        e=(pred-target).double().square();h=1-m;sims.append(ssim(pred,target));s+=torch.stack([(e*m).sum(),m.sum(),(e*h).sum(),h.sum(),(pred.double()*h).sum()])
    a,na,b,nb,c=s.tolist();sims=torch.cat(sims).cpu().numpy()
    return dict(ssim=float(sims.mean()),revealed_mse=a/na if na else None,hidden_mse=b/nb if nb else None,hidden_mean=c/nb if nb else None),sims

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--corpus',type=Path,default=Path.home()/'omniglotProject/data/corpus32');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=float,default=10);p.add_argument('--batch',type=int,default=256);p.add_argument('--grid',type=int,choices=[8,4],default=8);p.add_argument('--full-frac',type=float,default=.25);p.add_argument('--width',type=float,default=1)
    p.add_argument('--augment',action='store_true');p.add_argument('--init',type=Path,default=None);p.add_argument('--lr-scale',type=float,default=1.)
    p.add_argument('--evals-per-epoch',type=int,default=4);p.add_argument('--max-steps',type=int,default=0,help='smoke runs only')
    p.add_argument('--wandb',choices=['online','disabled'],default='online');p.add_argument('--wandb-project',default='omniglot-fsq-ae');p.add_argument('--name',default=None)
    a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'config.json').exists(),'Do not overwrite a run'
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    torch.backends.cudnn.benchmark=True;torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    meta=json.loads((a.corpus/'meta.json').read_text());names=[s['source'] for s in meta['sources']]
    assert 'omniglot' not in names and 'omniglot' in meta['excluded'],'Omniglot is held out and must not be in the training corpus'
    images=np.load(a.corpus/'images.npy');source=np.load(a.corpus/'source.npy');label=np.load(a.corpus/'label.npy')
    assert images.dtype==np.uint8 and images.shape==(meta['n'],32,32) and len(source)==len(label)==meta['n']
    part=make_split(source,label,meta);fit=np.flatnonzero(part==0);val=np.flatnonzero(part==1);test=np.flatnonzero(part==2)
    np.savez(out/'split.npz',train=fit,validation=val,test=test);(out/'source').mkdir(exist_ok=True)
    for n in SOURCES:shutil.copy(n,out/'source'/Path(n).name)
    x=torch.from_numpy(images).cuda();fit_ids=torch.from_numpy(fit).cuda();val_ids=torch.from_numpy(val).cuda();test_ids=torch.from_numpy(test).cuda()
    steps_per_epoch=math.ceil(len(fit)/a.batch);total=a.max_steps or round(a.epochs*steps_per_epoch);warm=max(1,round(.02*total));eval_every=max(1,min(total,steps_per_epoch//a.evals_per_epoch))
    model=RevealAutoencoder(a.grid,a.width).cuda();GRID=model.grid;T=model.tokens
    if a.init:model.load_state_dict(torch.load(a.init,map_location='cuda',weights_only=True)['model'])
    opt=HybridOptimizer(model);agen=torch.Generator().manual_seed(1)
    def warped(ids,seed,identity):
        """A fixed warped copy of some corpus images, as uint8 like the corpus, with its own index."""
        g=torch.Generator().manual_seed(seed);return torch.cat([(aug.augment(to_float(x,ids[f:f+4096]),g,identity=identity)[0][:,0]*255).round().byte() for f in range(0,len(ids),4096)]),torch.arange(len(ids),device='cuda')
    optimizer=dict(name='Muon + AdamW',**optimizer_metadata(model),parameter_manifest=opt.manifest)
    ks=sorted({round(f*T) for f in FRACTIONS});val_ks=sorted({round(f*T) for f in (0,.25,.5,.75,1)})
    config=dict(task='autoencoder trained end to end with token masking from the first step'+(', fine-tuned from a checkpoint' if a.init else ', from scratch'),seed=0,epochs=a.epochs,batch_size=a.batch,total_steps=total,steps_per_epoch=steps_per_epoch,
        warmup_steps=warm,eval_every_steps=eval_every,train_images=len(fit),validation_images=len(val),test_images=len(test),corpus_images=meta['n'],corpus_sources=names,excluded_sources=meta['excluded'],
        split='about 1% validation and 1% test per source, seed 0; synthetic sources (kanjivg, mmah) split by glyph',input='uint8 32x32 white-on-black corpus images divided by 255'+(', warped per image per step by pretrain/augment.py' if a.augment else ', no augmentation'),
        augmentation=dict(aug.DEFAULT) if a.augment else None,init=str(a.init) if a.init else None,init_sha256=sha(a.init) if a.init else None,lr_scale=a.lr_scale,
        reveal_sampling=f'per image: k uniform over 0..{T}, forced to {T} with probability {a.full_frac}; then a uniformly random k-subset of positions',full_frac=a.full_frac,
        decoder_input='5 code channels (zeroed where hidden) + 1 hidden-flag channel',target=f'original image with the {model.cell}x{model.cell} pixel cell of every hidden token set to 0',
        loss='1 - SSIM against that target (11x11 Gaussian window, sigma 1.5, K1 .01, K2 .03, zero-padded by 5), mean over images',loss_name='ssim',
        levels=[7,5,5,5,5],codebook_size=4375,width=a.width,channels=[m.out_channels for m in model.encoder if isinstance(m,torch.nn.Conv2d)][:-1],latent_grid=[GRID,GRID],latent_dimensions=5,tokens_per_image=T,optimizer=optimizer,
        schedule='2% linear warmup then cosine decay to 1% of peak; Muon follows the same shape at 20x',gradient_clip=1.0,precision='FP32 with TF32 convolution/matmul allowed',
        selection='minimum validation loss under the training reveal distribution with fixed masks'+(' on validation images warped as in training (20% as drawn)' if a.augment else '')+', over the fixed step budget',parameters=sum(p.numel() for p in model.parameters()),
        host=socket.gethostname(),torch_version=str(torch.__version__),smoke=bool(a.max_steps),data_sha256={n:sha(a.corpus/n) for n in ['images.npy','source.npy','label.npy']},source_sha256={n:sha(n) for n in SOURCES})
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n');emit(event='setup',**{k:v for k,v in config.items() if k!='optimizer'},optimizer=optimizer['name'])
    import wandb
    run=wandb.init(project=a.wandb_project,name=a.name or out.name,group=f'corpus32-{GRID}x{GRID}',job_type='masked-finetune' if a.init else 'masked-from-scratch',config=config,dir=str(out),mode=a.wandb)
    val_reveal=sample_reveal(len(val),T,a.full_frac,torch.Generator().manual_seed(11),'cpu').cuda();val_rank=ranks(len(val),T,12);val_src=source[val]
    xv,xv_ids=warped(val_ids,21,aug.DEFAULT['identity']) if a.augment else (x,val_ids);xw,xw_ids=warped(val_ids,22,0.) if a.augment else (None,None)   # selection set; all-warped set
    show_t=torch.from_numpy(np.concatenate([np.flatnonzero(val_src==i)[:2] for i in range(len(names))])).cuda()
    def show_grid():
        with torch.inference_mode():
            img=to_float(x,val_ids[show_t]);tok=model.encode_tokens(img);cols=[img]+[model.decode_tokens(tok,val_rank[show_t]<k) for k in val_ks]
        g=(torch.cat(cols,3)[:,0]*255).round().byte().cpu().numpy();return np.kron(np.concatenate(list(g),0),np.ones((3,3),np.uint8))
    started=time.monotonic();best=float('inf');best_step=0;step=0;window=torch.zeros(1,device='cuda');window_n=0;since=torch.zeros(1,device='cuda');since_n=0;tick=started
    while step<total:
        model.train();perm=fit_ids[torch.randperm(len(fit_ids),device='cuda')]
        for first in range(0,len(perm),a.batch):
            lr=lr_at(step,total,warm)*a.lr_scale;opt.set_base_lr(lr);batch=to_float(x,perm[first:first+a.batch])
            if a.augment:batch=aug.augment(batch,agen)[0]
            reveal=sample_reveal(len(batch),T,a.full_frac);target=batch*model.pixel_mask(reveal);opt.zero_grad(set_to_none=True)
            pred=model.decode_codes(model.encode(batch),reveal);loss=(1-ssim(pred,target)).mean().float()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            step+=1;window+=loss.detach();window_n+=1;since+=loss.detach();since_n+=1
            if step%100==0:
                train_loss=(window/window_n).item();assert math.isfinite(train_loss),'non-finite training loss';window.zero_();window_n=0
                emit(event='train_progress',step=step,epoch=step/steps_per_epoch,batch_loss=train_loss,lr=lr,seconds=time.monotonic()-started)
                run.log({'train/loss':train_loss,'train/lr':lr,'train/epoch':step/steps_per_epoch,'train/images_seen':step*a.batch},step=step)
            if step%eval_every==0 or step==total:
                model.eval();objective=1-measure(model,xv,xv_ids,val_reveal)[0]['ssim'];curve={k:measure(model,x,val_ids,val_rank<k)[0] for k in val_ks};improved=objective<best
                wcurve={k:measure(model,xw,xw_ids,val_rank<k)[0] for k in val_ks} if a.augment else {}
                if improved:best=objective;best_step=step;save_atomic(dict(model=model.state_dict(),config=config,step=step,validation_loss=objective),out/'best.pt')
                now=time.monotonic();train_loss=(since/since_n).item()
                row=dict(step=step,epoch=step/steps_per_epoch,train_loss=train_loss,validation_loss=objective,best_validation_loss=best,best_step=best_step,lr=lr,
                    images_per_second=since_n*a.batch/(now-tick),elapsed=now-started,validation_by_revealed={str(k):v for k,v in curve.items()},validation_warped_by_revealed={str(k):v for k,v in wcurve.items()})
                since.zero_();since_n=0
                with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                emit(event='validation',**row)
                log={'val/loss':objective,'val/best_loss':best,'train/loss_since_eval':train_loss,'train/images_per_second':row['images_per_second'],
                    'val/progress':wandb.Image(show_grid(),caption='original | '+' | '.join(f'{k} revealed' for k in val_ks))}
                for k,v in curve.items():log.update({f'val_k{k:02d}/{n}':q for n,q in v.items() if q is not None})
                for k,v in wcurve.items():log.update({f'val_warped_k{k:02d}/{n}':q for n,q in v.items() if q is not None})
                run.log(log,step=step);save_atomic(dict(model=model.state_dict(),optimizer=opt.state_dict(),config=config,step=step),out/'last.pt')
                model.train();tick=time.monotonic()
            if step>=total:break
    training_seconds=time.monotonic()-started
    model.load_state_dict(torch.load(out/'best.pt',map_location='cuda',weights_only=True)['model']);model.eval()
    test_rank=ranks(len(test),T,13);test_src=source[test];curve={}
    for k in ks:curve[str(k)]={'model':measure(model,x,test_ids,test_rank<k)[0],'model_hard_masked':measure(model,x,test_ids,test_rank<k,hard=True)[0]}
    full,full_sims=measure(model,x,test_ids,test_rank<T);hist=np.zeros(4375,dtype=np.int64)
    with torch.inference_mode():
        for f in range(0,len(test),2048):hist+=np.bincount(model.encode_tokens(to_float(x,test_ids[f:f+2048])).cpu().numpy().ravel(),minlength=4375)
    probs=hist[hist>0]/hist.sum();entropy=float(-(probs*np.log2(probs)).sum())
    training_dist=measure(model,x,test_ids,sample_reveal(len(test),T,a.full_frac,torch.Generator().manual_seed(14),'cpu').cuda())[0]
    extra={}
    if a.augment:
        xt,xt_ids=warped(test_ids,23,0.);wfull,wsims=measure(model,xt,xt_ids,test_rank<T)
        extra=dict(warped_test_fully_revealed_ssim=wfull['ssim'],warped_test_fully_revealed_mse=wfull['revealed_mse'],warped_test_fully_revealed_ssim_by_source=by_source(wsims,test_src,names),
            warped_test_by_revealed={str(k):measure(model,xt,xt_ids,test_rank<k)[0] for k in ks},warped_note='every test image warped once with pretrain/augment.py (seed 23, none left as drawn); the unprefixed test numbers are on images as drawn')
    result=dict(test_images=len(test),best_step=best_step,steps=step,epochs_completed=step/steps_per_epoch,training_seconds=training_seconds,parameters=config['parameters'],
        fully_revealed_test_ssim=full['ssim'],fully_revealed_test_mse=full['revealed_mse'],fully_revealed_test_ssim_by_source=by_source(full_sims,test_src,names),
        test_under_training_reveal_distribution=training_dist,test_by_revealed=curve,test_used_codes=int((hist>0).sum()),marginal_code_entropy_bits=entropy,**extra,
        metric_notes='ssim is against the image with hidden cells blacked out; revealed_mse is over pixels of revealed cells; hidden_mse and hidden_mean are what the decoder outputs in hidden cells, where the target is 0',
        best_checkpoint_sha256=sha(out/'best.pt'),selection_used_test=False,heldout_omniglot_used=False,stop_reason='smoke_step_limit' if a.max_steps else 'completed_step_budget')
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');emit(event='complete',**result)
    sheet_ks=sorted({round(f*T) for f in (1/8,1/4,3/8,1/2,5/8,3/4,7/8,1)});rng=np.random.default_rng(3);blocks=[]
    with torch.inference_mode():
        for name in ('emnist','hasy','dhcd','banglalekha','quickdraw','kanjivg','mmah','crohme'):
            j=int(rng.choice(np.flatnonzero(test_src==names.index(name))));img=to_float(x,test_ids[j:j+1]);tok=model.encode_tokens(img);R=[test_rank[j:j+1]<k for k in sheet_ks]
            blocks.append((name,img[0,0].cpu().numpy(),{'target':[(img*model.pixel_mask(r))[0,0].cpu().numpy() for r in R],'decoded':[model.decode_tokens(tok,r)[0,0].cpu().numpy() for r in R]}))
    progress_sheet(out/'progress_sheet.png',blocks,sheet_ks)
    run.summary.update({'test/fully_revealed_ssim':full['ssim'],'test/fully_revealed_mse':full['revealed_mse'],**{f'test_k{k}/{v}_{n}':q for k,c in curve.items() for v,m in c.items() for n,q in m.items() if q is not None}})
    run.log({'test/progress_sheet':wandb.Image(str(out/'progress_sheet.png'))},step=step);run.finish()
if __name__=='__main__':main()
