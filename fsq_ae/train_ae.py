"""Sketch-corpus FSQ autoencoder: pixel-MSE or SSIM training with a fixed validation split; test used once.

Adapted from ~/MNIST-fsq-ae/train_ae.py. Changes: reads the 32x32 corpus (images.npy), 8x8 latent grid,
Muon for hidden conv kernels with AdamW for the rest (hybrid_optimizer.py), step-based schedule and
validation, per-source metrics, Weights & Biases logging. Held-out Omniglot is never read here.
"""
import argparse,hashlib,json,math,os,shutil,socket,time
from pathlib import Path
import numpy as np
import torch
from model import Autoencoder
from hybrid_optimizer import HybridOptimizer,optimizer_metadata
from ssim import ssim

SOURCES=['model.py','train_ae.py','check_model.py','hybrid_optimizer.py','batched_muon.py','vendor/muon_reference.py','ssim.py']
def emit(**kw):print(json.dumps(kw),flush=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1<<24),b''):h.update(block)
    return h.hexdigest()
def save_atomic(obj,p):
    t=p.with_suffix('.tmp');torch.save(obj,t);os.replace(t,p)
def make_split(source,label,meta,frac=.01,seed=0):
    """0 train, 1 validation, 2 test; about 1% each per source. Synthetic sources hold out whole
    glyphs, so jittered renders of one glyph never straddle splits."""
    rng=np.random.default_rng(seed);part=np.zeros(len(source),np.uint8)
    for s in meta['sources']:
        ids=np.flatnonzero(source==s['source_id'])
        if s['synthetic']:
            classes=rng.permutation(s['n_classes']);k=max(1,round(frac*len(classes)));lab=label[ids]
            part[ids[np.isin(lab,classes[:k])]]=1;part[ids[np.isin(lab,classes[k:2*k])]]=2
        else:
            p=rng.permutation(ids);k=max(1,round(frac*len(p)));part[p[:k]]=1;part[p[k:2*k]]=2
    return part
def lr_at(step,total,warm,peak=.001,floor=.00001):
    if step<warm:return peak*(step+1)/warm
    return floor+.5*(peak-floor)*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))
def to_float(x,ids):return x[ids][:,None].float()/255
@torch.inference_mode()
def evaluate(model,x,ids,batch=2048):
    """Per-image pixel MSE and per-image SSIM."""
    model.eval();errors=[];sims=[]
    for first in range(0,len(ids),batch):
        v=to_float(x,ids[first:first+batch]);pred,_=model(v);errors.append((pred-v).double().square().flatten(1).mean(1));sims.append(ssim(pred,v))
    return torch.cat(errors).cpu().numpy(),torch.cat(sims).cpu().numpy()
def by_source(errors,src,names):return {n:float(errors[src==i].mean()) for i,n in enumerate(names) if (src==i).any()}
def pair_grid(original,reconstruction,cols=8,scale=3):
    """uint8 mosaic of original|reconstruction pairs for eyeballing."""
    rows=(len(original)+cols-1)//cols;g=np.full((rows*33+1,cols*66+1),60,np.uint8)
    for i,(o,r) in enumerate(zip(original,reconstruction)):
        y,c=divmod(i,cols);g[1+y*33:33+y*33,1+c*66:33+c*66]=o;g[1+y*33:33+y*33,33+c*66:65+c*66]=r
    return np.kron(g,np.ones((scale,scale),np.uint8))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--corpus',type=Path,default=Path.home()/'omniglotProject/data/corpus32');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=float,default=10);p.add_argument('--batch',type=int,default=256);p.add_argument('--grid',type=int,choices=[8,6,4],default=8);p.add_argument('--loss',choices=['mse','ssim'],default='mse')
    p.add_argument('--optimizer',choices=['muon','adamw'],default='muon');p.add_argument('--evals-per-epoch',type=int,default=4)
    p.add_argument('--max-steps',type=int,default=0,help='smoke runs only')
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
    np.savez(out/'split.npz',train=fit,validation=val,test=test)
    (out/'source').mkdir(exist_ok=True)
    for n in SOURCES:shutil.copy(n,out/'source'/Path(n).name)
    x=torch.from_numpy(images).cuda();fit_ids=torch.from_numpy(fit).cuda();val_ids=torch.from_numpy(val).cuda();test_ids=torch.from_numpy(test).cuda()
    steps_per_epoch=math.ceil(len(fit)/a.batch);total=a.max_steps or round(a.epochs*steps_per_epoch);warm=max(1,round(.02*total))
    eval_every=max(1,min(total,steps_per_epoch//a.evals_per_epoch))
    model=Autoencoder(a.grid).cuda();GRID=model.grid;TOKENS=model.tokens
    if a.optimizer=='muon':
        opt=HybridOptimizer(model);set_lr=opt.set_base_lr
        optimizer=dict(name='Muon + AdamW',**optimizer_metadata(model),parameter_manifest=opt.manifest)
    else:
        opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.999),weight_decay=1e-4)
        def set_lr(lr):
            for g in opt.param_groups:g['lr']=lr
        optimizer=dict(name='AdamW',peak_lr=.001,min_lr=.00001,betas=[.9,.999],weight_decay=.0001)
    config=dict(seed=0,epochs=a.epochs,batch_size=a.batch,total_steps=total,steps_per_epoch=steps_per_epoch,warmup_steps=warm,eval_every_steps=eval_every,
        train_images=len(fit),validation_images=len(val),test_images=len(test),corpus_images=meta['n'],corpus_sources=names,excluded_sources=meta['excluded'],
        split='about 1% validation and 1% test per source, seed 0; synthetic sources (kanjivg, mmah) split by glyph',
        input='uint8 32x32 white-on-black corpus images divided by 255, no augmentation',loss='mean squared error over all images and 1024 pixels' if a.loss=='mse' else '1 - SSIM (11x11 Gaussian window, sigma 1.5, K1 .01, K2 .03, images zero-padded by 5 so border pixels get full weight), mean over images; no MSE term',loss_name=a.loss,
        levels=[7,5,5,5,5],codebook_size=4375,latent_grid=[GRID,GRID],latent_dimensions=5,tokens_per_image=TOKENS,no_bottleneck_bypass=True,
        optimizer=optimizer,schedule='2% linear warmup then cosine decay to 1% of peak; Muon follows the same shape at 20x',gradient_clip=1.0,
        precision='FP32 with TF32 convolution/matmul allowed',selection='minimum validation loss (the training objective) over the fixed step budget',
        parameters=sum(p.numel() for p in model.parameters()),host=socket.gethostname(),torch_version=str(torch.__version__),smoke=bool(a.max_steps),
        data_sha256={n:sha(a.corpus/n) for n in ['images.npy','source.npy','label.npy']},source_sha256={n:sha(n) for n in SOURCES},
        reference='https://arxiv.org/pdf/2309.15505 Appendix A.1',only_autoencoder_training=True)
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n');emit(event='setup',**{k:v for k,v in config.items() if k!='optimizer'},optimizer=optimizer['name'])
    import wandb
    run=wandb.init(project=a.wandb_project,name=a.name or out.name,group=f'corpus32-{GRID}x{GRID}',config=config,dir=str(out),mode=a.wandb)
    val_src=source[val];show=np.concatenate([val[val_src==i][:5] for i in range(len(names))])[:64];show_ids=torch.from_numpy(show).cuda()
    started=time.monotonic();best=float('inf');best_step=0;step=0;window=torch.zeros(2,device='cuda');window_n=0;since=torch.zeros(2,device='cuda');since_n=0;tick=started
    while step<total:
        model.train();perm=fit_ids[torch.randperm(len(fit_ids),device='cuda')]
        for first in range(0,len(perm),a.batch):
            lr=lr_at(step,total,warm);set_lr(lr)
            batch=to_float(x,perm[first:first+a.batch]);opt.zero_grad(set_to_none=True);pred,_=model(batch);mse_t=(pred-batch).square().mean();loss=mse_t if a.loss=='mse' else (1-ssim(pred,batch)).mean().float()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            stat=torch.stack([loss.detach(),mse_t.detach()]);step+=1;window+=stat;window_n+=1;since+=stat;since_n+=1
            if step%100==0:
                train_loss,mse=(window/window_n).tolist();assert math.isfinite(train_loss),'non-finite training loss';window.zero_();window_n=0
                row=dict(step=step,epoch=step/steps_per_epoch,batch_loss=train_loss,batch_mse=mse,lr=lr,seconds=time.monotonic()-started)
                emit(event='train_progress',**row);run.log({'train/loss':train_loss,'train/mse':mse,'train/lr':lr,'train/epoch':row['epoch'],'train/images_seen':step*a.batch},step=step)
            if step%eval_every==0 or step==total:
                errors,sims=evaluate(model,x,val_ids);mse=float(errors.mean());sim=float(sims.mean());objective=mse if a.loss=='mse' else 1-sim;improved=objective<best
                per=by_source(errors,val_src,names);per_sim=by_source(sims,val_src,names)
                if improved:
                    best=objective;best_step=step;save_atomic(dict(model=model.state_dict(),config=config,step=step,validation_loss=objective,validation_mse=mse,validation_ssim=sim),out/'best.pt')
                now=time.monotonic();train_loss,train_mse=(since/since_n).tolist()
                row=dict(step=step,epoch=step/steps_per_epoch,train_loss=train_loss,train_mse=train_mse,validation_loss=objective,validation_mse=mse,validation_ssim=sim,
                    best_validation_loss=best,best_step=best_step,lr=lr,images_per_second=since_n*a.batch/(now-tick),elapsed=now-started,
                    validation_mse_by_source=per,validation_ssim_by_source=per_sim)
                since.zero_();since_n=0
                with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                emit(event='validation',**row)
                with torch.inference_mode():rec=(model(to_float(x,show_ids))[0][:,0]*255).round().byte().cpu().numpy()
                run.log({'val/loss':objective,'val/best_loss':best,'val/mse':mse,'val/ssim':sim,'val/psnr':-10*math.log10(mse),'train/loss_since_eval':train_loss,'train/mse_since_eval':train_mse,
                    'train/images_per_second':row['images_per_second'],**{f'val_by_source/{k}':v for k,v in per.items()},**{f'val_ssim_by_source/{k}':v for k,v in per_sim.items()},'val/reconstructions':wandb.Image(pair_grid(images[show],rec),caption='original | reconstruction')},step=step)
                save_atomic(dict(model=model.state_dict(),optimizer=opt.state_dict(),config=config,step=step,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),out/'last.pt')
                model.train();tick=time.monotonic()
            if step>=total:break
    training_seconds=time.monotonic()-started
    best_state=torch.load(out/'best.pt',map_location='cuda',weights_only=True);model.load_state_dict(best_state['model']);model.eval()
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    val_errors,val_sims=evaluate(model,x,val_ids);test_errors,test_sims=evaluate(model,x,test_ids)
    train_errors,train_sims=evaluate(model,x,fit_ids[torch.from_numpy(np.random.default_rng(1).choice(len(fit),min(100000,len(fit)),replace=False)).cuda()])
    hist=np.zeros(4375,dtype=np.int64);tokens=[]
    with torch.inference_mode():
        for first in range(0,len(test),2048):
            inp=to_float(x,test_ids[first:first+2048]);ids=model.encode_tokens(inp);decoded=model.decode_tokens(ids);direct,_=model(inp)
            torch.testing.assert_close(decoded,direct,atol=2e-6,rtol=2e-5)
            tokens.append(ids.cpu().numpy());hist+=np.bincount(ids.cpu().numpy().ravel(),minlength=4375)
        pick=np.sort(np.random.default_rng(2).choice(len(test),min(256,len(test)),replace=False))
        recon=(model(to_float(x,test_ids[torch.from_numpy(pick).cuda()]))[0][:,0]*255).round().byte().cpu().numpy()
    tokens=np.concatenate(tokens);assert tokens.shape==(len(test),TOKENS) and hist.sum()==len(test)*TOKENS
    np.save(out/'test_tokens.npy',tokens.astype(np.uint16));np.save(out/'test_per_image_mse.npy',test_errors);np.save(out/'test_per_image_ssim.npy',test_sims);np.save(out/'validation_per_image_mse.npy',val_errors)
    np.savez_compressed(out/'reconstructions.npz',original=images[test[pick]],reconstructed=recon,source=source[test[pick]],corpus_indices=test[pick])
    probs=hist[hist>0]/hist.sum();entropy=float(-(probs*np.log2(probs)).sum());test_src=source[test]
    result=dict(loss=a.loss,train_mse_100k_sample=float(train_errors.mean()),validation_mse=float(val_errors.mean()),test_mse=float(test_errors.mean()),
        train_ssim_100k_sample=float(train_sims.mean()),validation_ssim=float(val_sims.mean()),test_ssim=float(test_sims.mean()),
        test_rmse=float(np.sqrt(test_errors.mean())),test_psnr_from_global_mse=float(-10*np.log10(test_errors.mean())),
        test_mse_8bit_scale=float(test_errors.mean()*255**2),test_images=len(test),test_pixels=len(test)*1024,best_step=best_step,steps=step,
        epochs_completed=step/steps_per_epoch,training_seconds=training_seconds,parameters=config['parameters'],optimizer=optimizer['name'],
        codebook_size=4375,test_used_codes=int((hist>0).sum()),test_code_utilization=float((hist>0).mean()),marginal_code_entropy_bits=entropy,
        marginal_effective_codes=float(2**entropy),per_source_test_mse=by_source(test_errors,test_src,names),per_source_test_ssim=by_source(test_sims,test_src,names),
        per_source_test_images={n:int((test_src==i).sum()) for i,n in enumerate(names)},
        test_per_image_mse_percentiles={str(q):float(np.quantile(test_errors,q)) for q in [.5,.9,.95,.99]},
        best_checkpoint_sha256=sha(out/'best.pt'),decode_from_integer_tokens_verified=True,selection_used_test=False,
        heldout_omniglot_used=False,stop_reason='smoke_step_limit' if a.max_steps else 'completed_step_budget')
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');np.save(out/'test_code_histogram.npy',hist);emit(event='complete',**result)
    run.summary.update({f'test/{k}':v for k,v in result.items() if isinstance(v,(int,float))});run.summary.update({f'test_by_source/{k}':v for k,v in result['per_source_test_mse'].items()});run.summary.update({f'test_ssim_by_source/{k}':v for k,v in result['per_source_test_ssim'].items()})
    run.log({'test/reconstructions':wandb.Image(pair_grid(images[test[pick]][:128],recon[:128]),caption='test: original | reconstruction')},step=step);run.finish()
if __name__=='__main__':main()
