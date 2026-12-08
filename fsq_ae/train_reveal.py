"""Fine-tune only the decoder of a trained FSQ autoencoder so it decodes a partly revealed token grid.

Use case: tokens are generated one at a time in random order and the image is decoded along the way. The decoder must draw the
revealed tokens faithfully and leave the pixel cells of hidden tokens black instead of guessing what is there.

The encoder is frozen and never run during training: tokens for the whole corpus are computed once with the base model, so they
are bit-identical to the base run's. Each training image gets a reveal count k (uniform over 0..T, with --full-frac of images
forced to k=T) and a uniformly random k-subset of positions; that is the state distribution of random-order generation. The
target is the original image with the cells of hidden tokens set to 0, and the loss is the base run's padded 1 - SSIM.
Held-out Omniglot is never read here.
"""
import argparse,json,math,shutil,socket,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from model import Autoencoder,RevealAutoencoder
from hybrid_optimizer import HybridOptimizer,optimizer_metadata
from ssim import ssim
from train_ae import emit,sha,save_atomic,make_split,lr_at,to_float,by_source

SOURCES=['model.py','train_reveal.py','train_ae.py','hybrid_optimizer.py','batched_muon.py','vendor/muon_reference.py','ssim.py']
FRACTIONS=(0,1/16,1/8,1/4,3/8,1/2,5/8,3/4,7/8,1)

def ranks(n,T,seed):
    """A fixed random reveal order per image: position p is revealed at step rank[p]. rank<k is a uniform k-subset, nested in k."""
    return torch.rand(n,T,generator=torch.Generator().manual_seed(seed)).argsort(1).argsort(1).cuda()
def sample_reveal(n,T,full_frac,gen=None,device='cuda'):
    k=torch.randint(0,T+1,(n,),generator=gen,device=device);k[torch.rand(n,generator=gen,device=device)<full_frac]=T
    return torch.rand(n,T,generator=gen,device=device).argsort(1).argsort(1)<k[:,None]

@torch.inference_mode()
def measure(decode,model,x,tokens,ids,reveal,hard=False,batch=2048):
    """SSIM against the masked target, MSE inside revealed cells, and what the decoder puts in hidden cells (target there is 0).
    hard=True multiplies the output by the reveal mask, as a caller could always do."""
    s=torch.zeros(5,dtype=torch.float64,device='cuda');sims=[]
    for f in range(0,len(ids),batch):
        i=ids[f:f+batch];r=reveal[f:f+batch];m=model.pixel_mask(r);target=to_float(x,i)*m;pred=decode(tokens[i].long(),r)
        if hard:pred=pred*m
        e=(pred-target).double().square();h=1-m;sims.append(ssim(pred,target));s+=torch.stack([(e*m).sum(),m.sum(),(e*h).sum(),h.sum(),(pred.double()*h).sum()])
    a,na,b,nb,c=s.tolist();sims=torch.cat(sims).cpu().numpy()
    return dict(ssim=float(sims.mean()),revealed_mse=a/na if na else None,hidden_mse=b/nb if nb else None,hidden_mean=c/nb if nb else None),sims

def progress_sheet(path,blocks,ks,scale=3):
    """blocks: (label, original, {row name: [image per k]}). One block per test image, one column per reveal count."""
    t=32*scale;g=2;left=96;top=18;font=ImageFont.load_default(size=11);rows=sum(len(b[2]) for b in blocks)
    im=Image.new('RGB',(left+(len(ks)+1)*(t+g)+6,top+rows*(t+g)+len(blocks)*8+6),(46,52,72));d=ImageDraw.Draw(im)
    d.text((left,3),'original',fill=(235,235,235),font=font)
    for j,k in enumerate(ks):d.text((left+(j+1)*(t+g),3),f'{k} revealed',fill=(235,235,235),font=font)
    tile=lambda a:Image.fromarray(np.round(np.clip(a,0,1)*255).astype(np.uint8)).resize((t,t),Image.NEAREST)
    y=top
    for label,orig,series in blocks:
        for n,(name,imgs) in enumerate(series.items()):
            if n==0:d.text((4,y+2),label,fill=(170,190,230),font=font);im.paste(tile(orig),(left,y))
            d.text((4,y+t//2),name,fill=(235,235,235),font=font)
            for j,a in enumerate(imgs):im.paste(tile(a),(left+(j+1)*(t+g),y))
            y+=t+g
        y+=8
    im.save(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True,help='finished train_ae.py run whose tokens stay fixed');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--corpus',type=Path,default=Path.home()/'omniglotProject/data/corpus32')
    p.add_argument('--epochs',type=float,default=4);p.add_argument('--batch',type=int,default=256);p.add_argument('--full-frac',type=float,default=.25)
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
    base_cfg=json.loads((a.base/'config.json').read_text());base_res=json.loads((a.base/'results.json').read_text());split=np.load(a.base/'split.npz')
    part=make_split(source,label,meta);fit=np.flatnonzero(part==0);val=np.flatnonzero(part==1);test=np.flatnonzero(part==2)
    assert np.array_equal(fit,split['train']) and np.array_equal(val,split['validation']) and np.array_equal(test,split['test']),'split differs from the base run'
    assert base_cfg['data_sha256']['images.npy']==sha(a.corpus/'images.npy'),'corpus differs from the base run'
    np.savez(out/'split.npz',train=fit,validation=val,test=test);(out/'source').mkdir(exist_ok=True)
    for n in SOURCES:shutil.copy(n,out/'source'/Path(n).name)
    x=torch.from_numpy(images).cuda();fit_ids=torch.from_numpy(fit).cuda();val_ids=torch.from_numpy(val).cuda();test_ids=torch.from_numpy(test).cuda()
    GRID=base_cfg['latent_grid'][0];base=Autoencoder(GRID).cuda();base.load_state_dict(torch.load(a.base/'best.pt',map_location='cuda',weights_only=True)['model']);base.eval().requires_grad_(False)
    model=RevealAutoencoder.from_base(base).cuda();model.encoder.requires_grad_(False);T=model.tokens
    with torch.inference_mode():
        tokens=torch.cat([base.encode_tokens(x[f:f+8192][:,None].float()/255).to(torch.int16) for f in range(0,len(x),8192)])
        black=base.encode_tokens(torch.zeros(1,1,32,32,device='cuda'));probe=tokens[val_ids[:512]].long()
        torch.testing.assert_close(model.decode_tokens(probe),base.decode_tokens(probe),atol=1e-6,rtol=1e-5)
    assert tokens.shape==(meta['n'],T) and int(tokens.max())<4375
    # The base run saved its test tokens from inside its training process. Re-encoding gives a handful of different tokens: latents that sit
    # on a rounding boundary flip by one FSQ step with the convolution numerics (85 of 1,254,912 for the 8x8 SSIM run). Allow that, not more.
    token_mismatch=int((tokens[test_ids].cpu().numpy().astype(np.uint16)!=np.load(a.base/'test_tokens.npy')).sum());assert token_mismatch<1e-3*len(test)*T,'tokens differ from the base run'
    tuned=lambda tok,r:model.decode_tokens(tok,r);filled=lambda tok,r:base.decode_tokens(torch.where(r,tok,black))
    steps_per_epoch=math.ceil(len(fit)/a.batch);total=a.max_steps or round(a.epochs*steps_per_epoch);warm=max(1,round(.02*total));eval_every=max(1,min(total,steps_per_epoch//a.evals_per_epoch))
    opt=HybridOptimizer(model);assert all(m['name'].startswith('decoder.') for m in opt.manifest)
    optimizer=dict(name='Muon + AdamW',**optimizer_metadata(model),parameter_manifest=opt.manifest)
    ks=sorted({round(f*T) for f in FRACTIONS});val_ks=sorted({round(f*T) for f in (0,.25,.5,.75,1)})
    config=dict(task='decoder fine-tune for partly revealed token grids; encoder frozen, tokens are the base encoder\'s',test_tokens_differing_from_base_run_file=token_mismatch,base_run=str(a.base),base_checkpoint_sha256=sha(a.base/'best.pt'),
        base_test_ssim=base_res.get('test_ssim'),seed=0,epochs=a.epochs,batch_size=a.batch,total_steps=total,steps_per_epoch=steps_per_epoch,warmup_steps=warm,eval_every_steps=eval_every,
        train_images=len(fit),validation_images=len(val),test_images=len(test),corpus_sources=names,excluded_sources=meta['excluded'],
        reveal_sampling=f'per image: k uniform over 0..{T}, forced to {T} with probability {a.full_frac}; then a uniformly random k-subset of positions',full_frac=a.full_frac,
        decoder_input='5 code channels (zeroed where hidden) + 1 hidden-flag channel; flag weights start at zero, other weights from the base decoder',
        target=f'original image with the {model.cell}x{model.cell} pixel cell of every hidden token set to 0',
        loss='1 - SSIM against that target (11x11 Gaussian window, sigma 1.5, K1 .01, K2 .03, zero-padded by 5), mean over images',
        latent_grid=[GRID,GRID],tokens_per_image=T,optimizer=optimizer,schedule='2% linear warmup then cosine decay to 1% of peak; Muon follows the same shape at 20x',gradient_clip=1.0,
        precision='FP32 with TF32 convolution/matmul allowed',selection='minimum validation loss under the training reveal distribution with fixed masks, over the fixed step budget',
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),parameters=sum(p.numel() for p in model.parameters()),
        host=socket.gethostname(),torch_version=str(torch.__version__),smoke=bool(a.max_steps),source_sha256={n:sha(n) for n in SOURCES})
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n');emit(event='setup',**{k:v for k,v in config.items() if k!='optimizer'},optimizer=optimizer['name'])
    import wandb
    run=wandb.init(project=a.wandb_project,name=a.name or out.name,group=f'corpus32-{GRID}x{GRID}',job_type='reveal-decoder',config=config,dir=str(out),mode=a.wandb)
    val_reveal=sample_reveal(len(val),T,a.full_frac,torch.Generator().manual_seed(11),'cpu').cuda();val_rank=ranks(len(val),T,12);val_src=source[val]
    show=np.concatenate([np.flatnonzero(val_src==i)[:2] for i in range(len(names))]);show_t=torch.from_numpy(show).cuda()
    def show_grid():
        with torch.inference_mode():
            tok=tokens[val_ids[show_t]].long();cols=[to_float(x,val_ids[show_t])]+[model.decode_tokens(tok,val_rank[show_t]<k) for k in val_ks]
        g=(torch.cat(cols,3)[:,0]*255).round().byte().cpu().numpy();return np.kron(np.concatenate(list(g),0),np.ones((3,3),np.uint8))
    decoder_params=[p for p in model.parameters() if p.requires_grad]
    started=time.monotonic();best=float('inf');best_step=0;step=0;window=torch.zeros(1,device='cuda');window_n=0;since=torch.zeros(1,device='cuda');since_n=0;tick=started
    while step<total:
        model.train();perm=fit_ids[torch.randperm(len(fit_ids),device='cuda')]
        for first in range(0,len(perm),a.batch):
            lr=lr_at(step,total,warm);opt.set_base_lr(lr);idx=perm[first:first+a.batch]
            reveal=sample_reveal(len(idx),T,a.full_frac);target=to_float(x,idx)*model.pixel_mask(reveal);opt.zero_grad(set_to_none=True)
            pred=model.decode_tokens(tokens[idx].long(),reveal);loss=(1-ssim(pred,target)).mean().float()
            loss.backward();torch.nn.utils.clip_grad_norm_(decoder_params,1.);opt.step()
            step+=1;window+=loss.detach();window_n+=1;since+=loss.detach();since_n+=1
            if step%100==0:
                train_loss=(window/window_n).item();assert math.isfinite(train_loss),'non-finite training loss';window.zero_();window_n=0
                emit(event='train_progress',step=step,epoch=step/steps_per_epoch,batch_loss=train_loss,lr=lr,seconds=time.monotonic()-started)
                run.log({'train/loss':train_loss,'train/lr':lr,'train/epoch':step/steps_per_epoch,'train/images_seen':step*a.batch},step=step)
            if step%eval_every==0 or step==total:
                model.eval();objective=1-measure(tuned,model,x,tokens,val_ids,val_reveal)[0]['ssim'];curve={k:measure(tuned,model,x,tokens,val_ids,val_rank<k)[0] for k in val_ks};improved=objective<best
                if improved:best=objective;best_step=step;save_atomic(dict(model=model.state_dict(),config=config,step=step,validation_loss=objective),out/'best.pt')
                now=time.monotonic();train_loss=(since/since_n).item()
                row=dict(step=step,epoch=step/steps_per_epoch,train_loss=train_loss,validation_loss=objective,best_validation_loss=best,best_step=best_step,lr=lr,
                    images_per_second=since_n*a.batch/(now-tick),elapsed=now-started,validation_by_revealed={str(k):v for k,v in curve.items()})
                since.zero_();since_n=0
                with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                emit(event='validation',**row)
                log={'val/loss':objective,'val/best_loss':best,'train/loss_since_eval':train_loss,'train/images_per_second':row['images_per_second'],
                    'val/progress':wandb.Image(show_grid(),caption='original | '+' | '.join(f'{k} revealed' for k in val_ks))}
                for k,v in curve.items():log.update({f'val_k{k:02d}/{n}':q for n,q in v.items() if q is not None})
                run.log(log,step=step);save_atomic(dict(model=model.state_dict(),optimizer=opt.state_dict(),config=config,step=step),out/'last.pt')
                model.train();tick=time.monotonic()
            if step>=total:break
    training_seconds=time.monotonic()-started
    model.load_state_dict(torch.load(out/'best.pt',map_location='cuda',weights_only=True)['model']);model.eval()
    assert all(torch.equal(v,base.state_dict()[k]) for k,v in model.state_dict().items() if not k.startswith('decoder.')),'encoder or FSQ changed'
    test_rank=ranks(len(test),T,13);test_src=source[test];curve={}
    for k in ks:
        r=test_rank<k;curve[str(k)]={'fine_tuned':measure(tuned,model,x,tokens,test_ids,r)[0],'fine_tuned_hard_masked':measure(tuned,model,x,tokens,test_ids,r,hard=True)[0],
            'base_black_filled':measure(filled,model,x,tokens,test_ids,r)[0],'base_black_filled_hard_masked':measure(filled,model,x,tokens,test_ids,r,hard=True)[0]}
    full=test_rank<T;tuned_full,tuned_sims=measure(tuned,model,x,tokens,test_ids,full);base_full,base_sims=measure(filled,model,x,tokens,test_ids,full)
    training_dist=measure(tuned,model,x,tokens,test_ids,sample_reveal(len(test),T,a.full_frac,torch.Generator().manual_seed(14),'cpu').cuda())[0]
    result=dict(base_run=str(a.base),test_images=len(test),best_step=best_step,steps=step,epochs_completed=step/steps_per_epoch,training_seconds=training_seconds,
        fully_revealed_test_ssim=dict(fine_tuned=tuned_full['ssim'],base=base_full['ssim'],base_reported=base_res.get('test_ssim')),
        fully_revealed_test_mse=dict(fine_tuned=tuned_full['revealed_mse'],base=base_full['revealed_mse']),
        fully_revealed_test_ssim_by_source=dict(fine_tuned=by_source(tuned_sims,test_src,names),base=by_source(base_sims,test_src,names)),
        test_under_training_reveal_distribution=training_dist,test_by_revealed=curve,
        metric_notes='ssim is against the image with hidden cells blacked out; revealed_mse is over pixels of revealed cells; hidden_mse and hidden_mean are what the decoder outputs in hidden cells, where the target is 0; base_black_filled is the untouched base decoder with hidden positions set to the tokens of an all-black image',
        encoder_identical_to_base=True,test_tokens_differing_from_base_run_file=token_mismatch,best_checkpoint_sha256=sha(out/'best.pt'),selection_used_test=False,heldout_omniglot_used=False,stop_reason='smoke_step_limit' if a.max_steps else 'completed_step_budget')
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');emit(event='complete',**result)
    sheet_ks=sorted({round(f*T) for f in (1/8,1/4,3/8,1/2,5/8,3/4,7/8,1)});rng=np.random.default_rng(3);blocks=[]
    with torch.inference_mode():
        for name in ('emnist','hasy','dhcd','banglalekha','quickdraw','kanjivg','mmah','crohme'):
            j=int(rng.choice(np.flatnonzero(test_src==names.index(name))));i=test_ids[j:j+1];tok=tokens[i].long();img=to_float(x,i);R=[test_rank[j:j+1]<k for k in sheet_ks]
            blocks.append((name,img[0,0].cpu().numpy(),{'target':[(img*model.pixel_mask(r))[0,0].cpu().numpy() for r in R],'fine-tuned':[tuned(tok,r)[0,0].cpu().numpy() for r in R],'base decoder':[filled(tok,r)[0,0].cpu().numpy() for r in R]}))
    progress_sheet(out/'progress_sheet.png',blocks,sheet_ks)
    run.summary.update({'test/fully_revealed_ssim':tuned_full['ssim'],'test/base_fully_revealed_ssim':base_full['ssim'],**{f'test_k{k}/{v}_{n}':q for k,c in curve.items() for v,m in c.items() for n,q in m.items() if q is not None}})
    run.log({'test/progress_sheet':wandb.Image(str(out/'progress_sheet.png'))},step=step);run.finish()
if __name__=='__main__':main()
