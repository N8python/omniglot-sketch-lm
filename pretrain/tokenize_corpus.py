"""Tokenize the whole corpus once with a trained masked autoencoder: every image as drawn, plus --versions warped copies.
GPU step, separate from everything else. Omniglot is not in the corpus and is never read here.

Writes into --out:
  tokens.npy        uint16 [N,1+V,64]  FSQ code index (0..4374); version 0 is the image as drawn, versions 1..V are independent
                    warps of it by augment.py (none left as drawn on purpose); positions in row-major order (row*8+col)
  warped.npy        bool [N,1+V]       False where a version is the unwarped image (version 0, and the rare warp that kept
                    pushing ink out of the frame)
  tokens_meta.json  which autoencoder and checkpoint, the augmentation settings, and reconstruction quality per version
Version v uses torch.Generator().manual_seed(seed*1000+v) over the corpus in order in batches of --batch, so it is reproducible
for a fixed batch size. Reconstruction SSIM is measured on every 10th batch as a check that the tokens describe what was encoded.

  python tokenize_corpus.py ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --out ~/omniglotProject/data/pretrain_v1"""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np,torch
import augment as aug

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--corpus',type=Path,default=Path.home()/'omniglotProject/data/corpus32')
    p.add_argument('--versions',type=int,default=8);p.add_argument('--seed',type=int,default=0);p.add_argument('--batch',type=int,default=8192);p.add_argument('--device',default='cuda');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);meta=json.loads((a.corpus/'meta.json').read_text());assert 'omniglot' in meta['excluded'];cfg=json.loads((a.run/'config.json').read_text())
    sys.path.insert(0,str(a.run.resolve().parents[1]));from model import RevealAutoencoder;from ssim import ssim
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    model=RevealAutoencoder(cfg['latent_grid'][0],cfg.get('width',1)).to(a.device);model.load_state_dict(torch.load(a.run/'best.pt',map_location=a.device,weights_only=True)['model']);model.eval()
    images=np.load(a.corpus/'images.npy',mmap_mode='r');N=len(images);V=1+a.versions;t=time.monotonic()
    tokens=np.lib.format.open_memmap(a.out/'tokens.tmp.npy',mode='w+',dtype=np.uint16,shape=(N,V,model.tokens));warped=np.zeros((N,V),bool);quality=[]
    with torch.inference_mode():
        for v in range(V):
            gen=torch.Generator().manual_seed(a.seed*1000+v);s=[]
            for b,i in enumerate(range(0,N,a.batch)):
                x=torch.from_numpy(np.array(images[i:i+a.batch])).to(a.device)[:,None].float()/255
                if v:x,ch=aug.augment(x,gen,identity=0.);warped[i:i+a.batch,v]=ch.numpy()
                k=model.encode_tokens(x);tokens[i:i+a.batch,v]=k.cpu().numpy()
                if b%10==0:s.append(ssim(model.decode_tokens(k),x).double().mean().item())
            quality.append(float(np.mean(s)));print(f'version {v}: {N} images, reconstruction ssim {quality[-1]:.4f}, warped {warped[:,v].mean():.4f}, {time.monotonic()-t:.0f}s',flush=True)
    assert int(tokens.max())<4375;tokens.flush();used=int(len(np.unique(tokens[::7])));del tokens;os.replace(a.out/'tokens.tmp.npy',a.out/'tokens.npy');np.save(a.out/'warped.npy',warped)
    out=dict(autoencoder=a.run.name,autoencoder_checkpoint_sha256=hashlib.sha256((a.run/'best.pt').read_bytes()).hexdigest(),autoencoder_width=cfg.get('width',1),corpus=str(a.corpus),images=N,versions=V,
        version_0='image as drawn',warped_versions=a.versions,augmentation=dict(aug.DEFAULT,identity=0.),seed=a.seed,batch=a.batch,tokens_per_image=64,codebook=4375,
        position_order='row-major: token t is row t//8, column t%8, and owns pixels [4*row:4*row+4, 4*col:4*col+4]',reconstruction_ssim_by_version=quality,
        fraction_warped_by_version=warped.mean(0).tolist(),used_codes_in_every_7th_image=used,seconds=round(time.monotonic()-t))
    (a.out/'tokens_meta.json').write_text(json.dumps(out,indent=1)+'\n');print(json.dumps(out,indent=1))
if __name__=='__main__':main()
