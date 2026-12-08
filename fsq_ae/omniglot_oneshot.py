"""Omniglot one-shot classification, the 20-way within-alphabet task of Lake et al. 2015 (BPL): 20 runs, each with 20 training
images (one per class) and 20 test images, 400 trials in all, from the official all_runs.zip. Evaluation only: nothing is trained.

Each image is preprocessed exactly like the held-out Omniglot set (inverted to white-on-black, one bicubic resize 105 -> 32),
encoded, and the latent grid is flattened into one vector. A test image gets the class of the nearest training image of its
run by Euclidean distance. Reported per encoder:
  quantized   the FSQ codes the decoder sees (grid*grid*5 values)
  continuous  the same latents before rounding
Baselines that use no model: pixel (Euclidean on the 32x32 image) and modified Hausdorff on the original 105x105 ink, which is
the baseline shipped with the dataset (38.8% error) and checks that the trials are read correctly.

  python omniglot_oneshot.py ~/omniglotProject/data/heldout/oneshot/all_runs.zip artifacts/muon_ssim_seed0 --out oneshot/results.json"""
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageOps
from model import Autoencoder

def load_runs(path):
    """-> list of runs, each (train uint8 [20,105,105] black-on-white, test likewise, answer [20] index into train)."""
    z=zipfile.ZipFile(path);runs=[];img=lambda n:np.asarray(Image.open(io.BytesIO(z.read(n))).convert('L'))
    for r in range(1,21):
        pairs=[l.split() for l in z.read(f'run{r:02d}/class_labels.txt').decode().splitlines() if l.strip()];train=sorted({b for _,b in pairs})
        assert len(pairs)==20 and len(train)==20 and len({a for a,_ in pairs})==20
        runs.append((np.stack([img(n) for n in train]),np.stack([img(a) for a,_ in pairs]),np.array([train.index(b) for _,b in pairs])))
    return runs
def to32(a):return np.asarray(ImageOps.invert(Image.fromarray(a)).resize((32,32),Image.BICUBIC),dtype=np.uint8)
def nearest(test,train):return torch.cdist(test.flatten(1).double(),train.flatten(1).double()).argmin(1).numpy()
def ink_points(a):
    p=np.argwhere(a<128).astype(np.float64);return p-p.mean(0)
def hausdorff(a,b):
    d=np.sqrt(((a[:,None]-b[None])**2).sum(-1));return max(d.min(1).mean(),d.min(0).mean())
def score(runs,predict):
    """predict(run index) -> predicted train index per test image. Returns error rate over all trials and per-run error counts."""
    wrong=[int((predict(i)!=ans).sum()) for i,(_,_,ans) in enumerate(runs)];return dict(error=sum(wrong)/(20*len(runs)),errors=sum(wrong),trials=20*len(runs),errors_per_run=wrong)

def main():
    p=argparse.ArgumentParser();p.add_argument('zip',type=Path);p.add_argument('runs',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    runs=load_runs(a.zip);small=[(torch.from_numpy(np.stack([to32(v) for v in tr]))[:,None].float()/255,torch.from_numpy(np.stack([to32(v) for v in te]))[:,None].float()/255) for tr,te,_ in runs]
    assert all(tr.shape==(20,105,105) and te.shape==(20,105,105) and sorted(set(ans))==list(range(20)) for tr,te,ans in runs),'every class is tested exactly once per run'
    res=dict(task='Omniglot 20-way one-shot, 20 runs, 400 trials (all_runs.zip)',preprocessing='inverted to white-on-black, bicubic 105->32, as the held-out set',rule='nearest training image by Euclidean distance on the flattened latent grid',baselines={},encoders={})
    pts=[([ink_points(v) for v in tr],[ink_points(v) for v in te]) for tr,te,_ in runs]
    res['baselines']['modified_hausdorff_105px']=score(runs,lambda i:np.array([np.argmin([hausdorff(t,c) for c in pts[i][0]]) for t in pts[i][1]]))
    res['baselines']['pixel_32px']=score(runs,lambda i:nearest(small[i][1],small[i][0]))
    for run in a.runs:
        cfg=json.loads((run/'config.json').read_text());grid=cfg['latent_grid'][0];model=Autoencoder(grid,cfg.get('width',1));sd=torch.load(run/'best.pt',map_location='cpu',weights_only=True)['model']
        model.load_state_dict({k:v for k,v in sd.items() if not k.startswith('decoder.')},strict=False);model.eval();half=model.fsq.levels//2;assert bool((model.fsq.levels%2==1).all())
        def feats(x):
            with torch.no_grad():
                z=model.encoder(x).permute(0,2,3,1);q=model.fsq(z);c=torch.tanh(z)*((model.fsq.levels-1)*(1-1e-3)/2)/half;assert torch.equal((c*half).round()/half,q)
            return q,c
        f=[(feats(tr),feats(te)) for tr,te in small]
        res['encoders'][run.name]=dict(grid=grid,tokens=grid*grid,dimensions=grid*grid*5,width=cfg.get('width',1),masked_training='reveal_sampling' in cfg,loss=cfg.get('loss_name','mse'),
            quantized=score(runs,lambda i:nearest(f[i][1][0],f[i][0][0])),continuous=score(runs,lambda i:nearest(f[i][1][1],f[i][0][1])))
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(res,indent=1)+'\n')
    for k,v in res['baselines'].items():print(f"{k:34s} error {100*v['error']:5.2f}%  ({v['errors']}/{v['trials']})")
    for k,v in res['encoders'].items():
        for m in ('quantized','continuous'):print(f"{k:28s} {m:11s} error {100*v[m]['error']:5.2f}%  ({v[m]['errors']}/{v[m]['trials']})  per run {v[m]['errors_per_run']}")
if __name__=='__main__':main()
