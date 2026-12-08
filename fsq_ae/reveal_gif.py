"""Animate one test image being revealed token by token in random order, decoded with a train_reveal.py checkpoint.
Picks the same image and reveal order as that run's progress_sheet.png for the given source.

  python reveal_gif.py artifacts/reveal_muon_ssim_seed0 --source mmah --out ood/reveal_mmah.gif"""
import argparse,json
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
from model import Autoencoder,RevealAutoencoder

SHEET_ORDER=('emnist','hasy','dhcd','banglalekha','quickdraw','kanjivg','mmah','crohme')
def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--source',default='mmah');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--corpus',type=Path,default=Path.home()/'omniglotProject/data/corpus32');p.add_argument('--scale',type=int,default=8);p.add_argument('--ms',type=int,default=90);p.add_argument('--device',default='cuda');a=p.parse_args()
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    cfg=json.loads((a.run/'config.json').read_text());names=cfg['corpus_sources'];test=np.load(a.run/'split.npz')['test'];src=np.load(a.corpus/'source.npy')[test]
    rng=np.random.default_rng(3);pick={n:int(rng.choice(np.flatnonzero(src==names.index(n)))) for n in SHEET_ORDER};j=pick[a.source]
    model=RevealAutoencoder(cfg['latent_grid'][0],cfg.get('width',1)).to(a.device);model.load_state_dict(torch.load(a.run/'best.pt',map_location=a.device,weights_only=True)['model']);model.eval();T=model.tokens
    img=torch.from_numpy(np.array(np.load(a.corpus/'images.npy',mmap_mode='r')[test[j]])).to(a.device)[None,None].float()/255;rank=torch.rand(len(test),T,generator=torch.Generator().manual_seed(13)).argsort(1).argsort(1)[j:j+1].to(a.device)
    with torch.inference_mode():
        tok=model.encode_tokens(img);dec=torch.cat([model.decode_tokens(tok,rank<k) for k in range(T+1)])[:,0].cpu().numpy()
    s=a.scale;t=32*s;font=ImageFont.load_default(size=13);frames=[]
    for k,d in enumerate(dec):
        f=Image.new('L',(t,t+22),30);f.paste(Image.fromarray(np.round(d*255).astype(np.uint8)).resize((t,t),Image.NEAREST),(0,0))
        ImageDraw.Draw(f).text((6,t+4),f'{k} / {T} tokens revealed',fill=220,font=font);frames.append(f)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    frames[0].save(a.out,save_all=True,append_images=frames[1:],duration=[600]+[a.ms]*(T-1)+[2500],loop=0)
    np.savez_compressed(a.out.with_suffix('.npz'),original=img[0,0].cpu().numpy(),frames=dec,order=rank[0].cpu().numpy(),tokens=tok[0].cpu().numpy())
    print(f'{a.out}: {len(frames)} frames, test index {j}, corpus index {int(test[j])}; final frame vs original mse {float(((dec[-1]-img[0,0].cpu().numpy())**2).mean()):.5f}')
if __name__=='__main__':main()
