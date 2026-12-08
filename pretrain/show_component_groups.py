"""Sheet: characters of the corpus source kanjivg (or mmah) that share a top-level component, next to one Omniglot background alphabet.
Images as the corpus holds them (32x32), one random render per character. Component groups come from Make Me a Hanzi's
dictionary.txt (one-level decomposition), joined on the character. Nothing is trained or tokenized here.

  python show_component_groups.py --components 氵 門 --alphabet Balinese --out ~/omniglotProject/sheets/component_groups_vs_omniglot.png"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
def main():
    home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('--source',default='kanjivg');p.add_argument('--components',nargs='+',default=['氵','門']);p.add_argument('--alphabet',default='Balinese');p.add_argument('--n',type=int,default=24);p.add_argument('--cols',type=int,default=4)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--out',type=Path,default=home/'sheets/component_groups_vs_omniglot.png');a=p.parse_args();rng=np.random.default_rng(a.seed)
    d={}
    for l in open(home/'data/raw/mmah/dictionary.txt',encoding='utf-8'):
        if l.strip():r=json.loads(l);d[r['character']]=r
    idc=set('⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻？');z=np.load(home/f'data/processed/{a.source}.npz');cls=[str(c) for c in z['classes']];lab=z['labels'];panels=[]
    for comp in a.components:
        members=[i for i,c in enumerate(cls) if c in d and comp in d[c]['decomposition'] and c!=comp];pick=rng.choice(members,min(a.n,len(members)),replace=False)
        panels.append((f'{a.source}: {len(pick)} of the {len(members)} characters with component U+{ord(comp):04X}',[z['images'][rng.choice(np.flatnonzero(lab==i))] for i in pick]))
    og=np.load(home/'data/heldout/omniglot.npz');ocl=np.array([str(c) for c in og['classes']]);ch=[i for i,c in enumerate(ocl) if c.split('/')[0]==a.alphabet];pick=rng.choice(ch,min(a.n,len(ch)),replace=False)
    panels.append((f'Omniglot background: {len(pick)} of the {len(ch)} characters of {a.alphabet}',[og['images'][rng.choice(np.flatnonzero(og['labels']==i))] for i in pick]))
    s=3;cell=32*s;gap=6;top=22;rows=-(-a.n//a.cols);pw=a.cols*(cell+gap)+gap;W=len(panels)*pw+(len(panels)-1)*24;H=top+rows*(cell+gap)+gap;sheet=Image.new('L',(W,H),24);dr=ImageDraw.Draw(sheet)
    for k,(title,ims) in enumerate(panels):
        x0=k*(pw+24);dr.text((x0+gap,5),title,fill=210)
        for j,im in enumerate(ims):sheet.paste(Image.fromarray(np.asarray(im,np.uint8)).resize((cell,cell),Image.NEAREST),(x0+gap+(j%a.cols)*(cell+gap),top+(j//a.cols)*(cell+gap)))
    a.out.parent.mkdir(parents=True,exist_ok=True);sheet.save(a.out);print('saved',a.out,sheet.size)
    for t,_ in panels:print(' ',t)
if __name__=='__main__':main()
