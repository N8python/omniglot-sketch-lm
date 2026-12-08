"""32x32 sketch FSQ autoencoder with an 8x8, 6x6 or 4x4 latent grid. FSQ follows arXiv:2309.15505 Appendix A.1.

Adapted from ~/MNIST-fsq-ae/model.py: same layers and FSQ, only the input size (28 -> 32) and grid (7x7 -> 8x8) change.
grid=4 adds one more stride-2 stage at 256 channels to each side; grid=8 keeps the original layer layout.
grid=6 is the 8x8 model with one unpadded 3x3 conv before the quantizer (8x8 -> 6x6, every window fully inside the map)
and its mirror after it (a 3x3 conv with padding 2, i.e. a transposed conv, 6x6 -> 8x8)."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class FSQ(nn.Module):
    def __init__(self,levels=(7,5,5,5,5)):
        super().__init__();assert all(l>=2 for l in levels)
        self.register_buffer('levels',torch.tensor(levels,dtype=torch.long))
        self.register_buffer('basis',torch.tensor([math.prod(levels[:i]) for i in range(len(levels))],dtype=torch.long))
        self.codebook_size=math.prod(levels)
    def forward(self,z):
        z=z.float();levels=self.levels.to(z.dtype)
        half=(levels-1)*(1-1e-3)/2;offset=torch.where(self.levels%2==1,0.,.5)
        bounded=torch.tanh(z+torch.tan(offset/half))*half-offset
        rounded=bounded+(bounded.round()-bounded).detach()
        return rounded/(self.levels//2)
    def codes_to_indices(self,q):
        digits=(q*(self.levels//2)+(self.levels//2)).round().long()
        assert torch.all((digits>=0)&(digits<self.levels))
        return (digits*self.basis).sum(-1)
    def indices_to_codes(self,ids):
        digits=(ids[...,None]//self.basis)%self.levels
        return (digits-(self.levels//2)).float()/(self.levels//2)

class Residual(nn.Module):
    def __init__(self,c):
        super().__init__();self.net=nn.Sequential(nn.GroupNorm(8,c),nn.SiLU(),nn.Conv2d(c,c,3,padding=1),nn.GroupNorm(8,c),nn.SiLU(),nn.Conv2d(c,c,3,padding=1))
    def forward(self,x):return x+self.net(x)

class Autoencoder(nn.Module):
    def __init__(self,grid=8,width=1):
        """width scales every hidden channel count (rounded to a multiple of 8); width=1 is the original 32/64/128(/256) layout."""
        super().__init__();assert grid in (8,6,4);self.fsq=FSQ();self.grid=grid;self.tokens=grid*grid;self.width=width
        a,b,d,e=(int(round(v*width/8))*8 for v in (32,64,128,256));c=e if grid==4 else d
        deep=grid==4;up=lambda:nn.Upsample(scale_factor=2,mode='nearest')
        self.encoder=nn.Sequential(nn.Conv2d(1,a,3,padding=1),Residual(a),nn.Conv2d(a,b,4,stride=2,padding=1),Residual(b),
            nn.Conv2d(b,d,4,stride=2,padding=1),Residual(d),*([nn.Conv2d(d,e,4,stride=2,padding=1),Residual(e)] if deep else []),*([nn.Conv2d(d,d,3)] if grid==6 else []),
            nn.GroupNorm(8,c),nn.SiLU(),nn.Conv2d(c,5,1))
        self.decoder=nn.Sequential(nn.Conv2d(5,c,3,padding=1),*([nn.Conv2d(d,d,3,padding=2)] if grid==6 else []),Residual(c),*([up(),nn.Conv2d(e,d,3,padding=1),Residual(d)] if deep else []),
            up(),nn.Conv2d(d,b,3,padding=1),Residual(b),
            up(),nn.Conv2d(b,a,3,padding=1),Residual(a),nn.GroupNorm(8,a),nn.SiLU(),nn.Conv2d(a,1,3,padding=1),nn.Sigmoid())
    def encode(self,x):
        z=self.encoder(x).permute(0,2,3,1);assert z.shape[1:]==(self.grid,self.grid,5)
        return self.fsq(z)
    def decode_codes(self,q):return self.decoder(q.permute(0,3,1,2).contiguous())
    def encode_tokens(self,x):return self.fsq.codes_to_indices(self.encode(x)).reshape(-1,self.tokens)
    def decode_tokens(self,ids):
        assert ids.ndim==2 and ids.shape[1]==self.tokens
        return self.decode_codes(self.fsq.indices_to_codes(ids.reshape(-1,self.grid,self.grid)))
    def forward(self,x):
        q=self.encode(x);return self.decode_codes(q),q

class RevealAutoencoder(Autoencoder):
    """Decoder for a partly revealed token grid. Encoder, FSQ and tokens are the base model's; the first decoder conv takes a
    sixth channel flagging hidden positions, whose code channels are zeroed (zero alone is a real code, so the flag is needed).
    Built with from_base, and with everything revealed, it starts out exactly equal to the base decoder."""
    def __init__(self,grid=8,width=1):
        super().__init__(grid,width);assert grid in (8,4);self.cell=32//grid;self.decoder[0]=nn.Conv2d(6,self.decoder[0].out_channels,3,padding=1)
    @classmethod
    def from_base(cls,base):
        m=cls(base.grid,base.width);sd=dict(base.state_dict());w=sd.pop('decoder.0.weight');r=m.load_state_dict(sd,strict=False);assert r.missing_keys==['decoder.0.weight'] and not r.unexpected_keys
        with torch.no_grad():m.decoder[0].weight.zero_();m.decoder[0].weight[:,:5]=w
        return m
    def decode_codes(self,q,reveal=None):
        """q [B,g,g,5]; reveal bool [B,g*g] or [B,g,g], True where the token is known (None = all)."""
        r=torch.ones_like(q[...,:1]) if reveal is None else reveal.reshape(q.shape[:-1])[...,None].to(q.dtype)
        return self.decoder(torch.cat([q*r,1-r],-1).permute(0,3,1,2).contiguous())
    def decode_tokens(self,ids,reveal=None):
        assert ids.ndim==2 and ids.shape[1]==self.tokens
        return self.decode_codes(self.fsq.indices_to_codes(ids.reshape(-1,self.grid,self.grid)),reveal)
    def pixel_mask(self,reveal):
        """bool [B,g*g] -> float [B,1,32,32], 1 over the pixel cell of every revealed token."""
        return reveal.reshape(-1,1,self.grid,self.grid).float().repeat_interleave(self.cell,2).repeat_interleave(self.cell,3)
