"""Quantizer bijection, bounds, STE gradient and discrete-only bottleneck checks."""
import json,torch
from model import FSQ,Autoencoder
from hybrid_optimizer import partition_parameters

torch.set_num_threads(4);torch.manual_seed(17)
f=FSQ();ids=torch.arange(4375)
assert torch.equal(f.codes_to_indices(f.indices_to_codes(ids)),ids)
z=torch.randn(1000,5,requires_grad=True);q=f(z)
scaled=q*(f.levels//2);torch.testing.assert_close(scaled,scaled.round(),atol=1e-6,rtol=0)
assert torch.all(q.abs()<=1);q.sum().backward();assert torch.isfinite(z.grad).all() and z.grad.abs().sum()>0
z=torch.tensor([-100.,100.])[:,None].repeat(1,5);assert torch.equal(f(z),torch.tensor([-1.,1.])[:,None].repeat(1,5))
import sys;GRID=int(sys.argv[1]) if len(sys.argv)>1 else 8;TOKENS=GRID*GRID
m=Autoencoder(GRID).eval();x=torch.rand(3,1,32,32);y,q=m(x);tokens=m.encode_tokens(x)
assert tokens.shape==(3,TOKENS) and q.shape==(3,GRID,GRID,5) and y.shape==x.shape
assert tokens.min()>=0 and tokens.max()<4375
torch.testing.assert_close(y,m.decode_tokens(tokens),atol=1e-6,rtol=1e-5)
loss=(y-x).square().mean();loss.backward();assert m.encoder[0].weight.grad.abs().sum()>0
muon,adamw,manifest=partition_parameters(m)
assert all(p.ndim==4 for p in muon) and any(p is m.encoder[0].weight for p in adamw) and any(p is m.decoder[-2].weight for p in adamw)
print(json.dumps(dict(passed=True,muon_tensors=len(muon),muon_parameters=sum(p.numel() for p in muon),adamw_tensors=len(adamw),adamw_parameters=sum(p.numel() for p in adamw),all_4375_codes_round_trip=True,bounded_levels=True,straight_through_gradients=True,
    latent_grid=[GRID,GRID],tokens_per_image=TOKENS,decoder_uses_only_integer_tokens=True,parameter_count=sum(p.numel() for p in m.parameters()))),flush=True)
