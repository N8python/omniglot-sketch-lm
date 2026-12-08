"""Shape-batched upstream Muon, preserving per-matrix normalization and state."""
from collections import defaultdict
import torch
from vendor.muon_reference import zeropower_via_newtonschulz5

class BatchedMuon(torch.optim.Optimizer):
    def __init__(self, params, lr=.02, weight_decay=0., momentum=.95):
        if weight_decay != 0:
            raise ValueError('This experiment requires zero Muon weight decay')
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            buckets = defaultdict(list)
            for p in group['params']:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                state = self.state[p]
                if not state:
                    state['momentum_buffer'] = torch.zeros_like(p)
                buckets[tuple(p.shape)].append(p)
            for shape, params in buckets.items():
                grads = [p.grad for p in params]
                momentum = [self.state[p]['momentum_buffer'] for p in params]
                torch._foreach_lerp_(momentum, grads, 1 - group['momentum'])
                torch._foreach_lerp_(grads, momentum, group['momentum'])
                matrices = torch.stack([g.reshape(shape[0], -1) for g in grads])
                updates = zeropower_via_newtonschulz5(matrices, steps=5)
                updates *= max(1, matrices.shape[-2] / matrices.shape[-1]) ** .5
                torch._foreach_add_(params, list(updates.reshape(len(params), *shape).unbind()), alpha=-group['lr'])
        return loss
