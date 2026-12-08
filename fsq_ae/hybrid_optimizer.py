"""Reference single-device Muon for hidden kernels; stock AdamW for the rest."""
import torch
from torch import nn

from batched_muon import BatchedMuon


def excluded_weights(model):
    """Pixel input conv and pixel output conv (the layer before the final Sigmoid) in model.py."""
    return {'encoder.0.weight', f'decoder.{len(model.decoder) - 2}.weight'}


def partition_parameters(model):
    """The AE's outer pixel input/output projections are nonhidden layers.

    Internal encoder/decoder bottleneck projections are hidden weights, not
    learned embedding tables. Conv2d kernels are flattened by upstream Muon.
    """
    named = dict(model.named_parameters())
    EXCLUDED_WEIGHTS = excluded_weights(model)
    assert EXCLUDED_WEIGHTS <= named.keys()
    assert named['encoder.0.weight'].shape[1] == 1 and named[f'decoder.{len(model.decoder) - 2}.weight'].shape[0] == 1
    embedding_ids = {id(p) for m in model.modules() if isinstance(m, nn.Embedding)
                     for p in m.parameters()}
    muon, adamw, manifest = [], [], []
    for name, p in named.items():
        if not p.requires_grad:
            continue
        use_muon = p.ndim in (2, 4) and name not in EXCLUDED_WEIGHTS and id(p) not in embedding_ids
        (muon if use_muon else adamw).append(p)
        reason = ('hidden matrix or convolution weight' if use_muon else
                  'pixel input/output weight' if name in EXCLUDED_WEIGHTS else
                  'embedding' if id(p) in embedding_ids else 'bias or normalization vector')
        manifest.append(dict(name=name, shape=list(p.shape), parameters=p.numel(),
                             optimizer='muon' if use_muon else 'adamw', reason=reason,
                             matrix_shape=[p.shape[0], p.numel() // p.shape[0]] if use_muon else None))
    ids = [id(p) for p in muon + adamw]
    assert len(ids) == len(set(ids)) == sum(p.requires_grad for p in model.parameters())
    assert muon and adamw
    return muon, adamw, manifest


class HybridOptimizer:
    def __init__(self, model):
        muon_params, adamw_params, self.manifest = partition_parameters(model)
        self.muon = BatchedMuon(muon_params, lr=0.02, weight_decay=0.0, momentum=0.95)
        self.adamw = torch.optim.AdamW(adamw_params, lr=0.001, betas=(0.9, 0.999),
                                       eps=1e-8, weight_decay=1e-4)
        self.param_groups = self.muon.param_groups + self.adamw.param_groups

    def set_base_lr(self, lr):
        # Preserve the baseline schedule shape; Muon uses a 20x larger nominal LR.
        for group in self.muon.param_groups:
            group['lr'] = 20.0 * lr
        for group in self.adamw.param_groups:
            group['lr'] = lr

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.muon.step()
        self.adamw.step()

    def state_dict(self):
        return dict(muon=self.muon.state_dict(), adamw=self.adamw.state_dict(),
                    parameter_manifest=self.manifest)

    def load_state_dict(self, state):
        assert state['parameter_manifest'] == self.manifest
        self.muon.load_state_dict(state['muon'])
        self.adamw.load_state_dict(state['adamw'])
        self.param_groups = self.muon.param_groups + self.adamw.param_groups


def optimizer_metadata(model):
    return dict(
        implementation='Shape-batched KellerJordan Muon + torch.optim.AdamW',
        upstream_commit='f98f1cacc0263b04290753e32be8d498c1efc806',
        muon_peak_lr=0.02, muon_min_lr=0.0002, momentum=0.95, nesterov=True,
        ns_steps=5, ns_coefficients=[3.4445, -4.775, 2.0315], ns_precision='bfloat16',
        update_scaling='sqrt(max(1, out_channels / flattened_fan_in))',
        conv_flattening='[out_channels, in_channels * kernel_height * kernel_width]',
        adamw_peak_lr=0.001, adamw_min_lr=0.00001, adamw_betas=[0.9, 0.999],
        adamw_eps=1e-8, muon_weight_decay=0.0, adamw_weight_decay=0.0001,
        excluded_weight_names=sorted(excluded_weights(model)),
        interpretation='single prespecified Muon configuration; no hyperparameter sweep')
