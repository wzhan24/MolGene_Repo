"""LoRA adapters for the backbone, as arm 2 of the comparison.

Implemented as weight *parametrizations* rather than wrapper modules:

    W_effective = W_frozen + (alpha / r) * B @ A

`torch.nn.utils.parametrize` recomputes that product on each access to the
parameter, so the host module keeps its original class, shape and call
signature. That matters for one module in particular: the backbone's attention
is `nn.MultiheadAttention`, whose q/k/v projections are a single packed
`in_proj_weight` of shape (3*d_model, d_model) consumed by a functional call,
not by an `nn.Linear` a wrapper could replace. A parametrization adapts it in
place; wrapping cannot.

`B` is initialized to zero, so the adapted model is *exactly* the pretrained
model at step 0 -- the LoRA arm and the full-finetune arm therefore start from
the identical function, which is the whole point of sharing backbone A.

Targets (default `attn+ffn`): the three attention projections q/k/v (as three
independent rank-r blocks inside the packed matrix, not one rank-r update of
the stacked matrix, which would tie them), the attention output projection,
and both feed-forward layers of every encoder layer. Embeddings, the shared
head, `b_source` and the response basis stay frozen.
"""
import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class LoRAWeight(nn.Module):
    """Parametrization adding a (block-wise) low-rank term to a weight.

    `n_blocks` > 1 splits the output dimension into that many equal blocks,
    each with its own rank-r factors -- the packed q/k/v case.
    """

    def __init__(self, out_features, in_features, r=8, alpha=16, n_blocks=1,
                 device=None, dtype=None):
        super().__init__()
        if out_features % n_blocks:
            raise ValueError(f"out_features {out_features} not divisible by "
                             f"n_blocks {n_blocks}")
        self.n_blocks = n_blocks
        self.block_out = out_features // n_blocks
        self.r = r
        self.scaling = alpha / r
        # On the host weight's device from the start: registering a
        # parametrization evaluates it immediately, before any later .to(device).
        kw = {"device": device, "dtype": dtype}
        self.A = nn.Parameter(torch.empty(n_blocks, r, in_features, **kw))
        self.B = nn.Parameter(torch.zeros(n_blocks, self.block_out, r, **kw))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)

    def forward(self, W):
        delta = torch.bmm(self.B, self.A)                 # (n_blocks, out_b, in)
        delta = delta.reshape(self.n_blocks * self.block_out, -1)
        return W + self.scaling * delta.to(W.dtype)


def _add(module, name, r, alpha, n_blocks=1):
    W = getattr(module, name)
    out_f, in_f = W.shape
    parametrize.register_parametrization(
        module, name,
        LoRAWeight(out_f, in_f, r=r, alpha=alpha, n_blocks=n_blocks,
                   device=W.device, dtype=W.dtype))


def inject_lora(model, r=8, alpha=16, targets="attn+ffn"):
    """Freezes every pretrained parameter, then adds LoRA factors in place.

    Returns (n_trainable, n_frozen, [names of adapted weights]).
    """
    for p in model.parameters():
        p.requires_grad_(False)

    want_attn = "attn" in targets
    want_ffn = "ffn" in targets
    adapted = []
    for i, layer in enumerate(model.encoder.layers):
        if want_attn:
            # packed q/k/v: three independent rank-r blocks
            _add(layer.self_attn, "in_proj_weight", r, alpha, n_blocks=3)
            adapted.append(f"layer{i}.self_attn.in_proj_weight(qkv)")
            _add(layer.self_attn.out_proj, "weight", r, alpha)
            adapted.append(f"layer{i}.self_attn.out_proj.weight")
        if want_ffn:
            _add(layer.linear1, "weight", r, alpha)
            _add(layer.linear2, "weight", r, alpha)
            adapted += [f"layer{i}.linear1.weight", f"layer{i}.linear2.weight"]

    if not adapted:
        raise ValueError(f"targets {targets!r} selected no weights")

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return n_train, n_frozen, adapted


def lora_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]


def merge_lora(model):
    """Bakes the low-rank terms into the base weights and removes the
    parametrizations. Only needed if a checkpoint must be loadable by code
    that has never heard of LoRA -- generation works fine with them active.
    """
    for layer in model.encoder.layers:
        for mod, name in ((layer.self_attn, "in_proj_weight"),
                          (layer.self_attn.out_proj, "weight"),
                          (layer.linear1, "weight"), (layer.linear2, "weight")):
            if parametrize.is_parametrized(mod, name):
                parametrize.remove_parametrizations(mod, name, leave_parametrized=True)
    return model
