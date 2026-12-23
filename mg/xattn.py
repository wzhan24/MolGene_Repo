"""The conditioning mechanism: `xattn_m1`.

Trimmed from MolGene_v1/comparison/conditional/arms.py, which held five
mechanisms. Only this one is kept, because it is the mechanism the cMolGPT
baseline implements -- a single condition vector broadcast as the decoder's
memory -- and the earlier four-property comparison already settled the choice
among the five. The other four are not reproduced here; see MolGene_v1 for
them.

What it does: the condition vector c = (hof, density) is projected to one
key/value slot, and every pretrained block gains a third sublayer that
cross-attends to it, between self-attention and the feed-forward. With a
single slot the attention distribution is uniform over identical keys
whatever the query, so the sublayer reduces to a per-layer additive shift --
expressively modest, and that is the point.

The new attention's output projection is zero-initialized, so the conditional
model is EXACTLY the pretrained unconditional model at step 0. That is what
makes the epoch-0 holdout NLL equal to the backbone's own, and what makes a
full-finetune run and a LoRA run comparable: both adapt the same starting
function.
"""
import math

import torch
import torch.nn as nn

NEG_INF = -float("inf")


def _zero_(linear):
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)
    return linear


def _mlp(in_dim, hidden, out_dim, zero_last=True):
    last = nn.Linear(hidden, out_dim)
    if zero_last:
        _zero_(last)
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), last)


def _causal(T, device):
    return torch.triu(torch.full((T, T), NEG_INF, device=device,
                                 dtype=torch.float32), diagonal=1)


class CondLM(nn.Module):
    """Shared plumbing: embedding, the logit head (including the response
    basis at its source coefficients), and the parameter split that lets the
    optimizer give the new condition parameters their own learning rate."""

    arm = None

    def __init__(self, backbone, cond_dim=2):
        super().__init__()
        self.backbone = backbone
        self.cond_dim = cond_dim
        self.d = backbone.d_model

    def embed(self, tokens):
        return self.backbone.tok_emb(tokens) * math.sqrt(self.d)

    def head(self, h):
        """Hidden states -> logits, through the same path `model.features`
        uses, so conditional and unconditional logits are produced alike."""
        bb = self.backbone
        z = bb.basis.z(h)
        return bb.shared_head(h) + bb.basis.logit_offset(z, bb.b_source)

    def cond_parameters(self):
        """The parameters this arm adds. Everything reachable from the
        backbone is excluded, so this and `backbone_parameters` stay disjoint
        without being filtered against each other -- which is what keeps the
        LoRA factors (which live inside the backbone's module tree) out of
        the condition group."""
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    def backbone_parameters(self):
        return list(self.backbone.parameters())

    def n_cond_params(self):
        return int(sum(p.numel() for p in self.cond_parameters()))

    def forward(self, tokens, cond):  # pragma: no cover - overridden
        raise NotImplementedError


class XAttnBlock(nn.Module):
    """One pretrained pre-norm block with a cross-attention sublayer inserted
    between self-attention and the FFN."""

    def __init__(self, layer, d, nhead, dropout=0.1):
        super().__init__()
        self.layer = layer
        self.norm_x = nn.LayerNorm(d)
        self.xattn = nn.MultiheadAttention(d, nhead, dropout=dropout,
                                           batch_first=True)
        _zero_(self.xattn.out_proj)
        self.drop_x = nn.Dropout(dropout)

    def forward(self, x, kv, mask):
        l = self.layer
        x = x + l._sa_block(l.norm1(x), mask, None, is_causal=False)
        hx = self.norm_x(x)
        x = x + self.drop_x(self.xattn(hx, kv, kv, need_weights=False)[0])
        x = x + l._ff_block(l.norm2(x))
        return x


class XAttnArm(CondLM):
    """c -> `n_slots` key/value slots, attended to by every block.

    When `n_slots == cond_dim` each property gets its own encoder and its own
    slot, so attention can address properties individually. Otherwise one
    joint MLP produces all slots. At the default here -- 2 properties, 1 slot
    -- the joint path is used.
    """

    def __init__(self, backbone, cond_dim=2, hidden=512, n_slots=1, nhead=8,
                 dropout=0.1):
        super().__init__(backbone, cond_dim)
        self.n_slots = n_slots
        self.arm = f"xattn_m{n_slots}"
        if n_slots == cond_dim:
            self.slot_mlps = nn.ModuleList([
                _mlp(1, hidden, self.d, zero_last=False) for _ in range(cond_dim)])
            self.joint = None
        else:
            self.slot_mlps = None
            self.joint = _mlp(cond_dim, hidden, n_slots * self.d, zero_last=False)
        self.blocks = nn.ModuleList([
            XAttnBlock(layer, self.d, nhead, dropout)
            for layer in backbone.encoder.layers])

    def _kv(self, cond):
        if self.slot_mlps is not None:
            return torch.stack([mlp(cond[:, j:j + 1])
                                for j, mlp in enumerate(self.slot_mlps)], dim=1)
        return self.joint(cond).view(cond.size(0), self.n_slots, self.d)

    def forward(self, tokens, cond):
        bb = self.backbone
        T = tokens.size(1)
        x = bb.pos_enc(self.embed(tokens))
        kv = self._kv(cond)
        mask = _causal(T, x.device)
        for blk in self.blocks:
            x = blk(x, kv, mask)
        return self.head(bb.norm(x))


def build_arm(backbone, cond_dim=2, hidden=512, n_slots=1, nhead=8, dropout=0.1):
    return XAttnArm(backbone, cond_dim=cond_dim, hidden=hidden,
                    n_slots=n_slots, nhead=nhead, dropout=dropout)
