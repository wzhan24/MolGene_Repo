"""The single mathematical object the three stages share: a frozen
autoregressive SMILES backbone plus K learned *response directions* over
next-token logits.

                p_a(. | H)  ~  p_S(. | H) * exp( sum_k a_k psi_k(H) )

i.e. an exponential tilting family whose directions are learned. Concretely

    psi_k(H) = scale_k * U_k GELU(V_k h(H))      in R^|V|
    l_S(H)   = l_shared(H) + sum_k b_{S,k} psi_k(H)
    l_a(H)   = l_S(H)      + sum_k a_k     psi_k(H)

so the source model is recovered *exactly* at a = 0, and target NLL is convex
in `a` for frozen (backbone, basis) -- the ordinary convexity of an
exponential family with fixed features, which is what makes stage 2 a small
well-posed problem rather than another round of deep-net training.

Efficiency note. Nothing here ever materializes psi as a (T, B, K, |V|)
tensor except `psi_full`, which exists only for Fisher estimation and chunks
over positions. Both quantities the method actually needs are computable from
the bottleneck activations z in R^{T,B,K,r}:

    logit offset  sum_k a_k psi_k(H)          -> einsum(z * a, U)
    score feature psi_k(H)^T [e_y - p_S]      -> einsum(U, resid) then sum_r

Masking. The backbone uses a causal mask and *no* key-padding mask, on
purpose: SMILES are right-padded, so a real position never attends to a pad,
while a fully-masked attention row (which a padding mask would create for pad
positions) yields NaN that then propagates. Pad positions produce garbage
outputs that every consumer here excludes via the token mask instead.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_IDX, BOS_IDX, EOS_IDX = 0, 1, 2


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, maxlen=512):
        super().__init__()
        den = torch.exp(-torch.arange(0, d_model, 2) * math.log(10000.0) / d_model)
        pos = torch.arange(0, maxlen).unsqueeze(1)
        pe = torch.zeros(maxlen, d_model)
        pe[:, 0::2] = torch.sin(pos * den)
        pe[:, 1::2] = torch.cos(pos * den)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, maxlen, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  # x: (B, T, d_model)
        return self.dropout(x + self.pe[:, : x.size(1)])


class ResponseBasis(nn.Module):
    """K bottlenecked modules producing context-dependent logit directions.

    `scale` (a buffer, not a parameter) carries the Fisher normalization, so
    the diagnostic score of a direction cannot be inflated by growing its
    module norm. `adapt_mask` marks directions eligible for adaptation:
    pruning a near-null direction clears its mask rather than deleting it,
    which keeps l_S bit-for-bit unchanged.
    """

    def __init__(self, d_model, vocab_size, n_basis=32, bottleneck=16):
        super().__init__()
        self.K = n_basis
        self.r = bottleneck
        self.vocab_size = vocab_size
        self.V = nn.Linear(d_model, n_basis * bottleneck)
        self.U = nn.Parameter(torch.empty(n_basis, bottleneck, vocab_size))
        nn.init.xavier_uniform_(self.U)
        self.register_buffer("scale", torch.ones(n_basis))
        self.register_buffer("adapt_mask", torch.ones(n_basis, dtype=torch.bool))

    def z(self, h):
        """Bottleneck activations. h: (B, T, d_model) -> (B, T, K, r)"""
        B, T, _ = h.shape
        return F.gelu(self.V(h).view(B, T, self.K, self.r))

    def logit_offset(self, z, coef):
        """sum_k coef_k psi_k(H).

        coef: (K,) shared, or (B, K) per-sequence (used by conditional
        adaptation, where a depends on each molecule's property vector).
        Returns (B, T, |V|).
        """
        w = self.scale * coef
        if w.dim() == 1:
            zc = z * w.view(1, 1, -1, 1)
        else:
            zc = z * w.view(w.size(0), 1, -1, 1)
        return torch.einsum("btkr,krv->btv", zc, self.U)

    def score_features(self, z, resid):
        """psi_k(H)^T resid for every position and k, without materializing psi.

        resid: (B, T, |V|), normally e_y - p_S. Returns (B, T, K).
        """
        ur = torch.einsum("krv,btv->btkr", self.U, resid)
        return self.scale.view(1, 1, -1) * (z * ur).sum(-1)

    def psi_full(self, z):
        """(B, T, K, |V|). Only for Fisher estimation -- callers should chunk."""
        return self.scale.view(1, 1, -1, 1) * torch.einsum("btkr,krv->btkv", z, self.U)


class TiltedSMILESTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_layers=6,
                 dim_feedforward=1024, dropout=0.1, n_basis=32, bottleneck=16,
                 maxlen=512):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout, maxlen=maxlen)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.shared_head = nn.Linear(d_model, vocab_size)
        self.basis = ResponseBasis(d_model, vocab_size, n_basis, bottleneck)
        # source coefficients: the basis participates in source prediction, so
        # the directions are shaped by the source likelihood too, not only by
        # the episodic transfer term.
        self.b_source = nn.Parameter(torch.zeros(n_basis))

    @property
    def K(self):
        return self.basis.K

    def hidden(self, tokens):
        """tokens: (B, T) -> (B, T, d_model)"""
        T = tokens.size(1)
        mask = nn.Transformer.generate_square_subsequent_mask(
            T, device=tokens.device, dtype=torch.float32)
        x = self.pos_enc(self.tok_emb(tokens) * math.sqrt(self.d_model))
        h = self.encoder(x, mask=mask, is_causal=True)
        return self.norm(h)

    def features(self, tokens):
        """The frozen-backbone quantities every stage consumes.

        Returns (l_source, z):
          l_source: (B, T, |V|) source logits, i.e. the a = 0 model
          z:        (B, T, K, r) bottleneck activations for the basis
        """
        h = self.hidden(tokens)
        z = self.basis.z(h)
        l_shared = self.shared_head(h)
        l_source = l_shared + self.basis.logit_offset(z, self.b_source)
        return l_source, z

    def forward(self, tokens, a=None):
        """Logits of p_a for the given prefixes. a = None <=> the source model."""
        l_source, z = self.features(tokens)
        if a is None:
            return l_source
        return l_source + self.basis.logit_offset(z, a)

    # -- helpers shared by the stages -------------------------------------

    def freeze_backbone_and_basis(self):
        """Stage 2 adapts coefficients only. Freezing the response functions
        is what makes the evidence control non-bypassable: a weakly supported
        direction cannot quietly grow its own norm to compensate."""
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        return self


def shift_for_lm(tokens):
    """(B, T) padded token ids -> (inputs, targets, mask) for next-token LM."""
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    return inputs, targets, targets != PAD_IDX


def nll_from_logits(logits, targets, mask, reduction="mean_token"):
    """Cross-entropy on non-pad positions.

    reduction:
      "mean_token" -- scalar, averaged over tokens (the training objective)
      "per_seq"    -- (B,) summed over each sequence's tokens, i.e. -log p(s_i)
    """
    lp = torch.log_softmax(logits.float(), dim=-1)
    tok = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1) * mask
    if reduction == "per_seq":
        return tok.sum(1)
    return tok.sum() / mask.sum().clamp(min=1)
