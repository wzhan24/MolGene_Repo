"""Decoding helpers.

Trimmed from MolGene_v1/1106/generate.py to the two functions the conditional
path uses. `sample()` is not here: unconditional sampling drives the model
through `model.features` and a coefficient vector, which is the tilted-basis
interface, not the conditional-arm interface. Conditional sampling lives in
`common.sample_cond`.
"""
import torch

from .model import PAD_IDX


def topk_filter(logits, top_k, filter_value=-float("inf"), min_tokens_to_keep=1):
    if top_k <= 0:
        return logits
    k = min(max(top_k, min_tokens_to_keep), logits.size(-1))
    kth = torch.topk(logits, k, dim=-1).values[..., -1, None]
    return logits.masked_fill(logits < kth, filter_value)


def decode(tokens, vocab, tokenizer):
    """Token ids -> SMILES strings (untokenize stops at EOS)."""
    smiles = []
    for row in tokens.numpy():
        ids = [int(i) for i in row if int(i) != PAD_IDX]
        smiles.append(tokenizer.untokenize(vocab.decode(ids)))
    return smiles
