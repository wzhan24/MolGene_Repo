"""Training-free shared layer: splits, normalizer fitting, conditional NLL,
conditional sampling.

Assembled from MolGene_v1/comparison/unconditional/common.py (splits, device,
JSON) and MolGene_v1/comparison/conditional/common_cond.py (the conditional
NLL and sampler). No training logic lives here.
"""
import json
import os

import numpy as np
import torch

from .data import SmilesDataset
from .generate import topk_filter
from .model import BOS_IDX, EOS_IDX, PAD_IDX, nll_from_logits, shift_for_lm
from .normalizer import PropertyNormalizer
from .progress import progress


def resolve_device(spec):
    return spec if (spec == "cpu" or torch.cuda.is_available()) else "cpu"


def save_json(obj, path):
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"[io] results saved to {path}", flush=True)


def make_splits(pool, seed=0, n_finetune=1500, n_holdout=200, n_reference=None):
    """Deterministic in (len(pool), seed), so every run gets the same
    molecules in the same roles."""
    need = n_finetune + n_holdout
    if len(pool) < need + 2:
        raise ValueError(f"pool has {len(pool)} molecules, need > {need}")
    idx = np.random.default_rng(seed).permutation(len(pool))
    ft = [pool[i] for i in idx[:n_finetune]]
    ho = [pool[i] for i in idx[n_finetune:need]]
    ref = [pool[i] for i in idx[need:]]
    if n_reference:
        ref = ref[:n_reference]
    return {
        "finetune_rows": ft, "holdout_rows": ho, "reference_rows": ref,
        "finetune": [s for s, _ in ft],
        "holdout": [s for s, _ in ho],
        "reference": [s for s, _ in ref],
        "sizes": {"finetune": len(ft), "holdout": len(ho),
                  "reference": len(ref), "pool": len(pool)},
        "seed": seed,
    }


def fit_normalizer(rows):
    """z-score statistics plus the per-property range used to normalize
    NMAE/NRMSE. Fit on the finetune split ONLY: the reference set is held out
    for scoring, and letting its mean and scale leak into the conditioner
    would make the absolute numbers wrong."""
    props = np.array([p for _, p in rows], dtype=np.float64)
    return PropertyNormalizer().fit(props)


def normalize_rows(rows, normalizer):
    """rows: [(smiles, raw_props)] -> (smiles list, normalized cond array)."""
    smiles = [s for s, _ in rows]
    raw = np.array([p for _, p in rows], dtype=np.float64)
    return smiles, normalizer.transform(raw).astype(np.float32)


@torch.no_grad()
def nll_per_token_cond(model, rows, normalizer, vocab, tokenizer, device,
                       batch_size=64, maxlen=128, desc=None):
    """Mean NLL per non-pad token, each molecule scored under its OWN
    properties as the condition."""
    model.eval()
    smiles, cond = normalize_rows(rows, normalizer)
    ds = SmilesDataset(smiles, vocab, tokenizer, max_len=maxlen)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        collate_fn=SmilesDataset.collate)
    cond_t = torch.as_tensor(cond, dtype=torch.float32, device=device)

    tot, ntok, seen = 0.0, 0, 0
    it = progress(loader, desc=desc) if desc else loader
    for tokens in it:
        tokens = tokens.to(device)
        b = tokens.size(0)
        cb = cond_t[seen:seen + b]
        seen += b
        inputs, targets, mask = shift_for_lm(tokens)
        logits = model(inputs, cb)
        tot += float(nll_from_logits(logits, targets, mask,
                                     reduction="per_seq").sum())
        ntok += int(mask.sum())
    return tot / max(ntok, 1)


@torch.no_grad()
def sample_cond(model, cond, max_len=100, top_k=30, temperature=1.0,
                batch_size=256, device="cpu", seed=None, desc="sampling"):
    """Draws one sequence per row of `cond` (already normalized).

    No KV cache: the prefix is re-encoded each step, which keeps the sampling
    path identical to the training path (one `model(tokens, cond)` call).
    """
    model.eval()
    n = cond.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    cond_t = torch.as_tensor(cond, dtype=torch.float32, device=device)

    out = []
    for start in progress(range(0, n, batch_size), desc=desc):
        b = min(batch_size, n - start)
        cb = cond_t[start:start + b]
        ys = torch.full((b, 1), BOS_IDX, dtype=torch.long, device=device)
        done = torch.zeros(b, dtype=torch.bool, device=device)
        for _ in range(max_len - 1):
            logits = model(ys, cb)[:, -1]
            logits = logits / max(temperature, 1e-6)
            logits[:, PAD_IDX] = -float("inf")   # never sample padding
            logits = topk_filter(logits, top_k)
            probs = torch.softmax(logits.float(), dim=-1)
            nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD_IDX), nxt)
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            done = done | (nxt == EOS_IDX)
            if bool(done.all()):
                break
        out.append(ys.cpu())

    T = max(o.size(1) for o in out)
    padded = [torch.nn.functional.pad(o, (0, T - o.size(1)), value=PAD_IDX)
              for o in out]
    return torch.cat(padded, 0)


def load_backbone(path, device):
    """The GuacaMol-pretrained backbone, unwrapped so an arm can be built
    around it. Returns (backbone, vocab, tokenizer, checkpoint)."""
    from .model import TiltedSMILESTransformer
    from .vocabulary import SMILESTokenizer, Vocabulary

    ck = torch.load(path, map_location="cpu", weights_only=False)
    backbone = TiltedSMILESTransformer(**ck["model_cfg"])
    backbone.load_state_dict(ck["model_state"])
    return (backbone.to(device), Vocabulary(tokens=ck["vocab_tokens"]),
            SMILESTokenizer(), ck)


def load_finetuned(path, device="cpu"):
    """A finetuned generator, ready to sample from. Returns
    (model, vocab, tokenizer, normalizer, checkpoint).

    The LoRA arm needs care that the full arm does not. Its state_dict holds
    `parametrizations.weight.original` alongside `...0.A` / `...0.B` entries,
    which exist only after `inject_lora` has registered the parametrizations
    and whose shapes depend on `r`. So the adapters must be injected BEFORE
    `load_state_dict`, at the same r/alpha/targets the run used -- which is
    why `finetune.py` records those three in the checkpoint.
    """
    from .lora import inject_lora
    from .normalizer import PropertyNormalizer
    from .vocabulary import SMILESTokenizer, Vocabulary
    from .xattn import build_arm
    from .model import TiltedSMILESTransformer

    ck = torch.load(path, map_location="cpu", weights_only=False)
    backbone = TiltedSMILESTransformer(**ck["model_cfg"])
    model = build_arm(backbone, cond_dim=ck["cond_dim"],
                      hidden=ck.get("cond_hidden", 512),
                      n_slots=ck.get("n_slots", 1),
                      nhead=ck["model_cfg"].get("nhead", 8),
                      dropout=ck["model_cfg"].get("dropout", 0.1))

    if ck.get("backbone_adapt") == "lora":
        inject_lora(model.backbone, r=ck.get("lora_r", 8),
                    alpha=ck.get("lora_alpha", 16.0),
                    targets=ck.get("lora_targets", "attn+ffn"))

    model.load_state_dict(ck["model_state"])
    model.to(device).eval()
    return (model, Vocabulary(tokens=ck["vocab_tokens"]), SMILESTokenizer(),
            PropertyNormalizer.from_dict(ck["normalizer"]), ck)
