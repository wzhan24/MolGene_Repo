"""Finetune the pretrained SMILES backbone to generate on (HOF, density).

    python finetune.py --backbone_adapt lora --out_json results/lora.json
    python finetune.py --backbone_adapt full --out_json results/full.json

The backbone is NOT retrained. It is the GuacaMol-pretrained
`TiltedSMILESTransformer` checkpoint, loaded as-is; what this script trains is
the conditioning mechanism (`xattn_m1`: the condition vector becomes one
key/value slot every block cross-attends to) and, in the `full` arm, the
backbone weights alongside it. In the `lora` arm the backbone is frozen and
low-rank adapters are added instead.

Both arms start from exactly the pretrained function: the cross-attention
output projection and LoRA's `B` factor are both zero-initialized, so neither
contributes anything at step 0. The `holdout NLL before finetuning` line is
therefore identical across arms, and their best-NLL values are comparable.

Learning rates follow one rule rather than a per-arm tuned value: pretrained
weights take the small step (`--lr_backbone`, 3e-5), parameters starting from
zero take the large one (`--lr_cond`, `--lr_lora`, 3e-4). In the LoRA arm the
backbone is frozen, so only the second rate applies to anything.

Condition-following is NOT scored here -- that needs the surrogate, and
`score_surrogate.py` does it afterwards on the SMILES this script writes.
What this script produces is the model, the generations, and every metric
that does not need the oracle.
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from mg import semdb_data as SD
from mg import metrics as M
from mg.common import (fit_normalizer, load_backbone, make_splits,
                       nll_per_token_cond, normalize_rows, resolve_device,
                       sample_cond, save_json)
from mg.data import SmilesDataset
from mg.generate import decode
from mg.lora import inject_lora
from mg.model import nll_from_logits, shift_for_lm
from mg.progress import progress
from mg.xattn import build_arm

ARM = "xattn_m1"
_HERE = os.path.dirname(os.path.abspath(__file__))


def build_param_groups(model, args, record):
    """The one place the two arms differ.

    `full`: every pretrained parameter trains at lr_backbone, the arm's new
    condition parameters at lr_cond.

    `lora`: `inject_lora` freezes the backbone and registers low-rank
    parametrizations on the attention and FFN weights of every encoder layer.
    Those factors live inside the backbone's module tree, so they come back
    from `model.backbone.parameters()`; `requires_grad` is what separates them
    from the frozen originals. `cond_parameters()` excludes anything reachable
    from the backbone, so the two groups stay disjoint.
    """
    if args.backbone_adapt == "lora":
        n_train, n_frozen, adapted = inject_lora(
            model.backbone, r=args.lora_r, alpha=args.lora_alpha,
            targets=args.lora_targets)
        model.to(args.device)
        lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
        cond_params = model.cond_parameters()
        n_lora = sum(p.numel() for p in lora_params)
        n_cond = sum(p.numel() for p in cond_params)
        print(f"[lora] r={args.lora_r} alpha={args.lora_alpha} "
              f"targets={args.lora_targets} | LoRA {n_lora/1e6:.3f}M + "
              f"condition {n_cond/1e6:.3f}M trainable, backbone "
              f"{n_frozen/1e6:.2f}M frozen", flush=True)
        record["lora"] = {"r": args.lora_r, "alpha": args.lora_alpha,
                          "targets": args.lora_targets,
                          "adapted_weights": adapted,
                          "n_params_lora": int(n_lora)}
        return [{"params": lora_params, "lr": args.lr_lora},
                {"params": cond_params, "lr": args.lr_cond}]

    for p in model.parameters():
        p.requires_grad_(True)
    return [{"params": model.backbone_parameters(), "lr": args.lr_backbone},
            {"params": model.cond_parameters(), "lr": args.lr_cond}]


def train(model, train_rows, holdout_rows, normalizer, vocab, tokenizer,
          device, args, record):
    """One early-stopped conditional finetuning run."""
    smiles, cond = normalize_rows(train_rows, normalizer)
    ds = SmilesDataset(smiles, vocab, tokenizer, max_len=args.maxlen)
    cond_t = torch.as_tensor(cond, dtype=torch.float32, device=device)

    # The loader shuffles rows, so a molecule's condition has to travel with
    # it: indices are batched, not tokens, and the dataset is indexed here.
    idx_loader = torch.utils.data.DataLoader(
        torch.arange(len(smiles)), batch_size=args.batch_size, shuffle=True,
        drop_last=False)

    groups = build_param_groups(model, args, record)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-9,
                            weight_decay=args.weight_decay)
    all_params = [p for g in groups for p in g["params"]]
    record["n_params_trained"] = int(sum(p.numel() for p in all_params))

    base = nll_per_token_cond(model, holdout_rows, normalizer, vocab, tokenizer,
                              device, batch_size=args.eval_batch,
                              maxlen=args.maxlen)
    print(f"[{args.backbone_adapt}] holdout NLL/token before finetuning: "
          f"{base:.6f}", flush=True)

    history = [{"epoch": 0, "train_nll": float("nan"),
                "holdout_nll_per_token": base}]
    best, best_epoch, bad = base, 0, 0
    best_state = {k: v.detach().cpu().clone()
                  for k, v in model.state_dict().items()}

    tag = f"{ARM}/{args.backbone_adapt}"
    for epoch in progress(range(1, args.max_epochs + 1), desc=f"[{tag}] epochs"):
        model.train()
        tot, ntok = 0.0, 0
        for batch_idx in idx_loader:
            tokens = SmilesDataset.collate(
                [ds[int(i)] for i in batch_idx]).to(device)
            cb = cond_t[batch_idx.to(device)]
            inputs, targets, mask = shift_for_lm(tokens)
            logits = model(inputs, cb)
            loss = nll_from_logits(logits, targets, mask, reduction="mean_token")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, args.clip)
            opt.step()
            tot += float(loss) * int(mask.sum())
            ntok += int(mask.sum())

        ho = nll_per_token_cond(model, holdout_rows, normalizer, vocab,
                               tokenizer, device, batch_size=args.eval_batch,
                               maxlen=args.maxlen)
        history.append({"epoch": epoch, "train_nll": tot / max(ntok, 1),
                        "holdout_nll_per_token": ho})
        improved = ho < best - args.min_delta
        if improved:
            best, best_epoch, bad = ho, epoch, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch % args.log_every == 0 or improved or bad >= args.patience:
            print(f"[{tag}] epoch {epoch}/{args.max_epochs} "
                  f"train {history[-1]['train_nll']:.4f} holdout {ho:.4f}"
                  f"{'  *' if improved else ''}", flush=True)
        if bad >= args.patience:
            print(f"[{tag}] early stop at epoch {epoch}", flush=True)
            break

    print(f"[{tag}] best holdout NLL/token {best:.6f} at epoch {best_epoch} "
          f"(source {base:.6f})", flush=True)
    return history, best_state, {"holdout_nll_per_token": best,
                                 "best_epoch": best_epoch,
                                 "holdout_nll_per_token_source": base}


def generate(model, vocab, tokenizer, raw_cond, normalizer, reference_smiles,
             device, args):
    """Sample one molecule per requested condition, score everything that does
    not need the surrogate, and write the SMILES paired with their conditions.

    Distribution metrics are computed on the unique-valid canonical set, as in
    the MolGene_v1 tables, so these columns mean the same thing there and
    here.
    """
    cond_n = normalizer.transform(raw_cond).astype(np.float32)
    tokens = sample_cond(model, cond_n, max_len=args.max_len, top_k=args.top_k,
                         batch_size=args.gen_batch, device=device,
                         seed=args.seed, desc=f"generating {len(cond_n)}")
    raw = decode(tokens, vocab, tokenizer)

    vu, unique_valid = M.validity_uniqueness(raw)
    out = dict(vu)
    out["novelty"] = M.novelty(unique_valid, reference_smiles)
    out["internal_diversity"] = M.internal_diversity(unique_valid)
    out["fcd"] = (M.compute_fcd(unique_valid, reference_smiles, device=device)
                  if len(unique_valid) >= 2 else float("nan"))
    out["n_unique_valid"] = len(unique_valid)
    out["n_reference"] = len(reference_smiles)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_smiles)) or ".",
                exist_ok=True)
    with open(args.out_smiles, "w") as f:
        for smi, c in zip(raw, raw_cond):
            f.write(smi + "\t" + ",".join(f"{v:.6f}" for v in c) + "\n")
    print(f"[gen] {len(raw)} generations -> {args.out_smiles}", flush=True)
    return out


def main():
    args = build_arg_parser().parse_args()
    device = resolve_device(args.device)
    args.device = str(device)
    # score_surrogate.py reads the .smi path back out of the results JSON, so
    # the two are derived from one name rather than passed independently.
    stem = os.path.splitext(args.out_json)[0]
    args.out_smiles = args.out_smiles or stem + ".smi"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    backbone, vocab, tokenizer, ck = load_backbone(args.checkpoint, device)
    model = build_arm(backbone, cond_dim=SD.COND_DIM, hidden=args.cond_hidden,
                      n_slots=args.n_slots,
                      nhead=ck["model_cfg"].get("nhead", 8),
                      dropout=ck["model_cfg"].get("dropout", 0.1)).to(device)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[{ARM}/{args.backbone_adapt}] {args.checkpoint} | "
          f"{n_total/1e6:.2f}M params ({model.n_cond_params()/1e6:.3f}M of "
          f"them new)", flush=True)

    pool = SD.build_pool(vocab, tokenizer, path=args.data or SD.SEMDB_JSONL,
                         strip_stereo=not args.keep_stereo,
                         density_max_spread=args.density_max_spread,
                         guacamol_train=args.guacamol_train,
                         rebuild=args.rebuild_pool)
    sp = make_splits(pool, seed=args.seed, n_finetune=args.n_finetune,
                     n_holdout=args.n_holdout, n_reference=args.n_reference)
    print(f"[{ARM}/{args.backbone_adapt}] pool {sp['sizes']['pool']} -> "
          f"finetune {sp['sizes']['finetune']} / holdout "
          f"{sp['sizes']['holdout']} / reference {sp['sizes']['reference']}",
          flush=True)

    normalizer = fit_normalizer(sp["finetune_rows"])
    for i, name in enumerate(SD.CONDITION_NAMES):
        print(f"  {name:>8s}  mean {normalizer.mean[i]:10.3f}  "
              f"std {normalizer.std[i]:9.3f}  range {normalizer.range[i]:10.3f}",
              flush=True)
    raw_cond = SD.frozen_conditions(sp["reference_rows"], args.n_generate,
                                    seed=args.seed)

    record = {
        "arm": ARM, "backbone_adapt": args.backbone_adapt,
        "dataset": "semdb2991_hof_density", "seed": args.seed,
        "conditional": True, "checkpoint": args.checkpoint,
        "condition_names": SD.CONDITION_NAMES, "splits": sp["sizes"],
        "n_params_total": n_total, "n_params_cond": model.n_cond_params(),
        "normalizer": normalizer.to_dict(),
        "oracle": {"method": "GNN surrogate", "scored_by": "score_surrogate.py"},
        "out_smiles": args.out_smiles,
        "args": vars(args),
    }

    t0 = time.time()
    history, best_state, stats = train(model, sp["finetune_rows"],
                                       sp["holdout_rows"], normalizer, vocab,
                                       tokenizer, device, args, record)
    model.load_state_dict(best_state)
    model.to(device)
    record["training"] = stats
    record["history"] = history
    record["train_seconds"] = time.time() - t0

    if args.n_generate > 0:
        record["generation"] = generate(model, vocab, tokenizer, raw_cond,
                                        normalizer, sp["reference"], device,
                                        args)

    if args.out_ckpt:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_ckpt)) or ".",
                    exist_ok=True)
        torch.save({"model_state": model.state_dict(),
                    "model_cfg": ck["model_cfg"],
                    "vocab_tokens": ck["vocab_tokens"],
                    "arm": ARM, "backbone_adapt": args.backbone_adapt,
                    "n_slots": args.n_slots,
                    "cond_hidden": args.cond_hidden,
                    "cond_dim": SD.COND_DIM,
                    # Needed to REBUILD the model before load_state_dict can
                    # succeed: a LoRA state_dict carries
                    # `parametrizations.weight.0.{A,B}` entries whose shapes
                    # depend on r, and which only exist once inject_lora has
                    # run. Without these three the checkpoint is unloadable
                    # at any non-default LoRA setting.
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "lora_targets": args.lora_targets,
                    "condition_names": SD.CONDITION_NAMES,
                    "normalizer": normalizer.to_dict(),
                    # Digests, not the SMILES themselves. The dataset is not
                    # redistributable, and a checkpoint is the thing most
                    # likely to be shared, so it must not carry the corpus.
                    # A holder of the dataset rebuilds the split with
                    # make_splits(pool, seed) and checks it against these.
                    "split_digests": {
                        f"{name}_smiles": {
                            "n": len(sp[name]),
                            "sha1": hashlib.sha1(
                                "\n".join(sp[name]).encode()).hexdigest()}
                        for name in ("finetune", "holdout", "reference")},
                    "split_note": (
                        "Split SMILES are not distributed. Rebuild with "
                        "mg.common.make_splits(pool, seed=<seed>) from the "
                        "dataset and compare against split_digests."),
                    }, args.out_ckpt)
        print(f"[ckpt] -> {args.out_ckpt}", flush=True)

    print(json.dumps({k: v for k, v in record.items()
                      if k not in ("history", "args")}, indent=2, default=str),
          flush=True)
    save_json(record, args.out_json)
    print(f"\nCondition-following is not scored yet. Next:\n"
          f"  python score_surrogate.py --results_json {args.out_json}",
          flush=True)
    return record


def build_arg_parser():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint",
                   default=os.path.join(_HERE, "ckpt", "backbone_plain.pt"),
                   help="GuacaMol-pretrained backbone; see README for where "
                        "to download it")
    p.add_argument("--backbone_adapt", choices=["full", "lora"], required=True)
    # data
    p.add_argument("--data", default=None,
                   help="SemDB jsonl; default is the path in mg/semdb_data.py")
    p.add_argument("--keep_stereo", action="store_true",
                   help="do NOT strip stereochemistry; costs ~490 molecules "
                        "to out-of-vocabulary tokens the backbone never saw")
    p.add_argument("--density_max_spread", type=float, default=None,
                   help="drop molecules whose own density entries disagree by "
                        "more than this (g/cm^3); default keeps all")
    p.add_argument("--guacamol_train", default=None,
                   help="GuacaMol training SMILES, to recompute the overlap "
                        "filter instead of using data/guacamol_train_excluded.smi")
    p.add_argument("--rebuild_pool", action="store_true")
    # splits
    p.add_argument("--n_finetune", type=int, default=1500)
    p.add_argument("--n_holdout", type=int, default=200)
    p.add_argument("--n_reference", type=int, default=None,
                   help="default: the whole remaining pool")
    # conditioning
    p.add_argument("--cond_hidden", type=int, default=512)
    p.add_argument("--n_slots", type=int, default=1,
                   help="condition key/value slots; 1 is the cMolGPT mechanism")
    # optimization -- one rule for both arms
    p.add_argument("--lr_backbone", type=float, default=3e-5)
    p.add_argument("--lr_cond", type=float, default=3e-4)
    p.add_argument("--lr_lora", type=float, default=3e-4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_batch", type=int, default=64)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--max_epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--min_delta", type=float, default=1e-4)
    p.add_argument("--log_every", type=int, default=5)
    # LoRA
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=16.0)
    p.add_argument("--lora_targets", default="attn+ffn",
                   choices=["attn+ffn", "attn", "ffn"])
    # generation
    p.add_argument("--n_generate", type=int, default=10000,
                   help="the surrogate is a cheap GNN, so this is not capped "
                        "the way a DFT or PM7 oracle would cap it")
    p.add_argument("--max_len", type=int, default=100)
    p.add_argument("--top_k", type=int, default=30)
    p.add_argument("--gen_batch", type=int, default=512)
    p.add_argument("--maxlen", type=int, default=128)
    # misc
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--out_json", required=True)
    p.add_argument("--out_smiles", default=None,
                   help="default: the out_json path with a .smi extension")
    p.add_argument("--out_ckpt", default=None)
    return p


if __name__ == "__main__":
    main()
