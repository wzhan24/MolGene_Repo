"""Generate molecules at a requested heat of formation and density.

    # one target, 20 molecules
    python sample.py --ckpt ckpt/hof_density_xattn_m1_lora.pt \
        --hof 400 --density 1.9 --n 20

    # a grid, and score what comes out
    python sample.py --ckpt ckpt/hof_density_xattn_m1_lora.pt \
        --grid 200,600,5 1.5,2.0,4 --n 50 \
        --surrogate ckpt/surrogate_h32.pt --out_csv sampled.csv

This is the entry point for using a finished model, as opposed to
reproducing the experiment. It needs no dataset: the checkpoint carries its
own vocabulary and condition normalizer.

A requested condition far outside the training range will be extrapolated
badly -- the conditioner was fit on z-scores of the finetune split, and the
model has no way to signal "I cannot do that". `--surrogate` is the check:
it reports what the surrogate thinks you actually got, so a request the model
quietly ignored is visible rather than assumed.
"""
import argparse
import csv
import os

import numpy as np

from mg.common import load_finetuned, resolve_device, sample_cond
from mg.generate import decode

_HERE = os.path.dirname(os.path.abspath(__file__))


def parse_grid(spec):
    """'lo,hi,n' -> n evenly spaced values; 'v' -> [v]."""
    parts = [p for p in spec.split(",") if p != ""]
    if len(parts) == 1:
        return [float(parts[0])]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"grid axis {spec!r} must be 'value' or 'lo,hi,count'")
    lo, hi, n = float(parts[0]), float(parts[1]), int(parts[2])
    return list(np.linspace(lo, hi, n))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="a finetune.py checkpoint")
    ap.add_argument("--hof", type=float, default=None, help="kJ/mol")
    ap.add_argument("--density", type=float, default=None, help="g/cm^3")
    ap.add_argument("--grid", nargs=2, metavar=("HOF", "DENSITY"), default=None,
                    help="two axes, each 'value' or 'lo,hi,count'; the "
                         "cartesian product is requested")
    ap.add_argument("--n", type=int, default=20,
                    help="molecules per requested condition")
    ap.add_argument("--surrogate", default=None,
                    help="score the generations and report achieved values")
    ap.add_argument("--out_csv", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--top_k", type=int, default=30)
    ap.add_argument("--max_len", type=int, default=100)
    ap.add_argument("--gen_batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.grid:
        axes = [parse_grid(s) for s in args.grid]
        targets = [[h, d] for h in axes[0] for d in axes[1]]
    elif args.hof is not None and args.density is not None:
        targets = [[args.hof, args.density]]
    else:
        raise SystemExit("give --hof and --density, or --grid")

    device = resolve_device(args.device)
    model, vocab, tokenizer, normalizer, ck = load_finetuned(args.ckpt, device)
    print(f"[sample] {args.ckpt}  arm={ck.get('arm')}/"
          f"{ck.get('backbone_adapt')}  device={device}", flush=True)
    print(f"[sample] trained condition range: "
          f"hof {normalizer.mean[0] - 2 * normalizer.std[0]:.0f}..."
          f"{normalizer.mean[0] + 2 * normalizer.std[0]:.0f} kJ/mol, "
          f"density {normalizer.mean[1] - 2 * normalizer.std[1]:.2f}..."
          f"{normalizer.mean[1] + 2 * normalizer.std[1]:.2f} g/cm^3 "
          f"(mean +/- 2 sd of the finetune split)", flush=True)

    raw_cond = np.array([t for t in targets for _ in range(args.n)],
                        dtype=np.float64)
    cond_n = normalizer.transform(raw_cond).astype(np.float32)
    tokens = sample_cond(model, cond_n, max_len=args.max_len, top_k=args.top_k,
                         batch_size=args.gen_batch, device=device,
                         seed=args.seed,
                         desc=f"generating {len(cond_n)}")
    smiles = decode(tokens, vocab, tokenizer)

    preds = None
    if args.surrogate:
        from mg.surrogate import Surrogate
        sur = Surrogate.load(args.surrogate, device=device)
        preds = sur.predict(smiles)

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    for t in targets:
        idx = [i for i, c in enumerate(raw_cond)
               if c[0] == t[0] and c[1] == t[1]]
        got = [smiles[i] for i in idx]
        valid = [s for s in got
                 if s and Chem.MolFromSmiles(s) is not None
                 and Chem.MolFromSmiles(s).GetNumAtoms() > 0]
        line = (f"\nrequested hof {t[0]:8.1f}  density {t[1]:.3f}   "
                f"{len(valid)}/{len(got)} valid")
        if preds is not None:
            sub = preds[idx]
            ok = ~np.isnan(sub[:, 0])
            if ok.any():
                line += (f"   achieved hof {sub[ok, 0].mean():8.1f}"
                         f"  density {sub[ok, 1].mean():.3f}")
        print(line, flush=True)
        for s in valid[:10]:
            print(f"    {s}")
        if len(valid) > 10:
            print(f"    ... and {len(valid) - 10} more")

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            head = ["smiles", "hof_requested", "density_requested"]
            if preds is not None:
                head += ["hof_predicted", "density_predicted"]
            w.writerow(head)
            for i, s in enumerate(smiles):
                row = [s, f"{raw_cond[i][0]:.4f}", f"{raw_cond[i][1]:.4f}"]
                if preds is not None:
                    row += ["" if np.isnan(v) else f"{v:.4f}" for v in preds[i]]
                w.writerow(row)
        print(f"\n[sample] {len(smiles)} rows -> {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
