"""Score condition-following: what was asked for vs what the surrogate says
was made.

    python score_surrogate.py --results_json results/lora.json

Reads the `.smi` file `finetune.py` wrote -- each line a generated SMILES and
the (hof, density) it was generated for -- runs the surrogate over the
molecules, and merges the condition-following block back into the results
JSON. Also writes a per-molecule CSV, because the aggregate hides the thing
most worth looking at: whether the error is uniform or concentrated in the
tails of the requested range.

This is a separate script from `finetune.py` for the same reason the earlier
PM7 scoring was: the eval oracle is swappable and rerunnable without touching
a trained model. It is cheap here (a small GNN, seconds for 10,000 molecules)
rather than expensive, but keeping the split means a surrogate can be
retrained and every finished run rescored against it without regenerating
anything.

Read `--surrogate`'s own held-out error before reading any number here. The
surrogate's HOF MAE is a large fraction of the HOF errors this script
reports, and the two are not separable from one side.
"""
import argparse
import csv
import json
import os

import numpy as np

from mg import metrics as M
from mg.common import resolve_device, save_json
from mg.surrogate import Surrogate

_HERE = os.path.dirname(os.path.abspath(__file__))


def read_smi(path):
    """[(smiles, [hof, density])] as finetune.py wrote it."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            smi = parts[0]
            cond = ([float(v) for v in parts[1].split(",")]
                    if len(parts) > 1 and parts[1] else [])
            rows.append((smi, cond))
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_json", required=True,
                   help="a results JSON from finetune.py; updated in place")
    ap.add_argument("--smiles", default=None,
                   help="default: the out_smiles path recorded in the JSON")
    ap.add_argument("--surrogate",
                   default=os.path.join(_HERE, "ckpt", "surrogate_h32.pt"))
    ap.add_argument("--device", default="cpu",
                   help="the surrogate is tiny; cpu is usually fastest once "
                        "transfer is counted")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--out_csv", default=None,
                   help="default: the results JSON path with _scored.csv")
    args = ap.parse_args()

    with open(args.results_json) as f:
        record = json.load(f)

    smi_path = args.smiles or record.get("out_smiles")
    if not smi_path:
        raise SystemExit("no --smiles and no out_smiles in the results JSON")
    if not os.path.isabs(smi_path):
        smi_path = os.path.join(os.path.dirname(
            os.path.abspath(args.results_json)), os.path.basename(smi_path))

    rows = read_smi(smi_path)
    print(f"[score] {len(rows)} generations from {smi_path}", flush=True)

    device = resolve_device(args.device)
    sur = Surrogate.load(args.surrogate, device=device)
    print(f"[score] surrogate {args.surrogate} on {device}", flush=True)
    if sur.metrics:
        for name in sur.target_names:
            m = sur.metrics.get(name, {})
            if m:
                print(f"[score]   its own held-out {name}: MAE {m.get('mae'):.4f}"
                      f"  r {m.get('pearson_r'):.4f}", flush=True)

    smiles = [s for s, _ in rows]
    targets = [c for _, c in rows]
    preds = sur.predict(smiles, batch_size=args.batch_size,
                        progress_desc="[score] surrogate")

    prop_range = np.asarray(record["normalizer"]["range"], dtype=np.float64)
    names = record.get("condition_names", sur.target_names)
    cf = M.condition_following(preds, targets, prop_range, names=names)
    cf["surrogate"] = os.path.basename(args.surrogate)
    cf["surrogate_holdout_error"] = {
        n: {"mae": sur.metrics.get(n, {}).get("mae"),
            "pearson_r": sur.metrics.get(n, {}).get("pearson_r")}
        for n in names}

    record["condition_following"] = cf
    save_json(record, args.results_json)

    out_csv = args.out_csv or (os.path.splitext(args.results_json)[0]
                               + "_scored.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["smiles"] + [f"{n}_requested" for n in names]
                   + [f"{n}_predicted" for n in names]
                   + [f"{n}_error" for n in names])
        for (smi, c), p in zip(rows, preds):
            w.writerow([smi] + [f"{v:.6f}" for v in c]
                       + [("" if np.isnan(v) else f"{v:.6f}") for v in p]
                       + [("" if np.isnan(v) else f"{v - t:.6f}")
                          for v, t in zip(p, c)])
    print(f"[score] per-molecule -> {out_csv}", flush=True)

    print("\n=== condition following ===")
    print(f"scored {cf['n_scored']} of {len(rows)} generations")
    for n in names:
        print(f"{n:>8s}  MAE {cf[f'mae_{n}']:10.4f}  NMAE {cf[f'nmae_{n}']:.4f}"
              f"  bias {cf[f'bias_{n}']:+10.4f}  r {cf[f'r_{n}']:.4f}")
    print(f"{'mean':>8s}  NMAE {cf['nmae_mean']:.4f}")
    return record


if __name__ == "__main__":
    main()
