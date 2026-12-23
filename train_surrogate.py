"""Train the HOF + density surrogate used to score condition-following.

    python train_surrogate.py --device cuda:1 --out_dir ckpt

Architecture and featurization come from `intern/surrogate/surrogate.ipynb`
and live in `mg/surrogate.py`, shared with the scoring path so training and
inference cannot drift apart. Three things differ from that notebook:

  1. Data comes from `semdb_standard_smiles_2991.jsonl` (2829 molecules carry
     both labels after dedup) instead of the notebook's
     `semdb_details_standard_smiles_combined.jsonl`, which no longer exists
     and held 861.
  2. Stereochemistry is stripped. This surrogate scores molecules from a
     backbone pretrained on stereo-free GuacaMol, whose vocabulary has no
     stereo tokens, so every molecule it sees at inference is stereo-free.
     Training it on stereo-free SMILES matches that.
  3. The target StandardScaler is fit on the training split only. The
     notebook fit it on all data before splitting, leaking target mean and
     scale into val and test.

Also: the notebook constructed a third GINEConv layer that its forward pass
had commented out, so ~3,100 parameters were counted and never used. The dead
layer is gone, which is why the parameter count here (8,306) is lower than the
notebook's (11,474) at the same hidden width.

Saves to `--out_dir`: the checkpoint (weights + scaler statistics + config, so
it reloads standalone), a metrics JSON with the full per-epoch history, the
test-set predictions as CSV, and the split as a pickle of SMILES lists.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from sklearn.preprocessing import StandardScaler
from torch.optim import Adam
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from mg.semdb_data import SEMDB_JSONL
from mg.surrogate import TARGET_NAMES, PropertyPredictorGNN, smiles_to_pyg

RDLogger.DisableLog("rdApp.*")


def load_labels(path=SEMDB_JSONL, strip_stereo=True):
    """[(smiles, [hof, density])] for records carrying both labels.

    Takes the first entry of each property, matching `mg/semdb_data.py`, so
    the surrogate's notion of a molecule's HOF and density is the same one the
    generator is conditioned on.
    """
    rows, seen = [], set()
    drops = {"no_smiles": 0, "unparseable": 0, "missing_label": 0,
             "duplicate": 0}

    with open(path, encoding="utf-8") as f:
        lines = f.readlines()

    for line in tqdm(lines, desc="reading jsonl", unit="rec"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        smi = rec.get("CanonicalSMILES")
        if not smi:
            drops["no_smiles"] += 1
            continue

        hof = density = None
        for entry in (rec.get("HOF") or []):
            if entry.get("HOF") is not None:
                hof = float(entry["HOF"])
                break
        for entry in (rec.get("Density") or []):
            if entry.get("Den") is not None:
                density = float(entry["Den"])
                break
        if hof is None or density is None:
            drops["missing_label"] += 1
            continue

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            drops["unparseable"] += 1
            continue
        if strip_stereo:
            Chem.RemoveStereochemistry(mol)
        canon = Chem.MolToSmiles(mol)

        # Stripping stereo collapses stereoisomer pairs onto one SMILES; keep
        # the first rather than letting a molecule appear twice with two
        # different labels.
        if canon in seen:
            drops["duplicate"] += 1
            continue
        seen.add(canon)
        rows.append((canon, [hof, density]))

    return rows, drops


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = F.l1_loss(model(batch), batch.y)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = 0.0
    preds, targets = [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        total += F.mse_loss(out, batch.y).item()
        preds.append(out.cpu())
        targets.append(batch.y.cpu())
    preds = torch.cat(preds)
    targets = torch.cat(targets)
    rmse = torch.sqrt(F.mse_loss(preds, targets, reduction="none").mean(dim=0))
    return total / len(loader), rmse, preds, targets


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=SEMDB_JSONL)
    ap.add_argument("--out_dir", default="ckpt")
    ap.add_argument("--tag", default="surrogate_h32")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hidden_dim", type=int, default=32)
    ap.add_argument("--conv_type", default="gine", choices=["gine", "nn"])
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--keep_stereo", action="store_true")
    ap.add_argument("--dump_smiles", action="store_true",
                    help="also write the split's SMILES to <tag>_split.pkl; "
                         "that file is an extract of the dataset, so keep it "
                         "local and out of version control")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    print(f"device={device}  tag={args.tag}  seed={args.seed}", flush=True)

    rows, drops = load_labels(args.data, strip_stereo=not args.keep_stereo)
    print(f"molecules with both labels: {len(rows)}   dropped: {drops}",
          flush=True)
    if not rows:
        sys.exit("no labelled molecules loaded")

    graphs, failed = [], 0
    for smi, y in tqdm(rows, desc="smiles->graph", unit="mol"):
        g = smiles_to_pyg(smi, y)
        if g is None:
            failed += 1
        else:
            graphs.append(g)
    print(f"graphs: {len(graphs)}  ({failed} failed to featurize)", flush=True)

    y_raw = torch.cat([g.y for g in graphs]).numpy()
    print(f"  hof     mean {y_raw[:, 0].mean():9.2f}  std {y_raw[:, 0].std():8.2f}"
          f"  min {y_raw[:, 0].min():9.2f}  max {y_raw[:, 0].max():9.2f}")
    print(f"  density mean {y_raw[:, 1].mean():9.4f}  std {y_raw[:, 1].std():8.4f}"
          f"  min {y_raw[:, 1].min():9.4f}  max {y_raw[:, 1].max():9.4f}",
          flush=True)

    # Split indices first, then fit the scaler on train only.
    idx = np.random.RandomState(args.seed).permutation(len(graphs))
    n_train = int(0.70 * len(graphs))
    n_val = int(0.15 * len(graphs))
    split = {"train": idx[:n_train],
             "val": idx[n_train:n_train + n_val],
             "test": idx[n_train + n_val:]}
    print({k: len(v) for k, v in split.items()}, flush=True)

    scaler = StandardScaler().fit(y_raw[split["train"]])
    y_norm = scaler.transform(y_raw)
    for i, g in enumerate(graphs):
        g.y = torch.tensor(y_norm[i:i + 1], dtype=torch.float)

    subsets = {k: [graphs[i] for i in v] for k, v in split.items()}
    loaders = {
        "train": DataLoader(subsets["train"], batch_size=args.batch_size,
                            shuffle=True),
        "val": DataLoader(subsets["val"], batch_size=args.batch_size),
        "test": DataLoader(subsets["test"], batch_size=args.batch_size),
    }

    cfg = dict(node_feat_dim=5, edge_feat_dim=3, hidden_dim=args.hidden_dim,
               output_dim=2, conv_type=args.conv_type, dropout=args.dropout)
    model = PropertyPredictorGNN(**cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}", flush=True)

    optimizer = Adam(model.parameters(), lr=args.lr)
    best_val, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []

    bar = tqdm(range(1, args.epochs + 1), desc="training", unit="ep")
    for epoch in bar:
        tr = train_epoch(model, loaders["train"], optimizer, device)
        va, va_rmse, _, _ = evaluate(model, loaders["val"], device)
        history.append({"epoch": epoch, "train_l1": tr, "val_mse": va,
                        "val_rmse_hof": va_rmse[0].item(),
                        "val_rmse_density": va_rmse[1].item()})

        if va < best_val:
            best_val, best_epoch, stale = va, epoch, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            stale += 1

        bar.set_postfix(train=f"{tr:.4f}", val=f"{va:.4f}",
                        best=f"{best_val:.4f}@{best_epoch}")
        if stale >= args.patience:
            bar.close()
            print(f"early stop at epoch {epoch} (best {best_epoch})", flush=True)
            break
    else:
        bar.close()

    model.load_state_dict(best_state)

    test_mse, test_rmse, preds, targets = evaluate(model, loaders["test"], device)
    preds_d = scaler.inverse_transform(preds.numpy())
    targets_d = scaler.inverse_transform(targets.numpy())
    abs_err = np.abs(preds_d - targets_d)

    metrics = {
        "tag": args.tag,
        "n_molecules": len(graphs),
        "n_train": len(subsets["train"]),
        "n_val": len(subsets["val"]),
        "n_test": len(subsets["test"]),
        "n_params": n_params,
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "test_mse_normalized": test_mse,
        "config": cfg,
        "args": vars(args),
        "drops": drops,
    }
    for j, name in enumerate(TARGET_NAMES):
        p, t, e = preds_d[:, j], targets_d[:, j], abs_err[:, j]
        metrics[name] = {
            "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
            "mae": float(e.mean()),
            "median_ae": float(np.median(e)),
            "max_ae": float(e.max()),
            "bias": float((p - t).mean()),
            "pearson_r": float(np.corrcoef(p, t)[0, 1]),
            "target_std": float(t.std()),
        }

    print("\n=== test set ===")
    for name in TARGET_NAMES:
        m = metrics[name]
        print(f"{name:8s} MAE {m['mae']:10.4f}   RMSE {m['rmse']:10.4f}   "
              f"median {m['median_ae']:10.4f}   r {m['pearson_r']:.4f}   "
              f"(target std {m['target_std']:.4f})")

    ckpt_path = os.path.join(args.out_dir, f"{args.tag}.pt")
    torch.save({"state_dict": model.state_dict(),
                "config": cfg,
                "scaler_mean": scaler.mean_,
                "scaler_scale": scaler.scale_,
                "target_names": TARGET_NAMES,
                "metrics": metrics}, ckpt_path)

    with open(os.path.join(args.out_dir, f"{args.tag}_metrics.json"), "w") as f:
        json.dump({"metrics": metrics, "history": history}, f, indent=2)

    # Predictions WITHOUT the SMILES column, and no split dump. Both of those
    # would be an extract of a dataset that is not redistributable: molecule
    # plus true HOF plus true density is the dataset, row for row. The
    # scatter is still reconstructable from the columns below, and
    # `--dump_smiles` writes the identified version for local use only --
    # keep that output out of version control.
    with open(os.path.join(args.out_dir, f"{args.tag}_test_preds.csv"), "w") as f:
        f.write("hof_true,hof_pred,density_true,density_pred\n")
        for pr, tg in zip(preds_d, targets_d):
            f.write(f"{tg[0]:.4f},{pr[0]:.4f},{tg[1]:.6f},{pr[1]:.6f}\n")

    if args.dump_smiles:
        with open(os.path.join(args.out_dir,
                               f"{args.tag}_split.pkl"), "wb") as f:
            pickle.dump({k: [graphs[i].smiles for i in v]
                         for k, v in split.items()}, f)
        print("[warn] wrote split SMILES; do not commit or publish it",
              flush=True)

    print(f"\nwrote {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
