"""Evaluation metrics for generated SMILES.

Distribution metrics (validity / uniqueness / novelty / internal diversity /
FCD) are MolGene_v1/ours/metrics.py unchanged, so numbers from this repo are
comparable to the earlier runs.

`condition_following` is rewritten. The original recomputed LogP/TPSA/MW with
RDKit inside the function, because those are descriptors any SMILES yields on
demand. Neither HOF nor density is, so predictions come in from outside -- a
surrogate forward pass -- and this function only does the error arithmetic.
"""
import warnings

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

_FCD_MODEL = None


def _get_fcd_model():
    global _FCD_MODEL
    if _FCD_MODEL is None:
        print("[fcd] loading ChemNet reference model (first call only, "
              "can take a while) ...", flush=True)
        import fcd
        _FCD_MODEL = fcd.load_ref_model()
        print("[fcd] reference model loaded", flush=True)
    return _FCD_MODEL


def compute_fcd(generated_smiles, reference_smiles, device=None):
    """Frechet ChemNet Distance between a generated set and a reference set."""
    import fcd
    if len(generated_smiles) == 0 or len(reference_smiles) == 0:
        return float("nan")
    model = _get_fcd_model()
    print(f"[fcd] {len(generated_smiles)} generated vs "
          f"{len(reference_smiles)} reference ...", flush=True)
    value = fcd.get_fcd(list(generated_smiles), list(reference_smiles),
                        model=model, device=device)
    print(f"[fcd] done: {value:.4f}", flush=True)
    return value


def internal_diversity(smiles_list, radius=2, n_bits=2048, max_mols=2000):
    """1 - mean pairwise Tanimoto over Morgan fingerprints."""
    mols = [Chem.MolFromSmiles(s) for s in list(smiles_list)[:max_mols]]
    mols = [m for m in mols if m is not None]
    if len(mols) < 2:
        return float("nan")
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits)
           for m in mols]
    sims = []
    for i in range(len(fps) - 1):
        sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]))
    if not sims:
        return float("nan")
    return 1.0 - (sum(sims) / len(sims))


def canonicalize_generated(raw_smiles_list):
    valid = []
    for smi in raw_smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            valid.append(Chem.MolToSmiles(mol))
        except Exception:
            continue
    return valid


def validity_uniqueness(raw_smiles_list):
    valid = canonicalize_generated(raw_smiles_list)
    n_total = len(raw_smiles_list)
    n_valid = len(valid)
    unique = list(dict.fromkeys(valid))
    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "validity": n_valid / n_total if n_total else 0.0,
        "uniqueness": len(unique) / n_valid if n_valid else 0.0,
    }, unique


def novelty(unique_valid_smiles, reference_smiles):
    if not unique_valid_smiles:
        return float("nan")
    ref = set(canonicalize_generated(reference_smiles))
    return sum(1 for s in unique_valid_smiles if s not in ref) / len(unique_valid_smiles)


def condition_following(predictions, target_conditions, prop_range,
                        names=("hof", "density")):
    """Error between what was asked for and what the surrogate says was made.

    `predictions[i]` and `target_conditions[i]` are both length-len(names)
    and refer to the same generation. A prediction entry may be None or NaN
    (molecule failed to parse, surrogate declined); that column is skipped
    for that row alone rather than discarding the row, so one bad property
    does not cost the other one its sample.

    Rows are expected PRE-deduplication and paired with the condition that
    asked for them. Deduplicating first breaks the pairing and silently drops
    repeated outputs, which is exactly where a collapsed conditional model
    looks best.
    """
    names = list(names)
    preds, targets = [], []
    for p, c in zip(predictions, target_conditions):
        if p is None:
            continue
        row = [np.nan if v is None else float(v) for v in np.atleast_1d(p)]
        if len(row) != len(names):
            continue
        if all(np.isnan(v) for v in row):
            # RDKit rejected the molecule outright, so there is nothing to
            # compare on any property. Dropping it here keeps `n_scored` the
            # count of molecules that contributed something, rather than the
            # generation count with invalid rows hidden inside it.
            continue
        preds.append(row)
        targets.append([float(v) for v in c])

    if not preds:
        return {"n_scored": 0}

    preds = np.array(preds, dtype=np.float64)
    targets = np.array(targets, dtype=np.float64)
    prop_range = np.asarray(prop_range, dtype=np.float64)
    err = preds - targets
    scored = (~np.isnan(err)).sum(axis=0)

    with warnings.catch_warnings():  # an all-failed column is NaN, not a crash
        warnings.simplefilter("ignore", RuntimeWarning)
        mae = np.nanmean(np.abs(err), axis=0)
        rmse = np.sqrt(np.nanmean(err ** 2, axis=0))
        bias = np.nanmean(err, axis=0)

    out = {"n_scored": len(preds)}
    for i, nm in enumerate(names):
        out[f"nmae_{nm}"] = float(mae[i] / prop_range[i])
        out[f"nrmse_{nm}"] = float(rmse[i] / prop_range[i])
        out[f"mae_{nm}"] = float(mae[i])
        out[f"rmse_{nm}"] = float(rmse[i])
        out[f"bias_{nm}"] = float(bias[i])
        ok = ~np.isnan(err[:, i])
        # Correlation between requested and achieved. The honest read of
        # condition-following: a model that ignores the condition and emits
        # the pool mean can still post a respectable MAE, but not an r.
        if ok.sum() >= 2 and np.std(targets[ok, i]) > 0 and np.std(preds[ok, i]) > 0:
            out[f"r_{nm}"] = float(np.corrcoef(targets[ok, i], preds[ok, i])[0, 1])
        else:
            out[f"r_{nm}"] = float("nan")
        if scored[i] != len(preds):
            out[f"n_scored_{nm}"] = int(scored[i])

    out["nmae_mean"] = float(np.nanmean([out[f"nmae_{n}"] for n in names]))
    out["nrmse_mean"] = float(np.nanmean([out[f"nrmse_{n}"] for n in names]))
    return out
