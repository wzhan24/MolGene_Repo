"""The SemDB pool, splits and frozen condition set for (HOF, density)
conditioning.

Rewritten from MolGene_v1/comparison/conditional/semdb/semdb_data.py, which
built a four-property pool (LogP, TPSA, MW, HOF). Three differences:

  1. Two properties, and NEITHER is an RDKit descriptor. The earlier pool
     computed three columns from the SMILES and read one from SemDB's labels;
     here both columns are labels. A molecule missing either is dropped, which
     is why the pool is smaller than an HOF-only pool would be.
  2. Density arrives with the same multi-entry problem HOF has -- polymorphs,
     repeat measurements, different temperatures. 164 SemDB records carry
     several density entries and four of those self-contradict by more than
     0.2 g/cm^3. The first entry is taken, matching how the earlier runs
     treated HOF, with `--density_max_spread` available to drop rows whose own
     entries disagree by more than a threshold.
  3. The GuacaMol-train filter needs the GuacaMol training SMILES, passed as
     `--guacamol_train`. It drops molecules the backbone was already
     pretrained on -- 44 of 2991. An earlier version shipped the overlap as a
     precomputed list to save a 61 MB download; that list is a set of SemDB
     members, i.e. dataset content, so it is no longer distributed.
     `scripts/make_exclude.py` regenerates it locally, and that output must
     stay out of version control.

Stereochemistry is stripped by default. The backbone was pretrained on
stereo-free GuacaMol SMILES and its vocabulary has no stereo tokens at all --
not `/`, not `\\`, not `[C@H]`. Canonicalizing with stereo intact puts 506 of
2991 molecules out of vocabulary, 493 of them for the annotation alone. Those
are good energetic materials whose only problem is carrying notation the model
cannot represent. Stripping costs 46 stereoisomer pairs collapsing onto one
SMILES, and the drop accounting below counts it.
"""
import hashlib
import json
import os
import pickle

import numpy as np
from rdkit import Chem, RDLogger

from .normalizer import CONDITION_NAMES, COND_DIM  # noqa: F401  (re-exported)
from .progress import progress

RDLogger.DisableLog("rdApp.*")

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.path.join(_ROOT, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
COND_SET_DIR = os.path.join(DATA_DIR, "cond_sets")
EXCLUDE_FILE = os.path.join(DATA_DIR, "guacamol_train_excluded.smi")

SEMDB_JSONL = ("/home/grads/wzhan24/2026projects/intern/dataset/"
               "semdb_standard_smiles_2991.jsonl")


def canonical(smi, strip_stereo=True):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=not strip_stereo)


def load_labels(path=SEMDB_JSONL, strip_stereo=True, density_max_spread=None):
    """{canonical_smiles: {"hof":, "density":, "hof_type":, "density_spread":}}
    for records carrying BOTH labels.

    Keyed by the same canonicalization the pool uses, so the keys line up.
    When stereo-stripping collapses two records onto one SMILES the first
    one's labels win and the second is discarded.
    """
    labels = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            smi = rec.get("CanonicalSMILES")
            if not smi:
                continue
            canon = canonical(smi, strip_stereo=strip_stereo)
            if canon is None or canon in labels:
                continue

            hof, hof_type = None, None
            for entry in (rec.get("HOF") or []):
                if entry.get("HOF") is not None:
                    hof, hof_type = float(entry["HOF"]), entry.get("Type")
                    break

            dens, spread = None, 0.0
            vals = [float(e["Den"]) for e in (rec.get("Density") or [])
                    if e.get("Den") is not None]
            if vals:
                dens, spread = vals[0], max(vals) - min(vals)

            if hof is None or dens is None:
                continue
            if density_max_spread is not None and spread > density_max_spread:
                continue
            labels[canon] = {"hof": hof, "density": dens,
                             "hof_type": hof_type, "density_spread": spread}
    return labels


def _excluded_smiles(guacamol_train=None, pool_candidates=None):
    """The GuacaMol-train overlap, from the shipped list or the real file.

    Returns (set_of_excluded, source_string). When the real file is supplied
    the overlap is recomputed and compared against the shipped list, so a
    disagreement is reported rather than hidden.
    """
    shipped = set()
    if os.path.exists(EXCLUDE_FILE):
        with open(EXCLUDE_FILE) as f:
            shipped = {ln.strip() for ln in f if ln.strip()
                       and not ln.startswith("#")}

    if guacamol_train is None:
        if not shipped:
            print("[semdb] WARNING: the GuacaMol-train filter is DISABLED -- "
                  "no --guacamol_train and no local "
                  f"{os.path.basename(EXCLUDE_FILE)}. This keeps ~44 "
                  "molecules the backbone was pretrained on, which inflates "
                  "novelty slightly. Pass --guacamol_train, or build the "
                  "list once with scripts/make_exclude.py (its output is "
                  "dataset content: keep it local).", flush=True)
        return shipped, (f"local list ({EXCLUDE_FILE})" if shipped
                         else "DISABLED (no list, no --guacamol_train)")

    with open(guacamol_train) as f:
        train = {canonical(ln.strip()) for ln in f if ln.strip()}
    train.discard(None)
    recomputed = {s for s in (pool_candidates or []) if s in train}

    if shipped and recomputed != shipped:
        print(f"[semdb] WARNING: GuacaMol overlap recomputed from "
              f"{guacamol_train} has {len(recomputed)} molecules, shipped list "
              f"has {len(shipped)}; using the recomputed set.", flush=True)
    return recomputed, f"recomputed from {guacamol_train}"


def build_pool(vocab, tokenizer, path=SEMDB_JSONL, strip_stereo=True,
               density_max_spread=None, guacamol_train=None, cache_tag="",
               rebuild=False):
    """[(canonical_smiles, [hof, density])], cached to disk.

    Prints the drop-by-drop accounting, because the gap between the file's
    2991 records and the pool's size is made entirely of these filters and
    should not have to be rediscovered from the table.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    tag = cache_tag or ("_nostereo" if strip_stereo else "_stereo")
    if density_max_spread is not None:
        tag += f"_spread{density_max_spread}"
    cache_path = os.path.join(CACHE_DIR, f"semdb2991_hof_density{tag}.pkl")

    if os.path.exists(cache_path) and not rebuild:
        with open(cache_path, "rb") as f:
            pool = pickle.load(f)
        print(f"[semdb] pool loaded from cache: {len(pool)} molecules "
              f"({cache_path})", flush=True)
        return pool

    with open(path, encoding="utf-8") as f:
        raw = [json.loads(line)["CanonicalSMILES"] for line in f if line.strip()]

    labels = load_labels(path, strip_stereo=strip_stereo,
                         density_max_spread=density_max_spread)

    # Canonicalize and dedup first, so the GuacaMol overlap is computed
    # against the same strings the filter will test.
    seen, candidates, n_unparseable, n_dup = set(), [], 0, 0
    for smi in progress(raw, desc="[semdb] canonicalize"):
        canon = canonical(smi, strip_stereo=strip_stereo)
        if canon is None:
            n_unparseable += 1
            continue
        if canon in seen:
            n_dup += 1
            continue
        seen.add(canon)
        candidates.append(canon)

    excluded, exclude_source = _excluded_smiles(guacamol_train, candidates)

    drops = {"unparseable": n_unparseable, "duplicate_canonical": n_dup,
             "in_guacamol_train": 0, "out_of_vocab": 0, "missing_label": 0}
    kept = []
    for canon in candidates:
        if canon in excluded:
            drops["in_guacamol_train"] += 1
            continue
        if not all(t in vocab for t in
                   tokenizer.tokenize(canon, with_begin_and_end=False)):
            drops["out_of_vocab"] += 1
            continue
        if canon not in labels:
            drops["missing_label"] += 1
            continue
        kept.append(canon)

    print(f"[semdb] {len(raw)} records, stereo "
          f"{'stripped' if strip_stereo else 'kept'}, "
          f"GuacaMol filter from {exclude_source}:", flush=True)
    for name, n in drops.items():
        print(f"  -{n:5d}  {name}", flush=True)
    print(f"  = {len(kept)} molecules with both HOF and density", flush=True)

    pool = [(smi, [labels[smi]["hof"], labels[smi]["density"]]) for smi in kept]
    with open(cache_path, "wb") as f:
        pickle.dump(pool, f)
    print(f"[semdb] pool cached to {cache_path}", flush=True)
    return pool


def frozen_conditions(reference_rows, n, seed=0, cond_dir=None, tag="semdb"):
    """The evaluation conditions, created once and reused by every run.

    Drawn with replacement from the reference split's own (hof, density)
    pairs, so the requested conditions are exactly as usual or unusual as real
    molecules from the target domain. Drawing the two properties independently
    would ask for combinations no energetic material exhibits -- high density
    at low heat of formation, say -- and score the model on a regime it was
    never fit for.

    Written to disk on first call and read back verbatim afterwards, with a
    digest of the reference properties it came from. If a later run presents a
    different reference set under the same name, that raises instead of
    silently re-drawing: two runs are only comparable if they were asked for
    the same molecules, and a silent re-draw would unpair them without
    changing any filename.
    """
    cond_dir = cond_dir or COND_SET_DIR
    path = os.path.join(cond_dir, f"{tag}_seed{seed}_n{n}.json")
    raw = np.array([p for _, p in reference_rows], dtype=np.float64)
    digest = hashlib.sha1(np.ascontiguousarray(raw).tobytes()).hexdigest()[:16]

    if os.path.exists(path):
        with open(path) as f:
            rec = json.load(f)
        if rec.get("reference_digest") != digest:
            raise RuntimeError(
                f"{path} was drawn from a different reference set "
                f"(digest {rec.get('reference_digest')} != {digest}). Delete "
                f"it deliberately if the pool really changed; do not let the "
                f"runs be scored on different conditions.")
        print(f"[cond] reusing frozen condition set {path}", flush=True)
        return np.array(rec["conditions"], dtype=np.float64)

    idx = np.random.default_rng(seed + 1).integers(0, len(raw), size=n)
    cond = raw[idx]
    os.makedirs(cond_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"dataset": tag, "seed": seed, "n": int(n),
                   "property_names": list(CONDITION_NAMES),
                   "reference_digest": digest, "n_reference": len(raw),
                   "conditions": cond.tolist()}, f)
    print(f"[cond] froze {n} evaluation conditions -> {path}", flush=True)
    return cond
