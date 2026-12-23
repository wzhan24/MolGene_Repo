# MolGene: molecule generation at a target heat of formation and density

Ask for a molecule with a given **heat of formation** and **crystal density**,
get SMILES back.

```
$ python sample.py --ckpt ckpt/hof_density_xattn_m1_lora.pt \
      --hof 400 --density 1.9 --n 20 --surrogate ckpt/surrogate_h32.pt

requested hof    400.0  density 1.900   18/20 valid   achieved hof 402.0  density 1.813
    O=[N+]([O-])c1n[nH]cc1-c1nc(-c2[nH]nc([N+](=O)[O-])c2[N+](=O)[O-])no1
    Cc1nc([N+](=O)[O-])n(-c2[nH]nc3c2C(=N[N+](=O)[O-])C(=O)N3[N+](=O)[O-])n1
    Nc1[nH]nnc1[N+](=O)[O-]
    ...
```

The model is a SMILES transformer pretrained on GuacaMol and finetuned on
SemDB energetic-materials records. Two versions exist; **use the LoRA one** —
it follows the requested conditions better (see [Results](#results)).

---

# Generating molecules

## 1. Install

```bash
git clone https://github.com/wzhan24/MolGene_Repo.git
cd MolGene_Repo
pip install -r requirements.txt
```

Python 3.11. A GPU is optional — generation runs fine on CPU, which is the
default for `sample.py`.

## 2. Get the model

The trained models are too large for a git repository, so they are attached to
the [v1.0 release](https://github.com/wzhan24/MolGene_Repo/releases/tag/v1.0)
instead. A GitHub release is just a page hanging off this repo with files
attached to it; `git clone` does **not** bring them down, so you fetch them
separately, once.

Download the LoRA model into `ckpt/`:

```bash
curl -L -o ckpt/hof_density_xattn_m1_lora.pt \
  https://github.com/wzhan24/MolGene_Repo/releases/download/v1.0/hof_density_xattn_m1_lora.pt
```

or with `wget`:

```bash
wget -O ckpt/hof_density_xattn_m1_lora.pt \
  https://github.com/wzhan24/MolGene_Repo/releases/download/v1.0/hof_density_xattn_m1_lora.pt
```

or in a browser: open the
[release page](https://github.com/wzhan24/MolGene_Repo/releases/tag/v1.0),
expand **Assets** at the bottom, click the file, and move it into `ckpt/`.

That one file (77 MB) is all you need to generate. The evaluation surrogate is
already in the repo at `ckpt/surrogate_h32.pt` — it is small enough to commit,
so there is nothing else to download.

<details>
<summary>The other files on the release page, and when you would want them</summary>

| file | size | when you need it |
|---|---|---|
| `hof_density_xattn_m1_lora.pt` | 77 MB | **generating molecules** — this one |
| `hof_density_xattn_m1_full.pt` | 76 MB | only to reproduce the `full` row of the results table |
| `backbone_plain.pt` | 51 MB | only to re-run the finetuning yourself |

Verify a download with `md5sum` (`certutil -hashfile <file> MD5` on Windows):

```
3eb326b11ecdcbc19e9d40598b36668e  backbone_plain.pt
9124ad8429b36e2f29a21568385ada55  hof_density_xattn_m1_full.pt
fb31978160b51e0e02300e53f94f795c  hof_density_xattn_m1_lora.pt
81b96f76c9dbc09a52a729f1d408fc08  surrogate_h32.pt
```

</details>

## 3. Generate

```bash
python sample.py --ckpt ckpt/hof_density_xattn_m1_lora.pt \
    --hof 400 --density 1.9 --n 20 --surrogate ckpt/surrogate_h32.pt
```

- `--hof` — heat of formation, kJ/mol
- `--density` — crystal density, g/cm^3
- `--n` — how many molecules per requested condition
- `--surrogate` — optional but **recommended**: predicts the properties of
  what actually came out, so you can see whether the request was honoured
  rather than assuming it
- `--out_csv mols.csv` — write every molecule with its requested and predicted
  properties
- `--device cuda:0` — use a GPU if you have one
- `--seed 1` — different random draw; the same seed gives the same molecules

No dataset is needed. The checkpoint carries its own vocabulary and condition
normalizer.

### Sweeping a range

Each axis takes either one value or `lo,hi,count`, and the cartesian product is
requested. Five HOF values crossed with four densities, 50 molecules each:

```bash
python sample.py --ckpt ckpt/hof_density_xattn_m1_lora.pt \
    --grid 200,600,5 1.5,2.0,4 --n 50 \
    --surrogate ckpt/surrogate_h32.pt --out_csv grid.csv
```

## 4. What to expect

**Stay inside the training range.** `sample.py` prints it on startup:

```
trained condition range: hof -604...1422 kJ/mol, density 1.32...2.26 g/cm^3
```

That is mean ± 2 standard deviations of the finetuning data. Ask for something
far outside it and the model will still return molecules, but it has no way to
signal that it cannot comply — it will quietly give you something closer to
what it knows. The `achieved` figures are how you catch that.

**Roughly 9 in 10 generations are chemically valid.** `sample.py` prints only
the valid ones and reports the count (`12/12 valid`). Ask for more than you
need.

**Expect a modest undershoot.** Asking for HOF 400 / density 1.9 typically
yields around 330 / 1.81 on average. The model pulls toward the bulk of its
training distribution. Correlation between requested and achieved is 0.86 for
density and 0.72 for HOF, so the conditions genuinely steer generation — they
do not pin it exactly.

**The `achieved` numbers come from a surrogate, not a measurement.** It is a
small GNN with held-out error of 0.059 g/cm^3 on density and 157 kJ/mol on
HOF. Density predictions are reliable; **HOF predictions are rough**, and a
difference of a hundred or two kJ/mol between requested and achieved is within
the surrogate's own noise. Anything promising needs a real calculation or an
experiment.

---

# How it works

```
condition c = (HOF kJ/mol, density g/cm^3)
      |
      |  one key/value slot, cross-attended by every block  (xattn_m1)
      v
GuacaMol-pretrained SMILES transformer  ->  SMILES
      |
      v
GNN surrogate  ->  predicted (HOF, density)  ->  how close to what was asked
```

The backbone is not retrained. It is loaded as-is, and only the conditioning
mechanism — plus, in the `full` arm, the backbone weights alongside it — is
trained.

---

# Reproducing the experiment

Everything below this line is about rebuilding the models rather than using
them. It needs `backbone_plain.pt` from the release and the SemDB dataset file.

> **The dataset is not distributed with this repository**, and neither is
> anything derived from it that would amount to an extract: molecule lists,
> molecule-plus-label rows, the frozen evaluation conditions, or the
> per-molecule scored outputs. All of those are regenerated on first run by
> whoever holds the dataset. Point `--data` at your copy of
> `semdb_standard_smiles_2991.jsonl`, or edit `SEMDB_JSONL` in
> `mg/semdb_data.py`. Generating molecules (above) needs none of this.

```bash
curl -L -o ckpt/backbone_plain.pt \
  https://github.com/wzhan24/MolGene_Repo/releases/download/v1.0/backbone_plain.pt

./run.sh                 # surrogate, both arms, scoring, table
DEVICE=cuda:0 ./run.sh   # pick the GPU
ARMS=lora ./run.sh       # just the LoRA arm
N_GENERATE=2000 ./run.sh # generations per arm (default 10000)
```

Each stage skips work already on disk, so a failed stage retries without
redoing the ones before it. Roughly 4 minutes end to end on one H200 at
`N_GENERATE=2000`.

Run the pieces individually if you prefer:

```bash
python train_surrogate.py --device cuda:1 --out_dir ckpt
python finetune.py --backbone_adapt lora --device cuda:1 \
    --out_json results/hof_density_xattn_m1_lora.json \
    --out_ckpt ckpt/hof_density_xattn_m1_lora.pt
python score_surrogate.py --results_json results/hof_density_xattn_m1_lora.json
python collate.py --results_dir results
```

### Requirements

Python 3.11, CUDA 12.1, `torch==2.4.1`, `torch-geometric==2.8.0`,
`rdkit==2026.3.3`, `scikit-learn`, `fcd`. See `requirements.txt`.

The only hard-coded absolute path is the SemDB file in `mg/semdb_data.py`
(`SEMDB_JSONL`); override it with `--data`. A GPU is not required — the
surrogate is small enough for CPU, and the generator will run there slowly.

---

## The data

SemDB energetic-materials records, `semdb_standard_smiles_2991.jsonl`.
Conditioning uses the dataset's own HOF and density labels; a molecule missing
either is dropped.

```
2991 records, stereochemistry stripped
  -    0  unparseable
  -   46  duplicate canonical SMILES
  -   44  present in the GuacaMol training set
  -   13  out of vocabulary
  -  111  missing an HOF or density label
  = 2777 molecules
```

split 1500 finetune / 200 holdout / 1077 reference (`--n_finetune`,
`--n_holdout`, `--n_reference`).

**Stereochemistry is stripped.** The backbone was pretrained on stereo-free
GuacaMol SMILES and its vocabulary contains no stereo tokens at all — not
`/`, not `\`, not `[C@H]`. Canonicalizing with stereo intact puts 506 of 2991
molecules out of vocabulary, 493 of them for the annotation alone: good
energetic materials whose only problem is notation the model cannot represent.
Stripping recovers them, at the cost of 46 stereoisomer pairs collapsing onto
one SMILES (the first record's labels win). Pass `--keep_stereo` to see the
other behaviour. The 13 that remain out of vocabulary are genuinely
unrepresentable.

**Multi-entry labels.** Both properties can appear several times per record
(polymorphs, repeat measurements, differing temperatures); 164 records carry
several density entries and four of those self-contradict by more than
0.2 g/cm^3. The first entry is taken, matching how HOF was handled in the
earlier work. `--density_max_spread` drops rows whose own entries disagree by
more than a threshold, if you would rather exclude them than average over
them.

**The GuacaMol filter needs GuacaMol.** It removes molecules the backbone was
already pretrained on — 44 of 2991. Pass
`--guacamol_train /path/to/guacamol_v1_train.smiles`. Run without it and the
filter is skipped, with a warning; the 44 extra molecules inflate novelty
slightly. `scripts/make_exclude.py` precomputes the overlap into
`data/guacamol_train_excluded.smi` so the 61 MB file is needed only once —
but that list is a set of dataset members, so it is gitignored and must stay
local.

---

## The two arms

Both train the `xattn_m1` conditioning mechanism — the condition vector
becomes one key/value slot that every pretrained block cross-attends to,
inserted as a third sublayer between self-attention and the feed-forward. With
a single slot the attention distribution is uniform over identical keys
whatever the query, so the sublayer reduces to a per-layer additive shift.
That is the mechanism the cMolGPT baseline implements, and it was chosen here
rather than compared: an earlier five-mechanism comparison settled it.

| arm | what trains | trainable |
|---|---|---|
| `lora` | conditioning + rank-8 LoRA adapters on every attention and FFN weight; backbone frozen | ~6.92M |
| `full` | conditioning + all pretrained backbone weights | ~19.6M |

**Both arms start from exactly the pretrained function.** The
cross-attention's output projection and LoRA's `B` factor are both
zero-initialized, so neither contributes anything at step 0. The
`holdout NLL/token before finetuning` line is therefore identical across arms
(1.0813 at the default split) and equals the backbone's own value, which makes
the two arms' best-NLL figures comparable — they adapt the same starting
function.

Learning rates follow one rule rather than per-arm tuning: pretrained weights
take 3e-5, parameters starting from zero take 3e-4. In the LoRA arm the
backbone is frozen, so only the second applies.

---

## The surrogate, and how far to trust it

`train_surrogate.py` trains the evaluation oracle: a GINEConv GNN over
molecular graphs (5 node features, 3 edge features, two conv layers, mean
pooling with graph size appended, a 3-layer MLP head) predicting both targets
jointly. 8,306 parameters, trained on 2,829 molecules.

Held-out performance, 425 molecules:

| target | MAE | RMSE | median AE | Pearson r | target std |
|---|---|---|---|---|---|
| HOF (kJ/mol) | 156.66 | 241.20 | 105.73 | 0.889 | 507.68 |
| density (g/cm^3) | 0.0588 | 0.0902 | 0.0390 | 0.940 | 0.2583 |

**These are a floor under every condition-following number this repo
reports.** Read them first.

- **Density is well predicted.** r = 0.94, median error 0.039 g/cm^3 against a
  0.258 spread. The density column of the results table is mostly about the
  generator.
- **HOF is not.** The error is ~31% of a standard deviation. A generated
  molecule's measured HOF error is substantially the surrogate's own error,
  and from one side of the comparison the two cannot be separated. Treat the
  HOF column as an upper bound on the generator's error, not a measurement of
  it.

**The surrogate and the generator are trained on the same label source.** Both
draw HOF and density from SemDB, and their splits are drawn independently —
so some molecules in the surrogate's training set are also in the generator's
finetuning set. A generation that closely resembles a finetuning molecule is
therefore scored by a model that may have seen it. The split is saved to
`train_surrogate.py --dump_smiles` if you want to quantify the overlap — that
output is dataset content, so keep it local.

The predicted-vs-true scatter is in `ckpt/surrogate_h32_test_preds.csv` (the
four property columns, without the molecules) and the full training history in
`ckpt/surrogate_h32_metrics.json`.

---

# Results

Seed 0, 2000 generations per arm, scored by `surrogate_h32.pt`. Reproduce with
`DEVICE=cuda:0 N_GENERATE=2000 ./run.sh`; ~4 minutes end to end on one H200.

Both arms report `ep0 NLL = 1.160299`, identical to the backbone's own value
on this holdout — the zero-initialization check, confirming neither arm
perturbs the pretrained function before training starts.

| arm | trained | best NLL | best ep | validity | uniq | novelty | int. div | FCD |
|---|---|---|---|---|---|---|---|---|
| `full` | 19.62M | **0.4232** | 15 | **0.911** | **0.951** | 0.980 | **0.877** | **1.720** |
| `lora` | 6.92M | 0.4240 | 29 | 0.893 | 0.941 | 0.980 | 0.873 | 1.756 |

Condition following, on 1785 (`lora`) and 1822 (`full`) scored generations:

| arm | MAE hof | NMAE hof | bias hof | **r hof** | MAE density | NMAE density | bias density | **r density** |
|---|---|---|---|---|---|---|---|---|
| `full` | 288.4 | 0.0518 | −0.15 | 0.678 | 0.1096 | 0.0359 | −0.0062 | 0.792 |
| `lora` | **268.0** | **0.0482** | +14.35 | **0.719** | **0.0971** | **0.0318** | +0.0114 | **0.857** |

### Reading these

**The two arms land in the same place on likelihood** — 0.4232 against 0.4240
is a 0.2% gap, reached at different epochs, and nothing here separates them.
LoRA gets there with 35% of the trainable parameters.

**`full` is marginally better at looking like the data**; `lora` is clearly
better at doing what it was told. Validity, uniqueness and FCD favour `full`
by small margins. Every condition-following column favours `lora`, and the
correlations are the ones to look at: r = 0.86 on density against 0.79. This
reproduces the pattern the earlier four-property run showed, where LoRA was
also the better conditioner.

**Density conditioning works.** r = 0.86 between requested and achieved, bias
+0.011 g/cm^3 — essentially unbiased. MAE 0.097 against a surrogate that is
itself wrong by 0.059 on held-out data, so the generator's own contribution is
real but modest, and this column is a genuine measurement.

**The HOF column is mostly the surrogate.** MAE 268 kJ/mol against a surrogate
whose own held-out MAE is 157. Subtracting in quadrature is not valid here —
the errors are not independent, since both models were fit to the same labels
— but the comparison is the point: a large share of that 268 is the
measuring instrument, not the thing measured. Read `r_hof = 0.72` as the real
signal (the model does follow the HOF condition) and the MAE as an upper
bound.

**About 10% of generations are invalid** and are excluded from scoring
(`scored 1785 of 2000`). Validity is reported separately and is not hidden
inside the error columns.

`collate.py` writes `results/table.csv` and prints the same table as Markdown.
`score_surrogate.py` also writes per-molecule requested/predicted/error rows to
`results/*_scored.csv`; those carry the real property pairs the conditions were
drawn from, so they are gitignored rather than published. Columns:

- `nll_source` / `nll_best` — holdout NLL per token before and after
  finetuning. Equal `nll_source` across arms is the zero-init check.
- `validity`, `uniqueness`, `novelty`, `internal_diversity`, `fcd` —
  distribution metrics on the unique-valid canonical set, computed exactly as
  in the MolGene_v1 tables so the columns mean the same thing.
- `mae_*`, `nmae_*`, `bias_*`, `r_*` — condition following. NMAE divides by
  the pool's range, because HOF and density differ by four orders of
  magnitude. `r_*` is the correlation between requested and achieved, and it
  is the column worth reading: a model that ignores the condition and emits
  the pool mean posts a respectable MAE but no correlation.

Condition-following is computed **before** deduplication, on the raw
generation list, because it needs generation *i* paired with the condition
that asked for it. Deduplicating first breaks the pairing and silently drops
repeated outputs, which is where a collapsed conditional model looks best.

Evaluation conditions are drawn once from the reference split's own
(HOF, density) pairs and frozen to `data/cond_sets/`, so every run is asked
for the same molecules. Drawing the two properties independently would ask for
combinations no energetic material exhibits — high density at low heat of
formation — and score the model on a regime it was never fit for. The file
carries a digest of the reference set; a changed pool raises rather than
silently re-drawing.

---

# Using a checkpoint from your own code

A finetuned checkpoint carries its `model_cfg`, vocabulary, condition
normalizer, LoRA settings and the exact finetune / holdout / reference SMILES,
so it can be loaded and sampled from without rebuilding the pool. Use
`sample.py`, or `mg.common.load_finetuned` directly:

```python
from mg.common import load_finetuned, sample_cond
model, vocab, tokenizer, normalizer, ck = load_finetuned(
    "ckpt/hof_density_xattn_m1_lora.pt", device="cpu")
```

The LoRA settings are in there for a reason: a LoRA state_dict holds
`parametrizations.weight.0.{A,B}` entries that exist only after `inject_lora`
has registered the parametrizations, with shapes that depend on `r`. The
adapters must therefore be injected before `load_state_dict`, at the same
settings the run used. `load_finetuned` does this; loading such a checkpoint
by hand with a plain `load_state_dict` will fail.

---

# Layout

```
sample.py              generate at a requested (HOF, density) from a finished model
finetune.py            conditional finetune; writes the model and the generations
score_surrogate.py     surrogate -> condition-following; merges into the results JSON
train_surrogate.py     trains the evaluation surrogate
collate.py             runs -> one table
run.sh                 all of the above, resumable
scripts/make_exclude.py  precomputes the GuacaMol overlap (local only)
mg/
  semdb_data.py        pool, filters, splits, frozen condition set
  surrogate.py         GNN definition, featurizer, load-and-predict
  xattn.py             the xattn_m1 conditioning arm
  common.py            splits, normalizer fitting, conditional NLL and sampling
  metrics.py           validity/uniqueness/novelty/diversity/FCD, condition following
  model.py             the pretrained transformer
  lora.py              LoRA as weight parametrizations
  vocabulary.py        SMILES tokenizer and token<->id map
  data.py, generate.py, normalizer.py, progress.py
```

### Provenance

Vendored from `MolGene_v1` so this repository runs standalone after a clone.

- **Verbatim:** `model.py`, `vocabulary.py`, `lora.py`, `progress.py`. Diff
  them against `MolGene_v1/1106/`, `MolGene_v1/ours/` and
  `MolGene_v1/comparison/unconditional/` to confirm.
- **Trimmed:** `data.py`, `generate.py`, `xattn.py` (one of five mechanisms),
  `common.py`, `normalizer.py` (RDKit descriptors dropped), `metrics.py`
  (distribution metrics unchanged, `condition_following` rewritten to take
  predictions from outside instead of computing RDKit descriptors itself).
- **Rewritten:** `semdb_data.py`, `finetune.py`, `score_surrogate.py`.

Vendoring means these will drift from the MolGene_v1 originals. They are a
snapshot, not a dependency.

### Why conditioning changed from four properties to two

The earlier work conditioned on `(LogP, TPSA, MW, HOF)` — three RDKit
descriptors plus one label. This conditions on `(HOF, density)`: two
properties that both require a label or a prediction, and neither of which
RDKit can recompute. That is the point. The RDKit trio is free to measure and
easy to hit; these two are the properties an energetic-materials application
actually cares about, and hitting them is the harder task. Results here are
not comparable to the four-property table — different condition space, so the
NLL values are not on the same scale.
