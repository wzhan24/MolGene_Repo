#!/usr/bin/env bash
# Train the surrogate, then both conditioning arms, then score and collate.
#
# Each stage skips work it already did, so a failed stage can be retried
# without redoing the ones before it.
set -u
cd "$(dirname "$0")"

PY="${PY:-python}"
DEVICE="${DEVICE:-cuda:1}"
N_GENERATE="${N_GENERATE:-10000}"
SEED="${SEED:-0}"
SURROGATE="${SURROGATE:-ckpt/surrogate_h32.pt}"
BACKBONE="${BACKBONE:-ckpt/backbone_plain.pt}"
ARMS="${ARMS:-lora full}"
if [ "$SEED" = "0" ]; then OUT="${OUT:-results}"; else OUT="${OUT:-results_seed$SEED}"; fi
mkdir -p "$OUT" ckpt

echo "START $(date)  device=$DEVICE  seed=$SEED  n_generate=$N_GENERATE  out=$OUT"

if [ ! -f "$BACKBONE" ]; then
  echo "MISSING $BACKBONE -- see README (GitHub Release asset)" >&2
  exit 1
fi

# -- the evaluation oracle ------------------------------------------------
if [ -f "$SURROGATE" ]; then
  echo "SKIP surrogate (already trained: $SURROGATE)"
else
  echo "=============== surrogate  $(date) ==============="
  "$PY" train_surrogate.py --device "$DEVICE" --out_dir ckpt \
    || { echo "FAILED surrogate"; exit 1; }
fi

# -- the generator --------------------------------------------------------
for ADAPT in $ARMS; do
  TAG="hof_density_xattn_m1_${ADAPT}"
  if [ -f "$OUT/${TAG}.json" ]; then
    echo "SKIP $TAG (already trained)"
    continue
  fi
  echo "=============== $TAG  $(date) ==============="
  "$PY" finetune.py \
    --checkpoint "$BACKBONE" --backbone_adapt "$ADAPT" \
    --device "$DEVICE" --seed "$SEED" --n_generate "$N_GENERATE" \
    --out_json "$OUT/${TAG}.json" \
    --out_ckpt "ckpt/${TAG}.pt" \
    || echo "FAILED $TAG (train)"
done

# -- condition-following --------------------------------------------------
for ADAPT in $ARMS; do
  TAG="hof_density_xattn_m1_${ADAPT}"
  if [ ! -f "$OUT/${TAG}.json" ]; then
    echo "SKIP $TAG (no results to score)"
    continue
  fi
  if grep -q '"condition_following"' "$OUT/${TAG}.json" 2>/dev/null; then
    echo "SKIP $TAG (already scored)"
    continue
  fi
  echo "=============== $TAG scoring  $(date) ==============="
  "$PY" score_surrogate.py --results_json "$OUT/${TAG}.json" \
    --surrogate "$SURROGATE" || echo "FAILED $TAG (score)"
done

"$PY" collate.py --results_dir "$OUT" --csv "$OUT/table.csv"
echo "ALL RUNS COMPLETED $(date)"
