#!/usr/bin/env bash
# HER2 slide-level model on two labs (ADEL + TUM-HER2-TwoScans): patches, features, cross-validation.
#   IHC_GPU=<uuid> nohup setsid scripts/her2_labs.sh > runs/her2-labs/log 2>&1 &
# Needs tum/ from scripts/fetch_hf.py and the encoders in models/. Steps with a result are skipped.
# The test slides are scored afterwards, once, by `python -m ml mil-labs pick`.
set -euo pipefail
cd "$(dirname "$0")/../backend"
export CUDA_VISIBLE_DEVICES="${IHC_GPU:?set IHC_GPU to the GPU uuid}" OMP_NUM_THREADS=8
PY="../.venv/bin/python -u"
OUT=../runs/her2-labs
ENCODERS="phikon pathryoshka-b phikon-v2 midnight virchow2"
[[ -f ../data/tum_at2_patches/manifest.csv ]] || $PY -m ml prepare-tum --source ../tum --out ../data/tum --workers 32
for e in $ENCODERS; do
  for d in her2match adel tum_gt450 tum_at2; do
    [[ -f "../data/${d}_patches/features/$e.npz" ]] ||
      $PY -m ml mil features --patches "../data/${d}_patches" --encoder "$e" \
        --weights "../models/$e/model.safetensors" --num-workers 16
  done
done
for e in $ENCODERS; do
  [[ -f "$OUT/$e-both/variant.json" ]] || {
    rm -rf "${OUT:?}/$e-adel" "${OUT:?}/$e-both"
    $PY -m ml mil-labs fit --encoder "$e" --adel ../data/adel_patches --tum ../data/tum --out "$OUT"
  }
done
echo LABS DONE
