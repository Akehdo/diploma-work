#!/usr/bin/env bash
# HER2 slide-level model: extract features with stronger encoders, cross-validate variants, pick one.
#   IHC_GPU=<uuid> nohup setsid scripts/her2_search.sh > runs/her2-search-1.log 2>&1 &
# Every step is skipped when its result exists, so the script can be started again after a failure.
set -euo pipefail
cd "$(dirname "$0")/../backend"
export CUDA_VISIBLE_DEVICES="${IHC_GPU:?set IHC_GPU to the GPU uuid}" OMP_NUM_THREADS=8
PY=../.venv/bin/python
OUT=../runs/her2-search-1
mkdir -p "$OUT"

fetch() { # name, repository, revision, sha256 from the Hugging Face API
  local f="../models/$1/model.safetensors"
  if [[ ! -f "$f" ]]; then
    mkdir -p "../models/$1"
    curl -sfL --retry 5 -C - -o "$f.part" "https://huggingface.co/$2/resolve/$3/model.safetensors"
    echo "$4  $f.part" | sha256sum -c - && mv "$f.part" "$f"
  fi
}
features() { # encoder, batch size
  for d in adel nabi her2match; do
    [[ -f "../data/${d}_patches/features/$1.npz" ]] ||
      $PY -m ml mil features --patches "../data/${d}_patches" --encoder "$1" \
        --weights "../models/$1/model.safetensors" --batch-size "$2" --num-workers 12
  done
}
variant() { # name, options
  local name="$1"; shift
  [[ -f "$OUT/$name/variant.json" ]] || { rm -rf "${OUT:?}/$name"; $PY -m ml mil-search fit --name "$name" --out "$OUT" "$@"; }
}
grid() { # name, features
  local name="$1"; shift
  variant "$name" --features "$@"
  variant "$name-small" --features "$@" --small 0.5
  variant "$name-ord" --features "$@" --ordinal 2
  variant "$name-small-ord" --features "$@" --small 0.5 --ordinal 2
}

echo "$(date +%T) downloads"
fetch phikon-v2 owkin/phikon-v2 2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd 261ae680fa699b3b951597fd57aa19c02ef735805acb104b93af69b36d928569 &
fetch midnight kaiko-ai/midnight adc6b15679c981cce6f9b018bbad09d16eeeda9f 52c14f20386ca17c2af8a7bf32c31c352668a8fbf6aefc88d86be6eaa0c72ca1 &
wait -n; wait -n
echo "$(date +%T) features"
features phikon-v2 256
features midnight 256
echo "$(date +%T) variants"
grid phikon phikon > "$OUT/log_phikon.txt" 2>&1 & a=$!
grid phikon-v2 phikon-v2 > "$OUT/log_phikon-v2.txt" 2>&1 & b=$!
grid midnight midnight > "$OUT/log_midnight.txt" 2>&1 & c=$!
wait $a; wait $b; wait $c
(variant phikon-aug4 --features phikon-aug4
 variant phikon-aug4-small --features phikon-aug4 --small 0.5
 variant phikon-aug4-small-ord --features phikon-aug4 --small 0.5 --ordinal 2) > "$OUT/log_aug4.txt" 2>&1 & a=$!
(variant dab-small --features phikon-dab --small 0.5
 variant phikon-dab-small --features phikon phikon-dab --small 0.5
 variant phikon-dab-small-ord --features phikon phikon-dab --small 0.5 --ordinal 2) > "$OUT/log_dab.txt" 2>&1 & b=$!
(variant phikon-v2-join-small --features phikon phikon-v2 --small 0.5
 variant phikon-midnight-join-small --features phikon midnight --small 0.5
 variant all-join-small --features phikon phikon-v2 midnight --small 0.5) > "$OUT/log_join.txt" 2>&1 & c=$!
wait $a; wait $b; wait $c
echo "$(date +%T) done"
