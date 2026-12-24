#!/usr/bin/env bash
# Whole HER2 pipeline on a GPU server: build, check, prepare patches (once), train.
#
#   ./scripts/ml_pipeline.sh                     # defaults
#   EPOCHS=30 BATCH_SIZE=32 ./scripts/ml_pipeline.sh
#   PREPARE_WORKERS=16 ./scripts/ml_pipeline.sh
#   REPREPARE=1 ./scripts/ml_pipeline.sh          # cut patches again
#
# Extra arguments are passed to `ml train`, e.g. --run-name her2-baseline.
set -euo pipefail

cd "$(dirname "$0")/.."

export IHC_UID="${IHC_UID:-$(id -u)}"
export IHC_GID="${IHC_GID:-$(id -g)}"
# On the DGX the login shell already has the UUID of the user's card.
export IHC_GPU="${IHC_GPU:-${CUDA_VISIBLE_DEVICES:?set IHC_GPU to your GPU UUID, see nvidia-smi -L}}"
PREPARE_CONFIG="${PREPARE_CONFIG:-ml/configs/her2match.toml}"
TRAIN_CONFIG="${TRAIN_CONFIG:-ml/configs/train_her2.toml}"
PREPARE_WORKERS="${PREPARE_WORKERS:-8}"

mkdir -p data runs
compose() { docker compose -f compose.ml.yaml "$@"; }

echo "==> Building image"
compose build

echo "==> Checking GPU and dataset"
# Patches may not exist yet, which is only a warning; missing GPU or slides fail here.
compose run --rm ml check --prepare-config "$PREPARE_CONFIG" --train-config "$TRAIN_CONFIG"

if [[ ! -f data/her2match_patches/manifest.csv || "${REPREPARE:-0}" == "1" ]]; then
    echo "==> Preparing patches"
    compose run --rm ml prepare --config "$PREPARE_CONFIG" --workers "$PREPARE_WORKERS" --overwrite
else
    echo "==> Patches already in data/her2match_patches (REPREPARE=1 to redo)"
fi

echo "==> Training"
train_args=(--config "$TRAIN_CONFIG")
[[ -n "${EPOCHS:-}" ]] && train_args+=(--epochs "$EPOCHS")
[[ -n "${BATCH_SIZE:-}" ]] && train_args+=(--batch-size "$BATCH_SIZE")
compose run --rm ml train "${train_args[@]}" "$@"

echo "==> Done. Results are in runs/"
