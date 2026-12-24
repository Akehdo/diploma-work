#!/usr/bin/env bash
# Tumour / non-tumour model on a GPU server: build, cut the annotated regions
# from backend/ml/annotations/tumor.json into patches, train.
#
#   ./scripts/tumor_pipeline.sh
#   VERIFIED_ONLY=1 ./scripts/tumor_pipeline.sh     # skip draft (unreviewed) regions
#   EPOCHS=30 BATCH_SIZE=64 ./scripts/tumor_pipeline.sh --run-name tumor-baseline
#
# Patches are cut again on every run, because the annotations change.
set -euo pipefail

cd "$(dirname "$0")/.."

export IHC_UID="${IHC_UID:-$(id -u)}"
export IHC_GID="${IHC_GID:-$(id -g)}"
# On the DGX the login shell already has the UUID of the user's card.
export IHC_GPU="${IHC_GPU:-${CUDA_VISIBLE_DEVICES:?set IHC_GPU to your GPU UUID, see nvidia-smi -L}}"
PREPARE_CONFIG="${PREPARE_CONFIG:-ml/configs/tumor.toml}"
TRAIN_CONFIG="${TRAIN_CONFIG:-ml/configs/train_tumor.toml}"

mkdir -p data runs
compose() { docker compose -f compose.ml.yaml "$@"; }

echo "==> Building image"
compose build

echo "==> Checking GPU"
compose run --rm ml check --train-config "$TRAIN_CONFIG" || echo "(dataset checks above are for HER2 and can be ignored)"

echo "==> Cutting annotated regions into patches"
prepare_args=(--config "$PREPARE_CONFIG" --overwrite)
[[ "${VERIFIED_ONLY:-0}" == "1" ]] && prepare_args+=(--verified-only)
compose run --rm ml prepare-annotations "${prepare_args[@]}"

echo "==> Training"
train_args=(--config "$TRAIN_CONFIG")
[[ -n "${EPOCHS:-}" ]] && train_args+=(--epochs "$EPOCHS")
[[ -n "${BATCH_SIZE:-}" ]] && train_args+=(--batch-size "$BATCH_SIZE")
compose run --rm ml train "${train_args[@]}" "$@"

echo "==> Done. Results are in runs/ (tumor-*)"
