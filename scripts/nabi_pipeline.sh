#!/usr/bin/env bash
# HER2 model on HER2-IHC-40x (Nabi et al.), then an external test on HER2match.
#
#   RUN_NAME=her2-nabi-1 ./scripts/nabi_pipeline.sh
#   EPOCHS=30 BATCH_SIZE=128 ./scripts/nabi_pipeline.sh
#   REPREPARE=1 ./scripts/nabi_pipeline.sh        # prepare the patches again
#
# Needs nabi/her2-ihc-40x-wsi.zip (or IHC_NABI_DIR). The external test needs
# IHC_slides/ (or IHC_SLIDES_DIR) and is skipped without it.
# RUNTIME=venv runs without Docker, in .venv (see scripts/server.sh setup).
# Extra arguments are passed to `ml train`; name the run with RUN_NAME, not --run-name.
set -euo pipefail

cd "$(dirname "$0")/.."

export IHC_UID="${IHC_UID:-$(id -u)}"
export IHC_GID="${IHC_GID:-$(id -g)}"
# On the DGX the login shell already has the UUID of the user's card.
export IHC_GPU="${IHC_GPU:-${CUDA_VISIBLE_DEVICES:?set IHC_GPU to your GPU UUID, see nvidia-smi -L}}"
SLIDES="${IHC_SLIDES_DIR:-./IHC_slides}"

# Created here, otherwise Docker creates missing mount points as root.
mkdir -p data runs models nabi
[[ -e "$SLIDES" ]] || mkdir -p "$SLIDES"

if [[ "${RUNTIME:-docker}" == "venv" ]]; then
    # The container paths ../runs, ../data and ../models are the same from backend/.
    PYTHON="$(realpath -s "${IHC_PYTHON:-.venv/bin/python}")"
    export CUDA_VISIBLE_DEVICES="$IHC_GPU" TORCH_HOME="${TORCH_HOME:-$PWD/.tools/torch}" PYTHONUNBUFFERED=1
    ml() { (cd backend && "$PYTHON" -m ml "$@"); }
else
    compose() { docker compose -f compose.ml.yaml "$@"; }
    # No terminal when started in the background.
    tty=(); [[ -t 0 && -t 1 ]] || tty=(-T)
    ml() { compose run --rm "${tty[@]}" ml "$@"; }
    echo "==> Building image"
    compose build
fi

if [[ ! -f data/nabi_patches/manifest.csv || "${REPREPARE:-0}" == "1" ]]; then
    echo "==> Preparing HER2-IHC-40x"
    ml prepare-nabi --config ml/configs/nabi.toml --overwrite
else
    echo "==> Patches already in data/nabi_patches (REPREPARE=1 to redo)"
fi

echo "==> Training"
# The name is fixed here so the external test below finds the run.
RUN_NAME="${RUN_NAME:-her2-nabi-$(date +%Y%m%d-%H%M%S)}"
train_args=(--config ml/configs/train_nabi.toml --run-name "$RUN_NAME")
[[ -n "${EPOCHS:-}" ]] && train_args+=(--epochs "$EPOCHS")
[[ -n "${BATCH_SIZE:-}" ]] && train_args+=(--batch-size "$BATCH_SIZE")
ml train "${train_args[@]}" "$@"

if [[ ! -f "$SLIDES/HER2match_scores.csv" ]]; then
    echo "==> No $SLIDES/HER2match_scores.csv, external test skipped"
else
    if [[ ! -f data/her2match_patches/manifest.csv ]]; then
        echo "==> Preparing HER2match"
        # The splits table in the repository is not needed for an external test.
        ml prepare --config ml/configs/her2match_external.toml --workers "${PREPARE_WORKERS:-8}"
    fi
    echo "==> External test on HER2match"
    external_args=(--run "../runs/$RUN_NAME" --patches-dir ../data/her2match_patches)
    if [[ -f models/tumor.pt ]]; then
        external_args+=(--tumor-checkpoint ../models/tumor.pt)
    else
        echo "    (no models/tumor.pt: every tissue patch counts, not only tumour)"
    fi
    ml external "${external_args[@]}"
fi

echo "==> Done. Results are in runs/$RUN_NAME"
