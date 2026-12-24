#!/usr/bin/env bash
# Manual work on the shared GPU server, from the root of this project:
#
#   bash scripts/server.sh check                 what the server has; changes nothing
#   bash scripts/server.sh setup                 Docker image, or .venv when there is no Docker access
#   bash scripts/server.sh download              HER2-IHC-40x (1.5 GB), checked by md5
#   bash scripts/server.sh download her2match    slides of the external test (15.5 GB, 34 GB with unpacked)
#   EPOCHS=1 RUN_NAME=trial bash scripts/server.sh start
#   RUN_NAME=her2-nabi-1 bash scripts/server.sh start
#   bash scripts/server.sh status | log | stop
#   bash scripts/server.sh pack her2-nabi-1      results into one file to copy home
#
# `start` runs in the background and survives a lost connection. Everything is
# written inside this folder, except Docker's own images and volumes.
#
# RUNTIME=docker|venv overrides the automatic choice. The GPU is taken from
# IHC_GPU or CUDA_VISIBLE_DEVICES and must be a UUID.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"
STATE="$ROOT/runs/.server"
ZENODO="${ZENODO:-https://zenodo.org/api/records}"

die() { echo "error: $*" >&2; exit 1; }

runtime() {
    if [[ -n "${RUNTIME:-}" ]]; then
        echo "$RUNTIME"
    elif docker compose version >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
        echo docker
    else
        echo venv
    fi
}

use_gpu() {
    export IHC_GPU="${IHC_GPU:-${CUDA_VISIBLE_DEVICES:-}}"
    # Indices differ between nvidia-smi and CUDA here, and a list would take several cards.
    [[ "$IHC_GPU" =~ ^(GPU|MIG)-[0-9A-Za-z-]+$ ]] \
        || die "IHC_GPU must be the UUID of one card (nvidia-smi -L), got '${IHC_GPU}'"
}

# Pid of the background job, only if it is really ours and alive.
job_pid() {
    local pid
    [[ -f "$STATE/pid" ]] || return 1
    pid="$(<"$STATE/pid")"
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
    [[ ! -r "/proc/$pid/cmdline" ]] || tr '\0' ' ' <"/proc/$pid/cmdline" | grep -q nabi_pipeline || return 1
    echo "$pid"
}

cmd_check() {
    set +e
    echo "--- rules";  cat /etc/gpu-rules.md
    echo "--- user";   id
    echo "--- docker"; docker compose version; docker info >/dev/null 2>&1 && echo "docker: ok" || echo "docker: no access"
    echo "--- gpu (driver 570 or newer is needed)"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
    nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.used,memory.total,utilization.gpu --format=csv
    echo "--- disk";   df -h "$ROOT"
    echo "--- net"
    for url in https://zenodo.org https://pypi.org https://download.pytorch.org https://github.com; do
        echo "$url $(curl -s -o /dev/null -m 15 -w '%{http_code}' "$url")"
    done
    echo "--- tools";  python3 --version; for t in uv curl md5sum setsid; do command -v "$t" || echo "$t: missing"; done
    echo "--- this script would use: $(runtime)"
    return 0
}

cmd_setup() {
    local mode uv
    mode="$(runtime)"
    echo "==> Runtime: $mode"
    if [[ "$mode" == docker ]]; then
        use_gpu
        docker compose -f compose.ml.yaml build
        return
    fi
    # uv brings its own Python 3.12, so the system one does not matter. Kept in
    # .tools: the account is shared, nothing goes to the home directory.
    export UV_CACHE_DIR="$ROOT/.tools/uv-cache" UV_PYTHON_INSTALL_DIR="$ROOT/.tools/python"
    uv="$(command -v uv || true)"
    if [[ -z "$uv" ]]; then
        uv="$ROOT/.tools/venv/bin/uv"
        if [[ ! -x "$uv" ]]; then
            python3 -m venv "$ROOT/.tools/venv" || die "python3 -m venv does not work here; ask for python3-venv or uv"
            "$ROOT/.tools/venv/bin/pip" install --quiet uv
        fi
    fi
    [[ -x .venv/bin/python ]] || "$uv" venv --python 3.12 .venv
    # PyTorch's index also carries old numpy and Pillow; without the flag uv would stop at them.
    "$uv" pip install --python .venv/bin/python --index-strategy unsafe-best-match -r backend/requirements-ml.txt
    use_gpu
    CUDA_VISIBLE_DEVICES="$IHC_GPU" .venv/bin/python -c '
import torch
assert torch.cuda.is_available(), "PyTorch does not see the GPU"
print("PyTorch", torch.__version__, "on", torch.cuda.get_device_name(0))'
}

# fetch <record> <file> <md5> <target>
fetch() {
    local target="$4"
    if [[ -f "$target" ]]; then
        echo "==> $target is already here"
        return
    fi
    mkdir -p "$(dirname "$target")"
    echo "==> Downloading $2"
    # A broken download continues from where it stopped.
    curl -fL --retry 5 --retry-delay 5 -C - -o "$target.part" "$ZENODO/$1/files/$2/content"
    echo "$3  $target.part" | md5sum -c - || die "$target.part is damaged; delete it and download again"
    mv "$target.part" "$target"
}

cmd_download() {
    case "${1:-nabi}" in
        nabi)
            if [[ -f nabi/train_data_wsi.zip && -f nabi/test_data_wsi.zip ]]; then
                echo "==> nabi/ already has the train and test archives"
                return
            fi
            fetch 15179608 her2-ihc-40x-wsi.zip b34b004628283e41b6f2fc9df1f64f0c nabi/her2-ihc-40x-wsi.zip
            ;;
        her2match)
            fetch 15797050 IHC_slides.zip 52cda9e630c99b6941b78a2ccddfaab3 downloads/IHC_slides.zip
            if [[ ! -f IHC_slides/.unpacked ]]; then
                echo "==> Unpacking"
                mkdir -p IHC_slides
                python3 -m zipfile -e downloads/IHC_slides.zip IHC_slides
                [[ -f IHC_slides/IHC/001.mrxs ]] || die "IHC_slides/IHC/001.mrxs not found after unpacking"
                touch IHC_slides/.unpacked
            fi
            # Last: the pipeline runs the external test as soon as this file exists.
            fetch 15797050 HER2match_scores.csv 4ac9e1419990e8c17e793ed382d54ed0 IHC_slides/HER2match_scores.csv
            ;;
        *) die "unknown dataset '$1' (nabi, her2match)" ;;
    esac
}

cmd_start() {
    local mode used pid
    ! pid="$(job_pid)" || die "already running (pid $pid); see: bash scripts/server.sh status"
    use_gpu
    [[ -f nabi/her2-ihc-40x-wsi.zip || ( -f nabi/train_data_wsi.zip && -f nabi/test_data_wsi.zip ) || -f data/nabi_patches/manifest.csv ]] || die "no dataset; run: bash scripts/server.sh download"
    mode="$(runtime)"
    [[ "$mode" == docker || -x "${IHC_PYTHON:-.venv/bin/python}" ]] || die "no .venv; run: bash scripts/server.sh setup"
    used="$(nvidia-smi -i "$IHC_GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc 0-9)"
    [[ -n "$used" ]] || die "nvidia-smi does not know $IHC_GPU"
    if (( used > 2000 )) && [[ "${FORCE:-0}" != 1 ]]; then
        die "$used MiB are in use on this card, somebody may be working on it (FORCE=1 to start anyway)"
    fi
    export RUN_NAME="${RUN_NAME:-her2-nabi-$(date +%Y%m%d-%H%M%S)}"
    [[ "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]] || die "RUN_NAME may only have letters, digits, '.', '_' and '-'"
    [[ ! -e "runs/$RUN_NAME" ]] || die "runs/$RUN_NAME already exists; choose another RUN_NAME"
    mkdir -p "$STATE"
    RUNTIME="$mode" setsid nohup bash scripts/nabi_pipeline.sh "$@" >"$STATE/$RUN_NAME.log" 2>&1 </dev/null &
    echo $! >"$STATE/pid"
    echo "$RUN_NAME" >"$STATE/name"
    echo "$mode" >"$STATE/runtime"
    echo "Started $RUN_NAME ($mode, $IHC_GPU). The connection can be closed."
    echo "Progress: bash scripts/server.sh status"
}

last_run() { [[ -f "$STATE/name" ]] || die "nothing was started yet"; cat "$STATE/name"; }

cmd_status() {
    local name pid
    name="$(last_run)"
    if pid="$(job_pid)"; then
        echo "$name: running (pid $pid)"
    elif grep -q "^==> Done" "$STATE/$name.log"; then
        echo "$name: finished"
    else
        echo "$name: STOPPED before the end"
    fi
    tail -n 20 "$STATE/$name.log"
}

cmd_log() { tail -n 100 -f "$STATE/$(last_run).log"; }

cmd_stop() {
    local pid
    pid="$(job_pid)" || die "nothing is running"
    # Started with setsid, so the pid is also the process group.
    kill -TERM -- "-$pid"
    if [[ "$(cat "$STATE/runtime")" == docker ]]; then
        use_gpu
        docker compose -f compose.ml.yaml down --remove-orphans
    fi
    echo "Stopped $(last_run)"
}

cmd_pack() {
    local name="${1:-}" out
    [[ -n "$name" ]] || name="$(last_run)"
    [[ -f "runs/$name/best.pt" ]] || die "runs/$name/best.pt not found"
    mkdir -p dist
    out="dist/$name.tar.gz"
    # last.pt only helps to look at the final epoch and doubles the size.
    tar -czf "$out" --exclude=last.pt -C runs "$name"
    echo "$ROOT/$out ($(du -h "$out" | cut -f1))"
}

case "${1:-}" in
    check|setup|download|start|status|log|stop|pack) c="$1"; shift; "cmd_$c" "$@" ;;
    *) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2 ;;
esac
