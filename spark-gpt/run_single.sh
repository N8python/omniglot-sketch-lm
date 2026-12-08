#!/usr/bin/env bash
# Usage: run_single.sh <run-name> [train.py args...]
# A one-GPU run on this node. Holds ~/DDP_LOCK for the whole run and refuses to start if the GPU is busy.
# Log: logs/<run-name>.log, exit code: logs/<run-name>.exit.
set -euo pipefail
name=${1:?run name}; shift
cd "$(dirname "$0")"
exec 9>"$HOME/DDP_LOCK"
flock -n 9 || { echo 'GPU lock is held'; exit 75; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then echo 'GPU occupied'; exit 75; fi
mkdir -p logs
trap 'code=$?; printf "%s\n" "$code" > "logs/${name}.exit"' EXIT
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate femtogpt-torch
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$PWD/cache/${name}"
python -u train.py --run-name "$name" "$@" >> "logs/${name}.log" 2>&1
