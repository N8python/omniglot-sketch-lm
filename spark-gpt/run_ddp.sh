#!/usr/bin/env bash
# Usage: run_ddp.sh <node-rank> <run-name> [train.py args...]
# One rank of a two-node DDP run over the ConnectX link (rank 0 = alice, 192.168.100.10). Start it on both nodes.
# Holds ~/DDP_LOCK for the whole run and refuses to start if the GPU is busy. Log: logs/<run-name>_r<rank>.log.
set -euo pipefail
rank=${1:?node rank}; name=${2:?run name}; shift 2
cd "$(dirname "$0")"
if [ -z "${SHARE_GPU:-}" ]; then   # SHARE_GPU=1: a short smoke test next to another job of ours
  exec 9>"$HOME/DDP_LOCK"
  flock -n 9 || { echo 'GPU lock is held'; exit 75; }
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then echo 'GPU occupied'; exit 75; fi
fi
mkdir -p logs
trap 'code=$?; printf "%s\n" "$code" > "logs/${name}_r$rank.exit"' EXIT
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate femtogpt-torch
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_SOCKET_IFNAME=enp1s0f1np1 GLOO_SOCKET_IFNAME=enp1s0f1np1
export TORCHINDUCTOR_CACHE_DIR="$PWD/cache/${name}_r$rank"
torchrun --nnodes 2 --node-rank "$rank" --nproc-per-node 1 --master-addr 192.168.100.10 --master-port "${MASTER_PORT:-29500}" \
  train.py --run-name "$name" "$@" >> "logs/${name}_r$rank.log" 2>&1
