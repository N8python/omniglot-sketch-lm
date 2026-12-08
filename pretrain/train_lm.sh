#!/usr/bin/env bash
# Usage: train_lm.sh <node-rank> [extra train.py args, e.g. --resume]
# The 50M spark-gpt model on the 10B-token image-document corpus, data-parallel on alice (rank 0) and bob (rank 1).
# Start it on both nodes (same arguments). Default 50M shape and hyperparameters; no fp8 MLPs (spark-gpt's default).
# Log: ~/omniglotProject/spark-gpt/logs/sketch50m_10b_r<rank>.log, checkpoints: spark-gpt/checkpoints/sketch50m_10b/.
set -euo pipefail
rank=${1:?node rank}; shift
D=$HOME/omniglotProject/data/pretrain_10b
exec "$HOME/omniglotProject/spark-gpt/run_ddp.sh" "$rank" sketch50m_10b \
  --train-path "$D/train" --target-tokens 100000000000 \
  --val-path "mixed=$D/val_mixed,random=$D/val_random,classes=$D/val_classes,classes_cross=$D/val_classes_cross" \
  --val-tokens 100000000000 --val-interval-steps 2500 --save-every 5000 --save-final --no-fp8-mlp \
  --wandb --wandb-project omniglot-sketch-lm --wandb-entity n8programs "$@"
