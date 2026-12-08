#!/usr/bin/env bash
# Usage: sft_omniglot.sh [extra train.py args]
# Fine-tune sketch50m_10b on the Omniglot background set (data/sft_omniglot/train: 964 characters x 4 shuffled copies,
# one character per document) for three epochs on this node. 215 batches of 18 documents per epoch; a checkpoint
# (ckpt_step0000215/430/645.pt) after every epoch. Learning rates are one tenth of the pretraining peak, 5% warmup,
# cosine to one tenth of that; fresh optimizer; no fp8 MLPs.
# Log: ~/omniglotProject/spark-gpt/logs/sketch50m_10b_sft_omniglot.log, checkpoints: spark-gpt/checkpoints/sketch50m_10b_sft_omniglot/.
set -euo pipefail
G=$HOME/omniglotProject/spark-gpt
exec "$G/run_single.sh" sketch50m_10b_sft_omniglot \
  --train-path "$HOME/omniglotProject/data/sft_omniglot/train" --target-tokens 100000000000 --epochs 3 \
  --init-from "$G/checkpoints/sketch50m_10b/model_final.pt" --muon-lr 4e-4 --adamw-lr 5e-5 --warmup-frac 0.05 \
  --save-every 215 --save-final --no-fp8-mlp --log-every 5 \
  --wandb --wandb-project omniglot-sketch-lm --wandb-entity n8programs "$@"
