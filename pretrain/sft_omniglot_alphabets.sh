#!/usr/bin/env bash
# Usage: sft_omniglot_alphabets.sh [extra train.py args]
# Fine-tune sketch50m_10b (the pretrained weights, not an earlier SFT) on the Omniglot alphabet set
# (data/sft_omniglot_alphabets/train: 52,000 documents, each 14 different characters of one background alphabet, one drawing
# each, every image in its own position order), one pass on this node.
# Same optimizer settings as sft_omniglot_pairs.sh: one tenth of the pretraining peak, 5% warmup, cosine to one tenth of that;
# fresh optimizer; no fp8 MLPs.
# Log: ~/omniglotProject/spark-gpt/logs/sketch50m_10b_sft_alphabets.log, checkpoints: spark-gpt/checkpoints/sketch50m_10b_sft_alphabets/.
set -euo pipefail
G=$HOME/omniglotProject/spark-gpt
exec "$G/run_single.sh" sketch50m_10b_sft_alphabets \
  --train-path "$HOME/omniglotProject/data/sft_omniglot_alphabets/train" --target-tokens 100000000000 --epochs 1 \
  --init-from "$G/checkpoints/sketch50m_10b/model_final.pt" --muon-lr 4e-4 --adamw-lr 5e-5 --warmup-frac 0.05 \
  --save-final --no-fp8-mlp --log-every 25 \
  --wandb --wandb-project omniglot-sketch-lm --wandb-entity n8programs "$@"
