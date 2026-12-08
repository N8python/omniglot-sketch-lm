#!/usr/bin/env bash
# Usage: sft_families.sh [extra train.py args]
# Fine-tune sketch50m_10b (the pretrained weights, not an earlier SFT) on the character-family set
# (data/sft_families/train: 104,000 documents, each 14 different characters of one of 468 families, one drawing each, every
# image in its own position order; see build_sft_families.py), one pass on this node.
# Same optimizer settings as sft_omniglot_alphabets.sh: one tenth of the pretraining peak, 5% warmup, cosine to one tenth of
# that; fresh optimizer; no fp8 MLPs.
# Log: ~/omniglotProject/spark-gpt/logs/sketch50m_10b_sft_families.log, checkpoints: spark-gpt/checkpoints/sketch50m_10b_sft_families/.
set -euo pipefail
G=$HOME/omniglotProject/spark-gpt
exec "$G/run_single.sh" sketch50m_10b_sft_families \
  --train-path "$HOME/omniglotProject/data/sft_families/train" --target-tokens 100000000000 --epochs 1 \
  --init-from "$G/checkpoints/sketch50m_10b/model_final.pt" --muon-lr 4e-4 --adamw-lr 5e-5 --warmup-frac 0.05 \
  --save-final --no-fp8-mlp --log-every 25 \
  --wandb --wandb-project omniglot-sketch-lm --wandb-entity n8programs "$@"
