#!/usr/bin/env bash
# Usage: sft_omniglot_pairs_raster.sh [extra train.py args]
# Fine-tune sketch50m_10b (the pretrained weights, not the earlier SFT) on the Omniglot pair set
# (data/sft_omniglot_pairs_raster/train: every ordered pair of drawings of every background character, 366,320 two-image
# documents, every image in raster order, positions 0..63), one pass on this node: 1,949 batches of 188 documents.
# Same optimizer settings as sft_omniglot.sh: one tenth of the pretraining peak, 5% warmup, cosine to one tenth of that;
# fresh optimizer; no fp8 MLPs.
# Log: ~/omniglotProject/spark-gpt/logs/sketch50m_10b_sft_pairs_raster.log, checkpoints: spark-gpt/checkpoints/sketch50m_10b_sft_pairs_raster/.
set -euo pipefail
G=$HOME/omniglotProject/spark-gpt
exec "$G/run_single.sh" sketch50m_10b_sft_pairs_raster \
  --train-path "$HOME/omniglotProject/data/sft_omniglot_pairs_raster/train" --target-tokens 100000000000 --epochs 1 \
  --init-from "$G/checkpoints/sketch50m_10b/model_final.pt" --muon-lr 4e-4 --adamw-lr 5e-5 --warmup-frac 0.05 \
  --save-final --no-fp8-mlp --log-every 25 \
  --wandb --wandb-project omniglot-sketch-lm --wandb-entity n8programs "$@"
