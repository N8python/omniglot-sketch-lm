# omniglot-sketch-lm

Code for an autoregressive transformer over discrete image tokens, pretrained on a 10-billion-token corpus of 32×32 sketches
and evaluated on Omniglot, which it never sees in pretraining.

- **Web demo** (runs in the browser, nothing sent to a server): https://n8programs.com/omniglot-sketch-lm-demo/
  ([source](https://github.com/N8python/omniglot-sketch-lm-demo))
- **Weights** (full precision; pretrained model, pair fine-tune, tokenizer): https://huggingface.co/N8Programs/omniglot-sketch-lm
- **Pretraining corpus** (images, tokens, and the 10-billion-token documents as trained on):
  https://huggingface.co/datasets/N8Programs/omniglot-sketch-lm-pretraining-corpus

![One-shot error against the number of position orders](sheets/figure_orders.png)

## What is here

1. **A sketch corpus** (`corpus/`): 1,960,634 white-on-black 32×32 images from 13 public sources of handwritten characters,
   symbols and drawings. Omniglot is downloaded by the same script but kept in a separate held-out directory.
2. **A tokenizer** (`fsq_ae/`): a convolutional autoencoder with a finite-scalar-quantization bottleneck (levels 7, 5, 5, 5, 5,
   so 4,375 codes) on an 8×8 grid. An image is 64 codes. It is trained with token masking, then fine-tuned on warped images.
3. **A language model** (`spark-gpt/`, `pretrain/`): a 55M-parameter decoder-only transformer (16 layers, width 512). An image
   is the token sequence *image-start, 64 × (position, code), image-end*, with the 64 positions in a random order, so the model
   learns to fill an image in any order. A pretraining document is 31 whole images (4,032 tokens), a mix of unrelated images
   and class-structured ones; the loss is on code tokens only. The corpus is 2,481,390 documents, about 10 billion tokens, seen
   once.
4. **Omniglot evaluation and fine-tuning** (`pretrain/`): one-shot classification on the 400 official 20-way trials of
   Lake et al. (2015), fine-tuning on the Omniglot background set, and sampling (one-shot generation, new characters in the
   style of an alphabet, unconditional generation, completion).

## Results

One-shot classification error on the 400 official trials (20 runs of 20-way, `all_runs.zip`). The score of a test image *Q*
against a class example *R* is log p(*Q* | *R*) + log p(*R* | *Q*) − log p(*R*); each log-probability is averaged over *K*
random position orders.

| Model | Omniglot seen in training | *K* | Error |
|---|---|---|---|
| Pretrained | none | 32 | 7.0% to 8.0% (three runs with different orders) |
| Fine-tuned on pairs of background-set drawings | background set | 32 | 3.75% (15/400) |
| Fine-tuned on pairs of background-set drawings | background set | 256 | **3.0% (12/400)** |
| BPL (Lake et al., 2015) | background set | | 3.3% (13/400) |
| Humans (Lake et al., 2015) | | | 4.5% |

Error of the pair fine-tuned model against *K* (nested prefixes of one set of 256 orders):

| *K* | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| Two-way score | 9.75 | 7.25 | 5.5 | 4.25 | 4.25 | 3.5 | 3.5 | 3.5 | 3.0 |
| log p(*Q* \| *R*) only | 13.5 | 10.25 | 6.75 | 4.75 | 4.5 | 4.75 | 4.25 | 4.5 | 4.25 |
| log p(*R* \| *Q*) − log p(*R*) only | 19.25 | 10.25 | 8.25 | 6.0 | 4.75 | 5.0 | 3.75 | 4.0 | 4.0 |

With 400 trials one trial is 0.25%, so differences of a few trials between rows are within noise.

Pretraining ended at a validation loss of 3.526 nats per code token on the mixed validation set.

Figures made by the `pretrain/figure_*.py` scripts are in `sheets/`.

| | |
|---|---|
| ![One-shot generation](sheets/figure_oneshot_generation.png) | ![New characters in the style of an alphabet](sheets/figure_style_generation.png) |

![Unconditional generation, completion and inpainting](sheets/figure_generation_modes.png)

In the completion and inpainting panels the given tokens come from encoding the whole image. The encoder's receptive field
(40 pixels) is much larger than one token's 4×4-pixel cell, so the given tokens carry information about the hidden region and
the samples come out closer to the original than they would from the visible pixels alone (`figure_generation_modes.py
--encode blanked` shows the other case).

## Layout

| Path | Contents |
|---|---|
| `corpus/` | `fetch.sh` downloads the raw archives; `build_corpus.py` renders every source to 32×32 and merges them. |
| `fsq_ae/` | The autoencoder (`model.py`), its training scripts (`train_masked.py` is the one used), Muon optimizer code, SSIM loss, checks. |
| `pretrain/` | Document generator (`docs.py`), augmentation, corpus tokenization and build, launchers (`*.sh`), Omniglot evaluation (`eval_omniglot.py`), fine-tuning set builders (`build_sft_*.py`), sampling (`generate_*.py`, `complete_image.py`), paper figures (`figure_*.py`). |
| `spark-gpt/` | The trainer: a modified copy of [N8python/spark-gpt](https://github.com/N8python/spark-gpt) (base commit `b2d15c1`). The changes for image-token documents and fine-tuning are at the top of `spark-gpt/CHANGES.md`. |
| `sheets/` | The figures. |

## Reproducing

### What the scripts assume

Everything was run on two NVIDIA DGX Sparks, and the scripts say so in a few places. To run elsewhere, change these:

- The checkout is at `~/omniglotProject`, and data lives under `~/omniglotProject/data` (most scripts take paths as options,
  with these as defaults).
- Python is the conda environment `~/miniforge3/envs/femtogpt-torch` (PyTorch with CUDA; see `spark-gpt/requirements.txt`,
  plus `pillow`, `matplotlib` and `wandb`). `corpus/fetch.sh` needs `gdown` in `.venv/` for one source (detexify).
- GPU jobs take a lock file, `~/DDP_LOCK`, and refuse to start if the GPU is busy.
- Pretraining is data-parallel over two nodes; `spark-gpt/run_ddp.sh` has the master address (`192.168.100.10`) and network
  interface name of our link.
- The launchers log to Weights & Biases with `--wandb-entity n8programs`; change or remove that.

### Downloading instead of rebuilding

The trained weights and the pretraining corpus are on the Hugging Face Hub, laid out like this checkout, so any of the steps
below can be skipped:

```bash
hf download N8Programs/omniglot-sketch-lm --local-dir ~/omniglotProject          # weights, 1 GB: replaces steps 2, 4 and the fine-tuning run of 6
hf download N8Programs/omniglot-sketch-lm-pretraining-corpus --repo-type dataset --local-dir ~/omniglotProject/data   # 24 GB: replaces steps 1 and 3
```

Omniglot is in neither; fetch and build it as in step 1 (`./fetch.sh ~/omniglotProject/data/raw omniglot`, then the
`--sources omniglot` build). The corpus keeps the licenses of its sources, one of which is for non-commercial research use
only; see the dataset card.

### 1. Corpus

```bash
cd corpus
SRC="emnist hasy dhcd kannada ahcd banglalekha quickdraw kanjivg mmah crohme detexify uji pendigits"
./fetch.sh ~/omniglotProject/data/raw $SRC omniglot
python -I build_corpus.py build --raw ~/omniglotProject/data/raw --out ~/omniglotProject/data/processed --sources ${SRC// /,}
python -I build_corpus.py merge --processed ~/omniglotProject/data/processed --out ~/omniglotProject/data/corpus32
# Omniglot, held out: never merged into the corpus
python -I build_corpus.py build --raw ~/omniglotProject/data/raw --out ~/omniglotProject/data/heldout --sources omniglot
```

The one-shot trials are `all_runs.zip` from the [Omniglot repository](https://github.com/brendenlake/omniglot)
(`python/one-shot-classification/`), expected at `data/heldout/oneshot/all_runs.zip`.

### 2. Tokenizer

```bash
cd fsq_ae
SCRIPT=train_masked.py ./run.sh artifacts/masked_w4_e10_seed0 --width 4 --epochs 10
SCRIPT=train_masked.py ./run.sh artifacts/masked_w4_aug_ft2_seed0 --width 4 --epochs 2 --augment \
  --init artifacts/masked_w4_e10_seed0/best.pt --lr-scale 0.25
```

### 3. Pretraining corpus

```bash
cd pretrain
AE=../fsq_ae/artifacts/masked_w4_aug_ft2_seed0; D=~/omniglotProject/data
python build_index.py --split ../fsq_ae/artifacts/masked_w4_e10_seed0/split.npz --out $D/pretrain_v1
python tokenize_corpus.py $AE --out $D/pretrain_v1
./run_build.sh train $AE --out $D/pretrain_10b/train --docs 2481390      # --part P --parts 2 to split over two machines
python build_corpus.py $AE --out $D/pretrain_10b/train --docs 2481390 --finalize
# validation sets, from the autoencoder's validation images
python build_corpus.py $AE --out $D/pretrain_10b/val_mixed --split val --docs 600
for k in random classes classes_cross; do
  python build_corpus.py $AE --out $D/pretrain_10b/val_$k --split val --docs 360 --kind $k --first 100000
done
```

Each validation set also needs its `--finalize` call, as for the training set.

### 4. Pretraining

On both nodes, rank 0 on the first and rank 1 on the second:

```bash
pretrain/train_lm.sh <rank>
```

The run is `spark-gpt/checkpoints/sketch50m_10b`.

### 5. One-shot evaluation

```bash
cd pretrain
AE=../fsq_ae/artifacts/masked_w4_aug_ft2_seed0; G=~/omniglotProject/spark-gpt/checkpoints
./run_eval.sh eval_pretrained $G/sketch50m_10b $AE --draws 32            # also writes omniglot_codes.npy, used below
```

### 6. Fine-tuning on Omniglot pairs, and the headline number

```bash
python build_sft_pairs.py                 # every ordered pair of drawings of each background character
./sft_omniglot_pairs.sh                   # one pass from the pretrained weights
./run_eval.sh eval_pairs $G/sketch50m_10b_sft_pairs $AE --only-oneshot --orders matched --draws 256
```

The 256-order evaluation can be split over two machines with `--part P --parts 2` and joined with `--merge`.
`build_sft_omniglot.py`, `build_sft_alphabets.py` and `build_sft_families.py` build the other fine-tuning sets we tried
(20 drawings of one character; 14 characters of one alphabet; 14 characters of one of 468 character families), each with its
`sft_*.sh` launcher. `build_sft_families.py` needs `dictionary.txt` from
[Make Me a Hanzi](https://github.com/skishore/makemeahanzi) at `data/raw/mmah/dictionary.txt`.

### 7. Sampling and figures

```bash
python generate_unconditional.py $G/sketch50m_10b $AE --out unconditional.png
python complete_image.py $G/sketch50m_10b $AE --out completion.png
python generate_oneshot.py $G/sketch50m_10b_sft_pairs $AE --cfg 3 --min-p 0.05 --out oneshot.png
python generate_style.py $G/sketch50m_10b $AE --cfg 3 --min-p 0.05 --out style.png
```

Each `figure_*.py` has the command that made its figure at the top of the file.

## Omniglot is held out

No Omniglot image is in the pretraining corpus or in the autoencoder's training data. Fine-tuning uses only the background
set (30 alphabets), the official training set of the one-shot task. The evaluation set (20 alphabets), from which the
one-shot trials are drawn, is used for evaluation and for the example characters in the figures, and nothing else.

## Credits and license

MIT, see `LICENSE`. `spark-gpt/` is a modified copy of [spark-gpt](https://github.com/N8python/spark-gpt) (MIT).
`fsq_ae/vendor/muon_reference.py` is the Muon optimizer from [KellerJordan/Muon](https://github.com/KellerJordan/Muon) (MIT).
The corpus sources keep their own licenses; `corpus/fetch.sh` lists where each comes from, the
[dataset card](https://huggingface.co/datasets/N8Programs/omniglot-sketch-lm-pretraining-corpus) lists the terms of each, and
none of their data is in this repository.
