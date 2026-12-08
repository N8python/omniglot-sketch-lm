#!/usr/bin/env bash
# Download raw archives for the sketch corpus.
# Usage: fetch.sh <raw_dir> <source> [<source>...]
# Archives are left unextracted; build_corpus.py reads them in place.
set -u
RAW="$1"; shift
HERE="$(cd "$(dirname "$0")" && pwd)"
GDOWN="$HERE/../.venv/bin/gdown"

dl() { # dl <url> <out>
  local url="$1" out="$2"
  if [ -s "$out" ]; then echo "have $out"; return 0; fi
  mkdir -p "$(dirname "$out")"
  if curl -fL --retry 5 --retry-delay 3 -C - -sS -o "$out.part" "$url"; then
    mv "$out.part" "$out"; echo "ok   $out ($(du -h "$out" | cut -f1))"
  else
    echo "FAIL $url"; return 1
  fi
}

GH=https://raw.githubusercontent.com
UCI=https://archive.ics.uci.edu/static/public

for src in "$@"; do
  echo "=== $src"
  D="$RAW/$src"; mkdir -p "$D"
  case "$src" in
    emnist)   dl https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip "$D/gzip.zip" ;;
    hasy)     dl https://zenodo.org/records/259444/files/HASYv2.tar.bz2 "$D/HASYv2.tar.bz2" ;;
    dhcd)     dl "$UCI/389/devanagari+handwritten+character+dataset.zip" "$D/dhcd.zip" ;;
    kannada)
      for f in X_kannada_MNIST_train y_kannada_MNIST_train X_kannada_MNIST_test y_kannada_MNIST_test X_dig_MNIST y_dig_MNIST; do
        dl "$GH/vinayprabhu/Kannada_MNIST/master/data/output_tensors/MNIST_format/$f.npz" "$D/$f.npz"
      done ;;
    ahcd)
      B="$GH/mloey/Arabic-Handwritten-Characters-Dataset/master"
      dl "$B/Train%20Images%2013440x32x32.zip" "$D/train.zip"
      dl "$B/Test%20Images%203360x32x32.zip" "$D/test.zip" ;;
    banglalekha)
      dl https://data.mendeley.com/public-files/datasets/hf6sf8zrkc/files/ffe73a3a-5999-4ad2-970f-3e14c141cdb1/file_downloaded "$D/BanglaLekha-Isolated.zip" ;;
    omniglot)
      dl "$GH/brendenlake/omniglot/master/python/images_background.zip" "$D/images_background.zip"
      dl "$GH/brendenlake/omniglot/master/python/images_evaluation.zip" "$D/images_evaluation.zip" ;;
    quickdraw)
      # Subsample at download time: only the first QD_BYTES of each category's
      # simplified-stroke file (~620 bytes per drawing).
      QD_BYTES="${QD_BYTES:-2097152}"
      dl "$GH/googlecreativelab/quickdraw-dataset/master/categories.txt" "$D/categories.txt"
      mkdir -p "$D/head"
      export D QD_BYTES
      # shellcheck disable=SC2016
      tr -d '\r' < "$D/categories.txt" | grep -v '^$' | xargs -P 8 -I{} bash -c '
        cat="$1"; out="$D/head/$cat.ndjson"
        [ -s "$out" ] && exit 0
        enc="${cat// /%20}"
        curl -fsS --retry 5 -r 0-$((QD_BYTES-1)) -o "$out.part" \
          "https://storage.googleapis.com/quickdraw_dataset/full/simplified/$enc.ndjson" \
          && mv "$out.part" "$out" || echo "FAIL quickdraw $cat"' _ {}
      echo "ok   quickdraw: $(ls "$D/head" | wc -l) category files, $(du -sh "$D/head" | cut -f1)" ;;
    kanjivg)  dl https://github.com/KanjiVG/kanjivg/releases/download/r20260714/kanjivg-20260714-main.zip "$D/kanjivg-main.zip" ;;
    mmah)     dl "$GH/skishore/makemeahanzi/master/graphics.txt" "$D/graphics.txt" ;;
    crohme)   dl http://www.iapr-tc11.org/dataset/CROHME/CROHME_full_v2.zip "$D/CROHME_full_v2.zip" ;;
    detexify)
      if [ -n "$(ls -A "$D" 2>/dev/null)" ]; then echo "have $D"; else
        "$GDOWN" --folder "https://drive.google.com/drive/folders/0ByuYordD0JBRWXUxRlhEMGtfVVE?resourcekey=0-rYksj_Cs11AMqko9p5swdg" -O "$D" || echo "FAIL detexify"
      fi ;;
    uji)      dl "$UCI/177/uji+pen+characters+version+2.zip" "$D/uji2.zip" ;;
    pendigits) dl "$UCI/81/pen+based+recognition+of+handwritten+digits.zip" "$D/pendigits.zip" ;;
    *) echo "unknown source $src" ;;
  esac
done
echo "=== fetch done"
