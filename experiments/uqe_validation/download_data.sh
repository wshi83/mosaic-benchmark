#!/bin/bash
# Download the four datasets that UQE was evaluated on (IMDB, ABCD, AirDialog, CLEVR) into
# data/raw/.
# Completed downloads are skipped.
set -u
cd "$(dirname "$0")/../.."
mkdir -p data/raw
cd data/raw

dl() {  # dl <url> <out>: resumable download that leaves a marker file on success
  local url=$1 out=$2
  if [ -f "${out}.done" ]; then echo "[skip] $out"; return 0; fi
  echo "[get ] $url"
  curl -sL -C - --retry 5 --retry-delay 10 -o "$out" "$url" && touch "${out}.done" && echo "[done] $out"
}

# IMDB: 50k reviews (Stanford aclImdb, 80MB)
dl "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz" aclImdb_v1.tar.gz &

# ABCD v1.1: 10,042 dialogs (asappresearch)
dl "https://github.com/asappresearch/abcd/raw/master/data/abcd_v1.1.json.gz" abcd_v1.1.json.gz &

# AirDialog (Google): the 361,822 dialogs of the public train and validation splits, from the
# owners' Hugging Face repository at a pinned commit
HF=https://huggingface.co/datasets/google/air_dialogue/resolve/dbdbe7bcef8d344bc3c68a05600f3d95917d6898
dl "$HF/air_dialogue_data/train-00000-of-00001.parquet" airdialogue_train-00000-of-00001.parquet &
dl "$HF/air_dialogue_data/validation-00000-of-00001.parquet" airdialogue_validation-00000-of-00001.parquet &

# CLEVR v1.0: the full zip (about 18 GB); only the val split (15k images and scenes) is used
dl "https://dl.fbaipublicfiles.com/clevr/CLEVR_v1.0.zip" CLEVR_v1.0.zip &

wait
echo "=== extracting ==="
[ -f aclImdb_v1.tar.gz.done ] && [ ! -d aclImdb ] && tar xzf aclImdb_v1.tar.gz
[ -f abcd_v1.1.json.gz.done ] && [ ! -f abcd_v1.1.json ] && gunzip -k abcd_v1.1.json.gz
if [ -f CLEVR_v1.0.zip.done ] && [ ! -d CLEVR_v1.0 ]; then
  unzip -q CLEVR_v1.0.zip "CLEVR_v1.0/images/val/*" "CLEVR_v1.0/scenes/*" "CLEVR_v1.0/COPYRIGHT.txt" "CLEVR_v1.0/LICENSE.txt"
fi
echo "=== all done ==="
ls -la
