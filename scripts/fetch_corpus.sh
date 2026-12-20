#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$DIR/data"

if [ ! -f "$DIR/data/ag_news_train.csv" ]; then
  echo "Downloading AG News 120k real corpus (~29 MB)..."
  curl -fL "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv" -o "$DIR/data/ag_news_train.csv"
fi

wc -l "$DIR/data/ag_news_train.csv"
ls -lh "$DIR/data/ag_news_train.csv"
