#!/usr/bin/env bash
# Runs the whole pipeline: features -> train -> evaluate -> try the samples.
set -e
cd "$(dirname "$0")"
source .venv/bin/activate

echo "== 1/4  Extracting features =="; python extract_features.py
echo; echo "== 2/4  Training classifier =="; python train_model.py
echo; echo "== 3/4  Evaluating on the test set =="; python evaluate_model.py
echo; echo "== 4/4  Predicting the sample images =="; python use_model.py
echo; echo "Done. Charts are in outputs/. Start the web demo with: python app.py"
