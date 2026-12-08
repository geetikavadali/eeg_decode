#!/usr/bin/env bash
# Full experiment sweep for 2 subjects (Apple-silicon MPS: ~10 s / EEGNet epoch; CPU ~3x slower).
# Data: official OSF preprocessed release (17 posterior channels, 100 Hz, -200..790 ms),
# unzipped into data/osf_preprocessed/sub-XX/.
set -euo pipefail
PY=${PY:-.venv/bin/python}
SUBS="1 2"
SEEDS="0 1"
PCA=1024

# 0. one-off: embeddings + preprocessing
[ -f data/clip_embeddings/test_emb.npy ] || $PY src/embed_images.py --image_root data/hf_download/images_set \
    --out data/clip_embeddings --model ViT-B-32 --pretrained openai
[ -f data/processed/sub-02/train_eeg.npy ] || $PY src/preprocess.py --root data/osf_preprocessed \
    --subjects $SUBS --out data/processed --channels posterior17 --resample 100

# 1. Q1/Q2: baselines vs CNN, loss ablation (same splits, same val selection)
$PY src/train.py --model ridge   --pca_components $PCA --sub $SUBS --seed 0
$PY src/train.py --model pca_mlp --pca_components $PCA --loss mse    --sub $SUBS --seed $SEEDS
$PY src/train.py --model pca_mlp --pca_components $PCA --loss cosine --sub $SUBS --seed $SEEDS
$PY src/train.py --model eegnet  --loss mse     --sub $SUBS --seed $SEEDS --epochs 40
$PY src/train.py --model eegnet  --loss cosine  --sub $SUBS --seed $SEEDS --epochs 40
$PY src/train.py --model eegnet  --loss infonce --proj_hidden 512 --sub $SUBS --seed $SEEDS --epochs 40

# 2. Q3: time-resolved decoding (ridge: minutes; CNN: one subject, fewer epochs)
$PY src/time_resolved.py --model ridge --pca_components $PCA --sub $SUBS --win 50 --step 10 --mode both
$PY src/time_resolved.py --model eegnet --loss cosine --epochs 15 --sub 1 --win 100 --step 50 --mode sliding

# 3. figures
$PY src/plots.py --results results --out figures --image_root data/hf_download/images_set
