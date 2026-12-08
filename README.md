# EEG -> CLIP zero-shot image decoding (THINGS-EEG2)

Decode which image a person saw from their EEG by regressing the EEG onto CLIP image
embeddings, then retrieving the closest of 200 unseen test images (zero-shot: the 200 test
concepts never appear in training).

Questions:
1. How well can the image be decoded from EEG? (200-way top-1 / top-5)
2. Does an EEGNet-style CNN beat simpler models (PCA + ridge, PCA + MLP)?
3. How does decodability evolve after stimulus onset? (sliding / cumulative time windows)

## 1. Data

Data comes from THINGS-EEG2 (Gifford et al., 2022). We use 2 of the 10 subjects (sub-01, sub-02).

| what | source | location |
|---|---|---|
| preprocessed EEG | OSF `anp5v` (`sub-01.zip`, `sub-02.zip`, ~1 GB each): 17 posterior channels, 100 Hz, -200..790 ms | `data/osf_preprocessed/sub-XX/preprocessed_eeg_{training,test}.npy` |
| images | THINGS-EEG2 image set (16,540 train = 1,654 concepts x 10; 200 test) | `data/hf_download/images_set/{training,test}_images/` |
| CLIP embeddings | created by `embed_images.py` (ViT-B/32, OpenAI weights, 512-d, L2-normalised) | `data/clip_embeddings/` |
| compact float32 EEG | created by `preprocess.py` (~0.45 GB / subject) | `data/processed/sub-XX/` |

Shapes: train `(16540, 4 repeats, 17 ch, 100 t)`, test `(200, 80 repeats, 17, 100)`.

Other folders:
- `data/things_eeg2/` holds an earlier, partial download of the 63-channel 250 Hz version.
  It has only the test files and is not used.
- `data/hf_download/Preprocessed_data_250Hz/` is empty.
- The 250 Hz training files are about 8.3 GB per subject and would not fit on the disk.
  The official 100 Hz / 17-channel release is already reduced exactly the way `preprocess.py`
  would reduce it.

## 2. Files

| file | purpose |
|---|---|
| `src/embed_images.py` | cache L2-normalised CLIP image embeddings (train + test); uses CUDA / MPS / CPU |
| `src/preprocess.py` | select channels, crop, resample, subset; save compact float32 .npy |
| `src/dataset.py` | concept-disjoint val split, windowing, train-only normalisation, **target centring** |
| `src/models.py` | PCA featuriser, MLP, EEGNet-style CNN |
| `src/train.py` | config-driven training/eval (ridge, pca_mlp, eegnet; mse/cosine/mse_cos/infonce) |
| `src/evaluate.py` | 200-way retrieval metrics, bootstrap CIs, collapse diagnostic (`--selftest`) |
| `src/time_resolved.py` | sliding / cumulative window decoding (Q3) |
| `src/plots.py` | sweep figures (bars, time curves, training curves) |
| `src/analysis.py` | neural-data analyses: retrieval grids, semantic errors, RSA, temporal generalisation, encoding maps |
| `data/test_categories.csv` | hand-labelled coarse categories for the 200 test concepts |
| `run_all.sh` | the full sweep (writes `results/`, `figures/`, log in `results_log.txt`) |

## 3. Setup and run

```
python3 -m venv --system-site-packages .venv      # reuses the system torch
.venv/bin/pip install open_clip_torch pyyaml tqdm matplotlib
.venv/bin/python src/evaluate.py --selftest
./run_all.sh > results_log.txt 2>&1               # skips embedding/preprocessing if already done
```

Single runs, for example:
```
.venv/bin/python src/train.py --model ridge --pca_components 1024 --sub 1 2
.venv/bin/python src/train.py --model eegnet --loss cosine --sub 1 --epochs 40
.venv/bin/python src/time_resolved.py --model ridge --pca_components 1024 --sub 1 2 --win 50 --step 10 --mode both
.venv/bin/python src/plots.py --results results --out figures --image_root data/hf_download/images_set
```

Hardware: Apple-silicon Mac, 16 GB RAM. torch uses MPS by default (EEGNet ≈ 10–15 s/epoch,
about 3x faster than CPU). Ridge takes about 8 s; PCA+MLP about 1 min; EEGNet 6–10 min for 40 epochs.

## 4. Progress log (2026-11-23)

1. **Data.** The training EEG was missing; only the 250 Hz test files had been downloaded. We
   downloaded the official 100 Hz / 17-channel preprocessed release for sub-01 and sub-02 from
   OSF. The CLIP ViT-B/32 embeddings for all 16,740 images were computed on MPS. The image
   order (concept folder, then filename) matches the EEG trial order given in the dataset's
   DESCRIPTION.md.
2. **Bug found and fixed: embedding "hubness".** The first ridge run sat near chance
   (repeat-averaged top-1 1%). Averaging 80 test repeats did not help, and the collapse
   diagnostic was 0.98: every prediction pointed at the shared mean CLIP direction. The fix
   subtracts the **training-split** mean CLIP embedding from the targets and from all candidate
   embeddings (`center_targets=True` in `dataset.py`). Because the mean comes from the training
   split only, no test information leaks. Ridge improved from 1% to 11.5% repeat-averaged top-1.
3. **Other changes.**
   - PCA components raised from 256 to 1024 for both baselines (ridge 9% -> 12% top-1).
   - The ridge alpha grid now goes down to 1e-4, because the best value sat at the bottom of
     the old grid.
   - MPS is the default device.
   - Spurious macOS-Accelerate matmul warnings are silenced; the numbers are unaffected.
   - `run_all.sh` was updated for this data layout.
4. **Sweep** (`run_all.sh`) is complete: 22 model runs, the time-resolved sweeps and the
   figures in `figures/`.
5. **Averaged-repeat training.** Training ridge on the mean of each training image's 4 repeats
   (`--average_train`) gives a large gain on the repeat-averaged test (see table). This
   setting is not yet in the sweep.
6. **Neural-data analysis** (`src/analysis.py`, section 5 below) on the improved ridge decoder.

### Results so far (200-way zero-shot, chance top-1 0.5%, top-5 2.5%)

Each value is the mean over 2 subjects (and 2 seeds where available). "Single" scores each of
the 16,000 test trials on its own. "Avg" first averages the 80 repeats of each test image.
Avg scores rest on only 200 images, so they move by about ±2 points between seeds.

| model | single top-1 | single top-5 | avg top-1 | avg top-5 |
|---|---|---|---|---|
| PCA(1024) + ridge | 3.8% | 14.0% | 11.3% | 32.5% |
| PCA(1024) + MLP, MSE | 3.1% | 11.7% | 9.9% | 28.0% |
| PCA(1024) + MLP, cosine | 3.2% | 12.1% | 7.9% | 27.3% |
| EEGNet, MSE | 3.2% | 12.0% | 7.4% | 21.6% |
| EEGNet, cosine | 3.2% | 11.8% | 7.3% | 20.9% |
| EEGNet, InfoNCE (proj. head 512) | **5.1%** | **17.7%** | 10.1% | 33.4% |
| PCA(1024) + ridge, averaged-repeat training | 3.3% | 12.2% | 13.4% | 40.5% |
| EEGNet, InfoNCE, **averaged-repeat training** | 4.3% | 14.4% | **17.1%** | **45.3%** |

(The averaged-training ridge row was 15.3% / 42.8% with seed 0 only; seed 1 is lower.)

Reading:
- Decoding is far above chance: up to about 30x chance top-1 on repeat-averaged EEG, and
  top-5 is about 17x chance.
- The loss matters more than the architecture. Trained with MSE or cosine regression, EEGNet
  is no better than PCA + ridge. With the contrastive InfoNCE loss it is the best single-trial
  decoder (top-1 5.1% vs 3.8%, top-5 17.7% vs 14.0%) and stops early at around epoch 20.
- On repeat-averaged test EEG, ridge trained on averaged repeats is the best model so far.
  EEGNet + InfoNCE with averaged-repeat training has since been run (17.1% / 45.3%, table above).
- For reference (checked in the papers; 200-way, averaged test EEG, mean of 10 subjects),
  top-1 / top-5: BraVL 5.8 / 17.5, NICE 13.8 / 39.5 (NICE-GA 15.6 / 42.8), ATM-S 28.6 / 58.5,
  UBP 50.9 / 79.7. Only NICE uses 63 channels at 250 Hz; BraVL and ATM use the same 17 channels
  at 100 Hz as this project (UBP's input was not verified). Image encoders differ (NICE ViT-L/14,
  UBP RN50, ours ViT-B/32), and we average 2 subjects, so the comparison is indicative.

### Q3: decodability over time (`figures/timeres_matched_sub01.png`)

Sweep settings (all sub-01):
- PCA + ridge: 50 ms sliding windows in 10 ms steps (`results/timeres_ridge_sub01_seed0`).
- EEGNet (cosine loss): 100 ms windows in 50 ms steps (`results/timeres_eegnet_cosine_sub01_seed0`).
- Matched control: PCA + ridge at the same 100 ms / 50 ms windows
  (`results/timeres_ridge_win100_sub01_seed0`).

Findings:
- **Sliding windows.** Pre-stimulus windows sit at chance, which is the sanity check.
  Single-trial decoding rises from about 60 ms, peaks at about 100–200 ms, and is back near
  chance by about 450 ms. On repeat-averaged EEG, ridge peaks later, at about 250–300 ms
  (top-1 about 6.5% from one 50 ms window). With matched 100 ms windows, EEGNet (cosine)
  follows the same time course as ridge on single trials (onset ~50 ms, peak ~200 ms; peak
  top-1 2.2% vs 2.6%), but is clearly weaker on repeat-averaged EEG (top-5 peak 16.5% vs 27.5%)
  and fades sooner (after ~300 ms). Same timing, less accuracy.
- So the most informative period is about 80–400 ms after onset. The earliest part (about
  100–200 ms) carries the most information per window, and later activity adds information
  that complements it.

## 5. Neural-data analysis (`src/analysis.py`)

```
.venv/bin/python src/analysis.py --sub 1 2 --n_perm 1000      # ~7 min on CPU
```

All analyses use the PCA(1024) + ridge decoder trained on averaged repeats. Everything is
fitted on training data and scored on the 200 held-out test images. Category labels for the
test concepts are hand-labelled into 11 coarse groups in `data/test_categories.csv`, which you
can edit. Figures go to `figures/analysis/` and numbers to `results/analysis/summary.json`.

| figure | what it shows | result (sub-01 / sub-02) |
|---|---|---|
| `retrieval_sub-01.png` | seen image + top-5 decoded images, 10 random test images | Misses are usually plausible: spoon -> ladle, wok; radish -> other produce; bench -> cart, golf cart |
| `semantic.png` (a) | CLIP similarity between the seen image and the wrongly decoded one | 0.64 / 0.64 vs 0.55 for random pairs (Wilcoxon p < 1e-20) |
| `semantic.png` (b, c) | coarse-category accuracy (single trials) and confusion enrichment | Same-category hit 29.6% / 28.4% vs permutation chance 14% (p < 0.001). Still 2x chance when only misses are counted. Food, animal and clothing are best |
| `rsa_over_time.png` | Spearman correlation between the EEG RDM(t) and the CLIP / category / animacy RDMs | CLIP and category significant from ~50 ms (window centre; 50 ms windows smear onset earlier); peaks at ~200 and ~350 ms. **Animacy emerges later (~150 ms)** |

Interpretation: what the EEG carries is not only image identity but structured, semantic
information. The decoder's mistakes stay within category, and coarse category and animacy are
decodable well above chance. The time course follows the visual hierarchy: CLIP and category
structure appear first, and animacy appears about 100 ms later.

Method note: RSA removes the mean pattern across images before computing correlation
distances. Without that, the evoked response shared by all images dominates the RDM.

## 5b. Follow-up analyses (`src/followups.py`)

```
.venv/bin/python src/followups.py          # ~1 min; needs the ridge_avgtrain and eegnet_infonce_avgtrain runs
```

Running it writes `figures/analysis/followup_*.png` and `results/analysis/followups.json`;
these outputs are not kept in the repository.

| question | result |
|---|---|
| How does accuracy grow with the number of averaged test repeats? | Accuracy rises steeply up to ~16-32 repeats, then levels off (top-1: EEGNet 4.6% at 1 repeat -> 16.8% at 32 -> 17.1% at 80; ridge 3.3% -> 13.4% -> 13.4%). EEGNet is ahead at every k. Beyond ~32 repeats test-time noise is no longer the limit; the decoder is. |
| Is the semantic RSA signal just low-level image similarity? | Colour-thumbnail and edge-orientation RDMs are only weakly reflected in the EEG (peak ρ 0.03 / 0.05 vs 0.11 for CLIP). Regressing both out leaves CLIP, category and animacy almost unchanged (96-99% retained, 150-500 ms; same onsets). Caveat: these are simple descriptors, and they correlate weakly with the semantic models (ρ ≤ 0.08), so this rules out only these features. An early CNN layer would be a stronger control. |
| Which model differences are real? (paired over 200 test images, bootstrap CI, sign-flip permutation, Holm over 32 tests) | Significant: InfoNCE > MSE and > cosine for EEGNet (single top-5 +6 pt; avg top-5 +12 pt); InfoNCE EEGNet > ridge on single top-5 (+3.7 pt); averaged training helps averaged test (+8 pt ridge, +12 pt EEGNet top-5) and slightly hurts single trials. **Not significant:** best EEGNet vs best ridge with averaged training (avg top-1 +3.8 pt, CI -0.5..+8.0). |
| Which images are decodable, and why? (EEGNet-InfoNCE, per-image single-trial top-5 rate) | Difficulty is shared across subjects (Spearman ρ = 0.64, p < 0.001; within-subject reliability 0.94). It tracks the image's EEG split-half reliability (ρ ≈ 0.30 in both subjects) but not CLIP distinctiveness (ρ ≈ -0.05) or coarse category (Kruskal-Wallis p = 0.99). Easiest: meatloaf, omelet, baton, robot, seed. |

Interpretation:
- Decoding quality depends on how strongly and reliably an image drives the EEG. How unusual the image is in CLIP space does not matter.
- Because the same images are easy for both participants, the image, not the person, sets the difficulty.
- The deep-vs-linear gap is clear only for single trials. The loss effect (InfoNCE) is the robust model finding.

## 6. Notes

- If ridge sits exactly at chance (top-1 ~0.5%), suspect an image/trial ordering mismatch.
  If it is low and `collapse_cos` is near 1, check that `center_targets` is on.
- Validation uses 100 held-out training **concepts** (not images), so model selection measures
  generalisation to unseen concepts, the same way the test set does.
