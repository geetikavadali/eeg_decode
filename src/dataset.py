"""Data loading, concept-disjoint splits, time windowing, normalisation.

Key design points
- Validation split is by CONCEPT (not by image), so val measures generalisation to unseen
  concepts, like the real test set does.
- Normalisation statistics (per channel mean/std) come from the training split only.
- `window_ms=(start, end)` crops the time axis relative to stimulus onset (half-open, ms).
- `average_train` averages the repeats of each training image (higher SNR, fewer samples).
- `build_splits(..., data=...)` accepts a pre-loaded subject dict so time-resolved sweeps
  load the EEG from disk only once.
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset

IMGS_PER_CONCEPT = 10


def load_subject(proc_root, sub):
    d = os.path.join(proc_root, f"sub-{sub:02d}")
    return dict(
        train=np.load(os.path.join(d, "train_eeg.npy")),   # (n_img, n_rep, C, T)
        test=np.load(os.path.join(d, "test_eeg.npy")),     # (200, n_rep, C, T)
        times=np.load(os.path.join(d, "times.npy")),       # (T,) seconds
    )


def time_crop(x, times, window_ms):
    """x: (..., T). window_ms = (start_ms, end_ms); `times` are in seconds."""
    if window_ms is None:
        return x
    t_ms = np.asarray(times) * 1000.0
    m = (t_ms >= window_ms[0] - 1e-6) & (t_ms < window_ms[1] - 1e-6)
    if m.sum() == 0:
        raise ValueError(f"empty window {window_ms}; times span {t_ms.min()}..{t_ms.max()} ms")
    return x[..., m]


def concept_split(n_images, val_concepts=100, seed=0, imgs_per_concept=IMGS_PER_CONCEPT):
    """Return (train_img_idx, val_img_idx) with disjoint concepts.

    Assumes images are ordered concept-by-concept (10 per concept).
    """
    n_concepts = n_images // imgs_per_concept
    val_concepts = min(val_concepts, max(1, n_concepts // 5))
    rng = np.random.RandomState(seed)
    val_c = rng.choice(n_concepts, val_concepts, replace=False)
    is_val = np.zeros(n_concepts, bool)
    is_val[val_c] = True
    img_is_val = np.repeat(is_val, imgs_per_concept)
    idx = np.arange(n_images)
    return idx[~img_is_val], idx[img_is_val]


def flatten_trials(eeg, emb, average_repeats=False):
    """eeg: (n_img, n_rep, C, T); emb: (n_img, D).

    Returns x (N, C, T), y (N, D), img_id (N,) where N = n_img*n_rep (or n_img if averaged).
    img_id indexes the image within this subset (0..n_img-1).
    """
    n_img, n_rep, C, T = eeg.shape
    if average_repeats:
        return eeg.mean(1), emb, np.arange(n_img)
    x = eeg.reshape(n_img * n_rep, C, T)
    y = np.repeat(emb, n_rep, axis=0)
    ids = np.repeat(np.arange(n_img), n_rep)
    return x, y, ids


class Normalizer:
    """Per-channel standardisation fitted on training data only."""

    def fit(self, x):  # x: (N, C, T)
        self.mean = x.mean(axis=(0, 2), keepdims=True)
        self.std = x.std(axis=(0, 2), keepdims=True) + 1e-8
        return self

    def __call__(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)


class EEGDataset(Dataset):
    """Holds (x, y[, img_id]) as tensors. x can be (N, C, T) or (N, K) PCA features."""

    def __init__(self, x, y, img_id=None):
        self.x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
        self.img_id = None if img_id is None else torch.from_numpy(np.asarray(img_id, dtype=np.int64))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        if self.img_id is None:
            return self.x[i], self.y[i]
        return self.x[i], self.y[i], self.img_id[i]


def build_splits(proc_root, emb_root, sub, window_ms=None, average_train=False,
                 val_concepts=100, seed=0, keep_idx_path=None, data=None, center_targets=True):
    """Build normalised train/val/test arrays for one subject.

    Returns a dict with:
      train       (x, y, img_id)  single-trial (or repeat-averaged if average_train)
      val         (x, y, img_id)  single-trial, unseen concepts
      val_cand    (n_val_img, D)  candidate embeddings for val retrieval (img_id indexes these)
      test_single (x, img_id)     every single test trial; img_id in 0..199
      test_avg    (x,)            repeat-averaged test EEG, row i <-> test image i
      test_emb    (200, D)        candidate embeddings for test retrieval
      norm        the fitted Normalizer
    """
    d = data if data is not None else load_subject(proc_root, sub)
    train_emb = np.load(os.path.join(emb_root, "train_emb.npy"))
    test_emb = np.load(os.path.join(emb_root, "test_emb.npy"))

    keep_idx_path = keep_idx_path or os.path.join(proc_root, "train_keep_idx.npy")
    if os.path.exists(keep_idx_path):
        train_emb = train_emb[np.load(keep_idx_path)]
    assert len(train_emb) == d["train"].shape[0], (
        f"embedding count {len(train_emb)} != EEG images {d['train'].shape[0]} "
        "(subset indices or image ordering mismatch)")
    assert len(test_emb) == d["test"].shape[0], (
        f"test embedding count {len(test_emb)} != test EEG images {d['test'].shape[0]}")

    tr_eeg = time_crop(d["train"], d["times"], window_ms)
    te_eeg = time_crop(d["test"], d["times"], window_ms)

    tr_idx, va_idx = concept_split(len(tr_eeg), val_concepts, seed)

    # Centre all CLIP embeddings on the TRAINING-split mean. CLIP vectors share a large common
    # component; without centring, predictions collapse onto it (collapse_cos ~0.98) and the same
    # few "hub" candidates win for every trial, hiding most of the decodable signal.
    if center_targets:
        mu = train_emb[tr_idx].mean(0, keepdims=True)
        train_emb, test_emb = train_emb - mu, test_emb - mu

    x_tr, y_tr, id_tr = flatten_trials(tr_eeg[tr_idx], train_emb[tr_idx], average_train)
    x_va, y_va, id_va = flatten_trials(tr_eeg[va_idx], train_emb[va_idx], False)

    norm = Normalizer().fit(x_tr)
    x_tr, x_va = norm(x_tr), norm(x_va)

    te_single, _, id_te = flatten_trials(te_eeg, test_emb, False)
    te_single = norm(te_single)
    te_avg = norm(te_eeg.mean(1))

    return dict(
        train=(x_tr, y_tr, id_tr),
        val=(x_va, y_va, id_va),
        val_cand=train_emb[va_idx],
        test_single=(te_single, id_te),
        test_avg=(te_avg,),
        test_emb=test_emb,
        norm=norm,
    )
