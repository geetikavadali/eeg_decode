"""Load the preprocessed THINGS-EEG2 release, reduce it, and save compact float32 .npy files.

Reductions (all optional, defaults suit a CPU-only run):
  --channels posterior17   keep the 17 occipito-parietal channels (or 'all', or a name list)
  --tmin/--tmax            crop the epoch, in ms (default: keep everything, e.g. -200..800)
  --resample 100           target sampling rate in Hz (0 = keep original, usually 250 Hz)
  --train_frac 0.5         keep a fixed fraction of each concept's 10 training images

Per subject we save, under <out>/sub-XX/:
  train_eeg.npy : (n_img, n_rep, C, T)  float32  (normalisation is done in dataset.py, train-only)
  test_eeg.npy  : (200, n_rep, C, T)    float32
  times.npy (seconds), ch_names.npy
and <out>/train_keep_idx.npy (shared by all subjects).

Usage:
  python src/preprocess.py --root data/things_eeg2 --subjects 1 2 --out data/processed
"""
import argparse
import os
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

POSTERIOR17 = ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
               "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2"]


def load_subject(root, sub):
    d = os.path.join(root, f"sub-{sub:02d}")
    tr = np.load(os.path.join(d, "preprocessed_eeg_training.npy"), allow_pickle=True)
    if isinstance(tr, np.ndarray):
        tr = tr.item()

    te = np.load(os.path.join(d, "preprocessed_eeg_test.npy"), allow_pickle=True)
    if isinstance(te, np.ndarray):
        te = te.item()
    return tr, te


def reduce_array(x, ch_idx, t_mask, up, down, chunk=1000):
    """x: (n_img, n_rep, C, T) -> float32 (n_img, n_rep, C', T'), processed in chunks of images
    so the float32 copy never has to coexist with a full float64 copy of the reduced array."""
    out = []
    for i in range(0, len(x), chunk):
        c = np.asarray(x[i:i + chunk])[:, :, ch_idx, :][..., t_mask].astype(np.float32)
        if up != down:
            c = resample_poly(c, up, down, axis=-1).astype(np.float32)
        out.append(c)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--subjects", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--channels", nargs="+", default=["posterior17"],
                    help="'posterior17', 'all', or explicit channel names")
    ap.add_argument("--tmin", type=float, default=None, help="ms, inclusive")
    ap.add_argument("--tmax", type=float, default=None, help="ms, exclusive")
    ap.add_argument("--resample", type=float, default=100.0, help="Hz; 0 = keep original rate")
    ap.add_argument("--train_frac", type=float, default=1.0,
                    help="fraction of training images to keep (same number per concept)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    keep_idx = None

    for sub in args.subjects:
        tr, te = load_subject(args.root, sub)
        x_tr, x_te = tr["preprocessed_eeg_data"], te["preprocessed_eeg_data"]
        times = np.asarray(tr["times"], dtype=np.float64)
        names = [str(c) for c in tr["ch_names"]]
        print(f"sub-{sub:02d}: raw train {x_tr.shape} ({x_tr.dtype}), test {x_te.shape}, "
              f"{len(names)} channels, times {times.min():.3f}..{times.max():.3f} s")

        # channels
        if args.channels == ["all"]:
            wanted = names
        elif args.channels == ["posterior17"]:
            wanted = POSTERIOR17
        else:
            wanted = args.channels
        missing = [c for c in wanted if c not in names]
        if missing:
            print(f"  WARNING: channels not found and skipped: {missing}")
        ch_idx = [names.index(c) for c in wanted if c in names]
        if not ch_idx:
            raise SystemExit(f"none of the requested channels exist; file has: {names}")
        kept_names = [names[i] for i in ch_idx]

        # time crop (ms) and resampling
        t_ms = times * 1000.0
        t_mask = np.ones(len(times), bool)
        if args.tmin is not None:
            t_mask &= t_ms >= args.tmin - 1e-6
        if args.tmax is not None:
            t_mask &= t_ms < args.tmax - 1e-6
        orig_hz = round(1.0 / float(np.median(np.diff(times))))
        if args.resample and abs(args.resample - orig_hz) > 1e-6:
            fr = Fraction(args.resample / orig_hz).limit_denominator(100)
            up, down = fr.numerator, fr.denominator
        else:
            up = down = 1
        new_hz = orig_hz * up / down

        # training-image subset (shared across subjects)
        if keep_idx is None:
            n_img = x_tr.shape[0]
            if args.train_frac < 1.0:
                per_concept = 10
                k = max(1, int(round(per_concept * args.train_frac)))
                keep_idx = np.concatenate([
                    c * per_concept + np.sort(rng.choice(per_concept, k, replace=False))
                    for c in range(n_img // per_concept)])
            else:
                keep_idx = np.arange(n_img)
            np.save(os.path.join(args.out, "train_keep_idx.npy"), keep_idx)
            print(f"  keeping {len(keep_idx)} / {n_img} training images")

        tr_red = reduce_array(x_tr[keep_idx] if len(keep_idx) < len(x_tr) else x_tr,
                              ch_idx, t_mask, up, down)
        te_red = reduce_array(x_te, ch_idx, t_mask, up, down)
        n_t = tr_red.shape[-1]
        new_times = times[t_mask][0] + np.arange(n_t) / new_hz
        print(f"  -> train {tr_red.shape}, test {te_red.shape} @ {new_hz:g} Hz, "
              f"times {new_times[0]:.3f}..{new_times[-1]:.3f} s, "
              f"{tr_red.nbytes / 1e9:.2f} GB train")

        sd = os.path.join(args.out, f"sub-{sub:02d}")
        os.makedirs(sd, exist_ok=True)
        np.save(os.path.join(sd, "train_eeg.npy"), tr_red)
        np.save(os.path.join(sd, "test_eeg.npy"), te_red)
        np.save(os.path.join(sd, "times.npy"), new_times)
        np.save(os.path.join(sd, "ch_names.npy"), np.asarray(kept_names))
        del tr, te, x_tr, x_te, tr_red, te_red


if __name__ == "__main__":
    main()
