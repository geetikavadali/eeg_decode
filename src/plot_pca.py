"""What does the PCA step look like? (sub-01, repeat-averaged training EEG, as used by ridge)

  python src/plot_pca.py      # -> figures/pca_overview.png

(a) cumulative variance explained vs number of components (1024 kept)
(b) the first 4 components reshaped to channel x time ("eigen-ERPs")
(c) test images (repeat-averaged EEG) projected on PC1 / PC2, coloured animal vs not
"""
import numpy as np
import pandas as pd

import plots  # noqa: F401  (style)
import matplotlib.pyplot as plt
from dataset import build_splits
from models import PCAFeaturizer
from plots import INK, INK2, MUTED, SERIES, save

SUB, K = 1, 1024


def main():
    s = build_splits("data/processed", "data/clip_embeddings", SUB, average_train=True)
    x_tr = s["train"][0]                       # (n, 17, 100), z-scored
    x_te = s["test_avg"][0]                    # (200, 17, 100)
    C, T = x_tr.shape[1:]
    pca = PCAFeaturizer(K, whiten=False, seed=0).fit(x_tr).pca
    ch = np.load(f"data/processed/sub-{SUB:02d}/ch_names.npy").tolist()
    t_ms = np.load(f"data/processed/sub-{SUB:02d}/times.npy") * 1000

    # full spectrum (cheap: 1700 dims) for the curve
    flat = x_tr.reshape(len(x_tr), -1)
    ev = np.linalg.svd(flat - flat.mean(0), compute_uv=False) ** 2
    cum = np.cumsum(ev) / ev.sum()

    fig = plt.figure(figsize=(15, 8.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.45, wspace=0.3)

    # (a) variance curve
    ax = fig.add_subplot(gs[0, :2])
    n = np.arange(1, len(cum) + 1)
    ax.plot(n, 100 * cum, color=SERIES[0], lw=2)
    kept = 100 * cum[K - 1]
    ax.axvline(K, color=MUTED, ls="--", lw=1)
    ax.text(K + 25, 40, f"1024 kept\n= {kept:.0f}% of variance", color=INK2, fontsize=10,
            va="center")
    for k in (10, 100):
        ax.plot(k, 100 * cum[k - 1], "o", color=SERIES[1], ms=5)
        ax.text(k + 30, 100 * cum[k - 1] - 6, f"{k} PCs: {100 * cum[k - 1]:.0f}%", fontsize=9.5,
                color=INK2)
    ax.set(xlabel="number of components", ylabel="variance explained (%)",
           xlim=(0, len(cum)), ylim=(0, 102))
    ax.set_title(f"(a) Input: {C} channels × {T} time points = {C * T} numbers per trial",
                 loc="left", fontsize=11.5, color=INK)

    # (c) test-image projection
    ax = fig.add_subplot(gs[0, 2:])
    z = pca.transform(x_te.reshape(len(x_te), -1))[:, :2]
    cat = pd.read_csv("data/test_categories.csv")["category"].values
    animal = cat == "animal"
    ax.scatter(*z[~animal].T, s=22, color=MUTED, alpha=0.6, label="other objects", lw=0)
    ax.scatter(*z[animal].T, s=30, color=SERIES[1], label="animals", lw=0)
    ax.set(xlabel="PC1", ylabel="PC2")
    ax.legend(frameon=False, fontsize=9.5, loc="best")
    ax.set_title("(c) 200 unseen test images in PC1 / PC2 space", loc="left", fontsize=11.5,
                 color=INK)

    # (b) first 4 components as channel x time maps
    comps = pca.components_[:4].reshape(4, C, T)
    v = np.abs(comps).max()
    for i in range(4):
        ax = fig.add_subplot(gs[1, i])
        im = ax.imshow(comps[i], aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v,
                       extent=[t_ms[0], t_ms[-1] + 10, C - 0.5, -0.5])
        ax.axvline(0, color=INK, lw=0.8, ls=":")
        ax.set_title(f"PC{i + 1}  ({100 * pca.explained_variance_ratio_[i]:.1f}% var)",
                     fontsize=10.5, color=INK)
        ax.set_xlabel("time (ms)")
        ax.set_yticks(range(C))
        ax.set_yticklabels(ch if i == 0 else [], fontsize=6.5)
        ax.grid(False)
    fig.text(0.125, 0.475, "(b) First four components = typical channel × time patterns "
             "(red/blue = opposite sign)", fontsize=11.5, color=INK)
    cax = fig.add_axes([0.915, 0.11, 0.008, 0.3])
    fig.colorbar(im, cax=cax).set_ticks([])
    save(fig, "figures", "pca_overview.png")
    print(f"kept={kept:.1f}%  10PC={100*cum[9]:.1f}%  100PC={100*cum[99]:.1f}%  "
          f"ratio1-4={pca.explained_variance_ratio_[:4].round(3)}  n_train={len(x_tr)}")


if __name__ == "__main__":
    main()
