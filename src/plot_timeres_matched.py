"""Ridge vs EEGNet time course with MATCHED windows (100 ms, 50 ms step, sub-01).
Ridge 50 ms / 10 ms shown faintly for reference.

  python src/plot_timeres_matched.py   # -> figures/timeres_matched_sub01.png
"""
import json

import numpy as np

import plots  # noqa: F401  (style)
import matplotlib.pyplot as plt
from plots import INK, INK2, MUTED, SERIES, save

RUNS = [  # (dir, label, color, style)
    ("timeres_ridge_sub01_seed0", "PCA + ridge, 50 ms windows", MUTED, dict(lw=1.2, alpha=0.6, ls="--")),
    ("timeres_ridge_win100_sub01_seed0", "PCA + ridge, 100 ms windows", SERIES[0], dict(lw=2.2, marker="o", ms=4)),
    ("timeres_eegnet_cosine_sub01_seed0", "EEGNet (cosine), 100 ms windows", SERIES[1], dict(lw=2.2, marker="o", ms=4)),
]
PANELS = [("test_single", "top1", "Single trial · top-1", 0.5),
          ("test_avg", "top1", "Repeat-averaged · top-1", 0.5),
          ("test_avg", "top5", "Repeat-averaged · top-5", 2.5)]


def load(name):
    return json.load(open(f"results/{name}/timeres_sliding.json"))["windows"]


def main():
    data = {r[0]: load(r[0]) for r in RUNS}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharex=True)
    for ax, (split, met, title, chance) in zip(axes, PANELS):
        for name, label, col, sty in RUNS:
            w = data[name]
            c = np.array([r["center"] for r in w])
            y = 100 * np.array([r[split][met] for r in w])
            ax.plot(c, y, color=col, label=label, **sty)
            if "ci" not in name and sty.get("marker"):
                ci = 100 * np.array([r[split][f"{met}_ci"] for r in w])
                ax.fill_between(c, ci[:, 0], ci[:, 1], color=col, alpha=0.12, lw=0)
        ax.axhline(chance, color=INK2, lw=0.9, ls=":")
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK)
        ax.set_xlabel("window centre (ms)")
        ax.set_ylabel("accuracy (%)")
        ax.text(-195, chance, "chance", ha="left", va="bottom", fontsize=8.5, color=MUTED)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    save(fig, "figures", "timeres_matched_sub01.png")

    # numbers for the summary
    for name, label, *_ in RUNS:
        w = data[name]
        for split, met in [("test_single", "top1"), ("test_avg", "top1"), ("test_avg", "top5")]:
            y = np.array([r[split][met] for r in w])
            i = y.argmax()
            print(f"{label:34s} {split:11s} {met}: peak {100*y[i]:.1f}% at {w[i]['center']:.0f} ms")


if __name__ == "__main__":
    main()
