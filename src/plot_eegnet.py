"""Simple left-to-right flowchart of the EEGNet-style CNN + projection head.

  python src/plot_eegnet.py      # -> figures/architecture_eegnet.png

Shapes match models.EEGNet(17, 100, 512, proj_hidden=512).
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import plots  # noqa: F401  (style)
from plots import INK, INK2, MUTED, save

IN_FILL, IN_EDGE = "#f1f1f1", "#7a7a7a"
CNN_FILL, CNN_EDGE = "#e3eefb", "#2a78d6"
HEAD_FILL, HEAD_EDGE = "#fdebe2", "#eb6834"

BLOCKS = [
    ("EEG input", "17 channels\n× 100 time points", "(1, 17, 100)", IN_FILL, IN_EDGE),
    ("Temporal conv", "16 filters, 1×25\nfrequency filters", "(16, 17, 100)", CNN_FILL, CNN_EDGE),
    ("Spatial conv", "17×1, 2 per filter\nchannel weights", "(32, 1, 50)", CNN_FILL, CNN_EDGE),
    ("Separable conv", "1×9 then 1×1\nmixes features", "(32, 1, 25)", CNN_FILL, CNN_EDGE),
    ("Projection head", "flatten 800\n→ 512 → 512", "(512,)", HEAD_FILL, HEAD_EDGE),
    ("CLIP embedding", "L2-normalised", "512-d", IN_FILL, IN_EDGE),
]


def main():
    n, W, H, gap = len(BLOCKS), 16, 7.5, 3.0
    total = n * (H + gap) - gap
    fig, ax = plt.subplots(figsize=(5.6, 9))
    ax.set_xlim(-6, W + 11)
    ax.set_ylim(-1, total + 1)
    ax.axis("off")

    for i, (title, sub, shape, fc, ec) in enumerate(BLOCKS):
        y = total - (i + 1) * H - i * gap          # bottom of box i (top to bottom)
        ax.add_patch(FancyBboxPatch((0, y), W, H, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.6, zorder=2))
        ax.text(W / 2, y + H - 2.0, title.replace("\n", " "), ha="center", va="center",
                fontsize=11.5, fontweight="bold", color=INK, zorder=3)
        ax.text(W / 2, y + 2.4, sub, ha="center", va="center", fontsize=9, color=INK2,
                linespacing=1.2, zorder=3)
        ax.text(W + 1.0, y + H / 2, shape, ha="left", va="center", fontsize=9, color=MUTED,
                family="monospace")
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((W / 2, y - 0.2), (W / 2, y - gap + 0.2),
                                         arrowstyle="-|>", mutation_scale=14, lw=1.5,
                                         color=INK2, zorder=1))

    # bracket left of the three conv blocks
    top = total - 1 * (H + gap)
    bot = total - 4 * H - 3 * gap
    ax.plot([-0.8, -1.6, -1.6, -0.8], [top, top, bot, bot], color=CNN_EDGE, lw=1.3)
    ax.text(-2.6, (top + bot) / 2, "EEGNet encoder", rotation=90, ha="center", va="center",
            fontsize=11, fontweight="bold", color=CNN_EDGE)
    save(fig, "figures", "architecture_eegnet.png")


if __name__ == "__main__":
    main()
