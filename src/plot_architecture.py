"""Flowchart of the best model: EEGNet + projection head, InfoNCE loss, averaged-repeat training.

  python src/plot_architecture.py      # -> figures/architecture_best_model.png

Shapes / parameter counts match models.EEGNet(17, 100, 512, proj_hidden=512).
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import plots  # noqa: F401  (style)
from plots import INK, INK2, MUTED, save

EEG_FILL, EEG_EDGE = "#e3eefb", "#2a78d6"
IMG_FILL, IMG_EDGE = "#fdebe2", "#eb6834"
CMP_FILL, CMP_EDGE = "#e2f5ec", "#1baf7a"
GRP_EDGE = "#86b6ef"


def box(ax, x, y, w, h, title, lines=(), fill=EEG_FILL, edge=EEG_EDGE, shape=None):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fill, ec=edge, lw=1.4, zorder=2))
    n = len(lines)
    ty = y + (0.95 * n) if n else y
    ax.text(x, ty + 0.4, title, ha="center", va="center", fontsize=10.5, fontweight="bold",
            color=INK, zorder=3)
    for i, ln in enumerate(lines):
        ax.text(x, ty - 2.0 * (i + 1) + 0.4, ln, ha="center", va="center", fontsize=8.3,
                color=INK2, zorder=3)
    if shape:
        ax.text(x + w / 2 + 1.0, y, shape, ha="left", va="center", fontsize=8, color=MUTED,
                family="monospace", zorder=3)


def arrow(ax, p, q, label=None, color=INK2, rad=0.0, lx=0, ly=0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.3, color=color,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1, shrinkA=2, shrinkB=2))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=8, color=MUTED,
                ha="center", va="center", style="italic",
                bbox=dict(fc=plots.SURFACE, ec="none", pad=1))


def main():
    fig, ax = plt.subplots(figsize=(12.5, 12))
    ax.set_xlim(0, 100)
    ax.set_ylim(-5.5, 103)
    ax.axis("off")

    A, B, W = 30, 80, 38   # column centres, EEG box width

    # ---------------- EEG path
    box(ax, A, 96, W, 6.5, "EEG response to one image",
        ["17 posterior channels × 100 samples (100 Hz, −200…790 ms)"], shape="(17, 100)")
    box(ax, A, 86, W, 6.5, "Average repeats (4 train / 80 test), z-score",
        ["per-channel mean/std from the training split only"], shape="(17, 100)")

    # EEGNet group
    ax.add_patch(FancyBboxPatch((A - W / 2 - 2.5, 41.2), W + 5, 38.2,
                                boxstyle="round,pad=0.3,rounding_size=1.5", fc="none",
                                ec=GRP_EDGE, lw=1.2, ls="--", zorder=1))
    ax.text(A - W / 2 - 1.5, 78, "EEGNet encoder  (≈2.4k parameters)", fontsize=9,
            color=EEG_EDGE, fontweight="bold", ha="left", va="center")
    box(ax, A, 70, W, 6.5, "① Temporal convolution",
        ["16 filters, kernel 1×25 (250 ms) + BatchNorm", "learns frequency-like filters"],
        shape="(16, 17, 100)")
    box(ax, A, 58.5, W, 6.5, "② Depthwise spatial convolution",
        ["kernel 17×1, 2 per filter → 32 maps", "BN · ELU · AvgPool ÷2 · Dropout 0.5"],
        shape="(32, 1, 50)")
    box(ax, A, 47, W, 6.5, "③ Separable convolution",
        ["depthwise 1×9 + pointwise 1×1 → 32 maps", "BN · ELU · AvgPool ÷2 · Dropout 0.5"],
        shape="(32, 1, 25)")
    box(ax, A, 34, W, 6.5, "Projection head  (≈673k parameters)",
        ["flatten 800 → Linear 512 → GELU → Dropout 0.5", "→ Linear 512"], shape="(512,)")
    box(ax, A, 23, W, 4.8, "Predicted embedding  ŷ", ["L2-normalised"])

    for y0, y1 in [(92.2, 89.8), (82.2, 73.8), (66.2, 62.3), (54.7, 50.8), (43.2, 37.8),
                   (30.2, 25.8)]:
        arrow(ax, (A, y0), (A, y1))

    # ---------------- image path
    box(ax, B, 96, 30, 6.5, "Image the person saw", ["THINGS image (one of 16,540 / 200)"],
        fill=IMG_FILL, edge=IMG_EDGE)
    box(ax, B, 80, 30, 8.5, "CLIP ViT-B/32 image encoder",
        ["frozen, OpenAI weights", "embeddings precomputed once"], fill=IMG_FILL, edge=IMG_EDGE)
    box(ax, B, 64, 30, 6.5, "Centre on training mean",
        ["removes shared CLIP direction", "(fixes “hubness” collapse)"], fill=IMG_FILL, edge=IMG_EDGE)
    box(ax, B, 23, 30, 4.8, "Target embedding  y", ["512-d, L2-normalised"],
        fill=IMG_FILL, edge=IMG_EDGE)
    arrow(ax, (B, 92.2), (B, 84.8))
    arrow(ax, (B, 75.2), (B, 67.8))
    arrow(ax, (B, 60.2), (B, 25.9), label="no gradient flows here", ly=8)

    # ---------------- comparison
    box(ax, 55, 11.5, 34, 6.5, "Cosine similarity in CLIP space",
        ["sim(ŷᵢ, yⱼ) for every EEG trial i and image j"], fill=CMP_FILL, edge=CMP_EDGE)
    arrow(ax, (A + 4, 20.4), (47, 15.2), rad=0.15)
    arrow(ax, (B - 4, 20.4), (63, 15.2), rad=-0.15)

    box(ax, 22, -0.5, 38, 6.5, "Training: symmetric InfoNCE",
        ["pick the right image among the 256 in the batch", "learnable temperature (init 0.07) · AdamW · early stop"],
        fill=CMP_FILL, edge=CMP_EDGE)
    box(ax, 82, -0.5, 30, 6.5, "Test: zero-shot retrieval",
        ["rank 200 unseen images", "→ top-1 / top-5 accuracy"], fill=CMP_FILL, edge=CMP_EDGE)
    arrow(ax, (46, 7.9), (32, 3.2), rad=0.1)
    arrow(ax, (64, 7.9), (76, 3.2), rad=-0.1)

    ax.text(0.5, 102.5, "Best model: EEGNet + projection head, contrastive (InfoNCE) training on "
            "repeat-averaged EEG", fontsize=12.5, fontweight="bold", color=INK, ha="left")
    ax.text(0.5, 100.3, "17.1% top-1 / 45.3% top-5 on 200 unseen images (repeat-averaged test "
            "EEG; chance 0.5% / 2.5%). Right of each box: output shape (maps, channels, time).",
            fontsize=9, color=INK2, ha="left")
    save(fig, "figures", "architecture_best_model.png")


if __name__ == "__main__":
    main()
