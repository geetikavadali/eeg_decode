"""Schematic overview of the best model (EEG encoder + frozen CLIP image encoder, contrastive
alignment, zero-shot retrieval), in a simple 'icon' style. No title/caption by design.

  python src/plot_schematic.py      # -> figures/architecture_schematic.png
"""
import glob

import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, RegularPolygon
from PIL import Image
from scipy.interpolate import CubicSpline

import plots  # noqa: F401  (style)
import matplotlib.pyplot as plt
from plots import INK, INK2, save

RED = "#d8312b"
GREY = "#9b9b9b"
GREY_D = "#7a7a7a"
EEG_ENC = "#7f95bf"
IMG_ENC = "#a89474"
FRAME = "#3d6a8f"
IMG = sorted(glob.glob("data/hf_download/images_set/test_images/00002_antelope/*.jpg"))[0]


def arrow(ax, p, q, color=INK, lw=1.4, ms=12, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0,
                                 shrinkB=0, zorder=4))


def head(ax, x0, y0, s):
    pts = np.array([(0.30, 0.00), (0.22, 0.20), (0.08, 0.42), (0.10, 0.70), (0.33, 0.95),
                    (0.62, 0.95), (0.80, 0.78), (0.83, 0.64), (0.93, 0.52), (0.85, 0.47),
                    (0.87, 0.40), (0.84, 0.35), (0.86, 0.30), (0.78, 0.24), (0.66, 0.22),
                    (0.64, 0.00)])
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    tt = np.linspace(0, t[-1], 300)
    xs, ys = CubicSpline(t, pts[:, 0])(tt), CubicSpline(t, pts[:, 1])(tt)
    ax.fill(x0 + s * xs, y0 + s * ys, color="white", zorder=2)
    ax.plot(x0 + s * xs, y0 + s * ys, color=INK, lw=1.3, zorder=3)
    ax.add_patch(Ellipse((x0 + 0.44 * s, y0 + 0.70 * s), 0.52 * s, 0.36 * s, fc="#f3c9c9",
                         ec=INK2, lw=0.9, zorder=3))
    rng = np.random.RandomState(3)
    for k in range(6):  # gyri
        u = np.linspace(0, 1, 40)
        cx = x0 + s * (0.22 + 0.44 * u)
        cy = y0 + s * (0.60 + 0.035 * k + 0.02 * np.sin(14 * u + rng.rand() * 6))
        ax.plot(cx, cy, color=INK2, lw=0.6, alpha=0.7, zorder=4)
    return x0 + 0.80 * s, y0 + 0.62 * s, (x0 + 0.40 * s, y0 + 0.95 * s)   # eye, top of head


def trapezoid(ax, x, y, w, h, color):
    ax.add_patch(Polygon([(x, y - h / 2), (x, y + h / 2), (x + w, y + 0.3 * h),
                          (x + w, y - 0.3 * h)], closed=True, fc=color, ec="none", zorder=3))


def tri(ax, x, y, r, color, z=3):
    ax.add_patch(RegularPolygon((x, y), 3, radius=r, orientation=0, fc=color, ec="none", zorder=z))


def dot(ax, x, y, r, color, z=3):
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=z))


def show_image(ax, x, y, w, h, frame=None):
    im = np.asarray(Image.open(IMG).convert("RGB"))
    ax.imshow(im, extent=[x, x + w, y, y + h], zorder=3, aspect="auto")
    if frame:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=frame,
                                    lw=2.5, zorder=4))


def main():
    fig, ax = plt.subplots(figsize=(15.5, 4.2))
    ax.set_xlim(0, 155)
    ax.set_ylim(0, 41)
    ax.set_aspect("equal")
    ax.axis("off")

    # --- person, EEG, stimulus
    eye_x, eye_y, top = head(ax, 1, 3, 24)
    ax.add_patch(Polygon([(eye_x, eye_y), (31, 21), (31, 7)], closed=True, fc="#cfcfcf",
                         ec="none", zorder=1))
    show_image(ax, 31, 7, 11, 13)
    ax.text(36.5, 21.8, "Visual stimulus", ha="center", va="bottom", fontsize=11, color=INK)

    ax.add_patch(FancyBboxPatch((25, 27), 19, 8, boxstyle="square,pad=0", fc="white", ec=GREY_D,
                                lw=0.8, zorder=2))
    u = np.linspace(0, 1, 200)
    for k, c in enumerate(["#4aa37a", "#e08a3c", "#4a7fc1"]):
        ax.plot(25.5 + 18 * u, 31 + 2.2 * np.sin(2 * np.pi * (3.2 * u + 0.25 * k)) *
                (0.8 + 0.2 * np.cos(9 * u + k)), color=c, lw=1.2, zorder=3)
    ax.text(34.5, 35.6, "Brain signals (EEG)", ha="center", va="bottom", fontsize=11, color=INK)
    ax.plot([top[0], top[0], 25], [top[1], 31, 31], color=INK, lw=1.2, zorder=1)

    # --- encoders -> feature space
    arrow(ax, (44.5, 31), (55, 31))
    arrow(ax, (42.5, 13.5), (55, 13.5))
    trapezoid(ax, 55, 31, 8, 9, EEG_ENC)
    trapezoid(ax, 55, 13.5, 8, 9, IMG_ENC)
    ax.text(59, 36, "EEG encoder\n(EEGNet)", ha="center", va="bottom", fontsize=10.5, color=INK,
            linespacing=1.1)
    ax.text(59, 18.6, "Image encoder\n(CLIP, frozen)", ha="center", va="bottom", fontsize=10.5,
            color=INK, linespacing=1.1)
    arrow(ax, (63, 31), (68.5, 31))
    arrow(ax, (63, 13.5), (68.5, 13.5))
    dot(ax, 71, 31, 2.3, GREY)
    tri(ax, 71, 13.2, 2.9, GREY)
    ax.text(71, 35.3, "Feature space", ha="center", va="bottom", fontsize=11, color=INK)

    # brace + label
    bx = 76
    yy = np.linspace(9.5, 34, 200)
    mid = (yy[0] + yy[-1]) / 2
    ax.plot(bx + 1.2 * (1 - np.abs(np.tanh((yy - mid) * 0.9))) +
            0.6 * (np.abs((yy - yy[0]) * (yy - yy[-1])) > 0) * 0, yy, color=INK, lw=1.2)
    ax.plot([bx, bx + 0.8], [yy[0], yy[0] - 0.4], color=INK, lw=1.2)
    ax.plot([bx, bx + 0.8], [yy[-1], yy[-1] + 0.4], color=INK, lw=1.2)
    ax.text(79.4, mid, "Feature embeddings", rotation=-90, ha="center", va="center", fontsize=11,
            color=INK)

    # --- shared CLIP space with contrastive alignment
    X0, Y0, W, H = 83, 5, 27, 29.5
    ax.add_patch(FancyBboxPatch((X0, Y0), W, H, boxstyle="round,pad=0,rounding_size=3.5",
                                fc="white", ec=FRAME, lw=2, zorder=2))
    rng = np.random.RandomState(7)
    for _ in range(22):
        x, y = X0 + 2.5 + rng.rand() * (W - 5), Y0 + 2.5 + rng.rand() * (H - 5)
        (dot if rng.rand() < 0.5 else tri)(ax, x, y, 0.95 if _ % 2 else 1.15, GREY, z=3)
    c, t = (89.5, 12.5), (102.5, 26.5)          # matched EEG (circle) / image (triangle)
    dot(ax, *c, 1.4, RED, z=6)
    tri(ax, *t, 1.75, RED, z=6)
    m = ((c[0] + t[0]) / 2, (c[1] + t[1]) / 2)
    arrow(ax, (c[0] + 1.3, c[1] + 1.4), (m[0] - 0.4, m[1] - 0.4), color=FRAME, lw=2.4, ms=14)
    arrow(ax, (t[0] - 1.3, t[1] - 1.4), (m[0] + 0.4, m[1] + 0.4), color=FRAME, lw=2.4, ms=14)
    ax.text(X0 + W / 2, 3.6, "Shared CLIP space", ha="center", va="top", fontsize=11, color=INK)

    # --- contrastive learning arrow
    arrow(ax, (110.8, 19.75), (118, 19.75))
    ax.text(114.4, 27.5, "Contrastive\nlearning", rotation=-90, ha="center", va="center",
            fontsize=10.5, color=INK, linespacing=1.1)
    ax.text(114.4, 12.5, "(InfoNCE)", rotation=-90, ha="center", va="center", fontsize=9.5,
            color=INK2)

    # --- decoding: retrieval among unseen images
    X1 = 119.5
    ax.add_patch(FancyBboxPatch((X1, Y0), W - 1, H, boxstyle="round,pad=0,rounding_size=3.5",
                                fc="white", ec=GREY_D, lw=1.6, zorder=2))
    rng = np.random.RandomState(11)
    for _ in range(16):
        x, y = X1 + 5.5 + rng.rand() * (W - 9), Y0 + 2.5 + rng.rand() * (H - 5)
        if abs(x - 135) < 4 and abs(y - 18) < 5:
            continue
        tri(ax, x, y, 1.15, GREY, z=3)
    q, hit = (136.8, 15.2), (133.2, 19.2)
    dot(ax, *q, 1.4, RED, z=6)
    tri(ax, *hit, 1.75, RED, z=6)
    arrow(ax, (q[0] - 0.9, q[1] + 1.0), (hit[0] + 0.9, hit[1] - 1.3), color=INK, lw=1.8, ms=12)
    ax.text(X1 + 2.4, Y0 + H / 2, "Matching", rotation=90, ha="center", va="center",
            fontsize=10.5, color=INK)

    # --- retrieved image
    show_image(ax, 145.5, 6, 9.2, 11, frame=RED)
    ax.add_patch(FancyArrowPatch(hit, (145.5, 13), arrowstyle="-|>", mutation_scale=11, lw=1.2,
                                 color=GREY_D, connectionstyle="arc3,rad=-0.35", shrinkA=4,
                                 shrinkB=0, zorder=5))
    ax.text(150.1, 18, "Retrieved\nimage", ha="center", va="bottom", fontsize=10.5, color=INK,
            linespacing=1.1)

    # bottom brace under decoding
    xb = np.linspace(X1, 155, 200)
    midx = (xb[0] + xb[-1]) / 2
    ax.plot(xb, 3.4 - 1.1 * (1 - np.abs(np.tanh((xb - midx) * 0.8))), color=INK, lw=1.2)
    ax.text(midx, 1.6, "Decoding: zero-shot image retrieval (200 unseen images)", ha="center",
            va="top", fontsize=10.5, color=INK)

    save(fig, "figures", "architecture_schematic.png")


if __name__ == "__main__":
    main()
