"""Figures for the EEG -> CLIP decoding project.

  python src/plots.py --results results --out figures                      # everything available
  python src/plots.py --which timeres bars --metric top5
  python src/plots.py --which sim retrieval concepts --run eegnet_infonce_sub01_seed0 \
        --image_root data/images --emb_root data/clip_embeddings

Figures (written as PNG to --out)
  timeres_<mode>.png  accuracy vs time after onset, single-trial and repeat-averaged   (Q3)
  bars.png            top-1 / top-5 per model+loss, mean over subjects/seeds           (Q1, Q2)
  sim_<run>.png       200x200 cosine-similarity matrix, predicted vs true embeddings
  train_curves.png    validation 2-way accuracy and relative training loss per epoch
  retrieval_<run>.png EEG -> top-5 retrieved images (needs --image_root)
  concepts_<run>.png  best / worst decoded concepts (needs --emb_root with test_concepts.npy)

Colours follow the entity (model+loss) via a fixed map, never its rank in the current plot.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from evaluate import per_trial_ranks, similarity

# ----------------------------------------------------------------------------- style
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, GOOD = "#e1e0d9", "#c3c2b7", "#0ca30c"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])

# fixed entity -> colour; anything not listed is neutral gray (never a generated hue)
ENTITY_ORDER = ["ridge", "pca_mlp_mse", "eegnet_mse", "eegnet_cosine", "eegnet_infonce",
                "pca_mlp_cosine", "eegnet_mse_cos", "pca_mlp_infonce", "eegnet_mse_infonce"]
ENTITY_COLOR = dict(zip(ENTITY_ORDER, SERIES))   # entries beyond len(SERIES) fall back to gray
# left-to-right order in bars.png: simple -> complex, averaged-training models last
BAR_ORDER = ["ridge", "pca_mlp_mse", "pca_mlp_cosine", "eegnet_mse", "eegnet_cosine",
             "eegnet_infonce", "ridge_avgtrain", "eegnet_infonce_avgtrain"]

NICE = {"ridge": "PCA + ridge", "pca_mlp": "PCA + MLP", "eegnet": "EEGNet"}
LOSS_NICE = {"mse": "MSE", "cosine": "cosine", "mse_cos": "MSE+cos", "infonce": "InfoNCE"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "font.family": "sans-serif", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 130,
})


def label_of(cfg):
    lab = cfg["model"] + ("" if cfg["model"] == "ridge" else f"_{cfg['loss']}")
    if cfg.get("average_train"):
        lab += "_avgtrain"
    return lab


def nice(label):
    base = label.replace("_avgtrain", "")
    for m in ("pca_mlp", "eegnet", "ridge"):
        if base.startswith(m):
            loss = base[len(m) + 1:]
            s = NICE[m] + (f" ({LOSS_NICE.get(loss, loss)})" if loss else "")
            return s + (" [avg-train]" if label.endswith("_avgtrain") else "")
    return label


def color_of(label):
    return ENTITY_COLOR.get(label, MUTED)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# ----------------------------------------------------------------------------- loading
def load_results(root):
    runs = []
    for p in sorted(glob.glob(os.path.join(root, "*", "result.json"))):
        with open(p) as f:
            r = json.load(f)
        r["_dir"] = os.path.dirname(p)
        runs.append(r)
    return runs


def load_timeres(root):
    out = []
    for p in sorted(glob.glob(os.path.join(root, "*", "timeres_*.json"))):
        with open(p) as f:
            out.append(json.load(f))
    return out


# ----------------------------------------------------------------------------- time curves
def plot_timeres(root, out, metric="top1"):
    tr = load_timeres(root)
    if not tr:
        print("no timeres_*.json found - skipping time curves")
        return
    chance = {"top1": 1 / 200, "top5": 5 / 200, "two_way": 0.5}[metric]
    ylab = {"top1": "top-1 accuracy", "top5": "top-5 accuracy", "two_way": "2-way accuracy"}[metric]

    for mode in sorted({t["mode"] for t in tr}):
        groups = defaultdict(list)
        for t in tr:
            if t["mode"] == mode:
                groups[label_of(t["config"])].append(t)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, key, title in zip(axes, ("test_single", "test_avg"),
                                  ("Single-trial test EEG", "Repeat-averaged test EEG")):
            for lab in [l for l in ENTITY_ORDER if l in groups] + \
                       sorted(l for l in groups if l not in ENTITY_ORDER):
                runs = groups[lab]
                n_w = min(len(r["windows"]) for r in runs)
                xs = np.array([w["end" if mode == "cumulative" else "center"]
                               for w in runs[0]["windows"][:n_w]])
                ys = np.array([[w[key][metric] for w in r["windows"][:n_w]] for r in runs])
                m = ys.mean(0)
                if len(runs) > 1:
                    lo, hi = m - ys.std(0), m + ys.std(0)
                else:
                    ci = np.array([w[key][f"{metric}_ci"] for w in runs[0]["windows"][:n_w]])
                    lo, hi = ci[:, 0], ci[:, 1]
                c = color_of(lab)
                ax.fill_between(xs, lo, hi, color=c, alpha=0.15, linewidth=0)
                w_lab = f", {runs[0]['win']:g} ms windows" if mode == "sliding" and runs[0].get("win") else ""
                ax.plot(xs, m, color=c, linewidth=2, label=f"{nice(lab)}{w_lab} (n={len(runs)})")
            ax.axhline(chance, color=MUTED, linestyle="--", linewidth=1)
            ax.text(ax.get_xlim()[1], chance, " chance", color=MUTED, va="bottom", ha="right",
                    fontsize=8)
            ax.axvline(0, color=AXIS, linewidth=1)
            ax.set_title(title, loc="left", fontsize=10.5, color=INK)
            ax.set_xlabel("window centre (ms after onset)" if mode == "sliding"
                          else "window end (ms after onset; window starts at 0)")
        axes[0].set_ylabel(ylab)
        axes[0].legend(loc="upper left", fontsize=8.5)
        note = "shaded = ±1 s.d. across subjects/seeds" if any(len(v) > 1 for v in groups.values()) \
            else "shaded = 95% bootstrap CI over test trials"
        sub = f"{mode} windows"
        fig.suptitle(f"Decodability over time - {sub}", x=0.01, ha="left", fontsize=12)
        fig.text(0.01, -0.02, note, color=MUTED, fontsize=8)
        save(fig, out, f"timeres_{mode}.png")


# ----------------------------------------------------------------------------- bars
def plot_bars(runs, out):
    if not runs:
        print("no result.json found - skipping bars")
        return
    groups = defaultdict(list)
    for r in runs:
        if r["config"].get("window_ms") is None:
            groups[label_of(r["config"])].append(r)
    order = BAR_ORDER + ENTITY_ORDER
    labs = [l for l in dict.fromkeys(order) if l in groups] + \
        sorted(l for l in groups if l not in order)
    if not labs:
        print("only windowed runs found - skipping bars")
        return

    fig, axes = plt.subplots(2, 1, figsize=(max(11, 1.45 * len(labs)), 8))
    x = np.arange(len(labs))
    w = 0.36
    n_plain = sum(not l.endswith("_avgtrain") for l in labs)
    for ax, key, title in zip(axes, ("test_single", "test_avg"),
                              ("Single-trial test EEG", "Repeat-averaged test EEG")):
        for j, (metric, col, off) in enumerate((("top1", SERIES[0], -w / 2), ("top5", SERIES[2], w / 2))):
            vals, errs = [], []
            for lab in labs:
                v = np.array([r[key][metric] for r in groups[lab]])
                vals.append(v.mean())
                if len(v) > 1:
                    errs.append(v.std())
                else:
                    lo, hi = groups[lab][0][key][f"{metric}_ci"]
                    errs.append((hi - lo) / 2)
            ax.bar(x + off, vals, w - 0.04, color=col, label=metric.replace("top", "top-"),
                   yerr=errs, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
            for xi, v, e in zip(x + off, vals, errs):
                ax.text(xi, v + e + 0.004, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5,
                        color=INK2)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.axhline(1 / 200, color=MUTED, linestyle="--", linewidth=1)
        ax.axhline(5 / 200, color=MUTED, linestyle=":", linewidth=1)
        if 0 < n_plain < len(labs):   # separate the averaged-training models
            ax.axvline(n_plain - 0.5, color=AXIS, linewidth=1)
            ax.text(n_plain - 0.42, ax.get_ylim()[1] * 0.97, "trained on averaged repeats →",
                    fontsize=8.5, color=INK2, va="top")
        ax.set_xticks(x)
        ax.set_xticklabels([nice(l).replace(" (", "\n(").replace(" [avg-train]", "\navg-train")
                            for l in labs], fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_ylabel("200-way retrieval accuracy")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", fontsize=9)
    n_runs = {l: len(groups[l]) for l in labs}
    err = "±1 s.d. across subjects/seeds" if max(n_runs.values()) > 1 else "95% bootstrap CI"
    fig.suptitle("Zero-shot decoding accuracy (dashed = top-1 chance, dotted = top-5 chance)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.text(0.01, -0.01, f"error bars: {err}; runs per bar: " +
             ", ".join(f"{nice(l)}={n}" for l, n in n_runs.items()), color=MUTED, fontsize=8,
             wrap=True)
    save(fig, out, "bars.png")


# ----------------------------------------------------------------------------- run-specific
def pick_run(runs, name=None):
    cands = [r for r in runs if r["config"].get("window_ms") is None]
    if name:
        for r in runs:
            if r["name"] == name:
                return r
        raise SystemExit(f"run '{name}' not found")
    if not cands:
        return None
    return max(cands, key=lambda r: r["test_avg"]["top1"])


def plot_sim(run, out):
    d = np.load(os.path.join(run["_dir"], "preds.npz"))
    sim = similarity(d["pred_avg"], d["cand_te"])
    fig, ax = plt.subplots(figsize=(5.6, 5))
    im = ax.imshow(sim, cmap=SEQ, aspect="equal")
    ax.grid(False)
    ax.set_xlabel("true image embedding (test image index)")
    ax.set_ylabel("predicted embedding from repeat-averaged EEG")
    ax.set_title(f"{run['name']}\ntop-1 {run['test_avg']['top1']:.3f}, "
                 f"top-5 {run['test_avg']['top5']:.3f}", loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("cosine similarity", color=INK2)
    save(fig, out, f"sim_{run['name']}.png")


def plot_train_curves(runs, out):
    rs = [r for r in runs if r["config"]["model"] != "ridge" and r["history"]]
    if not rs:
        print("no torch runs with history - skipping training curves")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    seen = set()
    for r in rs:
        lab = label_of(r["config"])
        h = r["history"]
        ep = [e["epoch"] for e in h]
        c = color_of(lab)
        tl = np.array([e["train_loss"] for e in h])
        kw = dict(color=c, linewidth=1.4, alpha=0.8)
        name = nice(lab) if lab not in seen else None
        seen.add(lab)
        axes[0].plot(ep, [e["val_two_way"] for e in h], label=name, **kw)
        axes[1].plot(ep, tl / tl[0], **kw)
    axes[0].set_title("Validation 2-way accuracy (unseen concepts, single trial)", loc="left", fontsize=10.5)
    axes[1].set_title("Training loss relative to epoch 1", loc="left", fontsize=10.5)
    for a in axes:
        a.set_xlabel("epoch")
    axes[0].axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
    axes[0].legend(fontsize=8.5)
    save(fig, out, "train_curves.png")


def list_test_images(image_root):
    folder = os.path.join(image_root, "test_images")
    paths = []
    for c in sorted(os.listdir(folder)):
        cd = os.path.join(folder, c)
        if os.path.isdir(cd):
            paths += [os.path.join(cd, f) for f in sorted(os.listdir(cd))
                      if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return paths


def plot_retrieval(run, out, image_root, n_examples=8, seed=0):
    from PIL import Image
    paths = list_test_images(image_root)
    d = np.load(os.path.join(run["_dir"], "preds.npz"))
    sim = similarity(d["pred_avg"], d["cand_te"])
    top5 = np.argsort(-sim, axis=1)[:, :5]
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(sim), n_examples, replace=False)

    fig, axes = plt.subplots(n_examples, 6, figsize=(8.4, 1.45 * n_examples))
    for r_i, i in enumerate(idx):
        shown = [i] + list(top5[i])
        for c_i, j in enumerate(shown):
            ax = axes[r_i, c_i]
            ax.imshow(Image.open(paths[j]).convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            hit = c_i > 0 and j == i
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(GOOD if hit else SURFACE)
                sp.set_linewidth(3 if hit else 0.5)
            if r_i == 0:
                ax.set_title("ground truth" if c_i == 0 else f"rank {c_i}", fontsize=8.5, color=INK2)
            if hit:
                ax.set_xlabel("✓ match", fontsize=7.5, color=GOOD, labelpad=2)
    fig.suptitle(f"EEG → top-5 retrieved images ({run['name']}, repeat-averaged; green = correct)",
                 x=0.01, ha="left", fontsize=10.5)
    save(fig, out, f"retrieval_{run['name']}.png")


def plot_concepts(run, out, emb_root, k=15):
    d = np.load(os.path.join(run["_dir"], "preds.npz"))
    names = np.load(os.path.join(emb_root, "test_concepts.npy"))
    names = np.array([re.sub(r"^\d+_", "", str(n)) for n in names])
    ranks = per_trial_ranks(similarity(d["pred_single"], d["cand_te"]), d["id_te"])
    hit = (ranks < 1).astype(float)
    ids = d["id_te"]
    rate = np.bincount(ids, weights=hit) / np.bincount(ids)
    order = np.argsort(-rate)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, sel, title in ((axes[0], order[:k], f"Best {k} concepts"),
                           (axes[1], order[-k:][::-1], f"Worst {k} concepts")):
        ax.barh(np.arange(len(sel)), rate[sel], color=SERIES[0], height=0.65)
        ax.set_yticks(np.arange(len(sel)))
        ax.set_yticklabels(names[sel], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel("single-trial top-1 rate over test repeats")
        ax.grid(axis="y", visible=False)
    save(fig, out, f"concepts_{run['name']}.png")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--which", nargs="+", default=["all"],
                    choices=["all", "timeres", "bars", "sim", "train", "retrieval", "concepts"])
    ap.add_argument("--metric", default="top1", choices=["top1", "top5", "two_way"])
    ap.add_argument("--run", default=None, help="run name for sim/retrieval/concepts (default: best)")
    ap.add_argument("--image_root", default=None)
    ap.add_argument("--emb_root", default="data/clip_embeddings")
    args = ap.parse_args()
    want = set(args.which)
    everything = "all" in want

    runs = load_results(args.results)
    if everything or "timeres" in want:
        plot_timeres(args.results, args.out, args.metric)
    if everything or "bars" in want:
        plot_bars(runs, args.out)
    if everything or "train" in want:
        plot_train_curves(runs, args.out)

    run = pick_run(runs, args.run) if runs else None
    if run is not None:
        if everything or "sim" in want:
            plot_sim(run, args.out)
        if (everything or "retrieval" in want) and args.image_root:
            plot_retrieval(run, args.out, args.image_root)
        elif "retrieval" in want:
            print("retrieval figure needs --image_root")
        if (everything or "concepts" in want) and os.path.exists(os.path.join(args.emb_root, "test_concepts.npy")):
            plot_concepts(run, args.out, args.emb_root)


if __name__ == "__main__":
    main()
