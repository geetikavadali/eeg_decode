"""Neural-data analyses of the PCA + ridge EEG -> CLIP decoder.

Decoder: PCA(1024) + ridge, trained on repeat-averaged training EEG (the best ridge variant),
evaluated zero-shot on the 200 test images. Every analysis below uses only training data for
fitting and the held-out test set for scoring.

  1. retrieval      true image + top-5 retrieved images (repeat-averaged test EEG)
  2. semantic       are the errors semantically close? CLIP similarity of (true, retrieved) on
                    misses vs. random pairs; coarse-category accuracy vs. a permutation null;
                    category confusion matrix; category-sorted similarity matrix
  3. rsa            representational similarity analysis over time: EEG RDM(t) vs. CLIP,
                    category and animacy model RDMs, with a max-statistic permutation threshold
  4. tempgen        temporal generalisation: ridge trained on window t, tested on window t'
  5. patterns       encoding model CLIP -> EEG: which channels / latencies carry image
                    information (test-set r per channel x time + scalp topomaps)

Usage
  python src/analysis.py --sub 1 2                       # everything
  python src/analysis.py --sub 1 --which rsa tempgen     # a subset

Outputs: figures/analysis/*.png and results/analysis/summary.json
Category labels for the 200 test concepts: data/test_categories.csv (hand-labelled, editable).
"""
import argparse
import csv
import json
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")

import matplotlib.pyplot as plt  # noqa: E402  (plots sets the Agg backend + style)
from scipy.stats import rankdata, wilcoxon  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

import plots  # noqa: E402,F401  (style)
from dataset import build_splits, load_subject  # noqa: E402
from evaluate import per_trial_two_way, similarity  # noqa: E402
from plots import AXIS, GOOD, INK2, MUTED, SEQ, SERIES, SURFACE, save  # noqa: E402
from train import run  # noqa: E402

N_TEST = 200


# ----------------------------------------------------------------------------- helpers
def load_categories(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    names = np.array([r["concept"] for r in rows])
    cats = np.array([r["category"] for r in rows])
    return names, cats


def l2(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


def upper(m):
    return m[np.triu_indices(len(m), 1)]


def zrank(v):
    """Rank-transform then z-score (so a dot product / n = Spearman correlation)."""
    r = rankdata(v, axis=-1)
    r = r - r.mean(-1, keepdims=True)
    return r / (r.std(-1, keepdims=True) + 1e-12)


def list_test_images(image_root):
    folder = os.path.join(image_root, "test_images")
    out = []
    for c in sorted(os.listdir(folder)):
        d = os.path.join(folder, c)
        if os.path.isdir(d):
            out += [os.path.join(d, f) for f in sorted(os.listdir(d))
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return out


def ridge_select(x_tr, y_tr, x_va, cand_va, id_va, rels=(1e-3, 1e-2, 1e-1, 1.0)):
    """Fit ridge for each relative alpha, keep the best by single-trial val 2-way accuracy."""
    best, best_m = -1.0, None
    for rel in rels:
        m = Ridge(alpha=rel * len(x_tr)).fit(x_tr, y_tr)
        sc = float(per_trial_two_way(similarity(m.predict(x_va), cand_va), id_va).mean())
        if sc > best:
            best, best_m = sc, m
    return best_m, best


# ----------------------------------------------------------------------------- 1. retrieval
def fig_retrieval(sim, names, image_root, out, tag, n_rows=10, seed=0):
    from PIL import Image
    paths = list_test_images(image_root)
    top5 = np.argsort(-sim, axis=1)[:, :5]
    idx = np.sort(np.random.RandomState(seed).choice(N_TEST, n_rows, replace=False))
    fig, axes = plt.subplots(n_rows, 6, figsize=(9, 1.62 * n_rows))
    for r, i in enumerate(idx):
        for c, j in enumerate([i] + list(top5[i])):
            ax = axes[r, c]
            ax.imshow(Image.open(paths[j]).convert("RGB").resize((160, 160)))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            hit = c > 0 and j == i
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(GOOD if hit else (INK2 if c == 0 else SURFACE))
                sp.set_linewidth(3 if hit else (1.2 if c == 0 else 0.5))
            ax.set_xlabel(names[j].replace("_", " "), fontsize=7, color=GOOD if hit else INK2,
                          labelpad=2)
            if r == 0:
                ax.set_title("seen image" if c == 0 else f"decoded #{c}", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.suptitle(f"What the decoder retrieves from EEG ({tag}; 10 random test images, "
                 "repeat-averaged EEG; green = correct image)", x=0.01, y=0.995, ha="left",
                 fontsize=10)
    save(fig, out, f"retrieval_{tag}.png")


# ----------------------------------------------------------------------------- 2. semantic
def semantic_stats(pred_single, id_te, pred_avg, cand, emb_raw, cats, n_perm, seed=0):
    """Category-level accuracy and semantic closeness of errors."""
    rng = np.random.RandomState(seed)
    clip_sim = l2(emb_raw) @ l2(emb_raw).T

    # semantic closeness of misses (repeat-averaged: one decision per test image)
    top1_avg = similarity(pred_avg, cand).argmax(1)
    miss = np.where(top1_avg != np.arange(N_TEST))[0]
    off = clip_sim.copy()
    np.fill_diagonal(off, np.nan)
    cos_miss = clip_sim[miss, top1_avg[miss]]
    cos_expected = np.nanmean(off[miss], axis=1)       # what a random wrong pick would give
    w = wilcoxon(cos_miss, cos_expected, alternative="greater")

    # category-level accuracy (single trials: 16k decisions)
    top1 = similarity(pred_single, cand).argmax(1)
    same = cats[top1] == cats[id_te]
    is_miss = top1 != id_te
    null_all, null_miss = np.empty(n_perm), np.empty(n_perm)
    for p in range(n_perm):
        # shuffle which test image each prediction belongs to; keeps the decoder's
        # retrieval distribution (incl. any hub images) and the trial structure intact
        perm = rng.permutation(N_TEST)
        tp = perm[id_te]
        s = cats[top1] == cats[tp]
        null_all[p] = s.mean()
        null_miss[p] = s[top1 != tp].mean()
    return dict(
        avg_top1=float((top1_avg == np.arange(N_TEST)).mean()),
        n_miss_avg=int(len(miss)),
        miss_clip_cos=float(cos_miss.mean()),
        miss_clip_cos_expected=float(cos_expected.mean()),
        miss_wilcoxon_p=float(w.pvalue),
        cat_acc_single=float(same.mean()),
        cat_acc_single_null=float(null_all.mean()),
        cat_acc_single_p=float((1 + (null_all >= same.mean()).sum()) / (1 + n_perm)),
        cat_acc_misses=float(same[is_miss].mean()),
        cat_acc_misses_null=float(null_miss.mean()),
        cat_acc_misses_p=float((1 + (null_miss >= same[is_miss].mean()).sum()) / (1 + n_perm)),
    ), dict(cos_miss=cos_miss, off=upper(clip_sim), top1=top1)


def fig_semantic(per_sub, cats, out):
    """per_sub: list of (tag, stats, arrays, id_te)."""
    cat_names = sorted(set(cats), key=lambda c: -np.sum(cats == c))
    K = len(cat_names)
    ci = {c: i for i, c in enumerate(cat_names)}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))

    # (a) closeness of misses
    ax = axes[0]
    allpairs = per_sub[0][2]["off"]
    bins = np.linspace(min(allpairs.min(), 0.3), 1.0, 40)
    ax.hist(allpairs, bins, density=True, color=AXIS, label="random image pairs")
    for k, (tag, st, ar, _) in enumerate(per_sub):
        ax.hist(ar["cos_miss"], bins, density=True, histtype="step", lw=2, color=SERIES[k],
                label=f"{tag}: seen vs. wrongly decoded")
    ax.set_xlabel("CLIP cosine similarity between images")
    ax.set_ylabel("density")
    ax.set_title("(a) Errors are semantically close to the seen image", loc="left", fontsize=10)
    ax.legend(fontsize=7.5)

    # (b) per-category accuracy vs null
    ax = axes[1]
    x = np.arange(K)
    width = 0.8 / len(per_sub)
    for k, (tag, st, ar, id_te) in enumerate(per_sub):
        top1 = ar["top1"]
        obs = np.array([(cats[top1][cats[id_te] == c] == c).mean() for c in cat_names])
        ax.bar(x + (k - (len(per_sub) - 1) / 2) * width, obs, width * 0.92, color=SERIES[k],
               label=tag)
    # null: fraction of all retrievals landing in that category (pooled over subjects)
    pooled = np.concatenate([cats[ar["top1"]] for _, _, ar, _ in per_sub])
    null = np.array([(pooled == c).mean() for c in cat_names])
    for xi, n in zip(x, null):
        ax.plot([xi - 0.42, xi + 0.42], [n, n], color=INK2, lw=1.2, ls="--")
    ax.plot([], [], color=INK2, ls="--", lw=1.2, label="chance (retrieval base rate)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c.replace('_', ' ')}\n(n={np.sum(cats == c)})" for c in cat_names],
                       rotation=55, ha="right", fontsize=7.5)
    ax.set_ylabel("P(decoded image in same category)")
    ax.set_title("(b) Coarse-category decoding, single trials", loc="left", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5, loc="upper right")

    # (c) confusion matrix pooled over subjects, row-normalised, as enrichment over base rate
    ax = axes[2]
    conf = np.zeros((K, K))
    for _, _, ar, id_te in per_sub:
        np.add.at(conf, ([ci[c] for c in cats[id_te]], [ci[c] for c in cats[ar["top1"]]]), 1)
    conf = conf / conf.sum(1, keepdims=True)
    enr = np.log2(conf / null[None, :] + 1e-9)
    lim = np.nanmax(np.abs(enr[np.isfinite(enr)]))
    im = ax.imshow(np.clip(enr, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.grid(False)
    lbl = [c.replace("_", " ") for c in cat_names]
    ax.set_xticks(x)
    ax.set_xticklabels(lbl, rotation=55, ha="right", fontsize=7.5)
    ax.set_yticks(x)
    ax.set_yticklabels(lbl, fontsize=7.5)
    ax.set_xlabel("category of decoded image")
    ax.set_ylabel("category of seen image")
    ax.set_title("(c) Category confusions (log2 enrichment vs. chance)", loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("log2(observed / chance)", color=INK2)
    fig.tight_layout()
    save(fig, out, "semantic.png")


def fig_sim_sorted(sim, cats, out, tag):
    cat_names = sorted(set(cats), key=lambda c: -np.sum(cats == c))
    order = np.concatenate([np.where(cats == c)[0] for c in cat_names])
    s = sim[order][:, order]
    s = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-12)  # per prediction
    fig, ax = plt.subplots(figsize=(6.6, 6))
    lo, hi = np.percentile(s, [2, 99.5])
    im = ax.imshow(s, cmap=SEQ, vmin=lo, vmax=hi)
    ax.grid(False)
    edges = np.cumsum([np.sum(cats == c) for c in cat_names])
    for e in edges[:-1]:
        ax.axhline(e - 0.5, color=SURFACE, lw=0.8)
        ax.axvline(e - 0.5, color=SURFACE, lw=0.8)
    mids = edges - np.array([np.sum(cats == c) for c in cat_names]) / 2
    ax.set_xticks(mids)
    ax.set_xticklabels([c.replace("_", " ") for c in cat_names], rotation=60, ha="right", fontsize=7)
    ax.set_yticks(mids)
    ax.set_yticklabels([c.replace("_", " ") for c in cat_names], fontsize=7)
    ax.set_xlabel("candidate image (sorted by category)")
    ax.set_ylabel("EEG-predicted embedding (sorted by category)")
    ax.set_title(f"Predicted-vs-true similarity, grouped by category ({tag})\n"
                 "bright diagonal = exact image; bright blocks = category information",
                 loc="left", fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label(
        "cosine similarity (z-scored within each row)", color=INK2)
    save(fig, out, f"sim_by_category_{tag}.png")


# ----------------------------------------------------------------------------- 3. RSA
def rsa_over_time(x_te_avg, times, models, n_perm, win=5, seed=0):
    """x_te_avg: (200, C, T) normalised repeat-averaged test EEG.

    EEG RDM(t) = 1 - Pearson correlation between the 200 image patterns in a `win`-sample
    window (channels x samples). Spearman-correlated with each model RDM. Returns per-model
    curves (n_t,) and permutation-null max statistics (n_perm,) per model.
    """
    n_t = x_te_avg.shape[-1] - win + 1
    def rdm(t):
        f = x_te_avg[:, :, t:t + win].reshape(N_TEST, -1)
        f = f - f.mean(0)          # remove the evoked response common to all images
        return upper(1 - np.corrcoef(f))

    eeg = np.stack([rdm(t) for t in range(n_t)])
    eeg_z = zrank(eeg)                                            # (n_t, n_pairs)
    centers = np.array([times[t:t + win].mean() for t in range(n_t)])
    rng = np.random.RandomState(seed)
    perms = [rng.permutation(N_TEST) for _ in range(n_perm)]
    curves, null_max = {}, {}
    for name, rdm in models.items():
        mz = zrank(upper(rdm))
        curves[name] = eeg_z @ mz / len(mz)
        pz = zrank(np.stack([upper(rdm[p][:, p]) for p in perms]))  # (n_perm, n_pairs)
        null_max[name] = pz @ eeg_z.T / len(mz)                     # (n_perm, n_t)
    return centers, curves, null_max


def fig_rsa(centers, curves_by_sub, null_by_sub, out):
    names = list(curves_by_sub[0].keys())
    nice = {"clip": "CLIP image embedding", "category": "coarse category (11)",
            "animacy": "animate vs. inanimate"}
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    t_ms = centers * 1000
    summary = {}
    for k, name in enumerate(names):
        per = np.stack([c[name] for c in curves_by_sub])
        m = per.mean(0)
        null = np.mean([n[name] for n in null_by_sub], axis=0).max(1)  # max over time, per perm
        thr = float(np.percentile(null, 95))
        for p in per:
            ax.plot(t_ms, p, color=SERIES[k], lw=0.8, alpha=0.35)
        ax.plot(t_ms, m, color=SERIES[k], lw=2.2, label=nice.get(name, name))
        sig = m > thr
        ax.plot(t_ms[sig], np.full(sig.sum(), -0.012 - 0.008 * k), "s", color=SERIES[k], ms=3)
        pk = int(np.argmax(m))
        summary[name] = dict(peak_ms=float(t_ms[pk]), peak_rho=float(m[pk]), thr_rho=thr,
                             first_sig_ms=float(t_ms[sig][0]) if sig.any() else None)
    ax.axhline(0, color=AXIS, lw=1)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_xlabel("time after image onset (ms)")
    ax.set_ylabel("Spearman ρ (EEG RDM vs. model RDM)")
    ax.set_title("When does the EEG represent images like CLIP does? (RSA, mean of subjects; thin = "
                 "per subject)\nsquares = p<0.05, max-statistic permutation test over time",
                 loc="left", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right")
    save(fig, out, "rsa_over_time.png")
    return summary


# ----------------------------------------------------------------------------- 4. tempgen
def temporal_generalisation(s, times, win=3, step=1):
    """Train ridge on the spatial pattern (17 channels, averaged over a `win`-sample window) at
    one time, test it at every other time. Spatial-only features make off-diagonal transfer
    meaningful (a multi-sample window would also encode waveform shape, which never transfers)."""
    x_tr, y_tr, _ = s["train"]
    x_va, _, id_va = s["val"]
    x_te = s["test_avg"][0]
    cand_va, cand_te = s["val_cand"], s["test_emb"]
    starts = list(range(0, x_tr.shape[-1] - win + 1, step))
    feat = lambda x, a: x[:, :, a:a + win].mean(-1)
    te_feats = [feat(x_te, a) for a in starts]
    acc2 = np.zeros((len(starts), len(starts)))
    top5 = np.zeros_like(acc2)
    for i, a in enumerate(starts):
        m, _ = ridge_select(feat(x_tr, a), y_tr, feat(x_va, a), cand_va, id_va)
        for j, f in enumerate(te_feats):
            sim = similarity(m.predict(f), cand_te)
            acc2[i, j] = per_trial_two_way(sim, np.arange(N_TEST)).mean()
            ranks = (sim > sim[np.arange(N_TEST), np.arange(N_TEST)][:, None]).sum(1)
            top5[i, j] = (ranks < 5).mean()
    centers = np.array([times[a:a + win].mean() for a in starts])
    return centers, acc2, top5


def fig_tempgen(centers, mats, out, tags):
    t = centers * 1000
    m = np.mean(mats, axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax = axes[0]
    ext = [t[0], t[-1], t[0], t[-1]]
    im = ax.imshow(m, origin="lower", extent=ext, cmap=SEQ, vmin=0.5, vmax=max(0.51, m.max()))
    ax.grid(False)
    ax.plot(ext[:2], ext[:2], color=SURFACE, lw=0.8, ls="--")
    ax.axhline(0, color=SURFACE, lw=0.8)
    ax.axvline(0, color=SURFACE, lw=0.8)
    ax.set_xlabel("testing time (ms)")
    ax.set_ylabel("training time (ms)")
    ax.set_title("Temporal generalisation (2-way acc., mean of subjects)", loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label("2-way accuracy (chance 0.5)",
                                                                 color=INK2)
    ax = axes[1]
    for k, (mat, tag) in enumerate(zip(mats, tags)):
        ax.plot(t, np.diag(mat), color=SERIES[k], lw=1.8, label=f"{tag}: trained & tested at t")
        ax.plot(t, mat.mean(0), color=SERIES[k], lw=1, ls=":",
                label=f"{tag}: tested at t, avg over training times")
    ax.axhline(0.5, color=MUTED, ls="--", lw=1)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_xlabel("time after image onset (ms)")
    ax.set_ylabel("2-way accuracy")
    ax.set_title("Diagonal = time-resolved decoding (spatial pattern, 30 ms)", loc="left",
                 fontsize=10)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "temporal_generalisation.png")


# ----------------------------------------------------------------------------- 5. patterns
def encoding_map(s, n_ch, n_t, rels=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Encoding model: predict every (channel, time) value of the EEG from the image's CLIP
    embedding (multi-output ridge, fitted on repeat-averaged TRAINING EEG). Scored on the 200
    held-out test images: Pearson r between predicted and measured repeat-averaged EEG, per
    (channel, time). Alpha is chosen on the held-out validation concepts.
    Returns r (C, T); r ~ 0 means that feature carries no image information."""
    x_tr, y_tr, _ = s["train"]
    x_va, _, id_va = s["val"]
    X_tr = x_tr.reshape(len(x_tr), -1)
    # repeat-average the validation EEG per image
    n_va = int(id_va.max()) + 1
    X_va = np.zeros((n_va, X_tr.shape[1]))
    np.add.at(X_va, id_va, x_va.reshape(len(x_va), -1))
    X_va /= np.bincount(id_va)[:, None]
    X_te = s["test_avg"][0].reshape(N_TEST, -1)

    def colr(a, b):
        a, b = a - a.mean(0), b - b.mean(0)
        return (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12)

    best, best_m = -np.inf, None
    for rel in rels:
        m = Ridge(alpha=rel * len(y_tr) / 100).fit(y_tr, X_tr)
        sc = colr(m.predict(s["val_cand"]), X_va).mean()
        if sc > best:
            best, best_m = sc, m
    return colr(best_m.predict(s["test_emb"]), X_te).reshape(n_ch, n_t)


def fig_patterns(imp_list, ch_names, times, out, lat_ms=(80, 110, 150, 200, 300, 450)):
    imp = np.mean(imp_list, axis=0)
    t_ms = times * 1000
    try:
        import mne
        info = mne.create_info(list(ch_names), 100.0, "eeg")
        info.set_montage("standard_1020")
        pos = np.array([info["chs"][i]["loc"][:2] for i in range(len(ch_names))])
        order = np.lexsort((pos[:, 0], pos[:, 1]))[::-1]   # anterior->posterior, left->right
    except Exception as e:  # pragma: no cover
        print("mne unavailable, skipping topomaps:", e)
        mne, order = None, np.arange(len(ch_names))

    ncol = len(lat_ms) if mne else 0
    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(2, max(ncol, 1), height_ratios=[1.35, 1], hspace=0.45)
    ax = fig.add_subplot(gs[0, :])
    im = ax.imshow(np.clip(imp[order], 0, None), aspect="auto", cmap=SEQ, origin="upper", vmin=0,
                   extent=[t_ms[0], t_ms[-1] + 10, len(ch_names) - 0.5, -0.5])
    ax.grid(False)
    ax.set_yticks(np.arange(len(ch_names)))
    ax.set_yticklabels(np.asarray(ch_names)[order], fontsize=7)
    ax.axvline(0, color=SURFACE, lw=1)
    for l in lat_ms:
        ax.axvline(l, color=SURFACE, lw=0.6, ls=":")
    ax.set_xlabel("time after image onset (ms)")
    ax.set_title("Where & when the EEG carries image information: encoding model CLIP -> EEG, "
                 "r on 200 held-out test images (mean of subjects; |r|>0.14 ~ p<0.05 uncorr.)",
                 loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01).set_label("prediction r", color=INK2)
    if mne:
        vmax = imp.max()
        for k, l in enumerate(lat_ms):
            a = fig.add_subplot(gs[1, k])
            sel = (t_ms >= l - 15) & (t_ms < l + 15)
            mne.viz.plot_topomap(np.clip(imp[:, sel].mean(1), 0, None), info, axes=a, show=False, cmap="Blues",
                                 vlim=(0, vmax), contours=0, sensors=True,
                                 sphere=(0, -0.025, 0, 0.095))
            a.set_title(f"{l} ms", fontsize=9, color=INK2)
    save(fig, out, "encoding_channel_time.png")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--proc_root", default="data/processed")
    ap.add_argument("--emb_root", default="data/clip_embeddings")
    ap.add_argument("--image_root", default="data/hf_download/images_set")
    ap.add_argument("--categories", default="data/test_categories.csv")
    ap.add_argument("--out", default="figures/analysis")
    ap.add_argument("--results", default="results/analysis")
    ap.add_argument("--pca_components", type=int, default=1024)
    ap.add_argument("--n_perm", type=int, default=1000)
    ap.add_argument("--which", nargs="+", default=["all"],
                    choices=["all", "retrieval", "semantic", "rsa", "tempgen", "patterns"])
    args = ap.parse_args()
    want = lambda k: "all" in args.which or k in args.which

    names, cats = load_categories(args.categories)
    emb_raw = np.load(os.path.join(args.emb_root, "test_emb.npy"))
    os.makedirs(args.results, exist_ok=True)
    summary_path = os.path.join(args.results, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}

    sem, rsa_c, rsa_n, tg, pats = [], [], [], [], []
    for sub in args.sub:
        tag = f"sub-{sub:02d}"
        print(f"\n=== {tag} ===")
        data = load_subject(args.proc_root, sub)
        times = data["times"]
        ch_names = np.load(os.path.join(args.proc_root, tag, "ch_names.npy"))
        S = summary.setdefault(tag, {})

        if want("retrieval") or want("semantic"):
            cfg = dict(model="ridge", pca_components=args.pca_components, average_train=True,
                       sub=sub, seed=0, proc_root=args.proc_root, emb_root=args.emb_root,
                       device="cpu")
            res, ex = run(cfg, data=data, verbose=False)
            S["decoder"] = {k: {m: res[k][m] for m in ("top1", "top1_ci", "top5", "top5_ci",
                                                       "two_way")}
                            for k in ("test_single", "test_avg")}
            print(f"  decoder: avg top1 {res['test_avg']['top1']:.3f} top5 "
                  f"{res['test_avg']['top5']:.3f} | single top1 {res['test_single']['top1']:.3f}")
            sim_avg = similarity(ex["pred_avg"], ex["cand_te"])
            if want("retrieval"):
                fig_retrieval(sim_avg, names, args.image_root, args.out, tag)
                fig_sim_sorted(sim_avg, cats, args.out, tag)
            if want("semantic"):
                st, ar = semantic_stats(ex["pred_single"], ex["id_te"], ex["pred_avg"],
                                        ex["cand_te"], emb_raw, cats, args.n_perm)
                S["semantic"] = st
                sem.append((tag, st, ar, ex["id_te"]))
                print(f"  misses: CLIP cos {st['miss_clip_cos']:.3f} vs random "
                      f"{st['miss_clip_cos_expected']:.3f} (p={st['miss_wilcoxon_p']:.1e}); "
                      f"category acc {st['cat_acc_single']:.3f} vs null "
                      f"{st['cat_acc_single_null']:.3f}")

        if want("rsa") or want("tempgen") or want("patterns"):
            s = build_splits(args.proc_root, args.emb_root, sub, average_train=True, data=data)
        if want("rsa"):
            clip_rdm = 1 - l2(emb_raw) @ l2(emb_raw).T
            animate = (cats == "animal").astype(float)
            models = dict(clip=clip_rdm,
                          category=(cats[:, None] != cats[None, :]).astype(float),
                          animacy=(animate[:, None] != animate[None, :]).astype(float))
            centers, curves, null = rsa_over_time(s["test_avg"][0], times, models, args.n_perm)
            rsa_c.append(curves)
            rsa_n.append(null)
            print("  rsa: " + ", ".join(f"{k} peak {1000 * centers[c.argmax()]:.0f} ms "
                                         f"rho={c.max():.3f}" for k, c in curves.items()))
        if want("tempgen"):
            tg_centers, acc2, top5 = temporal_generalisation(s, times)
            tg.append(acc2)
            d = np.diag(acc2)
            S["tempgen"] = dict(diag_peak_ms=float(1000 * tg_centers[d.argmax()]),
                                diag_peak_two_way=float(d.max()),
                                diag_peak_top5=float(np.diag(top5)[d.argmax()]))
            print(f"  tempgen: diagonal peak {S['tempgen']['diag_peak_ms']:.0f} ms, "
                  f"2-way {d.max():.3f}")
        if want("patterns"):
            pats.append(encoding_map(s, len(ch_names), len(times)))

    if sem:
        fig_semantic(sem, cats, args.out)
    if rsa_c:
        summary["rsa"] = fig_rsa(centers, rsa_c, rsa_n, args.out)
    if tg:
        fig_tempgen(tg_centers, tg, args.out, [f"sub-{s:02d}" for s in args.sub])
    if pats:
        fig_patterns(pats, ch_names, times, args.out)
        imp = np.mean(pats, axis=0)
        ci, ti = np.unravel_index(imp.argmax(), imp.shape)
        summary["encoding"] = dict(peak_channel=str(ch_names[ci]), peak_ms=float(1000 * times[ti]),
                                   peak_r=float(imp.max()),
                                   channel_rank=[str(c) for c in
                                                 np.asarray(ch_names)[np.argsort(-imp.mean(1))]])
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1)
    print("saved", summary_path)


if __name__ == "__main__":
    main()
