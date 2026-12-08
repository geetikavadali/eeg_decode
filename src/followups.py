"""Follow-up analyses that sharpen the interpretation of the main results.

  repeats     How does accuracy grow with the number of averaged test repeats (1..80)?
              Ridge and EEGNet-InfoNCE, both trained on averaged repeats. If accuracy is still
              rising at 80 repeats, test-time noise (not the model) limits performance.
  lowlevel    Is the "semantic" RSA signal just low-level image similarity? Adds two low-level
              image models (colour thumbnails; HOG-like edge-orientation histograms) and computes
              partial RSA for CLIP / category / animacy with the low-level RDMs regressed out.
  stats       Paired model comparisons. Unit = test image (n=200); per-image scores are
              averaged over seeds, then over subjects. 95% bootstrap CI over images, two-sided
              sign-flip permutation p, Holm correction over all contrasts x metrics.
  difficulty  Which images are decodable, and why? Per-image single-trial top-5 rate
              (EEGNet-InfoNCE) vs. CLIP distinctiveness, EEG split-half reliability and
              category; consistency of per-image difficulty across the two subjects.

Usage
  python src/followups.py                      # everything (~5 min on CPU)
  python src/followups.py --which stats difficulty

Inputs: results/<run>/preds.npz (+ model.pt for EEGNet), data/processed, data/clip_embeddings,
test images, data/test_categories.csv. Outputs: figures/analysis/followup_*.png and
results/analysis/followups.json
"""
import argparse
import glob
import json
import os
import re
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from scipy.stats import kruskal, rankdata, spearmanr  # noqa: E402

import plots  # noqa: E402,F401  (style)
from analysis import l2, list_test_images, load_categories, upper, zrank  # noqa: E402
from dataset import build_splits, load_subject  # noqa: E402
from evaluate import per_trial_ranks, per_trial_two_way, similarity  # noqa: E402
from models import EEGNet  # noqa: E402
from plots import AXIS, INK2, MUTED, SERIES, save  # noqa: E402

N_TEST, N_REP = 200, 80
SUBS = (1, 2)
NICE = {
    "ridge": "Ridge", "pca_mlp_mse": "PCA+MLP (MSE)", "pca_mlp_cosine": "PCA+MLP (cos)",
    "eegnet_mse": "EEGNet (MSE)", "eegnet_cosine": "EEGNet (cos)",
    "eegnet_infonce": "EEGNet (InfoNCE)", "ridge_avgtrain": "Ridge, avg-train",
    "eegnet_infonce_avgtrain": "EEGNet (InfoNCE), avg-train",
}


def runs_of(results, name):
    """{sub: [run_dir, ...]} for runs named exactly <name>_subXX_seedY."""
    pat = re.compile(rf"^{re.escape(name)}_sub(\d\d)_seed(\d+)$")
    out = {}
    for d in sorted(glob.glob(os.path.join(results, f"{name}_sub*_seed*"))):
        m = pat.match(os.path.basename(d))
        if m and os.path.exists(os.path.join(d, "preds.npz")):
            out.setdefault(int(m.group(1)), []).append(d)
    return out


def scores(sim, true_idx):
    r = per_trial_ranks(sim, true_idx)
    return dict(top1=float((r < 1).mean()), top5=float((r < 5).mean()),
                two_way=float(per_trial_two_way(sim, true_idx).mean()))


# ----------------------------------------------------------------------------- 1. repeats
def repeat_curve(predict_avg, cand, ks, n_draw, seed=0):
    """predict_avg(sel) -> (200, D) predictions from the test EEG averaged over repeats sel[i]
    for image i (sel: (200, k) repeat indices). Each image gets its own random subset."""
    rng = np.random.RandomState(seed)
    out = {}
    for k in ks:
        draws = 1 if k == N_REP else n_draw
        acc = []
        for _ in range(draws):
            sel = np.stack([rng.choice(N_REP, k, replace=False) for _ in range(N_TEST)])
            acc.append(scores(similarity(predict_avg(sel), cand), np.arange(N_TEST)))
        out[k] = {m: float(np.mean([a[m] for a in acc])) for m in acc[0]}
    return out


def run_repeats(args):
    ks = [1, 2, 4, 8, 16, 32, 48, 64, 80]
    curves = {"ridge_avgtrain": [], "eegnet_infonce_avgtrain": []}
    for sub in SUBS:
        data = load_subject(args.proc_root, sub)
        for name in curves:
            for d in runs_of(args.results, name).get(sub, []):
                p = np.load(os.path.join(d, "preds.npz"))
                cand = p["cand_te"]
                if name.startswith("ridge"):
                    # PCA + ridge (and the normaliser) are affine, so the prediction for an
                    # average of repeats equals the average of the single-trial predictions.
                    P = p["pred_single"].reshape(N_TEST, N_REP, -1)
                    fn = lambda sel, P=P: P[np.arange(N_TEST)[:, None], sel].mean(1)
                else:
                    seed = int(d.rsplit("seed", 1)[1])
                    cfg = json.load(open(os.path.join(d, "result.json")))["config"]
                    s = build_splits(args.proc_root, args.emb_root, sub, average_train=True,
                                     seed=seed, data=data)
                    X = s["test_single"][0].reshape(N_TEST, N_REP, *s["test_single"][0].shape[1:])
                    model = EEGNet(X.shape[2], X.shape[3], cand.shape[1], dropout=cfg["dropout"],
                                   proj_hidden=cfg["proj_hidden"])
                    model.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location="cpu"))
                    model.eval()

                    def fn(sel, X=X, model=model):
                        xa = X[np.arange(N_TEST)[:, None], sel].mean(1)
                        with torch.no_grad():
                            return model(torch.from_numpy(np.ascontiguousarray(xa))).numpy()
                    # sanity: all 80 repeats must reproduce the saved repeat-averaged prediction
                    full = fn(np.tile(np.arange(N_REP), (N_TEST, 1)))
                    assert np.allclose(full, p["pred_avg"], atol=1e-3), "EEGNet reload mismatch"
                c = repeat_curve(fn, cand, ks, args.n_draw)
                curves[name].append(c)
                print(f"  {os.path.basename(d)}: top1 " +
                      " ".join(f"{k}:{c[k]['top1']:.3f}" for k in ks))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    summary = {}
    for col, metric in enumerate(["top1", "top5"]):
        ax = axes[col]
        for k_, (name, cs) in enumerate(curves.items()):
            M = np.array([[c[k][metric] for k in ks] for c in cs])
            m, sd = M.mean(0), M.std(0)
            ax.plot(ks, m, "o-", color=SERIES[[0, 4][k_]], lw=2, ms=4,
                    label=f"{NICE[name]} (n={len(cs)})")
            ax.fill_between(ks, m - sd, m + sd, color=SERIES[[0, 4][k_]], alpha=0.15, lw=0)
            summary.setdefault(name, {})[metric] = {int(k): float(v) for k, v in zip(ks, m)}
        ax.axhline({"top1": 1, "top5": 5}[metric] / N_TEST, color=MUTED, ls="--", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels(ks)
        ax.set_xlabel("number of test repeats averaged (log scale)")
        ax.set_ylabel(f"200-way {metric.replace('top', 'top-')} accuracy")
        ax.set_title(f"({'ab'[col]}) {metric.replace('top', 'Top-')} vs. test-time averaging",
                     loc="left", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Accuracy vs. number of averaged test repeats (random subsets per image); shaded = ±1 s.d. over subjects/seeds; "
                 "dashed = chance", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    save(fig, args.out, "followup_repeats.png")
    # how much does the last doubling-ish step still add?
    for name in summary:
        t = summary[name]["top1"]
        summary[name]["gain_32_to_64_top1"] = t[64] - t[32]
        summary[name]["gain_64_to_80_top1"] = t[80] - t[64]
    return summary


# ----------------------------------------------------------------------------- 2. low-level RSA
def lowlevel_features(image_root):
    """Two cheap low-level image descriptors for the 200 test images (test order)."""
    from PIL import Image
    pix, hog = [], []
    for path in list_test_images(image_root):
        im = Image.open(path).convert("RGB")
        pix.append(np.asarray(im.resize((32, 32), Image.BILINEAR), float).ravel())
        g = np.asarray(im.convert("L").resize((128, 128), Image.BILINEAR), float)
        gy, gx = np.gradient(g)
        mag, ori = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)
        b = np.minimum((ori / np.pi * 8).astype(int), 7)
        h = np.zeros((4, 4, 8))
        for i in range(4):
            for j in range(4):
                sl = np.s_[32 * i:32 * (i + 1), 32 * j:32 * (j + 1)]
                h[i, j] = np.bincount(b[sl].ravel(), mag[sl].ravel(), minlength=8)
        hog.append((h / (h.sum(-1, keepdims=True) + 1e-9)).ravel())
    return np.array(pix), np.array(hog)


def corr_rdm(f):
    return 1 - np.corrcoef(f)


def residualise(v, L):
    """Remove the least-squares fit on the columns of L (P, q) from each row of v (n, P)."""
    beta = np.linalg.lstsq(L, v.T, rcond=None)[0]           # (q, n)
    return v - (L @ beta).T


def rowcorr(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def run_lowlevel(args, cats, emb_raw):
    pix, hog = lowlevel_features(args.image_root)
    animate = (cats == "animal").astype(float)
    models = dict(pixel=corr_rdm(pix), edges=corr_rdm(hog),
                  clip=1 - l2(emb_raw) @ l2(emb_raw).T,
                  category=(cats[:, None] != cats[None, :]).astype(float),
                  animacy=(animate[:, None] != animate[None, :]).astype(float))
    mz = {k: zrank(upper(v)).astype(np.float32) for k, v in models.items()}
    L = np.stack([mz["pixel"], mz["edges"]], 1)
    model_corr = {f"{a}~{b}": float(mz[a] @ mz[b] / len(mz[a]))
                  for a in ("pixel", "edges") for b in ("clip", "category", "animacy")}

    rng = np.random.RandomState(0)
    perms = [rng.permutation(N_TEST) for _ in range(args.n_perm)]
    win = 5
    plain, partial, null_plain, null_partial = [], [], [], []
    for sub in SUBS:
        s = build_splits(args.proc_root, args.emb_root, sub, average_train=True)
        times = np.load(os.path.join(args.proc_root, f"sub-{sub:02d}", "times.npy"))
        x = s["test_avg"][0]
        n_t = x.shape[-1] - win + 1
        eeg = []
        for t in range(n_t):
            f = x[:, :, t:t + win].reshape(N_TEST, -1)
            eeg.append(upper(1 - np.corrcoef(f - f.mean(0))))
        eeg_z = zrank(np.stack(eeg)).astype(np.float32)
        eeg_r = residualise(eeg_z, L)
        centers = np.array([times[t:t + win].mean() for t in range(n_t)])
        pl, pa, npl, npa = {}, {}, {}, {}
        for name, rdm in models.items():
            pl[name] = eeg_z @ mz[name] / len(mz[name])
            pz = zrank(np.stack([upper(rdm[p][:, p]) for p in perms])).astype(np.float32)
            npl[name] = pz @ eeg_z.T / pz.shape[1]                      # (n_perm, n_t)
            if name in ("clip", "category", "animacy"):
                pa[name] = rowcorr(eeg_r, residualise(mz[name][None], L))
                pr = residualise(pz, L)
                pr = (pr - pr.mean(1, keepdims=True)) / (np.linalg.norm(pr - pr.mean(1, keepdims=True), axis=1, keepdims=True) + 1e-12)
                er = eeg_r - eeg_r.mean(1, keepdims=True)
                er = er / (np.linalg.norm(er, axis=1, keepdims=True) + 1e-12)
                npa[name] = pr @ er.T
        plain.append(pl), partial.append(pa), null_plain.append(npl), null_partial.append(npa)
        print(f"  sub-{sub:02d}: " + ", ".join(f"{k} peak {1000 * centers[v.argmax()]:.0f} ms"
                                             for k, v in pl.items()))

    t_ms = centers * 1000
    nice = {"pixel": "colour thumbnails (pixels)", "edges": "edge orientations (HOG-like)",
            "clip": "CLIP", "category": "coarse category", "animacy": "animacy"}
    col = {"clip": SERIES[0], "category": SERIES[1], "animacy": SERIES[2],
           "pixel": SERIES[3], "edges": SERIES[6]}

    def curve_and_sig(per_sub, nulls, name):
        m = np.mean([c[name] for c in per_sub], 0)
        thr = float(np.percentile(np.mean([n[name] for n in nulls], 0).max(1), 95))
        return m, thr, m > thr

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    summary = dict(model_rdm_spearman=model_corr)
    ax = axes[0]
    for k, name in enumerate(["pixel", "edges", "clip"]):
        m, thr, sig = curve_and_sig(plain, null_plain, name)
        ax.plot(t_ms, m, color=col[name], lw=2, label=nice[name])
        ax.plot(t_ms[sig], np.full(sig.sum(), -0.015 - 0.008 * k), "s", color=col[name], ms=3)
        summary[f"plain_{name}"] = dict(peak_ms=float(t_ms[m.argmax()]), peak_rho=float(m.max()),
                                        first_sig_ms=float(t_ms[sig][0]) if sig.any() else None)
    ax.set_title("(a) Low-level image models vs. CLIP (plain RSA)", loc="left", fontsize=10)
    ax = axes[1]
    late = (t_ms >= 150) & (t_ms <= 500)
    for k, name in enumerate(["clip", "category", "animacy"]):
        m0, _, _ = curve_and_sig(plain, null_plain, name)
        m, thr, sig = curve_and_sig(partial, null_partial, name)
        ax.plot(t_ms, m0, color=col[name], lw=1, ls=":", alpha=0.8)
        ax.plot(t_ms, m, color=col[name], lw=2.2, label=f"{nice[name]} | low-level removed")
        ax.plot(t_ms[sig], np.full(sig.sum(), -0.015 - 0.008 * k), "s", color=col[name], ms=3)
        summary[f"partial_{name}"] = dict(
            peak_ms=float(t_ms[m.argmax()]), peak_rho=float(m.max()),
            first_sig_ms=float(t_ms[sig][0]) if sig.any() else None,
            retained_150_500ms=float(m[late].mean() / m0[late].mean()))
    ax.plot([], [], color=INK2, ls=":", lw=1, label="dotted = before removing low-level")
    ax.set_title("(b) Partial RSA: semantic models after regressing out both low-level RDMs",
                 loc="left", fontsize=10)
    for ax in axes:
        ax.axhline(0, color=AXIS, lw=1)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_xlabel("time after image onset (ms)")
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Spearman ρ (EEG RDM vs. model RDM)")
    fig.suptitle("Is the semantic signal just low-level similarity? (mean of 2 subjects; squares "
                 "= p<0.05, max-statistic permutation over time)", x=0.01, ha="left",
                 fontsize=10, color=INK2)
    fig.tight_layout()
    save(fig, args.out, "followup_lowlevel_rsa.png")
    return summary


# ----------------------------------------------------------------------------- 3. stats
def per_image_scores(d):
    p = np.load(os.path.join(d, "preds.npz"))
    cand = p["cand_te"]
    rs = per_trial_ranks(similarity(p["pred_single"], cand), p["id_te"])
    ra = per_trial_ranks(similarity(p["pred_avg"], cand), np.arange(N_TEST))
    cnt = np.bincount(p["id_te"], minlength=N_TEST)
    f = lambda hit: np.bincount(p["id_te"], hit.astype(float), minlength=N_TEST) / cnt
    return dict(single_top1=f(rs < 1), single_top5=f(rs < 5),
                avg_top1=(ra < 1).astype(float), avg_top5=(ra < 5).astype(float))


def model_scores(results, name):
    """Per-image scores: mean over seeds within subject, then mean over subjects."""
    by_sub = runs_of(results, name)
    assert set(by_sub) == set(SUBS), f"{name}: missing subjects {set(SUBS) - set(by_sub)}"
    per_sub = []
    for sub in SUBS:
        rs = [per_image_scores(d) for d in by_sub[sub]]
        per_sub.append({k: np.mean([r[k] for r in rs], 0) for k in rs[0]})
    n_runs = sum(len(v) for v in by_sub.values())
    return {k: np.mean([s[k] for s in per_sub], 0) for k in per_sub[0]}, n_runs


def paired_test(a, b, n_boot, seed=0):
    d = a - b
    rng = np.random.RandomState(seed)
    boot = d[rng.randint(0, len(d), (n_boot, len(d)))].mean(1)
    flips = rng.choice([-1.0, 1.0], (n_boot, len(d)))
    null = (flips * d).mean(1)
    p = (1 + (np.abs(null) >= abs(d.mean())).sum()) / (1 + n_boot)
    return float(d.mean()), [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], float(p)


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


CONTRASTS = [
    ("eegnet_infonce", "ridge", "deep + contrastive vs. linear"),
    ("eegnet_mse", "ridge", "architecture (regression loss)"),
    ("pca_mlp_mse", "ridge", "non-linearity on PCA features"),
    ("eegnet_infonce", "eegnet_mse", "loss: InfoNCE vs. MSE"),
    ("eegnet_infonce", "eegnet_cosine", "loss: InfoNCE vs. cosine"),
    ("ridge_avgtrain", "ridge", "averaged training (ridge)"),
    ("eegnet_infonce_avgtrain", "eegnet_infonce", "averaged training (EEGNet)"),
    ("eegnet_infonce_avgtrain", "ridge_avgtrain", "best deep vs. best linear (avg-train)"),
]
METRICS = ["single_top1", "single_top5", "avg_top1", "avg_top5"]
METRIC_NICE = {"single_top1": "single-trial top-1", "single_top5": "single-trial top-5",
               "avg_top1": "repeat-avg top-1", "avg_top5": "repeat-avg top-5"}


def run_stats(args):
    names = sorted({n for c in CONTRASTS for n in c[:2]})
    S, n_runs = {}, {}
    for n in names:
        S[n], n_runs[n] = model_scores(args.results, n)
    rows = []
    for a, b, why in CONTRASTS:
        for m in METRICS:
            diff, ci, p = paired_test(S[a][m], S[b][m], args.n_boot)
            rows.append(dict(a=a, b=b, why=why, metric=m, mean_a=float(S[a][m].mean()),
                             mean_b=float(S[b][m].mean()), diff=diff, ci=ci, p=p))
    for r, pa in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = float(pa)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
    y = np.arange(len(CONTRASTS))[::-1]
    for ax, m in zip(axes, METRICS):
        rr = [r for r in rows if r["metric"] == m]
        for yi, r in zip(y, rr):
            sig = r["p_holm"] < 0.05
            c = SERIES[0] if sig else MUTED
            ax.plot(r["ci"], [yi, yi], color=c, lw=2)
            ax.plot(r["diff"], yi, "o", color=c, ms=6, mfc=c if sig else "white")
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_title(METRIC_NICE[m], loc="left", fontsize=10)
        ax.set_xlabel("difference in accuracy (A − B)")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:+.0f} pt"))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{NICE[a]} − {NICE[b]}" for a, b, _ in CONTRASTS], fontsize=8)
    fig.suptitle("Paired model comparisons over the 200 test images (95% bootstrap CI; filled "
                 "blue = significant after Holm correction over all 32 tests)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    save(fig, args.out, "followup_model_stats.png")
    for r in rows:
        if r["metric"] in ("single_top1", "avg_top1"):
            print(f"  {NICE[r['a']]:>28s} − {NICE[r['b']]:<22s} {r['metric']:11s} "
                  f"{100 * r['diff']:+5.1f} pt [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}] "
                  f"p_holm={r['p_holm']:.3g}")
    return dict(n_runs=n_runs, unit="test image (n=200), averaged over seeds then subjects",
                contrasts=rows)


# ----------------------------------------------------------------------------- 4. difficulty
def split_half_reliability(X, n_split=20, seed=0):
    """X: (200, 80, F) normalised single trials. Pattern split-half r per image, after removing
    the mean response across images (so the shared evoked response does not count)."""
    rng = np.random.RandomState(seed)
    grand = X.mean((0, 1))
    out = np.zeros(N_TEST)
    for _ in range(n_split):
        perm = rng.permutation(N_REP)
        a = X[:, perm[:N_REP // 2]].mean(1) - grand
        b = X[:, perm[N_REP // 2:]].mean(1) - grand
        out += rowcorr(a, b)
    return out / n_split


def run_difficulty(args, names, cats):
    model = "eegnet_infonce"
    by_sub = runs_of(args.results, model)
    train_emb = np.load(os.path.join(args.emb_root, "train_emb.npy"))
    emb = l2(np.load(os.path.join(args.emb_root, "test_emb.npy")) - train_emb.mean(0))
    cs = emb @ emb.T
    np.fill_diagonal(cs, -np.inf)
    nn_sim = cs.max(1)                       # similarity to the nearest other test image

    score, rel, half = {}, {}, {}
    for sub in SUBS:
        sc, h1, h2 = [], [], []
        for d in by_sub[sub]:
            p = np.load(os.path.join(d, "preds.npz"))
            hit = (per_trial_ranks(similarity(p["pred_single"], p["cand_te"]), p["id_te"]) < 5)
            hit = hit.reshape(N_TEST, N_REP).astype(float)
            sc.append(hit.mean(1))
            h1.append(hit[:, ::2].mean(1))
            h2.append(hit[:, 1::2].mean(1))
        score[sub] = np.mean(sc, 0)
        r = spearmanr(np.mean(h1, 0), np.mean(h2, 0))[0]
        half[sub] = float(2 * r / (1 + r))                              # Spearman-Brown
        s = build_splits(args.proc_root, args.emb_root, sub, average_train=False,
                         data=load_subject(args.proc_root, sub))
        X = s["test_single"][0].reshape(N_TEST, N_REP, -1)
        rel[sub] = split_half_reliability(X)

    rng = np.random.RandomState(0)
    r12 = spearmanr(score[1], score[2])[0]
    null = np.array([spearmanr(score[1], score[2][rng.permutation(N_TEST)])[0]
                     for _ in range(args.n_perm)])
    mean_score = (score[1] + score[2]) / 2
    mean_rel = (rel[1] + rel[2]) / 2

    def rank_ols(y, X):
        Z = lambda v: (rankdata(v) - rankdata(v).mean()) / rankdata(v).std()
        A = np.column_stack([Z(x) for x in X] + [np.ones(len(y))])
        return np.linalg.lstsq(A, Z(y), rcond=None)[0][:-1]

    summ = dict(model=model, score="per-image single-trial top-5 rate",
                cross_subject_spearman=float(r12),
                cross_subject_p=float((1 + (null >= r12).sum()) / (1 + args.n_perm)),
                within_subject_split_half=half,
                ceiling_for_cross_subject=float(np.sqrt(half[1] * half[2])),
                per_sub={})
    for sub in SUBS:
        rd = spearmanr(score[sub], nn_sim)
        rr = spearmanr(score[sub], rel[sub])
        b = rank_ols(score[sub], [nn_sim, rel[sub]])
        summ["per_sub"][f"sub-{sub:02d}"] = dict(
            rho_nn_clip_sim=float(rd[0]), p_nn_clip_sim=float(rd[1]),
            rho_eeg_reliability=float(rr[0]), p_eeg_reliability=float(rr[1]),
            joint_beta_nn_clip_sim=float(b[0]), joint_beta_eeg_reliability=float(b[1]),
            rho_reliability_vs_nn_sim=float(spearmanr(rel[sub], nn_sim)[0]))
    cat_names = sorted(set(cats), key=lambda c: -np.median(mean_score[cats == c]))
    kw = kruskal(*[mean_score[cats == c] for c in cat_names])
    summ["category_kruskal_H"], summ["category_kruskal_p"] = float(kw.statistic), float(kw.pvalue)
    summ["category_mean_score"] = {c: float(mean_score[cats == c].mean()) for c in cat_names}
    order = np.argsort(-mean_score)
    summ["easiest"] = [str(names[i]) for i in order[:10]]
    summ["hardest"] = [str(names[i]) for i in order[-10:]]

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.3]))
    ax = axes[0]
    ax.scatter(score[1], score[2], s=12, color=SERIES[0], alpha=0.7, lw=0)
    for i in order[:5]:
        ax.annotate(names[i].replace("_", " "), (score[1][i], score[2][i]), fontsize=7,
                    color=INK2, xytext=(3, 2), textcoords="offset points")
    lim = max(score[1].max(), score[2].max()) * 1.05
    ax.plot([0, lim], [0, lim], color=AXIS, lw=1, ls="--")
    ax.set_xlabel("sub-01: per-image top-5 rate")
    ax.set_ylabel("sub-02: per-image top-5 rate")
    ax.set_title(f"(a) Same images easy in both subjects?\nρ = {r12:.2f} (ceiling ≈ "
                 f"{summ['ceiling_for_cross_subject']:.2f})", loc="left", fontsize=10)
    for k, (x, lab, key) in enumerate([(nn_sim, "CLIP similarity to nearest other test image",
                                        "nn_clip_sim"),
                                       (mean_rel, "EEG split-half reliability of the image",
                                        "eeg_reliability")]):
        ax = axes[k + 1]
        ax.scatter(x, mean_score, s=12, color=SERIES[[1, 2][k]], alpha=0.7, lw=0)
        rho = [summ["per_sub"][f"sub-{s:02d}"][f"rho_{key}"] for s in SUBS]
        ax.set_xlabel(lab)
        ax.set_ylabel("per-image top-5 rate (mean of subjects)")
        ax.set_title(f"({'bc'[k]}) {'Distinctiveness' if k == 0 else 'Signal quality'}\n"
                     f"Spearman ρ = {rho[0]:.2f} / {rho[1]:.2f} (sub-01 / sub-02)",
                     loc="left", fontsize=10)
    ax = axes[3]
    data = [mean_score[cats == c] for c in cat_names]
    ax.boxplot(data, widths=0.6, showfliers=False, medianprops=dict(color=SERIES[0], lw=2),
               boxprops=dict(color=AXIS), whiskerprops=dict(color=AXIS), capprops=dict(color=AXIS))
    for i, dd in enumerate(data):
        ax.scatter(np.full(len(dd), i + 1) + np.random.RandomState(i).uniform(-0.18, 0.18, len(dd)),
                   dd, s=8, color=SERIES[0], alpha=0.5, lw=0)
    ax.axhline(5 / N_TEST, color=MUTED, ls="--", lw=1)
    ax.set_xticks(np.arange(1, len(cat_names) + 1))
    ax.set_xticklabels([f"{c.replace('_', ' ')} ({np.sum(cats == c)})" for c in cat_names],
                       rotation=55, ha="right", fontsize=7.5)
    ax.set_ylabel("per-image top-5 rate")
    ax.set_title(f"(d) By category (Kruskal-Wallis p = {kw.pvalue:.2g}); dashed = chance",
                 loc="left", fontsize=10)
    fig.suptitle("Which images are decodable? EEGNet (InfoNCE), single-trial top-5 rate per test "
                 "image", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    save(fig, args.out, "followup_difficulty.png")
    print(f"  cross-subject ρ={r12:.2f} (ceiling {summ['ceiling_for_cross_subject']:.2f}); "
          f"per-sub: {summ['per_sub']}")
    return summ


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proc_root", default="data/processed")
    ap.add_argument("--emb_root", default="data/clip_embeddings")
    ap.add_argument("--image_root", default="data/hf_download/images_set")
    ap.add_argument("--categories", default="data/test_categories.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures/analysis")
    ap.add_argument("--summary", default="results/analysis/followups.json")
    ap.add_argument("--n_perm", type=int, default=1000)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--n_draw", type=int, default=20, help="random repeat subsets per k")
    ap.add_argument("--which", nargs="+", default=["all"],
                    choices=["all", "repeats", "lowlevel", "stats", "difficulty"])
    args = ap.parse_args()
    want = lambda k: "all" in args.which or k in args.which
    names, cats = load_categories(args.categories)
    emb_raw = np.load(os.path.join(args.emb_root, "test_emb.npy"))
    summary = json.load(open(args.summary)) if os.path.exists(args.summary) else {}
    os.makedirs(os.path.dirname(args.summary), exist_ok=True)

    for key, fn in [("repeats", lambda: run_repeats(args)),
                    ("lowlevel", lambda: run_lowlevel(args, cats, emb_raw)),
                    ("stats", lambda: run_stats(args)),
                    ("difficulty", lambda: run_difficulty(args, names, cats))]:
        if want(key):
            print(f"\n=== {key} ===")
            summary[key] = fn()
            with open(args.summary, "w") as f:
                json.dump(summary, f, indent=1)
    print("saved", args.summary)


if __name__ == "__main__":
    main()
