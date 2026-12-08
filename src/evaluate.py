"""Retrieval-based evaluation for EEG -> CLIP embedding decoding.

Main metric: N-way zero-shot retrieval. For each test trial, rank the N candidate image
embeddings by cosine similarity to the predicted embedding. Report top-1, top-5, 2-way,
bootstrap CIs, and a mean-collapse diagnostic.

Run `python src/evaluate.py --selftest` to check metrics on synthetic data.
"""
import argparse
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")


def _l2(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


def similarity(pred, cand):
    return _l2(pred) @ _l2(cand).T  # (n_trials, n_cand)


def per_trial_ranks(sim, true_idx):
    """Rank (0 = best) of the true candidate for each trial."""
    true_sim = sim[np.arange(len(sim)), true_idx]
    return (sim > true_sim[:, None]).sum(1)


def per_trial_two_way(sim, true_idx, rng=None):
    """Per-trial 2-way accuracy: fraction of wrong candidates that score below the true one."""
    n = sim.shape[1]
    true_sim = sim[np.arange(len(sim)), true_idx]
    below = (sim < true_sim[:, None]).sum(1)
    return below / (n - 1)


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    rng = np.random.RandomState(seed)
    values = np.asarray(values, float)
    idx = rng.randint(0, len(values), (n_boot, len(values)))
    means = values[idx].mean(1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def collapse_diagnostic(pred):
    """Mean pairwise cosine similarity between predictions.

    Near 1.0 means predictions collapsed toward a single (mean) embedding -> retrieval ~ chance
    even though regression loss looks fine.
    """
    p = _l2(pred)
    n = len(p)
    if n > 2000:
        p = p[np.random.RandomState(0).choice(n, 2000, replace=False)]
        n = len(p)
    g = p @ p.T
    return float((g.sum() - n) / (n * (n - 1)))


def evaluate_retrieval(pred, cand, true_idx, ks=(1, 5), n_boot=2000):
    """pred: (n_trials, D) predicted embeddings; cand: (N, D); true_idx: (n_trials,)."""
    sim = similarity(pred, cand)
    ranks = per_trial_ranks(sim, true_idx)
    out = {"n_trials": int(len(pred)), "n_candidates": int(cand.shape[0]),
           "chance": {f"top{k}": k / cand.shape[0] for k in ks}}
    for k in ks:
        hit = (ranks < k).astype(float)
        lo, hi = bootstrap_ci(hit, n_boot)
        out[f"top{k}"] = float(hit.mean())
        out[f"top{k}_ci"] = [lo, hi]
    tw = per_trial_two_way(sim, true_idx)
    out["two_way"] = float(tw.mean())
    out["two_way_ci"] = list(bootstrap_ci(tw, n_boot))
    out["mean_rank"] = float(ranks.mean())
    out["pred_collapse_cos"] = collapse_diagnostic(pred)
    return out


def selftest():
    rng = np.random.RandomState(0)
    N, D, trials = 200, 64, 2000
    cand = _l2(rng.randn(N, D))
    true_idx = rng.randint(0, N, trials)

    # 1) random predictions -> chance
    r = evaluate_retrieval(rng.randn(trials, D), cand, true_idx)
    print(f"random   : top1={r['top1']:.3f} (chance {r['chance']['top1']:.3f}) "
          f"top5={r['top5']:.3f} (chance {r['chance']['top5']:.3f}) 2way={r['two_way']:.3f}")
    assert abs(r["top1"] - 1 / N) < 0.02 and abs(r["two_way"] - 0.5) < 0.03

    # 2) perfect predictions -> 1.0
    r = evaluate_retrieval(cand[true_idx], cand, true_idx)
    print(f"perfect  : top1={r['top1']:.3f} top5={r['top5']:.3f} 2way={r['two_way']:.3f}")
    assert r["top1"] == 1.0 and r["two_way"] == 1.0

    # 3) noisy predictions -> in between, monotone in noise
    prev = 1.1
    for s in [0.5, 1.0, 2.0, 4.0]:
        pred = cand[true_idx] + s * rng.randn(trials, D) / np.sqrt(D)
        r = evaluate_retrieval(pred, cand, true_idx)
        print(f"noise {s:3.1f}: top1={r['top1']:.3f} top5={r['top5']:.3f} 2way={r['two_way']:.3f}")
        assert r["top1"] <= prev + 0.02
        prev = r["top1"]

    # 4) collapse: every prediction = mean embedding + tiny noise -> near-chance, collapse ~ 1
    mean = cand.mean(0, keepdims=True)
    pred = mean + 1e-3 * rng.randn(trials, D)
    r = evaluate_retrieval(pred, cand, true_idx)
    print(f"collapsed: top1={r['top1']:.3f} collapse_cos={r['pred_collapse_cos']:.3f}")
    assert r["pred_collapse_cos"] > 0.9
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
