"""Time-resolved decoding (Q3): how does decodability evolve after stimulus onset?

For every window the SAME model/loss/hyper-parameters are trained from scratch on that window
only and evaluated on the 200-way test retrieval task.

  sliding    : fixed-width windows [s, s+win) stepped across the epoch  -> "when is information
               present?"  (includes pre-stimulus windows: must sit at chance = sanity check)
  cumulative : windows [start, e) with growing e                         -> "when does it saturate?"

Examples
  python src/time_resolved.py --model ridge --sub 1 2 3 --win 50 --step 10 --mode both
  python src/time_resolved.py --model eegnet --loss cosine --epochs 15 --sub 1 --win 100 --step 20

Output: results/<name>_sub<k>_seed<s>/timeres_<mode>.json
(ridge is the default because it is fast; use eegnet with fewer epochs if time allows.)
"""
import json
import os

import numpy as np

from dataset import load_subject
from train import auto_name, make_parser, parse_with_config, run

KEEP = ("top1", "top1_ci", "top5", "top5_ci", "two_way", "two_way_ci", "mean_rank",
        "pred_collapse_cos")


def make_windows(times_s, win, step, mode):
    t = np.asarray(times_s) * 1000.0
    dt = float(np.median(np.diff(t)))
    t0, t_end = float(t.min()), float(t.max()) + dt
    wins = []
    if mode == "sliding":
        s = t0
        while s + win <= t_end + 1e-6:
            wins.append((s, s + win))
            s += step
    elif mode == "cumulative":
        start = max(0.0, t0)
        e = start + step
        while e <= t_end + 1e-6:
            wins.append((start, e))
            e += step
    else:
        raise ValueError(mode)
    return wins


def main():
    p = make_parser(__doc__)
    p.add_argument("--win", type=float, default=50.0, help="window width in ms (sliding)")
    p.add_argument("--step", type=float, default=10.0, help="window step in ms")
    p.add_argument("--mode", choices=["sliding", "cumulative", "both"], default="sliding")
    cfg = parse_with_config(p)
    win, step, mode = cfg.pop("win"), cfg.pop("step"), cfg.pop("mode")
    subs, seeds = cfg.pop("sub"), cfg.pop("seed")
    cfg.pop("window_ms", None)
    base = cfg.pop("name") or auto_name({**cfg, "window_ms": None})
    modes = ["sliding", "cumulative"] if mode == "both" else [mode]

    for sub in subs:
        data = load_subject(cfg["proc_root"], sub)       # load once per subject
        for seed in seeds:
            run_name = f"timeres_{base}_sub{sub:02d}_seed{seed}"
            out = os.path.join(cfg["out_dir"], run_name)
            os.makedirs(out, exist_ok=True)
            for m in modes:
                wins = make_windows(data["times"], win, step, m)
                print(f"\n=== {run_name} [{m}]: {len(wins)} windows ===")
                rows = []
                for i, (a, b) in enumerate(wins):
                    c = {**cfg, "sub": sub, "seed": seed, "window_ms": [a, b]}
                    res, _ = run(c, data=data, verbose=False)
                    row = dict(window_ms=[a, b], start=a, end=b, center=(a + b) / 2,
                               val_two_way=res["val_best_two_way"],
                               test_single={k: res["test_single"][k] for k in KEEP},
                               test_avg={k: res["test_avg"][k] for k in KEEP})
                    rows.append(row)
                    print(f"  [{i + 1:3d}/{len(wins)}] {a:6.0f}-{b:6.0f} ms  "
                          f"single top1 {row['test_single']['top1']:.3f}  "
                          f"avg top1 {row['test_avg']['top1']:.3f}  "
                          f"avg top5 {row['test_avg']['top5']:.3f}")
                payload = dict(config={**cfg, "sub": sub, "seed": seed}, mode=m, win=win,
                               step=step, name=run_name, windows=rows)
                with open(os.path.join(out, f"timeres_{m}.json"), "w") as f:
                    json.dump(payload, f, indent=1)
                print(f"  saved -> {os.path.join(out, f'timeres_{m}.json')}")


if __name__ == "__main__":
    main()
