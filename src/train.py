"""Config-driven training / evaluation of EEG -> CLIP embedding decoders.

Models : ridge (PCA+ridge) | pca_mlp (PCA+MLP) | eegnet (EEGNet-style CNN)
Losses : mse | cosine | mse_cos | infonce          (torch models only; ridge is least squares)

Examples
  python src/train.py --model ridge --sub 1 2 3
  python src/train.py --model pca_mlp --loss cosine --sub 1
  python src/train.py --model eegnet --loss infonce --sub 1 --seed 0 1 2 --epochs 40
  python src/train.py --config configs/cnn_infonce.yaml --sub 2

Each run writes results/<name>/result.json (+ preds.npz, model.pt where applicable).
`run(cfg)` is also imported by time_resolved.py.
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

# macOS Accelerate emits spurious matmul RuntimeWarnings with numpy 2.x; results are correct
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")

from dataset import EEGDataset, build_splits
from evaluate import evaluate_retrieval, per_trial_two_way, similarity
from models import EEGNet, MLP, PCAFeaturizer, count_params

DEFAULTS = dict(
    # data
    proc_root="data/processed",
    emb_root="data/clip_embeddings",
    out_dir="results",
    name=None,
    sub=1,
    window_ms=None,           # e.g. [0, 600]; None = whole epoch
    average_train=False,      # average repeats of each training image
    val_concepts=100,
    center_targets=True,      # subtract train-split mean CLIP embedding (targets + candidates)
    # model / loss
    model="eegnet",           # ridge | pca_mlp | eegnet
    loss="mse",               # mse | cosine | mse_cos | infonce
    pca_components=256,
    ridge_alphas_rel=[1e-4, 1e-3, 1e-2, 1e-1, 1.0],   # alpha = rel * n_train_samples
    hidden=1024,
    depth=2,
    proj_hidden=0,            # eegnet head: 0 = linear, >0 = small MLP
    dropout=0.5,
    # optimisation (torch models)
    epochs=40,
    batch_size=256,
    lr=1e-3,
    weight_decay=1e-2,
    patience=8,
    temperature=0.07,         # initial InfoNCE temperature (learnable)
    num_workers=0,
    seed=0,
    device=None,
)


# ----------------------------------------------------------------------------- utils
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EmbeddingLoss(nn.Module):
    """Losses between predicted and target CLIP embeddings.

    infonce: symmetric InfoNCE against the other targets in the batch. Several trials in a
    batch can come from the SAME image (repeats); those off-diagonal pairs are masked out so
    they are not treated as negatives.
    """

    def __init__(self, kind="mse", init_temp=0.07):
        super().__init__()
        if kind not in ("mse", "cosine", "mse_cos", "infonce"):
            raise ValueError(f"unknown loss {kind}")
        self.kind = kind
        if kind == "infonce":
            self.log_scale = nn.Parameter(torch.tensor(float(np.log(1.0 / init_temp))))

    def forward(self, pred, target, ids=None):
        if self.kind in ("mse", "mse_cos"):
            mse = ((pred - target) ** 2).sum(-1).mean()
            if self.kind == "mse":
                return mse
        cos = 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
        if self.kind == "cosine":
            return cos
        if self.kind == "mse_cos":
            return mse + cos
        # infonce
        p = F.normalize(pred, dim=-1)
        t = F.normalize(target, dim=-1)
        logits = self.log_scale.exp().clamp(max=100.0) * p @ t.T
        n = len(p)
        if ids is not None:
            same = ids[:, None] == ids[None, :]
            mask = same & ~torch.eye(n, dtype=torch.bool, device=logits.device)
            logits = logits.masked_fill(mask, float("-inf"))
        labels = torch.arange(n, device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


@torch.no_grad()
def predict(model, x, device, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + bs], dtype=np.float32)).to(device)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out)


def val_score(pred, cand, ids):
    """Model-selection metric: single-trial 2-way retrieval accuracy on unseen val concepts."""
    return float(per_trial_two_way(similarity(pred, cand), ids).mean())


def train_torch(model, loss_fn, tr, va, cand_va, cfg, device, verbose=True):
    x, y, ids = tr
    dl = DataLoader(EEGDataset(x, y, ids), batch_size=cfg["batch_size"], shuffle=True,
                    drop_last=True, num_workers=cfg["num_workers"])
    params = list(model.parameters()) + list(loss_fn.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])

    best, best_state, bad, hist = -1.0, None, 0, []
    for ep in range(cfg["epochs"]):
        model.train()
        tot, n = 0.0, 0
        for xb, yb, ib in dl:
            xb, yb, ib = xb.to(device), yb.to(device), ib.to(device)
            loss = loss_fn(model(xb), yb, ib)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        sched.step()
        score = val_score(predict(model, va[0], device), cand_va, va[2])
        hist.append(dict(epoch=ep + 1, train_loss=tot / max(n, 1), val_two_way=score,
                         lr=sched.get_last_lr()[0]))
        if verbose:
            print(f"  ep {ep + 1:3d}  train_loss {tot / max(n, 1):.4f}  val_2way {score:.4f}")
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                if verbose:
                    print(f"  early stop at epoch {ep + 1}")
                break
    model.load_state_dict(best_state)
    return hist, best


# ----------------------------------------------------------------------------- main run
def run(cfg, data=None, verbose=True):
    """Train + evaluate one (model, loss, subject, seed, window) configuration.

    Returns (result_dict, extras_dict). `data` = pre-loaded subject dict (see dataset.load_subject).
    """
    cfg = {**DEFAULTS, **cfg}
    set_seed(cfg["seed"])
    device = cfg["device"] or ("cuda" if torch.cuda.is_available()
                              else "mps" if torch.backends.mps.is_available() else "cpu")
    window = tuple(cfg["window_ms"]) if cfg["window_ms"] else None

    s = build_splits(cfg["proc_root"], cfg["emb_root"], cfg["sub"], window,
                     cfg["average_train"], cfg["val_concepts"], cfg["seed"], data=data,
                     center_targets=cfg["center_targets"])
    x_tr, y_tr, id_tr = s["train"]
    x_va, y_va, id_va = s["val"]
    x_te_single, id_te = s["test_single"]
    x_te_avg = s["test_avg"][0]
    cand_te, cand_va = s["test_emb"], s["val_cand"]
    out_dim = y_tr.shape[1]
    n_ch, n_t = x_tr.shape[1:]

    t0 = time.time()
    history, best_val, state, n_params = [], None, None, None
    kind = cfg["model"]

    if kind == "ridge":
        from sklearn.linear_model import Ridge
        feat = PCAFeaturizer(cfg["pca_components"], whiten=False, seed=cfg["seed"]).fit(x_tr)
        f_tr, f_va = feat.transform(x_tr), feat.transform(x_va)
        best_val, best_model = -1.0, None
        for rel in cfg["ridge_alphas_rel"]:
            m = Ridge(alpha=rel * len(f_tr)).fit(f_tr, y_tr)
            sc = val_score(m.predict(f_va), cand_va, id_va)
            history.append(dict(alpha_rel=rel, val_two_way=sc))
            if verbose:
                print(f"  ridge alpha_rel={rel:g}  val_2way {sc:.4f}")
            if sc > best_val:
                best_val, best_model = sc, m
        pred_fn = lambda x: best_model.predict(feat.transform(x))
        n_params = int(best_model.coef_.size)

    elif kind == "pca_mlp":
        feat = PCAFeaturizer(cfg["pca_components"], whiten=True, seed=cfg["seed"]).fit(x_tr)
        f_tr, f_va = feat.transform(x_tr), feat.transform(x_va)
        model = MLP(feat.k, out_dim, cfg["hidden"], cfg["depth"], cfg["dropout"]).to(device)
        loss_fn = EmbeddingLoss(cfg["loss"], cfg["temperature"]).to(device)
        history, best_val = train_torch(model, loss_fn, (f_tr, y_tr, id_tr),
                                        (f_va, y_va, id_va), cand_va, cfg, device, verbose)
        pred_fn = lambda x: predict(model, feat.transform(x), device)
        n_params, state = count_params(model), model.state_dict()

    elif kind == "eegnet":
        model = EEGNet(n_ch, n_t, out_dim, dropout=cfg["dropout"],
                       proj_hidden=cfg["proj_hidden"]).to(device)
        loss_fn = EmbeddingLoss(cfg["loss"], cfg["temperature"]).to(device)
        history, best_val = train_torch(model, loss_fn, (x_tr, y_tr, id_tr),
                                        (x_va, y_va, id_va), cand_va, cfg, device, verbose)
        pred_fn = lambda x: predict(model, x, device)
        n_params, state = count_params(model), model.state_dict()

    else:
        raise ValueError(f"unknown model {kind}")

    pred_single = pred_fn(x_te_single)
    pred_avg = pred_fn(x_te_avg)
    result = dict(
        config={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        n_params=n_params,
        train_seconds=round(time.time() - t0, 1),
        val_best_two_way=float(best_val),
        test_single=evaluate_retrieval(pred_single, cand_te, id_te),
        test_avg=evaluate_retrieval(pred_avg, cand_te, np.arange(len(pred_avg))),
        history=history,
    )
    extras = dict(pred_single=pred_single, pred_avg=pred_avg, cand_te=cand_te,
                  id_te=id_te, state=state)
    return result, extras


# ----------------------------------------------------------------------------- CLI
def make_parser(description=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=None, help="YAML file with any of the options below")
    p.add_argument("--sub", type=int, nargs="+", default=[1], help="subject id(s)")
    p.add_argument("--seed", type=int, nargs="+", default=[0], help="seed(s)")
    p.add_argument("--window_ms", type=float, nargs=2, default=None, metavar=("START", "END"))
    for k, v in DEFAULTS.items():
        if k in ("sub", "seed", "window_ms") or isinstance(v, list):
            continue
        if isinstance(v, bool):
            p.add_argument(f"--{k}", action=argparse.BooleanOptionalAction, default=v)
        elif v is None:
            p.add_argument(f"--{k}", default=None)
        else:
            p.add_argument(f"--{k}", type=type(v), default=v)
    return p


def parse_with_config(p, argv=None):
    """Two-stage parse: YAML values become defaults, explicit CLI flags override them."""
    pre, _ = p.parse_known_args(argv)
    if pre.config:
        with open(pre.config) as f:
            ycfg = yaml.safe_load(f) or {}
        for k in ("sub", "seed"):
            if k in ycfg and not isinstance(ycfg[k], list):
                ycfg[k] = [ycfg[k]]
        p.set_defaults(**ycfg)
    args = p.parse_args(argv)
    cfg = vars(args)
    cfg.pop("config", None)
    return cfg


def auto_name(cfg):
    name = f"{cfg['model']}"
    if cfg["model"] != "ridge":
        name += f"_{cfg['loss']}"
    if cfg["window_ms"]:
        name += f"_w{int(cfg['window_ms'][0])}-{int(cfg['window_ms'][1])}"
    if cfg["average_train"]:
        name += "_avgtrain"
    return name


def main():
    cfg = parse_with_config(make_parser(__doc__))
    subs, seeds = cfg.pop("sub"), cfg.pop("seed")
    base = cfg.pop("name") or auto_name(cfg)

    for sub in subs:
        for seed in seeds:
            c = {**cfg, "sub": sub, "seed": seed}
            run_name = f"{base}_sub{sub:02d}_seed{seed}"
            print(f"\n=== {run_name} ===")
            result, extras = run(c)
            result["name"] = run_name

            out = os.path.join(cfg["out_dir"], run_name)
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "result.json"), "w") as f:
                json.dump(result, f, indent=1)
            np.savez_compressed(os.path.join(out, "preds.npz"),
                                pred_single=extras["pred_single"], pred_avg=extras["pred_avg"],
                                cand_te=extras["cand_te"], id_te=extras["id_te"])
            if extras["state"] is not None:
                torch.save(extras["state"], os.path.join(out, "model.pt"))

            ts, ta = result["test_single"], result["test_avg"]
            print(f"  single-trial: top1 {ts['top1']:.3f}  top5 {ts['top5']:.3f}  "
                  f"2way {ts['two_way']:.3f}  collapse_cos {ts['pred_collapse_cos']:.2f}")
            print(f"  repeat-avg  : top1 {ta['top1']:.3f}  top5 {ta['top5']:.3f}  "
                  f"2way {ta['two_way']:.3f}")
            print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
