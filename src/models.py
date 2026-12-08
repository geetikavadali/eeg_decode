"""Models: PCA featuriser (for the baselines), MLP head, EEGNet-style CNN.

All torch models map an EEG input to a vector in CLIP embedding space.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA


class PCAFeaturizer:
    """Flatten (N, C, T) -> PCA features. Fit on TRAIN only.

    whiten=True gives unit-variance components (good for the MLP); for ridge we keep the
    natural variance and just rescale globally so a relative alpha grid is meaningful.
    """

    def __init__(self, n_components=256, whiten=True, seed=0):
        self.n_components = n_components
        self.whiten = whiten
        self.seed = seed

    def fit(self, x):
        flat = x.reshape(len(x), -1)
        k = int(min(self.n_components, flat.shape[1], flat.shape[0] - 1))
        self.pca = PCA(n_components=k, whiten=self.whiten, svd_solver="randomized",
                       random_state=self.seed).fit(flat)
        self.scale = 1.0
        if not self.whiten:
            self.scale = float(self.pca.transform(flat[: min(len(flat), 5000)]).std() + 1e-8)
        self.k = k
        return self

    def transform(self, x):
        flat = x.reshape(len(x), -1)
        return (self.pca.transform(flat) / self.scale).astype(np.float32)


class MLP(nn.Module):
    """Plain MLP on (flattened) features -> embedding."""

    def __init__(self, in_dim, out_dim, hidden=1024, depth=2, dropout=0.3):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))


class EEGNet(nn.Module):
    """EEGNet-style CNN (Lawhern et al. 2018) with a regression head onto CLIP space.

    input  (B, C, T) or (B, 1, C, T)
    block1 temporal conv (1 x k1) -> depthwise spatial conv (C x 1) -> BN, ELU, avgpool, dropout
    block2 separable conv (depthwise 1 x k2 + pointwise) -> BN, ELU, avgpool, dropout
    head   Linear (or small projection MLP if proj_hidden > 0) -> out_dim

    Kernel sizes / pooling adapt to short windows (needed for the time-resolved analysis).
    """

    def __init__(self, n_ch, n_t, out_dim, F1=16, D=2, F2=32, k1=25, k2=9,
                 dropout=0.5, proj_hidden=0):
        super().__init__()
        k1 = max(3, min(k1, n_t))
        p1 = 2 if n_t >= 16 else 1
        t1 = n_t // p1
        p2 = 2 if t1 >= 8 else 1
        k2 = max(3, min(k2, t1))

        self.temporal = nn.Sequential(
            nn.Conv2d(1, F1, (1, k1), padding="same", bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, p1)), nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, k2), padding="same", groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, p2)), nn.Dropout(dropout),
        )

        self.eval()
        with torch.no_grad():
            feat_dim = self._features(torch.zeros(2, n_ch, n_t)).shape[1]
        self.train()

        if proj_hidden and proj_hidden > 0:
            self.head = nn.Sequential(
                nn.Linear(feat_dim, proj_hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(proj_hidden, out_dim),
            )
        else:
            self.head = nn.Linear(feat_dim, out_dim)
        self.feat_dim = feat_dim

    def _features(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.separable(x)
        return x.flatten(1)

    def forward(self, x):
        return self.head(self._features(x))

    def spatial_filters(self):
        """Depthwise spatial kernels, shape (F1*D, C) - for topomap / channel-importance plots."""
        w = self.spatial[0].weight.detach().cpu().numpy()  # (F1*D, 1, C, 1)
        return w[:, 0, :, 0]


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
