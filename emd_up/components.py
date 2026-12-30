"""Shared vector autoencoder and dataset utilities for DUNE multi-view benchmarks."""
import os
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms


class VectorViewAE(nn.Module):
    """View-specific Encoder-Decoder + Contrastive Projector for multi-view vector data."""

    def __init__(self, in_dim: int, feat_dim: int = 256, emb_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        h1 = 512 if in_dim >= 256 else 256
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(h1, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
        )
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, emb_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(feat_dim, h1),
            nn.ReLU(inplace=True),
            nn.Linear(h1, in_dim),
        )

    def forward(self, x: torch.Tensor):
        h_raw = self.encoder(x)
        h = F.normalize(h_raw, dim=1)
        z = F.normalize(self.projector(h_raw), dim=1)
        x_rec = self.decoder(h_raw)
        return h, z, x_rec


class MultiViewCIFAR100Coarse(Dataset):
    """CIFAR-100 with 20 coarse superclasses and 2 strong augmented visual views."""

    def __init__(self, root: str = "data", views: int = 2, train: bool = True):
        from PIL import Image

        self.views = views
        self.Image = Image
        split = "train" if train else "test"
        fpath = os.path.join(root, "cifar-100-python", split)
        with open(fpath, "rb") as f:
            entry = pickle.load(f, encoding="bytes")
        self.images = entry[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        self.targets = entry[b"coarse_labels"]

        self.view_transforms = [
            transforms.Compose([
                transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0, inplace=False),
            ])
            for _ in range(views)
        ]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx: int):
        img = self.Image.fromarray(self.images[idx])
        views = [vt(img) for vt in self.view_transforms]
        return views, int(self.targets[idx])


def load_ytf_10k(seed: int = 42):
    """Load stratified 10,000 samples from YoutubeFace_sel.mat (31 classes, 5 views)."""
    import h5py
    from sklearn.preprocessing import StandardScaler

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fpath = os.path.join(root_dir, "data", "YoutubeFace_sel.mat")
    with h5py.File(fpath, "r") as hf:
        y_raw = np.squeeze(hf["Y"][:]).astype(np.int64)
        _, y_all = np.unique(y_raw, return_inverse=True)
        rng = np.random.RandomState(seed)
        classes = np.unique(y_all)
        per_cls = max(1, 10000 // len(classes))
        sel = []
        for c in classes:
            idx_c = np.where(y_all == c)[0]
            sel.append(rng.choice(idx_c, size=min(per_cls, len(idx_c)), replace=False))
        idx = np.concatenate(sel)
        idx_sorted = np.sort(idx)
        refs = hf["X"][:].ravel()
        views = []
        for ref in refs:
            arr = np.asarray(hf[ref][:], dtype=np.float32)
            sub = arr[idx_sorted] if arr.shape[0] == len(y_all) else arr[:, idx_sorted].T
            sub = np.nan_to_num(sub, nan=0.0, posinf=0.0, neginf=0.0)
            sub = StandardScaler().fit_transform(sub).astype(np.float32)
            views.append(sub)
        y_sub = y_all[idx_sorted]
        perm = rng.permutation(len(y_sub))
        views = [v[perm] for v in views]
        y_sub = y_sub[perm]
    return views, y_sub
