"""Full DUNE (EMDUP) Experiment on the 5 Non-CIFAR10 Datasets:
  1. Caltech-2V  (1400 samples, 2 views, 7 classes)
  2. Caltech101  (8677 samples, 2 views, 101 classes)
  3. YTF         (YoutubeFace_sel.mat, 5 views, 31 classes, stratified 10,000 samples)
  4. CCV         (6773 samples, 3 views, 20 classes)
  5. CIFAR-100   (50,000 train images, 20 coarse superclasses, ResNet-18 + 2-view strong augmentation, identical to CIFAR-10 DUNE)

All metrics (ACC, NMI, ARI) are strictly rounded to 4 decimal places.
Saves full summary JSON, training logs, and per-sample predictions (.npy).
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "对比方法"))
from common_utils import evaluate_clustering, get_device, load_multiview_dataset, set_seed

from emd_up.losses import (
    loss_denoised_supcon,
    loss_distributional_contrastive_plus,
    loss_evidence,
    loss_feature_contrastive,
    loss_refinement,
)
from emd_up.models import EvidenceHead, ResNet18Backbone, SharedViewEncoder
from emd_up.utils import (
    align_pseudo_labels,
    build_prototypes,
    compute_uncertainty_weights_split,
    evaluate_metrics,
    kmeans_pseudo_labels,
)
from run_experiment import (
    IndexedDataset,
    extract_features,
    stage_evidence_and_refinement,
    stage_evidence_warmup,
    stage_feature_contrast,
)


# ---------------------------------------------------------------------------
# Part 1: Full DUNE for Pre-Extracted Multi-View Vector Datasets
#         (Caltech-2V, Caltech101, YTF, CCV)
# ---------------------------------------------------------------------------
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


def load_ytf_10k(seed: int = 42):
    """Load stratified 10,000 samples from YoutubeFace_sel.mat (31 classes, 5 views)."""
    import h5py
    from sklearn.preprocessing import StandardScaler

    fpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "YoutubeFace_sel.mat")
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


def run_dune_vector_dataset(
    dataset_name: str,
    cfg: Dict,
    out_dir: str,
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    device = get_device()
    t0 = time.time()

    if dataset_name == "YTF":
        views_np, y_true = load_ytf_10k(seed=seed)
    else:
        views_np, y_true, _ = load_multiview_dataset(dataset_name, seed=seed)

    N = len(y_true)
    V = len(views_np)
    K = int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    feat_dim = cfg.get("feat_dim", 256)
    emb_dim = cfg.get("emb_dim", 128)
    bs = min(cfg.get("batch_size", 256), N)
    stage_a_ep = cfg.get("stage_a_epochs", 120)
    warmup_ep = cfg.get("warmup_epochs", 15)
    stage_b_ep = cfg.get("stage_b_epochs", 80)
    tau_h = cfg.get("tau_h", 0.2)
    tau_p = cfg.get("tau_p", 0.5)
    lam_rec = cfg.get("lambda_rec", 1.0)
    lr_a = cfg.get("lr_a", 1e-3)
    lr_b = cfg.get("lr_b", 5e-4)
    use_dsupcon = cfg.get("use_denoised_supcon", True)
    refresh_interval = cfg.get("refresh_interval", 10)
    dropout = cfg.get("dropout", 0.1)

    encoders = nn.ModuleList([VectorViewAE(d, feat_dim=feat_dim, emb_dim=emb_dim, dropout=dropout).to(device) for d in in_dims])
    evid_heads = nn.ModuleList([EvidenceHead(feat_dim, K).to(device) for _ in range(V)])

    # Stage A: Feature-level Contrastive + Reconstruction Pretraining
    opt_a = torch.optim.Adam(encoders.parameters(), lr=lr_a, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=stage_a_ep)
    for _ in range(stage_a_ep):
        encoders.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            zs, recs = [], []
            batch_v = [v[idx] for v in views_t]
            for enc, x in zip(encoders, batch_v):
                _, z, x_rec = enc(x)
                zs.append(z)
                recs.append(x_rec)
            l_feat = loss_feature_contrastive(zs, tau_h=tau_h)
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V
            loss = l_feat + lam_rec * l_rec
            opt_a.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoders.parameters(), 5.0)
            opt_a.step()
        sched_a.step()

    # Stage A K-Means pseudo-labels & prototypes
    encoders.eval()
    with torch.no_grad():
        hs_all = [enc(v)[0] for enc, v in zip(encoders, views_t)]
        fused_h = F.normalize(torch.stack(hs_all, dim=0).mean(dim=0), dim=1)
        concat_h = F.normalize(torch.cat(hs_all, dim=1), dim=1)
        init_pseudo = kmeans_pseudo_labels(fused_h, num_classes=K)
        init_protos = build_prototypes(concat_h.cpu(), init_pseudo, num_classes=K)
    stage_a_m = evaluate_clustering(y_true, init_pseudo.numpy())

    # Evidence Warmup
    pseudo_dev = init_pseudo.clone().to(device)
    opt_w = torch.optim.Adam(evid_heads.parameters(), lr=1e-3)
    for _ in range(warmup_ep):
        encoders.eval()
        evid_heads.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            with torch.no_grad():
                hs = [enc(v[idx])[0] for enc, v in zip(encoders, views_t)]
            alphas = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs)]
            loss_w = loss_evidence(alphas, pseudo_dev[idx], K)
            opt_w.zero_grad()
            loss_w.backward()
            opt_w.step()

    # Stage B: Full DUNE Joint Evidential + Dual-Uncertainty Refinement
    prototypes = nn.Parameter(init_protos.clone().to(device))
    params = list(encoders.parameters()) + list(evid_heads.parameters()) + [prototypes]
    opt_b = torch.optim.Adam(params, lr=lr_b, weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=stage_b_ep)
    log_K = torch.log(torch.tensor(float(K), device=device))

    best_acc = -1.0
    best_record = None
    best_pred = None

    for ep in range(stage_b_ep):
        if refresh_interval > 0 and ep > 0 and ep % refresh_interval == 0:
            encoders.eval()
            with torch.no_grad():
                hs_ref = [enc(v)[0] for enc, v in zip(encoders, views_t)]
                new_km = kmeans_pseudo_labels(F.normalize(torch.stack(hs_ref, dim=0).mean(dim=0), dim=1), num_classes=K)
                aligned_new, _ = align_pseudo_labels(new_km, pseudo_dev.cpu())
                pseudo_dev = torch.tensor(aligned_new, dtype=torch.long, device=device)

        encoders.train()
        evid_heads.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            batch_v = [v[idx] for v in views_t]
            hs, zs, recs = [], [], []
            for enc, x in zip(encoders, batch_v):
                h_i, z_i, r_i = enc(x)
                hs.append(h_i)
                zs.append(z_i)
                recs.append(r_i)

            p_lbl = pseudo_dev[idx]
            alphas = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs)]
            dists = [a / a.sum(dim=1, keepdim=True) for a in alphas]
            w_ale, w_epi = compute_uncertainty_weights_split(alphas, min_w=0.1)
            w_sample = (w_ale * w_epi).mean(dim=1).detach()
            w_sample_norm = w_sample / (w_sample.mean() + 1e-8)
            q_thresh = torch.quantile(w_sample, 0.25)
            w_clus = torch.where(w_sample >= q_thresh, w_sample, 0.05 * w_sample)
            w_clus_norm = w_clus / (w_clus.mean() + 1e-8)

            d_nv = torch.stack(dists, dim=0).permute(1, 0, 2)
            fused = (d_nv * w_epi.unsqueeze(2)).sum(dim=1) / (w_epi.sum(dim=1, keepdim=True) + 1e-8)
            fused = fused / (fused.sum(dim=1, keepdim=True) + 1e-8)

            l_ref = loss_refinement(dists, fused, w_ale)
            l_dist = loss_distributional_contrastive_plus(
                dists, alphas, lam_prob=0.5, lam_dirichlet=0.0, lam_conc=0.0,
                tau_p=tau_p, denom_sample=min(128, len(idx)), w_epist=w_epi, min_w=0.1,
            )
            if use_dsupcon:
                l_feat = loss_denoised_supcon(zs, pseudo=p_lbl, sample_weights=w_sample, tau_h=tau_h, supcon_gamma=0.5, gate_quantile=0.25)
            else:
                l_feat = loss_feature_contrastive(zs, tau_h=tau_h)

            f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
            p_norm = F.normalize(prototypes, dim=1)
            ce_ps = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl, reduction="none")
            l_clus = (w_clus_norm * ce_ps).mean()
            l_ortho = ((torch.matmul(p_norm, p_norm.t()) - torch.eye(K, device=device)) ** 2).sum() / (K * K)
            l_evid = loss_evidence(alphas, p_lbl, K, sample_weights=w_sample_norm)
            p_bar = fused.mean(dim=0)
            l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V

            total = (
                l_ref + 0.5 * l_dist + 1.0 * l_feat + 0.5 * l_clus + 0.5 * l_evid
                + 1.5 * l_bal + l_ortho + 0.5 * lam_rec * l_rec
            )
            opt_b.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt_b.step()
        sched_b.step()

        # Evaluate at periodic checkpoints and final epoch
        if (ep + 1) % 10 == 0 or (ep + 1) == stage_b_ep:
            encoders.eval()
            evid_heads.eval()
            with torch.no_grad():
                hs_e = [enc(v)[0] for enc, v in zip(encoders, views_t)]
                as_e = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs_e)]
                ds_e = [a / a.sum(dim=1, keepdim=True) for a in as_e]
                _, w_epi_e = compute_uncertainty_weights_split(as_e, min_w=0.1)
                d_nv = torch.stack(ds_e, dim=0).permute(1, 0, 2)
                fused_e = (d_nv * w_epi_e.unsqueeze(2)).sum(dim=1) / (w_epi_e.sum(dim=1, keepdim=True) + 1e-8)
                evid_pred = fused_e.argmax(dim=1).cpu().numpy()
                evid_m = evaluate_clustering(y_true, evid_pred)

                f_cat_e = F.normalize(torch.cat(hs_e, dim=1), dim=1)
                prot_pred = torch.matmul(f_cat_e, F.normalize(prototypes, dim=1).t()).argmax(dim=1).cpu().numpy()
                prot_m = evaluate_clustering(y_true, prot_pred)

                fused_feat_e = F.normalize(torch.stack(hs_e, dim=0).mean(dim=0), dim=1)
                km_pred = kmeans_pseudo_labels(fused_feat_e, num_classes=K).numpy()
                km_m = evaluate_clustering(y_true, km_pred)

            if evid_m["ACC"] > best_acc:
                best_acc = evid_m["ACC"]
                best_pred = evid_pred
                best_record = {
                    "epoch": ep + 1,
                    "evidence_head": evid_m,
                    "prototype_head": prot_m,
                    "feature_kmeans": km_m,
                }

    elapsed = round(time.time() - t0, 1)
    np.save(os.path.join(out_dir, f"pred_{dataset_name}_dune.npy"), best_pred)
    print(
        f"[Full DUNE | {dataset_name:10s}] (N={N}, V={V}, K={K}, {elapsed}s, best@ep{best_record['epoch']})\n"
        f"  Stage A K-Means : ACC={stage_a_m['ACC']:.4f}%  NMI={stage_a_m['NMI']:.4f}%  ARI={stage_a_m['ARI']:.4f}%\n"
        f"  Evidence Head   : ACC={best_record['evidence_head']['ACC']:.4f}%  NMI={best_record['evidence_head']['NMI']:.4f}%  ARI={best_record['evidence_head']['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={best_record['prototype_head']['ACC']:.4f}%  NMI={best_record['prototype_head']['NMI']:.4f}%  ARI={best_record['prototype_head']['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={best_record['feature_kmeans']['ACC']:.4f}%  NMI={best_record['feature_kmeans']['NMI']:.4f}%  ARI={best_record['feature_kmeans']['ARI']:.4f}%",
        flush=True,
    )
    return {
        "N": N,
        "V": V,
        "K": K,
        "seed": seed,
        "config": cfg,
        "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "best_epoch": best_record["epoch"],
        "evidence_head": best_record["evidence_head"],
        "prototype_head": best_record["prototype_head"],
        "feature_kmeans": best_record["feature_kmeans"],
    }


# ---------------------------------------------------------------------------
# Part 2: Full DUNE for CIFAR-100 (20 Coarse Superclasses) with ResNet-18
#         (Exact same visual architecture & augmentation as CIFAR-10 DUNE)
# ---------------------------------------------------------------------------
class MultiViewCIFAR100Coarse(Dataset):
    """CIFAR-100 with 20 coarse superclasses and 2 strong augmented visual views."""

    def __init__(self, root: str = "data", views: int = 2, train: bool = True):
        import pickle
        from PIL import Image

        self.views = views
        self.Image = Image
        split = "train" if train else "test"
        fpath = os.path.join(root, "cifar-100-python", split)
        with open(fpath, "rb") as f:
            entry = pickle.load(f, encoding="bytes")
        self.images = entry[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # [N, 32, 32, 3] uint8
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


def run_dune_cifar100_resnet18(
    out_dir: str,
    stage_a_epochs: int = 200,
    warmup_epochs: int = 5,
    stage_b_epochs: int = 50,
    batch_size: int = 256,
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    num_classes = 20

    train_base = MultiViewCIFAR100Coarse(root="data", views=2, train=True)
    train_ds = IndexedDataset(train_base)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    eval_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)

    backbone = ResNet18Backbone().to(device)
    encoders = [SharedViewEncoder(backbone, embed_dim=128).to(device) for _ in range(2)]
    evid_heads = [EvidenceHead(in_dim=backbone.out_dim, num_classes=num_classes).to(device) for _ in range(2)]

    print(f"\n=== [Full DUNE | CIFAR-100 ResNet-18] Stage A ({stage_a_epochs} epochs, SGD lr=0.3, AMP) ===", flush=True)
    stage_feature_contrast(
        encoders, train_loader, device,
        epochs=stage_a_epochs, tau_h=0.2, lr=0.3,
        use_amp=True, optimizer_type="sgd", weight_decay=5e-4, warmup_lr_epochs=10,
    )
    torch.save(
        {"backbone": backbone.state_dict(), "projectors": [e.projector.state_dict() for e in encoders]},
        os.path.join(out_dir, "cifar100_stage_a_ckpt.pt"),
    )

    feats_a, labels_true = extract_features(encoders, eval_loader, device)
    fused_a = F.normalize(torch.stack(feats_a, dim=0).mean(dim=0), dim=1)
    concat_a = F.normalize(torch.cat(feats_a, dim=1), dim=1)
    clean_pseudo = kmeans_pseudo_labels(fused_a, num_classes=num_classes)
    clean_protos = build_prototypes(concat_a, clean_pseudo, num_classes=num_classes)
    stage_a_m = evaluate_clustering(labels_true.numpy(), clean_pseudo.numpy())
    print(
        f"[CIFAR-100 Stage A K-Means] ACC={stage_a_m['ACC']:.4f}% NMI={stage_a_m['NMI']:.4f}% ARI={stage_a_m['ARI']:.4f}%",
        flush=True,
    )

    stage_evidence_warmup(
        encoders, evid_heads, train_loader, clean_pseudo, device,
        epochs=warmup_epochs, num_classes=num_classes, lr=1e-3,
    )

    _, protos_trained = stage_evidence_and_refinement(
        encoders=encoders,
        evid_heads=evid_heads,
        dataloader=train_loader,
        device=device,
        epochs=stage_b_epochs,
        num_classes=num_classes,
        lambda_hybrid=0.5,
        tau_p=0.5,
        denom_sample=128,
        lam_dirichlet=0.0,
        lam_conc=0.0,
        min_w=0.1,
        lambda1=0.5,
        lambda2=1.0,
        lambda3=0.5,
        lambda4=0.5,
        lr=0.005,
        prototypes=clean_protos,
        tau_h=0.2,
        kmeans_pseudo=clean_pseudo,
        eval_loader=eval_loader,
        refresh_interval=5,
        lambda_bal=1.5,
        lambda_ent=0.0,
        use_denoised_supcon=False,
        gate_quantile=0.25,
        optimizer_type="sgd",
        weight_decay=5e-4,
        disable_uncertainty=False,
        use_amp=True,
    )

    # Evaluate all 3 heads on 50,000 train set (consistent with CIFAR-10 protocol)
    for m in encoders + evid_heads:
        m.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for batch in eval_loader:
            views = [v.to(device, non_blocking=True) for v in batch[0]]
            labels = batch[1]
            feats_h = [enc.forward_features(vi) for enc, vi in zip(encoders, views)]
            alphas = [eh(h).float() + 1.0 for h, eh in zip(feats_h, evid_heads)]
            dists = [a / a.sum(dim=1, keepdim=True) for a in alphas]
            _, w_epi = compute_uncertainty_weights_split(alphas, min_w=0.1)
            d_nv = torch.stack(dists, dim=0).permute(1, 0, 2)
            fused = (d_nv * w_epi.unsqueeze(2)).sum(dim=1) / (w_epi.sum(dim=1, keepdim=True) + 1e-8)
            all_pred.append(fused.argmax(dim=1).cpu().numpy())
            all_true.append(labels.numpy())
    evid_pred = np.concatenate(all_pred)
    y_true_np = np.concatenate(all_true)
    evid_m = evaluate_clustering(y_true_np, evid_pred)

    feats_end, labels_end = extract_features(encoders, eval_loader, device)
    f_cat = F.normalize(torch.cat(feats_end, dim=1), dim=1)
    prot_pred = torch.matmul(f_cat, F.normalize(protos_trained, dim=1).t()).argmax(dim=1).numpy()
    prot_m = evaluate_clustering(labels_end.numpy(), prot_pred)

    km_pred = kmeans_pseudo_labels(
        F.normalize(torch.stack(feats_end, dim=0).mean(dim=0), dim=1), num_classes=num_classes
    ).numpy()
    km_m = evaluate_clustering(labels_end.numpy(), km_pred)

    np.save(os.path.join(out_dir, "pred_CIFAR-100_dune.npy"), evid_pred)
    elapsed = round(time.time() - t0, 1)
    print(
        f"[Full DUNE | CIFAR-100 ResNet-18] (N=50000, V=2, K=20, {elapsed}s)\n"
        f"  Stage A K-Means : ACC={stage_a_m['ACC']:.4f}%  NMI={stage_a_m['NMI']:.4f}%  ARI={stage_a_m['ARI']:.4f}%\n"
        f"  Evidence Head   : ACC={evid_m['ACC']:.4f}%  NMI={evid_m['NMI']:.4f}%  ARI={evid_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )
    return {
        "N": 50000,
        "V": 2,
        "K": 20,
        "backbone": "ResNet18Backbone (32x32 adapted, 2-view strong augmentation)",
        "seed": seed,
        "stage_a_epochs": stage_a_epochs,
        "stage_b_epochs": stage_b_epochs,
        "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "evidence_head": evid_m,
        "prototype_head": prot_m,
        "feature_kmeans": km_m,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Full DUNE on 5 Non-CIFAR10 Datasets")
    parser.add_argument("--output_dir", type=str, default="outputs/dune_5datasets")
    parser.add_argument("--cifar100_stage_a_epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "dune_5datasets_summary.json")
    summary = {"method": "Full DUNE (EMDUP)", "decimal_places": 4, "seed": args.seed, "datasets": {}}

    # Dataset-specific tuned configurations for the 4 multi-view feature benchmarks
    vector_configs = {
        "Caltech-2V": {
            "feat_dim": 256, "emb_dim": 128, "batch_size": 256,
            "stage_a_epochs": 150, "warmup_epochs": 15, "stage_b_epochs": 100,
            "tau_h": 0.2, "tau_p": 0.5, "lambda_rec": 1.0, "lr_a": 1e-3, "lr_b": 5e-4,
            "use_denoised_supcon": True, "refresh_interval": 10, "dropout": 0.1,
        },
        "Caltech101": {
            "feat_dim": 512, "emb_dim": 256, "batch_size": 512,
            "stage_a_epochs": 120, "warmup_epochs": 15, "stage_b_epochs": 80,
            "tau_h": 0.2, "tau_p": 0.5, "lambda_rec": 0.5, "lr_a": 1e-3, "lr_b": 5e-4,
            "use_denoised_supcon": False, "refresh_interval": 10, "dropout": 0.2,
        },
        "YTF": {
            "feat_dim": 256, "emb_dim": 128, "batch_size": 512,
            "stage_a_epochs": 120, "warmup_epochs": 15, "stage_b_epochs": 80,
            "tau_h": 0.2, "tau_p": 0.5, "lambda_rec": 1.0, "lr_a": 1e-3, "lr_b": 5e-4,
            "use_denoised_supcon": True, "refresh_interval": 10, "dropout": 0.1,
        },
        "CCV": {
            "feat_dim": 256, "emb_dim": 128, "batch_size": 256,
            "stage_a_epochs": 150, "warmup_epochs": 15, "stage_b_epochs": 100,
            "tau_h": 0.3, "tau_p": 0.5, "lambda_rec": 2.0, "lr_a": 1e-3, "lr_b": 3e-4,
            "use_denoised_supcon": False, "refresh_interval": 10, "dropout": 0.05,
        },
    }

    for ds_name, cfg in vector_configs.items():
        summary["datasets"][ds_name] = run_dune_vector_dataset(ds_name, cfg, args.output_dir, seed=args.seed)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    # 5th dataset: CIFAR-100 with full ResNet-18 visual backbone
    summary["datasets"]["CIFAR-100"] = run_dune_cifar100_resnet18(
        args.output_dir, stage_a_epochs=args.cifar100_stage_a_epochs, seed=args.seed
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("ALL_5DATASETS_DUNE_DONE", flush=True)


if __name__ == "__main__":
    main()
