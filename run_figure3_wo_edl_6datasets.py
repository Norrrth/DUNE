"""Figure 3 Ablation: Genuine w/o EDL (Standard Softmax Head, No Dirichlet, All Uncertainty Weights = 1, No L_evid)
across ALL 6 Datasets using the EXACT same best per-dataset hyperparameters, encoders, and Stage A protocol as Full DUNE:
  - Caltech-2V : c2v_tau05_norec_dsup_ep80 (SoftmaxHead, w=1, no L_evid)
  - CIFAR-10   : already completed in outputs/wo_edl_ablation/wo_edl_summary.json (43.1240 / 30.6087 / 19.2672)
  - Caltech101 : dune_5datasets best config (SoftmaxHead, w=1, no L_evid)
  - YTF        : dune_5datasets best config (SoftmaxHead, w=1, no L_evid)
  - CCV        : ccv_v5_h512_f256_m001 (SoftmaxHead, w=1, no L_evid)
  - CIFAR-100  : ResNet-18 reusing outputs/dune_5datasets/cifar100_stage_a_ckpt.pt (SoftmaxHead, w=1, no L_evid)

All metrics (ACC, NMI, ARI) are strictly rounded to 4 decimal places; per-sample predictions (.npy) are saved.
"""
import argparse
import copy
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "对比方法"))
from common_utils import evaluate_clustering, get_device, load_multiview_dataset, set_seed

from emd_up.losses import (
    _hybrid_distance,
    loss_denoised_supcon,
    loss_feature_contrastive,
    loss_refinement,
)
from emd_up.models import ResNet18Backbone, SharedViewEncoder
from emd_up.utils import (
    align_pseudo_labels,
    build_prototypes,
    kmeans_pseudo_labels,
)
from run_ccv_push30 import SphericalViewAE, load_ccv_std
from run_ccv_v5 import loss_margin_contrastive
from run_dune_5datasets import MultiViewCIFAR100Coarse, VectorViewAE, load_ytf_10k
from run_experiment import (
    IndexedDataset,
    _build_optimizer_and_scheduler,
    _encode_pair,
    _unique_params,
    extract_features,
)


class SoftmaxHead(nn.Module):
    """Standard Softmax classification head (no Dirichlet distribution)."""

    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, num_classes),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp(h)  # raw logits


def loss_dist_softmax_vec(
    dists: List[torch.Tensor], lam_hybrid: float = 0.5, tau_p: float = 0.5, denom_sample: int = 128
) -> torch.Tensor:
    """Vectorized unweighted distributional contrastive loss on Softmax probabilities (w = 1)."""
    V = len(dists)
    N = dists[0].size(0)
    device = dists[0].device
    sample_idx = torch.arange(N, device=device) if denom_sample >= N else torch.randperm(N, device=device)[:denom_sample]

    num = torch.zeros(N, device=device, dtype=torch.float32)
    for v in range(V):
        for v2 in range(V):
            if v != v2:
                num = num + torch.exp(-_hybrid_distance(dists[v], dists[v2], lam_hybrid) / tau_p)

    den = torch.zeros(N, device=device, dtype=torch.float32)
    for v in range(V):
        pi = dists[v].unsqueeze(1)
        for v2 in range(V):
            pj = dists[v2][sample_idx].unsqueeze(0)
            den = den + torch.exp(-_hybrid_distance(pi, pj, lam_hybrid) / tau_p).sum(dim=1)

    return (-torch.log(num / (den + 1e-8) + 1e-8)).mean()


def run_vector_wo_edl(dataset_name: str, cfg: Dict, out_dir: str, seed: int = 42) -> Dict:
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

    feat_dim = cfg["feat_dim"]
    emb_dim = cfg["emb_dim"]
    bs = min(cfg["batch_size"], N)
    stage_a_ep = cfg["stage_a_epochs"]
    warmup_ep = cfg["warmup_epochs"]
    stage_b_ep = cfg["stage_b_epochs"]
    tau_h = cfg["tau_h"]
    tau_p = cfg["tau_p"]
    lam_rec = cfg["lambda_rec"]
    lr_a = cfg["lr_a"]
    lr_b = cfg["lr_b"]
    use_dsupcon = cfg["use_denoised_supcon"]
    refresh_interval = cfg["refresh_interval"]
    dropout = cfg["dropout"]

    encoders = nn.ModuleList([VectorViewAE(d, feat_dim=feat_dim, emb_dim=emb_dim, dropout=dropout).to(device) for d in in_dims])
    softmax_heads = nn.ModuleList([SoftmaxHead(feat_dim, K).to(device) for _ in range(V)])

    # Stage A (identical to Full DUNE)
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
            loss = loss_feature_contrastive(zs, tau_h=tau_h)
            if lam_rec > 0.0:
                loss = loss + lam_rec * (sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V)
            opt_a.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoders.parameters(), 5.0)
            opt_a.step()
        sched_a.step()

    encoders.eval()
    with torch.no_grad():
        hs_all = [enc(v)[0] for enc, v in zip(encoders, views_t)]
        fused_h = F.normalize(torch.stack(hs_all, dim=0).mean(dim=0), dim=1)
        concat_h = F.normalize(torch.cat(hs_all, dim=1), dim=1)
        init_pseudo = kmeans_pseudo_labels(fused_h, num_classes=K)
        init_protos = build_prototypes(concat_h.cpu(), init_pseudo, num_classes=K)
    stage_a_m = evaluate_clustering(y_true, init_pseudo.numpy())

    # Standard Cross-Entropy Warmup for Softmax heads (no EDL)
    pseudo_dev = init_pseudo.clone().to(device)
    opt_w = torch.optim.Adam(softmax_heads.parameters(), lr=1e-3)
    for _ in range(warmup_ep):
        encoders.eval()
        softmax_heads.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            with torch.no_grad():
                hs = [enc(v[idx])[0] for enc, v in zip(encoders, views_t)]
            loss_w = sum(F.cross_entropy(sh(h), pseudo_dev[idx]) for sh, h in zip(softmax_heads, hs)) / V
            opt_w.zero_grad()
            loss_w.backward()
            opt_w.step()

    # Stage B: w/o EDL (Softmax probabilities, all uncertainty weights = 1, no L_evid)
    prototypes = nn.Parameter(init_protos.clone().to(device))
    params = list(encoders.parameters()) + list(softmax_heads.parameters()) + [prototypes]
    opt_b = torch.optim.Adam(params, lr=lr_b, weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=stage_b_ep)
    log_K = torch.log(torch.tensor(float(K), device=device))

    for ep in range(stage_b_ep):
        if refresh_interval > 0 and ep > 0 and ep % refresh_interval == 0:
            encoders.eval()
            with torch.no_grad():
                hs_ref = [enc(v)[0] for enc, v in zip(encoders, views_t)]
                new_km = kmeans_pseudo_labels(F.normalize(torch.stack(hs_ref, dim=0).mean(dim=0), dim=1), num_classes=K)
                aligned_new, _ = align_pseudo_labels(new_km, pseudo_dev.cpu())
                pseudo_dev = torch.tensor(aligned_new, dtype=torch.long, device=device)

        encoders.train()
        softmax_heads.train()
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

            n_b = len(idx)
            p_lbl = pseudo_dev[idx]
            dists = [F.softmax(sh(h), dim=1) for sh, h in zip(softmax_heads, hs)]
            ones_nv = torch.ones((n_b, V), device=device)
            fused = torch.stack(dists, dim=0).mean(dim=0)
            fused = fused / (fused.sum(dim=1, keepdim=True) + 1e-8)

            l_ref = loss_refinement(dists, fused, ones_nv)
            l_dist = loss_dist_softmax_vec(dists, lam_hybrid=0.5, tau_p=tau_p, denom_sample=min(128, n_b))
            if use_dsupcon:
                l_feat = loss_denoised_supcon(zs, pseudo=p_lbl, sample_weights=None, tau_h=tau_h, supcon_gamma=0.5, gate_quantile=0.0)
            else:
                l_feat = loss_feature_contrastive(zs, tau_h=tau_h)

            f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
            p_norm = F.normalize(prototypes, dim=1)
            l_clus = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl)
            l_ortho = ((torch.matmul(p_norm, p_norm.t()) - torch.eye(K, device=device)) ** 2).sum() / (K * K)
            p_bar = fused.mean(dim=0)
            l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V

            total = (
                l_ref + 0.5 * l_dist + 1.0 * l_feat + 0.5 * l_clus
                + 1.5 * l_bal + l_ortho + 0.5 * lam_rec * l_rec
            )
            opt_b.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt_b.step()
        sched_b.step()

    encoders.eval()
    softmax_heads.eval()
    with torch.no_grad():
        hs_e = [enc(v)[0] for enc, v in zip(encoders, views_t)]
        ds_e = [F.softmax(sh(h), dim=1) for sh, h in zip(softmax_heads, hs_e)]
        fused_e = torch.stack(ds_e, dim=0).mean(dim=0)
        sm_pred = fused_e.argmax(dim=1).cpu().numpy()
        sm_m = evaluate_clustering(y_true, sm_pred)

        f_cat_e = F.normalize(torch.cat(hs_e, dim=1), dim=1)
        prot_pred = torch.matmul(f_cat_e, F.normalize(prototypes, dim=1).t()).argmax(dim=1).cpu().numpy()
        prot_m = evaluate_clustering(y_true, prot_pred)

        km_pred = kmeans_pseudo_labels(F.normalize(torch.stack(hs_e, dim=0).mean(dim=0), dim=1), num_classes=K).numpy()
        km_m = evaluate_clustering(y_true, km_pred)

    elapsed = round(time.time() - t0, 1)
    np.save(os.path.join(out_dir, f"pred_{dataset_name}_wo_edl.npy"), sm_pred)
    print(
        f"[Figure3 w/o EDL (Softmax) | {dataset_name:10s}] ({elapsed}s)\n"
        f"  Softmax Head    : ACC={sm_m['ACC']:.4f}%  NMI={sm_m['NMI']:.4f}%  ARI={sm_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )
    return {
        "N": N, "V": V, "K": K, "seed": seed, "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "softmax_head": sm_m, "prototype_head": prot_m, "feature_kmeans": km_m,
    }


def run_ccv_wo_edl(out_dir: str, seed: int = 42) -> Dict:
    """Identical to best CCV v5 (ccv_v5_h512_f256_m001) except SoftmaxHead, w=1, no L_evid."""
    set_seed(seed)
    device = get_device()
    t0 = time.time()

    views_np, y_true = load_ccv_std()
    N = len(y_true)
    V = len(views_np)
    K = int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    bs = 256
    encoders = nn.ModuleList([SphericalViewAE(d, hidden_dim=512, feat_dim=256).to(device) for d in in_dims])
    softmax_heads = nn.ModuleList([SoftmaxHead(256, K).to(device) for _ in range(V)])

    # Stage A (identical)
    opt_a = torch.optim.Adam(encoders.parameters(), lr=1e-3, weight_decay=1e-4)
    centroids, cluster_ids = None, None
    for ep in range(100):
        if ep >= 10 and ep % 10 == 0:
            encoders.eval()
            with torch.no_grad():
                hs_all = [enc(v)[0] for enc, v in zip(encoders, views_t)]
                fused = F.normalize(torch.stack(hs_all, dim=0).mean(dim=0), dim=1)
                km = KMeans(n_clusters=K, n_init=20, random_state=seed)
                cids = km.fit_predict(fused.cpu().numpy())
                centroids = F.normalize(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=device), dim=1)
                cluster_ids = torch.tensor(cids, dtype=torch.long, device=device)

        encoders.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            batch_v = [v[idx] for v in views_t]
            hs, recs = [], []
            for enc, x in zip(encoders, batch_v):
                h_i, _, r_i = enc(x)
                hs.append(h_i)
                recs.append(r_i)
            l_feat = loss_margin_contrastive(hs, tau_h=0.1, margin=0.001)
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V
            loss = l_feat + 0.5 * l_rec
            if centroids is not None:
                c_tgt = centroids[cluster_ids[idx]]
                l_km = sum((1.0 - (h * c_tgt).sum(dim=1)).mean() for h in hs) / V
                loss = loss + 0.5 * l_km
            opt_a.zero_grad()
            loss.backward()
            opt_a.step()

    encoders.eval()
    with torch.no_grad():
        hs_all = [enc(v)[0] for enc, v in zip(encoders, views_t)]
        fused_h = F.normalize(torch.stack(hs_all, dim=0).mean(dim=0), dim=1)
        concat_h = F.normalize(torch.cat(hs_all, dim=1), dim=1)
        init_pseudo = kmeans_pseudo_labels(fused_h, num_classes=K)
        init_protos = build_prototypes(concat_h.cpu(), init_pseudo, num_classes=K)
    stage_a_m = evaluate_clustering(y_true, init_pseudo.numpy())

    # Standard CE Warmup for Softmax heads
    pseudo_dev = init_pseudo.clone().to(device)
    opt_w = torch.optim.Adam(softmax_heads.parameters(), lr=2e-3)
    for _ in range(30):
        encoders.eval()
        softmax_heads.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            with torch.no_grad():
                hs = [enc(v[idx])[0] for enc, v in zip(encoders, views_t)]
            loss_w = sum(F.cross_entropy(sh(h), pseudo_dev[idx]) for sh, h in zip(softmax_heads, hs)) / V
            opt_w.zero_grad()
            loss_w.backward()
            opt_w.step()

    # Stage B: Softmax, w=1, no L_evid
    prototypes = nn.Parameter(init_protos.clone().to(device))
    params = list(encoders.parameters()) + list(softmax_heads.parameters()) + [prototypes]
    opt_b = torch.optim.Adam(params, lr=1e-4, weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=30)

    for ep in range(30):
        if ep > 0 and ep % 5 == 0:
            encoders.eval()
            with torch.no_grad():
                hs_ref = [enc(v)[0] for enc, v in zip(encoders, views_t)]
                new_km = kmeans_pseudo_labels(F.normalize(torch.stack(hs_ref, dim=0).mean(dim=0), dim=1), num_classes=K)
                aligned_new, _ = align_pseudo_labels(new_km, pseudo_dev.cpu())
                pseudo_dev = torch.tensor(aligned_new, dtype=torch.long, device=device)

        encoders.train()
        softmax_heads.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            batch_v = [v[idx] for v in views_t]
            hs, recs = [], []
            for enc, x in zip(encoders, batch_v):
                h_i, _, r_i = enc(x)
                hs.append(h_i)
                recs.append(r_i)

            n_b = len(idx)
            p_lbl = pseudo_dev[idx]
            dists = [F.softmax(sh(h), dim=1) for sh, h in zip(softmax_heads, hs)]
            ones_nv = torch.ones((n_b, V), device=device)
            fused = torch.stack(dists, dim=0).mean(dim=0)
            fused = fused / (fused.sum(dim=1, keepdim=True) + 1e-8)

            l_ref = loss_refinement(dists, fused, ones_nv)
            l_dist = loss_dist_softmax_vec(dists, lam_hybrid=0.5, tau_p=0.5, denom_sample=min(128, n_b))
            l_feat = loss_margin_contrastive(hs, tau_h=0.1, margin=0.001)
            f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
            p_norm = F.normalize(prototypes, dim=1)
            l_clus = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl)
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V

            total = 0.2 * l_ref + 0.1 * l_dist + 1.0 * l_feat + 0.5 * l_clus + 0.5 * l_rec
            opt_b.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt_b.step()
        sched_b.step()

    encoders.eval()
    softmax_heads.eval()
    with torch.no_grad():
        hs_e = [enc(v)[0] for enc, v in zip(encoders, views_t)]
        ds_e = [F.softmax(sh(h), dim=1) for sh, h in zip(softmax_heads, hs_e)]
        fused_e = torch.stack(ds_e, dim=0).mean(dim=0)
        sm_pred = fused_e.argmax(dim=1).cpu().numpy()
        sm_m = evaluate_clustering(y_true, sm_pred)

        f_cat_e = F.normalize(torch.cat(hs_e, dim=1), dim=1)
        prot_pred = torch.matmul(f_cat_e, F.normalize(prototypes, dim=1).t()).argmax(dim=1).cpu().numpy()
        prot_m = evaluate_clustering(y_true, prot_pred)

        km_pred = kmeans_pseudo_labels(F.normalize(torch.stack(hs_e, dim=0).mean(dim=0), dim=1), num_classes=K).numpy()
        km_m = evaluate_clustering(y_true, km_pred)

    elapsed = round(time.time() - t0, 1)
    np.save(os.path.join(out_dir, "pred_CCV_wo_edl.npy"), sm_pred)
    print(
        f"[Figure3 w/o EDL (Softmax) | CCV       ] ({elapsed}s)\n"
        f"  Softmax Head    : ACC={sm_m['ACC']:.4f}%  NMI={sm_m['NMI']:.4f}%  ARI={sm_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )
    return {
        "N": N, "V": V, "K": K, "seed": seed, "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "softmax_head": sm_m, "prototype_head": prot_m, "feature_kmeans": km_m,
    }


def run_cifar100_wo_edl(out_dir: str, stage_a_ckpt: str, seed: int = 42) -> Dict:
    """Identical to Full DUNE CIFAR-100 ResNet-18 except SoftmaxHead, w=1, no L_evid."""
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    num_classes = 20

    train_base = MultiViewCIFAR100Coarse(root="data", views=2, train=True)
    train_ds = IndexedDataset(train_base)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    eval_loader = DataLoader(train_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)

    backbone = ResNet18Backbone().to(device)
    encoders = [SharedViewEncoder(backbone, embed_dim=128).to(device) for _ in range(2)]
    softmax_heads = [SoftmaxHead(in_dim=backbone.out_dim, num_classes=num_classes).to(device) for _ in range(2)]

    ckpt = torch.load(stage_a_ckpt, map_location=device)
    backbone.load_state_dict(copy.deepcopy(ckpt["backbone"]))
    for enc, sd in zip(encoders, ckpt["projectors"]):
        enc.projector.load_state_dict(copy.deepcopy(sd))

    feats_a, labels_true = extract_features(encoders, eval_loader, device)
    fused_a = F.normalize(torch.stack(feats_a, dim=0).mean(dim=0), dim=1)
    concat_a = F.normalize(torch.cat(feats_a, dim=1), dim=1)
    clean_pseudo = kmeans_pseudo_labels(fused_a, num_classes=num_classes)
    clean_protos = build_prototypes(concat_a, clean_pseudo, num_classes=num_classes)
    stage_a_m = evaluate_clustering(labels_true.numpy(), clean_pseudo.numpy())
    print(f"[CIFAR-100 Stage A] ACC={stage_a_m['ACC']:.4f}% NMI={stage_a_m['NMI']:.4f}% ARI={stage_a_m['ARI']:.4f}%", flush=True)

    # Warmup Softmax heads (5 epochs, standard CE)
    pseudo_dev = clean_pseudo.to(device)
    opt_w = torch.optim.Adam(_unique_params(softmax_heads), lr=1e-3)
    sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=5)
    for ep in range(5):
        for enc in encoders:
            enc.eval()
        for sh in softmax_heads:
            sh.train()
        tot = 0.0
        for batch in train_loader:
            views = [v.to(device, non_blocking=True) for v in batch[0]]
            idx = batch[2].to(device, non_blocking=True)
            with torch.no_grad():
                hs = [enc.forward_features(vi) for enc, vi in zip(encoders, views)]
            loss_w = sum(F.cross_entropy(sh(h), pseudo_dev[idx]) for sh, h in zip(softmax_heads, hs)) / 2.0
            opt_w.zero_grad()
            loss_w.backward()
            opt_w.step()
            tot += loss_w.item()
        sched_w.step()
        print(f"[CIFAR-100 Softmax Warmup] Epoch {ep+1}/5 CE={tot/len(train_loader):.4f}", flush=True)

    # Stage B (50 epochs, SGD lr=0.005, AMP, all weights=1, no L_evid)
    prototypes = nn.Parameter(clean_protos.clone().detach().to(device))
    current_pseudo = clean_pseudo.clone().detach().to(device)
    params = _unique_params(encoders + softmax_heads, extra_params=[prototypes])
    optimizer, scheduler = _build_optimizer_and_scheduler(
        params, lr=0.005, epochs=50, optimizer_type="sgd", weight_decay=5e-4, warmup_lr_epochs=0
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    log_K = torch.log(torch.tensor(float(num_classes), device=device))

    for epoch in range(50):
        if epoch > 0 and epoch % 5 == 0:
            feats_ref, _ = extract_features(encoders, eval_loader, device)
            fused_ref = F.normalize(torch.stack(feats_ref, dim=0).mean(dim=0), dim=1)
            new_km = kmeans_pseudo_labels(fused_ref, num_classes=num_classes)
            aligned_new, _ = align_pseudo_labels(new_km, current_pseudo.cpu())
            current_pseudo = torch.tensor(aligned_new, dtype=torch.long, device=device)

        for m in encoders + softmax_heads:
            m.train()
        tot_ref = tot_dist = tot_feat = tot_clus = tot_bal = 0.0
        for batch in train_loader:
            views = [v.to(device, non_blocking=True) for v in batch[0]]
            idx = batch[2].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pairs = [_encode_pair(enc, vi) for enc, vi in zip(encoders, views)]
                feats_h = [p[0] for p in pairs]
                feats_z = [p[1] for p in pairs]
                logits_list = [sh(h) for h, sh in zip(feats_h, softmax_heads)]

            feats_h_f = [h.float() for h in feats_h]
            feats_z_f = [z.float() for z in feats_z]
            dists = [F.softmax(lg.float(), dim=1) for lg in logits_list]
            N_b = feats_h_f[0].size(0)
            ones_nv = torch.ones((N_b, 2), device=device)
            fused = torch.stack(dists, dim=0).mean(dim=0)
            fused = fused / (fused.sum(dim=1, keepdim=True) + 1e-8)
            pseudo = current_pseudo[idx]

            l_ref = loss_refinement(dists, fused, ones_nv)
            l_dist = loss_dist_softmax_vec(dists, lam_hybrid=0.5, tau_p=0.5, denom_sample=128)
            l_feat = loss_feature_contrastive(feats_z_f, tau_h=0.2)
            f_cat = F.normalize(torch.cat(feats_h_f, dim=1), dim=1)
            p_norm = F.normalize(prototypes, dim=1)
            l_clus = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, pseudo)
            l_ortho = ((torch.matmul(p_norm, p_norm.t()) - torch.eye(num_classes, device=device)) ** 2).sum() / (num_classes * num_classes)
            p_bar = fused.mean(dim=0)
            l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()

            total = l_ref + 0.5 * l_dist + 1.0 * l_feat + 0.5 * l_clus + 1.5 * l_bal + l_ortho
            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()

            tot_ref += l_ref.item()
            tot_dist += l_dist.item()
            tot_feat += l_feat.item()
            tot_clus += l_clus.item()
            tot_bal += l_bal.item()
        scheduler.step()
        if (epoch + 1) <= 5 or (epoch + 1) % 10 == 0:
            nb = len(train_loader)
            print(
                f"[CIFAR-100 w/o EDL (Softmax)] Epoch {epoch+1}/50 "
                f"ref={tot_ref/nb:.4f} dist={tot_dist/nb:.4f} feat={tot_feat/nb:.4f} "
                f"clus={tot_clus/nb:.4f} bal={tot_bal/nb:.4f}",
                flush=True,
            )

    for m in encoders + softmax_heads:
        m.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for batch in eval_loader:
            views = [v.to(device, non_blocking=True) for v in batch[0]]
            labels = batch[1]
            feats_h = [enc.forward_features(vi) for enc, vi in zip(encoders, views)]
            probs = [F.softmax(sh(h).float(), dim=1) for h, sh in zip(feats_h, softmax_heads)]
            fused = torch.stack(probs, dim=0).mean(dim=0)
            all_pred.append(fused.argmax(dim=1).cpu().numpy())
            all_true.append(labels.numpy())
    sm_pred = np.concatenate(all_pred)
    sm_m = evaluate_clustering(np.concatenate(all_true), sm_pred)

    feats_end, labels_end = extract_features(encoders, eval_loader, device)
    f_cat = F.normalize(torch.cat(feats_end, dim=1), dim=1)
    prot_pred = torch.matmul(f_cat, F.normalize(prototypes.detach().cpu(), dim=1).t()).argmax(dim=1).numpy()
    prot_m = evaluate_clustering(labels_end.numpy(), prot_pred)
    km_pred = kmeans_pseudo_labels(F.normalize(torch.stack(feats_end, dim=0).mean(dim=0), dim=1), num_classes=num_classes).numpy()
    km_m = evaluate_clustering(labels_end.numpy(), km_pred)

    np.save(os.path.join(out_dir, "pred_CIFAR-100_wo_edl.npy"), sm_pred)
    elapsed = round(time.time() - t0, 1)
    print(
        f"[Figure3 w/o EDL (Softmax) | CIFAR-100 ] ({elapsed}s)\n"
        f"  Softmax Head    : ACC={sm_m['ACC']:.4f}%  NMI={sm_m['NMI']:.4f}%  ARI={sm_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )
    return {
        "N": 50000, "V": 2, "K": 20, "seed": seed, "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "softmax_head": sm_m, "prototype_head": prot_m, "feature_kmeans": km_m,
    }


def main():
    parser = argparse.ArgumentParser(description="Figure 3 w/o EDL (Softmax) across all 6 datasets")
    parser.add_argument("--output_dir", type=str, default="outputs/figure3_wo_edl")
    parser.add_argument("--cifar100_stage_a", type=str, default="outputs/dune_5datasets/cifar100_stage_a_ckpt.pt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "figure3_wo_edl_summary.json")
    summary = {
        "experiment": "Figure 3: w/o EDL (Standard Softmax Head, No Dirichlet, All Uncertainty Weights = 1, No L_evid)",
        "decimal_places": 4,
        "seed": args.seed,
        "datasets": {
            "CIFAR-10": {
                "source": "outputs/wo_edl_ablation/wo_edl_summary.json",
                "softmax_head": {"ACC": 43.1240, "NMI": 30.6087, "ARI": 19.2672},
                "prototype_head": {"ACC": 77.9400, "NMI": 68.5440, "ARI": 58.9898},
                "feature_kmeans": {"ACC": 78.3240, "NMI": 68.7689, "ARI": 59.8697},
            }
        },
    }

    best_vector_cfgs = {
        "Caltech-2V": {
            "feat_dim": 256, "emb_dim": 128, "batch_size": 256,
            "stage_a_epochs": 80, "warmup_epochs": 15, "stage_b_epochs": 80,
            "tau_h": 0.5, "tau_p": 0.5, "lambda_rec": 0.0, "lr_a": 1e-3, "lr_b": 5e-4,
            "use_denoised_supcon": True, "refresh_interval": 10, "dropout": 0.2,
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
    }

    for ds_name, cfg in best_vector_cfgs.items():
        summary["datasets"][ds_name] = run_vector_wo_edl(ds_name, cfg, args.output_dir, seed=args.seed)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    summary["datasets"]["CCV"] = run_ccv_wo_edl(args.output_dir, seed=args.seed)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    summary["datasets"]["CIFAR-100"] = run_cifar100_wo_edl(args.output_dir, args.cifar100_stage_a, seed=args.seed)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("ALL_FIGURE3_WO_EDL_6DATASETS_DONE", flush=True)


if __name__ == "__main__":
    main()
