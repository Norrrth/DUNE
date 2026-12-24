"""Table 3 Row (8) Ablation: Full Loss w/o L_evid (lambda4 = 0.0) across ALL 6 Datasets,
using the EXACT best-performing hyperparameters, encoder, and Stage A protocol of each dataset:
  - Caltech-2V : c2v_tau05_norec_dsup_ep80 (with lambda4 = 0.0 in Stage B)
  - CIFAR-10   : already completed in outputs/rebuttal_ablations/rebuttal_ablations_summary.json (79.0620 / 67.2169 / 62.6685)
  - Caltech101 : dune_5datasets best config (with lambda4 = 0.0 in Stage B)
  - CIFAR-100  : ResNet-18 reusing outputs/dune_5datasets/cifar100_stage_a_ckpt.pt (with lambda4 = 0.0 in Stage B)
  - YTF        : dune_5datasets best config (with lambda4 = 0.0 in Stage B)
  - CCV        : ccv_v5_h512_f256_m001 (with lambda4 = 0.0 in Stage B)

All metrics (ACC, NMI, ARI) are strictly rounded to 4 decimal places; per-sample predictions (.npy) are saved.
"""
import argparse
import copy
import json
import os
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader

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
    kmeans_pseudo_labels,
)
from run_ccv_push30 import SphericalViewAE, load_ccv_std
from run_ccv_v5 import ScaledEvidenceHead, loss_margin_contrastive
from run_dune_5datasets import MultiViewCIFAR100Coarse, VectorViewAE, load_ytf_10k
from run_experiment import (
    IndexedDataset,
    extract_features,
    stage_evidence_and_refinement,
    stage_evidence_warmup,
)


def run_vector_wo_levid(dataset_name: str, cfg: Dict, out_dir: str, seed: int = 42) -> Dict:
    """Identical to run_dune_vector_dataset except lambda4 = 0.0 (no L_evid in Stage B)."""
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
    evid_heads = nn.ModuleList([EvidenceHead(feat_dim, K).to(device) for _ in range(V)])

    # Stage A (identical)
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

    # Evidence Warmup (identical to Table 3 protocol in run_rebuttal_ablations.py)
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

    # Stage B: Full Loss w/o L_evid (lambda4 = 0.0, keeping Dirichlet + Dual Uncertainty Weighting)
    prototypes = nn.Parameter(init_protos.clone().to(device))
    params = list(encoders.parameters()) + list(evid_heads.parameters()) + [prototypes]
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
            p_bar = fused.mean(dim=0)
            l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V

            # lambda4 = 0.0 -> NO L_evid term
            total = (
                l_ref + 0.5 * l_dist + 1.0 * l_feat + 0.5 * l_clus
                + 1.5 * l_bal + l_ortho + 0.5 * lam_rec * l_rec
            )
            opt_b.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt_b.step()
        sched_b.step()

    # Final evaluation (same as Table 3 protocol)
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

        km_pred = kmeans_pseudo_labels(F.normalize(torch.stack(hs_e, dim=0).mean(dim=0), dim=1), num_classes=K).numpy()
        km_m = evaluate_clustering(y_true, km_pred)

    elapsed = round(time.time() - t0, 1)
    np.save(os.path.join(out_dir, f"pred_{dataset_name}_wo_levid.npy"), evid_pred)
    print(
        f"[Table3 Row8 w/o L_evid | {dataset_name:10s}] ({elapsed}s)\n"
        f"  Evidence Head   : ACC={evid_m['ACC']:.4f}%  NMI={evid_m['NMI']:.4f}%  ARI={evid_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )
    return {
        "N": N, "V": V, "K": K, "seed": seed, "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "evidence_head": evid_m, "prototype_head": prot_m, "feature_kmeans": km_m,
    }


def run_ccv_wo_levid(out_dir: str, seed: int = 42) -> Dict:
    """Identical to best CCV v5 (ccv_v5_h512_f256_m001) except lambda4 = 0.0 (no L_evid in Stage B)."""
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
    evid_heads = nn.ModuleList([ScaledEvidenceHead(256, K, init_scale=3.0).to(device) for _ in range(V)])

    # Stage A (identical to ccv_v5_h512_f256_m001)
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

    # Warmup
    pseudo_dev = init_pseudo.clone().to(device)
    opt_w = torch.optim.Adam(evid_heads.parameters(), lr=2e-3)
    for _ in range(30):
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
            loss_w = loss_evidence(alphas, pseudo_dev[idx], K, kl_weight=0.01)
            opt_w.zero_grad()
            loss_w.backward()
            opt_w.step()

    # Stage B with lambda4 = 0.0 (NO L_evid)
    prototypes = nn.Parameter(init_protos.clone().to(device))
    params = list(encoders.parameters()) + list(evid_heads.parameters()) + [prototypes]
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
        evid_heads.train()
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

            p_lbl = pseudo_dev[idx]
            alphas = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs)]
            dists = [a / a.sum(dim=1, keepdim=True) for a in alphas]
            w_ale, w_epi = compute_uncertainty_weights_split(alphas, min_w=0.1)
            w_sample = (w_ale * w_epi).mean(dim=1).detach()
            q_thresh = torch.quantile(w_sample, 0.25)
            w_clus = torch.where(w_sample >= q_thresh, w_sample, 0.05 * w_sample)
            w_clus_norm = w_clus / (w_clus.mean() + 1e-8)

            d_nv = torch.stack(dists, dim=0).permute(1, 0, 2)
            fused = (d_nv * w_epi.unsqueeze(2)).sum(dim=1) / (w_epi.sum(dim=1, keepdim=True) + 1e-8)
            fused = fused / (fused.sum(dim=1, keepdim=True) + 1e-8)

            l_ref = loss_refinement(dists, fused, w_ale)
            l_dist = loss_distributional_contrastive_plus(
                dists, alphas, lam_prob=0.5, lam_dirichlet=0.0, lam_conc=0.0,
                tau_p=0.5, denom_sample=min(128, len(idx)), w_epist=w_epi, min_w=0.1,
            )
            l_feat = loss_margin_contrastive(hs, tau_h=0.1, margin=0.001)
            f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
            p_norm = F.normalize(prototypes, dim=1)
            ce_ps = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl, reduction="none")
            l_clus = (w_clus_norm * ce_ps).mean()
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V

            # NO L_evid (lambda4 = 0.0)
            total = 0.2 * l_ref + 0.1 * l_dist + 1.0 * l_feat + 0.5 * l_clus + 0.5 * l_rec
            opt_b.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt_b.step()
        sched_b.step()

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

        km_pred = kmeans_pseudo_labels(F.normalize(torch.stack(hs_e, dim=0).mean(dim=0), dim=1), num_classes=K).numpy()
        km_m = evaluate_clustering(y_true, km_pred)

    elapsed = round(time.time() - t0, 1)
    np.save(os.path.join(out_dir, "pred_CCV_wo_levid.npy"), evid_pred)
    print(
        f"[Table3 Row8 w/o L_evid | CCV       ] ({elapsed}s)\n"
        f"  Evidence Head   : ACC={evid_m['ACC']:.4f}%  NMI={evid_m['NMI']:.4f}%  ARI={evid_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )
    return {
        "N": N, "V": V, "K": K, "seed": seed, "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "evidence_head": evid_m, "prototype_head": prot_m, "feature_kmeans": km_m,
    }


def run_cifar100_wo_levid(out_dir: str, stage_a_ckpt: str, seed: int = 42) -> Dict:
    """Identical to Full DUNE CIFAR-100 ResNet-18 except lambda4 = 0.0 in Stage B."""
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
    evid_heads = [EvidenceHead(in_dim=backbone.out_dim, num_classes=num_classes).to(device) for _ in range(2)]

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

    stage_evidence_warmup(
        encoders, evid_heads, train_loader, clean_pseudo, device,
        epochs=5, num_classes=num_classes, lr=1e-3,
    )

    _, protos_trained = stage_evidence_and_refinement(
        encoders=encoders,
        evid_heads=evid_heads,
        dataloader=train_loader,
        device=device,
        epochs=50,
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
        lambda4=0.0,  # Table 3 Row (8): w/o L_evid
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

    np.save(os.path.join(out_dir, "pred_CIFAR-100_wo_levid.npy"), evid_pred)
    elapsed = round(time.time() - t0, 1)
    print(
        f"[Table3 Row8 w/o L_evid | CIFAR-100 ] ({elapsed}s)\n"
        f"  Evidence Head   : ACC={evid_m['ACC']:.4f}%  NMI={evid_m['NMI']:.4f}%  ARI={evid_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )
    return {
        "N": 50000, "V": 2, "K": 20, "seed": seed, "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "evidence_head": evid_m, "prototype_head": prot_m, "feature_kmeans": km_m,
    }


def main():
    parser = argparse.ArgumentParser(description="Table 3 Row (8) Full Loss w/o L_evid across all 6 datasets")
    parser.add_argument("--output_dir", type=str, default="outputs/table3_row8")
    parser.add_argument("--cifar100_stage_a", type=str, default="outputs/dune_5datasets/cifar100_stage_a_ckpt.pt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "table3_row8_summary.json")
    summary = {
        "experiment": "Table 3 Row (8): Full Loss w/o L_evid (lambda4 = 0.0, best per-dataset configs)",
        "decimal_places": 4,
        "seed": args.seed,
        "datasets": {
            "CIFAR-10": {
                "source": "outputs/rebuttal_ablations/rebuttal_ablations_summary.json (row8_full_wo_evid)",
                "evidence_head": {"ACC": 79.0620, "NMI": 67.2169, "ARI": 62.6685},
                "prototype_head": {"ACC": 78.9040, "NMI": 67.2903, "ARI": 62.1577},
                "feature_kmeans": {"ACC": 78.6640, "NMI": 67.2447, "ARI": 61.4251},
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
        summary["datasets"][ds_name] = run_vector_wo_levid(ds_name, cfg, args.output_dir, seed=args.seed)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    summary["datasets"]["CCV"] = run_ccv_wo_levid(args.output_dir, seed=args.seed)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    summary["datasets"]["CIFAR-100"] = run_cifar100_wo_levid(args.output_dir, args.cifar100_stage_a, seed=args.seed)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("ALL_TABLE3_ROW8_6DATASETS_DONE", flush=True)


if __name__ == "__main__":
    main()
