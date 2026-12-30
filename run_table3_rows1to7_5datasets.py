"""Table 3 Rows (1)-(7) Ablation across the 5 Remaining Benchmarks
(Caltech-2V, Caltech101, CCV, CIFAR-100, YTF50) using the EXACT same新版 protocols,
architectures, and Stage A checkpoints as Table 3 Row (8) and Row (9) (Full DUNE).

Order of execution: fast vector datasets first (Caltech-2V -> CCV -> Caltech101),
then large image datasets (CIFAR-100 -> YTF50).
Resumable: saves JSON after every single (dataset, row) pair.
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

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "对比方法"))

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
from emd_up.components import MultiViewCIFAR100Coarse, VectorViewAE
from run_experiment import (
    IndexedDataset,
    extract_features,
    stage_evidence_and_refinement,
    stage_evidence_warmup,
)
from run_ytf50_dune import MultiViewYTF50, prepare_ytf50_cache


ROW_FLAGS = [
    # (row_key, use_dist, use_feat, use_clus, use_evid)
    ("row1_ref_only",           0.0, 0.0, 0.0, 0.0),
    ("row2_ref_feat",           0.0, 1.0, 0.0, 0.0),
    ("row3_ref_clus",           0.0, 0.0, 1.0, 0.0),
    ("row4_ref_dist",           1.0, 0.0, 0.0, 0.0),
    ("row5_ref_feat_clus_evid", 0.0, 1.0, 1.0, 1.0),
    ("row6_ref_feat_dist_evid", 1.0, 1.0, 0.0, 1.0),
    ("row7_ref_clus_dist_evid", 1.0, 0.0, 1.0, 1.0),
]


def save_json(path: str, data: Dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def run_vector_dataset_rows(dataset_name: str, cfg: Dict, summary: Dict, out_json: str, seed: int = 42):
    ds_store = summary["datasets"].setdefault(dataset_name, {})
    if all(rk in ds_store for rk, *_ in ROW_FLAGS):
        print(f"[SKIP] {dataset_name}: all 7 rows already completed.", flush=True)
        return

    set_seed(seed)
    device = get_device()
    views_np, y_true, _ = load_multiview_dataset(dataset_name, seed=seed)
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    feat_dim, emb_dim = cfg["feat_dim"], cfg["emb_dim"]
    bs = min(cfg["batch_size"], N)
    tau_h, tau_p, lam_rec = cfg["tau_h"], cfg["tau_p"], cfg["lambda_rec"]
    lr_a, lr_b = cfg["lr_a"], cfg["lr_b"]
    use_dsupcon, refresh_interval, dropout = cfg["use_denoised_supcon"], cfg["refresh_interval"], cfg["dropout"]

    # Shared Stage A (run once, then fork all 7 rows from identical Stage A state)
    t_a = time.time()
    base_encoders = nn.ModuleList([VectorViewAE(d, feat_dim=feat_dim, emb_dim=emb_dim, dropout=dropout).to(device) for d in in_dims])
    opt_a = torch.optim.Adam(base_encoders.parameters(), lr=lr_a, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=cfg["stage_a_epochs"])
    for _ in range(cfg["stage_a_epochs"]):
        base_encoders.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            zs, recs = [], []
            batch_v = [v[idx] for v in views_t]
            for enc, x in zip(base_encoders, batch_v):
                _, z, x_rec = enc(x)
                zs.append(z)
                recs.append(x_rec)
            loss = loss_feature_contrastive(zs, tau_h=tau_h)
            if lam_rec > 0.0:
                loss = loss + lam_rec * (sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V)
            opt_a.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_encoders.parameters(), 5.0)
            opt_a.step()
        sched_a.step()

    base_encoders.eval()
    with torch.no_grad():
        hs_all = [enc(v)[0] for enc, v in zip(base_encoders, views_t)]
        fused_h = F.normalize(torch.stack(hs_all, dim=0).mean(dim=0), dim=1)
        concat_h = F.normalize(torch.cat(hs_all, dim=1), dim=1)
        init_pseudo = kmeans_pseudo_labels(fused_h, num_classes=K)
        init_protos = build_prototypes(concat_h.cpu(), init_pseudo, num_classes=K)
    stage_a_m = evaluate_clustering(y_true, init_pseudo.numpy())
    base_enc_state = copy.deepcopy(base_encoders.state_dict())
    ds_store["stage_a_kmeans"] = stage_a_m
    print(f"[{dataset_name} Stage A] ({time.time()-t_a:.1f}s) ACC={stage_a_m['ACC']:.4f}% NMI={stage_a_m['NMI']:.4f}% ARI={stage_a_m['ARI']:.4f}%", flush=True)

    log_K = torch.log(torch.tensor(float(K), device=device))

    for row_key, f_dist, f_feat, f_clus, f_evid in ROW_FLAGS:
        if row_key in ds_store:
            print(f"  [SKIP] {dataset_name} | {row_key}", flush=True)
            continue
        t0 = time.time()
        set_seed(seed)
        encoders = nn.ModuleList([VectorViewAE(d, feat_dim=feat_dim, emb_dim=emb_dim, dropout=dropout).to(device) for d in in_dims])
        encoders.load_state_dict(copy.deepcopy(base_enc_state))
        evid_heads = nn.ModuleList([EvidenceHead(feat_dim, K).to(device) for _ in range(V)])

        # Identical Evidence Warmup
        pseudo_dev = init_pseudo.clone().to(device)
        opt_w = torch.optim.Adam(evid_heads.parameters(), lr=1e-3)
        for _ in range(cfg["warmup_epochs"]):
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

        # Stage B
        prototypes = nn.Parameter(init_protos.clone().to(device))
        params = list(encoders.parameters()) + list(evid_heads.parameters()) + [prototypes]
        opt_b = torch.optim.Adam(params, lr=lr_b, weight_decay=1e-4)
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=cfg["stage_b_epochs"])

        for ep in range(cfg["stage_b_epochs"]):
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
                p_bar = fused.mean(dim=0)
                l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()
                p_norm = F.normalize(prototypes, dim=1)
                l_ortho = ((torch.matmul(p_norm, p_norm.t()) - torch.eye(K, device=device)) ** 2).sum() / (K * K)
                l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V

                total = l_ref + 1.5 * l_bal + l_ortho + 0.5 * lam_rec * l_rec

                if f_dist > 0.0:
                    l_dist = loss_distributional_contrastive_plus(
                        dists, alphas, lam_prob=0.5, lam_dirichlet=0.0, lam_conc=0.0,
                        tau_p=tau_p, denom_sample=min(128, len(idx)), w_epist=w_epi, min_w=0.1,
                    )
                    total = total + 0.5 * f_dist * l_dist
                if f_feat > 0.0:
                    if use_dsupcon:
                        l_feat = loss_denoised_supcon(zs, pseudo=p_lbl, sample_weights=w_sample, tau_h=tau_h, supcon_gamma=0.5, gate_quantile=0.25)
                    else:
                        l_feat = loss_feature_contrastive(zs, tau_h=tau_h)
                    total = total + 1.0 * f_feat * l_feat
                if f_clus > 0.0:
                    f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
                    ce_ps = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl, reduction="none")
                    l_clus = (w_clus_norm * ce_ps).mean()
                    total = total + 0.5 * f_clus * l_clus
                if f_evid > 0.0:
                    l_evid = loss_evidence(alphas, p_lbl, K, sample_weights=w_sample_norm)
                    total = total + 0.5 * f_evid * l_evid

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
        ds_store[row_key] = {
            "elapsed_sec": elapsed,
            "evidence_head": evid_m,
            "prototype_head": prot_m,
            "feature_kmeans": km_m,
        }
        save_json(out_json, summary)
        print(
            f"  [{dataset_name:10s} | {row_key:23s}] ({elapsed:5.1f}s) "
            f"Evid: ACC={evid_m['ACC']:.4f}% NMI={evid_m['NMI']:.4f}% ARI={evid_m['ARI']:.4f}% | "
            f"KM: ACC={km_m['ACC']:.4f}%",
            flush=True,
        )


def run_ccv_rows(summary: Dict, out_json: str, seed: int = 42):
    ds_store = summary["datasets"].setdefault("CCV", {})
    if all(rk in ds_store for rk, *_ in ROW_FLAGS):
        print("[SKIP] CCV: all 7 rows already completed.", flush=True)
        return

    set_seed(seed)
    device = get_device()
    views_np, y_true = load_ccv_std()
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]
    bs = 256

    # Shared Stage A (exact ccv_v5_h512_f256_m001)
    t_a = time.time()
    base_encoders = nn.ModuleList([SphericalViewAE(d, hidden_dim=512, feat_dim=256).to(device) for d in in_dims])
    opt_a = torch.optim.Adam(base_encoders.parameters(), lr=1e-3, weight_decay=1e-4)
    centroids, cluster_ids = None, None
    for ep in range(100):
        if ep >= 10 and ep % 10 == 0:
            base_encoders.eval()
            with torch.no_grad():
                hs_all = [enc(v)[0] for enc, v in zip(base_encoders, views_t)]
                fused = F.normalize(torch.stack(hs_all, dim=0).mean(dim=0), dim=1)
                km = KMeans(n_clusters=K, n_init=20, random_state=seed)
                cids = km.fit_predict(fused.cpu().numpy())
                centroids = F.normalize(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=device), dim=1)
                cluster_ids = torch.tensor(cids, dtype=torch.long, device=device)
        base_encoders.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            batch_v = [v[idx] for v in views_t]
            hs, recs = [], []
            for enc, x in zip(base_encoders, batch_v):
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

    base_encoders.eval()
    with torch.no_grad():
        hs_all = [enc(v)[0] for enc, v in zip(base_encoders, views_t)]
        fused_h = F.normalize(torch.stack(hs_all, dim=0).mean(dim=0), dim=1)
        concat_h = F.normalize(torch.cat(hs_all, dim=1), dim=1)
        init_pseudo = kmeans_pseudo_labels(fused_h, num_classes=K)
        init_protos = build_prototypes(concat_h.cpu(), init_pseudo, num_classes=K)
    stage_a_m = evaluate_clustering(y_true, init_pseudo.numpy())
    base_enc_state = copy.deepcopy(base_encoders.state_dict())
    ds_store["stage_a_kmeans"] = stage_a_m
    print(f"[CCV Stage A] ({time.time()-t_a:.1f}s) ACC={stage_a_m['ACC']:.4f}% NMI={stage_a_m['NMI']:.4f}% ARI={stage_a_m['ARI']:.4f}%", flush=True)

    for row_key, f_dist, f_feat, f_clus, f_evid in ROW_FLAGS:
        if row_key in ds_store:
            print(f"  [SKIP] CCV | {row_key}", flush=True)
            continue
        t0 = time.time()
        set_seed(seed)
        encoders = nn.ModuleList([SphericalViewAE(d, hidden_dim=512, feat_dim=256).to(device) for d in in_dims])
        encoders.load_state_dict(copy.deepcopy(base_enc_state))
        evid_heads = nn.ModuleList([ScaledEvidenceHead(256, K, init_scale=3.0).to(device) for _ in range(V)])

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
                w_sample_norm = w_sample / (w_sample.mean() + 1e-8)
                q_thresh = torch.quantile(w_sample, 0.25)
                w_clus = torch.where(w_sample >= q_thresh, w_sample, 0.05 * w_sample)
                w_clus_norm = w_clus / (w_clus.mean() + 1e-8)

                d_nv = torch.stack(dists, dim=0).permute(1, 0, 2)
                fused = (d_nv * w_epi.unsqueeze(2)).sum(dim=1) / (w_epi.sum(dim=1, keepdim=True) + 1e-8)
                fused = fused / (fused.sum(dim=1, keepdim=True) + 1e-8)

                l_ref = loss_refinement(dists, fused, w_ale)
                l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V
                total = 0.2 * l_ref + 0.5 * l_rec

                if f_dist > 0.0:
                    l_dist = loss_distributional_contrastive_plus(
                        dists, alphas, lam_prob=0.5, lam_dirichlet=0.0, lam_conc=0.0,
                        tau_p=0.5, denom_sample=min(128, len(idx)), w_epist=w_epi, min_w=0.1,
                    )
                    total = total + 0.1 * f_dist * l_dist
                if f_feat > 0.0:
                    l_feat = loss_margin_contrastive(hs, tau_h=0.1, margin=0.001)
                    total = total + 1.0 * f_feat * l_feat
                if f_clus > 0.0:
                    f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
                    p_norm = F.normalize(prototypes, dim=1)
                    ce_ps = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl, reduction="none")
                    l_clus = (w_clus_norm * ce_ps).mean()
                    total = total + 0.5 * f_clus * l_clus
                if f_evid > 0.0:
                    l_evid = loss_evidence(alphas, p_lbl, K, sample_weights=w_sample_norm, kl_weight=0.01)
                    total = total + 1.2 * f_evid * l_evid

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
        ds_store[row_key] = {
            "elapsed_sec": elapsed,
            "evidence_head": evid_m,
            "prototype_head": prot_m,
            "feature_kmeans": km_m,
        }
        save_json(out_json, summary)
        print(
            f"  [{'CCV':10s} | {row_key:23s}] ({elapsed:5.1f}s) "
            f"Evid: ACC={evid_m['ACC']:.4f}% NMI={evid_m['NMI']:.4f}% ARI={evid_m['ARI']:.4f}% | "
            f"KM: ACC={km_m['ACC']:.4f}%",
            flush=True,
        )


def run_image_dataset_rows(dataset_name: str, summary: Dict, out_json: str, seed: int = 42):
    ds_store = summary["datasets"].setdefault(dataset_name, {})
    if all(rk in ds_store for rk, *_ in ROW_FLAGS):
        print(f"[SKIP] {dataset_name}: all 7 rows already completed.", flush=True)
        return

    set_seed(seed)
    device = get_device()
    if dataset_name == "CIFAR-100":
        num_classes = 20
        ckpt_path = "outputs/dune_5datasets/cifar100_stage_a_ckpt.pt"
        train_base = MultiViewCIFAR100Coarse(root="data", views=2, train=True)
        train_ds = IndexedDataset(train_base)
        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        eval_loader = DataLoader(train_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)
        stage_b_epochs, refresh_interval, lambda_bal, lam4_full = 50, 5, 1.5, 0.5
    elif dataset_name == "YTF50":
        num_classes = 50
        ckpt_path = "outputs/dune_ytf50_300ep/ytf50_stage_a_ckpt.pt"
        images_np, labels_np, _ = prepare_ytf50_cache(cache_path="/data/data/ytf50_48x48.npz", seed=seed)
        train_base = MultiViewYTF50(images_np, labels_np, views=2, eval_mode=False)
        eval_base = MultiViewYTF50(images_np, labels_np, views=2, eval_mode=True)
        train_loader = DataLoader(IndexedDataset(train_base), batch_size=256, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        eval_loader = DataLoader(IndexedDataset(eval_base), batch_size=256, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)
        stage_b_epochs, refresh_interval, lambda_bal, lam4_full = 40, 10, 2.8, 0.45
    else:
        raise ValueError(dataset_name)

    ckpt = torch.load(ckpt_path, map_location=device)
    bb0 = ResNet18Backbone().to(device)
    encs0 = [SharedViewEncoder(bb0, embed_dim=128).to(device) for _ in range(2)]
    bb0.load_state_dict(copy.deepcopy(ckpt["backbone"]))
    for enc, sd in zip(encs0, ckpt["projectors"]):
        enc.projector.load_state_dict(copy.deepcopy(sd))

    feats_a, labels_true = extract_features(encs0, eval_loader, device)
    fused_a = F.normalize(torch.stack(feats_a, dim=0).mean(dim=0), dim=1)
    concat_a = F.normalize(torch.cat(feats_a, dim=1), dim=1)
    clean_pseudo = kmeans_pseudo_labels(fused_a, num_classes=num_classes)
    clean_protos = build_prototypes(concat_a, clean_pseudo, num_classes=num_classes)
    stage_a_m = evaluate_clustering(labels_true.numpy(), clean_pseudo.numpy())
    ds_store["stage_a_kmeans"] = stage_a_m
    print(f"[{dataset_name} Stage A] ACC={stage_a_m['ACC']:.4f}% NMI={stage_a_m['NMI']:.4f}% ARI={stage_a_m['ARI']:.4f}%", flush=True)
    del bb0, encs0
    torch.cuda.empty_cache()

    for row_key, f_dist, f_feat, f_clus, f_evid in ROW_FLAGS:
        if row_key in ds_store:
            print(f"  [SKIP] {dataset_name} | {row_key}", flush=True)
            continue
        t0 = time.time()
        set_seed(seed)
        backbone = ResNet18Backbone().to(device)
        encoders = [SharedViewEncoder(backbone, embed_dim=128).to(device) for _ in range(2)]
        evid_heads = [EvidenceHead(in_dim=backbone.out_dim, num_classes=num_classes).to(device) for _ in range(2)]
        backbone.load_state_dict(copy.deepcopy(ckpt["backbone"]))
        for enc, sd in zip(encoders, ckpt["projectors"]):
            enc.projector.load_state_dict(copy.deepcopy(sd))

        stage_evidence_warmup(
            encoders, evid_heads, train_loader, clean_pseudo, device,
            epochs=5, num_classes=num_classes, lr=1e-3,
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
            lambda1=0.5 * f_dist,
            lambda2=1.0 * f_feat,
            lambda3=0.5 * f_clus,
            lambda4=lam4_full * f_evid,
            lr=0.005,
            prototypes=clean_protos,
            tau_h=0.2,
            kmeans_pseudo=clean_pseudo,
            eval_loader=eval_loader,
            refresh_interval=refresh_interval,
            lambda_bal=lambda_bal,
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
        evid_m = evaluate_clustering(np.concatenate(all_true), evid_pred)

        feats_end, labels_end = extract_features(encoders, eval_loader, device)
        f_cat = F.normalize(torch.cat(feats_end, dim=1), dim=1)
        prot_pred = torch.matmul(f_cat, F.normalize(protos_trained, dim=1).t()).argmax(dim=1).numpy()
        prot_m = evaluate_clustering(labels_end.numpy(), prot_pred)
        km_pred = kmeans_pseudo_labels(
            F.normalize(torch.stack(feats_end, dim=0).mean(dim=0), dim=1), num_classes=num_classes
        ).numpy()
        km_m = evaluate_clustering(labels_end.numpy(), km_pred)

        elapsed = round(time.time() - t0, 1)
        ds_store[row_key] = {
            "elapsed_sec": elapsed,
            "evidence_head": evid_m,
            "prototype_head": prot_m,
            "feature_kmeans": km_m,
        }
        save_json(out_json, summary)
        print(
            f"  [{dataset_name:10s} | {row_key:23s}] ({elapsed:6.1f}s) "
            f"Evid: ACC={evid_m['ACC']:.4f}% NMI={evid_m['NMI']:.4f}% ARI={evid_m['ARI']:.4f}% | "
            f"KM: ACC={km_m['ACC']:.4f}%",
            flush=True,
        )
        del backbone, encoders, evid_heads
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="outputs/table3_rows1to7")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_json = os.path.join(args.output_dir, "table3_rows1to7_summary.json")
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {
            "experiment": "Table 3 Rows (1)-(7) Ablation across 5 remaining datasets (matched to Row 8 & Row 9)",
            "seed": args.seed,
            "datasets": {},
        }

    vector_cfgs = {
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
    }

    # Fast datasets first, then large image datasets
    run_vector_dataset_rows("Caltech-2V", vector_cfgs["Caltech-2V"], summary, out_json, seed=args.seed)
    run_ccv_rows(summary, out_json, seed=args.seed)
    run_vector_dataset_rows("Caltech101", vector_cfgs["Caltech101"], summary, out_json, seed=args.seed)
    run_image_dataset_rows("CIFAR-100", summary, out_json, seed=args.seed)
    run_image_dataset_rows("YTF50", summary, out_json, seed=args.seed)

    print("ALL_TABLE3_ROWS1TO7_DONE", flush=True)


if __name__ == "__main__":
    main()
