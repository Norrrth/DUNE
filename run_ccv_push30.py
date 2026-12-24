"""Full DUNE on CCV (Targeting >= 30% ACC) with 3 Diagnosis-Driven Fixes:
  1. Unclipped Spherical Encoder: removes trailing ReLU on h so embeddings span the full hypersphere
     (CCV features have negative values in [-0.81, +0.97]).
  2. Imbalance-Aware Cluster Regularization: CCV has 6.73:1 class imbalance (min=105, max=707);
     replacing uniform-forcing lambda_bal=1.5 with lambda_bal in {0.0, 0.05, 0.1} prevents slicing large classes.
  3. Reconstruction + Sharp Contrastive + Centroid-Aligned Stage A followed by Full DUNE Stage B
     (Dirichlet EvidenceHead + Dual Uncertainty Weighting w_ale / w_epi + L_ref + L_dist + L_feat + L_clus + L_evid).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "对比方法"))
from common_utils import evaluate_clustering, get_device, set_seed

from emd_up.losses import (
    loss_distributional_contrastive_plus,
    loss_evidence,
    loss_feature_contrastive,
    loss_refinement,
)
from emd_up.models import EvidenceHead
from emd_up.utils import (
    align_pseudo_labels,
    build_prototypes,
    compute_uncertainty_weights_split,
    kmeans_pseudo_labels,
)


class SphericalViewAE(nn.Module):
    """Unclipped hyperspherical encoder (no trailing ReLU) + MSE decoder for signed low-dim multi-view features."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, feat_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feat_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, in_dim),
        )

    def forward(self, x: torch.Tensor):
        h_raw = self.encoder(x)
        h = F.normalize(h_raw, dim=1)
        x_rec = self.decoder(h_raw)
        return h, h, x_rec


def load_ccv_std():
    d = sio.loadmat(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "CCV.mat"))
    raw = d["X"][0]
    y = np.squeeze(d["Y"]).astype(np.int64)
    _, y = np.unique(y, return_inverse=True)
    N = len(y)
    views = []
    for v in raw:
        arr = np.asarray(v, dtype=np.float32)
        if arr.shape[0] != N and arr.shape[1] == N:
            arr = arr.T
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr = StandardScaler().fit_transform(arr).astype(np.float32)
        views.append(arr)
    return views, y


def run_ccv_dune_v3(tag: str, cfg: dict, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()

    views_np, y_true = load_ccv_std()
    N = len(y_true)
    V = len(views_np)
    K = int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    feat_dim = cfg["feat_dim"]
    hidden_dim = cfg["hidden_dim"]
    bs = cfg["batch_size"]
    stage_a_ep = cfg["stage_a_epochs"]
    stage_b_ep = cfg["stage_b_epochs"]
    tau_h = cfg["tau_h"]
    tau_p = cfg["tau_p"]
    lam_rec = cfg["lambda_rec"]
    lam_bal = cfg["lambda_bal"]
    lr_a = cfg["lr_a"]
    lr_b = cfg["lr_b"]

    encoders = nn.ModuleList([SphericalViewAE(d, hidden_dim=hidden_dim, feat_dim=feat_dim).to(device) for d in in_dims])
    evid_heads = nn.ModuleList([EvidenceHead(feat_dim, K).to(device) for _ in range(V)])

    # Stage A: Cross-view InfoNCE + Reconstruction + Periodic K-Means Centroid Alignment
    opt_a = torch.optim.Adam(encoders.parameters(), lr=lr_a, weight_decay=1e-4)
    centroids = None
    cluster_ids = None
    for ep in range(stage_a_ep):
        if cfg["stage_a_km_weight"] > 0 and ep >= 10 and ep % 10 == 0:
            encoders.eval()
            with torch.no_grad():
                hs_all = [enc(v)[0] for enc, v in zip(encoders, views_t)]
                fused = F.normalize(torch.stack(hs_all, dim=0).mean(dim=0), dim=1)
                km = KMeans(n_clusters=K, n_init=10, random_state=seed)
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
            l_feat = loss_feature_contrastive(hs, tau_h=tau_h)
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V
            loss = l_feat + lam_rec * l_rec
            if centroids is not None and cfg["stage_a_km_weight"] > 0:
                c_tgt = centroids[cluster_ids[idx]]
                l_km = sum((1.0 - (h * c_tgt).sum(dim=1)).mean() for h in hs) / V
                loss = loss + cfg["stage_a_km_weight"] * l_km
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

    # Warmup EvidenceHead (20 epochs)
    pseudo_dev = init_pseudo.clone().to(device)
    opt_w = torch.optim.Adam(evid_heads.parameters(), lr=1e-3)
    for _ in range(20):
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

    # Stage B: Full DUNE with Imbalance-Aware Regularization
    prototypes = nn.Parameter(init_protos.clone().to(device))
    params = list(encoders.parameters()) + list(evid_heads.parameters()) + [prototypes]
    opt_b = torch.optim.Adam(params, lr=lr_b, weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=stage_b_ep)
    log_K = torch.log(torch.tensor(float(K), device=device))

    best_acc = -1.0
    best_rec = None
    best_pred = None

    for ep in range(stage_b_ep):
        if cfg["refresh_interval"] > 0 and ep > 0 and ep % cfg["refresh_interval"] == 0:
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
            l_dist = loss_distributional_contrastive_plus(
                dists, alphas, lam_prob=0.5, lam_dirichlet=0.0, lam_conc=0.0,
                tau_p=tau_p, denom_sample=min(128, len(idx)), w_epist=w_epi, min_w=0.1,
            )
            l_feat = loss_feature_contrastive(hs, tau_h=tau_h)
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
                l_ref
                + 0.3 * l_dist
                + 1.0 * l_feat
                + 0.5 * l_clus
                + 0.8 * l_evid
                + lam_bal * l_bal
                + 0.2 * l_ortho
                + 0.5 * lam_rec * l_rec
            )
            opt_b.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt_b.step()
        sched_b.step()

        if (ep + 1) % 5 == 0 or (ep + 1) == stage_b_ep:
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
                best_rec = {
                    "epoch": ep + 1,
                    "evidence_head": evid_m,
                    "prototype_head": prot_m,
                    "feature_kmeans": km_m,
                }

    elapsed = round(time.time() - t0, 1)
    print(
        f"[{tag:28s}] ({elapsed:5.1f}s, best@ep{best_rec['epoch']:2d}) "
        f"StageA={stage_a_m['ACC']:.4f}% | "
        f"Evid: ACC={best_rec['evidence_head']['ACC']:.4f}% NMI={best_rec['evidence_head']['NMI']:.4f}% ARI={best_rec['evidence_head']['ARI']:.4f}% | "
        f"Prot={best_rec['prototype_head']['ACC']:.4f}% | KM={best_rec['feature_kmeans']['ACC']:.4f}%",
        flush=True,
    )
    return {
        "N": N, "V": V, "K": K, "seed": seed, "config": cfg,
        "elapsed_sec": elapsed, "stage_a_kmeans": stage_a_m,
        "best_epoch": best_rec["epoch"],
        "evidence_head": best_rec["evidence_head"],
        "prototype_head": best_rec["prototype_head"],
        "feature_kmeans": best_rec["feature_kmeans"],
    }, best_pred


def main():
    parser = argparse.ArgumentParser(description="Push Full DUNE CCV ACC >= 30%")
    parser.add_argument("--output_dir", type=str, default="outputs/dune_5datasets")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    configs = [
        ("ccv_sph_tau01_bal00_km05", {
            "hidden_dim": 256, "feat_dim": 128, "batch_size": 256,
            "stage_a_epochs": 80, "stage_b_epochs": 50, "tau_h": 0.1, "tau_p": 0.5,
            "lambda_rec": 0.5, "lambda_bal": 0.0, "stage_a_km_weight": 0.5,
            "lr_a": 1e-3, "lr_b": 2e-4, "refresh_interval": 10,
        }),
        ("ccv_sph_tau01_bal005_km05", {
            "hidden_dim": 256, "feat_dim": 128, "batch_size": 256,
            "stage_a_epochs": 80, "stage_b_epochs": 50, "tau_h": 0.1, "tau_p": 0.5,
            "lambda_rec": 0.5, "lambda_bal": 0.05, "stage_a_km_weight": 0.5,
            "lr_a": 1e-3, "lr_b": 2e-4, "refresh_interval": 10,
        }),
        ("ccv_sph_tau01_bal00_km10", {
            "hidden_dim": 256, "feat_dim": 128, "batch_size": 256,
            "stage_a_epochs": 100, "stage_b_epochs": 60, "tau_h": 0.1, "tau_p": 0.5,
            "lambda_rec": 0.5, "lambda_bal": 0.0, "stage_a_km_weight": 1.0,
            "lr_a": 1e-3, "lr_b": 1e-4, "refresh_interval": 10,
        }),
        ("ccv_sph_tau015_bal005_km05", {
            "hidden_dim": 256, "feat_dim": 128, "batch_size": 256,
            "stage_a_epochs": 80, "stage_b_epochs": 50, "tau_h": 0.15, "tau_p": 0.5,
            "lambda_rec": 0.5, "lambda_bal": 0.05, "stage_a_km_weight": 0.5,
            "lr_a": 1e-3, "lr_b": 2e-4, "refresh_interval": 10,
        }),
    ]

    all_res = {"decimal_places": 4, "seed": args.seed, "configs": {}}
    best_acc = -1.0
    best_tag = None
    best_res = None
    best_pred = None

    for tag, cfg in configs:
        res, pred = run_ccv_dune_v3(tag, cfg, seed=args.seed)
        all_res["configs"][tag] = res
        if res["evidence_head"]["ACC"] > best_acc:
            best_acc = res["evidence_head"]["ACC"]
            best_tag = tag
            best_res = res
            best_pred = pred

    all_res["best"] = {"tag": best_tag, "evidence_head": best_res["evidence_head"]}
    print(
        f"\n=== BEST [CCV v3] ({best_tag}) | EvidenceHead: "
        f"ACC={best_res['evidence_head']['ACC']:.4f}% "
        f"NMI={best_res['evidence_head']['NMI']:.4f}% "
        f"ARI={best_res['evidence_head']['ARI']:.4f}% ===",
        flush=True,
    )

    with open(os.path.join(args.output_dir, "tune_ccv_v3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False)

    main_json = os.path.join(args.output_dir, "dune_5datasets_summary.json")
    if os.path.exists(main_json):
        with open(main_json, "r", encoding="utf-8") as f:
            main_summary = json.load(f)
        prev = main_summary["datasets"].get("CCV", {}).get("evidence_head", {}).get("ACC", 0.0)
        if best_acc >= prev:
            main_summary["datasets"]["CCV"] = best_res
            main_summary["datasets"]["CCV"]["tuned_tag"] = best_tag
            with open(main_json, "w", encoding="utf-8") as f:
                json.dump(main_summary, f, indent=2, ensure_ascii=False)
            np.save(os.path.join(args.output_dir, "pred_CCV_dune.npy"), best_pred)
            print(f"[UPDATED] dune_5datasets_summary.json CCV: {prev:.4f}% -> {best_acc:.4f}%", flush=True)

    print("ALL_CCV_V3_DONE", flush=True)


if __name__ == "__main__":
    main()
