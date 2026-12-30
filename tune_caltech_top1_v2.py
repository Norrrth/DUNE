"""Round 2 Principled 5-Seed Tuning for DUNE on Caltech-2V and Caltech101:
Uses the EXACT same standard MVC MLP Autoencoder architecture (d -> 512 -> 256 -> emb_dim with BN+ReLU,
symmetric decoder, 20-epoch MSE reconstruction warmup before Stage A contrastive/alignment) as the
top-performing Scheme A baselines (PVC / DCG / AR-DMVC), followed by DUNE's full Evidential Warmup
and Stage B Dual Uncertainty-Aware Refinement.

Strictly evaluated across all 5 seeds (42, 43, 44, 45, 46).
"""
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

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "对比方法"))

from common_utils import evaluate_clustering, get_device, load_multiview_dataset, set_seed
from emd_up.losses import (
    loss_distributional_contrastive_plus,
    loss_evidence,
    loss_feature_contrastive,
    loss_refinement,
)
from emd_up.utils import (
    align_pseudo_labels,
    build_prototypes,
    compute_uncertainty_weights_split,
)
from run_ccv_v5 import ScaledEvidenceHead


class StandardViewAE(nn.Module):
    """Exact same 512->256->emb_dim BN+ReLU Autoencoder backbone used by Scheme A baselines."""
    def __init__(self, in_dim: int, emb_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, emb_dim),
        )
        self.projector = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(inplace=True),
            nn.Linear(emb_dim, emb_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, in_dim),
        )

    def forward(self, x: torch.Tensor):
        h = self.encoder(x)
        z = F.normalize(self.projector(h), dim=1)
        x_rec = self.decoder(h)
        return h, z, x_rec


def run_dune_std_ae(dataset_name: str, cfg: Dict, seed: int) -> Dict:
    set_seed(seed)
    device = get_device()
    t0 = time.time()

    views_np, y_true, _ = load_multiview_dataset(dataset_name, seed=seed)
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    emb_dim = cfg["emb_dim"]
    bs = min(cfg["batch_size"], N)
    tau_h = cfg["tau_h"]
    tau_p = cfg["tau_p"]
    pre_ep = cfg["rec_pretrain_epochs"]
    stage_a_ep = cfg["stage_a_epochs"]

    encoders = nn.ModuleList([StandardViewAE(d, emb_dim=emb_dim).to(device) for d in in_dims])
    evid_heads = nn.ModuleList([ScaledEvidenceHead(emb_dim, K, init_scale=3.0).to(device) for _ in range(V)])

    # Stage A: 20-ep pure MSE reconstruction warmup + contrastive/structural alignment
    opt_a = torch.optim.Adam(encoders.parameters(), lr=cfg["lr_a"], weight_decay=1e-4)
    for ep in range(stage_a_ep):
        encoders.train()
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
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V
            loss = l_rec
            if ep >= pre_ep:
                l_con = loss_feature_contrastive(zs, tau_h=tau_h)
                l_align, cnt = 0.0, 0
                for i in range(V):
                    for j in range(i + 1, V):
                        hi, hj = F.normalize(hs[i], dim=1), F.normalize(hs[j], dim=1)
                        l_align = l_align + F.mse_loss(hi, hj) + 0.1 * F.mse_loss(hi @ hi.t(), hj @ hj.t())
                        cnt += 1
                loss = loss + cfg["stage_a_con_w"] * l_con + cfg["stage_a_align_w"] * (l_align / max(cnt, 1))
            opt_a.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoders.parameters(), 5.0)
            opt_a.step()

    encoders.eval()
    with torch.no_grad():
        hs_all = [F.normalize(enc(v)[0], dim=1) for enc, v in zip(encoders, views_t)]
        concat_h = F.normalize(torch.cat(hs_all, dim=1), dim=1)
        cids = KMeans(n_clusters=K, n_init=20, random_state=seed).fit_predict(concat_h.cpu().numpy())
        init_pseudo = torch.tensor(cids, dtype=torch.long)
        init_protos = build_prototypes(concat_h.cpu(), init_pseudo, num_classes=K)
    stage_a_m = evaluate_clustering(y_true, init_pseudo.numpy())

    # Evidence Warmup
    pseudo_dev = init_pseudo.clone().to(device)
    opt_w = torch.optim.Adam(evid_heads.parameters(), lr=2e-3)
    for _ in range(cfg["warmup_epochs"]):
        encoders.eval()
        evid_heads.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            with torch.no_grad():
                hs = [F.normalize(enc(v[idx])[0], dim=1) for enc, v in zip(encoders, views_t)]
            alphas = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs)]
            loss_w = loss_evidence(alphas, pseudo_dev[idx], K, kl_weight=0.01)
            opt_w.zero_grad()
            loss_w.backward()
            opt_w.step()

    # Stage B: Dual Uncertainty-Aware Joint Evidential Refinement
    prototypes = nn.Parameter(init_protos.clone().to(device))
    params = list(encoders.parameters()) + list(evid_heads.parameters()) + [prototypes]
    opt_b = torch.optim.Adam(params, lr=cfg["lr_b"], weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=cfg["stage_b_epochs"])
    log_K = torch.log(torch.tensor(float(K), device=device))

    for ep in range(cfg["stage_b_epochs"]):
        if cfg["refresh_interval"] > 0 and ep > 0 and ep % cfg["refresh_interval"] == 0:
            encoders.eval()
            with torch.no_grad():
                hs_ref = [F.normalize(enc(v)[0], dim=1) for enc, v in zip(encoders, views_t)]
                ref_cat = F.normalize(torch.cat(hs_ref, dim=1), dim=1)
                new_km = torch.tensor(KMeans(n_clusters=K, n_init=20, random_state=seed).fit_predict(ref_cat.cpu().numpy()), dtype=torch.long)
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
                hs.append(F.normalize(h_i, dim=1))
                zs.append(z_i)
                recs.append(r_i)

            p_lbl = pseudo_dev[idx]
            alphas = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs)]
            dists = [a / a.sum(dim=1, keepdim=True) for a in alphas]
            w_ale, w_epi = compute_uncertainty_weights_split(alphas, min_w=0.1)
            w_sample = (w_ale * w_epi).mean(dim=1).detach()
            w_sample_norm = w_sample / (w_sample.mean() + 1e-8)
            q_thresh = torch.quantile(w_sample, cfg.get("gate_quantile", 0.25))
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
            l_feat = loss_feature_contrastive(zs, tau_h=tau_h)
            f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
            p_norm = F.normalize(prototypes, dim=1)
            ce_ps = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl, reduction="none")
            l_clus = (w_clus_norm * ce_ps).mean()
            l_evid = loss_evidence(alphas, p_lbl, K, sample_weights=w_sample_norm, kl_weight=0.01)
            l_ortho = ((torch.matmul(p_norm, p_norm.t()) - torch.eye(K, device=device)) ** 2).sum() / (K * K)
            p_bar = fused.mean(dim=0)
            l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V

            total = (
                cfg["lambda_ref"] * l_ref
                + cfg["lambda1"] * l_dist
                + cfg["lambda2"] * l_feat
                + cfg["lambda3"] * l_clus
                + cfg["lambda4"] * l_evid
                + cfg["lambda_bal"] * l_bal
                + l_ortho
                + cfg["lambda_rec_b"] * l_rec
            )
            opt_b.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt_b.step()
        sched_b.step()

    encoders.eval()
    evid_heads.eval()
    with torch.no_grad():
        hs_e = [F.normalize(enc(v)[0], dim=1) for enc, v in zip(encoders, views_t)]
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

        km_pred = KMeans(n_clusters=K, n_init=20, random_state=seed).fit_predict(f_cat_e.cpu().numpy())
        km_m = evaluate_clustering(y_true, km_pred)

    return {
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "stage_a_kmeans": stage_a_m,
        "evidence_head": evid_m,
        "prototype_head": prot_m,
        "feature_kmeans": km_m,
    }


def eval_5seed(dataset_name: str, tag: str, cfg: Dict, seeds: List[int]) -> Dict:
    per_seed = {}
    for s in seeds:
        per_seed[str(s)] = run_dune_std_ae(dataset_name, cfg, seed=s)
    stats = {}
    for head in ("stage_a_kmeans", "evidence_head", "prototype_head", "feature_kmeans"):
        stats[head] = {}
        for m in ("ACC", "NMI", "ARI"):
            vals = np.array([per_seed[str(s)][head][m] for s in seeds], dtype=float)
            stats[head][m] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=1)), 4), "str": f"{vals.mean():.2f} ± {vals.std(ddof=1):.2f}"}
    ev = stats["evidence_head"]
    sa = stats["stage_a_kmeans"]
    print(
        f"[{dataset_name:10s} | {tag:22s}] "
        f"StageA={sa['ACC']['str']} | "
        f"Evid: ACC={ev['ACC']['str']}  NMI={ev['NMI']['str']}  ARI={ev['ARI']['str']}",
        flush=True,
    )
    return {"tag": tag, "cfg": cfg, "per_seed": per_seed, "stats": stats}


def main():
    out_dir = "outputs/tune_caltech_top1_v2"
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "tune_caltech_top1_v2_summary.json")
    seeds = [42, 43, 44, 45, 46]
    results = {"Caltech-2V": {}, "Caltech101": {}}

    c2v_cfgs = {
        "c2v_std_ae_pvc_base": {
            "emb_dim": 128, "batch_size": 256, "rec_pretrain_epochs": 20, "stage_a_epochs": 80,
            "warmup_epochs": 20, "stage_b_epochs": 50, "tau_h": 0.5, "tau_p": 0.5,
            "lr_a": 1e-3, "lr_b": 3e-4, "stage_a_con_w": 0.1, "stage_a_align_w": 0.5,
            "lambda_ref": 0.5, "lambda1": 0.2, "lambda2": 0.2, "lambda3": 0.5, "lambda4": 1.0,
            "lambda_bal": 0.3, "lambda_rec_b": 1.0, "refresh_interval": 15, "gate_quantile": 0.25,
        },
        "c2v_std_ae_con_base": {
            "emb_dim": 128, "batch_size": 256, "rec_pretrain_epochs": 20, "stage_a_epochs": 80,
            "warmup_epochs": 20, "stage_b_epochs": 50, "tau_h": 0.5, "tau_p": 0.5,
            "lr_a": 1e-3, "lr_b": 3e-4, "stage_a_con_w": 0.5, "stage_a_align_w": 0.2,
            "lambda_ref": 0.5, "lambda1": 0.2, "lambda2": 0.5, "lambda3": 0.5, "lambda4": 1.0,
            "lambda_bal": 0.3, "lambda_rec_b": 1.0, "refresh_interval": 15, "gate_quantile": 0.25,
        },
    }
    print("=== Round 2 Tuning Caltech-2V (5 seeds) ===", flush=True)
    for tag, cfg in c2v_cfgs.items():
        results["Caltech-2V"][tag] = eval_5seed("Caltech-2V", tag, cfg, seeds)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    c101_cfgs = {
        "c101_std_ae_pvc_base": {
            "emb_dim": 128, "batch_size": 256, "rec_pretrain_epochs": 20, "stage_a_epochs": 80,
            "warmup_epochs": 20, "stage_b_epochs": 50, "tau_h": 0.5, "tau_p": 0.5,
            "lr_a": 1e-3, "lr_b": 3e-4, "stage_a_con_w": 0.1, "stage_a_align_w": 0.5,
            "lambda_ref": 0.5, "lambda1": 0.1, "lambda2": 0.2, "lambda3": 0.5, "lambda4": 1.0,
            "lambda_bal": 0.05, "lambda_rec_b": 1.0, "refresh_interval": 15, "gate_quantile": 0.25,
        },
        "c101_std_ae_256_bal0": {
            "emb_dim": 256, "batch_size": 256, "rec_pretrain_epochs": 20, "stage_a_epochs": 80,
            "warmup_epochs": 20, "stage_b_epochs": 50, "tau_h": 0.3, "tau_p": 0.5,
            "lr_a": 1e-3, "lr_b": 2e-4, "stage_a_con_w": 0.2, "stage_a_align_w": 0.5,
            "lambda_ref": 0.5, "lambda1": 0.1, "lambda2": 0.2, "lambda3": 0.5, "lambda4": 1.2,
            "lambda_bal": 0.02, "lambda_rec_b": 1.0, "refresh_interval": 15, "gate_quantile": 0.3,
        },
    }
    print("\n=== Round 2 Tuning Caltech101 (5 seeds) ===", flush=True)
    for tag, cfg in c101_cfgs.items():
        results["Caltech101"][tag] = eval_5seed("Caltech101", tag, cfg, seeds)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    print("\nALL_TUNE_CALTECH_TOP1_V2_DONE!", flush=True)


if __name__ == "__main__":
    main()
