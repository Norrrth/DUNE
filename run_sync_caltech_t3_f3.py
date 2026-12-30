"""Synchronize Table 3 (Rows 1-9, identical Stage A start) and Figure 3 (w/o EDL Softmax)
for the two newly tuned Top-1 configurations:
  - Caltech-2V : c2v_std_ae_pvc_base (StandardViewAE + 20-ep rec pretrain + ScaledEvidenceHead)
  - Caltech101 : c101_lowbal_scaled  (VectorViewAE + lambda_bal=0.1 + lambda1=0.1 + ScaledEvidenceHead)

Fixed seed = 42 for strict controlled ablation comparison, matching Table 3 protocol.
Saves incremental JSON to outputs/sync_caltech_t3_f3/sync_caltech_t3_f3_summary.json.
"""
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
from emd_up.components import VectorViewAE
from run_figure3_wo_edl_6datasets import SoftmaxHead, loss_dist_softmax_vec
from tune_caltech_top1_v2 import StandardViewAE

ROWS_1_TO_9 = [
    ("row1_ref_only",           0.0, 0.0, 0.0, 0.0),
    ("row2_ref_feat",           0.0, 1.0, 0.0, 0.0),
    ("row3_ref_clus",           0.0, 0.0, 1.0, 0.0),
    ("row4_ref_dist",           1.0, 0.0, 0.0, 0.0),
    ("row5_ref_feat_clus_evid", 0.0, 1.0, 1.0, 1.0),
    ("row6_ref_feat_dist_evid", 1.0, 1.0, 0.0, 1.0),
    ("row7_ref_clus_dist_evid", 1.0, 0.0, 1.0, 1.0),
    ("row8_full_wo_evid",       1.0, 1.0, 1.0, 0.0),
    ("row9_full_dune",          1.0, 1.0, 1.0, 1.0),
]


def save_json(path: str, data: Dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def sync_dataset(dataset_name: str, arch: str, cfg: Dict, summary: Dict, out_json: str, seed: int = 42):
    set_seed(seed)
    device = get_device()
    views_np, y_true, _ = load_multiview_dataset(dataset_name, seed=seed)
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]
    bs = min(cfg["batch_size"], N)
    log_K = torch.log(torch.tensor(float(K), device=device))

    def build_encoders():
        if arch == "std_ae":
            return nn.ModuleList([StandardViewAE(d, emb_dim=cfg["emb_dim"]).to(device) for d in in_dims])
        return nn.ModuleList([VectorViewAE(d, feat_dim=cfg["feat_dim"], emb_dim=cfg["emb_dim"], dropout=cfg["dropout"]).to(device) for d in in_dims])

    h_dim = cfg["emb_dim"] if arch == "std_ae" else cfg["feat_dim"]

    # 1. Shared Stage A (run once, fork all 9 Table 3 rows + Figure 3 w/o EDL from exact same state)
    t_a = time.time()
    base_encs = build_encoders()
    opt_a = torch.optim.Adam(base_encs.parameters(), lr=cfg["lr_a"], weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=cfg["stage_a_epochs"]) if arch == "vec_ae" else None

    for ep in range(cfg["stage_a_epochs"]):
        base_encs.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            bv = [v[idx] for v in views_t]
            hs, zs, recs = [], [], []
            for enc, x in zip(base_encs, bv):
                h_i, z_i, r_i = enc(x)
                hs.append(h_i); zs.append(z_i); recs.append(r_i)
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, bv)) / V
            if arch == "std_ae":
                loss = l_rec
                if ep >= cfg["rec_pretrain_epochs"]:
                    l_con = loss_feature_contrastive(zs, tau_h=cfg["tau_h"])
                    l_align, cnt = 0.0, 0
                    for i in range(V):
                        for j in range(i + 1, V):
                            hi, hj = F.normalize(hs[i], dim=1), F.normalize(hs[j], dim=1)
                            l_align = l_align + F.mse_loss(hi, hj) + 0.1 * F.mse_loss(hi @ hi.t(), hj @ hj.t())
                            cnt += 1
                    loss = loss + cfg["stage_a_con_w"] * l_con + cfg["stage_a_align_w"] * (l_align / max(cnt, 1))
            else:
                loss = cfg["stage_a_con_w"] * loss_feature_contrastive(zs, tau_h=cfg["tau_h"]) + cfg["lambda_rec"] * l_rec
                if cfg["lambda_align"] > 0.0 and ep >= 10:
                    l_align, cnt = 0.0, 0
                    for i in range(V):
                        for j in range(i + 1, V):
                            hi, hj = F.normalize(hs[i], dim=1), F.normalize(hs[j], dim=1)
                            l_align = l_align + F.mse_loss(hi, hj) + 0.1 * F.mse_loss(hi @ hi.t(), hj @ hj.t())
                            cnt += 1
                    loss = loss + cfg["lambda_align"] * (l_align / max(cnt, 1))
            opt_a.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_encs.parameters(), 5.0)
            opt_a.step()
        if sched_a is not None:
            sched_a.step()

    base_encs.eval()
    with torch.no_grad():
        hs_all = [F.normalize(enc(v)[0], dim=1) for enc, v in zip(base_encs, views_t)]
        concat_h = F.normalize(torch.cat(hs_all, dim=1), dim=1)
        cids = KMeans(n_clusters=K, n_init=20, random_state=seed).fit_predict(concat_h.cpu().numpy())
        init_pseudo = torch.tensor(cids, dtype=torch.long)
        init_protos = build_prototypes(concat_h.cpu(), init_pseudo, num_classes=K)
    stage_a_m = evaluate_clustering(y_true, init_pseudo.numpy())
    base_state = copy.deepcopy(base_encs.state_dict())

    ds_store = summary["datasets"].setdefault(dataset_name, {"stage_a_kmeans": stage_a_m, "table3": {}, "figure3_wo_edl": {}})
    ds_store["stage_a_kmeans"] = stage_a_m
    print(f"\n=== [{dataset_name} Shared Stage A] ({time.time()-t_a:.1f}s) ACC={stage_a_m['ACC']:.4f}% NMI={stage_a_m['NMI']:.4f}% ARI={stage_a_m['ARI']:.4f}% ===", flush=True)

    # 2. Table 3 Rows 1-9
    for row_key, f_dist, f_feat, f_clus, f_evid in ROWS_1_TO_9:
        t0 = time.time()
        set_seed(seed)
        encoders = build_encoders()
        encoders.load_state_dict(copy.deepcopy(base_state))
        evid_heads = nn.ModuleList([ScaledEvidenceHead(h_dim, K, init_scale=3.0).to(device) for _ in range(V)])

        pseudo_dev = init_pseudo.clone().to(device)
        opt_w = torch.optim.Adam(evid_heads.parameters(), lr=2e-3)
        for _ in range(cfg["warmup_epochs"]):
            encoders.eval(); evid_heads.train()
            perm = torch.randperm(N, device=device)
            for s in range(0, N, bs):
                idx = perm[s:s + bs]
                if len(idx) < 16:
                    continue
                with torch.no_grad():
                    hs = [F.normalize(enc(v[idx])[0], dim=1) if arch == "std_ae" else enc(v[idx])[0] for enc, v in zip(encoders, views_t)]
                alphas = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs)]
                loss_w = loss_evidence(alphas, pseudo_dev[idx], K, kl_weight=0.01)
                opt_w.zero_grad(); loss_w.backward(); opt_w.step()

        prototypes = nn.Parameter(init_protos.clone().to(device))
        params = list(encoders.parameters()) + list(evid_heads.parameters()) + [prototypes]
        opt_b = torch.optim.Adam(params, lr=cfg["lr_b"], weight_decay=1e-4)
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=cfg["stage_b_epochs"])

        for ep in range(cfg["stage_b_epochs"]):
            if cfg["refresh_interval"] > 0 and ep > 0 and ep % cfg["refresh_interval"] == 0:
                encoders.eval()
                with torch.no_grad():
                    hs_ref = [F.normalize(enc(v)[0], dim=1) for enc, v in zip(encoders, views_t)]
                    ref_cat = F.normalize(torch.cat(hs_ref, dim=1), dim=1)
                    new_km = torch.tensor(KMeans(n_clusters=K, n_init=20, random_state=seed).fit_predict(ref_cat.cpu().numpy()), dtype=torch.long)
                    aligned_new, _ = align_pseudo_labels(new_km, pseudo_dev.cpu())
                    pseudo_dev = torch.tensor(aligned_new, dtype=torch.long, device=device)

            encoders.train(); evid_heads.train()
            perm = torch.randperm(N, device=device)
            for s in range(0, N, bs):
                idx = perm[s:s + bs]
                if len(idx) < 16:
                    continue
                bv = [v[idx] for v in views_t]
                hs, zs, recs = [], [], []
                for enc, x in zip(encoders, bv):
                    h_i, z_i, r_i = enc(x)
                    hs.append(F.normalize(h_i, dim=1) if arch == "std_ae" else h_i)
                    zs.append(z_i); recs.append(r_i)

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
                p_norm = F.normalize(prototypes, dim=1)
                l_ortho = ((torch.matmul(p_norm, p_norm.t()) - torch.eye(K, device=device)) ** 2).sum() / (K * K)
                p_bar = fused.mean(dim=0)
                l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()
                l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, bv)) / V

                total = cfg["lambda_ref"] * l_ref + cfg["lambda_bal"] * l_bal + l_ortho + cfg["lambda_rec_b"] * l_rec
                if f_dist > 0.0:
                    l_dist = loss_distributional_contrastive_plus(
                        dists, alphas, lam_prob=0.5, lam_dirichlet=0.0, lam_conc=0.0,
                        tau_p=cfg["tau_p"], denom_sample=min(128, len(idx)), w_epist=w_epi, min_w=0.1,
                    )
                    total = total + cfg["lambda1"] * l_dist
                if f_feat > 0.0:
                    total = total + cfg["lambda2"] * loss_feature_contrastive(zs, tau_h=cfg["tau_h"])
                if f_clus > 0.0:
                    f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
                    ce_ps = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl, reduction="none")
                    total = total + cfg["lambda3"] * (w_clus_norm * ce_ps).mean()
                if f_evid > 0.0:
                    total = total + cfg["lambda4"] * loss_evidence(alphas, p_lbl, K, sample_weights=w_sample_norm, kl_weight=0.01)

                opt_b.zero_grad(); total.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt_b.step()
            sched_b.step()

        encoders.eval(); evid_heads.eval()
        with torch.no_grad():
            hs_e = [F.normalize(enc(v)[0], dim=1) if arch == "std_ae" else enc(v)[0] for enc, v in zip(encoders, views_t)]
            as_e = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs_e)]
            ds_e = [a / a.sum(dim=1, keepdim=True) for a in as_e]
            _, w_epi_e = compute_uncertainty_weights_split(as_e, min_w=0.1)
            d_nv = torch.stack(ds_e, dim=0).permute(1, 0, 2)
            fused_e = (d_nv * w_epi_e.unsqueeze(2)).sum(dim=1) / (w_epi_e.sum(dim=1, keepdim=True) + 1e-8)
            evid_m = evaluate_clustering(y_true, fused_e.argmax(dim=1).cpu().numpy())

        elapsed = round(time.time() - t0, 1)
        ds_store["table3"][row_key] = {"elapsed_sec": elapsed, "evidence_head": evid_m}
        save_json(out_json, summary)
        print(f"  [{dataset_name:10s} | {row_key:23s}] ({elapsed:5.1f}s) ACC={evid_m['ACC']:.4f}% NMI={evid_m['NMI']:.4f}% ARI={evid_m['ARI']:.4f}%", flush=True)

    # 3. Figure 3: w/o EDL (Standard Softmax Head, w=1, no L_evid)
    t0 = time.time()
    set_seed(seed)
    encoders = build_encoders()
    encoders.load_state_dict(copy.deepcopy(base_state))
    sm_heads = nn.ModuleList([SoftmaxHead(h_dim, K).to(device) for _ in range(V)])

    pseudo_dev = init_pseudo.clone().to(device)
    opt_w = torch.optim.Adam(sm_heads.parameters(), lr=1e-3)
    for _ in range(cfg["warmup_epochs"]):
        encoders.eval(); sm_heads.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            with torch.no_grad():
                hs = [F.normalize(enc(v[idx])[0], dim=1) if arch == "std_ae" else enc(v[idx])[0] for enc, v in zip(encoders, views_t)]
            loss_w = sum(F.cross_entropy(sh(h), pseudo_dev[idx]) for sh, h in zip(sm_heads, hs)) / V
            opt_w.zero_grad(); loss_w.backward(); opt_w.step()

    prototypes = nn.Parameter(init_protos.clone().to(device))
    params = list(encoders.parameters()) + list(sm_heads.parameters()) + [prototypes]
    opt_b = torch.optim.Adam(params, lr=cfg["lr_b"], weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=cfg["stage_b_epochs"])

    for ep in range(cfg["stage_b_epochs"]):
        if cfg["refresh_interval"] > 0 and ep > 0 and ep % cfg["refresh_interval"] == 0:
            encoders.eval()
            with torch.no_grad():
                hs_ref = [F.normalize(enc(v)[0], dim=1) for enc, v in zip(encoders, views_t)]
                ref_cat = F.normalize(torch.cat(hs_ref, dim=1), dim=1)
                new_km = torch.tensor(KMeans(n_clusters=K, n_init=20, random_state=seed).fit_predict(ref_cat.cpu().numpy()), dtype=torch.long)
                aligned_new, _ = align_pseudo_labels(new_km, pseudo_dev.cpu())
                pseudo_dev = torch.tensor(aligned_new, dtype=torch.long, device=device)

        encoders.train(); sm_heads.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            bv = [v[idx] for v in views_t]
            hs, zs, recs = [], [], []
            for enc, x in zip(encoders, bv):
                h_i, z_i, r_i = enc(x)
                hs.append(F.normalize(h_i, dim=1) if arch == "std_ae" else h_i)
                zs.append(z_i); recs.append(r_i)

            n_b = len(idx)
            p_lbl = pseudo_dev[idx]
            dists = [F.softmax(sh(h), dim=1) for sh, h in zip(sm_heads, hs)]
            ones_nv = torch.ones((n_b, V), device=device)
            fused = torch.stack(dists, dim=0).mean(dim=0)
            fused = fused / (fused.sum(dim=1, keepdim=True) + 1e-8)

            l_ref = loss_refinement(dists, fused, ones_nv)
            l_dist = loss_dist_softmax_vec(dists, lam_hybrid=0.5, tau_p=cfg["tau_p"], denom_sample=min(128, n_b))
            l_feat = loss_feature_contrastive(zs, tau_h=cfg["tau_h"])
            f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
            p_norm = F.normalize(prototypes, dim=1)
            l_clus = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl)
            l_ortho = ((torch.matmul(p_norm, p_norm.t()) - torch.eye(K, device=device)) ** 2).sum() / (K * K)
            p_bar = fused.mean(dim=0)
            l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, bv)) / V

            total = (
                cfg["lambda_ref"] * l_ref + cfg["lambda1"] * l_dist + cfg["lambda2"] * l_feat
                + cfg["lambda3"] * l_clus + cfg["lambda_bal"] * l_bal + l_ortho + cfg["lambda_rec_b"] * l_rec
            )
            opt_b.zero_grad(); total.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt_b.step()
        sched_b.step()

    encoders.eval(); sm_heads.eval()
    with torch.no_grad():
        hs_e = [F.normalize(enc(v)[0], dim=1) if arch == "std_ae" else enc(v)[0] for enc, v in zip(encoders, views_t)]
        ds_e = [F.softmax(sh(h), dim=1) for sh, h in zip(sm_heads, hs_e)]
        sm_m = evaluate_clustering(y_true, torch.stack(ds_e, dim=0).mean(dim=0).argmax(dim=1).cpu().numpy())

    elapsed = round(time.time() - t0, 1)
    ds_store["figure3_wo_edl"] = {"elapsed_sec": elapsed, "softmax_head": sm_m}
    save_json(out_json, summary)
    print(f"  [{dataset_name:10s} | Figure3_wo_EDL         ] ({elapsed:5.1f}s) ACC={sm_m['ACC']:.4f}% NMI={sm_m['NMI']:.4f}% ARI={sm_m['ARI']:.4f}%", flush=True)


def main():
    out_json = "outputs/sync_caltech_t3_f3/sync_caltech_t3_f3_summary.json"
    summary = {"seed": 42, "datasets": {}}

    c2v_cfg = {
        "emb_dim": 128, "batch_size": 256, "rec_pretrain_epochs": 20, "stage_a_epochs": 80,
        "warmup_epochs": 20, "stage_b_epochs": 50, "tau_h": 0.5, "tau_p": 0.5,
        "lr_a": 1e-3, "lr_b": 3e-4, "stage_a_con_w": 0.1, "stage_a_align_w": 0.5,
        "lambda_ref": 0.5, "lambda1": 0.2, "lambda2": 0.2, "lambda3": 0.5, "lambda4": 1.0,
        "lambda_bal": 0.3, "lambda_rec_b": 1.0, "refresh_interval": 15,
    }
    c101_cfg = {
        "feat_dim": 512, "emb_dim": 256, "batch_size": 512, "stage_a_epochs": 100,
        "warmup_epochs": 20, "stage_b_epochs": 60, "tau_h": 0.2, "tau_p": 0.5,
        "lambda_rec": 1.0, "lambda_align": 0.5, "stage_a_con_w": 0.2,
        "lr_a": 1e-3, "lr_b": 3e-4, "lambda_ref": 1.0, "lambda1": 0.1, "lambda2": 0.5,
        "lambda3": 0.5, "lambda4": 1.0, "lambda_bal": 0.1, "lambda_rec_b": 0.5,
        "refresh_interval": 15, "dropout": 0.0,
    }

    sync_dataset("Caltech-2V", "std_ae", c2v_cfg, summary, out_json, seed=42)
    sync_dataset("Caltech101", "vec_ae", c101_cfg, summary, out_json, seed=42)
    print("\nALL_SYNC_CALTECH_T3_F3_DONE!", flush=True)


if __name__ == "__main__":
    main()
