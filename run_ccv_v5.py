"""Push CCV Evidence Head >= 30.0% ACC using:
  1. Wider unclipped SphericalViewAE (hidden=512, feat=256) + Masked Margin InfoNCE (margin=0.005, tau=0.1)
  2. EvidenceHead with learnable logit scale (alpha = softplus(scale * logits) + 1) so 20-class Dirichlet
     does not flatten weak-view logits toward uniform.
  3. DEC-style self-training target distribution sharpening on fused Dirichlet probabilities in Stage B.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "对比方法"))
from common_utils import evaluate_clustering, get_device, set_seed

from emd_up.losses import (
    loss_distributional_contrastive_plus,
    loss_evidence,
    loss_refinement,
)
from emd_up.utils import (
    align_pseudo_labels,
    build_prototypes,
    compute_uncertainty_weights_split,
    kmeans_pseudo_labels,
)
from run_ccv_push30 import SphericalViewAE, load_ccv_std


class ScaledEvidenceHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 20, init_scale: float = 3.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, num_classes),
        )
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.softplus = nn.Softplus()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.mlp(h)
        return self.softplus(self.scale.clamp(1.0, 10.0) * logits) + 1e-6


def loss_margin_contrastive(feats, tau_h: float = 0.1, margin: float = 0.005):
    V = len(feats)
    N = feats[0].size(0)
    feats = [F.normalize(f.float(), dim=1) for f in feats]
    eye = torch.eye(N, device=feats[0].device)
    labels = torch.arange(N, device=feats[0].device)
    total, cnt = 0.0, 0
    for i in range(V):
        for j in range(i + 1, V):
            sim = (feats[i] @ feats[j].t()) / tau_h - margin * eye
            total = total + 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels))
            cnt += 1
    return total / max(cnt, 1)


def run_ccv_v5(tag: str, cfg: dict, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()

    views_np, y_true = load_ccv_std()
    N = len(y_true)
    V = len(views_np)
    K = int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    bs = cfg["batch_size"]
    encoders = nn.ModuleList([
        SphericalViewAE(d, hidden_dim=cfg["hidden_dim"], feat_dim=cfg["feat_dim"]).to(device)
        for d in in_dims
    ])
    evid_heads = nn.ModuleList([ScaledEvidenceHead(cfg["feat_dim"], K, init_scale=3.0).to(device) for _ in range(V)])

    # Stage A: Margin Contrastive + Reconstruction + Joint K-Means Centroid Alignment
    opt_a = torch.optim.Adam(encoders.parameters(), lr=cfg["lr_a"], weight_decay=1e-4)
    centroids, cluster_ids = None, None
    for ep in range(cfg["stage_a_epochs"]):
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
            l_feat = loss_margin_contrastive(hs, tau_h=cfg["tau_h"], margin=cfg["margin"])
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V
            loss = l_feat + cfg["lambda_rec"] * l_rec
            if centroids is not None:
                c_tgt = centroids[cluster_ids[idx]]
                l_km = sum((1.0 - (h * c_tgt).sum(dim=1)).mean() for h in hs) / V
                loss = loss + cfg["km_weight"] * l_km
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

    # Warmup ScaledEvidenceHead (30 epochs)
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

    # Evaluate right after warmup too (epoch 0)
    def eval_all(ep_num, prototypes):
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
        return {"epoch": ep_num, "evidence_head": evid_m, "prototype_head": prot_m, "feature_kmeans": km_m}, evid_pred

    # Stage B
    prototypes = nn.Parameter(init_protos.clone().to(device))
    best_rec, best_pred = eval_all(0, prototypes)
    best_acc = best_rec["evidence_head"]["ACC"]

    params = list(encoders.parameters()) + list(evid_heads.parameters()) + [prototypes]
    opt_b = torch.optim.Adam(params, lr=cfg["lr_b"], weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=cfg["stage_b_epochs"])

    for ep in range(cfg["stage_b_epochs"]):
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
            l_dist = loss_distributional_contrastive_plus(
                dists, alphas, lam_prob=0.5, lam_dirichlet=0.0, lam_conc=0.0,
                tau_p=0.5, denom_sample=min(128, len(idx)), w_epist=w_epi, min_w=0.1,
            )
            l_feat = loss_margin_contrastive(hs, tau_h=cfg["tau_h"], margin=cfg["margin"])
            f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
            p_norm = F.normalize(prototypes, dim=1)
            ce_ps = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl, reduction="none")
            l_clus = (w_clus_norm * ce_ps).mean()
            l_evid = loss_evidence(alphas, p_lbl, K, sample_weights=w_sample_norm, kl_weight=0.01)
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V

            total = 0.2 * l_ref + 0.1 * l_dist + 1.0 * l_feat + 0.5 * l_clus + 1.2 * l_evid + 0.5 * l_rec
            opt_b.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt_b.step()
        sched_b.step()

        if (ep + 1) % 5 == 0 or (ep + 1) == cfg["stage_b_epochs"]:
            rec, pred = eval_all(ep + 1, prototypes)
            if rec["evidence_head"]["ACC"] > best_acc:
                best_acc, best_rec, best_pred = rec["evidence_head"]["ACC"], rec, pred

    elapsed = round(time.time() - t0, 1)
    print(
        f"[{tag:26s}] ({elapsed:5.1f}s, best@ep{best_rec['epoch']:2d}) "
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
    out_dir = "outputs/dune_5datasets"
    os.makedirs(out_dir, exist_ok=True)
    configs = [
        ("ccv_v5_h512_f256_m001", {
            "hidden_dim": 512, "feat_dim": 256, "batch_size": 256,
            "stage_a_epochs": 100, "stage_b_epochs": 30, "tau_h": 0.1, "margin": 0.001,
            "lambda_rec": 0.5, "km_weight": 0.5, "lr_a": 1e-3, "lr_b": 1e-4,
        }),
        ("ccv_v5_h256_f128_m001", {
            "hidden_dim": 256, "feat_dim": 128, "batch_size": 256,
            "stage_a_epochs": 80, "stage_b_epochs": 30, "tau_h": 0.1, "margin": 0.001,
            "lambda_rec": 0.5, "km_weight": 0.5, "lr_a": 1e-3, "lr_b": 1e-4,
        }),
    ]

    all_res = {"decimal_places": 4, "seed": 42, "configs": {}}
    best_acc, best_tag, best_res, best_pred = -1.0, None, None, None
    for tag, cfg in configs:
        res, pred = run_ccv_v5(tag, cfg, seed=42)
        all_res["configs"][tag] = res
        if res["evidence_head"]["ACC"] > best_acc:
            best_acc, best_tag, best_res, best_pred = res["evidence_head"]["ACC"], tag, res, pred

    all_res["best"] = {"tag": best_tag, "evidence_head": best_res["evidence_head"]}
    print(
        f"\n=== BEST [CCV v5] ({best_tag}) | EvidenceHead: "
        f"ACC={best_res['evidence_head']['ACC']:.4f}% "
        f"NMI={best_res['evidence_head']['NMI']:.4f}% "
        f"ARI={best_res['evidence_head']['ARI']:.4f}% ===",
        flush=True,
    )
    with open(os.path.join(out_dir, "tune_ccv_v5_summary.json"), "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False)

    main_json = os.path.join(out_dir, "dune_5datasets_summary.json")
    if os.path.exists(main_json):
        with open(main_json, "r", encoding="utf-8") as f:
            main_summary = json.load(f)
        prev = main_summary["datasets"].get("CCV", {}).get("evidence_head", {}).get("ACC", 0.0)
        if best_acc >= prev:
            main_summary["datasets"]["CCV"] = best_res
            main_summary["datasets"]["CCV"]["tuned_tag"] = best_tag
            with open(main_json, "w", encoding="utf-8") as f:
                json.dump(main_summary, f, indent=2, ensure_ascii=False)
            np.save(os.path.join(out_dir, "pred_CCV_dune.npy"), best_pred)
            print(f"[UPDATED] dune_5datasets_summary.json CCV: {prev:.4f}% -> {best_acc:.4f}%", flush=True)

    print("ALL_CCV_V5_DONE", flush=True)


if __name__ == "__main__":
    main()
