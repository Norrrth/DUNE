"""Table 3 Five-Seed Ablation (seeds 42, 43, 44, 45, 46) across ALL 6 Datasets.
Strictly reuses the exact canonical architectures, Stage A checkpoints, and hyperparameters
that generated the paper's Table 2 (5-seed) and Table 3 (seed 42):
  - Caltech-2V, Caltech101 : run_sync_caltech_t3_f3 (StandardViewAE / VectorViewAE + ScaledEvidenceHead)
  - CCV                    : run_table3_rows1to7_5datasets.run_ccv_rows (SphericalViewAE + ScaledEvidenceHead)
  - CIFAR-10               : denoised Stage A ckpt (denoising_analysis_v5/stage_a_ckpt.pt), 50 ep Stage B, AMP
  - CIFAR-100, YTF50       : run_table3_rows1to7_5datasets.run_image_dataset_rows (shared Stage A ckpts, AMP)

Preloads already-completed seed=42 Rows 1-8 and 5-seed Row 9 (Full Loss) from existing verified JSONs,
then runs ONLY the remaining (dataset, seed in [43,44,45,46], row in 1..8) cells.
Saves incrementally to outputs/table3_5seed/table3_5seed_summary.json after EVERY run (100% resumable).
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
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "对比方法"))

from common_utils import evaluate_clustering, get_device, load_multiview_dataset, set_seed
from emd_up.datasets import MultiViewCIFAR10
from emd_up.losses import (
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
from run_ccv_v5 import ScaledEvidenceHead
from emd_up.components import VectorViewAE
from run_experiment import IndexedDataset, extract_features, stage_evidence_and_refinement, stage_evidence_warmup
import run_table3_rows1to7_5datasets as t3_17
from tune_caltech_top1_v2 import StandardViewAE

SEEDS = [42, 43, 44, 45, 46]
NEW_SEEDS = [43, 44, 45, 46]
DATASETS = ["Caltech-2V", "CCV", "Caltech101", "CIFAR-10", "CIFAR-100", "YTF50"]

ROWS_1_TO_8 = [
    ("row1_ref_only",           0.0, 0.0, 0.0, 0.0),
    ("row2_ref_feat",           0.0, 1.0, 0.0, 0.0),
    ("row3_ref_clus",           0.0, 0.0, 1.0, 0.0),
    ("row4_ref_dist",           1.0, 0.0, 0.0, 0.0),
    ("row5_ref_feat_clus_evid", 0.0, 1.0, 1.0, 1.0),
    ("row6_ref_feat_dist_evid", 1.0, 1.0, 0.0, 1.0),
    ("row7_ref_clus_dist_evid", 1.0, 0.0, 1.0, 1.0),
    ("row8_full_wo_evid",       1.0, 1.0, 1.0, 0.0),
]
ALL_ROW_KEYS = [r[0] for r in ROWS_1_TO_8] + ["row9_full_dune"]

# Patch t3_17.ROW_FLAGS so CCV / CIFAR-100 / YTF50 run all 8 rows (1..8)
t3_17.ROW_FLAGS = ROWS_1_TO_8

OUT_JSON = "outputs/table3_5seed/table3_5seed_summary.json"


def save_json(path: str, data: Dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def load_json_if_exists(path: str):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    return None


def preload_existing_results(summary: Dict):
    """Preload verified seed=42 Rows 1-8 and 5-seed Row 9 (Full Loss) from canonical JSONs."""
    sync_c = load_json_if_exists("outputs/sync_caltech_t3_f3/sync_caltech_t3_f3_summary.json")
    r17 = load_json_if_exists("outputs/table3_rows1to7/table3_rows1to7_summary.json")
    r8 = load_json_if_exists("outputs/table3_row8/table3_row8_summary.json")
    r8_ytf = load_json_if_exists("outputs/table3_row8/ytf50_row8_summary.json")
    c10_ab = load_json_if_exists("outputs/rebuttal_ablations/rebuttal_ablations_summary.json")
    t2_ms = load_json_if_exists("outputs/table2_multiseed/table2_multiseed_summary.json")
    cal_t2 = load_json_if_exists("outputs/tune_caltech_top1_v2/tune_caltech_top1_v2_summary.json")

    for ds in DATASETS:
        ds_node = summary["datasets"].setdefault(ds, {})
        # 1) Preload seed=42 Rows 1-8
        s42 = ds_node.setdefault("42", {})
        for rk, *_ in ROWS_1_TO_8:
            if rk in s42:
                continue
            ev = None
            if ds in ("Caltech-2V", "Caltech101") and sync_c:
                ev = sync_c["datasets"][ds]["table3"][rk]["evidence_head"]
            elif ds == "CIFAR-10" and c10_ab:
                raw = c10_ab["table3"][rk]["evidence_head"]
                ev = {m: round(raw[m] * 100.0, 4) for m in ("ACC", "NMI", "ARI")}
            elif rk == "row8_full_wo_evid":
                if ds == "YTF50" and r8_ytf:
                    ev = r8_ytf["evidence_head"]
                elif r8 and ds in r8:
                    ev = r8[ds]["evidence_head"]
            elif r17 and ds in r17["datasets"] and rk in r17["datasets"][ds]:
                ev = r17["datasets"][ds][rk]["evidence_head"]
            if ev is not None:
                s42[rk] = {"evidence_head": ev, "source": "preloaded_seed42"}

        # 2) Preload 5-seed Row 9 (Full Loss) from canonical 5-seed Table 2 runs
        for sd in SEEDS:
            sd_node = ds_node.setdefault(str(sd), {})
            if "row9_full_dune" in sd_node:
                continue
            ev = None
            if ds == "Caltech-2V" and cal_t2 and "c2v_std_ae_pvc_base" in cal_t2.get("configs", {}):
                per_s = cal_t2["configs"]["c2v_std_ae_pvc_base"]["per_seed"].get(str(sd))
                if per_s:
                    ev = per_s["evidence_head"]
            elif ds == "Caltech101" and cal_t2 and "c101_lowbal_scaled" in cal_t2.get("configs", {}):
                per_s = cal_t2["configs"]["c101_lowbal_scaled"]["per_seed"].get(str(sd))
                if per_s:
                    ev = per_s["evidence_head"]
            elif t2_ms and ds in t2_ms.get("datasets", {}):
                per_s = t2_ms["datasets"][ds]["per_seed"].get(str(sd))
                if per_s:
                    ev = per_s["evidence_head"]
            if ev is not None:
                sd_node["row9_full_dune"] = {"evidence_head": ev, "source": "preloaded_table2_5seed"}


def run_caltech_rows_for_seed(dataset_name: str, arch: str, cfg: Dict, summary: Dict, seed: int):
    ds_store = summary["datasets"][dataset_name].setdefault(str(seed), {})
    if all(rk in ds_store for rk, *_ in ROWS_1_TO_8):
        print(f"[SKIP] {dataset_name} seed={seed}: all 8 rows completed.", flush=True)
        return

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
        return nn.ModuleList([
            VectorViewAE(d, feat_dim=cfg["feat_dim"], emb_dim=cfg["emb_dim"], dropout=cfg["dropout"]).to(device)
            for d in in_dims
        ])

    h_dim = cfg["emb_dim"] if arch == "std_ae" else cfg["feat_dim"]

    # Shared Stage A for this seed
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
                l_con = loss_feature_contrastive(zs, tau_h=cfg["tau_h"])
                loss = cfg["stage_a_con_w"] * l_con + cfg["lambda_rec"] * l_rec
                if cfg.get("lambda_align", 0.0) > 0:
                    l_align, cnt = 0.0, 0
                    for i in range(V):
                        for j in range(i + 1, V):
                            l_align = l_align + F.mse_loss(hs[i], hs[j])
                            cnt += 1
                    loss = loss + cfg["lambda_align"] * (l_align / max(cnt, 1))
            opt_a.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(base_encs.parameters(), 5.0)
            opt_a.step()
        if sched_a is not None:
            sched_a.step()

    base_encs.eval()
    with torch.no_grad():
        hs_all = [F.normalize(enc(v)[0], dim=1) if arch == "std_ae" else enc(v)[0] for enc, v in zip(base_encs, views_t)]
        fused_h = F.normalize(torch.stack(hs_all, dim=0).mean(dim=0), dim=1)
        concat_h = F.normalize(torch.cat(hs_all, dim=1), dim=1)
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=K, n_init=20, random_state=seed)
        init_pseudo = torch.tensor(km.fit_predict(fused_h.cpu().numpy()), dtype=torch.long)
        init_protos = build_prototypes(concat_h.cpu(), init_pseudo, num_classes=K)
    stage_a_m = evaluate_clustering(y_true, init_pseudo.numpy())
    base_state = copy.deepcopy(base_encs.state_dict())
    print(f"[{dataset_name} seed={seed} Stage A] ({time.time()-t_a:.1f}s) ACC={stage_a_m['ACC']:.2f}%", flush=True)

    for row_key, f_dist, f_feat, f_clus, f_evid in ROWS_1_TO_8:
        if row_key in ds_store:
            print(f"  [SKIP] {dataset_name} seed={seed} | {row_key}", flush=True)
            continue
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
                lw = loss_evidence(alphas, pseudo_dev[idx], K, kl_weight=0.01)
                opt_w.zero_grad(); lw.backward(); opt_w.step()

        prototypes = nn.Parameter(init_protos.clone().to(device))
        params = list(encoders.parameters()) + list(evid_heads.parameters()) + [prototypes]
        opt_b = torch.optim.Adam(params, lr=cfg["lr_b"], weight_decay=1e-4)
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=cfg["stage_b_epochs"])

        for ep in range(cfg["stage_b_epochs"]):
            if ep > 0 and ep % cfg["refresh_interval"] == 0:
                encoders.eval()
                with torch.no_grad():
                    hs_r = [F.normalize(enc(v)[0], dim=1) if arch == "std_ae" else enc(v)[0] for enc, v in zip(encoders, views_t)]
                    fh_r = F.normalize(torch.stack(hs_r, dim=0).mean(dim=0), dim=1)
                    km_r = KMeans(n_clusters=K, n_init=20, random_state=seed)
                    new_km = torch.tensor(km_r.fit_predict(fh_r.cpu().numpy()), dtype=torch.long)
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
                    if arch == "std_ae":
                        h_i = F.normalize(h_i, dim=1)
                    hs.append(h_i); zs.append(z_i); recs.append(r_i)
                alphas = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs)]
                dists = [a / a.sum(dim=1, keepdim=True) for a in alphas]
                w_ale, w_epi = compute_uncertainty_weights_split(alphas, min_w=0.1)
                d_nv = torch.stack(dists, dim=0).permute(1, 0, 2)
                fused = (d_nv * w_epi.unsqueeze(2)).sum(dim=1) / (w_epi.sum(dim=1, keepdim=True) + 1e-8)

                p_lbl = pseudo_dev[idx]
                w_sample = (w_ale.mean(dim=1) * w_epi.mean(dim=1)).detach()
                w_clus = w_sample.clone()
                n_b = len(idx)
                n_gate = int(n_b * 0.25)
                if n_gate > 0:
                    _, hi_u = torch.topk(1.0 - w_sample, k=n_gate)
                    w_clus[hi_u] *= 0.05

                l_ref = loss_refinement(dists, fused.detach(), w_ale)
                l_dist = loss_distributional_contrastive_plus(
                    dists, alphas, lam_prob=0.5, lam_dirichlet=0.0, lam_conc=0.0,
                    tau_p=cfg["tau_p"], denom_sample=min(128, n_b), w_epist=w_epi, min_w=0.1,
                ) if f_dist > 0 else torch.tensor(0.0, device=device)
                l_feat = loss_feature_contrastive(zs, tau_h=cfg["tau_h"]) if f_feat > 0 else torch.tensor(0.0, device=device)
                if f_clus > 0:
                    f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
                    p_norm = F.normalize(prototypes, dim=1)
                    ce_vec = F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl, reduction="none")
                    l_clus = (w_clus * ce_vec).sum() / (w_clus.sum() + 1e-8)
                    l_ortho = ((torch.matmul(p_norm, p_norm.t()) - torch.eye(K, device=device)) ** 2).sum() / (K * K)
                else:
                    l_clus = torch.tensor(0.0, device=device)
                    l_ortho = torch.tensor(0.0, device=device)
                l_evid = loss_evidence(alphas, p_lbl, K, kl_weight=0.01, sample_weights=w_sample) if f_evid > 0 else torch.tensor(0.0, device=device)
                p_bar = fused.mean(dim=0)
                l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()
                l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, bv)) / V

                total = (
                    cfg["lambda_ref"] * l_ref
                    + (cfg["lambda1"] * f_dist) * l_dist
                    + (cfg["lambda2"] * f_feat) * l_feat
                    + (cfg["lambda3"] * f_clus) * l_clus
                    + (cfg["lambda4"] * f_evid) * l_evid
                    + cfg["lambda_bal"] * l_bal
                    + (l_ortho if f_clus > 0 else 0.0)
                    + cfg["lambda_rec_b"] * l_rec
                )
                opt_b.zero_grad(); total.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt_b.step()
            sched_b.step()

        encoders.eval(); evid_heads.eval()
        with torch.no_grad():
            hs_e = [F.normalize(enc(v)[0], dim=1) if arch == "std_ae" else enc(v)[0] for enc, v in zip(encoders, views_t)]
            alphas_e = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs_e)]
            dists_e = [a / a.sum(dim=1, keepdim=True) for a in alphas_e]
            _, w_epi_e = compute_uncertainty_weights_split(alphas_e, min_w=0.1)
            d_nv_e = torch.stack(dists_e, dim=0).permute(1, 0, 2)
            fused_e = (d_nv_e * w_epi_e.unsqueeze(2)).sum(dim=1) / (w_epi_e.sum(dim=1, keepdim=True) + 1e-8)
            ev_m = evaluate_clustering(y_true, fused_e.argmax(dim=1).cpu().numpy())

        elapsed = round(time.time() - t0, 1)
        ds_store[row_key] = {"elapsed_sec": elapsed, "evidence_head": ev_m}
        save_json(OUT_JSON, summary)
        print(f"  [{dataset_name:10s} s={seed} | {row_key:24s}] ({elapsed:5.1f}s) ACC={ev_m['ACC']:.2f}% NMI={ev_m['NMI']:.2f}% ARI={ev_m['ARI']:.2f}%", flush=True)


def run_ccv_for_seed(summary: Dict, seed: int):
    ds_store = summary["datasets"]["CCV"].setdefault(str(seed), {})
    if all(rk in ds_store for rk, *_ in ROWS_1_TO_8):
        print(f"[SKIP] CCV seed={seed}: all 8 rows completed.", flush=True)
        return
    # Adapter dict matching t3_17.run_ccv_rows expected structure
    tmp_summary = {"datasets": {"CCV": ds_store}}
    tmp_json = "outputs/table3_5seed/_tmp_ccv.json"
    t3_17.run_ccv_rows(tmp_summary, tmp_json, seed=seed)
    summary["datasets"]["CCV"][str(seed)] = tmp_summary["datasets"]["CCV"]
    save_json(OUT_JSON, summary)


def run_cifar10_for_seed(summary: Dict, seed: int):
    ds_store = summary["datasets"]["CIFAR-10"].setdefault(str(seed), {})
    if all(rk in ds_store for rk, *_ in ROWS_1_TO_8):
        print(f"[SKIP] CIFAR-10 seed={seed}: all 8 rows completed.", flush=True)
        return

    device = get_device()
    num_classes = 10
    ckpt_path = "outputs/denoising_analysis_v5/stage_a_ckpt.pt"
    # Match run_table2_multiseed_6datasets.py exact 50k/10k split from seed=42
    set_seed(42)
    full_train = MultiViewCIFAR10(views=2, train=True)
    full_test = MultiViewCIFAR10(views=2, train=False)
    full_dataset = torch.utils.data.ConcatDataset([full_train, full_test])
    train_base, _ = torch.utils.data.random_split(full_dataset, [50000, 10000])
    set_seed(seed)
    train_ds = IndexedDataset(train_base)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
    eval_loader = DataLoader(train_ds, batch_size=256, shuffle=False, num_workers=6, pin_memory=True, drop_last=False, persistent_workers=True)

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
    print(f"[CIFAR-10 seed={seed} Stage A] ACC={stage_a_m['ACC']:.2f}% NMI={stage_a_m['NMI']:.2f}% ARI={stage_a_m['ARI']:.2f}%", flush=True)
    del bb0, encs0
    torch.cuda.empty_cache()

    for row_key, f_dist, f_feat, f_clus, f_evid in ROWS_1_TO_8:
        if row_key in ds_store:
            print(f"  [SKIP] CIFAR-10 seed={seed} | {row_key}", flush=True)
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
        stage_evidence_and_refinement(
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
            lambda1=0.5 * f_dist,
            lambda2=1.0 * f_feat,
            lambda3=0.5 * f_clus,
            lambda4=0.5 * f_evid,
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
        ev_m = evaluate_clustering(np.concatenate(all_true), np.concatenate(all_pred))
        elapsed = round(time.time() - t0, 1)
        ds_store[row_key] = {"elapsed_sec": elapsed, "evidence_head": ev_m}
        save_json(OUT_JSON, summary)
        print(f"  [CIFAR-10   s={seed} | {row_key:24s}] ({elapsed:5.1f}s) ACC={ev_m['ACC']:.2f}% NMI={ev_m['NMI']:.2f}% ARI={ev_m['ARI']:.2f}%", flush=True)
        del backbone, encoders, evid_heads
        torch.cuda.empty_cache()


def run_image_for_seed(dataset_name: str, summary: Dict, seed: int):
    ds_store = summary["datasets"][dataset_name].setdefault(str(seed), {})
    if all(rk in ds_store for rk, *_ in ROWS_1_TO_8):
        print(f"[SKIP] {dataset_name} seed={seed}: all 8 rows completed.", flush=True)
        return
    tmp_summary = {"datasets": {dataset_name: ds_store}}
    tmp_json = f"outputs/table3_5seed/_tmp_{dataset_name}_{seed}.json"
    t3_17.run_image_dataset_rows(dataset_name, tmp_summary, tmp_json, seed=seed)
    summary["datasets"][dataset_name][str(seed)] = tmp_summary["datasets"][dataset_name]
    save_json(OUT_JSON, summary)


def compute_stats(summary: Dict):
    stats = {}
    for ds in DATASETS:
        ds_node = summary["datasets"].get(ds, {})
        stats[ds] = {}
        for rk in ALL_ROW_KEYS:
            vals = {"ACC": [], "NMI": [], "ARI": []}
            for sd in SEEDS:
                entry = ds_node.get(str(sd), {}).get(rk)
                if entry and "evidence_head" in entry:
                    for m in ("ACC", "NMI", "ARI"):
                        vals[m].append(float(entry["evidence_head"][m]))
            if len(vals["ACC"]) > 0:
                ddof = 1 if len(vals["ACC"]) > 1 else 0
                stats[ds][rk] = {
                    "n_seeds": len(vals["ACC"]),
                    "ACC_mean": round(float(np.mean(vals["ACC"])), 2),
                    "ACC_std": round(float(np.std(vals["ACC"], ddof=ddof)), 2),
                    "NMI_mean": round(float(np.mean(vals["NMI"])), 2),
                    "NMI_std": round(float(np.std(vals["NMI"], ddof=ddof)), 2),
                    "ARI_mean": round(float(np.mean(vals["ARI"])), 2),
                    "ARI_std": round(float(np.std(vals["ARI"], ddof=ddof)), 2),
                }
    summary["stats"] = stats
    save_json(OUT_JSON, summary)


def main():
    global OUT_JSON
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=-1, choices=[-1, 0, 1])
    args = parser.parse_args()

    t_all = time.time()
    if args.shard in (0, 1):
        OUT_JSON = f"outputs/table3_5seed/shard_gpu{args.shard}.json"

    summary = load_json_if_exists(OUT_JSON) or {"seeds": SEEDS, "datasets": {}, "stats": {}}
    # Also preload any already-completed entries from main table3_5seed_summary.json
    main_prev = load_json_if_exists("outputs/table3_5seed/table3_5seed_summary.json")
    if main_prev and "datasets" in main_prev:
        for ds, sds in main_prev["datasets"].items():
            dst_ds = summary["datasets"].setdefault(ds, {})
            for sd, rows in sds.items():
                dst_sd = dst_ds.setdefault(sd, {})
                for rk, val in rows.items():
                    if rk not in dst_sd:
                        dst_sd[rk] = val
    preload_existing_results(summary)
    save_json(OUT_JSON, summary)
    print(f"[INIT shard={args.shard}] Saved initial state to {OUT_JSON}", flush=True)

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

    if args.shard == 0:
        # GPU 0: CCV (43..46) -> CIFAR-10 (43..46) -> CIFAR-100 (43, 44)
        for seed in NEW_SEEDS:
            run_ccv_for_seed(summary, seed)
        compute_stats(summary)
        for seed in NEW_SEEDS:
            run_cifar10_for_seed(summary, seed)
        compute_stats(summary)
        for seed in [43, 44]:
            run_image_for_seed("CIFAR-100", summary, seed)
        compute_stats(summary)
    elif args.shard == 1:
        # GPU 1: Caltech101 (43..46) -> YTF50 (43..46) -> CIFAR-100 (45, 46)
        for seed in NEW_SEEDS:
            run_caltech_rows_for_seed("Caltech101", "vec_ae", c101_cfg, summary, seed)
        compute_stats(summary)
        for seed in NEW_SEEDS:
            run_image_for_seed("YTF50", summary, seed)
        compute_stats(summary)
        for seed in [45, 46]:
            run_image_for_seed("CIFAR-100", summary, seed)
        compute_stats(summary)
    else:
        for seed in NEW_SEEDS:
            run_caltech_rows_for_seed("Caltech-2V", "std_ae", c2v_cfg, summary, seed)
        compute_stats(summary)
        for seed in NEW_SEEDS:
            run_ccv_for_seed(summary, seed)
        compute_stats(summary)
        for seed in NEW_SEEDS:
            run_caltech_rows_for_seed("Caltech101", "vec_ae", c101_cfg, summary, seed)
        compute_stats(summary)
        for seed in NEW_SEEDS:
            run_cifar10_for_seed(summary, seed)
        compute_stats(summary)
        for seed in NEW_SEEDS:
            run_image_for_seed("CIFAR-100", summary, seed)
        compute_stats(summary)
        for seed in NEW_SEEDS:
            run_image_for_seed("YTF50", summary, seed)
        compute_stats(summary)

    print(f"\nALL_TABLE3_5SEED_SHARD_{args.shard}_DONE! Total elapsed: {(time.time()-t_all)/3600:.2f} hours", flush=True)


if __name__ == "__main__":
    main()
