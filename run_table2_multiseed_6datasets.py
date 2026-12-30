"""Table 2 Multi-Seed Evaluation (5 seeds: 42, 43, 44, 45, 46) across ALL 6 Datasets.
  - Vector datasets (Caltech-2V, CCV, Caltech101): full end-to-end Stage A + Warmup + Stage B per seed.
  - Image datasets (CIFAR-10, CIFAR-100, YTF50): shared Stage A checkpoint + seed-specific K-Means init,
    Warmup, and Stage B refinement per seed.
Automatically computes mean +/- std (ddof=1) for Evidence Head, Prototype Head, Feature K-Means, and Stage A K-Means.
Resumable: saves JSON after every single (dataset, seed) run.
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

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "对比方法"))

from common_utils import evaluate_clustering, get_device, load_multiview_dataset, set_seed
from emd_up.datasets import MultiViewCIFAR10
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
from run_ccv_v5 import ScaledEvidenceHead, loss_margin_contrastive, run_ccv_v5
from emd_up.components import MultiViewCIFAR100Coarse, VectorViewAE
from run_experiment import (
    IndexedDataset,
    extract_features,
    stage_evidence_and_refinement,
    stage_evidence_warmup,
)
from run_ytf50_dune import MultiViewYTF50, prepare_ytf50_cache


def save_json(path: str, data: Dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def compute_stats(per_seed: Dict[str, Dict]) -> Dict:
    seeds = sorted(per_seed.keys(), key=lambda x: int(x))
    stats = {"num_seeds": len(seeds), "seeds": [int(s) for s in seeds]}
    for head in ("stage_a_kmeans", "evidence_head", "prototype_head", "feature_kmeans"):
        if not all(head in per_seed[s] for s in seeds):
            continue
        stats[head] = {}
        for m in ("ACC", "NMI", "ARI"):
            vals = np.array([float(per_seed[s][head][m]) for s in seeds], dtype=float)
            mean_v = float(vals.mean())
            std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            stats[head][m] = {
                "mean": round(mean_v, 4),
                "std": round(std_v, 4),
                "str": f"{mean_v:.2f} ± {std_v:.2f}",
            }
    return stats


def run_vector_full_dune(dataset_name: str, cfg: Dict, seed: int) -> Dict:
    set_seed(seed)
    device = get_device()
    t0 = time.time()

    views_np, y_true, _ = load_multiview_dataset(dataset_name, seed=seed)
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    feat_dim, emb_dim = cfg["feat_dim"], cfg["emb_dim"]
    bs = min(cfg["batch_size"], N)
    tau_h, tau_p, lam_rec = cfg["tau_h"], cfg["tau_p"], cfg["lambda_rec"]
    lr_a, lr_b = cfg["lr_a"], cfg["lr_b"]
    use_dsupcon, refresh_interval, dropout = cfg["use_denoised_supcon"], cfg["refresh_interval"], cfg["dropout"]

    encoders = nn.ModuleList([VectorViewAE(d, feat_dim=feat_dim, emb_dim=emb_dim, dropout=dropout).to(device) for d in in_dims])
    evid_heads = nn.ModuleList([EvidenceHead(feat_dim, K).to(device) for _ in range(V)])

    # Stage A
    opt_a = torch.optim.Adam(encoders.parameters(), lr=lr_a, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=cfg["stage_a_epochs"])
    for _ in range(cfg["stage_a_epochs"]):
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

    # Warmup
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
    log_K = torch.log(torch.tensor(float(K), device=device))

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
            l_evid = loss_evidence(alphas, p_lbl, K, sample_weights=w_sample_norm)
            l_ortho = ((torch.matmul(p_norm, p_norm.t()) - torch.eye(K, device=device)) ** 2).sum() / (K * K)
            p_bar = fused.mean(dim=0)
            l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, batch_v)) / V

            total = (
                l_ref + 0.5 * l_dist + 1.0 * l_feat + 0.5 * l_clus
                + 0.5 * l_evid + 1.5 * l_bal + l_ortho + 0.5 * lam_rec * l_rec
            )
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

    return {
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "stage_a_kmeans": stage_a_m,
        "evidence_head": evid_m,
        "prototype_head": prot_m,
        "feature_kmeans": km_m,
    }


def run_ccv_full_dune(seed: int) -> Dict:
    cfg = {
        "hidden_dim": 512, "feat_dim": 256, "batch_size": 256,
        "stage_a_epochs": 100, "stage_b_epochs": 30,
        "tau_h": 0.1, "margin": 0.001, "lambda_rec": 0.5,
        "km_weight": 0.5, "lr_a": 1e-3, "lr_b": 1e-4,
    }
    res, _ = run_ccv_v5(f"ccv_v5_seed{seed}", cfg, seed=seed)
    return {
        "seed": seed,
        "elapsed_sec": res["elapsed_sec"],
        "stage_a_kmeans": res["stage_a_kmeans"],
        "evidence_head": res["evidence_head"],
        "prototype_head": res["prototype_head"],
        "feature_kmeans": res["feature_kmeans"],
    }


def run_image_full_dune(dataset_name: str, seed: int) -> Dict:
    set_seed(seed)
    device = get_device()
    t0 = time.time()

    if dataset_name == "CIFAR-10":
        num_classes = 10
        ckpt_path = "outputs/denoising_analysis_v5/stage_a_ckpt.pt"
        # Keep the exact 50k/10k split from seed=42 so Stage A ckpt matches train set,
        # then reset RNG to `seed` for K-Means, warmup, and Stage B
        set_seed(42)
        full_train = MultiViewCIFAR10(views=2, train=True)
        full_test = MultiViewCIFAR10(views=2, train=False)
        full_dataset = torch.utils.data.ConcatDataset([full_train, full_test])
        train_base, _ = torch.utils.data.random_split(full_dataset, [50000, 10000])
        set_seed(seed)
        train_ds = IndexedDataset(train_base)
        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        eval_loader = DataLoader(train_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)
        stage_b_epochs, refresh_interval, lambda_bal, lam4 = 50, 5, 1.5, 0.5
    elif dataset_name == "CIFAR-100":
        num_classes = 20
        ckpt_path = "outputs/dune_5datasets/cifar100_stage_a_ckpt.pt"
        train_base = MultiViewCIFAR100Coarse(root="data", views=2, train=True)
        train_ds = IndexedDataset(train_base)
        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        eval_loader = DataLoader(train_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)
        stage_b_epochs, refresh_interval, lambda_bal, lam4 = 50, 5, 1.5, 0.5
    elif dataset_name == "YTF50":
        num_classes = 50
        ckpt_path = "outputs/dune_ytf50_300ep/ytf50_stage_a_ckpt.pt"
        images_np, labels_np, _ = prepare_ytf50_cache(cache_path="/data/data/ytf50_48x48.npz", seed=42)
        train_base = MultiViewYTF50(images_np, labels_np, views=2, eval_mode=False)
        eval_base = MultiViewYTF50(images_np, labels_np, views=2, eval_mode=True)
        train_loader = DataLoader(IndexedDataset(train_base), batch_size=256, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        eval_loader = DataLoader(IndexedDataset(eval_base), batch_size=256, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)
        stage_b_epochs, refresh_interval, lambda_bal, lam4 = 40, 10, 2.8, 0.45
    else:
        raise ValueError(dataset_name)

    backbone = ResNet18Backbone().to(device)
    encoders = [SharedViewEncoder(backbone, embed_dim=128).to(device) for _ in range(2)]
    evid_heads = [EvidenceHead(in_dim=backbone.out_dim, num_classes=num_classes).to(device) for _ in range(2)]

    ckpt = torch.load(ckpt_path, map_location=device)
    backbone.load_state_dict(copy.deepcopy(ckpt["backbone"]))
    for enc, sd in zip(encoders, ckpt["projectors"]):
        enc.projector.load_state_dict(copy.deepcopy(sd))

    feats_a, labels_true = extract_features(encoders, eval_loader, device)
    fused_a = F.normalize(torch.stack(feats_a, dim=0).mean(dim=0), dim=1)
    concat_a = F.normalize(torch.cat(feats_a, dim=1), dim=1)
    km_init = KMeans(n_clusters=num_classes, n_init=20, random_state=seed)
    clean_pseudo = torch.tensor(km_init.fit_predict(fused_a.cpu().numpy()), dtype=torch.long)
    clean_protos = build_prototypes(concat_a, clean_pseudo, num_classes=num_classes)
    stage_a_m = evaluate_clustering(labels_true.numpy(), clean_pseudo.numpy())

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
        lambda1=0.5,
        lambda2=1.0,
        lambda3=0.5,
        lambda4=lam4,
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
    km_pred = KMeans(n_clusters=num_classes, n_init=20, random_state=seed).fit_predict(
        F.normalize(torch.stack(feats_end, dim=0).mean(dim=0), dim=1).cpu().numpy()
    )
    km_m = evaluate_clustering(labels_end.numpy(), km_pred)

    del backbone, encoders, evid_heads
    torch.cuda.empty_cache()

    return {
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "stage_a_kmeans": stage_a_m,
        "evidence_head": evid_m,
        "prototype_head": prot_m,
        "feature_kmeans": km_m,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="outputs/table2_multiseed")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    out_json = os.path.join(args.output_dir, "table2_multiseed_summary.json")
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {
            "experiment": "Table 2 Multi-Seed Full DUNE (mean +/- std across 5 seeds)",
            "seeds": seeds,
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

    # Fast vector datasets first, then large image datasets
    ds_order = ["Caltech-2V", "CCV", "Caltech101", "CIFAR-10", "CIFAR-100", "YTF50"]
    for ds_name in ds_order:
        ds_entry = summary["datasets"].setdefault(ds_name, {"per_seed": {}, "stats": {}})
        for seed in seeds:
            sk = str(seed)
            if sk in ds_entry["per_seed"]:
                print(f"[SKIP] {ds_name} seed={seed}", flush=True)
                continue
            print(f"\n>>> [Table 2 Multi-Seed] Running {ds_name} (seed={seed}) <<<", flush=True)
            if ds_name in vector_cfgs:
                res = run_vector_full_dune(ds_name, vector_cfgs[ds_name], seed=seed)
            elif ds_name == "CCV":
                res = run_ccv_full_dune(seed=seed)
            else:
                res = run_image_full_dune(ds_name, seed=seed)
            ds_entry["per_seed"][sk] = res
            ds_entry["stats"] = compute_stats(ds_entry["per_seed"])
            save_json(out_json, summary)
            ev = res["evidence_head"]
            sa = res["stage_a_kmeans"]
            print(
                f"  [{ds_name:10s} | seed={seed}] ({res['elapsed_sec']:6.1f}s) "
                f"StageA={sa['ACC']:.2f}% | Evid: ACC={ev['ACC']:.4f}% NMI={ev['NMI']:.4f}% ARI={ev['ARI']:.4f}%",
                flush=True,
            )
        st = ds_entry["stats"].get("evidence_head", {})
        if st:
            print(
                f"=== [{ds_name} 5-Seed Summary] ACC: {st['ACC']['str']} | NMI: {st['NMI']['str']} | ARI: {st['ARI']['str']} ===",
                flush=True,
            )

    print("ALL_TABLE2_MULTISEED_DONE", flush=True)


if __name__ == "__main__":
    main()
