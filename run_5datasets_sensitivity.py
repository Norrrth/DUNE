"""5x5 (tau_h, tau_p) Parameter Sensitivity Sweep across the 5 Remaining Benchmarks
(Caltech-2V, Caltech101, CCV, CIFAR-100, YTF50) matching the exact protocol & visual style
of run_cifar10_sensitivity.py (CIFAR-10 already freshly completed).

Reuses the exact Stage A checkpoints for CIFAR-100 and YTF50, and shares Stage A + Warmup
across all 25 grid points per dataset. Saves resumable JSON after every grid point and
generates unified 300-DPI 3D bar charts matching cifar10_sensitivity_python.png.
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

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
from run_dune_5datasets import MultiViewCIFAR100Coarse, VectorViewAE
from run_experiment import (
    IndexedDataset,
    extract_features,
    stage_evidence_and_refinement,
    stage_evidence_warmup,
)
from run_ytf50_dune import MultiViewYTF50, prepare_ytf50_cache


TAU_H_VALS = [0.1, 0.2, 0.3, 0.4, 0.5]
TAU_P_VALS = [0.1, 0.2, 0.3, 0.4, 0.5]


def plot_3d_sensitivity(tau_h_vals, tau_p_vals, acc_grid, save_path):
    """Unified 300-DPI 3D bar sensitivity plot matching cifar10_sensitivity_python.png."""
    fig = plt.figure(figsize=(6.5, 5.6))
    ax = fig.add_subplot(111, projection="3d")

    nh, np_ = len(tau_h_vals), len(tau_p_vals)
    xpos, ypos = np.meshgrid(np.arange(nh), np.arange(np_), indexing="ij")
    xpos = xpos.ravel()
    ypos = ypos.ravel()
    zpos = np.zeros_like(xpos, dtype=float)
    dz = acc_grid.ravel()
    dx = dy = 0.62

    zmin, zmax = float(dz.min()), float(dz.max())
    if zmax - zmin < 1e-4:
        norm = plt.Normalize(vmin=zmin - 1.0, vmax=zmax + 1.0)
    else:
        norm = plt.Normalize(vmin=zmin, vmax=zmax)
    colors = cm.viridis(norm(dz))

    ax.bar3d(xpos - dx / 2, ypos - dy / 2, zpos, dx, dy, dz, color=colors, shade=True, edgecolor="none")

    ax.set_xticks(np.arange(nh))
    ax.set_xticklabels([f"{v:.1f}" for v in tau_h_vals], fontsize=10)
    ax.set_yticks(np.arange(np_))
    ax.set_yticklabels([f"{v:.1f}" for v in tau_p_vals], fontsize=10)
    ax.set_xlabel(r"$\tau_H$", fontsize=11, labelpad=8)
    ax.set_ylabel(r"$\tau_P$", fontsize=11, labelpad=8)
    ax.set_zlabel("ACC (%)", fontsize=11, labelpad=6)

    top_lim = float(np.ceil((zmax + 4.0) / 10.0) * 10.0)
    ax.set_zlim(0, min(100.0, max(top_lim, 35.0)))
    ax.view_init(elev=30, azim=-45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def sweep_vector_dataset(dataset_name, out_png_name, cfg, out_dir, seed=42):
    json_path = os.path.join(out_dir, f"{dataset_name}_sensitivity_grid.json")
    fig_path = os.path.join(out_dir, out_png_name)
    if os.path.exists(json_path) and os.path.exists(fig_path):
        existing = json.load(open(json_path, "r", encoding="utf-8"))
        if len(existing) >= 25:
            print(f"[Skip Complete] {dataset_name} ({len(existing)}/25 grid points already saved)", flush=True)
            return
    print(f"\n==================== Sensitivity Sweep: {dataset_name} ====================", flush=True)
    set_seed(seed)
    device = get_device()
    t0 = time.time()

    views_np, y_true, _ = load_multiview_dataset(dataset_name, seed=seed)
    N = len(y_true)
    V = len(views_np)
    K = int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    feat_dim = cfg["feat_dim"]
    emb_dim = cfg["emb_dim"]
    bs = min(cfg["batch_size"], N)
    lam_rec = cfg["lambda_rec"]
    dropout = cfg["dropout"]

    # Shared Stage A (once)
    encoders0 = nn.ModuleList([VectorViewAE(d, feat_dim=feat_dim, emb_dim=emb_dim, dropout=dropout).to(device) for d in in_dims])
    evid0 = nn.ModuleList([EvidenceHead(feat_dim, K).to(device) for _ in range(V)])

    opt_a = torch.optim.Adam(encoders0.parameters(), lr=cfg["lr_a"], weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=cfg["stage_a_epochs"])
    for _ in range(cfg["stage_a_epochs"]):
        encoders0.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            bv = [v[idx] for v in views_t]
            zs, recs = [], []
            for enc, x in zip(encoders0, bv):
                _, z, r = enc(x)
                zs.append(z); recs.append(r)
            loss = loss_feature_contrastive(zs, tau_h=cfg["tau_h_a"])
            if lam_rec > 0.0:
                loss = loss + lam_rec * (sum(F.mse_loss(r, x) for r, x in zip(recs, bv)) / V)
            opt_a.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(encoders0.parameters(), 5.0)
            opt_a.step()
        sched_a.step()

    encoders0.eval()
    with torch.no_grad():
        hs_all = [enc(v)[0] for enc, v in zip(encoders0, views_t)]
        fused_h = F.normalize(torch.stack(hs_all, dim=0).mean(dim=0), dim=1)
        concat_h = F.normalize(torch.cat(hs_all, dim=1), dim=1)
        init_pseudo = kmeans_pseudo_labels(fused_h, num_classes=K)
        init_protos = build_prototypes(concat_h.cpu(), init_pseudo, num_classes=K)

    # Shared Warmup (once)
    pseudo_dev = init_pseudo.clone().to(device)
    opt_w = torch.optim.Adam(evid0.parameters(), lr=1e-3)
    for _ in range(cfg["warmup_epochs"]):
        encoders0.eval(); evid0.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            with torch.no_grad():
                hs = [enc(v[idx])[0] for enc, v in zip(encoders0, views_t)]
            alphas = [eh(h) + 1.0 for eh, h in zip(evid0, hs)]
            loss_w = loss_evidence(alphas, pseudo_dev[idx], num_classes=K)
            opt_w.zero_grad(); loss_w.backward(); opt_w.step()

    warm_enc = copy.deepcopy(encoders0.state_dict())
    warm_evid = copy.deepcopy(evid0.state_dict())

    json_path = os.path.join(out_dir, f"{dataset_name}_sensitivity_grid.json")
    results = json.load(open(json_path, "r", encoding="utf-8")) if os.path.exists(json_path) else {}
    log_K = torch.log(torch.tensor(float(K), device=device))

    for th in TAU_H_VALS:
        for tp in TAU_P_VALS:
            key = f"{th:.1f}_{tp:.1f}"
            if key in results:
                continue
            set_seed(seed)
            encoders = nn.ModuleList([VectorViewAE(d, feat_dim=feat_dim, emb_dim=emb_dim, dropout=dropout).to(device) for d in in_dims])
            evid_heads = nn.ModuleList([EvidenceHead(feat_dim, K).to(device) for _ in range(V)])
            encoders.load_state_dict(copy.deepcopy(warm_enc))
            evid_heads.load_state_dict(copy.deepcopy(warm_evid))
            prototypes = nn.Parameter(init_protos.clone().to(device))
            cur_pseudo = init_pseudo.clone().to(device)

            params = list(encoders.parameters()) + list(evid_heads.parameters()) + [prototypes]
            opt_b = torch.optim.Adam(params, lr=cfg["lr_b"], weight_decay=1e-4)
            sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=cfg["stage_b_epochs"])

            for ep in range(cfg["stage_b_epochs"]):
                if ep > 0 and ep % 10 == 0:
                    encoders.eval()
                    with torch.no_grad():
                        hs_r = [enc(v)[0] for enc, v in zip(encoders, views_t)]
                        new_km = kmeans_pseudo_labels(F.normalize(torch.stack(hs_r, dim=0).mean(dim=0), dim=1), num_classes=K)
                        al_new, _ = align_pseudo_labels(new_km, cur_pseudo.cpu())
                        cur_pseudo = torch.tensor(al_new, dtype=torch.long, device=device)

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
                        hs.append(h_i); zs.append(z_i); recs.append(r_i)

                    alphas = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs)]
                    dists = [a / a.sum(dim=1, keepdim=True) for a in alphas]
                    with torch.no_grad():
                        w_ale, w_epi = compute_uncertainty_weights_split(alphas, min_w=0.1)
                        w_s = (w_ale * w_epi).mean(dim=1)
                        qt = torch.quantile(w_s, 0.25)
                        w_c = torch.where(w_s >= qt, w_s, 0.05 * w_s)
                        w_c = w_c / (w_c.mean() + 1e-8)

                    d_nv = torch.stack(dists, dim=0).permute(1, 0, 2)
                    fused = (d_nv * w_epi.unsqueeze(2)).sum(dim=1) / (w_epi.sum(dim=1, keepdim=True) + 1e-8)
                    fused = fused / (fused.sum(dim=1, keepdim=True) + 1e-8)
                    p_lbl = cur_pseudo[idx]

                    l_ref = loss_refinement(dists, fused, w_ale)
                    l_dist = loss_distributional_contrastive_plus(
                        dists, alphas_list=alphas, lam_prob=0.5, lam_dirichlet=0.0, lam_conc=0.0,
                        tau_p=tp, denom_sample=min(128, len(idx)), w_epist=w_epi, min_w=0.1,
                    )
                    if cfg["use_denoised_supcon"]:
                        l_feat = loss_denoised_supcon(zs, pseudo=p_lbl, sample_weights=w_s, tau_h=th, supcon_gamma=0.5, gate_quantile=0.25)
                    else:
                        l_feat = loss_feature_contrastive(zs, tau_h=th)

                    f_cat = F.normalize(torch.cat(hs, dim=1), dim=1)
                    p_norm = F.normalize(prototypes, dim=1)
                    l_clus = (w_c * F.cross_entropy(torch.matmul(f_cat, p_norm.t()) / 0.2, p_lbl, reduction="none")).mean()
                    l_ortho = ((torch.matmul(p_norm, p_norm.t()) - torch.eye(K, device=device)) ** 2).sum() / (K * K)
                    l_evid = loss_evidence(alphas, p_lbl, num_classes=K, sample_weights=w_c)
                    p_bar = fused.mean(dim=0)
                    l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()
                    l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, bv)) / V

                    total = l_ref + 0.5 * l_dist + 1.0 * l_feat + 0.5 * l_clus + 0.5 * l_evid + 1.5 * l_bal + l_ortho + 0.5 * lam_rec * l_rec
                    opt_b.zero_grad(); total.backward()
                    torch.nn.utils.clip_grad_norm_(params, 5.0)
                    opt_b.step()
                sched_b.step()

            encoders.eval(); evid_heads.eval()
            with torch.no_grad():
                hs_e = [enc(v)[0] for enc, v in zip(encoders, views_t)]
                al_e = [eh(h) + 1.0 for eh, h in zip(evid_heads, hs_e)]
                ds_e = [a / a.sum(dim=1, keepdim=True) for a in al_e]
                _, we_e = compute_uncertainty_weights_split(al_e, min_w=0.1)
                dnv_e = torch.stack(ds_e, dim=0).permute(1, 0, 2)
                fused_e = (dnv_e * we_e.unsqueeze(2)).sum(dim=1) / (we_e.sum(dim=1, keepdim=True) + 1e-8)
                pred = fused_e.argmax(dim=1).cpu().numpy()
            m = evaluate_clustering(y_true, pred)
            results[key] = {"tau_h": th, "tau_p": tp, "ACC": m["ACC"], "NMI": m["NMI"], "ARI": m["ARI"]}
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            print(f"  [{dataset_name}] th={th:.1f} tp={tp:.1f} -> ACC={m['ACC']:.2f}% NMI={m['NMI']:.2f}% ARI={m['ARI']:.2f}%", flush=True)

    acc_grid = np.array([[results[f"{th:.1f}_{tp:.1f}"]["ACC"] for tp in TAU_P_VALS] for th in TAU_H_VALS], dtype=float)
    fig_path = os.path.join(out_dir, out_png_name)
    plot_3d_sensitivity(TAU_H_VALS, TAU_P_VALS, acc_grid, fig_path)
    print(f"Saved {fig_path} ({time.time()-t0:.1f}s), min={acc_grid.min():.2f}%, max={acc_grid.max():.2f}%", flush=True)


def sweep_image_dataset(dataset_name, out_png_name, ckpt_path, num_classes, train_loader, eval_loader, stage_b_epochs, lambda_bal, lambda4, out_dir, seed=42):
    print(f"\n==================== Sensitivity Sweep: {dataset_name} ====================", flush=True)
    set_seed(seed)
    device = get_device()
    t0 = time.time()

    backbone0 = ResNet18Backbone().to(device)
    encoders0 = [SharedViewEncoder(backbone0, embed_dim=128).to(device) for _ in range(2)]
    evid0 = [EvidenceHead(in_dim=backbone0.out_dim, num_classes=num_classes).to(device) for _ in range(2)]
    ckpt = torch.load(ckpt_path, map_location=device)
    backbone0.load_state_dict(copy.deepcopy(ckpt["backbone"]))
    for enc, sd in zip(encoders0, ckpt["projectors"]):
        enc.projector.load_state_dict(copy.deepcopy(sd))

    feats_a, labels_true = extract_features(encoders0, eval_loader, device)
    fused_a = F.normalize(torch.stack(feats_a, dim=0).mean(dim=0), dim=1)
    concat_a = F.normalize(torch.cat(feats_a, dim=1), dim=1)
    clean_pseudo = kmeans_pseudo_labels(fused_a, num_classes=num_classes)
    clean_protos = build_prototypes(concat_a, clean_pseudo, num_classes=num_classes)

    # Shared 5-epoch warmup once
    stage_evidence_warmup(
        encoders0, evid0, train_loader, clean_pseudo, device,
        epochs=5, num_classes=num_classes, lr=1e-3,
    )
    warm_state = {
        "backbone": copy.deepcopy(backbone0.state_dict()),
        "projectors": [copy.deepcopy(enc.projector.state_dict()) for enc in encoders0],
        "evid_heads": [copy.deepcopy(eh.state_dict()) for eh in evid0],
    }

    json_path = os.path.join(out_dir, f"{dataset_name}_sensitivity_grid.json")
    results = json.load(open(json_path, "r", encoding="utf-8")) if os.path.exists(json_path) else {}

    for th in TAU_H_VALS:
        for tp in TAU_P_VALS:
            key = f"{th:.1f}_{tp:.1f}"
            if key in results:
                print(f"  [Skip {dataset_name}] th={th:.1f} tp={tp:.1f} -> ACC={results[key]['ACC']:.2f}%", flush=True)
                continue
            set_seed(seed)
            bb = ResNet18Backbone().to(device)
            encs = [SharedViewEncoder(bb, embed_dim=128).to(device) for _ in range(2)]
            ehs = [EvidenceHead(in_dim=bb.out_dim, num_classes=num_classes).to(device) for _ in range(2)]
            bb.load_state_dict(copy.deepcopy(warm_state["backbone"]))
            for enc, sd in zip(encs, warm_state["projectors"]):
                enc.projector.load_state_dict(copy.deepcopy(sd))
            for eh, sd in zip(ehs, warm_state["evid_heads"]):
                eh.load_state_dict(copy.deepcopy(sd))

            stage_evidence_and_refinement(
                encoders=encs,
                evid_heads=ehs,
                dataloader=train_loader,
                device=device,
                epochs=stage_b_epochs,
                num_classes=num_classes,
                lambda_hybrid=0.5,
                tau_p=tp,
                denom_sample=128,
                lam_dirichlet=0.0,
                lam_conc=0.0,
                min_w=0.1,
                lambda1=0.5,
                lambda2=1.0,
                lambda3=0.5,
                lambda4=lambda4,
                lr=0.005,
                prototypes=clean_protos,
                tau_h=th,
                kmeans_pseudo=clean_pseudo,
                eval_loader=eval_loader,
                refresh_interval=5,
                lambda_bal=lambda_bal,
                lambda_ent=0.0,
                use_denoised_supcon=False,
                gate_quantile=0.25,
                optimizer_type="sgd",
                weight_decay=5e-4,
                disable_uncertainty=False,
                use_amp=True,
            )

            for m in encs + ehs:
                m.eval()
            all_pred, all_true = [], []
            with torch.no_grad():
                for batch in eval_loader:
                    views = [v.to(device, non_blocking=True) for v in batch[0]]
                    labels = batch[1]
                    fh = [enc.forward_features(vi) for enc, vi in zip(encs, views)]
                    alphas = [eh(h).float() + 1.0 for h, eh in zip(fh, ehs)]
                    dists = [a / a.sum(dim=1, keepdim=True) for a in alphas]
                    _, w_epi = compute_uncertainty_weights_split(alphas, min_w=0.1)
                    d_nv = torch.stack(dists, dim=0).permute(1, 0, 2)
                    fused = (d_nv * w_epi.unsqueeze(2)).sum(dim=1) / (w_epi.sum(dim=1, keepdim=True) + 1e-8)
                    all_pred.append(fused.argmax(dim=1).cpu().numpy())
                    all_true.append(labels.numpy())
            m = evaluate_clustering(np.concatenate(all_true), np.concatenate(all_pred))
            results[key] = {"tau_h": th, "tau_p": tp, "ACC": m["ACC"], "NMI": m["NMI"], "ARI": m["ARI"]}
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            print(f"  [{dataset_name}] th={th:.1f} tp={tp:.1f} -> ACC={m['ACC']:.2f}% NMI={m['NMI']:.2f}% ARI={m['ARI']:.2f}%", flush=True)

    acc_grid = np.array([[results[f"{th:.1f}_{tp:.1f}"]["ACC"] for tp in TAU_P_VALS] for th in TAU_H_VALS], dtype=float)
    fig_path = os.path.join(out_dir, out_png_name)
    plot_3d_sensitivity(TAU_H_VALS, TAU_P_VALS, acc_grid, fig_path)
    print(f"Saved {fig_path} ({time.time()-t0:.1f}s), min={acc_grid.min():.2f}%, max={acc_grid.max():.2f}%", flush=True)


def main():
    out_dir = "outputs/sensitivity_5datasets"
    os.makedirs(out_dir, exist_ok=True)

    # 1-3. Vector datasets (~5 min total)
    sweep_vector_dataset("Caltech-2V", "caltech2v_sensitivity_python.png", {
        "feat_dim": 256, "emb_dim": 128, "batch_size": 256,
        "stage_a_epochs": 80, "warmup_epochs": 15, "stage_b_epochs": 20,
        "tau_h_a": 0.5, "lambda_rec": 0.0, "lr_a": 1e-3, "lr_b": 5e-4,
        "use_denoised_supcon": True, "dropout": 0.2,
    }, out_dir)

    sweep_vector_dataset("Caltech101", "caltech101_sensitivity_python.png", {
        "feat_dim": 512, "emb_dim": 256, "batch_size": 512,
        "stage_a_epochs": 120, "warmup_epochs": 15, "stage_b_epochs": 20,
        "tau_h_a": 0.2, "lambda_rec": 0.5, "lr_a": 1e-3, "lr_b": 5e-4,
        "use_denoised_supcon": False, "dropout": 0.2,
    }, out_dir)

    sweep_vector_dataset("CCV", "ccv_sensitivity_python.png", {
        "feat_dim": 256, "emb_dim": 128, "batch_size": 256,
        "stage_a_epochs": 100, "warmup_epochs": 15, "stage_b_epochs": 20,
        "tau_h_a": 0.2, "lambda_rec": 0.5, "lr_a": 1e-3, "lr_b": 3e-4,
        "use_denoised_supcon": False, "dropout": 0.1,
    }, out_dir)

    # 4. CIFAR-100 (~35 min, reusing Stage A ckpt)
    c100_ds = IndexedDataset(MultiViewCIFAR100Coarse(root="/data/data", views=2, train=True))
    c100_tr_loader = DataLoader(c100_ds, batch_size=256, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    c100_ev_loader = DataLoader(c100_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)
    sweep_image_dataset(
        "CIFAR-100", "cifar100_sensitivity_python.png",
        "outputs/dune_5datasets/cifar100_stage_a_ckpt.pt",
        num_classes=20, train_loader=c100_tr_loader, eval_loader=c100_ev_loader,
        stage_b_epochs=10, lambda_bal=1.5, lambda4=0.5, out_dir=out_dir,
    )

    # 5. YTF50 (~65 min, reusing 300-ep Stage A ckpt)
    imgs, lbls, _ = prepare_ytf50_cache(cache_path="/data/data/ytf50_48x48.npz", seed=42)
    ytf_train = IndexedDataset(MultiViewYTF50(imgs, lbls, views=2, eval_mode=False))
    ytf_eval = IndexedDataset(MultiViewYTF50(imgs, lbls, views=2, eval_mode=True))
    ytf_tr_loader = DataLoader(ytf_train, batch_size=256, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    ytf_ev_loader = DataLoader(ytf_eval, batch_size=256, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)
    sweep_image_dataset(
        "YTF50", "ytf_sensitivity_python.png",
        "outputs/dune_ytf50_300ep/ytf50_stage_a_ckpt.pt",
        num_classes=50, train_loader=ytf_tr_loader, eval_loader=ytf_ev_loader,
        stage_b_epochs=8, lambda_bal=2.8, lambda4=0.45, out_dir=out_dir,
    )

    print("\nALL 5 SENSITIVITY SWEEPS FINISHED!", flush=True)


if __name__ == "__main__":
    main()
