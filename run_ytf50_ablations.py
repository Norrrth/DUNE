"""Run matched YTF50 Stage B ablations from the exact same ytf50_stage_a_ckpt.pt:
  1. Table 3 Row (8): Full Loss w/o L_evid (lambda4 = 0.0, 40 epochs)
  2. Figure 3 w/o EDL (SoftmaxHead, CE warmup, w_ale=w_epis=1, no L_evid, 40 epochs)

All metrics strictly rounded to 4 decimal places.
"""
import argparse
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "对比方法"))
from common_utils import evaluate_clustering, get_device, set_seed

from emd_up.losses import loss_feature_contrastive, loss_refinement
from emd_up.models import EvidenceHead, ResNet18Backbone, SharedViewEncoder
from emd_up.utils import (
    align_pseudo_labels,
    build_prototypes,
    compute_uncertainty_weights_split,
    kmeans_pseudo_labels,
)
from run_experiment import (
    IndexedDataset,
    _build_optimizer_and_scheduler,
    _encode_pair,
    _unique_params,
    extract_features,
    stage_evidence_and_refinement,
    stage_evidence_warmup,
)
from run_figure3_wo_edl_6datasets import SoftmaxHead, loss_dist_softmax_vec
from run_ytf50_dune import MultiViewYTF50, prepare_ytf50_cache


def run_ytf50_row8(train_loader, eval_loader, ckpt_path, out_dir, num_classes=50, stage_b_epochs=40, seed=42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()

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
    clean_pseudo = kmeans_pseudo_labels(fused_a, num_classes=num_classes)
    clean_protos = build_prototypes(concat_a, clean_pseudo, num_classes=num_classes)
    stage_a_m = evaluate_clustering(labels_true.numpy(), clean_pseudo.numpy())
    print(
        f"[YTF50 Row8 | Stage A] ACC={stage_a_m['ACC']:.4f}% NMI={stage_a_m['NMI']:.4f}% ARI={stage_a_m['ARI']:.4f}%",
        flush=True,
    )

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
        lambda4=0.0,  # <--- Table 3 Row (8): w/o L_evid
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
    evid_m = evaluate_clustering(np.concatenate(all_true), evid_pred)

    feats_end, labels_end = extract_features(encoders, eval_loader, device)
    f_cat = F.normalize(torch.cat(feats_end, dim=1), dim=1)
    prot_pred = torch.matmul(f_cat, F.normalize(protos_trained, dim=1).t()).argmax(dim=1).numpy()
    prot_m = evaluate_clustering(labels_end.numpy(), prot_pred)
    km_pred = kmeans_pseudo_labels(
        F.normalize(torch.stack(feats_end, dim=0).mean(dim=0), dim=1), num_classes=num_classes
    ).numpy()
    km_m = evaluate_clustering(labels_end.numpy(), km_pred)

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "pred_YTF50_row8.npy"), evid_pred)
    elapsed = round(time.time() - t0, 1)
    res = {
        "dataset": "YTF50",
        "variant": "Table 3 Row (8): Full Loss w/o L_evid (lambda4=0)",
        "N": int(len(evid_pred)),
        "V": 2,
        "K": num_classes,
        "seed": seed,
        "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "evidence_head": evid_m,
        "prototype_head": prot_m,
        "feature_kmeans": km_m,
    }
    with open(os.path.join(out_dir, "ytf50_row8_summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(
        f"\n[Table3 Row8 w/o L_evid | YTF50] ({elapsed}s)\n"
        f"  Evidence Head   : ACC={evid_m['ACC']:.4f}%  NMI={evid_m['NMI']:.4f}%  ARI={evid_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )
    return res


def run_ytf50_wo_edl(train_loader, eval_loader, ckpt_path, out_dir, num_classes=50, stage_b_epochs=40, seed=42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()

    backbone = ResNet18Backbone().to(device)
    encoders = [SharedViewEncoder(backbone, embed_dim=128).to(device) for _ in range(2)]
    softmax_heads = [SoftmaxHead(in_dim=backbone.out_dim, num_classes=num_classes).to(device) for _ in range(2)]

    ckpt = torch.load(ckpt_path, map_location=device)
    backbone.load_state_dict(copy.deepcopy(ckpt["backbone"]))
    for enc, sd in zip(encoders, ckpt["projectors"]):
        enc.projector.load_state_dict(copy.deepcopy(sd))

    feats_a, labels_true = extract_features(encoders, eval_loader, device)
    fused_a = F.normalize(torch.stack(feats_a, dim=0).mean(dim=0), dim=1)
    concat_a = F.normalize(torch.cat(feats_a, dim=1), dim=1)
    clean_pseudo = kmeans_pseudo_labels(fused_a, num_classes=num_classes)
    clean_protos = build_prototypes(concat_a, clean_pseudo, num_classes=num_classes)
    stage_a_m = evaluate_clustering(labels_true.numpy(), clean_pseudo.numpy())
    print(
        f"[YTF50 w/o EDL | Stage A] ACC={stage_a_m['ACC']:.4f}% NMI={stage_a_m['NMI']:.4f}% ARI={stage_a_m['ARI']:.4f}%",
        flush=True,
    )

    # 5-epoch standard CE warmup for Softmax heads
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
        print(f"[YTF50 Softmax Warmup] Epoch {ep+1}/5 CE={tot/len(train_loader):.4f}", flush=True)

    # Stage B (40 epochs, SGD lr=0.005, AMP, w=1, no L_evid)
    prototypes = nn.Parameter(clean_protos.clone().detach().to(device))
    current_pseudo = clean_pseudo.clone().detach().to(device)
    params = _unique_params(encoders + softmax_heads, extra_params=[prototypes])
    optimizer, scheduler = _build_optimizer_and_scheduler(
        params, lr=0.005, epochs=stage_b_epochs, optimizer_type="sgd", weight_decay=5e-4, warmup_lr_epochs=0
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    log_K = torch.log(torch.tensor(float(num_classes), device=device))

    for epoch in range(stage_b_epochs):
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
        if (epoch + 1) <= 3 or (epoch + 1) % 10 == 0:
            nb = len(train_loader)
            print(
                f"[YTF50 w/o EDL (Softmax)] Epoch {epoch+1}/{stage_b_epochs} "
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
    km_pred = kmeans_pseudo_labels(
        F.normalize(torch.stack(feats_end, dim=0).mean(dim=0), dim=1), num_classes=num_classes
    ).numpy()
    km_m = evaluate_clustering(labels_end.numpy(), km_pred)

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "pred_YTF50_wo_edl.npy"), sm_pred)
    elapsed = round(time.time() - t0, 1)
    res = {
        "dataset": "YTF50",
        "variant": "Figure 3: w/o EDL (SoftmaxHead, w=1, no L_evid)",
        "N": int(len(sm_pred)),
        "V": 2,
        "K": num_classes,
        "seed": seed,
        "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "softmax_head": sm_m,
        "prototype_head": prot_m,
        "feature_kmeans": km_m,
    }
    with open(os.path.join(out_dir, "ytf50_wo_edl_summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(
        f"\n[Figure3 w/o EDL (Softmax) | YTF50] ({elapsed}s)\n"
        f"  Softmax Head    : ACC={sm_m['ACC']:.4f}%  NMI={sm_m['NMI']:.4f}%  ARI={sm_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_path", type=str, default="/data/data/ytf50_48x48.npz")
    parser.add_argument("--ckpt_path", type=str, default="outputs/dune_5datasets/ytf50_stage_a_ckpt.pt")
    parser.add_argument("--stage_b_epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    images_np, labels_np, _ = prepare_ytf50_cache(cache_path=args.cache_path, seed=args.seed)
    train_base = MultiViewYTF50(images_np, labels_np, views=2, eval_mode=False)
    eval_base = MultiViewYTF50(images_np, labels_np, views=2, eval_mode=True)
    train_loader = DataLoader(IndexedDataset(train_base), batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    eval_loader = DataLoader(IndexedDataset(eval_base), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)

    run_ytf50_row8(train_loader, eval_loader, args.ckpt_path, "outputs/table3_row8", num_classes=50, stage_b_epochs=args.stage_b_epochs, seed=args.seed)
    run_ytf50_wo_edl(train_loader, eval_loader, args.ckpt_path, "outputs/figure3_wo_edl", num_classes=50, stage_b_epochs=args.stage_b_epochs, seed=args.seed)


if __name__ == "__main__":
    main()
