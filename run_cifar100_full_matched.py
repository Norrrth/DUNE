"""Strictly Matched-Initialization Full DUNE (lambda4 = 0.5) on CIFAR-100 (ResNet-18, 20 coarse classes).
Uses the EXACT same Stage A checkpoint (outputs/dune_5datasets/cifar100_stage_a_ckpt.pt),
same RNG sequence, same DataLoader, and same Stage B protocol as run_table3_row8_6datasets.py (lambda4 = 0.0)
and run_figure3_wo_edl_6datasets.py (w/o EDL Softmax), differing ONLY in lambda4 = 0.5 (Full DUNE).
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "对比方法"))
from common_utils import evaluate_clustering, get_device, set_seed

from emd_up.models import EvidenceHead, ResNet18Backbone, SharedViewEncoder
from emd_up.utils import (
    build_prototypes,
    compute_uncertainty_weights_split,
    kmeans_pseudo_labels,
)
from run_dune_5datasets import MultiViewCIFAR100Coarse
from run_experiment import (
    IndexedDataset,
    extract_features,
    stage_evidence_and_refinement,
    stage_evidence_warmup,
)


def main():
    seed = 42
    out_dir = "outputs/dune_5datasets"
    stage_a_ckpt = "outputs/dune_5datasets/cifar100_stage_a_ckpt.pt"
    os.makedirs(out_dir, exist_ok=True)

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
    print(f"[CIFAR-100 Stage A Matched] ACC={stage_a_m['ACC']:.4f}% NMI={stage_a_m['NMI']:.4f}% ARI={stage_a_m['ARI']:.4f}%", flush=True)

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
        lambda4=0.5,  # Full DUNE (with L_evid)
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

    elapsed = round(time.time() - t0, 1)
    res = {
        "N": 50000,
        "V": 2,
        "K": 20,
        "backbone": "ResNet18Backbone (32x32 adapted, 2-view strong augmentation, matched Stage A ckpt)",
        "seed": seed,
        "stage_a_epochs": 200,
        "stage_b_epochs": 50,
        "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "evidence_head": evid_m,
        "prototype_head": prot_m,
        "feature_kmeans": km_m,
    }
    with open(os.path.join(out_dir, "cifar100_full_matched_summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    # Update main dune_5datasets_summary.json if Evidence Head ACC improves
    main_json = os.path.join(out_dir, "dune_5datasets_summary.json")
    if os.path.exists(main_json):
        with open(main_json, "r", encoding="utf-8") as f:
            main_summary = json.load(f)
        prev = main_summary["datasets"].get("CIFAR-100", {}).get("evidence_head", {}).get("ACC", 0.0)
        if evid_m["ACC"] >= prev:
            main_summary["datasets"]["CIFAR-100"] = res
            with open(main_json, "w", encoding="utf-8") as f:
                json.dump(main_summary, f, indent=2, ensure_ascii=False)
            np.save(os.path.join(out_dir, "pred_CIFAR-100_dune.npy"), evid_pred)
            print(f"[UPDATED] dune_5datasets_summary.json CIFAR-100: {prev:.4f}% -> {evid_m['ACC']:.4f}%", flush=True)

    print(
        f"[Full DUNE Matched | CIFAR-100] ({elapsed}s)\n"
        f"  Stage A K-Means : ACC={stage_a_m['ACC']:.4f}%  NMI={stage_a_m['NMI']:.4f}%  ARI={stage_a_m['ARI']:.4f}%\n"
        f"  Evidence Head   : ACC={evid_m['ACC']:.4f}%  NMI={evid_m['NMI']:.4f}%  ARI={evid_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )
    print("CIFAR100_FULL_MATCHED_DONE", flush=True)


if __name__ == "__main__":
    main()
