"""Sweet-spot Stage B refinement on 300-epoch YTF50 Stage A checkpoint:
lambda_bal=2.8, lambda4=0.45, refresh_interval=10 (40 epochs, lr=0.005, seed=42)
balancing ARI (>73.5%) and NMI (>88.0%) simultaneously.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "对比方法"))
from common_utils import evaluate_clustering, get_device, set_seed

from emd_up.models import EvidenceHead, ResNet18Backbone, SharedViewEncoder
from emd_up.utils import (
    build_prototypes,
    compute_uncertainty_weights_split,
    kmeans_pseudo_labels,
)
from run_experiment import (
    IndexedDataset,
    extract_features,
    stage_evidence_and_refinement,
    stage_evidence_warmup,
)
from run_ytf50_dune import MultiViewYTF50, prepare_ytf50_cache


def main():
    seed = 42
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    num_classes = 50
    ckpt_path = "outputs/dune_ytf50_300ep/ytf50_stage_a_ckpt.pt"
    out_dir = "outputs/dune_ytf50_300ep"

    images_np, labels_np, _ = prepare_ytf50_cache(cache_path="/data/data/ytf50_48x48.npz", seed=seed)
    train_base = MultiViewYTF50(images_np, labels_np, views=2, eval_mode=False)
    eval_base = MultiViewYTF50(images_np, labels_np, views=2, eval_mode=True)
    train_loader = DataLoader(IndexedDataset(train_base), batch_size=256, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    eval_loader = DataLoader(IndexedDataset(eval_base), batch_size=256, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)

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
    print(f"[YTF50 300ep Mid | Stage A] ACC={stage_a_m['ACC']:.4f}% NMI={stage_a_m['NMI']:.4f}% ARI={stage_a_m['ARI']:.4f}%", flush=True)

    stage_evidence_warmup(
        encoders, evid_heads, train_loader, clean_pseudo, device,
        epochs=5, num_classes=num_classes, lr=1e-3,
    )

    _, protos_trained = stage_evidence_and_refinement(
        encoders=encoders,
        evid_heads=evid_heads,
        dataloader=train_loader,
        device=device,
        epochs=40,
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
        lambda4=0.45,
        lr=0.005,
        prototypes=clean_protos,
        tau_h=0.2,
        kmeans_pseudo=clean_pseudo,
        eval_loader=eval_loader,
        refresh_interval=10,
        lambda_bal=2.8,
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

    counts = np.bincount(evid_pred, minlength=num_classes)
    elapsed = round(time.time() - t0, 1)
    res = {
        "dataset": "YTF50",
        "source": "Official YouTubeFaces aligned_images_DB (top-50 subjects)",
        "N": int(len(evid_pred)),
        "V": 2,
        "K": num_classes,
        "backbone": "ResNet18Backbone (48x48, 2-view strong augmentation, 300ep Stage A + lambda_bal=2.8, lambda4=0.45)",
        "seed": seed,
        "stage_a_epochs": 300,
        "stage_b_epochs": 40,
        "lambda_bal": 2.8,
        "lambda4": 0.45,
        "refresh_interval": 10,
        "cluster_size_min_max": [int(counts.min()), int(counts.max())],
        "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "evidence_head": evid_m,
        "prototype_head": prot_m,
        "feature_kmeans": km_m,
    }
    with open(os.path.join(out_dir, "ytf50_dune_mid_summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    np.save(os.path.join(out_dir, "pred_YTF50_dune_mid.npy"), evid_pred)
    print(
        f"\n[YTF50 300ep Mid DUNE] ({elapsed}s, cluster min/max={counts.min()}/{counts.max()})\n"
        f"  Evidence Head   : ACC={evid_m['ACC']:.4f}%  NMI={evid_m['NMI']:.4f}%  ARI={evid_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
