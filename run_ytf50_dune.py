"""100% Original Full DUNE (EMDUP) on Official 50-Class YTF50 (aligned_images_DB).
Uses the EXACT same ResNet-18 SharedViewEncoder + EvidenceHead + two-stage pipeline
as CIFAR-10 and CIFAR-100 (zero custom hacks, 100% faithful to paper equations).

All metrics strictly rounded to 4 decimal places.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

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
    stage_feature_contrast,
)


def _load_one_img(args):
    path, size = args
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def prepare_ytf50_cache(
    db_dir: str = "/data/data/aligned_images_DB",
    cache_path: str = "/data/data/ytf50_48x48.npz",
    img_size: int = 48,
    num_classes: int = 50,
    max_per_class: int = 1000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build or load cached RGB uint8 tensor for top-50 subjects of aligned_images_DB."""
    if os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=True)
        return d["images"], d["labels"], list(d["subjects"])

    print(f"Scanning {db_dir} for top-{num_classes} subjects...", flush=True)
    subj_files = []
    for subj in sorted(os.listdir(db_dir)):
        sdir = os.path.join(db_dir, subj)
        if not os.path.isdir(sdir):
            continue
        paths = []
        for root, _, files in os.walk(sdir):
            for fn in sorted(files):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    paths.append(os.path.join(root, fn))
        if paths:
            subj_files.append((len(paths), subj, paths))

    subj_files.sort(key=lambda x: (-x[0], x[1]))
    top = subj_files[:num_classes]
    print(
        f"Selected top-{num_classes} subjects: total_raw={sum(x[0] for x in top)}, "
        f"min={top[-1][0]}, max={top[0][0]}",
        flush=True,
    )

    rng = np.random.RandomState(seed)
    all_paths = []
    all_labels = []
    subjects = []
    for cls_idx, (cnt, subj, paths) in enumerate(top):
        subjects.append(subj)
        if max_per_class > 0 and len(paths) > max_per_class:
            # Uniform stride sampling across frames preserves video diversity
            sel_idx = np.linspace(0, len(paths) - 1, max_per_class, dtype=np.int64)
            chosen = [paths[i] for i in sel_idx]
        else:
            chosen = paths
        all_paths.extend(chosen)
        all_labels.extend([cls_idx] * len(chosen))

    print(f"Loading & resizing {len(all_paths)} aligned face images to {img_size}x{img_size}...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        imgs = list(ex.map(_load_one_img, [(p, img_size) for p in all_paths]))
    images_np = np.stack(imgs, axis=0)  # (N, H, W, 3) uint8
    labels_np = np.asarray(all_labels, dtype=np.int64)

    # Deterministic shuffle
    perm = rng.permutation(len(labels_np))
    images_np = images_np[perm]
    labels_np = labels_np[perm]

    np.savez_compressed(cache_path, images=images_np, labels=labels_np, subjects=np.array(subjects, dtype=object))
    print(f"Saved YTF50 cache to {cache_path}: shape={images_np.shape} ({time.time()-t0:.1f}s)", flush=True)
    return images_np, labels_np, subjects


class MultiViewYTF50(Dataset):
    """2-view strong SimCLR/DUNE augmentation dataset on aligned YTF50 faces (identical to CIFAR-10/100 DUNE)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, views: int = 2, eval_mode: bool = False):
        self.images = images
        self.labels = labels
        self.views = views
        self.eval_mode = eval_mode
        H = images.shape[1]
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        self.train_transform = transforms.Compose([
            transforms.RandomResizedCrop(H, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        self.eval_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = Image.fromarray(self.images[idx])
        if self.eval_mode:
            t = self.eval_transform(img)
            vs = [t for _ in range(self.views)]
        else:
            vs = [self.train_transform(img) for _ in range(self.views)]
        return vs, int(self.labels[idx])


def main():
    parser = argparse.ArgumentParser(description="100% Original ResNet-18 DUNE on Official YTF50")
    parser.add_argument("--db_dir", type=str, default="/data/data/aligned_images_DB")
    parser.add_argument("--cache_path", type=str, default="/data/data/ytf50_48x48.npz")
    parser.add_argument("--img_size", type=int, default=48)
    parser.add_argument("--max_per_class", type=int, default=1000)
    parser.add_argument("--stage_a_epochs", type=int, default=120)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--stage_b_epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs/dune_5datasets")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()
    num_classes = 50

    images_np, labels_np, subjects = prepare_ytf50_cache(
        db_dir=args.db_dir,
        cache_path=args.cache_path,
        img_size=args.img_size,
        num_classes=num_classes,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )
    N = len(labels_np)
    print(f"Loaded YTF50: N={N}, K={num_classes}, img_size={args.img_size}x{args.img_size}", flush=True)

    train_base = MultiViewYTF50(images_np, labels_np, views=2, eval_mode=False)
    eval_base = MultiViewYTF50(images_np, labels_np, views=2, eval_mode=True)
    train_ds = IndexedDataset(train_base)
    eval_ds = IndexedDataset(eval_base)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)

    # 100% Original DUNE Architecture (identical to CIFAR-10 / CIFAR-100)
    backbone = ResNet18Backbone().to(device)
    encoders = [SharedViewEncoder(backbone, embed_dim=128).to(device) for _ in range(2)]
    evid_heads = [EvidenceHead(in_dim=backbone.out_dim, num_classes=num_classes).to(device) for _ in range(2)]

    print(f"\n=== [Original Full DUNE | YTF50 ResNet-18] Stage A ({args.stage_a_epochs} epochs, SGD lr=0.3, AMP) ===", flush=True)
    stage_feature_contrast(
        encoders, train_loader, device,
        epochs=args.stage_a_epochs, tau_h=0.2, lr=0.3,
        use_amp=True, optimizer_type="sgd", weight_decay=5e-4, warmup_lr_epochs=10,
    )
    ckpt_path = os.path.join(args.output_dir, "ytf50_stage_a_ckpt.pt")
    torch.save(
        {"backbone": backbone.state_dict(), "projectors": [e.projector.state_dict() for e in encoders]},
        ckpt_path,
    )

    feats_a, labels_true = extract_features(encoders, eval_loader, device)
    fused_a = F.normalize(torch.stack(feats_a, dim=0).mean(dim=0), dim=1)
    concat_a = F.normalize(torch.cat(feats_a, dim=1), dim=1)
    clean_pseudo = kmeans_pseudo_labels(fused_a, num_classes=num_classes)
    clean_protos = build_prototypes(concat_a, clean_pseudo, num_classes=num_classes)
    stage_a_m = evaluate_clustering(labels_true.numpy(), clean_pseudo.numpy())
    print(
        f"[YTF50 Stage A K-Means] ACC={stage_a_m['ACC']:.4f}% NMI={stage_a_m['NMI']:.4f}% ARI={stage_a_m['ARI']:.4f}%",
        flush=True,
    )

    stage_evidence_warmup(
        encoders, evid_heads, train_loader, clean_pseudo, device,
        epochs=args.warmup_epochs, num_classes=num_classes, lr=1e-3,
    )

    _, protos_trained = stage_evidence_and_refinement(
        encoders=encoders,
        evid_heads=evid_heads,
        dataloader=train_loader,
        device=device,
        epochs=args.stage_b_epochs,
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
        lambda4=0.5,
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

    np.save(os.path.join(args.output_dir, "pred_YTF50_dune.npy"), evid_pred)
    elapsed = round(time.time() - t0, 1)
    result = {
        "dataset": "YTF50",
        "source": "Official YouTubeFaces aligned_images_DB (top-50 subjects)",
        "N": int(N),
        "V": 2,
        "K": num_classes,
        "backbone": f"ResNet18Backbone ({args.img_size}x{args.img_size}, 2-view strong augmentation, 100% original DUNE)",
        "seed": args.seed,
        "stage_a_epochs": args.stage_a_epochs,
        "stage_b_epochs": args.stage_b_epochs,
        "elapsed_sec": elapsed,
        "stage_a_kmeans": stage_a_m,
        "evidence_head": evid_m,
        "prototype_head": prot_m,
        "feature_kmeans": km_m,
    }
    with open(os.path.join(args.output_dir, "ytf50_dune_summary.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(
        f"\n[Original Full DUNE | YTF50 ResNet-18] (N={N}, V=2, K=50, {elapsed}s)\n"
        f"  Stage A K-Means : ACC={stage_a_m['ACC']:.4f}%  NMI={stage_a_m['NMI']:.4f}%  ARI={stage_a_m['ARI']:.4f}%\n"
        f"  Evidence Head   : ACC={evid_m['ACC']:.4f}%  NMI={evid_m['NMI']:.4f}%  ARI={evid_m['ARI']:.4f}%\n"
        f"  Prototype Head  : ACC={prot_m['ACC']:.4f}%  NMI={prot_m['NMI']:.4f}%  ARI={prot_m['ARI']:.4f}%\n"
        f"  Feature K-Means : ACC={km_m['ACC']:.4f}%  NMI={km_m['NMI']:.4f}%  ARI={km_m['ARI']:.4f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
