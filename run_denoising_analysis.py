import os
import csv
import json
import copy
import argparse
from typing import List, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from emd_up.datasets import MultiViewCIFAR10
from emd_up.models import ResNet18Backbone, SharedViewEncoder, EvidenceHead
from emd_up.utils import (
    set_seed,
    kmeans_pseudo_labels,
    build_prototypes,
    compute_uncertainty_weights_split,
    evaluate_metrics,
    align_pseudo_labels,
    compute_sample_uncertainties,
    evaluate_uncertainty_error_correlation,
    inject_symmetric_noise,
    plot_pseudo_label_evolution,
    plot_uncertainty_bin_errors,
    plot_uncertainty_roc_pr,
    plot_tsne_4stages,
)
from run_experiment import (
    IndexedDataset,
    stage_feature_contrast,
    extract_features,
    stage_evidence_warmup,
    stage_evidence_and_refinement,
)


def build_shared_models(views: int, embed_dim: int, num_classes: int, device: torch.device):
    """构建共享 ResNet-18 主干 + 各视图独立投影头与独立 EvidenceHead（输入 512 维主干特征 h）。"""
    backbone = ResNet18Backbone().to(device)
    encoders = [SharedViewEncoder(backbone, embed_dim=embed_dim).to(device) for _ in range(views)]
    evid_heads = [EvidenceHead(in_dim=backbone.out_dim, num_classes=num_classes).to(device) for _ in range(views)]
    return backbone, encoders, evid_heads


@torch.no_grad()
def evaluate_pseudo_and_uncertainty(
    encoders: List[nn.Module],
    evid_heads: List[EvidenceHead],
    dataloader: DataLoader,
    device: torch.device,
    min_w: float = 0.1,
    disable_uncertainty: bool = False,
    return_features: bool = False,
) -> Dict[str, Any]:
    """在 eval 模式下遍历整个训练集，返回融合伪标签、错误标记、聚类指标及样本级不确定性/权重。"""
    for m in encoders + evid_heads:
        m.eval()

    all_pseudo = []
    all_labels = []
    all_fused_h = [] if return_features else None
    all_unc = {k: [] for k in ("u_ale", "u_epi", "u_mi", "u_total", "w_ale", "w_epi", "w_sample")}

    for batch in dataloader:
        views = [v.to(device, non_blocking=True) for v in batch[0]]
        labels = batch[1]

        feats_h = [
            enc.forward_features(vi) if isinstance(enc, SharedViewEncoder) else enc(vi)
            for enc, vi in zip(encoders, views)
        ]
        if return_features:
            fused_h = F.normalize(torch.stack(feats_h, dim=0).mean(dim=0), dim=1)
            all_fused_h.append(fused_h.detach().cpu())
        alphas = []
        dists = []
        for h, eh in zip(feats_h, evid_heads):
            alpha = eh(h).float() + 1.0
            alphas.append(alpha)
            dists.append(alpha / alpha.sum(dim=1, keepdim=True))

        unc_dict = compute_sample_uncertainties(alphas, min_w=min_w)
        for k in all_unc:
            all_unc[k].append(unc_dict[k].detach().cpu())

        N = feats_h[0].size(0)
        V = len(encoders)
        if disable_uncertainty:
            w_epi_nv = torch.ones((N, V), device=device)
        else:
            _, w_epi_nv = compute_uncertainty_weights_split(alphas, min_w=min_w)

        d_nv = torch.stack(dists, dim=0).permute(1, 0, 2)  # [N, V, K]
        fused = (d_nv * w_epi_nv.unsqueeze(2)).sum(dim=1) / (w_epi_nv.sum(dim=1, keepdim=True) + 1e-8)
        fused = fused / (fused.sum(dim=1, keepdim=True) + 1e-8)
        pseudo = fused.argmax(dim=1)

        all_pseudo.append(pseudo.detach().cpu())
        all_labels.append(labels.detach().cpu())

    pseudo_all = torch.cat(all_pseudo, dim=0)
    labels_all = torch.cat(all_labels, dim=0)
    unc_np = {k: torch.cat(v, dim=0).numpy() for k, v in all_unc.items()}

    aligned_pred, errors = align_pseudo_labels(pseudo_all, labels_all)
    metrics = evaluate_metrics(pseudo_all, labels_all)
    pseudo_acc = float(1.0 - errors.mean())
    pseudo_err = float(errors.mean())

    correct_mask = errors == 0
    wrong_mask = errors == 1

    def _safe_mean(arr, mask):
        return float(arr[mask].mean()) if mask.sum() > 0 else float("nan")

    weight_stats = {
        "mean_w_ale_correct": _safe_mean(unc_np["w_ale"], correct_mask),
        "mean_w_ale_wrong": _safe_mean(unc_np["w_ale"], wrong_mask),
        "mean_w_epi_correct": _safe_mean(unc_np["w_epi"], correct_mask),
        "mean_w_epi_wrong": _safe_mean(unc_np["w_epi"], wrong_mask),
        "mean_w_sample_correct": _safe_mean(unc_np["w_sample"], correct_mask),
        "mean_w_sample_wrong": _safe_mean(unc_np["w_sample"], wrong_mask),
    }

    out = {
        "pseudo_acc": pseudo_acc,
        "pseudo_err": pseudo_err,
        "nmi": metrics["NMI"],
        "ari": metrics["ARI"],
        "num_active_clusters": int(len(torch.unique(pseudo_all))),
        "errors": errors,
        "aligned_pred": aligned_pred,
        "true_labels": labels_all.numpy(),
        "uncertainties": unc_np,
        "weight_stats": weight_stats,
    }
    if return_features:
        out["features"] = torch.cat(all_fused_h, dim=0)
    return out


@torch.no_grad()
def evaluate_prototype_head(
    encoders: List[nn.Module],
    prototypes: torch.Tensor,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """评估原型分类头（Prototype Assignment）在 512 维特征上的聚类指标。"""
    feats_all, labels_true = extract_features(encoders, dataloader, device)
    feats_concat = F.normalize(torch.cat(feats_all, dim=1), dim=1)
    prot_norm = F.normalize(prototypes.cpu(), dim=1)
    preds = torch.matmul(feats_concat, prot_norm.t()).argmax(dim=1)
    return evaluate_metrics(preds, labels_true)


def main():
    parser = argparse.ArgumentParser(description="DUNE v5 Denoised SupCon + SGD 500-epoch Analysis (CIFAR-10 Train Set)")
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--stage_a_epochs", type=int, default=500, help="Stage A 特征对比学习轮数")
    parser.add_argument("--warmup_lr_epochs", type=int, default=10, help="Stage A SGD 线性学习率预热轮数")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="Stage A KMeans 伪标签预热 EvidenceHead 轮数")
    parser.add_argument("--stage_b_epochs", type=int, default=50, help="Stage B 联合精炼对比轮数")
    parser.add_argument("--refresh_interval", type=int, default=5, help="Stage B 周期性全局 KMeans 伪标签刷新间隔")
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adam"])
    parser.add_argument("--lr_a", type=float, default=0.3, help="Stage A 学习率（SGD 推荐 0.3）")
    parser.add_argument("--lr_b", type=float, default=0.05, help="Stage B 学习率（SGD 推荐 0.05）")
    parser.add_argument("--lr_warmup", type=float, default=1e-3, help="EvidenceHead 预热学习率（Adam）")
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--supcon_gamma", type=float, default=0.5, help="Denoised SupCon 高置信同类正样本权重")
    parser.add_argument("--gate_quantile", type=float, default=0.25, help="高不确定性过滤分位数（0.25表示剔除最不确定的后25%）")
    parser.add_argument("--lambda_bal", type=float, default=1.5, help="簇均衡正则权重")
    parser.add_argument("--lambda_ent", type=float, default=0.0, help="熵最小化权重")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true", help="启用 CUDA 混合精度训练")
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--lambda_hybrid", type=float, default=0.5)
    parser.add_argument("--tau_h", type=float, default=0.2)
    parser.add_argument("--tau_p", type=float, default=0.5)
    parser.add_argument("--lambda1", type=float, default=0.5)
    parser.add_argument("--lambda2", type=float, default=1.0)
    parser.add_argument("--lambda3", type=float, default=0.5)
    parser.add_argument("--lambda4", type=float, default=0.5)
    parser.add_argument("--lam_dirichlet", type=float, default=0.0)
    parser.add_argument("--lam_conc", type=float, default=0.0)
    parser.add_argument("--min_w", type=float, default=0.1)
    parser.add_argument("--denom_sample", type=int, default=128)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--num_bins", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise_rate", type=float, default=0.0, help="向初始聚类伪标签注入的对称随机噪声比例（如 0.3 表示 30% 噪声压力测试）")
    parser.add_argument("--tsne_epochs", type=str, default="0,5,20,50", help="EMDUP 4 阶段 t-SNE 采样轮次（逗号分隔）")
    parser.add_argument("--tsne_points", type=int, default=3000, help="t-SNE 采样点数")
    parser.add_argument("--load_stage_a", type=str, default="", help="可选：加载已保存的 stage_a_ckpt.pt 跳过 Stage A")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default=os.path.join("outputs", "denoising_analysis_v5"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Device: {device}, Output Dir: {args.output_dir}")

    # 1. 加载 CIFAR-10 并构建 Train / Test 划分
    full_train = MultiViewCIFAR10(views=args.views, train=True)
    full_test = MultiViewCIFAR10(views=args.views, train=False)
    full_dataset = torch.utils.data.ConcatDataset([full_train, full_test])

    if args.fast:
        args.batch_size = min(args.batch_size, 64)
        if args.limit == 0:
            args.limit = 256
        args.denom_sample = min(args.denom_sample, 64)

    if args.limit and args.limit > 0:
        idx = torch.randperm(len(full_dataset))[: args.limit]
        full_dataset = Subset(full_dataset, idx)

    total_samples = len(full_dataset)
    if total_samples == 60000:
        train_size, test_size = 50000, 10000
    else:
        train_size = int(total_samples * 5 / 6)
        test_size = total_samples - train_size

    train_base, test_base = torch.utils.data.random_split(full_dataset, [train_size, test_size])
    train_dataset = IndexedDataset(train_base)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=len(train_dataset) >= args.batch_size,
    )
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    print(f"Dataset ready: {len(train_dataset)} train samples (CIFAR-10), {test_size} test samples")

    # 2. 共享 Stage A 预训练（或加载断点）+ K-Means 伪标签 + EvidenceHead 预热
    backbone_init, encoders_init, evid_heads_init = build_shared_models(
        args.views, args.embed_dim, args.num_classes, device
    )

    ckpt_path = os.path.join(args.output_dir, "stage_a_ckpt.pt")
    if args.load_stage_a and os.path.isfile(args.load_stage_a):
        print(f"\n=== [Shared] Loading Stage A checkpoint from {args.load_stage_a} ===")
        ckpt = torch.load(args.load_stage_a, map_location=device)
        backbone_init.load_state_dict(ckpt["backbone"])
        for enc, st in zip(encoders_init, ckpt["projectors"]):
            enc.projector.load_state_dict(st)
    else:
        print(f"\n=== [Shared] Stage A: 特征级对比学习 ({args.optimizer.upper()}, {args.stage_a_epochs} epochs, lr={args.lr_a}) ===")
        stage_feature_contrast(
            encoders_init,
            train_loader,
            device,
            epochs=args.stage_a_epochs,
            tau_h=args.tau_h,
            lr=args.lr_a,
            use_amp=args.amp,
            optimizer_type=args.optimizer,
            weight_decay=args.weight_decay,
            warmup_lr_epochs=args.warmup_lr_epochs,
        )
        torch.save(
            {
                "backbone": backbone_init.state_dict(),
                "projectors": [e.projector.state_dict() for e in encoders_init],
            },
            ckpt_path,
        )
        print(f"Saved Stage A checkpoint to {ckpt_path}")

    print("\n=== [Shared] K-Means 初始伪标签与原型构建 (512d Backbone Features, Train Set) ===")
    feats_all, labels_true = extract_features(encoders_init, train_eval_loader, device)
    fused_feats = F.normalize(torch.stack(feats_all, dim=0).mean(dim=0), dim=1)
    kmeans_pseudo = kmeans_pseudo_labels(fused_feats, num_classes=args.num_classes)
    kmeans_metrics = evaluate_metrics(kmeans_pseudo, labels_true)
    print(f"[Stage A K-Means (512d, clean)] Train Metrics: {kmeans_metrics}")

    if args.noise_rate > 0.0:
        train_pseudo, corrupted_mask = inject_symmetric_noise(
            kmeans_pseudo, num_classes=args.num_classes, noise_rate=args.noise_rate, seed=args.seed
        )
        noisy_init_metrics = evaluate_metrics(train_pseudo, labels_true)
        print(
            f"[Noise Injection rate={args.noise_rate:.0%}] Corrupted {int(corrupted_mask.sum())}/{len(train_pseudo)} samples | "
            f"Noisy Init Metrics: {noisy_init_metrics}"
        )
    else:
        train_pseudo = kmeans_pseudo
        noisy_init_metrics = kmeans_metrics

    aligned_init_pseudo, _ = align_pseudo_labels(train_pseudo, labels_true)

    feats_all_norm = [F.normalize(f, dim=1) for f in feats_all]
    prototypes_init = build_prototypes(torch.cat(feats_all_norm, dim=1), train_pseudo, num_classes=args.num_classes)

    print("\n=== [Shared] Evidence Warmup: 使用初始伪标签预热证据头 ===")
    stage_evidence_warmup(
        encoders_init,
        evid_heads_init,
        train_loader,
        kmeans_pseudo=train_pseudo,
        device=device,
        epochs=args.warmup_epochs,
        num_classes=args.num_classes,
        lr=args.lr_warmup,
    )

    shared_backbone_state = copy.deepcopy(backbone_init.state_dict())
    shared_proj_states = [copy.deepcopy(e.projector.state_dict()) for e in encoders_init]
    shared_eh_states = [copy.deepcopy(eh.state_dict()) for eh in evid_heads_init]
    shared_prototypes = prototypes_init.clone().detach().cpu()
    del backbone_init, encoders_init, evid_heads_init
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def load_shared_branch():
        bb, encs, ehs = build_shared_models(args.views, args.embed_dim, args.num_classes, device)
        bb.load_state_dict(copy.deepcopy(shared_backbone_state))
        for e, st in zip(encs, shared_proj_states):
            e.projector.load_state_dict(copy.deepcopy(st))
        for eh, st in zip(ehs, shared_eh_states):
            eh.load_state_dict(copy.deepcopy(st))
        return bb, encs, ehs

    # 3. 分支 0：Pure Contrastive 基线（仅继续训练标准 InfoNCE，验证 Stage B 是否带来正增益）
    print(f"\n=== Branch 0: Pure Contrastive (InfoNCE only, +{args.stage_b_epochs} epochs, lr={args.lr_b}) ===")
    set_seed(args.seed + 100)
    bb_pure, enc_pure, _ = load_shared_branch()
    stage_feature_contrast(
        enc_pure,
        train_loader,
        device,
        epochs=args.stage_b_epochs,
        tau_h=args.tau_h,
        lr=args.lr_b,
        use_amp=args.amp,
        optimizer_type=args.optimizer,
        weight_decay=args.weight_decay,
        warmup_lr_epochs=0,
    )
    feats_pure, labels_pure = extract_features(enc_pure, train_eval_loader, device)
    fused_pure = F.normalize(torch.stack(feats_pure, dim=0).mean(dim=0), dim=1)
    km_pure_metrics = evaluate_metrics(kmeans_pseudo_labels(fused_pure, num_classes=args.num_classes), labels_pure)
    print(f"[Pure Contrastive] Final Train K-Means (512d) Metrics: {km_pure_metrics}")
    del bb_pure, enc_pure
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tsne_epoch_set = {int(x.strip()) for x in args.tsne_epochs.split(",") if x.strip() != ""}
    emdup_tsne_snapshots = []

    def run_stage_b_branch(disable_uncertainty: bool):
        branch_name = "w/o Uncertainty Denoising (Unweighted SupCon)" if disable_uncertainty else "w/ Uncertainty Denoising (DUNE + Denoised SupCon)"
        print(f"\n=== Stage B Branch: {branch_name} ===")
        set_seed(args.seed + 100)
        bb, encoders, evid_heads = load_shared_branch()

        history = []

        def record_epoch(ep: int, cur_enc, cur_eh):
            need_feat = (not disable_uncertainty) and (ep in tsne_epoch_set)
            res = evaluate_pseudo_and_uncertainty(
                cur_enc,
                cur_eh,
                train_eval_loader,
                device,
                min_w=args.min_w,
                disable_uncertainty=disable_uncertainty,
                return_features=need_feat,
            )
            row = {
                "epoch": ep,
                "pseudo_acc": res["pseudo_acc"],
                "pseudo_err": res["pseudo_err"],
                "nmi": res["nmi"],
                "ari": res["ari"],
                "active_clusters": res["num_active_clusters"],
                **res["weight_stats"],
            }
            history.append(row)
            print(
                f"  -> [Eval Train @ Epoch {ep}] Pseudo-ACC={row['pseudo_acc']*100:.2f}% "
                f"Err={row['pseudo_err']*100:.2f}% NMI={row['nmi']:.4f} ARI={row['ari']:.4f} "
                f"ActiveClusters={row['active_clusters']}/{args.num_classes}"
            )
            if need_feat:
                if ep == 0 and args.noise_rate > 0.0:
                    pred_vis = aligned_init_pseudo
                    title = f"Epoch 0 (30% Noise Init, ACC={noisy_init_metrics['ACC']*100:.1f}%)"
                else:
                    pred_vis = res["aligned_pred"]
                    title = f"Epoch {ep} (DUNE, ACC={row['pseudo_acc']*100:.1f}%)"
                emdup_tsne_snapshots.append({
                    "epoch": ep,
                    "title": title,
                    "features": res["features"],
                    "pred": pred_vis,
                    "true": res["true_labels"],
                })
            return res

        record_epoch(0, encoders, evid_heads)

        _, final_prototypes = stage_evidence_and_refinement(
            encoders,
            evid_heads,
            train_loader,
            device,
            epochs=args.stage_b_epochs,
            num_classes=args.num_classes,
            lambda_hybrid=args.lambda_hybrid,
            tau_p=args.tau_p,
            denom_sample=args.denom_sample,
            lam_dirichlet=args.lam_dirichlet,
            lam_conc=args.lam_conc,
            min_w=args.min_w,
            lambda1=args.lambda1,
            lambda2=args.lambda2,
            lambda3=args.lambda3,
            lambda4=args.lambda4,
            lr=args.lr_b,
            prototypes=shared_prototypes,
            tau_h=args.tau_h,
            kmeans_pseudo=train_pseudo,
            eval_loader=train_eval_loader,
            refresh_interval=args.refresh_interval,
            lambda_bal=args.lambda_bal,
            lambda_ent=args.lambda_ent,
            use_denoised_supcon=True,
            supcon_gamma=args.supcon_gamma,
            gate_quantile=args.gate_quantile,
            optimizer_type=args.optimizer,
            weight_decay=args.weight_decay,
            disable_uncertainty=disable_uncertainty,
            use_amp=args.amp,
            on_epoch_end=record_epoch,
        )

        final_eval = evaluate_pseudo_and_uncertainty(
            encoders, evid_heads, train_eval_loader, device, min_w=args.min_w, disable_uncertainty=disable_uncertainty
        )
        proto_metrics = evaluate_prototype_head(encoders, final_prototypes, train_eval_loader, device)

        feats_fin, labels_fin = extract_features(encoders, train_eval_loader, device)
        fused_fin = F.normalize(torch.stack(feats_fin, dim=0).mean(dim=0), dim=1)
        km_fin = kmeans_pseudo_labels(fused_fin, num_classes=args.num_classes)
        final_kmeans_metrics = evaluate_metrics(km_fin, labels_fin)

        print(
            f"[{branch_name}] Final 3-Head Train Metrics:\n"
            f"  1) EvidenceHead: ACC={final_eval['pseudo_acc']:.4f}, NMI={final_eval['nmi']:.4f}, ARI={final_eval['ari']:.4f}, Active={final_eval['num_active_clusters']}\n"
            f"  2) Prototype:    {proto_metrics}\n"
            f"  3) Feat K-Means: {final_kmeans_metrics}"
        )

        del bb, encoders, evid_heads
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return history, final_eval, proto_metrics, final_kmeans_metrics

    # 4. 运行分支 1（w/o）和分支 2（EMDUP）
    hist_no_unc, _, proto_no_unc, km_metrics_no_unc = run_stage_b_branch(disable_uncertainty=True)
    hist_with_unc, final_eval_emdup, proto_emdup, km_metrics_emdup = run_stage_b_branch(disable_uncertainty=False)

    # 5. 保存实验 1：伪标签质量演化数据与曲线
    csv_path = os.path.join(args.output_dir, "pseudo_label_evolution.csv")
    fieldnames = [
        "epoch",
        "no_unc_acc", "no_unc_err", "no_unc_nmi", "no_unc_ari", "no_unc_active",
        "emdup_acc", "emdup_err", "emdup_nmi", "emdup_ari", "emdup_active",
        "emdup_w_ale_correct", "emdup_w_ale_wrong",
        "emdup_w_epi_correct", "emdup_w_epi_wrong",
        "emdup_w_sample_correct", "emdup_w_sample_wrong",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r_no, r_w in zip(hist_no_unc, hist_with_unc):
            writer.writerow({
                "epoch": r_no["epoch"],
                "no_unc_acc": r_no["pseudo_acc"],
                "no_unc_err": r_no["pseudo_err"],
                "no_unc_nmi": r_no["nmi"],
                "no_unc_ari": r_no["ari"],
                "no_unc_active": r_no["active_clusters"],
                "emdup_acc": r_w["pseudo_acc"],
                "emdup_err": r_w["pseudo_err"],
                "emdup_nmi": r_w["nmi"],
                "emdup_ari": r_w["ari"],
                "emdup_active": r_w["active_clusters"],
                "emdup_w_ale_correct": r_w["mean_w_ale_correct"],
                "emdup_w_ale_wrong": r_w["mean_w_ale_wrong"],
                "emdup_w_epi_correct": r_w["mean_w_epi_correct"],
                "emdup_w_epi_wrong": r_w["mean_w_epi_wrong"],
                "emdup_w_sample_correct": r_w["mean_w_sample_correct"],
                "emdup_w_sample_wrong": r_w["mean_w_sample_wrong"],
            })

    plot_pseudo_label_evolution(
        hist_no_unc,
        hist_with_unc,
        kmeans_acc=kmeans_metrics["ACC"],
        save_path=os.path.join(args.output_dir, "pseudo_label_evolution.png"),
    )

    # 6. 保存实验 2：不确定性与伪标签错误关联（Train Set）
    errors = final_eval_emdup["errors"]
    unc_dict = final_eval_emdup["uncertainties"]
    corr_results = {}
    for key in ("u_ale", "u_epi", "u_mi", "u_total"):
        corr_results[key] = evaluate_uncertainty_error_correlation(
            errors, unc_dict[key], num_bins=args.num_bins
        )

    summary = {
        "config": vars(args),
        "stage_a_kmeans_train": kmeans_metrics,
        "noisy_init_pseudo_train": noisy_init_metrics,
        "branch0_pure_contrastive_kmeans_train": km_pure_metrics,
        "branch1_no_uncertainty_train": {
            "evidence_head": {
                "ACC": hist_no_unc[-1]["pseudo_acc"],
                "ERR": hist_no_unc[-1]["pseudo_err"],
                "NMI": hist_no_unc[-1]["nmi"],
                "ARI": hist_no_unc[-1]["ari"],
                "active_clusters": hist_no_unc[-1]["active_clusters"],
            },
            "prototype_head": proto_no_unc,
            "feature_kmeans": km_metrics_no_unc,
        },
        "branch2_emdup_train": {
            "evidence_head": {
                "ACC": hist_with_unc[-1]["pseudo_acc"],
                "ERR": hist_with_unc[-1]["pseudo_err"],
                "NMI": hist_with_unc[-1]["nmi"],
                "ARI": hist_with_unc[-1]["ari"],
                "active_clusters": hist_with_unc[-1]["active_clusters"],
            },
            "prototype_head": proto_emdup,
            "feature_kmeans": km_metrics_emdup,
        },
        "emdup_weight_comparison_train": final_eval_emdup["weight_stats"],
        "uncertainty_error_correlation_train": corr_results,
    }

    json_path = os.path.join(args.output_dir, "uncertainty_error_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_uncertainty_bin_errors(
        corr_results,
        save_path=os.path.join(args.output_dir, "uncertainty_bin_error.png"),
    )
    plot_uncertainty_roc_pr(
        errors,
        unc_dict,
        save_path=os.path.join(args.output_dir, "uncertainty_roc_pr.png"),
    )
    if emdup_tsne_snapshots:
        print(f"绘制 4 阶段 t-SNE 可视化 ({len(emdup_tsne_snapshots)} stages)...")
        plot_tsne_4stages(
            emdup_tsne_snapshots,
            save_path=os.path.join(args.output_dir, "tsne_4stages_pseudo.png"),
            color_key="pred",
            max_points=args.tsne_points,
            seed=args.seed,
        )
        plot_tsne_4stages(
            emdup_tsne_snapshots,
            save_path=os.path.join(args.output_dir, "tsne_4stages_true.png"),
            color_key="true",
            max_points=args.tsne_points,
            seed=args.seed,
        )

    print("\n================ 实验 2 汇总 (CIFAR-10 Train Set) ================")
    for key, res in corr_results.items():
        bin_str = " -> ".join(f"Q{b['bin']}:{b['error_rate']*100:.1f}%" for b in res["bins"])
        print(
            f"[{key:7s}] AUROC={res['auroc']:.4f} | AUPRC={res['auprc']:.4f} "
            f"(Rand={res['auprc_random_baseline']:.4f}) | Bins: {bin_str}"
        )
    ws = final_eval_emdup["weight_stats"]
    print(
        f"[Weights] w_sample: correct={ws['mean_w_sample_correct']:.4f} vs wrong={ws['mean_w_sample_wrong']:.4f} | "
        f"w_ale: {ws['mean_w_ale_correct']:.4f} vs {ws['mean_w_ale_wrong']:.4f} | "
        f"w_epi: {ws['mean_w_epi_correct']:.4f} vs {ws['mean_w_epi_wrong']:.4f}"
    )
    print(f"所有结果已保存至: {args.output_dir}")


if __name__ == "__main__":
    main()
