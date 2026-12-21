import os
import math
import argparse
from typing import List, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset

from emd_up.datasets import MultiViewMNIST, MultiViewCIFAR10
from emd_up.models import ViewEncoder, SharedViewEncoder, ResNet18Backbone, EvidenceHead
from emd_up.losses import (
    loss_feature_contrastive,
    loss_denoised_supcon,
    loss_distributional_contrastive_plus,
    loss_refinement,
    loss_evidence,
)
from emd_up.utils import (
    set_seed,
    kmeans_pseudo_labels,
    build_prototypes,
    compute_uncertainty_weights_split,
    align_pseudo_labels,
    evaluate_metrics,
    plot_tsne,
    plot_losses,
)


def _unique_params(modules: List[nn.Module], extra_params: Optional[List[nn.Parameter]] = None) -> List[nn.Parameter]:
    """去重共享骨干的参数，防止同一参数被多次加入优化器。"""
    seen = set()
    params = []
    for m in modules:
        for p in m.parameters():
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                params.append(p)
    if extra_params:
        for p in extra_params:
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                params.append(p)
    return params


def _build_optimizer_and_scheduler(
    params: List[nn.Parameter],
    lr: float,
    epochs: int,
    optimizer_type: str = "adam",
    weight_decay: float = 5e-4,
    warmup_lr_epochs: int = 0,
):
    if optimizer_type.lower() == "sgd":
        optimizer = optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(params, lr=lr)

    total_ep = max(1, epochs)
    warm_ep = min(max(0, warmup_lr_epochs), max(0, total_ep - 1))

    def lr_lambda(ep: int) -> float:
        if warm_ep > 0 and ep < warm_ep:
            return float(ep + 1) / float(warm_ep)
        progress = float(ep - warm_ep) / float(max(1, total_ep - warm_ep))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def _encode_pair(enc: nn.Module, x: torch.Tensor):
    """返回 (h, z)：SharedViewEncoder 返回 (512维主干特征 h, 128维投影特征 z)；旧 ViewEncoder 返回 (z, z)。"""
    if isinstance(enc, SharedViewEncoder):
        return enc(x, return_feat=True)
    z = enc(x)
    return z, z


class IndexedDataset(Dataset):
    """包装数据集以返回样本在当前子集中的索引 idx，便于将 Stage A 聚类伪标签精确对应到每个样本。"""

    def __init__(self, base_dataset: Dataset):
        self.base_dataset = base_dataset

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        views, label = self.base_dataset[idx]
        return views, label, idx


def stage_feature_contrast(
    encoders: List[nn.Module],
    dataloader: DataLoader,
    device: torch.device,
    epochs: int,
    tau_h: float,
    lr: float,
    use_amp: bool = False,
    optimizer_type: str = "adam",
    weight_decay: float = 5e-4,
    warmup_lr_epochs: int = 0,
):
    params = _unique_params(encoders)
    optimizer, scheduler = _build_optimizer_and_scheduler(
        params,
        lr=lr,
        epochs=epochs,
        optimizer_type=optimizer_type,
        weight_decay=weight_decay,
        warmup_lr_epochs=warmup_lr_epochs,
    )
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    losses = []
    for epoch in range(epochs):
        for e in encoders:
            e.train()
        total_loss = 0.0
        for batch in dataloader:
            views = [v.to(device, non_blocking=True) for v in batch[0]]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                feats = [enc(vi) for enc, vi in zip(encoders, views)]
                loss = loss_feature_contrastive(feats, tau_h)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        scheduler.step()
        losses.append(total_loss / max(len(dataloader), 1))
        if (epoch + 1) <= 5 or (epoch + 1) % 10 == 0 or (epoch + 1) == epochs:
            print(f"[Stage A] Epoch {epoch+1}/{epochs} L_feat={losses[-1]:.4f} lr={scheduler.get_last_lr()[0]:.6f}")
    return losses


@torch.no_grad()
def extract_features(encoders: List[nn.Module], dataloader: DataLoader, device: torch.device):
    """提取用于聚类、原型和证据学习的语义特征 h（SharedViewEncoder 为 512 维主干特征）。"""
    for e in encoders:
        e.eval()
    all_feats = [[] for _ in encoders]
    all_labels = []
    for batch in dataloader:
        views = [v.to(device, non_blocking=True) for v in batch[0]]
        labels = batch[1]
        feats = [
            enc.forward_features(vi) if isinstance(enc, SharedViewEncoder) else enc(vi)
            for enc, vi in zip(encoders, views)
        ]
        for k in range(len(encoders)):
            all_feats[k].append(feats[k].detach().cpu())
        all_labels.append(labels)
    all_feats = [torch.cat(x, dim=0) for x in all_feats]
    all_labels = torch.cat(all_labels, dim=0)
    return all_feats, all_labels


def stage_evidence_warmup(
    encoders: List[nn.Module],
    evid_heads: List[EvidenceHead],
    dataloader: DataLoader,
    kmeans_pseudo: torch.Tensor,
    device: torch.device,
    epochs: int,
    num_classes: int,
    lr: float,
):
    """用 Stage A 聚类得到的初始伪标签预热 EvidenceHead（冻结编码器），
    使证据头的类别维度与聚类原型对齐，并学习对含噪伪标签的初始证据与不确定性估计。
    """
    if epochs <= 0:
        return []

    kmeans_pseudo = kmeans_pseudo.to(device)
    params = _unique_params(evid_heads)
    optimizer = optim.Adam(params, lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    losses = []
    for epoch in range(epochs):
        for enc in encoders:
            enc.eval()
        for eh in evid_heads:
            eh.train()

        total_loss = 0.0
        for batch in dataloader:
            views = [v.to(device, non_blocking=True) for v in batch[0]]
            idx = batch[2].to(device, non_blocking=True)
            pseudo_init = kmeans_pseudo[idx]

            with torch.no_grad():
                feats_h = [
                    enc.forward_features(vi) if isinstance(enc, SharedViewEncoder) else enc(vi)
                    for enc, vi in zip(encoders, views)
                ]

            alphas = [eh(h) + 1.0 for h, eh in zip(feats_h, evid_heads)]
            loss = loss_evidence(alphas, pseudo_init, num_classes)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        losses.append(total_loss / max(len(dataloader), 1))
        print(f"[Warmup] Epoch {epoch+1}/{epochs} L_evid_init={losses[-1]:.4f}")
    return losses


def stage_evidence_and_refinement(
    encoders: List[ViewEncoder],
    evid_heads: List[EvidenceHead],
    dataloader: DataLoader,
    device: torch.device,
    epochs: int,
    num_classes: int,
    lambda_hybrid: float,
    tau_p: float,
    denom_sample: int,
    lam_dirichlet: float,
    lam_conc: float,
    min_w: float,
    lambda1: float,
    lambda2: float,
    lambda3: float,
    lambda4: float,
    lr: float,
    prototypes: torch.Tensor,
    tau_h: float,
    kmeans_pseudo: Optional[torch.Tensor] = None,
    eval_loader: Optional[DataLoader] = None,
    refresh_interval: int = 5,
    lambda_bal: float = 1.5,
    lambda_ent: float = 0.0,
    use_denoised_supcon: bool = True,
    supcon_gamma: float = 0.5,
    gate_quantile: float = 0.25,
    optimizer_type: str = "adam",
    weight_decay: float = 5e-4,
    disable_uncertainty: bool = False,
    disable_w_ale: bool = False,
    disable_w_epis: bool = False,
    use_amp: bool = False,
    on_epoch_end: Optional[Callable[[int, List[nn.Module], List[EvidenceHead]], None]] = None,
):
    prototypes = nn.Parameter(prototypes.clone().detach().to(device))
    current_pseudo = kmeans_pseudo.clone().detach().to(device) if kmeans_pseudo is not None else None

    params = _unique_params(encoders + evid_heads, extra_params=[prototypes])
    optimizer, scheduler = _build_optimizer_and_scheduler(
        params,
        lr=lr,
        epochs=epochs,
        optimizer_type=optimizer_type,
        weight_decay=weight_decay,
        warmup_lr_epochs=0,
    )
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    losses = {"ref": [], "dist": [], "feat": [], "clus": [], "evid": [], "bal": [], "total": []}
    tag = "Stage B (w/o Unc)" if disable_uncertainty else "Stage B (DUNE)"
    log_K = torch.log(torch.tensor(float(num_classes), device=device))

    for epoch in range(epochs):
        # 周期性全局 K-Means 刷新伪标签，并用匈牙利算法与上一轮簇 ID 对齐（保持 10 簇均衡，防止单簇塌缩）
        if (
            current_pseudo is not None
            and eval_loader is not None
            and refresh_interval > 0
            and epoch > 0
            and epoch % refresh_interval == 0
        ):
            feats_ref, _ = extract_features(encoders, eval_loader, device)
            fused_ref = F.normalize(torch.stack(feats_ref, dim=0).mean(dim=0), dim=1)
            new_km = kmeans_pseudo_labels(fused_ref, num_classes=num_classes)
            aligned_new, _ = align_pseudo_labels(new_km, current_pseudo.cpu())
            current_pseudo = torch.tensor(aligned_new, dtype=torch.long, device=device)

        for m in encoders + evid_heads:
            m.train()
        total_ref = total_dist = total_feat = total_clus = total_evid = total_bal = 0.0

        for batch in dataloader:
            views = [v.to(device, non_blocking=True) for v in batch[0]]
            idx = batch[2].to(device, non_blocking=True) if len(batch) >= 3 else None
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                pairs = [_encode_pair(enc, vi) for enc, vi in zip(encoders, views)]
                feats_h = [p[0] for p in pairs]
                feats_z = [p[1] for p in pairs]
                evids = [eh(h) for h, eh in zip(feats_h, evid_heads)]

            # Dirichlet 分布与不确定性计算保持 FP32 以确保 lgamma/digamma 数值稳定
            feats_h_f = [h.float() for h in feats_h]
            feats_z_f = [z.float() for z in feats_z]
            alphas = [e.float() + 1.0 for e in evids]
            dists = [a / a.sum(dim=1, keepdim=True) for a in alphas]

            N = feats_h_f[0].size(0)
            V = len(encoders)
            if disable_uncertainty or (disable_w_ale and disable_w_epis):
                w_ale = torch.ones((N, V), device=device)
                w_epi = torch.ones((N, V), device=device)
                w_sample = None
                w_sample_norm = torch.ones(N, device=device)
                w_clus_norm = torch.ones(N, device=device)
                eff_min_w = 1.0
            else:
                w_ale_raw, w_epi_raw = compute_uncertainty_weights_split(alphas, min_w=min_w)
                w_ale = torch.ones((N, V), device=device) if disable_w_ale else w_ale_raw
                w_epi = torch.ones((N, V), device=device) if disable_w_epis else w_epi_raw
                # 样本级不确定性去噪权重：结合激活的不确定性，按 batch 均值归一化以保持梯度尺度一致
                w_sample = (w_ale * w_epi).mean(dim=1).detach()  # [N]
                w_sample_norm = w_sample / (w_sample.mean() + 1e-8)
                # 针对原型聚类监督 l_clus 的置信度门控：仅压低最不确定的尾部 (gate_quantile) 样本权重至 0.05 倍
                if gate_quantile > 0.0:
                    q_thresh = torch.quantile(w_sample, gate_quantile)
                    w_clus = torch.where(w_sample >= q_thresh, w_sample, 0.05 * w_sample)
                else:
                    w_clus = w_sample
                w_clus_norm = w_clus / (w_clus.mean() + 1e-8)
                eff_min_w = 1.0 if disable_w_epis else min_w

            d_stack = torch.stack(dists, dim=0)  # [V, N, K]
            d_nv = d_stack.permute(1, 0, 2)  # [N, V, K]
            w_sum = w_epi.sum(dim=1, keepdim=True)  # [N, 1]
            fused = (d_nv * w_epi.unsqueeze(2)).sum(dim=1) / (w_sum + 1e-8)  # [N, K]
            fused = fused / (fused.sum(dim=1, keepdim=True) + 1e-8)

            # 锚定全局均衡伪标签（若未传入则回退到 fused.argmax）
            if current_pseudo is not None and idx is not None:
                pseudo = current_pseudo[idx]
            else:
                pseudo = fused.argmax(dim=1)

            # 精炼使用 aleatoric 权重（降低噪声视图影响）
            l_ref = loss_refinement(dists, fused, w_ale)
            # 分布对比使用增强版损失，并以 epistemic 权重门控对比贡献
            l_dist = loss_distributional_contrastive_plus(
                dists,
                alphas_list=alphas,
                lam_prob=lambda_hybrid,
                lam_dirichlet=lam_dirichlet,
                lam_conc=lam_conc,
                tau_p=tau_p,
                denom_sample=denom_sample,
                w_epist=w_epi,
                min_w=eff_min_w,
            )

            # 特征对比：在 128 维投影特征 z 上运行 Denoised SupCon（去噪伪标签正样本拉近 + 假负样本屏蔽）
            if use_denoised_supcon:
                l_feat = loss_denoised_supcon(
                    feats_z_f,
                    pseudo=pseudo,
                    sample_weights=w_sample,
                    tau_h=tau_h,
                    supcon_gamma=supcon_gamma,
                    gate_quantile=gate_quantile,
                )
            else:
                l_feat = loss_feature_contrastive(feats_z_f, tau_h=tau_h)

            # 不确定性门控的原型聚类伪标签监督（作用在 512 维主干特征 h 上）
            feats_concat = torch.cat(feats_h_f, dim=1)
            feats_concat = F.normalize(feats_concat, dim=1)
            prototypes_norm = F.normalize(prototypes, dim=1)
            prot_logits = torch.matmul(feats_concat, prototypes_norm.t()) / 0.2
            ce_per_sample = F.cross_entropy(prot_logits, pseudo, reduction="none")
            l_clus = (w_clus_norm * ce_per_sample).mean()

            # 原型正交性约束损失（仅当启用原型聚类时生效）
            if lambda3 > 0.0:
                sim_mat = torch.matmul(prototypes_norm, prototypes_norm.t())
                I = torch.eye(num_classes, device=device)
                l_ortho = ((sim_mat - I) ** 2).sum() / (num_classes * num_classes)
            else:
                l_ortho = torch.tensor(0.0, device=device)

            # 不确定性加权的证据学习伪标签监督
            l_evid = loss_evidence(alphas, pseudo, num_classes, sample_weights=w_sample_norm)

            # 簇均衡正则（边际熵最大化）：KL(p_bar || Uniform(K)) = log(K) - H(p_bar)，封死单簇塌缩
            p_bar = fused.mean(dim=0)
            l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()

            # 可选熵最小化（默认 lambda_ent=0.0，避免早期高噪声下确认偏误）
            if lambda_ent > 0.0:
                entropy_per_sample = -(fused * (fused + 1e-8).log()).sum(dim=1)
                l_entropy = lambda_ent * (w_sample_norm * entropy_per_sample).mean()
            else:
                l_entropy = torch.tensor(0.0, device=device)

            total = (
                l_ref
                + lambda1 * l_dist
                + lambda2 * l_feat
                + lambda3 * l_clus
                + lambda4 * l_evid
                + lambda_bal * l_bal
                + l_entropy
                + l_ortho
            )

            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()

            total_ref += l_ref.item()
            total_dist += l_dist.item()
            total_feat += l_feat.item()
            total_clus += l_clus.item()
            total_evid += l_evid.item()
            total_bal += l_bal.item()

        scheduler.step()

        n = max(len(dataloader), 1)
        losses["ref"].append(total_ref / n)
        losses["dist"].append(total_dist / n)
        losses["feat"].append(total_feat / n)
        losses["clus"].append(total_clus / n)
        losses["evid"].append(total_evid / n)
        losses["bal"].append(total_bal / n)
        losses["total"].append(
            losses["ref"][-1]
            + lambda1 * losses["dist"][-1]
            + lambda2 * losses["feat"][-1]
            + lambda3 * losses["clus"][-1]
            + lambda4 * losses["evid"][-1]
            + lambda_bal * losses["bal"][-1]
        )

        print(
            f"[{tag}] Epoch {epoch+1}/{epochs} "
            f"ref={losses['ref'][-1]:.4f} dist={losses['dist'][-1]:.4f} "
            f"feat={losses['feat'][-1]:.4f} clus={losses['clus'][-1]:.4f} "
            f"evid={losses['evid'][-1]:.4f} bal={losses['bal'][-1]:.4f} "
            f"total={losses['total'][-1]:.4f}"
        )

        if on_epoch_end is not None:
            on_epoch_end(epoch + 1, encoders, evid_heads)

    return losses, prototypes.detach().cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--warmup_epochs", type=int, default=3, help="用Stage A KMeans伪标签预热EvidenceHead的轮数")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--lambda_hybrid", type=float, default=0.5)
    parser.add_argument("--tau_h", type=float, default=0.2)
    parser.add_argument("--tau_p", type=float, default=0.5)
    parser.add_argument("--lambda1", type=float, default=1.0)
    parser.add_argument("--lambda2", type=float, default=1.0)
    parser.add_argument("--lambda3", type=float, default=0.5)
    parser.add_argument("--lambda4", type=float, default=0.5)
    parser.add_argument("--lam_dirichlet", type=float, default=0.0, help="Dirichlet散度项权重（默认0以防污染总证据S）")
    parser.add_argument("--lam_conc", type=float, default=0.0, help="浓度差项权重")
    parser.add_argument("--min_w", type=float, default=0.3, help="不确定性权重下限")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="启用加速配置：更小批量与数据子集")
    parser.add_argument("--limit", type=int, default=0, help="数据子集大小（0表示不限制）")
    parser.add_argument("--denom_sample", type=int, default=128, help="分布对比分母采样数")
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--disable_uncertainty", action="store_true", help="关闭不确定性去噪（所有权重置1）")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("outputs", exist_ok=True)

    full_train = MultiViewCIFAR10(views=args.views, train=True)
    full_test = MultiViewCIFAR10(views=args.views, train=False)
    full_dataset = torch.utils.data.ConcatDataset([full_train, full_test])

    if args.fast:
        args.batch_size = min(args.batch_size, 64)
        args.epochs = max(2, args.epochs)
        if args.limit == 0:
            args.limit = 2000
        args.denom_sample = min(args.denom_sample, 64)

    if args.limit and args.limit > 0:
        idx = torch.randperm(len(full_dataset))[: args.limit]
        full_dataset = Subset(full_dataset, idx)

    total_samples = len(full_dataset)
    print(f"Dataset size: {total_samples} (CIFAR10), Classes: {args.num_classes}")

    if total_samples == 60000:
        train_size = 50000
        test_size = 10000
    else:
        train_size = int(total_samples * 5 / 6)
        test_size = total_samples - train_size

    train_base, test_base = torch.utils.data.random_split(full_dataset, [train_size, test_size])
    train_dataset = IndexedDataset(train_base)
    test_dataset = IndexedDataset(test_base)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=len(train_dataset) >= args.batch_size,
    )
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    encoders = [ViewEncoder(embed_dim=args.embed_dim, in_channels=3).to(device) for _ in range(args.views)]
    evid_heads = [EvidenceHead(in_dim=args.embed_dim, num_classes=args.num_classes).to(device) for _ in range(args.views)]

    print(f"Data loaded: {len(train_dataset)} train, {len(test_dataset)} test")
    print("Stage A: 特征级对比学习")
    feat_losses = stage_feature_contrast(
        encoders, train_loader, device, epochs=max(1, args.epochs // 2), tau_h=args.tau_h, lr=args.lr
    )

    print("提取特征并进行KMeans伪标签 (Train Set)")
    feats_all, labels_true = extract_features(encoders, train_eval_loader, device)
    fused_feats = torch.stack(feats_all, dim=0).mean(dim=0)
    fused_feats = F.normalize(fused_feats, dim=1)
    pseudo_labels = kmeans_pseudo_labels(fused_feats, num_classes=args.num_classes)
    print(f"[Stage A KMeans] Train Metrics: {evaluate_metrics(pseudo_labels, labels_true)}")

    print("构建聚类原型")
    feats_all_norm = [F.normalize(f, dim=1) for f in feats_all]
    prototypes = build_prototypes(torch.cat(feats_all_norm, dim=1), pseudo_labels, num_classes=args.num_classes)

    print("Evidence Warmup: 用 Stage A 聚类伪标签对齐并预热证据头")
    stage_evidence_warmup(
        encoders,
        evid_heads,
        train_loader,
        kmeans_pseudo=pseudo_labels,
        device=device,
        epochs=args.warmup_epochs,
        num_classes=args.num_classes,
        lr=args.lr,
    )

    print("Stage B: 证据学习与联合精炼")
    losses_b, _ = stage_evidence_and_refinement(
        encoders,
        evid_heads,
        train_loader,
        device,
        epochs=max(1, args.epochs - max(1, args.epochs // 2)),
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
        lr=args.lr,
        prototypes=prototypes,
        tau_h=args.tau_h,
        kmeans_pseudo=pseudo_labels,
        eval_loader=train_eval_loader,
        disable_uncertainty=args.disable_uncertainty,
    )

    print("最终评估与可视化")

    def evaluate_on_loader(loader, name="Dataset"):
        feats_all, labels_true = extract_features(encoders, loader, device)
        fused_feats = torch.stack(feats_all, dim=0).mean(dim=0)
        fused_feats = F.normalize(fused_feats, dim=1)
        pseudo_labels = kmeans_pseudo_labels(fused_feats, num_classes=args.num_classes)
        metrics = evaluate_metrics(pseudo_labels, labels_true)
        print(f"[{name}] Metrics: {metrics}")
        return metrics, fused_feats, pseudo_labels

    print("Evaluating on Train Set...")
    evaluate_on_loader(train_eval_loader, "Train")

    print("Evaluating on Test Set...")
    test_metrics, test_feats, test_pseudo = evaluate_on_loader(test_loader, "Test")

    with open(os.path.join("outputs", "metrics.txt"), "w", encoding="utf-8") as f:
        f.write(f"Test: {test_metrics}\n")

    plot_tsne(test_feats, test_pseudo, save_path=os.path.join("outputs", "tsne_test.png"))
    plot_losses(
        feat_losses,
        losses_b["total"],
        save_path=os.path.join("outputs", "loss_curves.png"),
    )
    print("完成。输出在 outputs/ 目录。")


if __name__ == "__main__":
    main()
