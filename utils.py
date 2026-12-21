from typing import List, Dict, Tuple, Any
import os
import numpy as np
import torch
import random
from sklearn.cluster import KMeans
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def kmeans_pseudo_labels(features: torch.Tensor, num_classes: int = 10) -> torch.Tensor:
    # features: [N, D]
    km = KMeans(n_clusters=num_classes, n_init=10)
    labels = km.fit_predict(features.detach().cpu().numpy())
    return torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def build_prototypes(features: torch.Tensor, labels: torch.Tensor, num_classes: int = 10) -> torch.Tensor:
    # features: [N, D], labels: [N]
    D = features.size(1)
    protos = torch.zeros((num_classes, D))
    for c in range(num_classes):
        idx = (labels == c).nonzero(as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            protos[c] = torch.zeros(D)
        else:
            protos[c] = features[idx].mean(dim=0)
    return protos


@torch.no_grad()
def fuse_distributions(dists: List[torch.Tensor]) -> torch.Tensor:
    # 简单平均融合
    avg = torch.stack(dists, dim=0).mean(dim=0)
    avg = avg / avg.sum(dim=1, keepdim=True)
    return avg


@torch.no_grad()
def compute_uncertainty_weights(alphas_list: List[torch.Tensor]) -> torch.Tensor:
    # 权重 w_i^v = exp(-K / sum(alpha))，总不确定性（越大权重越小）
    V = len(alphas_list)
    N, K = alphas_list[0].shape
    weights = torch.zeros((N, V), device=alphas_list[0].device)
    for v in range(V):
        alpha = alphas_list[v]
        S = alpha.sum(dim=1)
        u = K / (S + 1e-8)
        w = torch.exp(-u)
        weights[:, v] = w
    return weights


@torch.no_grad()
def dirichlet_expected_entropy(alpha: torch.Tensor) -> torch.Tensor:
    """E[H(p)] for Dirichlet(alpha) using identity:
    E[H(p)] = sum_k (alpha_k / S) * (psi(S+1) - psi(alpha_k+1))
    Returns shape [N].
    """
    S = alpha.sum(dim=1)  # [N]
    psi_S1 = torch.digamma(S + 1.0).unsqueeze(1)  # [N,1]
    psi_a1 = torch.digamma(alpha + 1.0)  # [N,K]
    frac = alpha / (S.unsqueeze(1) + 1e-8)
    eH = (frac * (psi_S1 - psi_a1)).sum(dim=1)
    return eH


@torch.no_grad()
def dirichlet_mean_entropy(alpha: torch.Tensor) -> torch.Tensor:
    """H(E[p]) where E[p] = alpha / sum(alpha). Returns shape [N]."""
    p = alpha / alpha.sum(dim=1, keepdim=True)
    return (-(p.clamp(min=1e-8).log() * p)).sum(dim=1)


@torch.no_grad()
def dirichlet_mutual_information(alpha: torch.Tensor) -> torch.Tensor:
    """MI ≈ H(E[p]) - E[H(p)] for Dirichlet(alpha). Returns shape [N]."""
    return dirichlet_mean_entropy(alpha) - dirichlet_expected_entropy(alpha)


@torch.no_grad()
def _relative_certainty_weight(u: torch.Tensor, min_w: float = 0.1, sharp: float = 2.0) -> torch.Tensor:
    """将不确定性 u [N, V] 按 batch 内相对 min-max 映射到 [min_w, 1.0]，避免截断死锁。"""
    u_min = u.min(dim=0, keepdim=True).values
    u_max = u.max(dim=0, keepdim=True).values
    u_norm = (u - u_min) / (u_max - u_min + 1e-6)
    return torch.exp(-sharp * u_norm).clamp(min=min_w, max=1.0)


@torch.no_grad()
def compute_uncertainty_weights_split(
    alphas_list: List[torch.Tensor],
    normalize: bool = True,
    min_w: float = 0.1,
    sharp_ale: float = 2.5,
    sharp_epi: float = 2.5,
) -> (torch.Tensor, torch.Tensor):
    """返回 (w_aleatoric, w_epistemic)，均为 [N, V]。
    使用 batch 内相对归一化 + 指数衰减，确保两类不确定性权重在 [min_w, 1.0] 内始终具有区分度、不会触底死锁。
    - aleatoric: 归一化期望熵 E[H(p)] / log(K)
    - epistemic: 经典 EDL 真空度 K / S
    """
    V = len(alphas_list)
    N, K = alphas_list[0].shape
    device = alphas_list[0].device
    u_ale_v = torch.zeros((N, V), device=device)
    u_epi_v = torch.zeros((N, V), device=device)
    logK = torch.log(torch.tensor(float(K), device=device))
    for v in range(V):
        alpha = alphas_list[v].float()
        eH = dirichlet_expected_entropy(alpha)  # [N]
        S = alpha.sum(dim=1)  # [N]
        u_ale_v[:, v] = eH / (logK + 1e-8) if normalize else eH
        u_epi_v[:, v] = float(K) / (S + 1e-8)

    w_ale = _relative_certainty_weight(u_ale_v, min_w=min_w, sharp=sharp_ale)
    w_epi = _relative_certainty_weight(u_epi_v, min_w=min_w, sharp=sharp_epi)
    return w_ale, w_epi


@torch.no_grad()
def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = None) -> np.ndarray:
    if num_classes is None:
        num_classes = int(max(y_true.max(), y_pred.max())) + 1
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


@torch.no_grad()
def clustering_accuracy(pred_labels: torch.Tensor, true_labels: torch.Tensor) -> float:
    y_pred = pred_labels.cpu().numpy()
    y_true = true_labels.cpu().numpy()
    cm = _confusion_matrix(y_true, y_pred)
    # Hungarian on negative counts to maximize matches
    row_ind, col_ind = linear_sum_assignment(-cm)
    acc = cm[row_ind, col_ind].sum() / y_true.shape[0]
    return float(acc)


@torch.no_grad()
def purity(pred_labels: torch.Tensor, true_labels: torch.Tensor) -> float:
    y_pred = pred_labels.cpu().numpy()
    y_true = true_labels.cpu().numpy()
    cm = _confusion_matrix(y_true, y_pred)
    max_per_cluster = cm.max(axis=0)  # for each predicted cluster, take majority true label
    pur = max_per_cluster.sum() / y_true.shape[0]
    return float(pur)


@torch.no_grad()
def evaluate_metrics(pred_labels: torch.Tensor, true_labels: torch.Tensor) -> Dict[str, float]:
    y_pred = pred_labels.cpu().numpy()
    y_true = true_labels.cpu().numpy()
    nmi = normalized_mutual_info_score(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    acc = clustering_accuracy(pred_labels, true_labels)
    return {"NMI": float(nmi), "ARI": float(ari), "ACC": acc}


@torch.no_grad()
def plot_tsne(features: torch.Tensor, labels: torch.Tensor, save_path: str, max_points: int = 5000):
    X = features.detach().cpu().numpy()
    y = labels.detach().cpu().numpy()
    if X.shape[0] > max_points:
        idx = np.random.permutation(X.shape[0])[:max_points]
        X = X[idx]
        y = y[idx]
    tsne = TSNE(n_components=2, perplexity=30, n_iter=600, learning_rate=200)
    X2 = tsne.fit_transform(X)
    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(X2[:, 0], X2[:, 1], c=y, cmap="tab10", s=4)
    plt.colorbar(scatter)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


@torch.no_grad()
def plot_losses(loss_a: List[float], loss_b: List[float], save_path: str):
    plt.figure(figsize=(6, 4))
    if len(loss_a) > 0:
        xa = list(range(1, len(loss_a) + 1))
        plt.plot(xa, loss_a, "o-", label="L_feat(stage A)")
    if len(loss_b) > 0:
        xb = list(range(1, len(loss_b) + 1))
        plt.plot(xb, loss_b, "s-", label="Total(stage B)")
    if len(loss_a) == 0 and len(loss_b) == 0:
        plt.text(0.5, 0.5, "No loss to plot", ha="center", va="center", transform=plt.gca().transAxes)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


@torch.no_grad()
def align_pseudo_labels(
    pred_labels: torch.Tensor, true_labels: torch.Tensor
) -> Tuple[np.ndarray, np.ndarray]:
    """使用匈牙利算法将无监督聚类伪标签对齐到真实类别空间。
    返回:
        aligned_pred: [N] 对齐后的预测类别
        errors: [N] 二值错误标记 (1=伪标签错误, 0=伪标签正确)
    """
    y_pred = pred_labels.detach().cpu().numpy().astype(np.int64)
    y_true = true_labels.detach().cpu().numpy().astype(np.int64)
    cm = _confusion_matrix(y_true, y_pred)
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {int(c): int(r) for r, c in zip(row_ind, col_ind)}
    aligned_pred = np.array([mapping.get(int(p), int(p)) for p in y_pred], dtype=np.int64)
    errors = (aligned_pred != y_true).astype(np.int64)
    return aligned_pred, errors


@torch.no_grad()
def compute_sample_uncertainties(
    alphas_list: List[torch.Tensor],
    min_w: float = 0.3,
    beta_ale: float = 2.0,
    beta_epi: float = 3.0,
) -> Dict[str, torch.Tensor]:
    """计算每个样本跨视图平均的 Dirichlet 不确定性与对应权重。
    - u_ale: 归一化期望熵 E[H(p)] / log(K)
    - u_epi: 经典 EDL 真空度 K / S（与训练中 w_epi 对齐）
    - u_mi: 归一化互信息 MI / log(K)
    - u_total: 归一化总熵 H(E[p]) / log(K) = u_ale + u_mi
    """
    V = len(alphas_list)
    N, K = alphas_list[0].shape
    device = alphas_list[0].device
    logK = torch.log(torch.tensor(float(K), device=device))

    u_ale_v = torch.zeros((N, V), device=device)
    u_mi_v = torch.zeros((N, V), device=device)
    u_epi_v = torch.zeros((N, V), device=device)
    for v in range(V):
        alpha = alphas_list[v].float()
        eH = dirichlet_expected_entropy(alpha)
        mi = dirichlet_mutual_information(alpha)
        S = alpha.sum(dim=1)
        u_ale_v[:, v] = eH / (logK + 1e-8)
        u_mi_v[:, v] = mi / (logK + 1e-8)
        u_epi_v[:, v] = float(K) / (S + 1e-8)

    w_ale = _relative_certainty_weight(u_ale_v, min_w=min_w, sharp=2.5)
    w_epi = _relative_certainty_weight(u_epi_v, min_w=min_w, sharp=2.5)

    u_ale = u_ale_v.mean(dim=1)
    u_mi = u_mi_v.mean(dim=1)
    u_epi = u_epi_v.mean(dim=1)
    u_total = u_ale + u_mi
    w_sample = (w_ale * w_epi).mean(dim=1)

    return {
        "u_ale": u_ale,
        "u_epi": u_epi,
        "u_mi": u_mi,
        "u_total": u_total,
        "w_ale": w_ale.mean(dim=1),
        "w_epi": w_epi.mean(dim=1),
        "w_sample": w_sample,
    }


def evaluate_uncertainty_error_correlation(
    errors: np.ndarray, uncertainty: np.ndarray, num_bins: int = 5
) -> Dict[str, Any]:
    """计算不确定性与伪标签错误的 AUROC / AUPRC 及按分位数分组的错误率。"""
    errors = np.asarray(errors, dtype=np.int64)
    uncertainty = np.asarray(uncertainty, dtype=np.float64)
    overall_err = float(errors.mean())

    if len(np.unique(errors)) < 2:
        auroc = float("nan")
        auprc = float("nan")
    else:
        auroc = float(roc_auc_score(errors, uncertainty))
        auprc = float(average_precision_score(errors, uncertainty))

    order = np.argsort(uncertainty, kind="mergesort")
    splits = np.array_split(order, num_bins)
    bins = []
    step = 100.0 / num_bins
    for b_idx, idx in enumerate(splits):
        q_low = b_idx * step
        q_high = (b_idx + 1) * step
        err_rate = float(errors[idx].mean()) if len(idx) > 0 else float("nan")
        bins.append({
            "bin": b_idx + 1,
            "quantile": f"{q_low:.0f}%-{q_high:.0f}%",
            "count": int(len(idx)),
            "mean_uncertainty": float(uncertainty[idx].mean()) if len(idx) > 0 else float("nan"),
            "error_rate": err_rate,
            "accuracy": 1.0 - err_rate if not np.isnan(err_rate) else float("nan"),
        })

    return {
        "overall_error_rate": overall_err,
        "overall_accuracy": 1.0 - overall_err,
        "auroc": auroc,
        "auprc": auprc,
        "auprc_random_baseline": overall_err,
        "bins": bins,
    }


def _save_fig_dual(save_path: str, dpi: int = 300):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    root, ext = os.path.splitext(save_path)
    if ext.lower() == ".png":
        plt.savefig(root + ".pdf", bbox_inches="tight")
    plt.close()


def plot_pseudo_label_evolution(
    history_no_unc: List[Dict[str, float]],
    history_with_unc: List[Dict[str, float]],
    kmeans_acc: float,
    save_path: str,
):
    """实验 1：绘制有/无不确定性去噪的伪标签 ACC 与 Error Rate 演化对比曲线。"""
    ep_no = [row["epoch"] for row in history_no_unc]
    acc_no = [row["pseudo_acc"] * 100.0 for row in history_no_unc]
    err_no = [row["pseudo_err"] * 100.0 for row in history_no_unc]

    ep_w = [row["epoch"] for row in history_with_unc]
    acc_w = [row["pseudo_acc"] * 100.0 for row in history_with_unc]
    err_w = [row["pseudo_err"] * 100.0 for row in history_with_unc]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Subplot 1: Pseudo-Label ACC
    axes[0].plot(ep_no, acc_no, "s--", color="#7f8c8d", linewidth=2, markersize=5, label="w/o Uncertainty Denoising")
    axes[0].plot(ep_w, acc_w, "o-", color="#1f77b4", linewidth=2.2, markersize=5, label="w/ Uncertainty Denoising (DUNE)")
    axes[0].axhline(kmeans_acc * 100.0, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Stage A K-Means ({kmeans_acc*100:.2f}%)")
    axes[0].set_xlabel("Stage B Epoch")
    axes[0].set_ylabel("Pseudo-Label ACC (%)")
    axes[0].set_title("Pseudo-Label Accuracy Evolution (Train)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Subplot 2: Pseudo-Label Error Rate
    axes[1].plot(ep_no, err_no, "s--", color="#7f8c8d", linewidth=2, markersize=5, label="w/o Uncertainty Denoising")
    axes[1].plot(ep_w, err_w, "o-", color="#d62728", linewidth=2.2, markersize=5, label="w/ Uncertainty Denoising (DUNE)")
    axes[1].axhline((1.0 - kmeans_acc) * 100.0, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Stage A K-Means ({(1-kmeans_acc)*100:.2f}%)")
    axes[1].set_xlabel("Stage B Epoch")
    axes[1].set_ylabel("Pseudo-Label Error Rate (%)")
    axes[1].set_title("Pseudo-Label Error Rate Evolution (Train)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    _save_fig_dual(save_path)


def plot_uncertainty_bin_errors(
    corr_results: Dict[str, Dict[str, Any]],
    save_path: str,
):
    """实验 2：绘制各不确定性分位数分组下的伪标签错误率柱状图。"""
    keys = [
        ("u_ale", "Aleatoric (Expected Entropy)", "#1f77b4"),
        ("u_epi", "Epistemic (Vacuity K/S)", "#ff7f0e"),
        ("u_total", "Total Uncertainty", "#d62728"),
    ]
    present = [(k, lbl, c) for k, lbl, c in keys if k in corr_results]
    num_bins = len(corr_results[present[0][0]]["bins"])
    x = np.arange(num_bins)
    width = 0.8 / max(len(present), 1)

    plt.figure(figsize=(8.5, 4.6))
    for i, (k, lbl, color) in enumerate(present):
        bins = corr_results[k]["bins"]
        errs = [b["error_rate"] * 100.0 for b in bins]
        offset = (i - (len(present) - 1) / 2.0) * width
        bars = plt.bar(x + offset, errs, width=width * 0.92, label=lbl, color=color, alpha=0.88)
        for bar, val in zip(bars, errs):
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.6,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    bin_labels = [f"Q{b['bin']}\n({b['quantile']})" for b in corr_results[present[0][0]]["bins"]]
    plt.xticks(x, bin_labels)
    plt.xlabel("Uncertainty Quantile Group (Low -> High)")
    plt.ylabel("Pseudo-Label Error Rate (%)")
    plt.title("Pseudo-Label Error Rate Across Uncertainty Groups (Train)")
    plt.ylim(0, min(105.0, max(
        b["error_rate"] * 100.0 for k, _, _ in present for b in corr_results[k]["bins"]
    ) + 12.0))
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _save_fig_dual(save_path)


def plot_uncertainty_roc_pr(
    errors: np.ndarray,
    uncertainties_dict: Dict[str, np.ndarray],
    save_path: str,
):
    """实验 2：绘制 ROC 与 PR 曲线并标注 AUROC / AUPRC。"""
    if len(np.unique(errors)) < 2:
        return

    keys = [
        ("u_ale", "Aleatoric (Expected Entropy)", "#1f77b4"),
        ("u_epi", "Epistemic (Vacuity K/S)", "#ff7f0e"),
        ("u_total", "Total Uncertainty", "#d62728"),
        ("u_mi", "Mutual Information", "#2ca02c"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for k, lbl, color in keys:
        if k not in uncertainties_dict:
            continue
        scores = np.asarray(uncertainties_dict[k], dtype=np.float64)
        fpr, tpr, _ = roc_curve(errors, scores)
        auroc = roc_auc_score(errors, scores)
        axes[0].plot(fpr, tpr, linewidth=2, color=color, label=f"{lbl} (AUROC={auroc:.4f})")

        prec, rec, _ = precision_recall_curve(errors, scores)
        auprc = average_precision_score(errors, scores)
        axes[1].plot(rec, prec, linewidth=2, color=color, label=f"{lbl} (AUPRC={auprc:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6, label="Random (0.5000)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Error Detection ROC Curve (Train)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5)

    base_err = float(np.mean(errors))
    axes[1].axhline(base_err, color="k", linestyle="--", linewidth=1, alpha=0.6, label=f"Random ({base_err:.4f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Error Detection PR Curve (Train)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    _save_fig_dual(save_path)


@torch.no_grad()
def inject_symmetric_noise(
    labels: torch.Tensor, num_classes: int, noise_rate: float, seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """对伪标签随机注入对称噪声：按 noise_rate 比例随机抽取样本，将其标签篡改为另外 K-1 个错误类之一。
    返回: (noisy_labels, is_corrupted_mask)
    """
    if noise_rate <= 0.0:
        return labels.clone(), torch.zeros_like(labels, dtype=torch.bool)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    N = labels.size(0)
    mask = torch.rand(N, generator=gen) < noise_rate
    shifts = torch.randint(1, num_classes, (N,), generator=gen, dtype=torch.long)
    noisy = labels.detach().cpu().clone()
    noisy[mask] = (noisy[mask] + shifts[mask]) % num_classes
    return noisy, mask


@torch.no_grad()
def plot_tsne_4stages(
    snapshots: List[Dict[str, Any]],
    save_path: str,
    color_key: str = "pred",
    max_points: int = 3000,
    seed: int = 42,
):
    """绘制 4 阶段 1x4 组合 t-SNE 可视化图（使用同一批固定样本子集，保证跨阶段可比）。"""
    if not snapshots:
        return
    n_stages = len(snapshots)
    N = snapshots[0]["features"].shape[0]
    rng = np.random.RandomState(seed)
    if N > max_points:
        sub_idx = rng.choice(N, size=max_points, replace=False)
    else:
        sub_idx = np.arange(N)

    fig, axes = plt.subplots(1, n_stages, figsize=(4.2 * n_stages, 4.0))
    if n_stages == 1:
        axes = [axes]

    for ax, snap in zip(axes, snapshots):
        X = snap["features"][sub_idx].detach().cpu().numpy()
        y = snap[color_key][sub_idx]
        if isinstance(y, torch.Tensor):
            y = y.detach().cpu().numpy()
        tsne = TSNE(
            n_components=2,
            perplexity=30,
            max_iter=700,
            init="pca",
            learning_rate="auto",
            random_state=seed,
        )
        X2 = tsne.fit_transform(X)
        ax.scatter(X2[:, 0], X2[:, 1], c=y, cmap="tab10", s=4, alpha=0.8, linewidths=0)
        ax.set_title(snap["title"], fontsize=10.5)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    _save_fig_dual(save_path)